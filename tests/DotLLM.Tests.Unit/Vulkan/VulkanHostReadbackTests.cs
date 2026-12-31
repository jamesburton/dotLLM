using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Models.Neutrino2;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Host readback must come from <c>HOST_CACHED</c> memory (#2523). The plain host-visible type is write-combined on AMD/Windows: reading
/// a 1 MB logits row back from it cost 5.8 ms per decoded token (#2517). The guard is <see cref="VulkanDevice.DownloadStats"/>'
/// <c>UncachedBytes</c>, which must stay 0 over a decode; the mutant is <see cref="VulkanDevice.TestForceUncachedReadback"/>.
/// </summary>
[Collection("VulkanKernels")]
public sealed class VulkanHostReadbackTests
{
    private readonly ITestOutputHelper _out;
    public VulkanHostReadbackTests(ITestOutputHelper output) => _out = output;

    private static void SkipUnlessGpu()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
    }

    private static bool HasCachedType(VulkanDevice dev)
    {
        using var probe = dev.AllocateHostReadback(64);
        return probe.IsHostCached;
    }

    private static unsafe int Argmax(ITensor t, int vocab)
    {
        var r = new ReadOnlySpan<float>((void*)t.DataPointer, vocab);
        int best = 0;
        for (int i = 1; i < vocab; i++) if (r[i] > r[best]) best = i;
        return best;
    }

    /// <summary>The control and the mutant of the property itself: the readback allocator gives cached memory, the plain one (and the seam) does not.</summary>
    [SkippableFact]
    public void AllocateHostReadback_IsHostCached_PlainAllocateAndTheSeamAreNot()
    {
        SkipUnlessGpu();
        using var dev = VulkanDevice.Create();
        Skip.IfNot(HasCachedType(dev), "this device has no HOST_CACHED memory type");
        using var cached = dev.AllocateHostReadback(4096);
        using var plain = dev.Allocate(4096);
        Assert.True(cached.IsHostCached);
        Skip.If(plain.IsHostCached, "every host-visible type on this device is HOST_CACHED: nothing to tell apart");
        VulkanDevice.TestForceUncachedReadback = true;
        try
        {
            using var forced = dev.AllocateHostReadback(4096);
            Assert.False(forced.IsHostCached);
        }
        finally { VulkanDevice.TestForceUncachedReadback = false; }
    }

    /// <summary>
    /// <see cref="VulkanDevice.Download"/> of a buffer the host cannot map stages through a host-read buffer: that staging buffer must be cached,
    /// and the bytes must arrive intact. With the seam on (the pre-#2523 staging type) the same download reports every byte as uncached.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]   // mutant arm: the seam restores the write-combined staging, and the counter must see it
    public void Download_OfDeviceLocalBuffer_StagesThroughCachedMemory(bool forceUncached)
    {
        SkipUnlessGpu();
        using var dev = VulkanDevice.Create();
        Skip.IfNot(HasCachedType(dev), "this device has no HOST_CACHED memory type");
        const int n = 4099;
        var src = new float[n];
        for (int i = 0; i < n; i++) src[i] = i * 0.25f - 7f;
        using var local = dev.AllocateDeviceLocal(n * sizeof(float));
        Skip.If(local.IsHostVisible, "device-local memory is host-mappable here: Download maps it directly, no staging buffer to check");
        using (var up = dev.Allocate(n * sizeof(float))) dev.UploadToDeviceLocal(System.Runtime.InteropServices.MemoryMarshal.AsBytes(src.AsSpan()), up, local);
        var got = new float[n];
        VulkanDevice.TestForceUncachedReadback = forceUncached;
        try
        {
            dev.ResetDownloadStats();
            dev.Download(local, got);
        }
        finally { VulkanDevice.TestForceUncachedReadback = false; }
        Assert.Equal(src, got);
        var st = dev.DownloadStats;
        Assert.Equal(1, st.Count);
        Assert.Equal((long)n * sizeof(float), st.Bytes);
        Assert.Equal(forceUncached ? st.Bytes : 0, st.UncachedBytes);
    }

    /// <summary>Olala decode (tiny synthetic fixture): each decode step downloads exactly one logits row, and none of it from uncached memory.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]   // mutant arm: the pre-#2523 logits buffer type
    public void Olala_Decode_ReadsLogitsFromCachedMemory(bool forceUncached)
    {
        SkipUnlessGpu();
        string? dir = OlalaOracleTests.OracleDir();
        string? path = dir is null ? null : Path.Combine(dir, "tiny.gguf");
        Skip.If(path is null || !File.Exists(path), "tiny Olala oracle not generated");
        var c = OlalaOracleTests.LoadCase("tiny")!;
        using var file = GgufFile.Open(path!);
        using var dev = VulkanDevice.Create();
        Skip.IfNot(HasCachedType(dev), "this device has no HOST_CACHED memory type");
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        VulkanDevice.TestForceUncachedReadback = forceUncached;
        try
        {
            using var vk = VulkanOlalaTransformerModel.BuildFromGguf(dev, file, cfg, Inkling2VulkanTests.SpvDir(), new OlalaVulkanOptions());
            int next;
            using (var p = vk.Forward(c.Ids, Enumerable.Range(0, c.L).ToArray(), -1, null, true)) next = Argmax(p, c.Vocab);
            dev.ResetDownloadStats();
            const int steps = 4;
            for (int j = 0; j < steps; j++)
            {
                using var s = vk.Forward([next], [c.L + j], -1, null, true);
                next = Argmax(s, c.Vocab);
            }
            var st = dev.DownloadStats;
            _out.WriteLine($"forceUncached={forceUncached}: {st.Count} downloads, {st.Bytes} B, uncached {st.UncachedBytes} B, {st.Milliseconds:F3} ms");
            Assert.Equal((long)steps * c.Vocab * sizeof(float), st.Bytes);
            Assert.Equal(forceUncached ? st.Bytes : 0, st.UncachedBytes);
        }
        finally { VulkanDevice.TestForceUncachedReadback = false; }
    }

    private sealed class Loaded(IModel model, VulkanDevice dev, int vocab, Action dispose) : IDisposable
    {
        public IModel Model => model; public VulkanDevice Dev => dev; public int Vocab => vocab;
        public void Dispose() => dispose();
    }

    private static Loaded LoadReal(string which)
    {
        switch (which)
        {
            case "inkling2":
            {
                string? gguf = Inkling2RealModelTests.FindGguf(); Skip.If(gguf is null, "Inkling-2-Mini-NVFP4.gguf not in the HF cache");
                var file = GgufFile.Open(gguf!);
                var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
                var dev = VulkanDevice.Create();
                var vk = VulkanInkling2TransformerModel.BuildFromGguf(dev, file, cfg, Inkling2VulkanTests.SpvDir(), new Inkling2VulkanOptions());
                return new Loaded(vk, dev, cfg.VocabSize, () => { vk.Dispose(); dev.Dispose(); file.Dispose(); });
            }
            case "neutrino2":
            {
                var m = Neutrino2VulkanTests.LoadVk(Neutrino2Groups.All);
                return new Loaded(m.Model, m.Dev, m.Vocab, m.Dispose);
            }
            case "olala":
            {
                string hub = Environment.GetEnvironmentVariable("HF_HUB_CACHE")
                    ?? Path.Combine(Environment.GetEnvironmentVariable("HF_HOME") is { Length: > 0 } h ? h : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache", "huggingface"), "hub");
                string snaps = Path.Combine(hub, "models--OVHaiLLM--Olala-v1.0-mini-7A1B-GGUF", "snapshots");
                string? gguf = Directory.Exists(snaps) ? Directory.GetDirectories(snaps).Select(d => Path.Combine(d, "Olala-v1.0-mini-7A1B-q8_0-safe2.gguf")).FirstOrDefault(File.Exists) : null;
                Skip.If(gguf is null, "Olala q8_0-safe2 not in the HF cache");
                var file = GgufFile.Open(gguf!);
                var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
                var dev = VulkanDevice.Create();
                var vk = VulkanOlalaTransformerModel.BuildFromGguf(dev, file, cfg, Inkling2VulkanTests.SpvDir(), new OlalaVulkanOptions());
                return new Loaded(vk, dev, cfg.VocabSize, () => { vk.Dispose(); dev.Dispose(); file.Dispose(); });
            }
            default: throw new ArgumentException(which);
        }
    }

    /// <summary>
    /// Real models (hold the GPU lock; <c>DOTLLM_GPU_TESTS=1</c>): 24 greedy decode steps read no uncached byte, and the greedy ids and every
    /// logit bit of the 24 rows are the same with the pre-#2523 buffer type (the memory type must not change a logit).
    /// </summary>
    [SkippableTheory]
    [InlineData("inkling2")]
    [InlineData("neutrino2")]
    [InlineData("olala")]
    public void RealModel_Decode_ReadsNoUncachedByte_AndGreedyIdsAreUnchanged(string which)
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1; set it only while holding the GPU lock (see AGENTS.md)");
        SkipUnlessGpu();
        var ids = new int[2][]; var hash = new ulong[2];
        for (int arm = 0; arm < 2; arm++)
        {
            VulkanDevice.TestForceUncachedReadback = arm == 0;
            try
            {
                using var m = LoadReal(which);
                Skip.IfNot(HasCachedType(m.Dev) || arm == 0, "this device has no HOST_CACHED memory type");
                ids[arm] = Greedy(m, 24, out var st, out hash[arm]);
                _out.WriteLine($"{which} {(arm == 0 ? "uncached (before)" : "cached (after)")}: {st.Count} downloads, {st.Bytes} B, uncached {st.UncachedBytes} B, {st.Milliseconds / 24:F3} ms/token; logits hash {hash[arm]:X16}; ids {string.Join(",", ids[arm])}");
                Assert.Equal(24L * m.Vocab * sizeof(float), st.Bytes);
                if (arm == 0) Assert.Equal(st.Bytes, st.UncachedBytes); else Assert.Equal(0, st.UncachedBytes);
            }
            finally { VulkanDevice.TestForceUncachedReadback = false; }
        }
        Assert.Equal(ids[0], ids[1]);
        Assert.Equal(hash[0], hash[1]);
    }

    private static int[] Prompt(int n) => Enumerable.Range(0, n).Select(i => 100 + (i * 37) % 5000).ToArray();

    private static unsafe int[] Greedy(Loaded m, int steps, out (long Bytes, long UncachedBytes, long Count, double Milliseconds) stats, out ulong logitsHash)
    {
        ulong hsh = 14695981039346656037UL;   // FNV-1a over the raw bits of every decoded logits row
        int[] prompt = Prompt(64);
        var got = new int[steps];
        int next;
        using (var p = m.Model.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, null, true)) next = Argmax(p, m.Vocab);
        m.Dev.ResetDownloadStats();
        for (int j = 0; j < steps; j++)
        {
            using var s = m.Model.Forward([next], [prompt.Length + j], -1, null, true);
            got[j] = next = Argmax(s, m.Vocab);
            foreach (uint w in new ReadOnlySpan<uint>((void*)s.DataPointer, m.Vocab)) hsh = (hsh ^ w) * 1099511628211UL;
        }
        logitsHash = hsh;
        stats = m.Dev.DownloadStats;
        return got;
    }

    private static void DropLogits(Loaded m)
    {
        if (m.Model is VulkanInkling2TransformerModel ink) ink.DropLogitsBufferForTest();
        else ((VulkanOlalaTransformerModel)m.Model).DropLogitsBufferForTest();
    }

    /// <summary>
    /// Same-session throughput, before (the seam: the write-combined logits buffer) against after, on ONE loaded model: the logits buffer is re-allocated between
    /// 128-token decode runs, alternating B A A B ... so session drift lands on both arms. Reports tg128 and the per-token readback time from
    /// <see cref="VulkanDevice.DownloadStats"/>, and one pp512 per arm. Report only: <c>DOTLLM_READBACK_AB=1</c>, hold the GPU lock.
    /// </summary>
    [SkippableTheory]
    [InlineData("inkling2")]
    [InlineData("neutrino2")]
    [InlineData("olala")]
    public void Bench_ReadbackAb(string which)
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_READBACK_AB") == "1", "set DOTLLM_READBACK_AB=1 (report-only bench)");
        SkipUnlessGpu();
        using var m = LoadReal(which);
        int[] ids = Prompt(512);
        double Pp()
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            using var t = m.Model.Forward(ids, Enumerable.Range(0, 512).ToArray(), -1, null, true);
            return 512 / sw.Elapsed.TotalSeconds;
        }
        (double TokS, double DlMs, long Uncached) Tg(bool uncached)
        {
            VulkanDevice.TestForceUncachedReadback = uncached;
            try
            {
                DropLogits(m);
                using (m.Model.Forward(ids.AsSpan(0, 64), Enumerable.Range(0, 64).ToArray(), -1, null, true)) { }   // allocates the logits buffer under the seam
            }
            finally { VulkanDevice.TestForceUncachedReadback = false; }
            m.Dev.ResetDownloadStats();
            var sw = System.Diagnostics.Stopwatch.StartNew();
            for (int i = 0; i < 128; i++) { using var t = m.Model.Forward([1234 + i], [64 + i], -1, null, true); }
            double s = sw.Elapsed.TotalSeconds;
            var st = m.Dev.DownloadStats;
            return (128 / s, st.Milliseconds / 128, st.UncachedBytes);
        }
        Pp(); Tg(false); Tg(true);   // warm-up
        var before = new List<(double TokS, double DlMs, long Uncached)>(); var after = new List<(double TokS, double DlMs, long Uncached)>();
        bool[] order = [true, false, false, true, true, false, false, true, true, false, false, true];
        foreach (bool uncached in order) (uncached ? before : after).Add(Tg(uncached));
        Assert.All(before, x => Assert.True(x.Uncached > 0));
        Assert.All(after, x => Assert.Equal(0, x.Uncached));
        var pp = new[] { Pp(), Pp(), Pp() };
        static string R(IEnumerable<double> v, string f) => $"{v.Min().ToString(f)}-{v.Max().ToString(f)} (median {v.OrderBy(x => x).ElementAt(v.Count() / 2).ToString(f)})";
        _out.WriteLine($"{which} before (uncached): tg128 {R(before.Select(x => x.TokS), "F2")} tok/s, readback {R(before.Select(x => x.DlMs), "F3")} ms/token; runs {string.Join(" / ", before.Select(x => x.TokS.ToString("F2")))}");
        _out.WriteLine($"{which} after  (cached)  : tg128 {R(after.Select(x => x.TokS), "F2")} tok/s, readback {R(after.Select(x => x.DlMs), "F3")} ms/token; runs {string.Join(" / ", after.Select(x => x.TokS.ToString("F2")))}");
        _out.WriteLine($"{which} pp512 (cached, one logits row per forward): {string.Join(" / ", pp.Select(x => x.ToString("F1")))} tok/s");
    }
}
