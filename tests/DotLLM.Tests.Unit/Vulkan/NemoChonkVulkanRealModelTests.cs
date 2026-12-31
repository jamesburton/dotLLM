using System.Diagnostics;
using System.Text.Json;
using DotLLM.Core.Models;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Tests.Unit.Models.NemoChonk;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Mistral 5 Nano 95B-A7B (<c>nemochonk</c>, MXFP4 experts + Q8_0 projections, 55 GB) on the Vulkan host (#2493): KL against the cached llama.cpp CPU
/// oracle (phase 1's <c>wiki-c512.kld</c> / <c>wiki-c4096.kld</c>, BOS substituted at each chunk start), greedy ids against the CPU host's own cached ids
/// (<c>greedy-cpuhost.json</c>, <see cref="NemoChonkCpuHostGreedyOracle"/>) under the phase-1 near-tie rule, and a no-expansion check.
/// HEAVY: loads 55 GB onto the GPU. Run alone (no other model resident), under the gpu lock, with an exact class filter.
/// <c>DOTLLM_NEMOCHONK_VK_ACT</c> = F16 (default) | BF16 | F32 selects the activation arm for measurements.
/// </summary>
public sealed class NemoChonkVulkanRealModelTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkVulkanRealModelTests(ITestOutputHelper output) => _output = output;

    /// <summary>The KL gate for this model (James's, #2464): do not change it.</summary>
    private const double KlGate = 0.0389;

    private static NemoChonkVkActivation Arm => Enum.TryParse<NemoChonkVkActivation>(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_ACT"), true, out var a) ? a : NemoChonkVkActivation.F16;

    private sealed class Loaded : IDisposable
    {
        public required GgufFile File;
        public required VulkanDevice Device;
        public required VulkanNemoChonkTransformerModel Model;
        public void Dispose() { Model.Dispose(); Device.Dispose(); File.Dispose(); }
    }

    private Loaded Load()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        var fx = NemoChonkCpuHostGreedyOracle.Model;
        Skip.IfNot(fx.Found, fx.SkipMessage("Mistral-5-Nano-95B-A7B-MXFP4-Q8_0.gguf (55 GB)"));
        var proc = Process.GetCurrentProcess();
        proc.Refresh();
        long privBefore = proc.PrivateMemorySize64;
        var sw = Stopwatch.StartNew();
        var file = GgufFile.Open(fx.Path!);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var dev = VulkanDevice.Create();
        VulkanNemoChonkTransformerModel model;
        if (Arm == NemoChonkVkActivation.F16)
        {
            // The production entry point (CLI / server path).
            var (m, _) = VulkanModelLoader.CreateFromGguf(dev, file, cfg, NemoChonkVulkanTests.SpvDir());
            model = Assert.IsType<VulkanNemoChonkTransformerModel>(m);
        }
        else model = VulkanNemoChonkTransformerModel.BuildFromGguf(dev, file, cfg, NemoChonkVulkanTests.SpvDir(), new NemoChonkVulkanOptions(Arm));
        proc.Refresh();
        _output.WriteLine($"arm {Arm}: load {sw.Elapsed.TotalSeconds:F1} s; weights {model.WeightBytes / (1L << 20)} MiB on the device, host-staged {VulkanModelLoader.LastLoadHostStagedBytes / (1L << 20)} MiB; " +
                          $"private bytes +{(proc.PrivateMemorySize64 - privBefore) / (1L << 20)} MiB; activations + state + caches {model.ComputeMemoryBytes / (1L << 20)} MiB " +
                          $"(F32 recurrent state {model.RecurrentStateBytes / (1L << 20)} MiB, F16 K/V/indexer caches {model.KvCacheBytes / (1L << 20)} MiB)");
        // Precision rule 2 (no expansion) and rule 3 (no host bounce): the device weights fit inside the GGUF (an F16 copy of the MXFP4 banks alone would be
        // ~3.8x the file), and nothing went through a host staging copy. The staging ledger is fed by the same UploadRawQuantMatrix path this host uses.
        long fileBytes;   // via an opened stream: FileInfo.Length on an HF snapshot symlink is the link's 0 B
        fileBytes = 0;
        // A split set (the unsloth UD-Q4_K_XL, #2525) holds its tensors across shards: the bound is the sum of every shard.
        foreach (var shard in file.IsSplit ? file.ShardPaths : [fx.Path!]) using (var fs = File.OpenRead(shard)) fileBytes += fs.Length;
        Assert.True(fileBytes > 1L << 30, $"GGUF size {fileBytes} B");
        Assert.True(model.WeightBytes <= fileBytes, $"device weights {model.WeightBytes} B exceed the GGUF's {fileBytes} B: something was expanded");
        if (Arm == NemoChonkVkActivation.F16)
            Assert.True(VulkanModelLoader.LastLoadHostStagedBytes < 64L << 20, $"host-staged {VulkanModelLoader.LastLoadHostStagedBytes} B: weights bounced through host memory");
        return new Loaded { File = file, Device = dev, Model = model };
    }

    [SkippableFact]
    public void Kl_MatchesLlamaCppCpu_NoExpansion()
    {
        string c512 = Path.Combine(NemoChonkCpuHostGreedyOracle.OracleDir, "wiki-c512.kld"), c4096 = Path.Combine(NemoChonkCpuHostGreedyOracle.OracleDir, "wiki-c4096.kld");
        using var l = Load();
        foreach (var need in new[] { c512, c4096 }) Assert.True(File.Exists(need), $"oracle {need} missing");
        var failures = new List<string>();
        var proc = Process.GetCurrentProcess();
        proc.Refresh();
        long privStart = proc.PrivateMemorySize64;
        foreach (var path in new[] { c512, c4096 })
        {
            var r = Inkling2RealModelTests.LoadKlRefAt(path);
            var sw = Stopwatch.StartNew();
            var (mean, max, top1) = NemoChonkTinyOracleTests.Score(l.Model, r, 512);
            _output.WriteLine($"{Path.GetFileName(path)}: n_ctx {r.NCtx} x {r.NChunk} chunks: mean KL {mean:E3}, max {max:E3}, top-1 {top1:P2} ({sw.Elapsed.TotalSeconds:F0} s)");
            if (!(mean <= KlGate)) failures.Add($"{Path.GetFileName(path)} mean KL {mean:E3} > {KlGate}");
        }
        proc.Refresh();
        long grew = proc.PrivateMemorySize64 - privStart;
        _output.WriteLine($"after forward: private bytes grew {grew / (1L << 20)} MiB during the runs; device compute {l.Model.ComputeMemoryBytes / (1L << 20)} MiB, caches {l.Model.KvCacheBytes / (1L << 20)} MiB");
        // No expansion: an F16/F32 copy of the expert banks alone would be > 100 GiB; the 4096-token caches and scratch are well under 4 GiB.
        if (l.Model.ComputeMemoryBytes > 4L << 30) failures.Add($"device compute memory {l.Model.ComputeMemoryBytes / (1L << 20)} MiB: something expanded?");
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    /// <summary>
    /// Greedy ids against the CPU host's cached ids. A prompt that differs passes in exactly two ways:
    /// (a) the Vulkan ids equal llama.cpp's own greedy ids (<c>greedy.json</c>, the reference) on a prompt where the CPU host itself departs from llama.cpp
    /// (phase 1 recorded the CPU host's <c>story</c> flip at step 17, a 0.014-nat near-tie), so the disagreement is the CPU host's near-tie, not ours;
    /// (b) the phase-1 near-tie rule, teacher-forced on the CPU host's ids.
    /// </summary>
    [SkippableFact]
    public void Greedy_MatchesCpuHost()
    {
        string path = NemoChonkCpuHostGreedyOracle.CpuHostGreedyPath;
        Skip.IfNot(File.Exists(path), $"{path} not generated (NemoChonkCpuHostGreedyOracle, CPU, heavy)");
        using var l = Load();
        var tok = GgufBpeTokenizerFactory.Load(l.File.Metadata);
        using var doc = JsonDocument.Parse(File.ReadAllText(path));
        using var llama = JsonDocument.Parse(File.ReadAllText(Path.Combine(NemoChonkCpuHostGreedyOracle.OracleDir, "greedy.json")));
        var failures = new List<string>();
        foreach (var p in doc.RootElement.EnumerateObject())
        {
            if (p.Name.StartsWith('_')) continue;
            var (want, got, common) = NemoChonkTinyOracleTests.Greedy(l.Model, p.Value);
            _output.WriteLine($"greedy/{p.Name}: {common}/{want.Length} ids identical to the CPU host");
            if (common == want.Length) continue;
            _output.WriteLine($"  cpu: {JsonSerializer.Serialize(tok.Decode(want))}\n  vk:  {JsonSerializer.Serialize(tok.Decode(got))}");
            if (llama.RootElement.TryGetProperty(p.Name, out var lp)
                && lp.GetProperty("prompt_ids").EnumerateArray().Select(e => e.GetInt32()).SequenceEqual(p.Value.GetProperty("prompt_ids").EnumerateArray().Select(e => e.GetInt32()))
                && AcceptsAsCpuHostNearTie(p.Name, want, got, lp.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray()))
            {
                _output.WriteLine($"  vk ids are identical to llama.cpp's greedy ids ({got.Length}/{got.Length}); the CPU host departs from llama.cpp at the same step {common} (its recorded story/17 near-tie): accepted");
                continue;
            }
            var tf = NemoChonkTinyOracleTests.TeacherForced(l.Model, p.Value);
            foreach (var m in tf)
                _output.WriteLine($"  teacher-forced step {m.Step}: vk {m.Ours} {JsonSerializer.Serialize(tok.Decode([m.Ours]))} vs cpu {m.Oracle} {JsonSerializer.Serialize(tok.Decode([m.Oracle]))}, gap {m.Gap:F3} nats");
            string? why = tf.Count == 0 ? "no teacher-forced mismatch explains it" : NemoChonkTinyOracleTests.NearTieViolation(tf);
            if (why is not null) failures.Add($"greedy/{p.Name} diverges at id {common}, not a near-tie: {why}");
        }
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    /// <summary>The one recorded CPU-host near-tie (phase 1, #2466): prompt <c>story</c>, step 17, a 0.014-nat gap between " who" and ",".</summary>
    internal const string KnownNearTiePrompt = "story";
    internal const int KnownNearTieStep = 17;

    /// <summary>
    /// The greedy gate's single widening (#2495 review: pinned): a Vulkan run that differs from the CPU host is accepted only on <see cref="KnownNearTiePrompt"/>,
    /// only when both the Vulkan and CPU-host ids first differ from each other at <see cref="KnownNearTieStep"/>, only when the CPU host departs from llama.cpp at
    /// that same step, and only when the Vulkan ids equal llama.cpp's greedy ids exactly. Anything else goes through the near-tie rule.
    /// </summary>
    internal static bool AcceptsAsCpuHostNearTie(string prompt, int[] cpuIds, int[] vkIds, int[] llamaIds)
    {
        if (prompt != KnownNearTiePrompt) return false;
        static int Common(int[] a, int[] b) { int n = 0; while (n < a.Length && n < b.Length && a[n] == b[n]) n++; return n; }
        return Common(cpuIds, vkIds) == KnownNearTieStep && Common(cpuIds, llamaIds) == KnownNearTieStep
            && vkIds.Length == llamaIds.Length && vkIds.AsSpan().SequenceEqual(llamaIds);
    }

    /// <summary>
    /// Prove the widening can fail (#2495 review), on the cached oracle ids, no GPU: llama.cpp's ids as the "Vulkan" output are accepted on story; perturbing one
    /// id after the flip, the same ids under another prompt name, or a flip at another step are all refused.
    /// </summary>
    [SkippableFact]
    public void GreedyWidening_IsPinnedToStoryStep17_AndCanFail()
    {
        string cpuPath = NemoChonkCpuHostGreedyOracle.CpuHostGreedyPath, llamaPath = Path.Combine(NemoChonkCpuHostGreedyOracle.OracleDir, "greedy.json");
        Skip.IfNot(File.Exists(cpuPath) && File.Exists(llamaPath), "greedy oracles not cached");
        using var c = JsonDocument.Parse(File.ReadAllText(cpuPath));
        using var l = JsonDocument.Parse(File.ReadAllText(llamaPath));
        int[] Ids(JsonDocument d, string k) => d.RootElement.GetProperty(k).GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        int[] cpu = Ids(c, "story"), llamaIds = Ids(l, "story");
        Assert.True(AcceptsAsCpuHostNearTie("story", cpu, llamaIds, llamaIds));
        var perturbed = (int[])llamaIds.Clone(); perturbed[^1] ^= 1;
        Assert.False(AcceptsAsCpuHostNearTie("story", cpu, perturbed, llamaIds));
        Assert.False(AcceptsAsCpuHostNearTie("code", cpu, llamaIds, llamaIds));
        var early = (int[])llamaIds.Clone(); early[5] ^= 1;   // a "Vulkan" flip at step 5
        Assert.False(AcceptsAsCpuHostNearTie("story", cpu, early, early));
    }

    /// <summary>
    /// Measurement for the activation-storage choice (precision rule 1): max |x| per traced site on the F32 control arm over a 512-token wikitext chunk.
    /// F16 overflows at 65,504; the report states the headroom. Run with DOTLLM_NEMOCHONK_VK_ACT=F32.
    /// </summary>
    [SkippableFact]
    public void ActivationRange_F32Arm()
    {
        Skip.IfNot(Arm == NemoChonkVkActivation.F32, "set DOTLLM_NEMOCHONK_VK_ACT=F32 (measurement only)");
        string c512 = Path.Combine(NemoChonkCpuHostGreedyOracle.OracleDir, "wiki-c512.kld");
        using var l = Load();
        var r = Inkling2RealModelTests.LoadKlRefAt(c512);
        int[] ids = NemoChonkTinyOracleTests.ChunkIds(r, 0);
        var maxBy = new Dictionary<string, double>();
        l.Model.Trace = (name, data, rows, cols) =>
        {
            string kind = name.Contains('-') ? name[..name.LastIndexOf('-')] : name;
            double m = 0; foreach (float v in data) m = Math.Max(m, Math.Abs(v));
            maxBy[kind] = Math.Max(maxBy.GetValueOrDefault(kind), m);
        };
        l.Model.ResetSequenceState();
        using (l.Model.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, null, lastTokenLogitsOnly: true)) { }
        l.Model.Trace = null;
        foreach (var (k, v) in maxBy.OrderByDescending(kv => kv.Value))
            _output.WriteLine($"{k,-14} max |x| {v:E3}  (F16 headroom x{65504 / Math.Max(v, 1e-30):F0})");
    }
}
