using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Per-sequence state of the nemochonk Vulkan host (#2571) on the tiny PARITY file (indexer top_k 8, so the 40-token streams are sparse from position 8):
/// (a) two sequences with different prompts, advanced interleaved through <see cref="IModel.ForwardBatch"/> on their own (KV handle, state) pairs, produce BIT-identical logits to
/// each running alone on the model-owned path (the unchanged single-stream path) - and the same run with both sharing ONE state container does not (the red arm);
/// (c) a finished sequence's slot is reusable: rewind the handle and reset the state and the next sequence is bit-identical to a fresh run, while skipping the reset is not (red arm);
/// a freed-and-recreated pair is too (the descriptor-cache aliasing trap).
/// </summary>
[Collection("VulkanKernels")]
public sealed class NemoChonkVulkanSequenceTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkVulkanSequenceTests(ITestOutputHelper output) => _output = output;

    private sealed class Fx : IDisposable
    {
        public required GgufFile File; public required VulkanDevice Device; public required VulkanNemoChonkTransformerModel Vk; public required int[] A, B;
        public int V => Vk.Config.VocabSize;
        public void Dispose() { Vk.Dispose(); Device.Dispose(); File.Dispose(); }
    }

    private const int Len = 40, P = 24;

    private static Fx Open()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        string path = NemoChonkVulkanTests.TinyPath;
        Skip.IfNot(System.IO.File.Exists(path), $"tiny nemochonk parity file not generated ({path})");
        var file = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var dev = VulkanDevice.Create();
        var vk = VulkanNemoChonkTransformerModel.BuildFromGguf(dev, file, cfg, NemoChonkVulkanTests.SpvDir(), new NemoChonkVulkanOptions(NemoChonkVkActivation.F16, 512, AllowF32Weights: true));
        var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
        int[] enc = tok.Encode(System.IO.File.ReadAllText(Path.Combine(Path.GetDirectoryName(path)!, "tiny-corpus.txt")));
        int skip = enc[0] == 1 ? 1 : 0, n = enc.Length - skip;
        var a = new int[Len]; var b = new int[Len]; a[0] = 1; b[0] = 1;
        for (int i = 1; i < Len; i++) { a[i] = enc[skip + (i - 1) % n]; b[i] = enc[skip + (i * 7 + 11) % n]; }   // different content, different prefill/decode split below
        return new Fx { File = file, Device = dev, Vk = vk, A = a, B = b };
    }

    /// <summary>The stream alone on the model-owned state (the unchanged single-stream path): the prefill's last row, then one row per teacher-forced decode token.</summary>
    private static float[][] Solo(Fx f, int[] ids, int prefill)
    {
        f.Vk.ResetSequenceState();
        var rows = new List<float[]>();
        using (var r = f.Vk.Forward(ids.AsSpan(0, prefill), Enumerable.Range(0, prefill).ToArray(), -1, null, lastTokenLogitsOnly: true)) rows.Add(NemoChonkVulkanTests.Rows(r, 1, f.V));
        for (int t = prefill; t < ids.Length; t++)
            using (var r = f.Vk.Forward([ids[t]], [t], -1, null, lastTokenLogitsOnly: true)) rows.Add(NemoChonkVulkanTests.Rows(r, 1, f.V));
        f.Vk.ResetSequenceState();
        return [.. rows];
    }

    /// <summary>The streams advanced interleaved through ForwardBatch, each on its own (handle, state) pair from <paramref name="pairs"/> (a pair may be shared between streams on purpose).</summary>
    private static float[][][] Interleaved(Fx f, int[][] ids, int[] prefill, (IKvCache Kv, IRecurrentSequenceState St)[] pairs)
    {
        int S = ids.Length;
        var rows = Enumerable.Range(0, S).Select(_ => new List<float[]>()).ToArray();
        var reqs = new List<SequenceForwardRequest>();
        for (int s = 0; s < S; s++)
            reqs.Add(new SequenceForwardRequest { TokenIds = ids[s].AsMemory(0, prefill[s]), Positions = Enumerable.Range(0, prefill[s]).ToArray(), KvCache = pairs[s].Kv, SsmState = pairs[s].St as ISsmState, LastTokenLogitsOnly = true });
        var res = ((IModel)f.Vk).ForwardBatch(reqs, -1);
        for (int s = 0; s < S; s++) { rows[s].Add(NemoChonkVulkanTests.Rows(res[s], 1, f.V)); res[s].Dispose(); }
        int steps = ids.Max(a => a.Length) - prefill.Min();
        for (int step = 0; step < steps; step++)
        {
            reqs.Clear();
            var live = new List<int>();
            for (int s = 0; s < S; s++)
            {
                int t = prefill[s] + step;
                if (t >= ids[s].Length) continue;
                live.Add(s);
                reqs.Add(new SequenceForwardRequest { TokenIds = ids[s].AsMemory(t, 1), Positions = new[] { t }, KvCache = pairs[s].Kv, SsmState = pairs[s].St as ISsmState, LastTokenLogitsOnly = true });
            }
            if (reqs.Count == 0) break;
            res = ((IModel)f.Vk).ForwardBatch(reqs, -1);
            for (int j = 0; j < live.Count; j++) { rows[live[j]].Add(NemoChonkVulkanTests.Rows(res[j], 1, f.V)); res[j].Dispose(); }
        }
        return rows.Select(r => r.ToArray()).ToArray();
    }

    private static (IKvCache, IRecurrentSequenceState) NewPair(Fx f) => (f.Vk.CreateKvCacheHandle(4096), f.Vk.CreateSequenceState()!);

    private static int FirstDifference(float[][] a, float[][] b)
    {
        for (int r = 0; r < Math.Min(a.Length, b.Length); r++) if (!a[r].AsSpan().SequenceEqual(b[r])) return r;
        return a.Length == b.Length ? -1 : Math.Min(a.Length, b.Length);
    }

    [SkippableFact]
    public void TwoSequences_InterleavedOnOwnState_AreBitIdenticalToEachAlone()
    {
        using var f = Open();
        int pa = P, pb = 17;   // different prompt lengths: the two rows sit at different positions every step
        var soloA = Solo(f, f.A, pa); var soloB = Solo(f, f.B, pb);
        var pairs = new[] { NewPair(f), NewPair(f) };
        try
        {
            var got = Interleaved(f, [f.A, f.B], [pa, pb], pairs);
            Assert.Equal(-1, FirstDifference(soloA, got[0]));
            Assert.Equal(-1, FirstDifference(soloB, got[1]));
            _output.WriteLine($"rows per stream {got[0].Length}/{got[1].Length}: bit-identical to the model-owned single-stream path");
        }
        finally { foreach (var (k, s) in pairs) { k.Dispose(); s.Dispose(); } }
        // the model-owned path is untouched by the threaded runs
        Assert.Equal(-1, FirstDifference(soloA, Solo(f, f.A, pa)));
    }

    /// <summary>RED ARM of (a): the same interleaved run with both streams on ONE state container is contaminated and must differ from each stream alone.</summary>
    [SkippableFact]
    public void TwoSequences_SharingOneStateContainer_AreContaminated()
    {
        using var f = Open();
        int pa = P, pb = 17;
        var soloA = Solo(f, f.A, pa); var soloB = Solo(f, f.B, pb);
        var shared = f.Vk.CreateSequenceState()!;
        var kA = f.Vk.CreateKvCacheHandle(4096); var kB = f.Vk.CreateKvCacheHandle(4096);
        try
        {
            var got = Interleaved(f, [f.A, f.B], [pa, pb], [(kA, shared), (kB, shared)]);
            int dA = FirstDifference(soloA, got[0]), dB = FirstDifference(soloB, got[1]);
            _output.WriteLine($"shared state: first differing row A {dA}, B {dB}");
            Assert.True(dA >= 0 && dB >= 0, "a shared state container must contaminate both streams (the test can fail)");
        }
        finally { kA.Dispose(); kB.Dispose(); shared.Dispose(); }
    }

    /// <summary>(c): a pooled slot (handle rewound to 0, state reset) carries nothing of the sequence before it.</summary>
    [SkippableFact]
    public void FinishedSlot_IsReusableWithCleanState()
    {
        using var f = Open();
        var soloB = Solo(f, f.B, 17);
        var (kv, st) = NewPair(f);
        try
        {
            Interleaved(f, [f.A], [P], [(kv, st)]);   // sequence A runs to its end on the slot
            kv.Rollback(0); st.Reset();               // what the scheduler does when it recycles a slot
            var got = Interleaved(f, [f.B], [17], [(kv, st)]);
            Assert.Equal(-1, FirstDifference(soloB, got[0]));
        }
        finally { kv.Dispose(); st.Dispose(); }
        // a freed slot's replacement (new buffers, possibly the same Vulkan handles): still clean
        var (kv2, st2) = NewPair(f);
        try { Assert.Equal(-1, FirstDifference(soloB, Interleaved(f, [f.B], [17], [(kv2, st2)])[0])); }
        finally { kv2.Dispose(); st2.Dispose(); }
    }

    /// <summary>RED ARM of (c): recycling the slot WITHOUT resetting its recurrent state leaks the previous sequence into the next.</summary>
    [SkippableFact]
    public void RecycledSlot_WithoutStateReset_LeaksThePreviousSequence()
    {
        using var f = Open();
        var soloB = Solo(f, f.B, 17);
        var (kv, st) = NewPair(f);
        try
        {
            Interleaved(f, [f.A], [P], [(kv, st)]);
            kv.Rollback(0);   // the reset is skipped
            var got = Interleaved(f, [f.B], [17], [(kv, st)]);
            Assert.True(FirstDifference(soloB, got[0]) >= 0, "a dirty recurrent state must change the next sequence's logits (the test can fail)");
        }
        finally { kv.Dispose(); st.Dispose(); }
    }

    [SkippableFact]
    public void SequenceState_BytesAndAdmission()
    {
        using var f = Open();
        var (kv, st) = NewPair(f);
        try
        {
            Interleaved(f, [f.A], [P], [(kv, st)]);
            long held = VulkanNemoChonkTransformerModel.HeldBytes(kv, st);
            _output.WriteLine($"held after a {Len}-token sequence: {held} B; predicted at ctx 1024: {f.Vk.SequenceStateBytes(1024)} B");
            Assert.True(held > 0 && held <= f.Vk.SequenceStateBytes(1024) + 1024, "a sequence inside the initial 1024-token capacity must hold no more than the prediction");
            // admission: a refused growth is a clean error, never a spill
            VulkanKvCache.GrowthAdmissionOverride = (_, _) => false;
            try { Assert.Throws<InvalidOperationException>(() => f.Vk.CreateSequenceState()); }
            finally { VulkanKvCache.GrowthAdmissionOverride = null; }
            Assert.True(f.Vk.AdmissibleSequences(1024, 8) >= 1);
        }
        finally { kv.Dispose(); st.Dispose(); }
    }
}
