using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Core.Configuration;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models;
using Xunit;
using Xunit.Abstractions;
using Cfg = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Cfg;
using Ref = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Ref;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Muse Glimmer on the hybrid CPU/CUDA host (#2424, epic #2404): layers 0..N-1 on the GPU, the tail on the CPU, every split of the
/// synthetic 4-layer fixture against the CPU tests' independent double-precision reference. Hybrid mutants break one semantic on one half;
/// each must leave the parity band, which shows the split really runs that op on that half. The fixture's last layer is global (NoPE), so
/// every split puts a NoPE layer on the CPU; the GPU-half NoPE mutant uses a fixture whose FIRST layer is global.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaMuseGlimmerHybridTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-muse-hybrid-{Guid.NewGuid():N}");
    private const double Tol = 1e-1;          // F16 GPU half against the double reference (CUDA parity band, see CudaMuseGlimmerParityTests)
    private const double Separation = 1.0;

    public CudaMuseGlimmerHybridTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }

    public void Dispose()
    {
        Reset();
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
    }

    private static void Reset()
    {
        HybridTransformerModel.MuseCpuGateOffMutant = false;
        HybridTransformerModel.MuseGpuGateOffMutant = false;
        HybridTransformerModel.MuseCpuNopeAsRopeMutant = false;
        HybridTransformerModel.MuseGpuNopeAsRopeMutant = false;
        HybridTransformerModel.MuseHeadOrderMutant = false;
        HybridTransformerModel.MuseCpuGlobalWindowMutant = false;
        HybridTransformerModel.MuseHybridRowBaseMutant = false;
    }

    private static bool CudaPresent() { try { return CudaDevice.IsAvailable(); } catch { return false; } }

    private static unsafe float[] LastRow(ITensor logits)
    {
        int rows = logits.Shape[0], vocab = logits.Shape[1]; var row = new float[vocab];
        new ReadOnlySpan<float>((float*)logits.DataPointer + (long)(rows - 1) * vocab, vocab).CopyTo(row); return row;
    }

    private (IModel Model, Func<int, IKvCache> Kv, GgufFile Gguf) Load(MuseGlimmerGgufTests.W wts, int gpuLayers)
    {
        string path = Path.Combine(_scratch, $"muse-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, MuseGlimmerGgufTests.Serialize(wts));
        var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        Assert.True(GpuOffloadPlanner.SupportsPartialOffload(config.Architecture));
        var (m, kv) = CudaModelLoader.CreateForGpuLayers(gguf, config, gpuLayers, 0, ThreadingConfig.Auto, null, null, null, null);
        Assert.IsType<HybridTransformerModel>(m);
        return (m, kv!, gguf);
    }

    private float[] Prefill(MuseGlimmerGgufTests.W wts, int gpuLayers)
    {
        var prompt = MuseGlimmerGgufTests.Prompt;
        var (m, kv, gguf) = Load(wts, gpuLayers);
        using (gguf) using ((IDisposable)m)
        {
            using var cache = kv(prompt.Length + 8);
            using ITensor logits = m.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), 0, cache);
            return LastRow(logits);
        }
    }

    [SkippableTheory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void Split_PrefillMatchesReference(int gpuLayers)
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var wts = MuseGlimmerGgufTests.BuildWeights(new Cfg());
        double d = MuseGlimmerGgufTests.MaxAbsDiff(Prefill(wts, gpuLayers), MuseGlimmerGgufTests.Forward(wts, MuseGlimmerGgufTests.Prompt, new Ref()));
        _out.WriteLine($"gpuLayers={gpuLayers}: max|hybrid - reference| = {d:E3}");
        Assert.True(d < Tol, $"{d:E3}");
    }

    [SkippableFact]
    public void Split_DecodeWithKvCacheMatchesReference()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var wts = MuseGlimmerGgufTests.BuildWeights(new Cfg());
        var prompt = MuseGlimmerGgufTests.Prompt;
        var (m, kv, gguf) = Load(wts, 2);
        using (gguf) using ((IDisposable)m)
        {
            using var cache = kv(prompt.Length + 8);
            using (m.Forward(prompt[..8], Enumerable.Range(0, 8).ToArray(), 0, cache)) { }
            float[] last = [];
            for (int t = 8; t < prompt.Length; t++)
            {
                using ITensor lg = m.Forward(prompt.AsSpan(t, 1), [t], 0, cache);
                last = LastRow(lg);
            }
            double d = MuseGlimmerGgufTests.MaxAbsDiff(last, MuseGlimmerGgufTests.Forward(wts, prompt, new Ref()));
            _out.WriteLine($"max|hybrid decode - reference| = {d:E3}");
            Assert.True(d < Tol, $"{d:E3}");
        }
    }

    [SkippableFact] public void Mutant_CpuGateOff_Dies() => AssertDies(() => HybridTransformerModel.MuseCpuGateOffMutant = true, new Cfg(), 2);
    [SkippableFact] public void Mutant_GpuGateOff_Dies() => AssertDies(() => HybridTransformerModel.MuseGpuGateOffMutant = true, new Cfg(), 2);
    [SkippableFact] public void Mutant_CpuNopeAsRope_Dies() => AssertDies(() => HybridTransformerModel.MuseCpuNopeAsRopeMutant = true, new Cfg(), 2);
    [SkippableFact] public void Mutant_GpuNopeAsRope_Dies() => AssertDies(() => HybridTransformerModel.MuseGpuNopeAsRopeMutant = true, new Cfg { Sliding = [false, true, true, true] }, 2);
    [SkippableFact] public void Mutant_HeadOrder_Dies() => AssertDies(() => HybridTransformerModel.MuseHeadOrderMutant = true, new Cfg(), 2);
    [SkippableFact] public void Mutant_CpuGlobalWindow_Dies() => AssertDies(() => HybridTransformerModel.MuseCpuGlobalWindowMutant = true, new Cfg(), 2);

    private void AssertDies(Action arm, Cfg cfg, int gpuLayers)
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var wts = MuseGlimmerGgufTests.BuildWeights(cfg);
        var reference = MuseGlimmerGgufTests.Forward(wts, MuseGlimmerGgufTests.Prompt, new Ref());
        Assert.True(MuseGlimmerGgufTests.MaxAbsDiff(Prefill(wts, gpuLayers), reference) < Tol, "control: the unmutated split must match first");
        try
        {
            arm();
            double d = MuseGlimmerGgufTests.MaxAbsDiff(Prefill(wts, gpuLayers), reference);
            _out.WriteLine($"mutated max|hybrid - reference| = {d:E3}");
            Assert.True(d > Separation, $"mutant is not observable: {d:E3}");
        }
        finally { Reset(); }
    }

    // ── Ring KV on both halves (#2428) ──────────────────────────────────────────────────────────────────────────────────────────────
    // The same split model over a compact cache (GPU head: CudaKvCache ring; CPU tail: QuantizedKvCache ring) and a full-history cache. Window 4 makes
    // each windowed layer hold 2*(4-1+64) = 134 rows, so 420 positions wrap it. Both caches run the same kernels; only which rows exist differs.

    private const double RingBand = 2e-3;
    private const double RingSeparation = 1e-1;

    private static int[] Tokens(int n)
    {
        var t = new int[n]; uint x = 0x2545F491;
        for (int i = 0; i < n; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; t[i] = 1 + (int)(x % 95); }
        return t;
    }

    private sealed class RingRig : IDisposable
    {
        public readonly HybridTransformerModel Model; private readonly GgufFile _gguf;
        public readonly HybridKvCache Compact, Full;
        public Action? ArmCompact, DisarmCompact;
        public RingRig(Func<MuseGlimmerGgufTests.W, int, (IModel, Func<int, IKvCache>, GgufFile)> load, MuseGlimmerGgufTests.W wts, int gpuLayers, int maxLen)
        {
            var (m, _, g) = load(wts, gpuLayers);
            Model = (HybridTransformerModel)m; _gguf = g;
            Compact = Model.CreateKvCache(maxLen, compactWindows: true);
            Full = Model.CreateKvCache(maxLen, compactWindows: false);
        }
        public void Dispose() { Compact.Dispose(); Full.Dispose(); Model.Dispose(); _gguf.Dispose(); }

        public double Step(int[] all, int from, int count)
        {
            var toks = all.AsSpan(from, count).ToArray(); var pos = Enumerable.Range(from, count).ToArray();
            ArmCompact?.Invoke();
            ITensor a0;
            try { a0 = Model.Forward(toks, pos, 0, Compact); } finally { DisarmCompact?.Invoke(); }
            using var a = a0;
            using var b = Model.Forward(toks, pos, 0, Full);
            var ra = LastRow(a); var rb = LastRow(b); double d = 0;
            for (int i = 0; i < ra.Length; i++) d = Math.Max(d, Math.Abs(ra[i] - rb[i]));
            return d;
        }
    }

    private RingRig NewRing(int maxLen, int gpuLayers = 2)
        => new((w, n) => { var l = Load(w, n); return (l.Model, l.Kv, l.Gguf); }, MuseGlimmerGgufTests.BuildWeights(new Cfg { HeadDim = 32 }), gpuLayers, maxLen);

    private static double RunDecode(RingRig r, int[] toks)
    {
        double worst = r.Step(toks, 0, 40);
        for (int t = 40; t < toks.Length; t++) worst = Math.Max(worst, r.Step(toks, t, 1));
        return worst;
    }

    [SkippableFact]
    public void Ring_DecodeAcrossWraps_CompactEqualsFull_OnBothHalves()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var toks = Tokens(420);
        using var r = NewRing(448);
        double worst = RunDecode(r, toks);
        _out.WriteLine($"worst |compact - full| = {worst:E3}; GPU bases {r.Compact.GpuCache.BaseOf(0)},{r.Compact.GpuCache.BaseOf(1)}; CPU base {((IWindowedKvCache)r.Compact.CpuCache).RowBaseOf(0)}");
        Assert.True(r.Compact.GpuCache.BaseOf(0) > 2 * 134, "the GPU ring must have wrapped past 2x capacity");
        Assert.True(((IWindowedKvCache)r.Compact.CpuCache).RowBaseOf(0) > 2 * 134, "the CPU ring must have wrapped past 2x capacity");
        Assert.True(worst < RingBand, $"{worst:E3}");
    }

    [SkippableFact]
    public void Ring_OversizedChunk_ThenDecode_CompactEqualsFull()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var toks = Tokens(420);
        using var r = NewRing(448);
        double worst = r.Step(toks, 0, 300);
        for (int t = 300; t < 420; t++) worst = Math.Max(worst, r.Step(toks, t, 1));
        Assert.True(worst < RingBand, $"{worst:E3}");
    }

    [SkippableFact] public void Ring_Mutant_GpuRowBaseNotApplied_Dies() => AssertRingDies(r => { r.ArmCompact = () => HybridTransformerModel.MuseHybridRowBaseMutant = true; r.DisarmCompact = () => HybridTransformerModel.MuseHybridRowBaseMutant = false; });
    [SkippableFact] public void Ring_Mutant_CpuRowBaseNotApplied_Dies() => AssertRingDies(r => { r.ArmCompact = () => DotLLM.Cpu.Kernels.Attention.TestIgnoreRowBaseForTests(true); r.DisarmCompact = () => DotLLM.Cpu.Kernels.Attention.TestIgnoreRowBaseForTests(false); });

    private void AssertRingDies(Action<RingRig> arm)
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var toks = Tokens(420);
        try
        {
            using var r = NewRing(448);
            arm(r);
            double worst = RunDecode(r, toks);
            _out.WriteLine($"mutated worst |compact - full| = {worst:E3}");
            // A NaN is a detected difference (the mutant masks every key), but only because the unmutated arms are asserted finite and within RingBand by
            // Ring_DecodeAcrossWraps_CompactEqualsFull_OnBothHalves / Ring_OversizedChunk_ThenDecode_CompactEqualsFull (NaN < RingBand is false).
            Assert.True(double.IsNaN(worst) || worst > RingSeparation, $"mutant is not observable: {worst:E3}");
        }
        finally { Reset(); DotLLM.Cpu.Kernels.Attention.TestIgnoreRowBaseForTests(false); }
    }
}

public sealed class CudaMuseGlimmerHybridRingGateTests
{
    // CPU-only (#2428): the ring's CPU half is Q8_0, so a head_dim that is not a multiple of 32 must not select it. Without the gate the
    // CPU tail dequantized half blocks in Attention.ExecuteHeadGroup and FailFast-ed the testhost.
    [Theory]
    [InlineData(16, false)]
    [InlineData(48, false)]
    [InlineData(32, true)]
    [InlineData(128, true)]
    public void RingNeedsAQ8BlockPerHead(int headDim, bool expected)
        => Assert.Equal(expected, HybridTransformerModel.CanCompactMuseWindows(isMuse: true, compactRequested: true, headDim));

    [Fact]
    public void NonMuseOrNotRequested_NeverCompacts()
    {
        Assert.False(HybridTransformerModel.CanCompactMuseWindows(false, true, 128));
        Assert.False(HybridTransformerModel.CanCompactMuseWindows(true, false, 128));
    }
}

public sealed class QuantizedKvHeadDimGuardTests
{
    private static unsafe void CallAttention(int headDim, KvCacheDType dt)
    {
        var cache = new DotLLM.Engine.KvCache.QuantizedKvCache(KvGeometry.Uniform(1, 2, headDim), 8, dt, dt, windowSize: 0);
        int qd = 2 * headDim;
        var q = new float[qd]; var o = new float[qd];
        fixed (float* qp = q) fixed (float* op = o)
            DotLLM.Cpu.Kernels.Attention.Execute(qp, cache, 0, op, 1, 1, 2, 2, headDim, 0, null);
    }

    [Theory]
    [InlineData(16, KvCacheDType.Q8_0)]
    [InlineData(16, KvCacheDType.Q4_0)]
    [InlineData(48, KvCacheDType.Q8_0)]
    public void StraddlingHeadDim_IsRejectedOnTheCallingThread(int headDim, KvCacheDType dt)
    {
        var ex = Assert.Throws<ArgumentException>(() => CallAttention(headDim, dt));
        Assert.Contains("multiple of 32", ex.Message);
        Assert.Contains("head_dim", ex.Message);
    }

    [Fact]
    public void Mutant_GuardSkipped_NoHeadDimMessage()
    {
        DotLLM.Cpu.Kernels.Attention.TestSkipHeadDimGuardForTests(true);
        try
        {
            // The scalar cache constructor already refuses it; the attention guard is the second line for geometry-built caches.
            var ex = Record.Exception(() => CallAttention(16, KvCacheDType.Q8_0));
            Assert.True(ex is null || !ex.Message.Contains("head_dim"), "the mutant must not produce the guard's message");
        }
        finally { DotLLM.Cpu.Kernels.Attention.TestSkipHeadDimGuardForTests(false); }
    }
}

public sealed class QuantizedKvCtorHeadDimTests
{
    [Theory]
    [InlineData(16)]
    [InlineData(48)]
    public void ScalarCtor_RejectsAStraddlingHeadDim(int headDim)
    {
        // 2 kv heads x 16 = 32 and 2 x 48 = 96 are whole rows, so the per-row check alone would accept them.
        Assert.Throws<ArgumentException>(() => new DotLLM.Engine.KvCache.QuantizedKvCache(1, 2, headDim, 8, KvCacheDType.Q8_0, KvCacheDType.Q8_0, 0));
        Assert.Throws<ArgumentException>(() => DotLLM.Engine.KvCache.QuantizedKvCache.ValidateHeadDim(KvCacheDType.Q4_0, KvCacheDType.F32, headDim));
    }

    [Fact]
    public void ScalarCtor_AcceptsWholeBlockHeads_AndF32IsNotChecked()
    {
        using var c = new DotLLM.Engine.KvCache.QuantizedKvCache(1, 2, 32, 8, KvCacheDType.Q8_0, KvCacheDType.Q8_0, 0);
        DotLLM.Engine.KvCache.QuantizedKvCache.ValidateHeadDim(KvCacheDType.F32, KvCacheDType.F32, 16);
    }
}
