using DotLLM.Core.Attention;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using DotLLM.Tests.Unit.Models;
using Xunit;
using Xunit.Abstractions;
using Cfg = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Cfg;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// The CUDA compacting sliding-window KV ring (#2414, docs/KV_CACHE.md "Muse Glimmer ring contract"). Every scenario runs the same
/// model twice, once over a compact cache (<c>2*(W-1+64)</c> rows per windowed layer, row base advancing) and once over a full
/// cache, and compares logits. The synthetic fixture has window 4, so a windowed layer holds 134 rows and positions past 268
/// wrap the buffer twice. Attention kernels are unchanged: they receive <c>positionOffset - base</c> and <c>seqKv - base</c>.
/// The rebased scalar attention and the dense decode v2 path run under ZLUDA; the flash/mma prefill and split-KV decode kernels
/// need an NVIDIA card (see the "3060" test filter in the PR: <c>Category=GPU&amp;Hardware=Cuda3060</c>).
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaMuseGlimmerRingKvTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-muse-ring-{Guid.NewGuid():N}");
    private const int Capacity = 2 * (4 - 1 + SlidingWindowRows.Margin);   // 134 rows for window 4

    public CudaMuseGlimmerRingKvTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }

    public void Dispose()
    {
        Reset();
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
    }

    private static void Reset()
    {
        CudaTransformerModel.MuseRowBaseMutant = false;
        CudaTransformerModel.MuseWindowMutant = false;
        CudaKvCache.CompactCopyMutant = false;
    }

    private static bool CudaPresent() { try { return CudaDevice.IsAvailable(); } catch { return false; } }

    private static unsafe float[] LastRow(ITensor logits)
    {
        int rows = logits.Shape[0], vocab = logits.Shape[1]; var row = new float[vocab];
        new ReadOnlySpan<float>((float*)logits.DataPointer + (long)(rows - 1) * vocab, vocab).CopyTo(row); return row;
    }

    private static int[] Tokens(int n)
    {
        var t = new int[n]; uint x = 0x2545F491;
        for (int i = 0; i < n; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; t[i] = 1 + (int)(x % 95); }
        return t;
    }

    private static double Max(float[] a, float[] b)
    {
        double d = 0; for (int i = 0; i < a.Length; i++) d = Math.Max(d, Math.Abs(a[i] - b[i])); return d;
    }

    private sealed class Rig : IDisposable
    {
        public readonly CudaTransformerModel Model; private readonly IDisposable _gguf;
        public readonly CudaKvCache Compact, Full;
        /// <summary>Armed only around the compact-cache forward, so a model-wide mutant leaves the full-cache control unmutated.</summary>
        public Action? ArmCompact, DisarmCompact;
        public Rig(string path, int maxLen)
        {
            var (m, g, _) = CudaModelLoader.LoadFromGguf(path);
            Model = (CudaTransformerModel)m; _gguf = g;
            Compact = (CudaKvCache)Model.CreateKvCache(maxLen);
            Full = new CudaKvCache(KvGeometry.FromConfig(Model.Config), maxLen);
        }
        public void Dispose() { Compact.Dispose(); Full.Dispose(); Model.Dispose(); _gguf.Dispose(); }

        /// <summary>Forward the same tokens over both caches; max |logit diff| of the last row.</summary>
        public double Step(int[] all, int from, int count)
        {
            var toks = all.AsSpan(from, count).ToArray(); var pos = Enumerable.Range(from, count).ToArray();
            ArmCompact?.Invoke();
            ITensor a0;
            try { a0 = Model.Forward(toks, pos, 0, Compact); } finally { DisarmCompact?.Invoke(); }
            using var a = a0;
            using var b = Model.Forward(toks, pos, 0, Full);
            return Max(LastRow(a), LastRow(b));
        }
    }

    private Rig NewRig(int maxLen)
    {
        var wts = MuseGlimmerGgufTests.BuildWeights(new Cfg());
        string path = Path.Combine(_scratch, $"muse-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, MuseGlimmerGgufTests.Serialize(wts));
        return new Rig(path, maxLen);
    }

    // Both runs execute the same kernels; the only difference is which rows are present, so the band is far tighter than the F16 parity band.
    private const double Band = 2e-3;
    private const double Separation = 1e-1;

    /// <summary>Prefill 40, then 380 single-token decode steps: three compactions, positions past 2*Capacity wrap the ring.</summary>
    private double RunDecodeScenario(Rig r, int[] toks)
    {
        double worst = r.Step(toks, 0, 40);
        for (int t = 40; t < toks.Length; t++) worst = Math.Max(worst, r.Step(toks, t, 1));
        return worst;
    }

    [SkippableFact]
    public void DecodeSteps_CompactEqualsFull_AcrossWraps()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var toks = Tokens(420);
        using var r = NewRig(448);
        double worst = RunDecodeScenario(r, toks);
        _out.WriteLine($"worst |compact - full| over 380 decode steps = {worst:E3}; bases: {string.Join(",", Enumerable.Range(0, 4).Select(l => r.Compact.BaseOf(l)))}");
        Assert.True(r.Compact.BaseOf(0) > 2 * Capacity, "the ring must have wrapped past 2x capacity");
        Assert.Equal(0, r.Compact.BaseOf(3));   // the global layer never compacts
        Assert.True(worst < Band, $"{worst:E3}");
    }

    [SkippableFact]
    public void OversizedChunk_GrowsTheBuffer_ThenDecodes()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var toks = Tokens(420);
        using var r = NewRig(448);
        double worst = r.Step(toks, 0, 300);              // one 300-row append > 134-row ring
        for (int t = 300; t < 420; t++) worst = Math.Max(worst, r.Step(toks, t, 1));
        Assert.True(worst < Band, $"{worst:E3}");
    }

    [SkippableFact]
    public void ChunkedPrefill_WithCompactions_EqualsFull()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var toks = Tokens(420);
        using var r = NewRig(448);
        double worst = 0;
        for (int from = 0; from < 420; from += 70) worst = Math.Max(worst, r.Step(toks, from, 70));
        Assert.True(worst < Band, $"{worst:E3}");
    }

    [SkippableFact]
    public void Rollback_InsideTheMargin_Works_AndPastItIsRefused()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var toks = Tokens(420);
        using var r = NewRig(448);
        double worst = r.Step(toks, 0, 40);
        for (int t = 40; t < 300; t++) worst = Math.Max(worst, r.Step(toks, t, 1));
        int baseNow = r.Compact.BaseOf(0);
        Assert.True(baseNow > 0);
        int inside = 300 - 8;                           // within the 64-row margin
        Assert.True(r.Compact.CanTruncateTo(inside));
        r.Compact.Rollback(inside); r.Full.Rollback(inside);
        for (int t = inside; t < 330; t++) worst = Math.Max(worst, r.Step(toks, t, 1));   // re-decode over the cut rows (spans a compaction)
        Assert.True(worst < Band, $"{worst:E3}");
        Assert.False(r.Compact.CanTruncateTo(10), "rows below the base are gone");
        Assert.True(r.Full.CanTruncateTo(10));
        r.Compact.Rollback(0); r.Full.Rollback(0);      // a full reset is always possible and re-bases to row 0
        Assert.Equal(0, r.Compact.BaseOf(0));
        Assert.True(r.Step(toks, 0, 40) < Band);
    }

    [SkippableFact]
    public void Ring_IsSmallerThanFull()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        using var r = NewRig(1024);
        Assert.True(r.Compact.DeviceBytes < r.Full.DeviceBytes, $"{r.Compact.DeviceBytes} vs {r.Full.DeviceBytes}");
    }

    [SkippableFact] public void Mutant_RowBaseNotApplied_Dies() => AssertDecodeMutantDies(() => CudaTransformerModel.MuseRowBaseMutant = true);
    [SkippableFact]
    public void Mutant_WindowOffByOne_Dies()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var toks = Tokens(420);
        try
        {
            using var r = NewRig(448);
            r.ArmCompact = () => CudaTransformerModel.MuseWindowMutant = true;   // the full-cache control stays unmutated
            r.DisarmCompact = () => CudaTransformerModel.MuseWindowMutant = false;
            double worst = RunDecodeScenario(r, toks);
            _out.WriteLine($"mutated worst |compact - full| = {worst:E3}");
            Assert.True(worst > Separation, $"mutant is not observable: {worst:E3}");
        }
        finally { Reset(); }
    }
    [SkippableFact] public void Mutant_CompactionCopyRangeOffByOne_Dies() => AssertDecodeMutantDies(() => CudaKvCache.CompactCopyMutant = true);

    private void AssertDecodeMutantDies(Action arm)
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var toks = Tokens(420);
        try
        {
            using var r = NewRig(448);
            arm();
            double worst = RunDecodeScenario(r, toks);
            _out.WriteLine($"mutated worst |compact - full| = {worst:E3}");
            Assert.True(worst > Separation, $"mutant is not observable: {worst:E3}");
        }
        finally { Reset(); }
    }
}
