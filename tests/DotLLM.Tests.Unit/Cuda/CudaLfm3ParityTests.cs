using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Lfm3;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>CPU oracle + CUDA model pair loaded from the same synthetic <c>lfm3</c> checkpoint (issue #2169).</summary>
internal sealed unsafe class Lfm3CudaRig : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-lfm3-cuda-" + Guid.NewGuid().ToString("N"));
    private readonly GgufFile _cpuGguf, _cudaGguf;
    public ModelConfig Config { get; }
    public Lfm3TransformerModel Cpu { get; }
    public CudaLfm3TransformerModel Cuda { get; }
    public string FilePath { get; }

    public Lfm3CudaRig(byte[] gguf, string ptx)
    {
        Directory.CreateDirectory(_dir);
        FilePath = Path.Combine(_dir, "lfm3.gguf");
        File.WriteAllBytes(FilePath, gguf);
        _cpuGguf = GgufFile.Open(FilePath);
        Config = GgufModelConfigExtractor.Extract(_cpuGguf.Metadata);
        Cpu = Lfm3TransformerModel.LoadFromGguf(_cpuGguf, Config);
        _cudaGguf = GgufFile.Open(FilePath);
        var (model, _) = CudaModelLoader.CreateFromGguf(_cudaGguf, GgufModelConfigExtractor.Extract(_cudaGguf.Metadata), 0, ptx);
        Cuda = (CudaLfm3TransformerModel)model;
        // The stage-1 tmp default is BF16 since #2126 (docs/PRECISION.md E22), whose 2^-9 relative rounding is the size of the whole CUDA-vs-CPU error budget of a LoRA run (measured 3e-3 to 7e-3 on the
        // RTX 3060 against a 3e-3 bound). The tight parity comparisons therefore pin F32, as the Mamba-3 and Gemma 4 rigs do; the BF16 default has its own test (Bf16Tmp_StaysCloseToTheF32Default).
        // DOTLLM_LFM3_TEST_TMP=bf16 pins BF16 instead (a diagnostic arm: it must reproduce the BF16-sized errors, which is what shows the pin is what matters).
        Cuda.LoraTmpBf16Override = string.Equals(Environment.GetEnvironmentVariable("DOTLLM_LFM3_TEST_TMP"), "bf16", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>The CPU oracle over a fresh sequence: all-row logits of <paramref name="ids"/>, then one logit row per <paramref name="decode"/> token, each through a KV cache.</summary>
    public float[][] CpuRows(int[] ids, int[] decode)
    {
        using var kv = new SimpleKvCache(Cpu.AttentionLayerCount, Config.NumKvHeads, Config.HeadDim, ids.Length + decode.Length + 8);
        using var state = Cpu.CreateSequenceState()!;
        var rows = new List<float[]>();
        using (var t = Cpu.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, kv, (ISsmState)state))
            for (int r = 0; r < ids.Length; r++) rows.Add(Row(t, r));
        for (int i = 0; i < decode.Length; i++)
        {
            using var t = Cpu.Forward([decode[i]], [ids.Length + i], -1, kv, (ISsmState)state);
            rows.Add(Row(t, 0));
        }
        return rows.ToArray();
    }

    public static float[] Row(ITensor t, int row)
    {
        int v = t.Shape[1];
        return new ReadOnlySpan<float>((void*)(t.DataPointer + (nint)((long)row * v * 4)), v).ToArray();
    }

    public void Dispose()
    {
        Cuda.Dispose(); Cpu.Dispose(); _cpuGguf.Dispose(); _cudaGguf.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }
}

internal static class Lfm3CudaEnv
{
    public static bool Cuda() => OperatingSystem.IsWindows()
        ? NativeLibrary.TryLoad("nvcuda.dll", out nint h) && Free(h) && DeviceOk()
        : NativeLibrary.TryLoad("libcuda.so.1", out nint h2) && Free(h2) && DeviceOk();
    private static bool Free(nint h) { NativeLibrary.Free(h); return true; }
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static bool DeviceOk() => CudaDevice.IsAvailable();

    public static string? Ptx()
    {
        foreach (var d in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            string full = Path.GetFullPath(d);
            if (Directory.Exists(full) && File.Exists(Path.Combine(full, "lfm3.ptx")) && File.Exists(Path.Combine(full, "lfm2.ptx"))) return full;
        }
        return null;
    }

    public static void SkipUnlessReady(out string ptx)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        string? p = Ptx();
        Skip.If(p is null, "lfm3.ptx / lfm2.ptx not found (rebuild native/ptx)");
        ptx = p!;
    }

    public static int[] Ids(int count, int vocab, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => rng.Next(0, vocab)).ToArray();
    }

    public static (double RelL2, double Kl) Compare(float[] reference, float[] actual)
    {
        Assert.Equal(reference.Length, actual.Length);
        double num = 0, den = 0;
        for (int i = 0; i < reference.Length; i++) { double d = reference[i] - actual[i]; num += d * d; den += (double)reference[i] * reference[i]; }
        double[] lp = LogSoftmax(reference), lq = LogSoftmax(actual);
        double kl = 0;
        for (int i = 0; i < lp.Length; i++) kl += Math.Exp(lp[i]) * (lp[i] - lq[i]);
        return (Math.Sqrt(num / Math.Max(den, 1e-30)), kl);
    }

    private static double[] LogSoftmax(float[] x)
    {
        double max = x.Max(), sum = 0;
        foreach (float v in x) sum += Math.Exp(v - max);
        double lse = max + Math.Log(sum);
        return x.Select(v => v - lse).ToArray();
    }
}

/// <summary>
/// Whole-model parity of the CUDA LFM3 host (#2169) against the CPU oracle <c>Lfm3TransformerModel</c> on synthetic checkpoints (12 layers: 7 short-conv, 3 global and 2 sliding
/// attention layers, a 8-token window, a rope table that leaves half the global pairs rotating), plus the recurrent-state contract of #2032 (conv-state checkpoint / restore) and
/// mutants for the window, the global RoPE table and the sandwich norms.
/// <b>Not run on the dev host (no NVIDIA GPU): the RTX 3060 run is the evidence. All bounds are provisional until measured.</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaLfm3ParityTests
{
    // Provisional: F32 weights differ from the CPU only by F16 K/V storage and summation order; quantized weights add the F16 activation staging of the packed GEMV paths.
    private const double F32RelL2 = 3e-3, F32Kl = 3e-4, QuantRelL2 = 3e-2, QuantKl = 3e-3;
    private readonly ITestOutputHelper _out;
    public CudaLfm3ParityTests(ITestOutputHelper output) => _out = output;

    public static IEnumerable<object[]> Storage() =>
    [
        ["f32", QuantizationType.F32],
        ["f16", QuantizationType.F16],
        ["bf16", QuantizationType.BF16],
        ["q8_0", QuantizationType.Q8_0],
        ["q4_0", QuantizationType.Q4_0],
    ];

    private static byte[] Fixture(QuantizationType qt = QuantizationType.F32) => SyntheticLfm3Gguf.Build(SyntheticLfm3Gguf.Tiny, qt);

    /// <summary>Prefill (all rows) then single-token decode steps through the KV handle, against the CPU oracle, for every weight storage type.</summary>
    [SkippableTheory]
    [MemberData(nameof(Storage))]
    public void PrefillThenDecode_MatchesCpuOracle(string name, QuantizationType qt)
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(qt), ptx);
        int V = rig.Config.VocabSize, T = 37;
        var ids = Lfm3CudaEnv.Ids(T, V, seed: 11);
        int[] decode = [5, 17, 3, 29, 41, 7];
        var cpuRows = rig.CpuRows(ids, decode);
        // The CPU oracle quantizes ACTIVATIONS to int8 for its Q8_0 / Q4_0 matmuls. The CUDA Q8_0 path does not (F16 activation staging), so it is compared with the F32-decoded control: an F32 CPU
        // model over exactly the Q8_0 file's decoded weights (the CPU Q8_0 oracle itself sits 0.19 relL2 from that control on this fixture, Lfm3QuantReferenceTests). The CUDA Q4_0 path quantizes
        // activations to Q8_1 like the CPU, so the CPU quantized model is its reference. The other reference is printed for both.
        float[][]? control = null;
        if (qt is QuantizationType.Q8_0 or QuantizationType.Q4_0)
        {
            using var c = new Lfm3CpuFixtureModel(SyntheticLfm3Gguf.RoundTripEdit(qt));
            control = Lfm3LoraFixture.CpuRows(c.Model, null, ids, decode);
        }
        var cpu = qt == QuantizationType.Q8_0 ? control! : cpuRows;
        var kv = rig.Cuda.CreateKvCache(rig.Config.MaxSequenceLength);
        bool f32 = qt == QuantizationType.F32;
        double relBound = f32 ? F32RelL2 : QuantRelL2, klBound = f32 ? F32Kl : QuantKl;
        if (qt == QuantizationType.Q4_0)
        {
            // Q4_0 quantizes the activations to Q8_1 on BOTH sides with the same formulation (round-half-even, d = amax / 127, d and s rounded to F16 separately), so the two models see
            // the same int8 grid, and any upstream drift (F16 K/V, summation order: ~6e-4 here) lands on a rounding boundary in a few percent of the values and is digitised into whole
            // LSBs. RTX 3060 on 25d4441b: CUDA vs CPU oracle 6.1e-2 / KL 5.2e-4 while the oracle sits 1.87e-1 / 4.3e-3 from the F32-decoded control. So the bound is relative to the
            // oracle's own noise floor measured in the same run: CUDA must be a closer sibling of the oracle than the oracle is of the ideal-activation answer (half the relL2, a quarter of the KL).
            var floor = Lfm3LoraFixture.Worst(control!, cpuRows);
            relBound = 0.5 * floor.RelL2; klBound = 0.25 * floor.Kl;
            _out.WriteLine($"{name}: oracle noise floor (CPU {qt} vs F32-decoded control) relL2 {floor.RelL2:E3}, KL {floor.Kl:E3}; bounds {relBound:E3} / {klBound:E3}");
        }
        var cudaRows = new List<float[]>();

        double worstRel = 0, worstKl = 0;
        using (var g = rig.Cuda.Forward(ids, Enumerable.Range(0, T).ToArray(), -1, kv, lastTokenLogitsOnly: false))
        {
            Assert.Equal(T, g.Shape[0]);
            for (int r = 0; r < T; r++)
            {
                cudaRows.Add(Lfm3CudaRig.Row(g, r));
                var (rel, kl) = Lfm3CudaEnv.Compare(cpu[r], cudaRows[r]);
                worstRel = Math.Max(worstRel, rel); worstKl = Math.Max(worstKl, kl);
            }
        }
        for (int i = 0; i < decode.Length; i++)
        {
            using var g = rig.Cuda.Forward([decode[i]], [T + i], -1, kv, lastTokenLogitsOnly: false);
            cudaRows.Add(Lfm3CudaRig.Row(g, 0));
            var (rel, kl) = Lfm3CudaEnv.Compare(cpu[T + i], cudaRows[T + i]);
            worstRel = Math.Max(worstRel, rel); worstKl = Math.Max(worstKl, kl);
        }
        if (control is not null)
        {
            var vsQuantCpu = Lfm3LoraFixture.Worst(cpuRows, cudaRows.ToArray());
            var vsControl = Lfm3LoraFixture.Worst(control, cudaRows.ToArray());
            var cpuVsControl = Lfm3LoraFixture.Worst(control, cpuRows);
            _out.WriteLine($"{name}: CUDA vs CPU {qt} oracle relL2 {vsQuantCpu.RelL2:E3} KL {vsQuantCpu.Kl:E3}; CUDA vs F32-decoded control relL2 {vsControl.RelL2:E3} KL {vsControl.Kl:E3}; CPU {qt} oracle vs control relL2 {cpuVsControl.RelL2:E3} KL {cpuVsControl.Kl:E3}");
        }
        _out.WriteLine($"{name}: worst relL2 {worstRel:E3} (bound {relBound:E1}), worst KL {worstKl:E3} (bound {klBound:E1}) over {T} prefill rows + {decode.Length} decode steps");
        Assert.True(worstRel < relBound && worstKl < klBound, $"{name}: relL2 {worstRel:E3}, KL {worstKl:E3}");
        Assert.Equal(T + decode.Length, kv.CurrentLength);
    }

    /// <summary>The internal chunk loop is exact: chunks of 5 / 7 / 13 rows (split points inside the conv window and across the sliding window) equal the single-chunk forward, cached and uncached.</summary>
    [SkippableTheory]
    [InlineData(5, true)]
    [InlineData(7, true)]
    [InlineData(13, true)]
    [InlineData(5, false)]
    [InlineData(13, false)]
    public void ChunkedForward_EqualsSingleChunk(int chunkRows, bool cached)
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        int T = 60, V = rig.Config.VocabSize;
        var ids = Lfm3CudaEnv.Ids(T, V, seed: 23);
        var pos = Enumerable.Range(0, T).ToArray();
        float[][] Run(int rows)
        {
            rig.Cuda.ChunkRows = rows;
            using var t = cached ? rig.Cuda.Forward(ids, pos, -1, rig.Cuda.CreateKvCache(128), lastTokenLogitsOnly: false) : rig.Cuda.Forward(ids, pos, -1, null, lastTokenLogitsOnly: false);
            return Enumerable.Range(0, T).Select(r => Lfm3CudaRig.Row(t, r)).ToArray();
        }
        var whole = Run(512); var split = Run(chunkRows);
        double worst = 0;
        for (int r = 0; r < T; r++) worst = Math.Max(worst, Lfm3CudaEnv.Compare(whole[r], split[r]).RelL2);
        _out.WriteLine($"chunk {chunkRows} cached={cached}: worst relL2 {worst:E3}");
        // Bound derived from the F16 K/V step, not from F32 rounding: the stored K/V rows are F16, so ULP-level drift between two row-count classes of a cuBLAS kernel (~1e-7 to 1e-6, measured on the
        // RTX 3060: row 0 of every projection differs by 2e-8 .. 1.1e-7 across row counts) flips an F16 rounding in a few elements, and each flip moves an element by one F16 step, a relative
        // 2^-11 .. 2^-10 (4.9e-4 .. 9.8e-4) of that element. Logits move by at most about one step of the attention output, so the bound is 2^-10 = 9.8e-4. Measured 3.284e-4 (RTX 3060, 25d4441b).
        // A real chunk-boundary error is O(1e-2 .. 1) (ChunkedForward_BoundaryMutants_AreCaught). Provisional until the stored-F16 tap shows exact one-ulp flips.
        const double F16StepBound = 1.0 / 1024;
        Assert.True(worst < F16StepBound, $"chunk {chunkRows} (cached {cached}) diverges from the single-chunk forward: {worst:E3} (bound {F16StepBound:E2})");
    }

    /// <summary>
    /// Localises the chunk-vs-single-chunk divergence (3.284e-4, identical in every ChunkedForward case on the RTX 3060, #2191) instead of asserting a bound: the single chunk twice (determinism),
    /// every split against every other split (is chunking itself invariant?), per-row error against the single chunk (does it start at a row, a boundary or everywhere?), the same comparison with
    /// last-row-only logits (is the hidden state fine and only the all-row head GEMM different?), and the CPU oracle for all of them. Asserts only what must hold regardless of the cause: the single
    /// chunk is deterministic and the splits agree with each other to rounding.
    /// </summary>
    [SkippableFact]
    public void ChunkedForward_Diagnosis()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        int T = 60, V = rig.Config.VocabSize;
        var ids = Lfm3CudaEnv.Ids(T, V, seed: 23);
        var pos = Enumerable.Range(0, T).ToArray();
        float[][] Run(int rows, bool lastOnly = false)
        {
            rig.Cuda.ChunkRows = rows;
            using var t = rig.Cuda.Forward(ids, pos, -1, rig.Cuda.CreateKvCache(128), lastTokenLogitsOnly: lastOnly);
            return Enumerable.Range(0, t.Shape[0]).Select(r => Lfm3CudaRig.Row(t, r)).ToArray();
        }
        var whole1 = Run(512); var whole2 = Run(512);
        var cpu = rig.CpuRows(ids, []);
        bool deterministic = Lfm3LoraFixture.BitEqual(whole1, whole2);
        var splits = new[] { 5, 7, 13, 30 }.ToDictionary(n => n, n => Run(n));
        _out.WriteLine($"single chunk run twice bit-identical: {deterministic}; single chunk vs CPU relL2 {Lfm3LoraFixture.Worst(cpu, whole1).RelL2:E3}");
        foreach (var (n, rows) in splits)
        {
            var vsWhole = Lfm3LoraFixture.Worst(whole1, rows);
            int firstBad = -1, worstRow = 0; double worst = 0;
            for (int r = 0; r < T; r++)
            {
                double e = Lfm3LoraFixture.Compare(whole1[r], rows[r]).RelL2;
                if (e > 1e-5 && firstBad < 0) firstBad = r;
                if (e > worst) { worst = e; worstRow = r; }
            }
            _out.WriteLine($"chunk {n}: vs single chunk relL2 {vsWhole.RelL2:E3} (first row > 1e-5: {firstBad}, worst row {worstRow} = {worst:E3}); vs CPU {Lfm3LoraFixture.Worst(cpu, rows).RelL2:E3}; bit-identical to chunk 5: {Lfm3LoraFixture.BitEqual(splits[5], rows)}");
        }
        var wholeLast = Run(512, lastOnly: true); var splitLast = Run(5, lastOnly: true);
        _out.WriteLine($"last-row-only logits, single chunk vs chunk 5: relL2 {Lfm3CudaEnv.Compare(wholeLast[0], splitLast[0]).RelL2:E3} (all-row run, last row: {Lfm3CudaEnv.Compare(whole1[T - 1], splits[5][T - 1]).RelL2:E3})");
        Assert.True(deterministic, "the single-chunk forward is not deterministic: it differs from itself");
        // RTX 3060 on 25d4441b: chunks 5, 7, 13 are bit-identical to each other, chunk 30 is bit-identical to the single chunk and differs from chunk 5 from row 0 on: the forward depends on the
        // row-count CLASS of a kernel, not on chunk boundaries. ChunkedForward_FirstDivergentStage_OfRowZero and CudaLfm3GemmRowCountTests localise it; only the within-class identities are asserted here.
        Assert.True(Lfm3LoraFixture.BitEqual(splits[5], splits[7]) && Lfm3LoraFixture.BitEqual(splits[5], splits[13]), "chunks 5, 7 and 13 are no longer identical to each other");
        Assert.True(Lfm3LoraFixture.Worst(whole1, splits[30]).RelL2 < 1e-6, "chunk 30 no longer equals the single chunk");
    }

    /// <summary>
    /// Finds the first pipeline stage at which ROW 0 (which depends on no other row) differs between a small chunk (5 rows) and a large one (30 / 60 rows), by tapping the F32 activations after
    /// every stage of the first chunk (<see cref="CudaLfm3TransformerModel.StageTap"/>). The comparison pairs that must be identical (5 vs 13, 30 vs 60) and the pair that is not (5 vs 30) are
    /// printed with the stage names in execution order. Diagnosis only; asserts that the two "must be identical" pairs are.
    /// </summary>
    [SkippableFact]
    public void ChunkedForward_FirstDivergentStage_OfRowZero()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        int T = 60;
        var ids = Lfm3CudaEnv.Ids(T, rig.Config.VocabSize, seed: 23);
        var pos = Enumerable.Range(0, T).ToArray();
        List<(string Stage, float[] Row0)> Capture(int chunkRows)
        {
            var taps = new List<(string, float[])>();
            int firstChunk = Math.Min(T, chunkRows);
            rig.Cuda.ChunkRows = chunkRows;
            rig.Cuda.StageTap = (stage, firstPos, data) => { if (firstPos == 0) taps.Add((stage, data.AsSpan(0, data.Length / firstChunk).ToArray())); };
            using (rig.Cuda.Forward(ids, pos, -1, rig.Cuda.CreateKvCache(128), lastTokenLogitsOnly: true)) { }
            rig.Cuda.StageTap = null;
            return taps;
        }
        var c5 = Capture(5); var c13 = Capture(13); var c30 = Capture(30); var c60 = Capture(60);
        double Diff(float[] a, float[] b) { double m = 0, sc = 1e-30; for (int i = 0; i < a.Length; i++) { m = Math.Max(m, Math.Abs(a[i] - b[i])); sc = Math.Max(sc, Math.Abs(a[i])); } return m / sc; }
        _out.WriteLine($"stages tapped: {c5.Count}");
        int printed = 0; string? firstBad = null;
        for (int i = 0; i < c5.Count; i++)
        {
            double d = Diff(c5[i].Row0, c30[i].Row0);
            if (d > 1e-6 && firstBad is null) firstBad = c5[i].Stage;
            if (firstBad is not null && printed++ < 14) _out.WriteLine($"  {c5[i].Stage}: row 0, chunk 5 vs chunk 30 max rel diff {d:E3}; chunk 5 vs 13 {Diff(c5[i].Row0, c13[i].Row0):E3}; chunk 30 vs 60 {Diff(c30[i].Row0, c60[i].Row0):E3}");
        }
        _out.WriteLine($"first stage where row 0 differs (> 1e-6) between chunk 5 and chunk 30: {firstBad ?? "none"}");
        // Stored F16 K/V rows (raw bit patterns): do the two runs differ by exactly one F16 ulp in some elements, and in how many?
        int f16Stages = 0, f16Differing = 0, maxUlp = 0, total = 0;
        for (int i = 0; i < c5.Count; i++)
        {
            if (!c5[i].Stage.EndsWith("_f16", StringComparison.Ordinal)) continue;
            f16Stages++;
            int diff = 0, mx = 0;
            for (int e = 0; e < c5[i].Row0.Length; e++)
            {
                int d = Math.Abs((int)c5[i].Row0[e] - (int)c30[i].Row0[e]);
                if (d != 0) { diff++; mx = Math.Max(mx, d); }
            }
            total += c5[i].Row0.Length; f16Differing += diff; maxUlp = Math.Max(maxUlp, mx);
            if (diff > 0) _out.WriteLine($"  {c5[i].Stage}: {diff} of {c5[i].Row0.Length} stored F16 elements of row 0 differ between chunk 5 and chunk 30 (max raw-bit distance {mx} ulp)");
        }
        _out.WriteLine($"stored F16 K/V, row 0, {f16Stages} stages: {f16Differing} of {total} elements differ, max distance {maxUlp} ulp (an F16 rounding flip is exactly 1)");
        for (int i = 0; i < c5.Count; i++)
        {
            Assert.True(Diff(c5[i].Row0, c13[i].Row0) < 1e-6, $"{c5[i].Stage}: chunk 5 and 13 differ");
            Assert.True(Diff(c30[i].Row0, c60[i].Row0) < 1e-6, $"{c30[i].Stage}: chunk 30 and 60 differ");
        }
    }

    /// <summary>
    /// A real chunk-boundary defect must fail the chunked comparison by a wide margin (so the F16-step bound above cannot hide one): a lost conv carry-over (the state zeroed at every chunk start after
    /// the first) and a K/V append misindexed by one row. Passes only when each mutant is caught.
    /// </summary>
    [SkippableFact]
    public void ChunkedForward_BoundaryMutants_AreCaught()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        foreach (var mutant in new[] { CudaLfm3TransformerModel.Lfm3Mutant.DropConvCarry, CudaLfm3TransformerModel.Lfm3Mutant.KvOffByOne })
        {
            using var rig = new Lfm3CudaRig(Fixture(), ptx);
            int T = 60;
            var ids = Lfm3CudaEnv.Ids(T, rig.Config.VocabSize, seed: 23);
            var pos = Enumerable.Range(0, T).ToArray();
            float[][] Run(int rows)
            {
                rig.Cuda.ChunkRows = rows;
                using var t = rig.Cuda.Forward(ids, pos, -1, rig.Cuda.CreateKvCache(128), lastTokenLogitsOnly: false);
                return Enumerable.Range(0, T).Select(r => Lfm3CudaRig.Row(t, r)).ToArray();
            }
            var whole = Run(512);
            double control = Lfm3LoraFixture.Worst(whole, Run(7)).RelL2;
            rig.Cuda.Mutation = mutant;
            double deviation = Lfm3LoraFixture.Worst(whole, Run(7)).RelL2;
            rig.Cuda.Mutation = CudaLfm3TransformerModel.Lfm3Mutant.None;
            _out.WriteLine($"mutant {mutant}: chunk 7 vs single chunk relL2 {deviation:E3} (correct host {control:E3}, bound {1.0 / 1024:E2})");
            Assert.True(deviation > 10.0 / 1024, $"mutant {mutant} was NOT caught: {deviation:E3}");
        }
    }

    /// <summary>A prompt split at a non-aligned point equals the single-shot prompt: the conv state and the F16 history carry across calls.</summary>
    [SkippableTheory]
    [InlineData(3)]
    [InlineData(10)]
    [InlineData(1)]
    public void SplitPrefill_EqualsSingleShot(int firstChunk)
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        int T = 50, V = rig.Config.VocabSize;
        var ids = Lfm3CudaEnv.Ids(T, V, seed: 17);
        using var whole = rig.Cuda.Forward(ids, Enumerable.Range(0, T).ToArray(), -1, rig.Cuda.CreateKvCache(128), lastTokenLogitsOnly: true);
        var kv = rig.Cuda.CreateKvCache(128);
        using (rig.Cuda.Forward(ids.AsSpan(0, firstChunk), Enumerable.Range(0, firstChunk).ToArray(), -1, kv, lastTokenLogitsOnly: true)) { }
        using var tail = rig.Cuda.Forward(ids.AsSpan(firstChunk), Enumerable.Range(firstChunk, T - firstChunk).ToArray(), -1, kv, lastTokenLogitsOnly: true);
        var (rel, _) = Lfm3CudaEnv.Compare(Lfm3CudaRig.Row(whole, 0), Lfm3CudaRig.Row(tail, 0));
        _out.WriteLine($"split at {firstChunk}: relL2 {rel:E3}");
        Assert.True(rel < 1e-4, $"split prefill diverges from single-shot: {rel:E3}");
    }

    /// <summary>An uncached window equals the cached forward of the same tokens.</summary>
    [SkippableFact]
    public void UncachedWindow_EqualsCached()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        int T = 45;
        var ids = Lfm3CudaEnv.Ids(T, rig.Config.VocabSize, seed: 5);
        var pos = Enumerable.Range(0, T).ToArray();
        using var cached = rig.Cuda.Forward(ids, pos, -1, rig.Cuda.CreateKvCache(128), lastTokenLogitsOnly: false);
        using var uncached = rig.Cuda.Forward(ids, pos, -1, null, lastTokenLogitsOnly: false);
        for (int r = 0; r < T; r++)
            Assert.True(Lfm3CudaEnv.Compare(Lfm3CudaRig.Row(cached, r), Lfm3CudaRig.Row(uncached, r)).RelL2 < 1e-5, $"row {r}: cached and uncached windows differ");
    }

    /// <summary>A forward at position 0 starts a new sequence (conv state reset, with or without a KV handle): B after A equals B alone.</summary>
    [SkippableFact]
    public void PositionZero_ResetsTheConvState()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        using var other = new Lfm3CudaRig(Fixture(), ptx);
        var a = Lfm3CudaEnv.Ids(40, rig.Config.VocabSize, seed: 1); var b = Lfm3CudaEnv.Ids(25, rig.Config.VocabSize, seed: 2);
        using (rig.Cuda.Forward(a, Enumerable.Range(0, a.Length).ToArray(), -1, rig.Cuda.CreateKvCache(128), lastTokenLogitsOnly: true)) { }
        using var afterA = rig.Cuda.Forward(b, Enumerable.Range(0, b.Length).ToArray(), -1, rig.Cuda.CreateKvCache(128), lastTokenLogitsOnly: true);
        using var alone = other.Cuda.Forward(b, Enumerable.Range(0, b.Length).ToArray(), -1, other.Cuda.CreateKvCache(128), lastTokenLogitsOnly: true);
        Assert.Equal(Lfm3CudaRig.Row(alone, 0), Lfm3CudaRig.Row(afterA, 0));
    }

    /// <summary>
    /// #2032: checkpoint, a speculative forward, KV rollback + restore, then the same tokens again: bit-identical logits. The control shows the checkpoint is what makes it so: a rollback
    /// WITHOUT the restore (the defect #2032 describes on the other hosts) leaves the conv state advanced and changes the logits.
    /// </summary>
    [SkippableFact]
    public void CheckpointRestore_RollsBackTheConvState_AndTheControlWithoutItDoesNot()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        var m = rig.Cuda;
        Assert.True(((IModel)m).SupportsRecurrentStateCheckpoint);
        Assert.Null(DotLLM.Engine.SpeculationSupport.TargetBlocker(m));
        int V = rig.Config.VocabSize, N = 27;
        var ids = Lfm3CudaEnv.Ids(N + 9, V, seed: 31);
        var kv = m.CreateKvCache(128);
        using (m.Forward(ids.AsSpan(0, N), Enumerable.Range(0, N).ToArray(), -1, kv, lastTokenLogitsOnly: true)) { }
        var ckpt = m.CheckpointRecurrentState();
        Assert.NotNull(ckpt);
        float[] first;
        using (var r1 = m.Forward(ids.AsSpan(N, 9), Enumerable.Range(N, 9).ToArray(), -1, kv, lastTokenLogitsOnly: true)) first = Lfm3CudaRig.Row(r1, 0);

        kv.Rollback(N);                       // roll back the attention history by position only
        float[] noRestore;
        using (var r2 = m.Forward(ids.AsSpan(N, 9), Enumerable.Range(N, 9).ToArray(), -1, kv, lastTokenLogitsOnly: true)) noRestore = Lfm3CudaRig.Row(r2, 0);
        Assert.NotEqual(first, noRestore);    // control: without restoring the conv state the replay differs

        kv.Rollback(N);
        m.RestoreRecurrentState(ckpt);
        float[] second;
        using (var r3 = m.Forward(ids.AsSpan(N, 9), Enumerable.Range(N, 9).ToArray(), -1, kv, lastTokenLogitsOnly: true)) second = Lfm3CudaRig.Row(r3, 0);
        Assert.Equal(first, second);
        (ckpt as IDisposable)?.Dispose();
        Assert.Equal((long)7 * 3 * rig.Config.HiddenSize * sizeof(float), m.RecurrentStateCheckpointBytes);   // 7 conv layers x (L_cache - 1) rows x hidden F32
    }

    /// <summary>Mutants must each break CPU parity: sliding layers ignoring their window, global layers using the local RoPE table, and dropping the sandwich post-norms.</summary>
    [SkippableTheory]
    [InlineData(1)]   // Lfm3Mutant.SlidingAsGlobal
    [InlineData(2)]   // Lfm3Mutant.GlobalRopeAsLocal
    [InlineData(3)]   // Lfm3Mutant.NoPostNorms
    public void Mutants_BreakParity(int mutantId)
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        rig.Cuda.Mutation = (CudaLfm3TransformerModel.Lfm3Mutant)mutantId;
        int T = 45;
        var ids = Lfm3CudaEnv.Ids(T, rig.Config.VocabSize, seed: 9);
        var cpu = rig.CpuRows(ids, []);
        using var g = rig.Cuda.Forward(ids, Enumerable.Range(0, T).ToArray(), -1, rig.Cuda.CreateKvCache(128), lastTokenLogitsOnly: false);
        double worst = 0;
        for (int r = 0; r < T; r++) worst = Math.Max(worst, Lfm3CudaEnv.Compare(cpu[r], Lfm3CudaRig.Row(g, r)).RelL2);
        _out.WriteLine($"mutant {(CudaLfm3TransformerModel.Lfm3Mutant)mutantId}: worst relL2 {worst:E3}");
        Assert.True(worst > 10 * F32RelL2, $"mutant {(CudaLfm3TransformerModel.Lfm3Mutant)mutantId} survived: relL2 {worst:E3}");
    }

    /// <summary>More than one sequence in a ForwardBatch is refused by name (one model-owned recurrent state); a single request works.</summary>
    [SkippableFact]
    public void ForwardBatch_OneSequenceWorks_SeveralAreRefusedByName()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        var ids = Lfm3CudaEnv.Ids(12, rig.Config.VocabSize, seed: 4);
        var req = () => new SequenceForwardRequest { TokenIds = ids, Positions = Enumerable.Range(0, ids.Length).ToArray(), KvCache = rig.Cuda.CreateKvCache(64), LastTokenLogitsOnly = true };
        using (var one = ((IModel)rig.Cuda).ForwardBatch([req()], -1)[0]) Assert.Equal(1, one.Shape[0]);
        var ex = Assert.Throws<NotSupportedException>(() => ((IModel)rig.Cuda).ForwardBatch([req(), req()], -1));
        Assert.Contains("one model-owned recurrent sequence", ex.Message);
    }

    /// <summary>Reports the per-component device bytes for the PR table (no assertion beyond sanity).</summary>
    [SkippableFact]
    public void VramBreakdown_IsReported()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(QuantizationType.Q8_0), ptx);
        var kv = rig.Cuda.CreateKvCache(128);
        using (rig.Cuda.Forward(Lfm3CudaEnv.Ids(40, rig.Config.VocabSize, 1), Enumerable.Range(0, 40).ToArray(), -1, kv, lastTokenLogitsOnly: true)) { }
        _out.WriteLine($"weights+conv state {rig.Cuda.DeviceWeightBytes:N0} B; F16 K/V ({kv.MaxLength} tokens) {rig.Cuda.KvBytes:N0} B; scratch+K/V {rig.Cuda.ComputeMemoryBytes:N0} B; conv checkpoint {rig.Cuda.RecurrentStateCheckpointBytes:N0} B");
        Assert.True(rig.Cuda.DeviceWeightBytes > 0 && rig.Cuda.KvBytes > 0);
    }
}
