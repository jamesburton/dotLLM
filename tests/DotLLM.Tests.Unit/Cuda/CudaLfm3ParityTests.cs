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
        Assert.True(worst < 1e-4, $"chunk {chunkRows} (cached {cached}) diverges from the single-chunk forward: {worst:E3}");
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
        foreach (var (n, rows) in splits)
            Assert.True(Lfm3LoraFixture.Worst(splits[5], rows).RelL2 < 1e-4, $"chunk {n} disagrees with chunk 5: chunking itself is not invariant");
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
