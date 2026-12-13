using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>CPU oracle + CUDA model pair loaded from the same random-weight <c>qwen4exp</c> checkpoint (issue #2168).</summary>
internal sealed unsafe class Q4eCudaRig : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-cuda-" + Guid.NewGuid().ToString("N"));
    private readonly GgufFile _cpuGguf;
    public ModelConfig Config { get; }
    public Qwen4ExpTransformerModel Cpu { get; }
    public string FilePath { get; }

    /// <summary>The CPU oracle for <paramref name="gguf"/>; the CUDA side is loaded explicitly with <see cref="LoadCuda"/>.</summary>
    public Q4eCudaRig(byte[] gguf)
    {
        Directory.CreateDirectory(_dir);
        FilePath = Path.Combine(_dir, "q4e.gguf");
        File.WriteAllBytes(FilePath, gguf);
        var (cpu, cg, config) = ModelLoader.LoadFromGguf(FilePath);
        _cpuGguf = cg; Cpu = (Qwen4ExpTransformerModel)cpu; Config = config;
    }

    /// <summary>The same checkpoint on CUDA at an explicit precision (the loader reads <c>DOTLLM_Q4E_CUDA_PRECISION</c>; tests need both arms in one process).</summary>
    public static CudaQwen3MoeHybridTransformerModel LoadCuda(string path, string ptx, CudaQwen4ExpPrecision precision, out GgufFile gguf,
        DotLLM.Core.Moe.MoeOffloadOptions? moeOffload = null)
    {
        gguf = GgufFile.Open(path);
        return CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(gguf, GgufModelConfigExtractor.Extract(gguf.Metadata), precision, 0, ptx, moeOffload);
    }

    public static float[] Row(ITensor t, int row)
    {
        int v = t.Shape[1];
        return new ReadOnlySpan<float>((void*)(t.DataPointer + (nint)((long)row * v * 4)), v).ToArray();
    }

    public void Dispose()
    {
        Cpu.Dispose(); _cpuGguf.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }
}

/// <summary>Skip helpers shared by the Qwen4-Exp CUDA test classes.</summary>
internal static class Q4eCudaEnv
{
    public static bool Cuda() => OperatingSystem.IsWindows()
        ? NativeLibrary.TryLoad("nvcuda.dll", out nint h) && Free(h) && DeviceOk()
        : NativeLibrary.TryLoad("libcuda.so.1", out nint h2) && Free(h2) && DeviceOk();
    private static bool Free(nint h) { NativeLibrary.Free(h); return true; }
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static bool DeviceOk() => CudaDevice.IsAvailable();

    public static string? Ptx()
    {
        // DOTLLM_Q4E_PTX_DIR: a directory holding a (mutated) qwen4exp.ptx, for the kernel-mutant runs of "Prove the Test Can Fail" (no rebuild of the managed side).
        string? over = Environment.GetEnvironmentVariable("DOTLLM_Q4E_PTX_DIR");
        if (!string.IsNullOrEmpty(over)) return File.Exists(Path.Combine(over, "qwen4exp.ptx")) ? over : null;
        foreach (var d in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            string full = Path.GetFullPath(d);
            if (Directory.Exists(full) && File.Exists(Path.Combine(full, "qwen4exp.ptx"))) return full;
        }
        return null;
    }

    public static void SkipUnlessReady(out string ptx)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        string? p = Ptx();
        Skip.If(p is null, "qwen4exp.ptx not found (rebuild native/ptx)");
        ptx = p!;
    }
}

/// <summary>
/// Whole-model parity of the CUDA Qwen4-Exp host (#2168) against the CPU oracle <c>Qwen4ExpTransformerModel</c> on random-weight checkpoints
/// (<c>Qwen4ExpRandomGguf</c>, the same fixtures the Vulkan host is checked with: 2 GDN key heads vs 4 value heads, 4 query heads over 2 KV heads, 3 indexer
/// heads). Two precision arms: <see cref="CudaQwen4ExpPrecision.Reference"/> (F32 residual / indexer state, isolates logic errors) and the shipping
/// <see cref="CudaQwen4ExpPrecision.Compact"/> (BF16 residual, F16 indexer; looser bound, reports the measured error). The sparse-QSA tests use a 4-block budget so
/// selection is active at a few dozen tokens, and carry a sensitivity control (the dense CPU forward must differ from the sparse one).
/// Run on the RTX 3060 box (framework); each bound's comment records the measurement it was set from.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen4ExpParityTests
{
    // Reference differs from the CPU oracle by F16 K/V storage, F16 GEMM staging and summation order only. RTX 3060 (2026-12-05, f406f268e): F32 fixtures
    // relL2 <= 3.3e-5, KL <= 1e-9 (prefill and decode). Bounds: ~3x relL2 and 100x KL headroom (#2184 review S5: 5e-3 / 5e-4 could not see a 100x regression).
    private const double RefRelL2 = 1e-4, RefKl = 1e-7;
    // Mutant / sensitivity floor: the old generic parity bound x 10 (a mutant must move the logits by 5e-2, whatever the healthy bound is).
    private const double MutantRelL2 = 5e-2;
    // Reference sparse QSA (4-block budget, 8 layers): selection ties flip between F16-staged CUDA scores and the CPU's; measured 3.7e-4 (edcd4e440), bound ~3x.
    private const double SparseRefRelL2 = 1e-3;
    // Quantized weights add the activation quantization of the CUDA paths (Q8_1 MMQ input at T == 1, F16 dequant + HGEMM above), which the CPU oracle's
    // own activation quantization does not reproduce. Measured (same run): relL2 1.19e-2 .. 1.89e-2, KL 1.8e-4 .. 3.0e-4 over four quantized fixtures
    // (the 5e-3 provisional bound failed them all). Bounds: ~2.5x relL2 and ~7x KL headroom; the Vulkan suite's quantized bounds are 0.08 / 0.02.
    private const double RefQuantRelL2 = 5e-2, RefQuantKl = 2e-3;
    // Compact adds BF16 residual rounding (2^-9 per layer write), F16 indexer state and F16 projection scratch. Measured on F32 fixtures (same run):
    // relL2 <= 2.0e-2, KL <= 3.7e-4.
    private const double CompactRelL2 = 5e-2, CompactKl = 5e-3;
    private const double CompactQuantRelL2 = 8e-2, CompactQuantKl = 1e-2;
    private readonly ITestOutputHelper _out;
    public CudaQwen4ExpParityTests(ITestOutputHelper output) => _out = output;

    public static IEnumerable<object[]> Variants() =>
    [
        ["tiny-f32", 0],
        ["hd256-f32", 6],
        ["e512-f32", 2],
        ["tiny-q8q51", 1],
        ["kq256-kquant", 4],
        ["inter640-q4k-q51", 8],
        ["inter640-hc-bf16", 20],
        // #2229: the Qwen4-35B-A3B structure at test width (16 heads over 2 KV heads of 256, 16 GDN key heads over 32 value heads, rope 64, indexer 4 x 128).
        ["q35b-shaped-f32", 21],
        // The released UD-Q4_K_M mix (#2184 prep): Q8_0 gated-residual down / up / inject and projections, IQ4_XS gate+up and Q5_K down experts, Q5_K
        // embedding (the row-dequant lookup path), BF16 indexer. Q8_0 HC weights run the Q8_0 decode path on F16 scratch.
        ["ud-q4km-mix", RealMixVariant],
    ];

    /// <summary>Fixture id (outside the Vulkan suite's table) of the released UD-Q4_K_M weight mix.</summary>
    internal const int RealMixVariant = 100;

    /// <summary>The Vulkan suite's fixtures plus <see cref="RealMixVariant"/>.</summary>
    internal static byte[] Build(int variant) => variant == RealMixVariant
        ? Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.KQuant256 with { MoeInter = 512 }, new Q4eQuant
        {
            ExpertGateUp = QuantizationType.IQ4_XS, ExpertDown = QuantizationType.Q5_K, Proj = QuantizationType.Q8_0,
            HcDown = QuantizationType.Q8_0, HcUp = QuantizationType.Q8_0, Embed = QuantizationType.Q5_K,
            Table = QuantizationType.F16, Indexer = QuantizationType.BF16,
        })
        : VulkanQwen4ExpParityTests.Build(variant);

    private static bool IsQuantised(int variant) => variant == RealMixVariant || VulkanQwen4ExpParityTests.IsQuantised(variant);

    private static (double RelL2, double Kl) Worst(Q4eCudaRig rig, ITensor cpu, ITensor cuda, int rows)
    {
        double worstRel = 0, worstKl = 0;
        Assert.Equal(rows, cpu.Shape[0]); Assert.Equal(rows, cuda.Shape[0]);
        for (int r = 0; r < rows; r++)
        {
            var (rel, kl, _) = VulkanQwen4ExpParityTests.Compare(Q4eCudaRig.Row(cpu, r), Q4eCudaRig.Row(cuda, r));
            worstRel = Math.Max(worstRel, rel); worstKl = Math.Max(worstKl, kl);
        }
        return (worstRel, worstKl);
    }

    /// <summary>Prefill (all rows) then single-token decode steps through the KV handle, both arms, against the CPU oracle.</summary>
    [SkippableTheory]
    [MemberData(nameof(Variants))]
    public void PrefillThenDecode_MatchesCpuOracle(string name, int variant)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        foreach (var precision in new[] { CudaQwen4ExpPrecision.Reference, CudaQwen4ExpPrecision.Compact })
        {
            using var rig = new Q4eCudaRig(Build(variant));
            using var cuda = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, precision, out var cg);
            using var _ = cg;
            var kv = cuda.CreateKvCache(rig.Config.MaxSequenceLength);
            int V = rig.Config.VocabSize, T = 37;
            var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 11);
            var pos = Enumerable.Range(0, T).ToArray();
            bool quant = IsQuantised(variant), reference = precision == CudaQwen4ExpPrecision.Reference;
            double relBound = reference ? (quant ? RefQuantRelL2 : RefRelL2) : (quant ? CompactQuantRelL2 : CompactRelL2);
            double klBound = reference ? (quant ? RefQuantKl : RefKl) : (quant ? CompactQuantKl : CompactKl);

            using (var c = rig.Cpu.Forward(ids, pos, -1))
            using (var g = cuda.Forward(ids, pos, -1, kv))
            {
                var (rel, kl) = Worst(rig, c, g, T);
                _out.WriteLine($"{name} [{precision}] prefill T={T}: worst relL2 {rel:E3}, KL {kl:E3}");
                Assert.True(rel < relBound && kl < klBound, $"{name} [{precision}] prefill: relL2 {rel:E3} (bound {relBound:E1}), KL {kl:E3} (bound {klBound:E1})");
            }
            for (int step = 0; step < 4; step++)
            {
                int tok = (step * 5 + 1) % V, p = T + step;
                using var c = rig.Cpu.Forward([tok], [p], -1);
                using var g = cuda.Forward([tok], [p], -1, kv);
                var (rel, kl) = Worst(rig, c, g, 1);
                _out.WriteLine($"{name} [{precision}] decode step {step}: relL2 {rel:E3}, KL {kl:E3}");
                Assert.True(rel < relBound && kl < klBound, $"{name} [{precision}] decode step {step}: relL2 {rel:E3}, KL {kl:E3}");
            }
            Assert.Equal(T + 4, kv.CurrentLength);
        }
    }

    // 4 blocks of 4 tokens: sparse beyond 20 tokens. 8 layers = TWO QSA layers (3 and 7) and six GDN layers, so a KV-slot, indexer-state or per-layer scratch mix-up between
    // attention layers is observable (one QSA layer, the default 4-layer fixture, hides all of them).
    private static Q4eGeometry SparseGeometry => Qwen4ExpRandomGguf.Tiny with { Budget = 16, Context = 256, Layers = 8 };

    /// <summary>
    /// Beyond the budget the indexer selects blocks: CUDA follows the CPU's SPARSE forward, which differs from the dense forward (the control that proves selection
    /// is active). Both arms: the compact one is the only coverage of its F16 indexer query prep (<c>q4e_idx_qprep_f16</c>) and F16 key rows.
    /// </summary>
    [SkippableTheory]
    [InlineData(CudaQwen4ExpPrecision.Reference)]
    [InlineData(CudaQwen4ExpPrecision.Compact)]
    public void SparseQsa_MatchesCpuSparse_AndNotDense(CudaQwen4ExpPrecision precision)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        byte[] gguf = Qwen4ExpRandomGguf.Build(SparseGeometry, Q4eQuant.F32);
        using var rig = new Q4eCudaRig(gguf);
        using var cuda = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, precision, out var cg);
        using var _ = cg;
        int V = rig.Config.VocabSize, T = 90;
        var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 5);
        var pos = Enumerable.Range(0, T).ToArray();

        // Control: dense vs sparse CPU forwards must disagree, else this fixture cannot tell selection from no selection.
        using var sparseCpu = rig.Cpu.Forward(ids, pos, -1);
        rig.Cpu.ResetSequenceState();
        rig.Cpu.SetForceDenseAttention(true);
        using var denseCpu = rig.Cpu.Forward(ids, pos, -1);
        rig.Cpu.SetForceDenseAttention(false);
        rig.Cpu.ResetSequenceState();
        double denseVsSparse = 0;
        for (int r = 30; r < T; r++) denseVsSparse = Math.Max(denseVsSparse, VulkanQwen4ExpParityTests.Compare(Q4eCudaRig.Row(sparseCpu, r), Q4eCudaRig.Row(denseCpu, r)).RelL2);
        _out.WriteLine($"control: CPU dense vs sparse worst relL2 {denseVsSparse:E3}");
        Assert.True(denseVsSparse > MutantRelL2, $"the sparse fixture is insensitive to selection ({denseVsSparse:E3}); the test could not fail");

        var kv = cuda.CreateKvCache(rig.Config.MaxSequenceLength);
        using var g = cuda.Forward(ids, pos, -1, kv);
        double sparseRel = 0, denseRel = 0;
        for (int r = 0; r < T; r++)
        {
            sparseRel = Math.Max(sparseRel, VulkanQwen4ExpParityTests.Compare(Q4eCudaRig.Row(sparseCpu, r), Q4eCudaRig.Row(g, r)).RelL2);
            if (r >= 30) denseRel = Math.Max(denseRel, VulkanQwen4ExpParityTests.Compare(Q4eCudaRig.Row(denseCpu, r), Q4eCudaRig.Row(g, r)).RelL2);
        }
        _out.WriteLine($"[{precision}] CUDA vs CPU sparse worst relL2 {sparseRel:E3}; CUDA vs CPU dense (rows >= 30) {denseRel:E3}");
        // Compact on this 8-layer sparse fixture, RTX 3060 2026-12-05: healthy 4.28e-2, the q4e_idx_qprep_f16 drop-gamma mutant 9.65e-2, dense 0.22, so
        // the compact bound sits between them (7e-2) rather than at the generic 5e-2, which left 1.17x headroom.
        double bound = precision == CudaQwen4ExpPrecision.Reference ? SparseRefRelL2 : 7e-2;
        Assert.True(sparseRel < bound, $"[{precision}] CUDA sparse QSA diverges from the CPU sparse forward: {sparseRel:E3} (bound {bound:E1})");
        Assert.True(denseRel > 2 * bound && denseRel > 2 * sparseRel, $"[{precision}] CUDA is as close to the DENSE forward ({denseRel:E3}) as to the sparse one: selection is not active on CUDA");
    }

    /// <summary>Below the budget the selection set is every block: sparse == dense (CPU dense with a huge budget vs CUDA with the default).</summary>
    [SkippableFact]
    public void BelowBudget_EqualsDense()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Tiny, Q4eQuant.F32));   // budget 256 tokens
        using var cuda = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Reference, out var cg);
        using var _ = cg;
        int T = 60;     // 15 complete blocks, budget 64 blocks
        var ids = VulkanQwen4ExpParityTests.Ids(T, rig.Config.VocabSize, seed: 3);
        var pos = Enumerable.Range(0, T).ToArray();
        rig.Cpu.SetForceDenseAttention(true);
        using var cpuDense = rig.Cpu.Forward(ids, pos, -1);
        using var g = cuda.Forward(ids, pos, -1, cuda.CreateKvCache(128));
        var (rel, kl) = Worst(rig, cpuDense, g, T);
        _out.WriteLine($"below budget: relL2 {rel:E3}, KL {kl:E3}");
        Assert.True(rel < RefRelL2 && kl < RefKl, $"below-budget CUDA differs from dense: {rel:E3}");
    }

    /// <summary>A prompt split at a non-block boundary equals the single-shot prompt: the indexer's partial-block tail carries across calls (sparse regime).</summary>
    [SkippableTheory]
    [InlineData(10)]
    [InlineData(23)]
    [InlineData(1)]
    public void SplitPrefill_EqualsSingleShot_AcrossIndexerTail(int firstChunk)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        string path = Path.Combine(Path.GetTempPath(), "dotllm-q4e-split-" + Guid.NewGuid().ToString("N") + ".gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(SparseGeometry, Q4eQuant.F32));
        try
        {
            using var a = Q4eCudaRig.LoadCuda(path, ptx, CudaQwen4ExpPrecision.Reference, out var ga);
            using var b = Q4eCudaRig.LoadCuda(path, ptx, CudaQwen4ExpPrecision.Reference, out var gb);
            using var _a = ga; using var _b = gb;
            int V = a.Config.VocabSize, T = 70;
            var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 17);
            var kvA = a.CreateKvCache(128); var kvB = b.CreateKvCache(128);
            using var whole = a.Forward(ids, Enumerable.Range(0, T).ToArray(), -1, kvA, lastTokenLogitsOnly: true);
            using (b.Forward(ids.AsSpan(0, firstChunk), Enumerable.Range(0, firstChunk).ToArray(), -1, kvB, lastTokenLogitsOnly: true)) { }
            using var tail = b.Forward(ids.AsSpan(firstChunk), Enumerable.Range(firstChunk, T - firstChunk).ToArray(), -1, kvB, lastTokenLogitsOnly: true);
            var (rel, kl, _) = VulkanQwen4ExpParityTests.Compare(Q4eCudaRig.Row(whole, 0), Q4eCudaRig.Row(tail, 0));
            _out.WriteLine($"split at {firstChunk}: relL2 {rel:E3}, KL {kl:E3}");
            Assert.True(rel < 1e-4, $"split prefill diverges from single-shot: relL2 {rel:E3}");
        }
        finally { try { File.Delete(path); } catch (IOException) { } }
    }

    /// <summary>
    /// The internal chunk loop is exact: a forward split into chunks of 5 / 7 / 13 rows (split points inside indexer blocks and across the sparse threshold) equals the single-chunk forward,
    /// cached and uncached. The uncached case also guards the per-attention-layer K/V scratch (a later chunk reads its own layer's earlier rows).
    /// </summary>
    [SkippableTheory]
    [InlineData(5, true)]
    [InlineData(7, true)]
    [InlineData(13, true)]
    [InlineData(5, false)]
    [InlineData(13, false)]
    public void ChunkedForward_EqualsSingleChunk(int chunkRows, bool cached)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        string path = Path.Combine(Path.GetTempPath(), "dotllm-q4e-chunk-" + Guid.NewGuid().ToString("N") + ".gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(SparseGeometry, Q4eQuant.F32));
        try
        {
            using var m = Q4eCudaRig.LoadCuda(path, ptx, CudaQwen4ExpPrecision.Reference, out var g);
            using var _ = g;
            int T = 90;
            var ids = VulkanQwen4ExpParityTests.Ids(T, m.Config.VocabSize, seed: 41);
            var pos = Enumerable.Range(0, T).ToArray();
            float[][] Run(int rows)
            {
                m.Q4ChunkRows = rows;
                using var t = cached ? m.Forward(ids, pos, -1, m.CreateKvCache(128)) : m.Forward(ids, pos, -1);
                return Enumerable.Range(0, T).Select(r => Q4eCudaRig.Row(t, r)).ToArray();
            }
            var whole = Run(512);
            var split = Run(chunkRows);
            double worst = 0;
            for (int r = 0; r < T; r++) worst = Math.Max(worst, VulkanQwen4ExpParityTests.Compare(whole[r], split[r]).RelL2);
            _out.WriteLine($"chunk {chunkRows} cached={cached}: worst relL2 vs single chunk {worst:E3}");
            Assert.True(worst < 1e-4, $"chunk {chunkRows} (cached {cached}) diverges from the single-chunk forward: {worst:E3}");
        }
        finally { try { File.Delete(path); } catch (IOException) { } }
    }

    /// <summary>
    /// #2292: the LM head runs in tiles of <c>Q4HeadTileRows</c> (128) rows. A forward over 300 rows (tiles of 128 / 128 / 44, chunk 200 so a tile also straddles a chunk edge)
    /// returns the same row r as a forward over only the first r + 1 tokens, for rows at the tile edges. A wrong tile offset (the residual row or the result row) puts another
    /// row's logits in place and fails the rows past the first tile (mutant: shift the result row by one inside the tile loop).
    /// </summary>
    [SkippableFact]
    public void HeadTiles_ReturnTheSameRowsAsPrefixForwards() => HeadTiles(CudaQwen3MoeHybridTransformerModel.Q4Mutant.None);

    /// <summary>The head-tile test can fail: a tile that reads its residual rows one row late must trip it.</summary>
    [SkippableFact]
    public void HeadTiles_Mutant_RowShift_IsCaught()
    {
        Q4eCudaEnv.SkipUnlessReady(out _);   // outside ThrowsAny, which would report the skip as a failure
        Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => HeadTiles(CudaQwen3MoeHybridTransformerModel.Q4Mutant.HeadTileRowShift));
    }

    private void HeadTiles(CudaQwen3MoeHybridTransformerModel.Q4Mutant mutant)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        string path = Path.Combine(Path.GetTempPath(), "dotllm-q4e-head-" + Guid.NewGuid().ToString("N") + ".gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(SparseGeometry with { Context = 512 }, Q4eQuant.F32));
        try
        {
            using var m = Q4eCudaRig.LoadCuda(path, ptx, CudaQwen4ExpPrecision.Reference, out var g);
            using var _ = g;
            const int T = 300;
            var ids = VulkanQwen4ExpParityTests.Ids(T, m.Config.VocabSize, seed: 57);
            var pos = Enumerable.Range(0, T).ToArray();
            m.Q4ChunkRows = 200;
            m.Q4Mutation = mutant;
            using var all = m.Forward(ids, pos, -1, m.CreateKvCache(320));
            double worst = 0;
            foreach (int r in new[] { 0, 1, 127, 128, 129, 199, 200, 255, 256, 299 })
            {
                using var one = m.Forward(ids[..(r + 1)], pos[..(r + 1)], -1, m.CreateKvCache(320), lastTokenLogitsOnly: true);
                worst = Math.Max(worst, VulkanQwen4ExpParityTests.Compare(Q4eCudaRig.Row(all, r), Q4eCudaRig.Row(one, 0)).RelL2);
            }
            _out.WriteLine($"head tiles: worst relL2 of the all-rows forward vs prefix forwards {worst:E3}");
            Assert.True(worst < 1e-3, $"a tiled head row differs from its prefix forward: {worst:E3}");
        }
        finally { try { File.Delete(path); } catch (IOException) { } }
    }

    /// <summary>An uncached window (no KV handle) equals the cached forward of the same tokens.</summary>
    [SkippableFact]
    public void UncachedWindow_EqualsCached()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        string path = Path.Combine(Path.GetTempPath(), "dotllm-q4e-unc-" + Guid.NewGuid().ToString("N") + ".gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(SparseGeometry, Q4eQuant.F32));
        try
        {
            using var m = Q4eCudaRig.LoadCuda(path, ptx, CudaQwen4ExpPrecision.Reference, out var g);
            using var _ = g;
            int T = 64;
            var ids = VulkanQwen4ExpParityTests.Ids(T, m.Config.VocabSize, seed: 23);
            var pos = Enumerable.Range(0, T).ToArray();
            using var cached = m.Forward(ids, pos, -1, m.CreateKvCache(128));
            using var uncached = m.Forward(ids, pos, -1);
            for (int r = 0; r < T; r++)
                Assert.True(VulkanQwen4ExpParityTests.Compare(Q4eCudaRig.Row(cached, r), Q4eCudaRig.Row(uncached, r)).RelL2 < 1e-5, $"row {r}: cached and uncached windows differ");
        }
        finally { try { File.Delete(path); } catch (IOException) { } }
    }

    /// <summary>A forward at position 0 starts a new sequence (GDN, conv, indexer and n-gram state are reset): running B after A equals running B alone.</summary>
    [SkippableFact]
    public void PositionZero_ResetsAllRecurrentState()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        string path = Path.Combine(Path.GetTempPath(), "dotllm-q4e-reset-" + Guid.NewGuid().ToString("N") + ".gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(SparseGeometry, Q4eQuant.F32));
        try
        {
            using var m = Q4eCudaRig.LoadCuda(path, ptx, CudaQwen4ExpPrecision.Reference, out var g);
            using var _ = g;
            int V = m.Config.VocabSize;
            var a = VulkanQwen4ExpParityTests.Ids(50, V, seed: 1); var b = VulkanQwen4ExpParityTests.Ids(30, V, seed: 2);
            using (m.Forward(a, Enumerable.Range(0, a.Length).ToArray(), -1, m.CreateKvCache(128))) { }
            using var afterA = m.Forward(b, Enumerable.Range(0, b.Length).ToArray(), -1, m.CreateKvCache(128));
            using var m2 = Q4eCudaRig.LoadCuda(path, ptx, CudaQwen4ExpPrecision.Reference, out var g2);
            using var _2 = g2;
            using var alone = m2.Forward(b, Enumerable.Range(0, b.Length).ToArray(), -1, m2.CreateKvCache(128));
            for (int r = 0; r < b.Length; r++)
                Assert.Equal(Q4eCudaRig.Row(alone, r), Q4eCudaRig.Row(afterA, r));
        }
        finally { try { File.Delete(path); } catch (IOException) { } }
    }

    /// <summary>Checkpoint, a speculative forward, KV rollback + restore, then the same tokens again: bit-identical logits (GDN, conv, indexer tail and n-gram state all roll back).</summary>
    [SkippableTheory]
    [InlineData(CudaQwen4ExpPrecision.Reference)]
    [InlineData(CudaQwen4ExpPrecision.Compact)]
    public void CheckpointRestore_RollsBackEveryRecurrentState(CudaQwen4ExpPrecision precision)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        string path = Path.Combine(Path.GetTempPath(), "dotllm-q4e-ckpt-" + Guid.NewGuid().ToString("N") + ".gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(SparseGeometry, Q4eQuant.F32));
        try
        {
            using var m = Q4eCudaRig.LoadCuda(path, ptx, precision, out var g);
            using var _ = g;
            Assert.True(((IModel)m).SupportsRecurrentStateCheckpoint);
            int V = m.Config.VocabSize, N = 43;      // 43 % 4 != 0: the checkpoint lands inside an indexer block
            var ids = VulkanQwen4ExpParityTests.Ids(N + 9, V, seed: 31);
            var kv = m.CreateKvCache(128);
            using (m.Forward(ids.AsSpan(0, N), Enumerable.Range(0, N).ToArray(), -1, kv)) { }
            var ckpt = m.CheckpointRecurrentState();
            Assert.NotNull(ckpt);
            float[] first;
            using (var r1 = m.Forward(ids.AsSpan(N, 9), Enumerable.Range(N, 9).ToArray(), -1, kv)) first = Q4eCudaRig.Row(r1, 8);
            kv.Rollback(N);
            // Without the restore the indexer would be at N + 9 tokens: the forward at position N must refuse by name, not silently attend wrong blocks.
            Assert.Throws<InvalidOperationException>(() => m.Forward([1], [N], -1, kv));
            m.RestoreRecurrentState(ckpt);
            float[] second;
            using (var r2 = m.Forward(ids.AsSpan(N, 9), Enumerable.Range(N, 9).ToArray(), -1, kv)) second = Q4eCudaRig.Row(r2, 8);
            Assert.Equal(first, second);
            (ckpt as IDisposable)?.Dispose();
        }
        finally { try { File.Delete(path); } catch (IOException) { } }
    }

    /// <summary>Test mutants (committed before mutating): each deliberately wrong behaviour must break CPU parity on a fixture where it matters.</summary>
    [SkippableTheory]
    [InlineData("GdnSiluGate")]
    [InlineData("SkipPle")]
    [InlineData("SkipIndexerTail")]
    public void Mutants_BreakParity(string mutantName)   // by name: by number, members inserted into the (internal) enum silently changed which mutants ran
    {
        var mutant = Enum.Parse<CudaQwen3MoeHybridTransformerModel.Q4Mutant>(mutantName);
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Qwen4ExpRandomGguf.Build(SparseGeometry, Q4eQuant.F32));
        using var cuda = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Reference, out var cg);
        using var _ = cg;
        cuda.Q4Mutation = mutant;
        int T = 90;
        var ids = VulkanQwen4ExpParityTests.Ids(T, rig.Config.VocabSize, seed: 5);
        var pos = Enumerable.Range(0, T).ToArray();
        // SkipIndexerTail only bites across calls (the tail is what carries): feed in two chunks.
        using var cpu = rig.Cpu.Forward(ids, pos, -1);
        var kv = cuda.CreateKvCache(128);
        double worst = 0;
        using (var a = cuda.Forward(ids.AsSpan(0, 45), pos.AsSpan(0, 45), -1, kv)) { }
        using (var b = cuda.Forward(ids.AsSpan(45), pos.AsSpan(45), -1, kv))
            for (int r = 0; r < b.Shape[0]; r++) worst = Math.Max(worst, VulkanQwen4ExpParityTests.Compare(Q4eCudaRig.Row(cpu, 45 + r), Q4eCudaRig.Row(b, r)).RelL2);
        _out.WriteLine($"mutant {mutant}: worst relL2 {worst:E3}");
        Assert.True(worst > MutantRelL2, $"mutant {mutant} survived: relL2 {worst:E3} is within the mutant floor {MutantRelL2:E1}");
    }

    /// <summary>Reports the per-component device bytes of the loaded model for the PR table (no assertion beyond sanity).</summary>
    [SkippableFact]
    public void VramBreakdown_IsReported()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Qwen4ExpRandomGguf.Build(SparseGeometry, Q4eQuant.F32));
        using var cuda = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Compact, out var cg);
        using var _ = cg;
        var kv = cuda.CreateKvCache(128);
        var ids = VulkanQwen4ExpParityTests.Ids(40, rig.Config.VocabSize);
        using (cuda.Forward(ids, Enumerable.Range(0, 40).ToArray(), -1, kv)) { }
        var q4 = cuda.Q4!;
        _out.WriteLine($"compute (scratch+state+GDN) {cuda.ComputeMemoryBytes:N0} B; q4 scratch {q4.ScratchBytes:N0} B; indexer state {q4.IndexerStateBytes:N0} B; checkpoint {cuda.RecurrentStateCheckpointBytes:N0} B");
        Assert.True(q4.ScratchBytes > 0 && q4.IndexerStateBytes > 0);
    }

    /// <summary>
    /// Precision rule 1 "evaluate formats below FP16": the compact arm with its per-chunk projection scratch round-tripped through q8_0
    /// (<c>Q4FakeQ8Scratch</c>) against the plain F16 scratch, both measured against the CPU oracle (prefill rows and 4 decode steps; the sparse geometry so
    /// the indexer q rows reach the scores). Reported for the PR's precision table; the only assertion is that the seam is live (the q8 arm differs).
    /// </summary>
    [SkippableTheory]
    [InlineData("tiny-f32", 0)]
    [InlineData("kq256-kquant", 4)]
    [InlineData("inter640-q4k-q51", 8)]
    [InlineData("ud-q4km-mix", RealMixVariant)]
    [InlineData("sparse-f32", -1)]
    public void FakeQ8Scratch_AccuracyIsReported(string name, int variant)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(variant < 0 ? Qwen4ExpRandomGguf.Build(SparseGeometry, Q4eQuant.F32) : Build(variant));
        int V = rig.Config.VocabSize, T = variant < 0 ? 48 : 37;
        var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 11);
        var pos = Enumerable.Range(0, T).ToArray();
        using var cpuPrefill = rig.Cpu.Forward(ids, pos, -1);
        var cpuDecode = new List<float[]>();
        for (int step = 0; step < 4; step++)
            using (var c = rig.Cpu.Forward([(step * 5 + 1) % V], [T + step], -1)) cpuDecode.Add(Q4eCudaRig.Row(c, 0));
        float[]? f16Last = null;
        double maxArmDiff = 0;
        foreach (bool q8 in new[] { false, true })
        {
            using var cuda = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Compact, out var cg);
            using var _ = cg;
            cuda.Q4FakeQ8Scratch = q8;
            var kv = cuda.CreateKvCache(rig.Config.MaxSequenceLength);
            double rel, kl;
            float[] last;
            using (var g = cuda.Forward(ids, pos, -1, kv)) { (rel, kl) = Worst(rig, cpuPrefill, g, T); last = Q4eCudaRig.Row(g, T - 1); }
            double dRel = 0, dKl = 0;
            for (int step = 0; step < 4; step++)
            {
                using var g = cuda.Forward([(step * 5 + 1) % V], [T + step], -1, kv);
                var (r1, k1, _) = VulkanQwen4ExpParityTests.Compare(cpuDecode[step], Q4eCudaRig.Row(g, 0));
                dRel = Math.Max(dRel, r1); dKl = Math.Max(dKl, k1);
            }
            _out.WriteLine($"{name} [compact, scratch {(q8 ? "q8_0 round-trip" : "F16")}] prefill worst relL2 {rel:E3} KL {kl:E3}; decode worst relL2 {dRel:E3} KL {dKl:E3}");
            if (f16Last is null) f16Last = last;
            else for (int i = 0; i < last.Length; i++) maxArmDiff = Math.Max(maxArmDiff, Math.Abs(last[i] - f16Last[i]));
        }
        _out.WriteLine($"{name}: max |q8 - f16| on the last prefill row {maxArmDiff:E3}");
        Assert.True(maxArmDiff > 0, "the q8_0 round-trip changed nothing: the evaluation seam is not live");
    }

    /// <summary>
    /// Precision rule 1 guard: the compact (shipping) arm keeps its per-chunk projection scratch (group-norm output, low-rank buffer, mix, write gains,
    /// indexer q / k rows) in F16, exactly half the reference arm's F32 bytes for the same forward. Also reports prefill / decode wall time of both arms on
    /// a K-quant fixture (Q4_K / Q8_0 projections: the MMQ decode and dequant + HGEMM prefill paths); the timing is informational, not a gate.
    /// </summary>
    [SkippableFact]
    public void CompactScratch_IsF16_HalfTheReferenceBytes_AndTimingIsReported()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var geo = Qwen4ExpRandomGguf.KQuant256 with { Budget = 16, Context = 512, Layers = 8 };
        using var rig = new Q4eCudaRig(Qwen4ExpRandomGguf.Build(geo, Q4eQuant.KQuant));
        int T = 160, steps = 32, V = rig.Config.VocabSize;
        var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 5);
        var pos = Enumerable.Range(0, T).ToArray();
        var bytes = new Dictionary<CudaQwen4ExpPrecision, long[]>();
        foreach (var precision in new[] { CudaQwen4ExpPrecision.Reference, CudaQwen4ExpPrecision.Compact })
        {
            using var cuda = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, precision, out var cg);
            using var _ = cg;
            double prefillMs = 0, decodeMs = 0;
            for (int rep = 0; rep < 3; rep++)   // rep 0 warms up (module load, cuBLAS handles, scratch growth); the last rep is reported
            {
                var kv = cuda.CreateKvCache(rig.Config.MaxSequenceLength);
                var sw = System.Diagnostics.Stopwatch.StartNew();
                using (cuda.Forward(ids, pos, -1, kv)) { }
                prefillMs = sw.Elapsed.TotalMilliseconds;
                sw.Restart();
                for (int s = 0; s < steps; s++) using (cuda.Forward([(s * 7 + 3) % V], [T + s], -1, kv)) { }
                decodeMs = sw.Elapsed.TotalMilliseconds / steps;
            }
            var q4 = cuda.Q4!;
            long Bytes(Q4Buf b) => cuda.Q4Arena![b].Bytes;
            bytes[precision] = [Bytes(Q4Buf.Xn), Bytes(Q4Buf.Mix), Bytes(Q4Buf.Low), q4.GainsBytes, Bytes(Q4Buf.Iq), Bytes(Q4Buf.Ik)];
            _out.WriteLine($"[{precision}] prefill T={T}: {prefillMs:F2} ms ({T / prefillMs * 1000:F0} tok/s); decode: {decodeMs:F3} ms/token ({1000 / decodeMs:F0} tok/s); " +
                           $"scratch Xn {Bytes(Q4Buf.Xn):N0} Mix {Bytes(Q4Buf.Mix):N0} Low {Bytes(Q4Buf.Low):N0} Gains {q4.GainsBytes:N0} Iq {Bytes(Q4Buf.Iq):N0} Ik {Bytes(Q4Buf.Ik):N0} B");
        }
        string[] names = ["Xn", "Mix", "Low", "Gains", "Iq", "Ik"];
        for (int i = 0; i < names.Length; i++)
        {
            Assert.True(bytes[CudaQwen4ExpPrecision.Reference][i] > 0, $"{names[i]} was never allocated");
            Assert.Equal(bytes[CudaQwen4ExpPrecision.Reference][i], 2 * bytes[CudaQwen4ExpPrecision.Compact][i]);
        }
    }
}
