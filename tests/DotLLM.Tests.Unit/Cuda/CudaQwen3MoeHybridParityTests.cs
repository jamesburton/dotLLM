using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Cuda.Interop;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using Xunit;
using Xunit.Abstractions;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// CPU-vs-CUDA last-token-logits parity tests for
/// <see cref="CudaQwen3MoeHybridTransformerModel"/>. These tests are the first end-to-end
/// coverage of the new CUDA forward path (CudaMoeFfn integration, F16 KV cache sidecar,
/// fused-op kernels) and they pin the CUDA model's last-token logits to the
/// <see cref="Qwen3MoeHybridTransformerModel"/> oracle on a synthetic fixture small enough
/// to fit in &lt;100 MB on any CUDA card (hidden=32, 4 experts, 2 layers).
/// </summary>
/// <remarks>
/// <para>
/// <b>Tolerance.</b> Both paths run F32 throughout; numerical drift comes only from the
/// order of GPU reductions (cuBLAS vs scalar SIMD CPU). CUDA's precise <c>expf</c> is
/// ≤1 ULP correctly rounded, so an absolute tolerance of <c>1e-4</c> with a
/// <c>1e-3</c> relative bound is comfortable. Divergence above this band indicates a
/// real kernel bug, not precision drift.
/// </para>
/// <para>
/// <b>Skip behaviour.</b> Each test skips cleanly when no CUDA driver is present or the
/// PTX directory cannot be located. The skip predicate mirrors the pattern used in
/// <c>CudaQwen3MoeHybridElementwiseKernelTests</c>.
/// </para>
/// </remarks>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen3MoeHybridParityTests
{
    private readonly ITestOutputHelper _out;
    public CudaQwen3MoeHybridParityTests(ITestOutputHelper output) => _out = output;

    // ── Fixture shape (kept identical to CPU tests for cross-checking) ──────────
    private const int VocabSize = 8;
    private const int HiddenSize = 32;
    private const int NumAttentionHeads = 2;
    private const int NumKvHeads = 1;
    private const int HeadDim = 16;
    private const int RopeDim = 8;
    private const int MaxSeqLen = 8;
    private const int MoeIntermediate = 32;
    private const int SharedIntermediate = 16;
    private const int NumExperts = 4;
    private const int NumExpertsPerTok = 2;
    private const int NVHead = 2;
    private const int NKHead = 1;
    private const int DState = 8;
    private const int DConv = 4;
    private const int DInner = NVHead * DState;

    // Same tolerance band on all four tests.
    private const float AbsTol = 1e-4f;
    private const float RelTol = 1e-3f;

    private static bool IsCudaDriverPresent()
    {
        string lib = OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1";
        if (!NativeLibrary.TryLoad(lib, out nint h)) return false;
        NativeLibrary.Free(h);
        return CudaAvailableProbe();
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static bool CudaAvailableProbe() => CudaDevice.IsAvailable();

    /// <summary>
    /// Locate the PTX directory next to the test assembly (csproj copies
    /// <c>native/ptx/*.ptx</c> into the test output) or fall back to the repo's
    /// canonical <c>native/ptx/</c>.
    /// </summary>
    private static string? FindPtxDir()
    {
        var candidates = new[]
        {
            Path.Combine(AppContext.BaseDirectory, "ptx"),
            Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx"),
        };
        foreach (var dir in candidates)
        {
            var full = Path.GetFullPath(dir);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.ptx").Length > 0)
                return full;
        }
        return null;
    }

    // ─── Test 1: GDN-only prefill ───────────────────────────────────────────────

    /// <summary>
    /// Prefill parity on a GDN-only model. Exercises the CudaMoeFfn dispatcher (with shared
    /// expert), the four fused-op kernels via the GDN body, and the per-token GDN scan —
    /// no full-attention path, no KV cache. A miscalibrated MoE dispatch or a wrong
    /// shared-expert wiring will diverge by more than the 1e-3 relative tolerance.
    /// </summary>
    [SkippableFact]
    public void CudaForward_GdnOnly_PrefillVsCpu_LastTokenLogitsMatch()
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir == null, "PTX files not found");

        int[] tokenIds = [3, 1, 4, 2];
        int[] positions = [0, 1, 2, 3];

        using var fixture = CudaQwen3MoeHybridFixture.Build(seed: 11, gdnOnly: true);

        float[] cpuLast = RunCpuPrefillLastRow(fixture, tokenIds, positions, useKvCache: false);
        float[] cudaLast = RunCudaPrefillLastRow(fixture, tokenIds, positions, ptxDir!, useKvCache: false);

        AssertLogitsMatch(cpuLast, cudaLast);
    }

    /// <summary>
    /// #2239 perturbation proof that the CUDA hybrid host really reads the Q8_0 router: the same fixture and tokens under the F32 router (the default) and the opt-in Q8_0 router (<c>DOTLLM_MOE_ROUTER=q8_0</c> semantics via the
    /// override) must give DIFFERENT logits (a host that silently stayed on F32 would pass every parity test and fail only this), while each still matches the CPU model
    /// that took the same router format.
    /// </summary>
    [SkippableFact]
    public void CudaForward_Q8Router_IsActive_AndDiffersFromTheF32Router()
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir == null, "PTX files not found");
        int[] tokenIds = [5, 0, 3, 7];
        int[] positions = [0, 1, 2, 3];
        using var fixture = CudaQwen3MoeHybridFixture.Build(seed: 23);
        float[] cudaF32, cudaQ8, cpuQ8;
        try
        {
            MoeRouterNarrowing.FormatOverride = QuantizationType.F32;
            cudaF32 = RunCudaPrefillLastRow(fixture, tokenIds, positions, ptxDir!, useKvCache: true);
            MoeRouterNarrowing.FormatOverride = QuantizationType.Q8_0;
            cudaQ8 = RunCudaPrefillLastRow(fixture, tokenIds, positions, ptxDir!, useKvCache: true);
            cpuQ8 = RunCpuPrefillLastRow(fixture, tokenIds, positions, useKvCache: true);
        }
        finally { MoeRouterNarrowing.FormatOverride = null; }
        double diff = 0; for (int i = 0; i < cudaQ8.Length; i++) diff = Math.Max(diff, Math.Abs(cudaQ8[i] - cudaF32[i]));
        _out.WriteLine($"max |CUDA default - CUDA f32 router| = {diff:E3}");
        Assert.True(diff > 0, "default and F32 router gave bit-identical logits: the CUDA hybrid host is not reading the Q8_0 router");
        AssertLogitsMatch(cpuQ8, cudaQ8);
    }

    /// <summary>
    /// #2239: with an exactly-BF16 F32 router the default is the BF16 router (2 bytes per element on device, <c>moe_router_bf16_f32in</c>). The CUDA logits must match the CPU model that took the
    /// same default (BF16, <c>GemmBf16</c>), and must DIFFER (summation order) from the F32 router run (cuBLAS), which proves the BF16 kernel is the one running; a truncated-mantissa router
    /// (a plausible wrong narrowing, forced through the kernel's mutant seam in <c>CudaMoeRouterBf16KernelTests</c>) is a separate, kernel-level control.
    /// </summary>
    [SkippableFact]
    public void CudaForward_Bf16RouterDefault_IsActive_AndMatchesCpu()
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir == null, "PTX files not found");
        int[] tokenIds = [5, 0, 3, 7];
        int[] positions = [0, 1, 2, 3];
        using var fixture = CudaQwen3MoeHybridFixture.Build(seed: 23);
        fixture.MaskRouterToExactBf16();
        float[] cudaBf16, cudaF32, cpuBf16, cudaMutated;
        long launchesDefault, launchesF32;
        try
        {
            MoeRouterNarrowing.FormatOverride = null;
            long l0 = CudaKernels.MoeRouterBf16Launches;
            cudaBf16 = RunCudaPrefillLastRow(fixture, tokenIds, positions, ptxDir!, useKvCache: true);
            launchesDefault = CudaKernels.MoeRouterBf16Launches - l0;
            cpuBf16 = RunCpuPrefillLastRow(fixture, tokenIds, positions, useKvCache: true);
            MoeRouterNarrowing.FormatOverride = QuantizationType.F32;
            long l1 = CudaKernels.MoeRouterBf16Launches;
            cudaF32 = RunCudaPrefillLastRow(fixture, tokenIds, positions, ptxDir!, useKvCache: true);
            launchesF32 = CudaKernels.MoeRouterBf16Launches - l1;
            // Perturbation: the BF16 kernel with a deliberately wrong narrowing (sign dropped) on the default path must move the logits, proving the kernel sits in this forward and the fixture can see it.
            MoeRouterNarrowing.FormatOverride = null;
            CudaKernels.MoeRouterBf16MutantOverrideForTest = 2;
            cudaMutated = RunCudaPrefillLastRow(fixture, tokenIds, positions, ptxDir!, useKvCache: true);
        }
        finally { MoeRouterNarrowing.FormatOverride = null; CudaKernels.MoeRouterBf16MutantOverrideForTest = 0; }
        double diff = 0; for (int i = 0; i < cudaBf16.Length; i++) diff = Math.Max(diff, Math.Abs(cudaBf16[i] - cudaF32[i]));
        _out.WriteLine($"max |CUDA default(BF16) - CUDA f32 router| = {diff:E3}");
        double mdiff = 0; for (int i = 0; i < cudaBf16.Length; i++) mdiff = Math.Max(mdiff, Math.Abs(cudaBf16[i] - cudaMutated[i]));
        _out.WriteLine($"bf16 kernel launches: default {launchesDefault}, f32 override {launchesF32}; max |default - sign-dropped mutant| = {mdiff:E3}");
        // The BF16 kernel and cuBLAS may legitimately agree bit for bit on a K=32 fixture (one warp-sized reduction), so selection is proved by launch counts and by a perturbation, not by diff > 0.
        Assert.True(launchesDefault > 0, "the default path never launched the BF16 router kernel");
        Assert.Equal(0, launchesF32);
        Assert.True(mdiff > 0, "a sign-dropped BF16 router did not move the logits: the BF16 kernel is not in the forward or the fixture cannot see it");
        AssertLogitsMatch(cpuBf16, cudaBf16);
        AssertLogitsMatch(cudaF32, cudaBf16);   // lossless: the same router values, only the reduction order differs
    }

    /// <summary>
    /// #2239: the lossy arm. <see cref="CudaForward_Bf16RouterDefault_IsActive_AndMatchesCpu"/> masks the router to exact BF16, so its BF16 and F32 arms hold IDENTICAL router values and may legitimately agree bit for bit.
    /// Here the router keeps its full F32 mantissas and BF16 is forced: the CUDA BF16 kernel must then differ from the CUDA F32 router by a small bounded amount (the narrowing error), and match the CPU model that
    /// took the same format. The kernel launch count proves the kernel is the one running.
    /// </summary>
    [SkippableFact]
    public void CudaForward_ForcedBf16Router_OnAnInexactRouter_DiffersBoundedlyFromF32_AndMatchesCpu()
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir == null, "PTX files not found");
        int[] tokenIds = [5, 0, 3, 7];
        int[] positions = [0, 1, 2, 3];
        using var fixture = CudaQwen3MoeHybridFixture.Build(seed: 23);   // router NOT masked: almost every weight changes when narrowed
        float[] cudaBf16, cudaF32, cpuBf16, cpuF32;
        long launches;
        try
        {
            MoeRouterNarrowing.FormatOverride = QuantizationType.BF16;
            long l0 = CudaKernels.MoeRouterBf16Launches;
            cudaBf16 = RunCudaPrefillLastRow(fixture, tokenIds, positions, ptxDir!, useKvCache: true);
            launches = CudaKernels.MoeRouterBf16Launches - l0;
            cpuBf16 = RunCpuPrefillLastRow(fixture, tokenIds, positions, useKvCache: true);
            MoeRouterNarrowing.FormatOverride = QuantizationType.F32;
            cudaF32 = RunCudaPrefillLastRow(fixture, tokenIds, positions, ptxDir!, useKvCache: true);
            cpuF32 = RunCpuPrefillLastRow(fixture, tokenIds, positions, useKvCache: true);
        }
        finally { MoeRouterNarrowing.FormatOverride = null; }
        double cudaDiff = 0, cpuDiff = 0, scale = 0;
        for (int i = 0; i < cudaBf16.Length; i++) { cudaDiff = Math.Max(cudaDiff, Math.Abs(cudaBf16[i] - cudaF32[i])); cpuDiff = Math.Max(cpuDiff, Math.Abs(cpuBf16[i] - cpuF32[i])); scale = Math.Max(scale, Math.Abs(cudaF32[i])); }
        _out.WriteLine($"launches {launches}; max |CUDA bf16 - CUDA f32| = {cudaDiff:E3}; max |CPU bf16 - CPU f32| = {cpuDiff:E3}; max |logit| = {scale:E3}");
        Assert.True(launches > 0, "the forced BF16 router never launched the BF16 kernel");
        Assert.True(cudaDiff > 0, "an inexact router narrowed to BF16 gave bit-identical logits to the F32 router: the narrowing is not applied on the CUDA host (or the fixture cannot see it)");
        Assert.True(cudaDiff < 0.05 * Math.Max(scale, 1e-3), $"the BF16 narrowing moved the logits by {cudaDiff:E3} against a logit scale of {scale:E3}: more than a rounding effect");
        AssertLogitsMatch(cpuBf16, cudaBf16);
    }

    // ─── Test 2: Mixed (GDN + full-attn) prefill ────────────────────────────────

    /// <summary>
    /// Prefill parity on the default mixed-layer model (layer 0 GDN, layer 1 full-attn).
    /// Adds the Q+Gate fused projection, QK-norm, partial-rotary RoPE, GQA SDPA, and
    /// post-attention sigmoid-gate elementwise mul on top of the GDN-only test. The KV
    /// cache is non-null but used as the prefill anchor — exercises the F16 KV cache
    /// write path without the decode read path.
    /// </summary>
    [SkippableFact]
    public void CudaForward_Mixed_GdnAndFullAttn_PrefillVsCpu_LastTokenLogitsMatch()
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir == null, "PTX files not found");

        int[] tokenIds = [5, 0, 3, 7];
        int[] positions = [0, 1, 2, 3];

        using var fixture = CudaQwen3MoeHybridFixture.Build(seed: 23);

        float[] cpuLast = RunCpuPrefillLastRow(fixture, tokenIds, positions, useKvCache: true);
        float[] cudaLast = RunCudaPrefillLastRow(fixture, tokenIds, positions, ptxDir!, useKvCache: true);

        AssertLogitsMatch(cpuLast, cudaLast);
    }

    // ─── Diagnostic 2b: Mixed prefill WITHOUT KV cache ──────────────────────────

    /// <summary>
    /// Diagnostic variant of Test 2: same mixed-layer model and tokens but with
    /// <c>kvCache: null</c> on both backends. The CUDA full-attn body takes the
    /// no-cache fast path (walks the freshly-projected K/V directly via the F32
    /// attention kernel), bypassing the F16 KV cache write/read path entirely. Use
    /// this to disambiguate whether the failure in Test 2 lives in the F16 KV cache
    /// sidecar or in the full-attn body itself.
    /// </summary>
    [SkippableFact]
    public void CudaForward_Mixed_GdnAndFullAttn_PrefillNoKvCache_LastTokenLogitsMatch()
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir == null, "PTX files not found");

        int[] tokenIds = [5, 0, 3, 7];
        int[] positions = [0, 1, 2, 3];

        using var fixture = CudaQwen3MoeHybridFixture.Build(seed: 23);

        float[] cpuLast = RunCpuPrefillLastRow(fixture, tokenIds, positions, useKvCache: false);
        float[] cudaLast = RunCudaPrefillLastRow(fixture, tokenIds, positions, ptxDir!, useKvCache: false);

        AssertLogitsMatch(cpuLast, cudaLast);
    }

    // ─── Test 3: Shared-expert gate perturbation ───────────────────────────────

    /// <summary>
    /// Confirms the CUDA shared-expert sidecar is actually wired into the forward path:
    /// perturbing the shared-expert sigmoid-gate amplitude must change the logits. If the
    /// shared-expert MLP is skipped (a wiring bug in <c>ForwardSharedExpertF32</c>'s call
    /// site or in <c>EnsureSharedExpertScratch</c>), the baseline and perturbed runs
    /// would be bit-identical — failing this test.
    /// </summary>
    [SkippableFact]
    public void CudaForward_SharedExpertGate_PerturbationChangesLogits()
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir == null, "PTX files not found");

        int[] tokenIds = [0, 1, 2];
        int[] positions = [0, 1, 2];

        float[] baseLogits;
        float[] perturbedLogits;
        using (var fixture = CudaQwen3MoeHybridFixture.Build(seed: 99))
        {
            baseLogits = RunCudaPrefillLastRow(fixture, tokenIds, positions, ptxDir!, useKvCache: true);
        }
        using (var fixture = CudaQwen3MoeHybridFixture.Build(seed: 99, sharedGateAmplitude: 5f))
        {
            perturbedLogits = RunCudaPrefillLastRow(fixture, tokenIds, positions, ptxDir!, useKvCache: true);
        }

        bool different = false;
        for (int i = 0; i < baseLogits.Length; i++)
        {
            if (MathF.Abs(baseLogits[i] - perturbedLogits[i]) > 1e-5f)
            {
                different = true;
                break;
            }
        }
        Assert.True(different,
            "perturbing the shared-expert gate amplitude did not change the CUDA logits — " +
            "the shared-expert path is not being executed.");
    }

    // ─── Test 4: KV cache decode parity ─────────────────────────────────────────

    /// <summary>
    /// Exercises the new model-private F16 KV cache: run a 3-token prefill, then a
    /// 1-token decode step, on BOTH CPU and CUDA — the per-step decode logits must match
    /// across backends. Diverging here points at the F16 KV cache write/read path
    /// (F32→F16 staging on write, dense-path F16 attention kernel on read).
    /// </summary>
    /// <remarks>
    /// We compare the decode-step row across backends, not "prefill-N+1 vs prefill-N
    /// then decode-1 on the same backend". The latter is the CPU's
    /// <c>Forward_Mixed_PrefillVsIncremental</c> contract and is already covered; here we
    /// pin CPU and CUDA to each other given the same prefill+decode sequence.
    /// </remarks>
    [SkippableFact]
    public void CudaForward_KvCache_Decode_MatchesPrefill()
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir == null, "PTX files not found");

        int[] prefillTokens = [5, 0, 3];
        int[] prefillPositions = [0, 1, 2];
        int[] decodeTokens = [7];
        int[] decodePositions = [3];

        using var fixture = CudaQwen3MoeHybridFixture.Build(seed: 31);

        float[] cpuDecode;
        using (var model = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(
            fixture.Config, fixture.Layers, fixture.OutputNormWeight,
            fixture.TokenEmbedPtr, QuantizationType.F32,
            fixture.OutputWeightPtr, QuantizationType.F32, VocabSize, HiddenSize))
        using (var kv = new SimpleKvCache(model.AttentionLayerCount, NumKvHeads, HeadDim, MaxSeqLen))
        {
            using (ITensor prefill = model.Forward(prefillTokens, prefillPositions, deviceId: -1, kv))
            {
                // Prefill output discarded; we only care about the decode-step logits.
            }
            using ITensor decode = model.Forward(decodeTokens, decodePositions, deviceId: -1, kv);
            Assert.Equal(1, decode.Shape[0]);
            Assert.Equal(VocabSize, decode.Shape[1]);
            cpuDecode = new ReadOnlySpan<float>((void*)decode.DataPointer, VocabSize).ToArray();
        }

        float[] cudaDecode;
        using (var model = CudaQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(
            fixture.Config, fixture.Layers, fixture.OutputNormWeight,
            fixture.TokenEmbedPtr, QuantizationType.F32,
            fixture.OutputWeightPtr, QuantizationType.F32, VocabSize, HiddenSize,
            deviceId: 0, ptxDir: ptxDir!))
        using (var kv = new SimpleKvCache(model.AttentionLayerCount, NumKvHeads, HeadDim, MaxSeqLen))
        {
            using (ITensor prefill = model.Forward(prefillTokens, prefillPositions, deviceId: -1, kv))
            {
                // Prefill output discarded.
            }
            using ITensor decode = model.Forward(decodeTokens, decodePositions, deviceId: -1, kv);
            Assert.Equal(1, decode.Shape[0]);
            Assert.Equal(VocabSize, decode.Shape[1]);
            cudaDecode = new ReadOnlySpan<float>((void*)decode.DataPointer, VocabSize).ToArray();
        }

        AssertLogitsMatch(cpuDecode, cudaDecode);
    }

    // ─── #2089: GDN gate BF16 narrowing ─────────────────────────────────────────

    /// <summary>
    /// <c>DOTLLM_CUDA_GDN_GATE_BF16_NARROW=1</c> stores exactly-BF16 F32 gates as BF16 and widens them back per call, so the logits must be bit-identical
    /// to the F32 route. Also pins that the narrowing really engaged (a stderr line is logged from the widening scratch) and that a gate that is NOT
    /// exactly BF16 stays F32 (logits unchanged and no widening log).
    /// </summary>
    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void CudaForward_GdnGateBf16Narrowing_IsBitIdenticalToF32Route(bool exactBf16Gates)
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir == null, "PTX files not found");

        int[] tokenIds = [5, 0, 3, 7];
        int[] positions = [0, 1, 2, 3];
        using var fixture = CudaQwen3MoeHybridFixture.Build(seed: 23);
        if (exactBf16Gates) fixture.MaskGatesToExactBf16();

        bool saved = CudaQwen3MoeHybridTransformerModel.GdnGateBf16NarrowEnabled;
        var savedErr = Console.Error;
        float[] f32Route, narrowed;
        string log;
        try
        {
            CudaQwen3MoeHybridTransformerModel.GdnGateBf16NarrowEnabled = false;
            f32Route = RunCudaPrefillLastRow(fixture, tokenIds, positions, ptxDir!, useKvCache: true);

            CudaQwen3MoeHybridTransformerModel.GdnGateBf16NarrowEnabled = true;
            var sw = new StringWriter();
            Console.SetError(sw);
            narrowed = RunCudaPrefillLastRow(fixture, tokenIds, positions, ptxDir!, useKvCache: true);
            log = sw.ToString();
        }
        finally
        {
            Console.SetError(savedErr);
            CudaQwen3MoeHybridTransformerModel.GdnGateBf16NarrowEnabled = saved;
        }

        Assert.Equal(exactBf16Gates, log.Contains("GDN gates are stored BF16", StringComparison.Ordinal));
        for (int c = 0; c < f32Route.Length; c++)
            Assert.Equal(BitConverter.SingleToUInt32Bits(f32Route[c]), BitConverter.SingleToUInt32Bits(narrowed[c]));
    }

    // ─── Shared helpers ─────────────────────────────────────────────────────────

    private static float[] RunCpuPrefillLastRow(
        CudaQwen3MoeHybridFixture fixture, int[] tokenIds, int[] positions, bool useKvCache)
    {
        using var model = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(
            fixture.Config, fixture.Layers, fixture.OutputNormWeight,
            fixture.TokenEmbedPtr, QuantizationType.F32,
            fixture.OutputWeightPtr, QuantizationType.F32, VocabSize, HiddenSize);
        if (useKvCache)
        {
            using var kv = new SimpleKvCache(model.AttentionLayerCount, NumKvHeads, HeadDim, MaxSeqLen);
            using ITensor logits = model.Forward(tokenIds, positions, deviceId: -1, kv);
            return CopyLastRow(logits, tokenIds.Length);
        }
        else
        {
            using ITensor logits = model.Forward(tokenIds, positions, deviceId: -1);
            return CopyLastRow(logits, tokenIds.Length);
        }
    }

    private static float[] RunCudaPrefillLastRow(
        CudaQwen3MoeHybridFixture fixture, int[] tokenIds, int[] positions, string ptxDir, bool useKvCache)
    {
        using var model = CudaQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(
            fixture.Config, fixture.Layers, fixture.OutputNormWeight,
            fixture.TokenEmbedPtr, QuantizationType.F32,
            fixture.OutputWeightPtr, QuantizationType.F32, VocabSize, HiddenSize,
            deviceId: 0, ptxDir: ptxDir);
        if (useKvCache)
        {
            using var kv = new SimpleKvCache(model.AttentionLayerCount, NumKvHeads, HeadDim, MaxSeqLen);
            using ITensor logits = model.Forward(tokenIds, positions, deviceId: -1, kv);
            return CopyLastRow(logits, tokenIds.Length);
        }
        else
        {
            using ITensor logits = model.Forward(tokenIds, positions, deviceId: -1);
            return CopyLastRow(logits, tokenIds.Length);
        }
    }

    private static float[] CopyLastRow(ITensor logits, int seqLen)
    {
        Assert.Equal(seqLen, logits.Shape[0]);
        Assert.Equal(VocabSize, logits.Shape[1]);
        var span = new ReadOnlySpan<float>((void*)logits.DataPointer, seqLen * VocabSize);
        return span.Slice((seqLen - 1) * VocabSize, VocabSize).ToArray();
    }

    private void AssertLogitsMatch(float[] cpu, float[] cuda)
    {
        Assert.Equal(cpu.Length, cuda.Length);

        // Emit the full row pair for diagnostic context — these tests are diagnostic-first
        // and the deltas matter when triaging a divergence.
        _out.WriteLine("col | cpu        | cuda       | |diff|");
        _out.WriteLine("----+------------+------------+----------");
        for (int c = 0; c < cpu.Length; c++)
        {
            _out.WriteLine($"{c,3} | {cpu[c],10:F6} | {cuda[c],10:F6} | {MathF.Abs(cpu[c] - cuda[c]):E3}");
        }

        for (int c = 0; c < cpu.Length; c++)
        {
            float pref = cpu[c];
            float incr = cuda[c];
            Assert.True(float.IsFinite(pref), $"col={c}: cpu logit non-finite: {pref}");
            Assert.True(float.IsFinite(incr), $"col={c}: cuda logit non-finite: {incr}");
            float diff = MathF.Abs(pref - incr);
            float bar = AbsTol + RelTol * MathF.Abs(pref);
            Assert.True(diff <= bar,
                $"col={c}: cpu={pref:F6} vs cuda={incr:F6} (|diff|={diff:E3} > {bar:E3})");
        }
    }

    // ──────────────────────────────────────────────────────────────────────────
    //  Fixture
    // ──────────────────────────────────────────────────────────────────────────

    /// <summary>
    /// Synthetic Qwen3MoeHybrid weight fixture in unmanaged memory. Mirrors the private
    /// fixture in <c>Qwen3MoeHybridTransformerModelTests</c> but is internally visible to
    /// keep the parity tests fully self-contained without disturbing the CPU test file.
    /// </summary>
    /// <remarks>
    /// All projections are F32, 64-byte-aligned via <see cref="NativeMemory.AlignedAlloc"/>.
    /// The fixture owns every <see cref="nint"/> allocation and frees them in
    /// <see cref="Dispose"/>; both CPU and CUDA <c>BuildFromPrebuiltWeights</c> contracts
    /// state the caller retains ownership of the input pointers, so both models can be
    /// constructed and disposed inside this fixture's lifetime.
    /// </remarks>
    internal sealed unsafe class CudaQwen3MoeHybridFixture : IDisposable
    {
        private readonly List<nint> _allocs = new();
        public ModelConfig Config = null!;
        public Qwen3MoeLayerWeights[] Layers = null!;
        public float[] OutputNormWeight = null!;
        public nint TokenEmbedPtr;
        public nint OutputWeightPtr;

        /// <summary>The routed-expert intermediate width of this fixture (default 32 = hidden; the LoRA tests also build 48 so in/out dims differ, #2108).</summary>
        private int _moeI = MoeIntermediate;

        public static CudaQwen3MoeHybridFixture Build(
            int seed, float sharedGateAmplitude = 0.05f, bool gdnOnly = false, int moeIntermediate = MoeIntermediate)
        {
            var b = new CudaQwen3MoeHybridFixture { _moeI = moeIntermediate };
            b.BuildInternal(seed, sharedGateAmplitude, gdnOnly);
            return b;
        }

        private void BuildInternal(int seed, float sharedGateAmplitude, bool gdnOnly)
        {
            var rng = new Random(seed);

            HybridLayerKind[] kinds = gdnOnly
                ? [HybridLayerKind.GatedDeltaNet, HybridLayerKind.GatedDeltaNet]
                : [HybridLayerKind.GatedDeltaNet, HybridLayerKind.Attention];
            int[] headCountKv = gdnOnly ? [0, 0] : [0, NumKvHeads];
            int[] ffnLen = [0, 0];

            var layout = new HybridLayerLayout
            {
                LayerKind = kinds,
                HeadCountKv = headCountKv,
                FeedForwardLength = ffnLen,
            };

            var gdnConfig = new GatedDeltaNetConfig(
                FullAttnInterval: 2,
                NVHead: NVHead,
                NKHead: NKHead,
                DState: DState,
                DInner: DInner,
                DConv: DConv);

            var moeConfig = new MoeConfig
            {
                NumExperts = NumExperts,
                NumExpertsPerTok = NumExpertsPerTok,
                MoeIntermediateSize = _moeI,
                NormTopKProb = true,
                SharedExpertIntermediateSize = SharedIntermediate,
                NumSharedExperts = 1,
                HasSharedExpertGate = true,
                DecoderSparseStep = 1,
            };

            Config = new ModelConfig
            {
                Architecture = Architecture.Qwen3MoeHybrid,
                VocabSize = VocabSize,
                HiddenSize = HiddenSize,
                IntermediateSize = 0,
                NumLayers = 2,
                NumAttentionHeads = NumAttentionHeads,
                NumKvHeads = NumKvHeads,
                HeadDim = HeadDim,
                MaxSequenceLength = MaxSeqLen,
                AttentionType = AttentionType.GQA,
                PositionEncodingType = PositionEncodingType.RoPE,
                RoPEConfig = new RoPEConfig(Theta: 10000.0f, DimensionCount: RopeDim, Type: RoPEType.NeoX),
                ActivationFunction = ActivationFunction.SiLU,
                NormType = NormType.RMSNorm,
                NormEpsilon = 1e-5f,
                TiedEmbeddings = false,
                HybridLayout = layout,
                GdnConfig = gdnConfig,
                Moe = moeConfig,
                ChatTemplate = null,
            };

            TokenEmbedPtr = AllocFloatsUniform(VocabSize * HiddenSize, rng, 0.05f);
            OutputNormWeight = FillNormVec(HiddenSize, rng);
            OutputWeightPtr = AllocFloatsUniform(VocabSize * HiddenSize, rng, 0.05f);

            Layers = new Qwen3MoeLayerWeights[2];

            Layers[0] = new Qwen3MoeLayerWeights
            {
                AttnNormWeight = FillNormVec(HiddenSize, rng),
                PostAttnNormWeight = FillNormVec(HiddenSize, rng),
                Gdn = BuildGdn(rng),
                FullAttn = null,
                Moe = BuildMoe(rng, sharedGateAmplitude),
            };

            Layers[1] = gdnOnly
                ? new Qwen3MoeLayerWeights
                {
                    AttnNormWeight = FillNormVec(HiddenSize, rng),
                    PostAttnNormWeight = FillNormVec(HiddenSize, rng),
                    Gdn = BuildGdn(rng),
                    FullAttn = null,
                    Moe = BuildMoe(rng, sharedGateAmplitude),
                }
                : new Qwen3MoeLayerWeights
                {
                    AttnNormWeight = FillNormVec(HiddenSize, rng),
                    PostAttnNormWeight = FillNormVec(HiddenSize, rng),
                    Gdn = null,
                    FullAttn = BuildFullAttn(rng),
                    Moe = BuildMoe(rng, sharedGateAmplitude),
                };
        }

        /// <summary>#2089: clears the low 16 bits of every GDN alpha/beta gate so each value is exactly a BF16 widened by a shift (what Bonsai 2.5 ships as F32).</summary>
        public void MaskGatesToExactBf16()
        {
            foreach (var layer in Layers)
            {
                if (layer.Gdn is not { } g) continue;
                MaskLow16(g.AlphaWeight, g.AlphaInputDim * g.AlphaOutputDim);
                MaskLow16(g.BetaWeight, g.BetaInputDim * g.BetaOutputDim);
            }
        }

        /// <summary>#2239: clears the low 16 bits of every MoE router weight so the F32 router is exactly BF16 (what the Qwen4-35B GGUF stores), which makes BF16 the lossless default format.</summary>
        public void MaskRouterToExactBf16()
        {
            foreach (var layer in Layers)
            {
                if (layer.Moe is not { } m) continue;
                var g = System.Runtime.InteropServices.MemoryMarshal.CreateSpan(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(m.Gate), m.Gate.Length);
                for (int i = 0; i < g.Length; i++) g[i] = BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(g[i]) & 0xFFFF0000u);
            }
        }

        private static void MaskLow16(nint p, int count)
        {
            uint* w = (uint*)p;
            for (int i = 0; i < count; i++) w[i] &= 0xFFFF0000u;
        }

        private GdnTokenMixingWeights BuildGdn(Random rng)
        {
            int convDim = (2 * NKHead + NVHead) * DState;
            int gdnKDim = NKHead * DState;
            int gdnVDim = NVHead * DState;
            int qkvOut = 2 * gdnKDim + gdnVDim;

            return new GdnTokenMixingWeights
            {
                QkvWeight = AllocFloatsUniform(HiddenSize * qkvOut, rng, 0.05f),
                QkvQuantType = QuantizationType.F32,
                QkvInputDim = HiddenSize,
                QkvOutputDim = qkvOut,
                GateWeight = AllocFloatsUniform(HiddenSize * gdnVDim, rng, 0.05f),
                GateQuantType = QuantizationType.F32,
                GateInputDim = HiddenSize,
                GateOutputDim = gdnVDim,
                A = NegativeRandom(NVHead, rng),
                AlphaWeight = AllocFloatsUniform(HiddenSize * NVHead, rng, 0.05f),
                AlphaQuantType = QuantizationType.F32,
                AlphaInputDim = HiddenSize,
                AlphaOutputDim = NVHead,
                BetaWeight = AllocFloatsUniform(HiddenSize * NVHead, rng, 0.05f),
                BetaQuantType = QuantizationType.F32,
                BetaInputDim = HiddenSize,
                BetaOutputDim = NVHead,
                Conv1dWeight = FillRandom(DConv * convDim, rng, 0.1f),
                Conv1dBias = new float[convDim],
                DtBias = FillRandom(NVHead, rng, 0.1f),
                SsmNormWeight = FillNormVec(DState, rng),
                OutWeight = AllocFloatsUniform(gdnVDim * HiddenSize, rng, 0.05f),
                OutQuantType = QuantizationType.F32,
                OutInputDim = gdnVDim,
                OutOutputDim = HiddenSize,
            };
        }

        private Qwen3FullAttnWeights BuildFullAttn(Random rng)
        {
            int qOut = 2 * NumAttentionHeads * HeadDim;
            int kvOut = NumKvHeads * HeadDim;
            int oIn = NumAttentionHeads * HeadDim;
            return new Qwen3FullAttnWeights
            {
                QWeight = AllocFloatsUniform(HiddenSize * qOut, rng, 0.05f),
                QQuantType = QuantizationType.F32,
                QInputDim = HiddenSize,
                QOutputDim = qOut,
                KWeight = AllocFloatsUniform(HiddenSize * kvOut, rng, 0.05f),
                KQuantType = QuantizationType.F32,
                KInputDim = HiddenSize,
                KOutputDim = kvOut,
                VWeight = AllocFloatsUniform(HiddenSize * kvOut, rng, 0.05f),
                VQuantType = QuantizationType.F32,
                VInputDim = HiddenSize,
                VOutputDim = kvOut,
                OWeight = AllocFloatsUniform(oIn * HiddenSize, rng, 0.05f),
                OQuantType = QuantizationType.F32,
                OInputDim = oIn,
                OOutputDim = HiddenSize,
                NumKvHeads = NumKvHeads,
                QNormWeight = FillNormVec(HeadDim, rng),
                KNormWeight = FillNormVec(HeadDim, rng),
            };
        }

        private MoeLayerWeights BuildMoe(Random rng, float sharedGateAmplitude)
        {
            float[] gate = FillRandom(NumExperts * HiddenSize, rng, 0.05f);
            var w1 = new nint[NumExperts];
            var w2 = new nint[NumExperts];
            var w3 = new nint[NumExperts];
            for (int e = 0; e < NumExperts; e++)
            {
                w1[e] = AllocFloatsUniform(_moeI * HiddenSize, rng, 0.05f);
                w2[e] = AllocFloatsUniform(HiddenSize * _moeI, rng, 0.05f);
                w3[e] = AllocFloatsUniform(_moeI * HiddenSize, rng, 0.05f);
            }
            nint[] sharedGate = [AllocFloatsUniform(SharedIntermediate * HiddenSize, rng, 0.05f)];
            nint[] sharedUp = [AllocFloatsUniform(SharedIntermediate * HiddenSize, rng, 0.05f)];
            nint[] sharedDown = [AllocFloatsUniform(HiddenSize * SharedIntermediate, rng, 0.05f)];
            float[] sharedExpertGate = FillRandom(HiddenSize, rng, sharedGateAmplitude);

            return new MoeLayerWeights(
                gate: gate,
                w1: w1, w2: w2, w3: w3,
                numExperts: NumExperts,
                numExpertsPerTok: NumExpertsPerTok,
                hiddenSize: HiddenSize,
                intermediateSize: _moeI,
                normTopKProb: true,
                sharedGateProj: sharedGate,
                sharedUpProj: sharedUp,
                sharedDownProj: sharedDown,
                sharedIntermediateSize: SharedIntermediate,
                sharedExpertGate: sharedExpertGate);
        }

        private nint AllocFloatsUniform(int count, Random rng, float amplitude)
        {
            nint ptr = (nint)NativeMemory.AlignedAlloc((nuint)((long)count * sizeof(float)), 64);
            _allocs.Add(ptr);
            float* dst = (float*)ptr;
            for (int i = 0; i < count; i++)
                dst[i] = ((float)rng.NextDouble() * 2f - 1f) * amplitude;
            return ptr;
        }

        private static float[] FillRandom(int count, Random rng, float amplitude)
        {
            var arr = new float[count];
            for (int i = 0; i < count; i++)
                arr[i] = ((float)rng.NextDouble() * 2f - 1f) * amplitude;
            return arr;
        }

        private static float[] FillNormVec(int count, Random rng)
        {
            var arr = new float[count];
            for (int i = 0; i < count; i++)
                arr[i] = 1.0f + ((float)rng.NextDouble() * 2f - 1f) * 0.05f;
            return arr;
        }

        private static float[] NegativeRandom(int count, Random rng)
        {
            var arr = new float[count];
            for (int i = 0; i < count; i++)
                arr[i] = -((float)rng.NextDouble() * 0.5f + 0.1f);
            return arr;
        }

        public void Dispose()
        {
            foreach (var p in _allocs)
                NativeMemory.AlignedFree((void*)p);
            _allocs.Clear();
        }
    }
}
