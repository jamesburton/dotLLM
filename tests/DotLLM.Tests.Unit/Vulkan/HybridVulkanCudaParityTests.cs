using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Parity tests for <see cref="HybridVulkanCudaTransformerModel"/>:
/// the Vulkan+CUDA layer-split path must produce logits within a
/// tolerance band of the pure-CUDA reference on the same weights.
/// </summary>
/// <remarks>
/// <para>
/// <b>Architecture.</b> A 4-layer synthetic dense GQA fixture (hidden=32,
/// heads=2, KVheads=1, headDim=16, intermediate=32) is parameterised over
/// three split points:
/// <list type="bullet">
///   <item>numVulkanLayers=1 (split at boundary 1/3) — catches off-by-one
///   bugs where layer 0 ≡ global index ≡ local index, masking reindex errors.</item>
///   <item>numVulkanLayers=2 (mid-stack) — original M1 split; exercises
///   the two-independent-0-based-remap property (weights + KV cache).</item>
///   <item>numVulkanLayers=3 (split at L-1) — only one CUDA layer; exercises
///   the single-element edge case in the CUDA loop and firstLayer=3 offset
///   in <see cref="CudaWeights.LoadFromGguf"/>.</item>
/// </list>
/// Both prefill and decode are run for each split so the three-way coverage
/// catches both the activation handoff path and the KV-cache indexing path.
/// </para>
/// <para>
/// <b>Tolerance band.</b> The hybrid path stacks two error sources on top of
/// pure-CUDA FP16 noise: the FP32→FP16 convert at the CUDA upload and the
/// Vulkan FP32-precision layer body accumulated over N layers.
/// The tolerance is empirically widened to accommodate this (5e-2 abs / 1e-1
/// rel) compared with the pure-CUDA parity tests (1.5e-3 abs / 5e-3 rel),
/// reflecting the precision difference between Vulkan FP32 and CUDA FP16
/// layer body.
/// </para>
/// <para>
/// <b>What the split parameterisation discriminates.</b>
/// Split=1: wrong <c>_cudaWeights.Layers[layer]</c> (missing firstLayer offset)
/// reads layer 1 data for layer 0 — immediate OOB or silent garbage. Split=3:
/// same bug surfaces on the first-CUDA-layer norm at local index 0 but global
/// index 3. A wrong <c>cacheLayer = layer</c> (missing <c>- numVulkanLayers</c>
/// offset) causes an out-of-bounds read in <see cref="HybridVulkanCudaKvCache"/>
/// at decode step 2 — split=1 catches it because <c>cacheLayer=1</c> would
/// read slot 1 from a 3-slot CUDA cache, while split=3 gives only 1 slot.
/// </para>
/// <para>
/// <b>Skip behaviour.</b> Skips cleanly when either a Vulkan or a CUDA
/// device is unavailable (<see cref="IsBothAvailable"/> — no vendor
/// requirement; a single physical GPU exposing both a Vulkan ICD and the
/// CUDA driver, e.g. an NVIDIA card, satisfies this and runs the real
/// split forward pass on both backends), or when the PTX/SPIR-V kernel
/// directories cannot be located.
/// </para>
/// </remarks>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class HybridVulkanCudaParityTests
{
    private readonly ITestOutputHelper _out;
    public HybridVulkanCudaParityTests(ITestOutputHelper output) => _out = output;

    // ── Fixture shape ───────────────────────────────────────────────────────
    private const int VocabSize = 8;
    private const int HiddenSize = 32;
    private const int NumAttentionHeads = 2;
    private const int NumKvHeads = 1;
    private const int HeadDim = 16;
    private const int RopeDim = 16;
    private const int IntermediateSize = 32;
    private const int NumLayers = 4;
    private const int MaxSeqLen = 8;

    // Three split points: 1 (min), 2 (mid), 3 (L-1 = max).
    // Split at 1: numVulkanLayers=1, numCudaLayers=3, firstLayer=1
    // Split at 2: numVulkanLayers=2, numCudaLayers=2, firstLayer=2  (original M1 point)
    // Split at 3: numVulkanLayers=3, numCudaLayers=1, firstLayer=3
    public static TheoryData<int> SplitPoints => new() { 1, 2, 3 };

    // Tolerance: Vulkan runs FP32 for layer bodies; CUDA runs FP16.
    // The FP32→FP16 conversion at the handoff introduces rounding at every
    // hidden-state element. Over N Vulkan layers + boundary + (L-N) CUDA
    // layers this accumulates. We use 5e-2 abs / 1e-1 rel — well above
    // empirical noise but below the ~0.5 jump caused by a real boundary bug
    // (mirroring the evidence in HybridTransformerModelSplitParityTests at ~600×).
    private const float AbsTol = 5e-2f;
    private const float RelTol = 1e-1f;

    private static bool IsBothAvailable()
        => VulkanDevice.IsAvailable() && IsCudaDriverPresent();

    private static bool IsCudaDriverPresent()
    {
        string lib = OperatingSystem.IsWindows()
            ? "nvcuda.dll" : "libcuda.so.1";
        if (!NativeLibrary.TryLoad(lib, out nint h)) return false;
        NativeLibrary.Free(h);
        return CudaAvailableProbe();
    }

    [System.Runtime.CompilerServices.MethodImpl(
        System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static bool CudaAvailableProbe() => CudaDevice.IsAvailable();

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

    private static string? FindSpvDir()
    {
        var candidates = new[]
        {
            Path.Combine(AppContext.BaseDirectory, "spv"),
            Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "vulkan", "spv"),
        };
        foreach (var dir in candidates)
        {
            var full = Path.GetFullPath(dir);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.spv").Length > 0)
                return full;
        }
        return null;
    }

    /// <summary>
    /// Prefill parity: 4-token sequence, NeoX RoPE, split point parameterised
    /// over {1, 2, 3}. Hybrid logits must match pure-CUDA within the tolerance
    /// band at the last-token position.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(SplitPoints))]
    public void HybridVulkanCuda_DenseNeoxRope_PrefillVsCuda_LastTokenLogitsMatch(int numVulkanLayers)
    {
        Skip.IfNot(IsBothAvailable(), "Both Vulkan and CUDA GPU must be available.");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir is null, "PTX files not found; build with CUDA Toolkit.");
        string? spvDir = FindSpvDir();
        Skip.If(spvDir is null, "SPIR-V shader files not found; build with Vulkan SDK.");

        int[] tokenIds = [3, 1, 4, 2];
        int[] positions = [0, 1, 2, 3];

        using var fixture = DenseFixture.Build(seed: 42, ropeType: RoPEType.NeoX);

        float[] cudaLast = RunCudaLastRow(fixture, tokenIds, positions, ptxDir!);
        float[] hybridLast = RunHybridLastRow(fixture, tokenIds, positions, numVulkanLayers, ptxDir!, spvDir!);

        AssertLogitsMatch(cudaLast, hybridLast, $"NeoX-prefill/split={numVulkanLayers}");
    }

    /// <summary>
    /// Single-token decode parity: NeoX RoPE decode step (positions=[4]),
    /// split point parameterised over {1, 2, 3}.
    /// Exercises the KV-cache path — specifically that both the weight array
    /// and <see cref="HybridVulkanCudaKvCache"/> use independently-0-based
    /// (local) layer indices, not global layer indices.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(SplitPoints))]
    public void HybridVulkanCuda_DenseNeoxRope_DecodeVsCuda_LastTokenLogitsMatch(int numVulkanLayers)
    {
        Skip.IfNot(IsBothAvailable(), "Both Vulkan and CUDA GPU must be available.");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir is null, "PTX files not found; build with CUDA Toolkit.");
        string? spvDir = FindSpvDir();
        Skip.If(spvDir is null, "SPIR-V shader files not found; build with Vulkan SDK.");

        // Prefill 4 tokens, then decode one more (position=4).
        int[] prefillIds = [3, 1, 4, 2];
        int[] prefillPos = [0, 1, 2, 3];
        int[] decodeIds = [5];
        int[] decodePos = [4];

        using var fixture = DenseFixture.Build(seed: 42, ropeType: RoPEType.NeoX);

        // Run pure-CUDA path with KV cache.
        float[] cudaLast = RunCudaDecodeLastRow(fixture, prefillIds, prefillPos, decodeIds, decodePos, ptxDir!);

        // Run hybrid path with KV cache.
        float[] hybridLast = RunHybridDecodeLastRow(fixture, prefillIds, prefillPos, decodeIds, decodePos,
            numVulkanLayers, ptxDir!, spvDir!);

        AssertLogitsMatch(cudaLast, hybridLast, $"NeoX-decode/split={numVulkanLayers}");
    }

    /// <summary>
    /// LoRA across the Vulkan + CUDA hybrid (#2143): the Vulkan half applies its window of the adapter (F32 factors on the iGPU), the CUDA half its window (F16 factors on the
    /// CUDA device), each with local layer indices. Prefill and decode (KV across both halves) under an adapter equal the pure-CUDA model under the same adapter within the
    /// established hybrid band (the halves differ only in factor precision and kernels); the adapter measurably acts; a base request afterwards equals base.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(SplitPoints))]
    public void HybridVulkanCuda_UnderAnAdapter_MatchesPureCudaUnderTheSameAdapter(int numVulkanLayers)
    {
        Skip.IfNot(IsBothAvailable(), "Both Vulkan and CUDA GPU must be available.");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir is null, "PTX files not found; build with CUDA Toolkit.");
        string? spvDir = FindSpvDir();
        Skip.If(spvDir is null, "SPIR-V shader files not found; build with Vulkan SDK.");

        int[] preIds = [3, 1, 4, 2]; int[] prePos = [0, 1, 2, 3];
        int[] decIds = [5]; int[] decPos = [4];
        using var fixture = DenseFixture.Build(seed: 42, ropeType: RoPEType.NeoX);
        using var adapter = DotLLM.Tests.Unit.Cuda.DenseSyntheticLoraAdapter.Build("a", 7, NumLayers, HiddenSize, NumAttentionHeads * HeadDim, NumKvHeads * HeadDim, IntermediateSize);
        using var other = DotLLM.Tests.Unit.Cuda.DenseSyntheticLoraAdapter.Build("b", 19, NumLayers, HiddenSize, NumAttentionHeads * HeadDim, NumKvHeads * HeadDim, IntermediateSize);

        float[] cudaBase, cudaA, cudaB, cudaDecA;
        using (var cuda = CudaTransformerModel.BuildFromPrebuiltWeights(fixture.Weights, fixture.Config, deviceId: 0, ptxDir: ptxDir!))
        {
            using (ITensor t = cuda.Forward(preIds, prePos, deviceId: 0)) cudaBase = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
            using (ITensor t = cuda.Forward(preIds, prePos, 0, null, adapter)) cudaA = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
            using (ITensor t = cuda.Forward(preIds, prePos, 0, null, other)) cudaB = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
            using var kv = cuda.CreateKvCache(MaxSeqLen);
            using (var _ = cuda.Forward(preIds, prePos, 0, kv, adapter)) { }
            using (ITensor t = cuda.Forward(decIds, decPos, 0, kv, adapter)) cudaDecA = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
        }
        Assert.True(DotLLM.Tests.Unit.Cuda.DenseSyntheticLoraAdapter.MaxAbsDiff(cudaBase, cudaA) > 1e-2f, "adapter A must visibly act");
        // Substitution: the base output stands in for a hybrid that dropped the adapter; the SAME (wide) hybrid band must reject it, or the matches below prove nothing.
        Assert.ThrowsAny<Exception>(() => AssertLogitsMatch(cudaA, cudaBase, "substitution: base vs adapter"));

        using var device = VulkanDevice.Create();
        using var model = HybridVulkanCudaTransformerModel.BuildFromPrebuiltWeights(
            fixture.Weights, fixture.Config, numVulkanLayers: numVulkanLayers, vulkanDevice: device, cudaDeviceId: 0, spvDir: spvDir!, ptxDir: ptxDir!);
        Assert.True(((IModel)model).SupportsRuntimeLora);
        float[] hA, hBase, hB, hBase2, hDecA;
        using (ITensor t = model.Forward(preIds, prePos, 0, null, adapter)) hA = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
        using (ITensor t = model.Forward(preIds, prePos, deviceId: -1)) hBase = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
        using (ITensor t = model.Forward(preIds, prePos, 0, null, other)) hB = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
        using (ITensor t = model.Forward(preIds, prePos, deviceId: -1)) hBase2 = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
        using var hkv = model.CreateKvCache(MaxSeqLen);
        using (var _ = model.Forward(preIds, prePos, 0, hkv, adapter)) { }
        using (ITensor t = model.Forward(decIds, decPos, 0, hkv, adapter)) hDecA = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();

        AssertLogitsMatch(cudaA, hA, $"lora-A-prefill/split={numVulkanLayers}");
        AssertLogitsMatch(cudaBase, hBase, $"lora-base-after-A/split={numVulkanLayers}");
        AssertLogitsMatch(cudaB, hB, $"lora-B-prefill/split={numVulkanLayers}");
        AssertLogitsMatch(cudaBase, hBase2, $"lora-base-after-B/split={numVulkanLayers}");
        AssertLogitsMatch(cudaDecA, hDecA, $"lora-A-decode/split={numVulkanLayers}");
    }

    /// <summary>
    /// One adapter per site class, hybrid split 2 vs pure CUDA under the same adapter. The hybrid band (AbsTol 5e-2) is wide, so an every-site adapter can hide a dropped
    /// site; each class alone, at an amplitude that moves the logits by far more than the band, cannot. Because that band is too wide to be failed by a base output (seen on a runner for k_proj), each case also compares the adapter's DELTA over each model's own base, with a substitution (a zero delta) that must fail the same bound.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(DotLLM.Tests.Unit.Cuda.DenseSyntheticLoraAdapter.SiteClasses), MemberType = typeof(DotLLM.Tests.Unit.Cuda.DenseSyntheticLoraAdapter))]
    public void HybridVulkanCuda_SingleSiteAdapter_MatchesPureCuda(string site)
    {
        Skip.IfNot(IsBothAvailable(), "Both Vulkan and CUDA GPU must be available.");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir is null, "PTX files not found; build with CUDA Toolkit.");
        string? spvDir = FindSpvDir();
        Skip.If(spvDir is null, "SPIR-V shader files not found; build with Vulkan SDK.");
        int[] ids = [3, 1, 4, 2]; int[] pos = [0, 1, 2, 3];
        using var fixture = DenseFixture.Build(seed: 42, ropeType: RoPEType.NeoX);
        using var adapter = DotLLM.Tests.Unit.Cuda.DenseSyntheticLoraAdapter.Build("one-" + site, 11, NumLayers, HiddenSize, NumAttentionHeads * HeadDim, NumKvHeads * HeadDim, IntermediateSize, amp: 1.0f, only: [site]);

        float[] cudaBase, cudaA;
        using (var cuda = CudaTransformerModel.BuildFromPrebuiltWeights(fixture.Weights, fixture.Config, deviceId: 0, ptxDir: ptxDir!))
        {
            using (ITensor t = cuda.Forward(ids, pos, deviceId: 0)) cudaBase = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
            using (ITensor t = cuda.Forward(ids, pos, 0, null, adapter)) cudaA = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
        }
        float effect = DotLLM.Tests.Unit.Cuda.DenseSyntheticLoraAdapter.MaxAbsDiff(cudaBase, cudaA);
        _out.WriteLine($"[{site}] pure-CUDA adapter effect max|dlogit|={effect:E3}");
        using var device = VulkanDevice.Create();
        using var model = HybridVulkanCudaTransformerModel.BuildFromPrebuiltWeights(
            fixture.Weights, fixture.Config, numVulkanLayers: 2, vulkanDevice: device, cudaDeviceId: 0, spvDir: spvDir!, ptxDir: ptxDir!);
        float[] hA;
        using (ITensor t = model.Forward(ids, pos, 0, null, adapter)) hA = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
        AssertLogitsMatch(cudaA, hA, $"lora-{site}/split=2");

        // The element-wise band above (AbsTol 5e-2 + RelTol 0.1 x |ref|) is too wide to see a dropped k_proj: on the RTX 3060 the base output sat INSIDE it although the adapter moved
        // the logits by 0.46, so a "base must fail the band" substitution cannot discriminate here. The discriminator is the adapter's own DELTA: what the hybrid's adapter adds over
        // the hybrid's own base must match what pure CUDA's adapter adds over its base, to a fraction of the effect. A half that drops the site loses its share of the delta.
        float[] hBase;
        using (ITensor t = model.Forward(ids, pos, deviceId: -1)) hBase = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
        var cudaDelta = new float[VocabSize]; var hybridDelta = new float[VocabSize]; var zero = new float[VocabSize];
        for (int c = 0; c < VocabSize; c++) { cudaDelta[c] = cudaA[c] - cudaBase[c]; hybridDelta[c] = hA[c] - hBase[c]; }
        float deltaBound = 0.2f * effect + 0.5f * AbsTol;
        float deltaErr = DotLLM.Tests.Unit.Cuda.DenseSyntheticLoraAdapter.MaxAbsDiff(cudaDelta, hybridDelta);
        float droppedErr = DotLLM.Tests.Unit.Cuda.DenseSyntheticLoraAdapter.MaxAbsDiff(cudaDelta, zero);   // substitution: a hybrid that applied no adapter has a zero delta
        _out.WriteLine($"[{site}] delta error hybrid-vs-cuda={deltaErr:E3}  dropped-adapter delta error={droppedErr:E3}  bound={deltaBound:E3}");
        Assert.True(droppedErr > deltaBound, $"{site}: the delta check cannot tell a dropped adapter (error {droppedErr:E3}) from a match (bound {deltaBound:E3}); raise amp");
        Assert.True(deltaErr <= deltaBound, $"{site}: the hybrid's adapter delta differs from pure CUDA's by {deltaErr:E3} (bound {deltaBound:E3}): a half does not apply this site");
    }

    /// <summary>The pipelined batch carries each request's own adapter through both halves: A, none and B in one <c>ForwardBatchedPipelined</c> equal the per-request forwards.</summary>
    [SkippableFact]
    public void HybridVulkanCuda_PipelinedBatch_MixedAdapters_EachRequestGetsItsOwn()
    {
        Skip.IfNot(IsBothAvailable(), "Both Vulkan and CUDA GPU must be available.");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir is null, "PTX files not found; build with CUDA Toolkit.");
        string? spvDir = FindSpvDir();
        Skip.If(spvDir is null, "SPIR-V shader files not found; build with Vulkan SDK.");
        int[] ids = [3, 1, 4, 2]; int[] pos = [0, 1, 2, 3];
        using var fixture = DenseFixture.Build(seed: 42, ropeType: RoPEType.NeoX);
        using var a = DotLLM.Tests.Unit.Cuda.DenseSyntheticLoraAdapter.Build("a", 7, NumLayers, HiddenSize, NumAttentionHeads * HeadDim, NumKvHeads * HeadDim, IntermediateSize);
        using var b = DotLLM.Tests.Unit.Cuda.DenseSyntheticLoraAdapter.Build("b", 19, NumLayers, HiddenSize, NumAttentionHeads * HeadDim, NumKvHeads * HeadDim, IntermediateSize);
        DotLLM.Core.Lora.ILoraAdapter?[] adapters = [a, null, b];

        using var device = VulkanDevice.Create();
        using var model = HybridVulkanCudaTransformerModel.BuildFromPrebuiltWeights(
            fixture.Weights, fixture.Config, numVulkanLayers: 2, vulkanDevice: device, cudaDeviceId: 0, spvDir: spvDir!, ptxDir: ptxDir!);
        var expected = new List<float[]>();
        foreach (var ad in adapters)
            using (ITensor t = ad is null ? model.Forward(ids, pos, deviceId: -1) : model.Forward(ids, pos, 0, null, ad))
                expected.Add(new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray());
        Assert.True(DotLLM.Tests.Unit.Cuda.DenseSyntheticLoraAdapter.MaxAbsDiff(expected[0], expected[1]) > 1e-2f
                    && DotLLM.Tests.Unit.Cuda.DenseSyntheticLoraAdapter.MaxAbsDiff(expected[0], expected[2]) > 1e-2f, "A, base and B must be distinguishable");

        var kvs = adapters.Select(_ => model.CreateKvCache(MaxSeqLen)).ToArray();
        try
        {
            var reqs = adapters.Select((ad, i) => new PipelinedRequest { TokenIds = ids, Positions = pos, KvCache = kvs[i], Adapter = ad }).ToList();
            var res = model.ForwardBatchedPipelined(reqs);
            try
            {
                for (int i = 0; i < res.Length; i++)
                    AssertLogitsMatch(expected[i], new ReadOnlySpan<float>((void*)res[i].DataPointer, VocabSize).ToArray(), $"pipelined-request-{i}");
            }
            finally { foreach (var r in res) r.Dispose(); }
        }
        finally { foreach (var k in kvs) k.Dispose(); }
    }

    // ── Runner helpers ──────────────────────────────────────────────────────

    private static float[] RunCudaLastRow(
        DenseFixture fixture, int[] tokenIds, int[] positions, string ptxDir)
    {
        using var model = CudaTransformerModel.BuildFromPrebuiltWeights(
            fixture.Weights, fixture.Config, deviceId: 0, ptxDir: ptxDir);
        using ITensor logits = model.Forward(tokenIds, positions, deviceId: 0);
        // CudaTransformerModel returns [1, vocabSize] (last token only).
        Assert.Equal(1, logits.Shape[0]);
        Assert.Equal(VocabSize, logits.Shape[1]);
        return new ReadOnlySpan<float>((void*)logits.DataPointer, VocabSize).ToArray();
    }

    private float[] RunHybridLastRow(
        DenseFixture fixture, int[] tokenIds, int[] positions,
        int numVulkanLayers, string ptxDir, string spvDir)
    {
        using var device = VulkanDevice.Create();
        using var model = HybridVulkanCudaTransformerModel.BuildFromPrebuiltWeights(
            fixture.Weights, fixture.Config, numVulkanLayers: numVulkanLayers,
            vulkanDevice: device, cudaDeviceId: 0, spvDir: spvDir, ptxDir: ptxDir);

        using ITensor logits = model.Forward(tokenIds, positions, deviceId: -1);
        Assert.Equal(1, logits.Shape[0]);
        Assert.Equal(VocabSize, logits.Shape[1]);
        return new ReadOnlySpan<float>((void*)logits.DataPointer, VocabSize).ToArray();
    }

    private static float[] RunCudaDecodeLastRow(
        DenseFixture fixture,
        int[] prefillIds, int[] prefillPos, int[] decodeIds, int[] decodePos,
        string ptxDir)
    {
        using var model = CudaTransformerModel.BuildFromPrebuiltWeights(
            fixture.Weights, fixture.Config, deviceId: 0, ptxDir: ptxDir);
        using var kvCache = model.CreateKvCache(MaxSeqLen);

        // Prefill
        using var _ = model.Forward(prefillIds, prefillPos, deviceId: 0, kvCache);

        // Decode
        using ITensor logits = model.Forward(decodeIds, decodePos, deviceId: 0, kvCache);
        Assert.Equal(1, logits.Shape[0]);
        Assert.Equal(VocabSize, logits.Shape[1]);
        return new ReadOnlySpan<float>((void*)logits.DataPointer, VocabSize).ToArray();
    }

    private float[] RunHybridDecodeLastRow(
        DenseFixture fixture,
        int[] prefillIds, int[] prefillPos, int[] decodeIds, int[] decodePos,
        int numVulkanLayers, string ptxDir, string spvDir)
    {
        using var device = VulkanDevice.Create();
        using var model = HybridVulkanCudaTransformerModel.BuildFromPrebuiltWeights(
            fixture.Weights, fixture.Config, numVulkanLayers: numVulkanLayers,
            vulkanDevice: device, cudaDeviceId: 0, spvDir: spvDir, ptxDir: ptxDir);
        using var kvCache = model.CreateKvCache(MaxSeqLen);

        // Prefill
        using var _ = model.Forward(prefillIds, prefillPos, deviceId: -1, kvCache);

        // Decode
        using ITensor logits = model.Forward(decodeIds, decodePos, deviceId: -1, kvCache);
        Assert.Equal(1, logits.Shape[0]);
        Assert.Equal(VocabSize, logits.Shape[1]);
        return new ReadOnlySpan<float>((void*)logits.DataPointer, VocabSize).ToArray();
    }

    // ── Assertion ──────────────────────────────────────────────────────────

    private void AssertLogitsMatch(float[] reference, float[] hybrid, string variant)
    {
        Assert.Equal(reference.Length, hybrid.Length);

        _out.WriteLine($"[{variant}] col | reference  | hybrid     | |diff|");
        _out.WriteLine($"[{variant}] ----+------------+------------+----------");
        float maxAbs = 0f;
        double sumSq = 0.0;
        for (int c = 0; c < reference.Length; c++)
        {
            float d = MathF.Abs(reference[c] - hybrid[c]);
            if (d > maxAbs) maxAbs = d;
            sumSq += (double)d * d;
            _out.WriteLine($"[{variant}] {c,3} | {reference[c],10:F6} | {hybrid[c],10:F6} | {d:E3}");
        }
        double rms = Math.Sqrt(sumSq / reference.Length);
        _out.WriteLine($"[{variant}] max|diff|={maxAbs:E3}  rms={rms:E3}  AbsTol={AbsTol:E3}");

        for (int c = 0; c < reference.Length; c++)
        {
            float refVal = reference[c];
            float hybVal = hybrid[c];
            Assert.True(float.IsFinite(refVal), $"{variant} col={c}: reference logit non-finite: {refVal}");
            Assert.True(float.IsFinite(hybVal), $"{variant} col={c}: hybrid logit non-finite: {hybVal}");
            float diff = MathF.Abs(refVal - hybVal);
            float bar = AbsTol + RelTol * MathF.Abs(refVal);
            Assert.True(diff <= bar,
                $"{variant} col={c}: ref={refVal:F6} vs hybrid={hybVal:F6} (|diff|={diff:E3} > {bar:E3})");
        }
    }

    // ── Fixture ─────────────────────────────────────────────────────────────

    /// <summary>
    /// Synthetic 4-layer dense transformer weight fixture in unmanaged memory.
    /// Mirrors <see cref="HybridTransformerModelSplitParityTests.DenseFixture"/>
    /// with an independent seed to verify the handoff under different weight distributions.
    /// </summary>
    /// <summary>
    /// A refusal only CUDA staging can see (#2152 review item 3): a Q8_0 factor (the CUDA stager has no Q8_0 path) on a CUDA-half layer only. Both halves' factors are
    /// prepared before the Vulkan half runs, so the refusal is typed and NEITHER half's KV advances (the Vulkan half used to have written its KV before the CUDA half
    /// staged); the next base decode equals pure CUDA. Split 2 (the bad layer is the last, on the CUDA half).
    /// </summary>
    [SkippableFact]
    public void HybridVulkanCuda_AdapterRefusedAtCudaStaging_LeavesBothHalvesKvUntouched()
    {
        Skip.IfNot(IsBothAvailable(), "Both Vulkan and CUDA GPU must be available.");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir is null, "PTX files not found; build with CUDA Toolkit.");
        string? spvDir = FindSpvDir();
        Skip.If(spvDir is null, "SPIR-V shader files not found; build with Vulkan SDK.");
        int[] preIds = [3, 1, 4, 2]; int[] prePos = [0, 1, 2, 3];
        int[] decIds = [5]; int[] decPos = [4];
        using var fixture = DenseFixture.Build(seed: 42, ropeType: RoPEType.NeoX);
        float[] cudaDec;
        using (var cuda = CudaTransformerModel.BuildFromPrebuiltWeights(fixture.Weights, fixture.Config, deviceId: 0, ptxDir: ptxDir!))
        {
            using var ckv = cuda.CreateKvCache(MaxSeqLen);
            using (var _ = cuda.Forward(preIds, prePos, 0, ckv)) { }
            using (ITensor t = cuda.Forward(decIds, decPos, 0, ckv)) cudaDec = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
        }

        using var device = VulkanDevice.Create();
        using var model = HybridVulkanCudaTransformerModel.BuildFromPrebuiltWeights(
            fixture.Weights, fixture.Config, numVulkanLayers: 2, vulkanDevice: device, cudaDeviceId: 0, spvDir: spvDir!, ptxDir: ptxDir!);
        using var kv = model.CreateKvCache(MaxSeqLen);
        using (var _ = model.Forward(preIds, prePos, 0, kv)) { }
        var hkv = (HybridVulkanCudaKvCache)kv;
        int lenV = hkv.VulkanCache.CurrentLength, lenC = hkv.CudaCache.CurrentLength;

        using var bad = new DotLLM.Core.Lora.LoraAdapter("q8-b", 2, 4f, ["q_proj"]);
        int qOut = NumAttentionHeads * HeadDim;
        bad.AddLayerWeights(NumLayers - 1, "q_proj", new DotLLM.Core.Lora.LoraLayerWeights(
            DotLLM.Core.Lora.LoraAdapter.AllocAligned((long)2 * qOut), DotLLM.Core.Lora.LoraAdapter.AllocAligned(64), HiddenSize, qOut,
            WeightDType: DotLLM.Core.Lora.LoraWeightDType.Q8_0));
        model.RequireAdapterAcceptable(bad);   // admission passes: only CUDA staging can refuse it
        // #2359: continuing the base-owned cache under an adapter is refused earlier (ownership); the staging refusal is exercised on a sequence the adapter may own (position 0).
        using var kv2 = model.CreateKvCache(MaxSeqLen);
        var hkv2 = (HybridVulkanCudaKvCache)kv2;
        var ex = Assert.Throws<DotLLM.Core.Lora.LoraNotSupportedException>(() => model.Forward(preIds, prePos, 0, kv2, bad));
        _out.WriteLine($"refusal: {ex.Message}");
        Assert.Equal(0, hkv2.VulkanCache.CurrentLength);   // the Vulkan half did not run
        Assert.Equal(0, hkv2.CudaCache.CurrentLength);
        Assert.Equal(lenV, hkv.VulkanCache.CurrentLength);
        Assert.Equal(lenC, hkv.CudaCache.CurrentLength);

        float[] hDec;
        using (ITensor t = model.Forward(decIds, decPos, 0, kv)) hDec = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
        AssertLogitsMatch(cudaDec, hDec, "base-decode-after-refusal/split=2");
    }
    /// <summary>
    /// An adapter on ONE layer (#2152 review): layer 0 leaves the CUDA half's window empty, the last layer the Vulkan half's (an empty Vulkan window used to size the
    /// LoRA scratch for zero-width sites and fail untyped). That half runs its base path. Split 2, vs pure CUDA by the adapter DELTA (the hybrid band is too wide for
    /// the outputs themselves), with the zero-delta substitution failing the same bound.
    /// </summary>
    [SkippableTheory]
    [InlineData(0)]
    [InlineData(NumLayers - 1)]
    public void HybridVulkanCuda_AdapterOnOneLayer_OtherHalfRunsBase_MatchesPureCuda(int layer)
    {
        Skip.IfNot(IsBothAvailable(), "Both Vulkan and CUDA GPU must be available.");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir is null, "PTX files not found; build with CUDA Toolkit.");
        string? spvDir = FindSpvDir();
        Skip.If(spvDir is null, "SPIR-V shader files not found; build with Vulkan SDK.");
        int[] ids = [3, 1, 4, 2]; int[] pos = [0, 1, 2, 3];
        using var fixture = DenseFixture.Build(seed: 42, ropeType: RoPEType.NeoX);
        using var adapter = DotLLM.Tests.Unit.Cuda.DenseSyntheticLoraAdapter.Build("one-layer", 13, NumLayers, HiddenSize, NumAttentionHeads * HeadDim, NumKvHeads * HeadDim, IntermediateSize, amp: 1.0f, onlyLayer: layer);
        float[] cBase, cA;
        using (var cuda = CudaTransformerModel.BuildFromPrebuiltWeights(fixture.Weights, fixture.Config, deviceId: 0, ptxDir: ptxDir!))
        {
            using (ITensor t = cuda.Forward(ids, pos, deviceId: 0)) cBase = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
            using (ITensor t = cuda.Forward(ids, pos, 0, null, adapter)) cA = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
        }
        using var device = VulkanDevice.Create();
        using var model = HybridVulkanCudaTransformerModel.BuildFromPrebuiltWeights(
            fixture.Weights, fixture.Config, numVulkanLayers: 2, vulkanDevice: device, cudaDeviceId: 0, spvDir: spvDir!, ptxDir: ptxDir!);
        float[] hBase, hA;
        using (ITensor t = model.Forward(ids, pos, deviceId: -1)) hBase = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
        using (ITensor t = model.Forward(ids, pos, 0, null, adapter)) hA = new ReadOnlySpan<float>((void*)t.DataPointer, VocabSize).ToArray();
        var dC = new float[VocabSize]; var dH = new float[VocabSize];
        for (int i = 0; i < VocabSize; i++) { dC[i] = cA[i] - cBase[i]; dH[i] = hA[i] - hBase[i]; }
        float effect = DotLLM.Tests.Unit.Cuda.DenseSyntheticLoraAdapter.MaxAbsDiff(dC, new float[VocabSize]);
        float bound = 0.2f * effect + 0.5f * AbsTol;
        float diff = DotLLM.Tests.Unit.Cuda.DenseSyntheticLoraAdapter.MaxAbsDiff(dC, dH);
        _out.WriteLine($"[layer {layer}] effect {effect:E3}, delta max|diff| {diff:E3}, bound {bound:E3}");
        Assert.True(effect > bound, $"substitution: a zero delta (off by {effect:E3}) must fail the bound {bound:E3}; raise the amplitude");
        Assert.True(diff <= bound, $"hybrid adapter delta differs from pure CUDA by {diff:E3} > {bound:E3}");
    }
    private sealed unsafe class DenseFixture : IDisposable
    {
        private readonly List<nint> _allocs = new();
        public ModelConfig Config = null!;
        public TransformerWeights Weights { get; private set; } = null!;

        public static DenseFixture Build(int seed, RoPEType ropeType)
        {
            var b = new DenseFixture();
            b.BuildInternal(seed, ropeType);
            return b;
        }

        private void BuildInternal(int seed, RoPEType ropeType)
        {
            var rng = new Random(seed);

            Config = new ModelConfig
            {
                Architecture = Architecture.Llama,
                VocabSize = VocabSize,
                HiddenSize = HiddenSize,
                IntermediateSize = IntermediateSize,
                NumLayers = NumLayers,
                NumAttentionHeads = NumAttentionHeads,
                NumKvHeads = NumKvHeads,
                HeadDim = HeadDim,
                MaxSequenceLength = MaxSeqLen,
                AttentionType = AttentionType.GQA,
                PositionEncodingType = PositionEncodingType.RoPE,
                RoPEConfig = new RoPEConfig(Theta: 10000.0f, DimensionCount: RopeDim, Type: ropeType),
                ActivationFunction = ActivationFunction.SiLU,
                NormType = NormType.RMSNorm,
                NormEpsilon = 1e-5f,
                TiedEmbeddings = false,
                ChatTemplate = null,
            };

            nint tokenEmbed = AllocFloatsUniform(VocabSize * HiddenSize, rng, 0.05f);
            float[] outputNorm = FillNormVec(HiddenSize, rng);
            nint output = AllocFloatsUniform(VocabSize * HiddenSize, rng, 0.05f);

            int qOut = NumAttentionHeads * HeadDim;
            int kvOut = NumKvHeads * HeadDim;
            int oIn = NumAttentionHeads * HeadDim;

            var layers = new TransformerLayerWeights[NumLayers];
            for (int i = 0; i < NumLayers; i++)
            {
                float[] attnNorm = FillNormVec(HiddenSize, rng);
                float[] ffnNorm = FillNormVec(HiddenSize, rng);

                nint qW = AllocFloatsUniform(qOut * HiddenSize, rng, 0.05f);
                nint kW = AllocFloatsUniform(kvOut * HiddenSize, rng, 0.05f);
                nint vW = AllocFloatsUniform(kvOut * HiddenSize, rng, 0.05f);
                nint oW = AllocFloatsUniform(HiddenSize * oIn, rng, 0.05f);

                nint gateW = AllocFloatsUniform(IntermediateSize * HiddenSize, rng, 0.05f);
                nint upW = AllocFloatsUniform(IntermediateSize * HiddenSize, rng, 0.05f);
                nint downW = AllocFloatsUniform(HiddenSize * IntermediateSize, rng, 0.05f);

                layers[i] = new TransformerLayerWeights(
                    attnNormWeight: attnNorm,
                    qWeight: qW, qQuantType: QuantizationType.F32, qOutputDim: qOut, qInputDim: HiddenSize,
                    kWeight: kW, kQuantType: QuantizationType.F32, kOutputDim: kvOut, kInputDim: HiddenSize,
                    vWeight: vW, vQuantType: QuantizationType.F32, vOutputDim: kvOut, vInputDim: HiddenSize,
                    oWeight: oW, oQuantType: QuantizationType.F32, oOutputDim: HiddenSize, oInputDim: oIn,
                    ffnNormWeight: ffnNorm,
                    gateWeight: gateW, gateQuantType: QuantizationType.F32, gateOutputDim: IntermediateSize, gateInputDim: HiddenSize,
                    upWeight: upW, upQuantType: QuantizationType.F32, upOutputDim: IntermediateSize, upInputDim: HiddenSize,
                    downWeight: downW, downQuantType: QuantizationType.F32, downOutputDim: HiddenSize, downInputDim: IntermediateSize);
            }

            Weights?.Dispose();
            Weights = TransformerWeights.CreateFromSafetensors(
                tokenEmbedWeight: tokenEmbed, tokenEmbedQt: QuantizationType.F32,
                vocabSize: VocabSize, hiddenSize: HiddenSize,
                layers: layers,
                outputNormWeight: outputNorm,
                outputWeight: output, outputQt: QuantizationType.F32,
                outputM: VocabSize, outputK: HiddenSize,
                ownedAllocations: new List<nint>());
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

        private static float[] FillNormVec(int count, Random rng)
        {
            var arr = new float[count];
            for (int i = 0; i < count; i++)
                arr[i] = 1.0f + ((float)rng.NextDouble() * 2f - 1f) * 0.05f;
            return arr;
        }

        public void Dispose()
        {
            Weights?.Dispose();
            foreach (var p in _allocs)
                NativeMemory.AlignedFree((void*)p);
            _allocs.Clear();
        }
    }
}
