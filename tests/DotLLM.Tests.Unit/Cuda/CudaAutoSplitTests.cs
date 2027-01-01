using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Cuda;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Issue #1851: the sizes <see cref="CudaAutoSplit"/> feeds the planner, and which models it refuses to split. Pure: no GPU.
/// </summary>
public sealed class CudaAutoSplitTests
{
    private static ModelConfig Config(int layers = 2) => new()
    {
        Architecture = Architecture.Llama, VocabSize = 1000, HiddenSize = 256, IntermediateSize = 512, NumLayers = layers,
        NumAttentionHeads = 4, NumKvHeads = 2, HeadDim = 64, MaxSequenceLength = 32768, NormEpsilon = 1e-5f,
    };

    // Q8_0: 34 bytes per 32 elements. A [256 x 256] projection = 2,048 blocks = 69,632 bytes raw.
    private const long Q8Proj = 256L * 256 / 32 * 34;

    private static (string, int, long, QuantizationType) T(string name, long elements, QuantizationType qt = QuantizationType.Q8_0, int inner = 256)
        => (name, inner, elements, qt);

    [Fact]
    public void LayerBytes_AreRawBlocks_PlusAnFp16CopyOnlyForProjectionsWithoutAGemv()
    {
        var tensors = new[]
        {
            T("blk.0.attn_q.weight", 256 * 256),
            T("blk.0.attn_norm.weight", 256, QuantizationType.F32),
            T("blk.1.attn_q.weight", 256 * 256, QuantizationType.Q4_0),
            T("token_embd.weight", 1000 * 256),
            T("output.weight", 1000 * 256),
        };
        var (layers, _, _) = CudaAutoSplit.EstimateWeightBytes(tensors, Config(),
            runsQuantized: qt => qt != QuantizationType.Q4_0, hasEmbeddingLookup: _ => true);
        Assert.Equal(Q8Proj + 256 * 4, layers[0]);                          // no FP16 copy; the F32 norm counted raw
        Assert.Equal(256L * 256 / 32 * 18 + 256L * 256 * 2, layers[1]);    // Q4_0 has no GEMV here: raw + FP16 copy
    }

    [Fact]
    public void Embedding_IsFp16Table_WhenNoRowLookupKernel()
    {
        var tensors = new[] { T("token_embd.weight", 1000 * 256), T("output.weight", 1000 * 256) };
        var (_, withLookup, _) = CudaAutoSplit.EstimateWeightBytes(tensors, Config(), _ => true, _ => true);
        var (_, without, _) = CudaAutoSplit.EstimateWeightBytes(tensors, Config(), _ => true, _ => false);
        Assert.Equal(1000L * 256 / 32 * 34, withLookup);
        Assert.Equal(1000L * 256 * 2, without);
    }

    [Fact]
    public void Head_IsTheOutputTensor_OrTheEmbeddingAgainWhenTied()
    {
        long embRaw = 1000L * 256 / 32 * 34;
        var untied = new[] { T("token_embd.weight", 1000 * 256), T("output.weight", 1000 * 256, QuantizationType.Q4_0), T("output_norm.weight", 256, QuantizationType.F32) };
        var (_, _, head) = CudaAutoSplit.EstimateWeightBytes(untied, Config(), _ => true, _ => true);
        Assert.Equal(1000L * 256 / 32 * 18 + 256 * 4, head);

        var tied = new[] { T("token_embd.weight", 1000 * 256), T("output_norm.weight", 256, QuantizationType.F32) };
        var (_, _, tiedHead) = CudaAutoSplit.EstimateWeightBytes(tied, Config(), _ => true, _ => true);
        Assert.Equal(embRaw + 256 * 4, tiedHead);
    }

    [Fact]
    public void PlannerInput_ChargesF16KvPerLayer_AndPlansTheContextDefault()
    {
        var config = Config(layers: 4);
        var m = new CudaAutoSplit.Measurement(1L << 30, ActivationBytesPerToken: 100, PendingLazyBytes: 7, LayerBytes: [1, 2, 3, 4],
            EmbeddingBytes: 1000, HeadBytes: 50);
        var input = CudaAutoSplit.BuildInput(config, m, 1L << 30, 256L << 20, ctx: 4096, igpu: null, deviceEmbeddingTable: false);
        Assert.Equal(2L * 2 * 64 * 2, input.KvBytesPerTokenPerLayer);   // K + V, 2 KV heads x 64, F16
        // #2411: the split host gathers embedding rows on the host, so the table (1000) is charged only when it is uploaded.
        Assert.Equal(7, input.DgpuFixedBytes);
        Assert.Equal(1007, CudaAutoSplit.BuildInput(config, m, 1L << 30, 256L << 20, ctx: 4096, igpu: null, deviceEmbeddingTable: true).DgpuFixedBytes);
        // #2538: no process-wide switch is read here; the measurement carries what the load resolved, and a bare measurement charges the table.
        Assert.Equal(7, CudaAutoSplit.BuildInput(config, m with { SplitDeviceEmbeddingTable = false }, 1L << 30, 256L << 20, ctx: 4096, igpu: null).DgpuFixedBytes);
        Assert.Equal(1007, CudaAutoSplit.BuildInput(config, m, 1L << 30, 256L << 20, ctx: 4096, igpu: null).DgpuFixedBytes);
        // The scratch is reserved for the split's prefill chunk (1024 by default, James 2026-11-17), not the whole context.
        Assert.Equal(CudaAutoSplit.DefaultSplitPrefillChunk, input.ActivationTokens);
        Assert.Equal(512, CudaAutoSplit.BuildInput(config, m, 1L << 30, 256L << 20, ctx: 4096, igpu: null, prefillChunk: 512).ActivationTokens);
        Assert.Equal(300, CudaAutoSplit.BuildInput(config, m, 1L << 30, 256L << 20, ctx: 300, igpu: null).ActivationTokens);
        Assert.Equal(1024, CudaAutoSplit.SplitPrefillChunk(0));
        Assert.Equal(256, CudaAutoSplit.SplitPrefillChunk(256));
        Assert.Equal(CudaAutoSplit.DefaultPlanContextTokens, CudaAutoSplit.PlanContext(null, 32768));
        Assert.Equal(2048, CudaAutoSplit.PlanContext(null, 2048));
    }

    /// <summary>
    /// #2538 (review 1.1): "every layer fits" loads <see cref="CudaTransformerModel"/>, which uploads the embedding table the split host gathers on the
    /// CPU and, for high-precision I-quants, F32 state the split host has none of. A model that fits on the split host's figures but not on the
    /// whole-model host's must be split.
    /// </summary>
    [Fact]
    public void AllOnDgpu_IsChargedTheWholeModelHost_EmbeddingTableAndF32State()
    {
        const long MiB = 1L << 20;
        var config = Config(layers: 4);
        long[] layers = [100 * MiB, 100 * MiB, 100 * MiB, 100 * MiB];
        // Split host: no table on the device, 10 MiB lazy scratch, 1 KiB per token. Whole-model host: + a 300 MiB table.
        var m = new CudaAutoSplit.Measurement(0, ActivationBytesPerToken: 1024, PendingLazyBytes: 10 * MiB, LayerBytes: layers,
            EmbeddingBytes: 300 * MiB, HeadBytes: 50 * MiB, SplitDeviceEmbeddingTable: false);
        long kv = CudaAutoSplit.KvBytesPerTokenPerLayer(config, null) * 1024 * 4;
        long splitFigures = 10 * MiB + 1024 * 1024 + 400 * MiB + 50 * MiB + kv;   // what the pre-fix planner compared with the budget
        long free = splitFigures + 100 * MiB;                                      // fits those, but not with the 300 MiB table

        var input = CudaAutoSplit.BuildInput(config, m, free, reserveBytes: 0, ctx: 1024, igpu: null);
        Assert.Equal(300 * MiB, input.AllOnDgpuExtraBytes);
        var plan = LayerSplitPlanner.Plan(input);
        Assert.False(plan.AllOnDgpu, plan.Reason);
        Assert.Equal((3, 1), (plan.DgpuLayers, plan.CpuLayers));
        // With the table's bytes free as well, the whole model loads.
        Assert.True(LayerSplitPlanner.Plan(CudaAutoSplit.BuildInput(config, m, free + 200 * MiB, 0, 1024, null)).AllOnDgpu);

        // A split host that uploads the table already pays for it in the fixed bytes: no double charge.
        var device = CudaAutoSplit.BuildInput(config, m with { SplitDeviceEmbeddingTable = true }, free, 0, 1024, null);
        Assert.Equal(0, device.AllOnDgpuExtraBytes);
        Assert.Equal(310 * MiB, device.DgpuFixedBytes);

        // High-precision I-quant state: the F32 dequant scratch once, the F32 twins per token of the prefill chunk.
        var f32 = CudaAutoSplit.BuildInput(config, m with { SplitDeviceEmbeddingTable = true, FullHostExtraLazyBytes = 7 * MiB, FullHostExtraBytesPerToken = 2048 },
            free, 0, ctx: 4096, igpu: null, prefillChunk: 512);
        Assert.Equal(7 * MiB + 2048L * 512, f32.AllOnDgpuExtraBytes);
    }

    [Fact]
    public void WholeModelHostF32State_FollowsTheLoadsConditions()
    {
        var config = Config();
        (string, QuantizationType)[] q4 = [("token_embd.weight", QuantizationType.Q4_K), ("blk.0.attn_q.weight", QuantizationType.Q4_K), ("output.weight", QuantizationType.Q6_K)];
        (string, QuantizationType)[] iqProj = [("token_embd.weight", QuantizationType.Q4_K), ("blk.1.ffn_down.weight", QuantizationType.IQ4_XS), ("output.weight", QuantizationType.Q6_K)];
        (string, QuantizationType)[] iqHead = [("token_embd.weight", QuantizationType.Q4_K), ("blk.0.attn_q.weight", QuantizationType.Q4_K), ("output.weight", QuantizationType.IQ3_S)];
        (string, QuantizationType)[] iqTied = [("token_embd.weight", QuantizationType.IQ4_NL), ("blk.0.attn_q.weight", QuantizationType.Q4_K)];
        (string, QuantizationType)[] iqEmbedOnly = [("token_embd.weight", QuantizationType.IQ4_NL), ("blk.0.attn_q.weight", QuantizationType.Q4_K), ("output.weight", QuantizationType.Q6_K)];
        (string, QuantizationType)[] iqNorm = [("blk.0.attn_norm.weight", QuantizationType.IQ4_NL), ("output.weight", QuantizationType.Q6_K)];
        // The gate (DOTLLM_ENABLE_HIGH_PRECISION_IQUANTS, off by default) is passed in: no process-wide state is read or written here.
        Assert.False(CudaTransformerModel.FullHostUsesF32Activations(config, iqProj, highPrecisionIQuants: false));
        Assert.False(CudaTransformerModel.FullHostUsesF32Activations(config, q4, highPrecisionIQuants: true));
        Assert.True(CudaTransformerModel.FullHostUsesF32Activations(config, iqProj, highPrecisionIQuants: true));
        Assert.True(CudaTransformerModel.FullHostUsesF32Activations(config, iqHead, highPrecisionIQuants: true));
        Assert.True(CudaTransformerModel.FullHostUsesF32Activations(config, iqTied, highPrecisionIQuants: true));        // the tied head reads the table
        Assert.False(CudaTransformerModel.FullHostUsesF32Activations(config, iqEmbedOnly, highPrecisionIQuants: true));  // a table with its own head is only gathered
        Assert.False(CudaTransformerModel.FullHostUsesF32Activations(config, iqNorm, highPrecisionIQuants: true));       // not one of the seven projections
        // Muse Glimmer never takes the F32 high-precision forward (#2421).
        Assert.False(CudaTransformerModel.FullHostUsesF32Activations(config with { Architecture = Architecture.MuseGlimmer, MuseGlimmer = new MuseGlimmerConfig { LogitScale = 1f } }, iqProj, highPrecisionIQuants: true));

        // The state delta: hidden 256, 4 x 64 query, 2 x 64 KV, FFN 512; largest projection 512 x 256 elements.
        long maxProj = 512L * 256;
        var (lazy, perToken) = CudaForwardState.ExtraOver(256, 4, 2, 64, 512, maxProj, haveF32Activations: false, haveFp32Residual: false, wantF32Activations: true, wantFp32Residual: false);
        Assert.Equal(maxProj * sizeof(float), lazy);
        Assert.Equal((256L + 2 * 256 + 2 * 256 + 2 * 128 + 3 * 512) * sizeof(float), perToken);   // F32 residual + hidden, norm, Q, attn, K, V, 3 FFN twins
        Assert.Equal((0L, 0L), CudaForwardState.ExtraOver(256, 4, 2, 64, 512, maxProj, false, false, false, false));
        Assert.Equal((0L, 0L), CudaForwardState.ExtraOver(256, 4, 2, 64, 512, maxProj, true, false, true, false));
        // BitNet split state already has the F32 residual: the twins are added, the residual is not charged twice.
        Assert.Equal((2L * 256 + 2 * 256 + 2 * 128 + 3 * 512) * sizeof(float), CudaForwardState.ExtraOver(256, 4, 2, 64, 512, maxProj, false, true, true, true).BytesPerToken);
    }

    [Fact]
    public void Blocker_RefusesWhatTheCpuTailCannotRun()
    {
        Assert.Null(GpuOffloadPlanner.AutoSplitBlocker(Config()));
        Assert.Contains("MoE", GpuOffloadPlanner.AutoSplitBlocker(Config() with { Moe = new MoeConfig { NumExperts = 8, NumExpertsPerTok = 2, MoeIntermediateSize = 64 } }));
        Assert.Contains("#432", GpuOffloadPlanner.AutoSplitBlocker(Config() with { SlidingWindowSize = 128, SlidingWindowPattern = 2 }));
        Assert.Contains("sinks", GpuOffloadPlanner.AutoSplitBlocker(Config(), hasAttentionSinks: true));
        Assert.Contains("cannot be split", GpuOffloadPlanner.AutoSplitBlocker(Config() with { Architecture = Architecture.NemotronH }));
        // A uniform window (Mistral) is what the tail already honours.
        Assert.Null(GpuOffloadPlanner.AutoSplitBlocker(Config() with { SlidingWindowSize = 4096 }));
    }

    [Theory]
    [InlineData(64, true)]
    [InlineData(128, true)]
    [InlineData(80, false)]
    [InlineData(96, true)]
    [InlineData(72, false)]
    public void TailKv_IsQ8_0_OnlyWhenHeadsSitOnWholeBlocks(int headDim, bool q8)
        => Assert.Equal(q8, HybridTransformerModel.TailUsesQ8_0(headDim));

    [Fact]
    public unsafe void F16Tail_StoresHalfRows_AtTheirPositions_AndRollsBack()
    {
        const int heads = 2, headDim = 80, stride = heads * headDim;
        using var cache = new HybridF16TailKvCache(numLayers: 2, heads, headDim, maxSeqLen: 8);
        Assert.Equal(stride * 2, cache.RowBytes);
        var k = new float[3 * stride];
        var v = new float[3 * stride];
        for (int i = 0; i < k.Length; i++) { k[i] = i * 0.25f; v[i] = -i * 0.5f; }
        fixed (float* kp = k, vp = v)
            cache.Update(new DotLLM.Core.Tensors.TensorRef(3, stride, DotLLM.Core.Tensors.DType.Float32, -1, (nint)kp),
                         new DotLLM.Core.Tensors.TensorRef(3, stride, DotLLM.Core.Tensors.DType.Float32, -1, (nint)vp), [2, 3, 4], 1);
        Assert.Equal(5, cache.CurrentLength);
        Half* kr = (Half*)cache.KeysOf(1), vr = (Half*)cache.ValuesOf(1);
        for (int t = 0; t < 3; t++)
            for (int c = 0; c < stride; c += 37)
            {
                Assert.Equal((float)(Half)k[t * stride + c], (float)kr[(t + 2) * stride + c]);
                Assert.Equal((float)(Half)v[t * stride + c], (float)vr[(t + 2) * stride + c]);
            }
        Assert.Equal(DotLLM.Core.Tensors.DType.Float16, cache.GetKeysRef(1).DType);
        cache.Rollback(3);
        Assert.Equal(3, cache.CurrentLength);
    }
}
