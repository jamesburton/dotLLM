using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239 P4 at MODEL level: the Qwen3.5-hybrid synthetic fixture with its shared experts re-built as packed Q8_0 (shared intermediate 64, a multiple of 32 so the packed plan
/// takes it) run through a 24-row prefill (above the 16-row small-row ceiling, where the int8-coopmat shared path is used). Asserts the fused gate+up+SwiGLU dispatch RAN
/// (<see cref="VulkanQwen3MoeHybridTransformerModel.SharedFusedDispatches"/> moved in mode 2, stayed 0 in mode 0 and under the default scope on this non-qwen4exp host), that the
/// logits agree with the F16-coopmat path of before within a bound derived from the Q8_1 activation quantisation, and that an adapter on <c>shared_expert.gate_proj</c> keeps the
/// FUSED dispatch off (its delta must land between the projection and the SwiGLU) while still moving the logits by its delta.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanSharedGateUpSwiGluModelTests(ITestOutputHelper output)
{
    private const int SharedI = 64, Rows = 24;
    private static readonly int[] Tok = Enumerable.Range(0, Rows).Select(i => (i * 5 + 3) % Fx.VocabSize).ToArray();
    private static readonly int[] Pos = Enumerable.Range(0, Rows).ToArray();

    private sealed record Result(float[] Logits, long Cm1, long Fused, int PackedLayers);

    /// <summary>Quantises random values into a Q8_0 native buffer; also returns the dequantised F32 copy (the non-packed view of the same weights).</summary>
    private static (nint Q8, nint F32) QuantisedMatrix(List<nint> allocs, Random rng, int rows, int cols, float amp)
    {
        float[] w = new float[rows * cols];
        for (int i = 0; i < w.Length; i++) w[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
        long rowBytes = Dequantize.RowByteSize(cols, QuantizationType.Q8_0);
        nint q = (nint)NativeMemory.AlignedAlloc((nuint)(rowBytes * rows), 64);
        nint f = (nint)NativeMemory.AlignedAlloc((nuint)((long)w.Length * sizeof(float)), 64);
        allocs.Add(q); allocs.Add(f);
        for (int r = 0; r < rows; r++)
        {
            Quantize.FromFloat32(w.AsSpan(r * cols, cols), cols, QuantizationType.Q8_0, new Span<byte>((byte*)q + r * rowBytes, (int)rowBytes));
            Dequantize.ToFloat32(q + (nint)(r * rowBytes), cols, QuantizationType.Q8_0, new Span<float>((float*)f + (long)r * cols, cols));
        }
        return (q, f);
    }

    /// <summary>The fixture with every layer's shared expert replaced by a packed-Q8_0 one of intermediate size <see cref="SharedI"/>.</summary>
    private static (Qwen3MoeLayerWeights[] Layers, DotLLM.Core.Models.ModelConfig Config) WithPackedShared(Fx fx, List<nint> allocs)
    {
        var rng = new Random(2239);
        var layers = new Qwen3MoeLayerWeights[Fx.NumLayers];
        for (int l = 0; l < Fx.NumLayers; l++)
        {
            var src = fx.Layers[l];
            var m = src.Moe;
            var g = QuantisedMatrix(allocs, rng, SharedI, Fx.Hidden, 0.25f);
            var u = QuantisedMatrix(allocs, rng, SharedI, Fx.Hidden, 0.25f);
            var d = QuantisedMatrix(allocs, rng, Fx.Hidden, SharedI, 0.25f);
            var moe = new MoeLayerWeights(
                gate: m.Gate.ToArray(), w1: m.W1, w2: m.W2, w3: m.W3, numExperts: m.NumExperts, numExpertsPerTok: m.NumExpertsPerTok, hiddenSize: m.HiddenSize,
                intermediateSize: m.IntermediateSize, normTopKProb: m.NormTopKProb,
                sharedGateProj: [g.F32], sharedUpProj: [u.F32], sharedDownProj: [d.F32], sharedIntermediateSize: SharedI, sharedExpertGate: m.SharedExpertGate,
                gateExpsRaw: 0, gateExpsRawQt: QuantizationType.F32, gateExpsMDim: 0, gateExpsKDim: 0,
                upExpsRaw: 0, upExpsRawQt: QuantizationType.F32, upExpsMDim: 0, upExpsKDim: 0,
                downExpsRaw: 0, downExpsRawQt: QuantizationType.F32, downExpsMDim: 0, downExpsKDim: 0,
                sharedGateRaw: [g.Q8], sharedGateRawQt: QuantizationType.Q8_0,
                sharedUpRaw: [u.Q8], sharedUpRawQt: QuantizationType.Q8_0,
                sharedDownRaw: [d.Q8], sharedDownRawQt: QuantizationType.Q8_0);
            layers[l] = new Qwen3MoeLayerWeights
            {
                AttnNormWeight = src.AttnNormWeight, PostAttnNormWeight = src.PostAttnNormWeight, Gdn = src.Gdn, FullAttn = src.FullAttn, Moe = moe,
            };
        }
        var cfg = fx.Config with { MaxSequenceLength = 64, Moe = fx.Config.Moe! with { SharedExpertIntermediateSize = SharedI } };
        return (layers, cfg);
    }

    /// <summary>A rank-2 adapter on <c>mlp.shared_expert.gate_proj</c> only, on every layer (B [rank, hidden], A [sharedI, rank]).</summary>
    private static LoraAdapter SharedGateOnlyAdapter()
    {
        const int rank = 2;
        var a = new LoraAdapter("shared-gate-only", rank, alpha: 4f, ["fixture"]);
        for (int l = 0; l < Fx.NumLayers; l++)
        {
            var rng = new Random(Fx.StableSeed(11, l, Qwen3MoeHybridLora.SharedGateProj));
            nint b = LoraAdapter.AllocAligned((long)rank * Fx.Hidden), aw = LoraAdapter.AllocAligned((long)SharedI * rank);
            for (long i = 0; i < (long)rank * Fx.Hidden; i++) ((float*)b)[i] = ((float)rng.NextDouble() * 2f - 1f) * 0.1f;
            for (long i = 0; i < (long)SharedI * rank; i++) ((float*)aw)[i] = ((float)rng.NextDouble() * 2f - 1f) * 0.1f;
            a.AddLayerWeights(l, Qwen3MoeHybridLora.SharedGateProj, new LoraLayerWeights(aw, b, Fx.Hidden, SharedI));
        }
        return a;
    }

    /// <summary>
    /// One prefill on a fresh model. <paramref name="envMode"/> is the raw <c>DOTLLM_VK_SHARED_CM1</c> value (null = unset: the default scope). The env var is read by the kernel
    /// creation and the statics at class init, so both are set here and restored after (the collection runs serially).
    /// </summary>
    private static Result Run(string spv, string? envMode, ILoraAdapter? adapter)
    {
        string? oldEnv = Environment.GetEnvironmentVariable("DOTLLM_VK_SHARED_CM1");
        int oldMode = VulkanQwen3MoeHybridTransformerModel.SharedCm1; bool oldExplicit = VulkanQwen3MoeHybridTransformerModel.SharedCm1Explicit;
        var allocs = new List<nint>();
        try
        {
            Environment.SetEnvironmentVariable("DOTLLM_VK_SHARED_CM1", envMode);
            (VulkanQwen3MoeHybridTransformerModel.SharedCm1, VulkanQwen3MoeHybridTransformerModel.SharedCm1Explicit) = VulkanQwen3MoeHybridKernels.ParseSharedCm1(envMode);
            using var fx = Fx.Build(5);
            var (layers, cfg) = WithPackedShared(fx, allocs);
            int packedBefore = VulkanQwen3MoeMoeUpload.PackedSharedLayerCount;
            using var device = VulkanDevice.Create();
            using var m = VulkanQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(device, cfg, layers, fx.OutputNormWeight, fx.OutputWeightPtr, QuantizationType.F32,
                Fx.VocabSize, Fx.Hidden, fx.TokenEmbedPtr, QuantizationType.F32, spv, 0);
            m.LoraTmpBf16Override = false;
            using var kv = m.CreateKvCache(64);
            using ITensor t = m.Forward(Tok, Pos, -1, kv, adapter);
            int n = checked(t.Shape[0] * t.Shape[1]);
            var logits = new float[n];
            new ReadOnlySpan<float>((void*)t.DataPointer, n).CopyTo(logits);
            return new Result(logits, m.SharedCm1Dispatches, m.SharedFusedDispatches, VulkanQwen3MoeMoeUpload.PackedSharedLayerCount - packedBefore);
        }
        finally
        {
            Environment.SetEnvironmentVariable("DOTLLM_VK_SHARED_CM1", oldEnv);
            VulkanQwen3MoeHybridTransformerModel.SharedCm1 = oldMode; VulkanQwen3MoeHybridTransformerModel.SharedCm1Explicit = oldExplicit;
            foreach (nint p in allocs) NativeMemory.AlignedFree((void*)p);
        }
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++)
        {
            float d = MathF.Abs(a[i] - b[i]);
            if (!float.IsFinite(d)) return float.PositiveInfinity;
            m = MathF.Max(m, d);
        }
        return m;
    }

    private static float MaxAbs(float[] a) { float m = 0; foreach (float v in a) m = MathF.Max(m, MathF.Abs(v)); return m; }

    private static string Spv()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var device = VulkanDevice.Create();
        using var probe = MatMulMmqCm1Kernel.TryCreateGateUpSwiGlu(device, spv);
        Skip.If(probe is null, "int8-coopmat MMQ needs AMD + Sint8 16x16x16 coopmat + wave64 pinning.");
        return spv;
    }

    /// <summary>Mode 2 runs the fused dispatch (counter moves), mode 0 and the default scope on this Qwen3.5-style host do not, and the logits agree within the Q8_1 activation-quantisation bound.</summary>
    [SkippableFact]
    public void FusedSharedExpert_RunsInMode2_NotInMode0OrDefaultScope_AndMatchesLogits()
    {
        string spv = Spv();
        var off = Run(spv, "0", null);
        var fused = Run(spv, "2", null);
        var twoGemm = Run(spv, "1", null);
        var dflt = Run(spv, null, null);   // unset: qwen4exp-only default, so this Qwen3.5-style host (post-attention norm) must NOT take it
        output.WriteLine($"packed layers {fused.PackedLayers}; counters off={off.Cm1}/{off.Fused} fused={fused.Cm1}/{fused.Fused} twoGemm={twoGemm.Cm1}/{twoGemm.Fused} default={dflt.Cm1}/{dflt.Fused}");
        Assert.True(fused.PackedLayers >= Fx.NumLayers, "the fixture's shared experts were not uploaded packed (Q8_0); the path under test is unreachable");
        Assert.Equal(0, off.Cm1); Assert.Equal(0, off.Fused);
        Assert.True(fused.Fused >= Fx.NumLayers, $"mode 2 never ran the fused shared-expert dispatch (fused counter {fused.Fused})");
        Assert.Equal(fused.Fused, fused.Cm1);
        Assert.True(twoGemm.Cm1 >= Fx.NumLayers && twoGemm.Fused == 0, "mode 1 should run the two int8-coopmat GEMMs and never the fused dispatch");
        Assert.Equal(0, dflt.Cm1); Assert.Equal(0, dflt.Fused);
        Assert.Equal(off.Logits, dflt.Logits);   // the default on this host IS mode 0, bit for bit

        float vsOff = MaxDiff(off.Logits, fused.Logits), vsTwoGemm = MaxDiff(twoGemm.Logits, fused.Logits);
        float scale = MaxAbs(off.Logits);
        output.WriteLine($"max|logit| {scale:E3}; fused vs mode0 {vsOff:E3}; fused vs mode1 {vsTwoGemm:E3}");
        Assert.True(scale > 0.05f, "logits are degenerate; the comparison would not discriminate");
        // Mode 0 feeds the F16 coopmat GEMM from F32 activations; modes 1/2 quantise the activations to Q8_1 (relative step 2^-8 per element, random sign, K = 32 terms), so the two
        // differ by that rounding propagated through the shared expert only. Bound: 3% of the logit scale (measured 1.1%; the shared expert feeds four layers of residual stream and a top-k tie can amplify a rounding step, while the adapter effect below is 10x larger). Modes 1 and 2 share the quantised activations and the int8 products: they
        // differ only by the F32 epilogue (fused SwiGLU vs F32 round trip), so 0.1% of the scale.
        Assert.True(vsOff <= 0.03f * scale, $"fused vs F16-coopmat logits differ by {vsOff:E3} (> 3% of {scale:E3})");
        Assert.True(vsTwoGemm <= 0.001f * scale, $"fused vs two-GEMM logits differ by {vsTwoGemm:E3} (> 0.1% of {scale:E3})");
    }

    /// <summary>An adapter on only <c>shared_expert.gate_proj</c> keeps the fused dispatch off and its delta still lands in the logits.</summary>
    [SkippableFact]
    public void SharedGateAdapter_KeepsFusedOff_AndStillAppliesItsDelta()
    {
        string spv = Spv();
        using var adapter = SharedGateOnlyAdapter();
        var baseline = Run(spv, "2", null);
        var lora = Run(spv, "2", adapter);
        var loraRef = Run(spv, "0", adapter);   // the F16-coopmat path with the same adapter: where the delta must end up
        float effect = MaxDiff(baseline.Logits, lora.Logits), scale = MaxAbs(loraRef.Logits), vsRef = MaxDiff(loraRef.Logits, lora.Logits);
        output.WriteLine($"fused counter base={baseline.Fused} lora={lora.Fused}; shared-gate LoRA effect {effect:E3}; lora vs mode0-lora {vsRef:E3}; max|logit| {scale:E3}");
        Assert.True(baseline.Fused >= Fx.NumLayers, "control: without an adapter the fused dispatch must run");
        Assert.Equal(0, lora.Fused);
        Assert.True(effect > 0.1f * scale, $"the adapter barely moves the logits ({effect:E3} of {scale:E3}); the delta check would be vacuous");
        Assert.True(vsRef <= 0.03f * scale, $"adapter delta lost or misplaced: mode 2 + adapter differs from mode 0 + adapter by {vsRef:E3}");
        Assert.True(vsRef * 2 < effect, "the adapted logits are closer to the no-adapter ones than to the adapter reference");
    }
}
