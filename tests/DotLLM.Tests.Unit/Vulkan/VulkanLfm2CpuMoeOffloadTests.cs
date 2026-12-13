using System.Runtime.InteropServices;
using System.Reflection;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Vulkan;

[Collection("VulkanKernels")]
[Trait("Category", "GPU")]
public sealed unsafe class VulkanLfm2CpuMoeOffloadTests
{
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(3)]
    public void IsolatedFfn_MatchesEachActivationArithmeticTier(int rows)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        string path = Path.Combine(Path.GetTempPath(), "dotllm-lfm-ffn-" + Guid.NewGuid().ToString("N") + ".gguf");
        File.WriteAllBytes(path, Build());
        try
        {
            using var gguf = GgufFile.Open(path);
            using var device = VulkanDevice.Create();
            using var model = VulkanLfm2MoeTransformerModel.BuildFromGguf(device, gguf, Config, spvDir, 0);
            static T Field<T>(object value, string name) => (T)value.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)!.GetValue(value)!;
            var host = Field<VulkanQwen3MoeHybridTransformerModel>(model, "_host");
            var cpu = Field<Lfm2MoeTransformerModel>(model, "_cpu");
            var layer = Field<Array>(model, "_layers").GetValue(1)!;
            var bundle = Field<VulkanQwen3MoeMoeUpload.LayerBundle>(layer, "Moe");
            var norm = Field<VulkanDevice.Buffer>(layer, "FfnNorm");
            host.Q4EnsureCapacity(rows);
            var state = host.Q4State;
            var rng = new Random(71030);
            float[] input = Enumerable.Range(0, rows * 32).Select(_ => (float)(rng.NextDouble() * 4 - 2)).ToArray();
            device.Upload(input, state.NormOutput);
            using (var submit = device.CreateSubmitContext())
            {
                submit.Begin();
                host.LfmRecordMoe(submit.CommandBuffer, bundle, norm, rows);
                submit.SubmitAndWait();
            }
            float[] actual = new float[input.Length];
            device.Download(state.NormOutput, actual.AsSpan());
            int[] ids = new int[rows * 2]; float[] weights = new float[rows * 2];
            device.Download(state.MoeTopkIndices, MemoryMarshal.Cast<int, float>(ids.AsSpan()));
            device.Download(state.MoeTopkWeights, weights.AsSpan());
            int[] expectedIds = new int[ids.Length], cursors = new int[5], tokens = new int[ids.Length], slots = new int[ids.Length], unique = new int[4];
            float[] expectedWeights = new float[weights.Length];
            var moe = cpu.LayerWeights[1].Moe!;
            MoeSwiGluMlp.Route(input, moe.Gate, expectedIds, expectedWeights, cursors, tokens, slots, unique,
                4, 2, 32, rows, moe.NormTopKProb, sigmoidGating: true, selectionBias: moe.SelectionBias!, weightsScale: moe.WeightsScale);
            Assert.Equal(expectedIds, ids);
            for (int i = 0; i < weights.Length; i++) Assert.InRange(MathF.Abs(expectedWeights[i] - weights[i]), 0, 1e-6f);
            float[] expected = input.ToArray();
            cpu.ForwardOffloadedMoe(1, rows, expected);
            float[] gpuGate = new float[rows * 2 * 64], gpuUp = new float[gpuGate.Length];
            device.Download(state.MoeGateInter, gpuGate.AsSpan());
            device.Download(state.MoeUpInter, gpuUp.AsSpan());
            float[] cpuGate = new float[gpuGate.Length], cpuUp = new float[gpuGate.Length];
            fixed (float* src = input, gate = cpuGate, up = cpuUp)
                for (int r = 0; r < rows * 2; r++)
                {
                    const int expertBytes = 64 * 18;
                    MatMul.GemmLegacyQuant((byte*)moe.GateExpsRaw + ids[r] * expertBytes, QuantizationType.Q4_0, src + r / 2 * 32, gate + r * 64, 64, 32, 1);
                    MatMul.GemmLegacyQuant((byte*)moe.UpExpsRaw + ids[r] * expertBytes, QuantizationType.Q4_0, src + r / 2 * 32, up + r * 64, 64, 32, 1);
                }
            float[] cpuOracle = new float[input.Length], gpuOracle = new float[input.Length];
            for (int r = 0; r < rows * 2; r++)
            {
                float[] g = FloatScaleDot(moe.GateExpsRaw + ids[r] * 64 * 18, input.AsSpan(r / 2 * 32, 32), 64);
                float[] u = FloatScaleDot(moe.UpExpsRaw + ids[r] * 64 * 18, input.AsSpan(r / 2 * 32, 32), 64);
                float[] gpuSilu = new float[64], cpuSilu = new float[64], cpuDown = new float[32];
                for (int i = 0; i < 64; i++)
                {
                    Assert.InRange(MathF.Abs(g[i] - gpuGate[r * 64 + i]), 0, 1e-6f);
                    Assert.InRange(MathF.Abs(u[i] - gpuUp[r * 64 + i]), 0, 1e-6f);
                    gpuSilu[i] = g[i] / (1f + MathF.Exp(-g[i])) * u[i];
                    float cg = cpuGate[r * 64 + i];
                    cpuSilu[i] = cg / (1f + MathF.Exp(-cg)) * cpuUp[r * 64 + i];
                }
                float[] gpuDown = FloatScaleDot(moe.DownExpsRaw + ids[r] * 32 * 2 * 18, gpuSilu, 32);
                fixed (float* s = cpuSilu, d = cpuDown)
                    MatMul.GemmLegacyQuant((byte*)moe.DownExpsRaw + ids[r] * 32 * 2 * 18, QuantizationType.Q4_0, s, d, 32, 64, 1);
                for (int i = 0; i < 32; i++)
                {
                    cpuOracle[r / 2 * 32 + i] += expectedWeights[r] * cpuDown[i];
                    gpuOracle[r / 2 * 32 + i] += weights[r] * gpuDown[i];
                }
            }
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.InRange(MathF.Abs(cpuOracle[i] - expected[i]), 0, 1e-6f);
                Assert.InRange(MathF.Abs(gpuOracle[i] - actual[i]), 0, 1e-6f);
            }
        }
        finally { File.Delete(path); }
    }

    // Vulkan's centered Q4 dot retains the Q8 activation scale as F32; CPU's packed
    // Q4 dot stores both scale and block sum as Half. These are distinct oracles.
    private static float[] FloatScaleDot(nint bank, ReadOnlySpan<float> input, int outputs)
    {
        int blocks = input.Length / 32;
        int[] q = new int[input.Length];
        float[] scales = new float[blocks];
        for (int b = 0; b < blocks; b++)
        {
            float max = 0;
            for (int i = 0; i < 32; i++) max = MathF.Max(max, MathF.Abs(input[b * 32 + i]));
            scales[b] = max / 127f;
            float inv = max == 0 ? 0 : 1f / scales[b];
            for (int i = 0; i < 32; i++) q[b * 32 + i] = (int)MathF.Round(input[b * 32 + i] * inv);
        }
        float[] output = new float[outputs];
        for (int row = 0; row < outputs; row++)
            for (int b = 0; b < blocks; b++)
            {
                byte* block = (byte*)bank + (row * blocks + b) * 18;
                int dot = 0;
                for (int i = 0; i < 16; i++)
                    dot += ((block[2 + i] & 15) - 8) * q[b * 32 + i]
                        + ((block[2 + i] >> 4) - 8) * q[b * 32 + 16 + i];
                output[row] += (float)(*(Half*)block) * scales[b] * dot;
            }
        return output;
    }

    [SkippableTheory]
    [InlineData(1, 1)]
    [InlineData(1, 2)]
    [InlineData(2, 2)]
    [InlineData(3, 2)]
    [InlineData(99, 2)]
    public void OffloadSkipsExpertUploadsAndPreservesPrefillAndDecode(int count, int topK)
    {
        Assert.False(GpuOffloadPlanner.SupportsPartialOffload(Architecture.Lfm2Moe));
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        string path = Path.Combine(Path.GetTempPath(), "dotllm-lfm-offload-" + Guid.NewGuid().ToString("N") + ".gguf");
        File.WriteAllBytes(path, Build());
        try
        {
            using var gguf = GgufFile.Open(path);
            using var device = VulkanDevice.Create();
            (long Bytes, float[] Prefill, float[] Decode) Run(int n)
            {
                var config = Config with { Moe = Config.Moe! with { NumExpertsPerTok = topK } };
                var (model, cacheFactory) = VulkanModelLoader.CreateFromGguf(device, gguf, config, spvDir, n);
                using (model)
                using (var kv = cacheFactory(16))
                {
                    using var p = model.Forward([1, 4, 7], [0, 1, 2], -1, kv);
                    float[] prefill = Row(p);
                    using var d = model.Forward([3], [3], -1, kv);
                    return (model.ComputeMemoryBytes, prefill, Row(d));
                }
            }
            var full = Run(0);
            var offload = Run(count);
            int placed = Math.Min(count, 3) - 1; // dense layer 0 has no routed bank
            const long bankBytes = 32 * 64 * 4 / 32 * 18;
            Assert.True(full.Bytes - offload.Bytes >= placed * 3 * bankBytes,
                $"CPU placement must remove expert GPU buffers: full={full.Bytes}, offload={offload.Bytes}");
            Close(full.Prefill, offload.Prefill);
            Close(full.Decode, offload.Decode);
        }
        finally { File.Delete(path); }
    }

    private static float[] Row(ITensor t) => new ReadOnlySpan<float>((void*)t.DataPointer, 48).ToArray();
    private static void Close(float[] a, float[] b)
    {
        for (int i = 0; i < a.Length; i++)
            Assert.True(float.IsFinite(b[i]) && MathF.Abs(a[i] - b[i]) < 3e-4f + MathF.Abs(a[i]) * 1e-3f,
                $"logit {i}: full={a[i]}, offload={b[i]}");
    }

    internal static ModelConfig Config => new()
    {
        Architecture = Architecture.Lfm2Moe, HiddenSize = 32, VocabSize = 48, IntermediateSize = 64,
        NumLayers = 3, NumAttentionHeads = 4, NumKvHeads = 2, HeadDim = 8, MaxSequenceLength = 32,
        ShortConvCacheLength = 3,
        HybridLayout = new() { LayerKind = [HybridLayerKind.ShortConv, HybridLayerKind.Attention, HybridLayerKind.ShortConv], HeadCountKv = [0, 2, 0], FeedForwardLength = [64, 0, 0] },
        Moe = new() { NumExperts = 4, NumExpertsPerTok = 2, MoeIntermediateSize = 64, MlpOnlyLayers = [0], SigmoidGating = true, NormTopKProb = true, NormalizeExpertWeights = true, HasSelectionBias = true }
    };

    internal static byte[] Build()
    {
        var w = new GgufWriter();
        var rng = new Random(1030);
        void Add(string name, int[] shape, bool norm = false)
        {
            int n = shape.Aggregate(1, (a, b) => a * b);
            float[] values = Enumerable.Range(0, n).Select(_ => norm ? 1f : (float)(rng.NextDouble() * 2 - 1) * 0.12f).ToArray();
            w.AddTensor(name, shape, (uint)QuantizationType.F32, MemoryMarshal.AsBytes(values.AsSpan()).ToArray());
        }
        void Bank(string name, int[] shape)
        {
            int blocks = shape.Aggregate(1, (a, b) => a * b) / 32;
            byte[] bytes = new byte[blocks * 18];
            rng.NextBytes(bytes);
            for (int i = 0; i < blocks; i++) BitConverter.TryWriteBytes(bytes.AsSpan(i * 18, 2), BitConverter.HalfToInt16Bits((Half)0.012f));
            w.AddTensor(name, shape, (uint)QuantizationType.Q4_0, bytes);
        }
        Add("token_embd.weight", [32, 48]); Add("token_embd_norm.weight", [32], true);
        for (int l = 0; l < 3; l++)
        {
            string p = $"blk.{l}.";
            Add(p + "attn_norm.weight", [32], true); Add(p + "ffn_norm.weight", [32], true);
            if (l != 1) { Add(p + "shortconv.in_proj.weight", [32, 96]); Add(p + "shortconv.out_proj.weight", [32, 32]); Add(p + "shortconv.conv.weight", [3, 32]); }
            else { Add(p + "attn_q.weight", [32, 32]); Add(p + "attn_k.weight", [32, 16]); Add(p + "attn_v.weight", [32, 16]); Add(p + "attn_output.weight", [32, 32]); Add(p + "attn_q_norm.weight", [8], true); Add(p + "attn_k_norm.weight", [8], true); }
            if (l == 0) { Add(p + "ffn_gate.weight", [32, 64]); Add(p + "ffn_up.weight", [32, 64]); Add(p + "ffn_down.weight", [64, 32]); }
            else { Add(p + "ffn_gate_inp.weight", [32, 4]); Add(p + "exp_probs_b.bias", [4]); Bank(p + "ffn_gate_exps.weight", [32, 64, 4]); Bank(p + "ffn_up_exps.weight", [32, 64, 4]); Bank(p + "ffn_down_exps.weight", [64, 32, 4]); }
        }
        return w.Build();
    }
}
