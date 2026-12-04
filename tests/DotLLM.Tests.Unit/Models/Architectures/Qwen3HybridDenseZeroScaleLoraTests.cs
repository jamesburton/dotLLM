using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine.KvCache;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using LoraAdapter = DotLLM.Core.Lora.LoraAdapter;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// A zero-scale adapter is exactly a no-adapter request on the Qwen3.5 dense hybrid (#2131 review), the CPU reference of the GPU hosts' zero-scale shortcut: every state goes through.
/// <list type="bullet">
///   <item>MTP: with an MTP state the forward must still capture the hidden rows (a shortcut that dropped the state left the next draft seeding from stale rows), so the draft after a
///   zero-scale prefill equals the draft after a base prefill, bit for bit; a live adapter with MTP is still refused.</item>
///   <item>Batch: a zero-scale request in a <c>ForwardBatch</c> advances ITS OWN GDN state, not the model's (a shortcut that passed no state advanced the model's).</item>
/// </list>
/// </summary>
public sealed unsafe class Qwen3HybridDenseZeroScaleLoraTests : IDisposable
{
    private readonly string _scratch = Directory.CreateTempSubdirectory("dotllm-q35-zero-").FullName;
    public void Dispose() { try { Directory.Delete(_scratch, true); } catch { /* best-effort */ } }

    private static readonly int[] Prompt = [1, 3, 5, 7, 9];

    /// <summary>A gate_proj adapter on layer 0 (a dense FFN site every layer has), with the given alpha.</summary>
    internal static LoraAdapter GateAdapter(DotLLM.Core.Models.ModelConfig config, float alpha)
    {
        const int rank = 2;
        int h = config.HiddenSize, i = config.IntermediateSize;
        var a = new LoraAdapter("gate", rank, alpha, ["gate_proj"]);
        nint b = LoraAdapter.AllocAligned((long)rank * h), aw = LoraAdapter.AllocAligned((long)i * rank);
        for (int k = 0; k < rank * h; k++) ((float*)b)[k] = 0.05f * MathF.Sin(k + 1);
        for (int k = 0; k < i * rank; k++) ((float*)aw)[k] = 0.05f * MathF.Cos(k + 1);
        a.AddLayerWeights(0, "gate_proj", new LoraLayerWeights(AHandle: aw, BHandle: b, InputDim: h, OutputDim: i));
        return a;
    }

    private static int[] Bits(ITensor t)
    {
        int n = checked(t.Shape[0] * t.Shape[1]);
        var r = new int[n];
        var s = new ReadOnlySpan<float>((void*)t.DataPointer, n);
        for (int k = 0; k < n; k++) r[k] = BitConverter.SingleToInt32Bits(s[k]);
        return r;
    }

    [Fact]
    public void ZeroScaleWithMtp_CapturesTheRows_DraftIsBitIdenticalToBase()
    {
        string path = SyntheticHadamardFold.WriteFixture(Path.Combine(_scratch, "mtp.gguf"));
        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        int[] pos = Enumerable.Range(0, Prompt.Length).ToArray();
        using var zero = GateAdapter(config, alpha: 0f);
        using var live = GateAdapter(config, alpha: 4f);

        (int[] Prefill, int[] Draft) Run(ILoraAdapter? adapter)
        {
            using var model = Qwen3HybridDenseTransformerModel.LoadFromGguf(gguf, config, DotLLM.Core.Configuration.ThreadingConfig.SingleThreaded);
            using var kv = new SimpleKvCache(model.AttentionLayerCount, config.NumKvHeads, config.HeadDim, config.MaxSequenceLength);
            using var mtp = model.CreateMtpState()!;
            int[] prefill;
            using (ITensor t = ((IModel)model).Forward(Prompt, pos, -1, kv, adapter, mtp, false)) prefill = Bits(t);
            using ITensor draft = model.ForwardMtp(mtp, tokenId: 4, position: Prompt.Length);
            return (prefill, Bits(draft));
        }

        var b = Run(null);
        var z = Run(zero);
        Assert.Equal(b.Prefill, z.Prefill);
        Assert.Equal(b.Draft, z.Draft);   // the MTP state captured the zero-scale prefill's rows

        // control: a live adapter with MTP is still refused (the zero-scale route is what carries the state, not a general relaxation)
        using var model2 = Qwen3HybridDenseTransformerModel.LoadFromGguf(gguf, config, DotLLM.Core.Configuration.ThreadingConfig.SingleThreaded);
        using var kv2 = new SimpleKvCache(model2.AttentionLayerCount, config.NumKvHeads, config.HeadDim, config.MaxSequenceLength);
        using var mtp2 = model2.CreateMtpState()!;
        Assert.ThrowsAny<NotSupportedException>(() => ((IModel)model2).Forward(Prompt, pos, -1, kv2, live, mtp2, false));
    }

    [Fact]
    public void ZeroScaleInABatch_AdvancesItsOwnGdnState_NotTheModels()
    {
        using var gguf = GgufFile.Open(SyntheticQwen35HybridDenseMtpGguf.Write(Path.Combine(_scratch, "b.gguf"), withMtp: false));
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var zero = GateAdapter(config, alpha: 0f);
        int[] tok = [3, 1, 4, 2], pos = [0, 1, 2, 3], next = [5], nextPos = [4];

        int[] RunSecondStep(ILoraAdapter? second)
        {
            using var model = (Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config);
            using var kv0 = new SimpleKvCache(model.AttentionLayerCount, config.NumKvHeads, config.HeadDim, 16);
            using var kv1 = new SimpleKvCache(model.AttentionLayerCount, config.NumKvHeads, config.HeadDim, 16);
            using var g0 = model.CreateSequenceState()!; using var g1 = model.CreateSequenceState()!;
            var step1 = new[]
            {
                new SequenceForwardRequest { TokenIds = tok, Positions = pos, KvCache = kv0, GdnState = (IGdnState)g0 },
                new SequenceForwardRequest { TokenIds = tok, Positions = pos, KvCache = kv1, GdnState = (IGdnState)g1, Adapter = second },
            };
            foreach (var r in model.ForwardBatch(step1, -1)) r.Dispose();
            var step2 = new[]
            {
                new SequenceForwardRequest { TokenIds = next, Positions = nextPos, KvCache = kv0, GdnState = (IGdnState)g0 },
                new SequenceForwardRequest { TokenIds = next, Positions = nextPos, KvCache = kv1, GdnState = (IGdnState)g1 },   // no adapter: reads g1 as step 1 left it
            };
            var res = model.ForwardBatch(step2, -1);
            try { return Bits(res[1]); }
            finally { foreach (var r in res) r.Dispose(); }
        }

        // The second request's step-2 forward (no adapter) reads g1 as step 1 left it: equal to the all-base run only if the zero-scale step 1 advanced g1, not the model's own state
        // (a shortcut that dropped the state would leave g1 fresh, and a shortcut that kept the adapter path on the model state would too).
        Assert.Equal(RunSecondStep(null), RunSecondStep(zero));
    }
}
