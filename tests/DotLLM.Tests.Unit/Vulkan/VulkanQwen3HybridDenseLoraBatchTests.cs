using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using LoraAdapter = DotLLM.Core.Lora.LoraAdapter;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// <c>ForwardBatch</c> on the Vulkan Qwen3.5 dense hybrid applies each request's own adapter (#2143; it refused any adapter-bearing request before). The synthetic
/// Qwen3.5 hybrid (GDN + attention, tiny) with an all-sites adapter, so no checkpoint is needed. Each batched result is compared with the same request run alone on a
/// fresh model with the same adapter, so the reference carries no batch state.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanQwen3HybridDenseLoraBatchTests : IDisposable
{
    private readonly string _scratch = Directory.CreateTempSubdirectory("dotllm-vk-hybrid-lora-batch-").FullName;
    private readonly Xunit.Abstractions.ITestOutputHelper _out;
    public VulkanQwen3HybridDenseLoraBatchTests(Xunit.Abstractions.ITestOutputHelper output) => _out = output;
    private const float Tol = 2e-3f;
    private const float EffectMin = 5e-3f;

    public void Dispose()
    {
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
    }

    private static LoraAdapter BuildAdapter(ModelConfig cfg, string name, int seed, float alpha = 12f, int rank = 3, float amp = 0.25f)
    {
        var rng = new Random(seed);
        var kinds = cfg.HybridLayout!.LayerKind;
        var g = cfg.GdnConfig!.Value;
        int hidden = cfg.HiddenSize, inter = cfg.IntermediateSize;
        var adapter = new LoraAdapter(name, rank, alpha, ["q_proj"]);
        void Add(int layer, string proj, int inDim, int outDim)
        {
            nint b = LoraAdapter.AllocAligned((long)inDim * rank), a = LoraAdapter.AllocAligned((long)rank * outDim);
            var bs = new Span<float>((void*)b, inDim * rank); var asp = new Span<float>((void*)a, rank * outDim);
            for (int i = 0; i < bs.Length; i++) bs[i] = (float)((rng.NextDouble() * 2 - 1) * amp);
            for (int i = 0; i < asp.Length; i++) asp[i] = (float)((rng.NextDouble() * 2 - 1) * amp);
            adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inDim, outDim));
        }
        for (int l = 0; l < cfg.NumLayers; l++)
        {
            if (kinds[l] == HybridLayerKind.GatedDeltaNet)
            {
                int vDim = g.NVHead * g.DState;
                Add(l, "in_proj_qkv", hidden, (2 * g.NKHead + g.NVHead) * g.DState);
                Add(l, "in_proj_z", hidden, vDim);
                Add(l, "in_proj_a", hidden, g.NVHead);
                Add(l, "in_proj_b", hidden, g.NVHead);
                Add(l, "out_proj", vDim, hidden);
            }
            else
            {
                int qOut = cfg.NumAttentionHeads * cfg.GetLayerHeadDim(l), kvOut = cfg.GetLayerKvHeads(l) * cfg.GetLayerHeadDim(l);
                Add(l, "q_proj", hidden, 2 * qOut);
                Add(l, "k_proj", hidden, kvOut);
                Add(l, "v_proj", hidden, kvOut);
                Add(l, "o_proj", qOut, hidden);
            }
            Add(l, "gate_proj", hidden, inter);
            Add(l, "up_proj", hidden, inter);
            Add(l, "down_proj", inter, hidden);
        }
        return adapter;
    }

    private static float[] Rows(ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray(); }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { float d = MathF.Abs(a[i] - b[i]); if (!float.IsFinite(d)) return float.PositiveInfinity; m = MathF.Max(m, d); }
        return m;
    }

    private static readonly int[] Tok = [3, 1, 4, 2];
    private static readonly int[] Pos = [0, 1, 2, 3];

    /// <summary>#2219: every site the Qwen3.5 dense hybrid staged (GDN, attention, FFN) is read by the prefill AND, on its own, by a seqLen-1 decode forward (red arm: <c>VulkanLoraReadTracking.AssertRedArm</c>).</summary>
    [SkippableFact]
    public void EveryStagedSite_IsReadByTheForward()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = SyntheticQwen35HybridDenseMtpGguf.Write(Path.Combine(_scratch, "q35-reads.gguf"), withMtp: false);
        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var device = VulkanDevice.Create();
        using var a = BuildAdapter(config, "a", 5);
        using var tracker = new DotLLM.Tests.Unit.Vulkan.Lora.VulkanLoraReadTracking(_out.WriteLine);
        {
            using var m = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(device, gguf, config, spv);
            using var kv = m.CreateKvCache(16);
            using (m.Forward(Tok, Pos, -1, kv, a)) { }
            tracker.Check("prefill");
            using (m.Forward([5], [Tok.Length], -1, kv, a)) { }   // seqLen == 1 decode
            tracker.Check("decode");
        }
        tracker.AssertRedArm();
    }

    /// <summary>Adapter A, none, adapter B and adapter A again in ONE batch, each with its own KV cache and GDN state, equal their own single-request forwards; A, B and base differ.</summary>
    [SkippableFact]
    public void ForwardBatch_MixedAdapterAdapterNone_EachRequestGetsItsOwn()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = SyntheticQwen35HybridDenseMtpGguf.Write(Path.Combine(_scratch, "q35.gguf"), withMtp: false);
        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var device = VulkanDevice.Create();
        using var a = BuildAdapter(config, "a", 5);
        using var b = BuildAdapter(config, "b", 17);

        float[] Single(ILoraAdapter? ad)
        {
            using var m = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(device, gguf, config, spv);
            using var kv = m.CreateKvCache(16);
            return Rows(ad is null ? m.Forward(Tok, Pos, -1, kv) : m.Forward(Tok, Pos, -1, kv, ad));
        }
        float[] refA = Single(a), refB = Single(b), refNone = Single(null);
        Assert.True(MaxDiff(refA, refNone) > EffectMin, "adapter A must act");
        Assert.True(MaxDiff(refB, refNone) > EffectMin, "adapter B must act");
        Assert.True(MaxDiff(refA, refB) > EffectMin, "A and B must be distinguishable");

        using var model = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(device, gguf, config, spv);
        ILoraAdapter?[] adapters = [a, null, b, a];
        float[][] expected = [refA, refNone, refB, refA];
        var kvs = adapters.Select(_ => model.CreateKvCache(16)).ToArray();
        var gdns = adapters.Select(_ => model.CreateGdnStateCache()).ToArray();
        try
        {
            var reqs = adapters.Select((ad, i) => new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = kvs[i], GdnState = gdns[i], Adapter = ad }).ToArray();
            var results = model.ForwardBatch(reqs, -1);
            try
            {
                for (int i = 0; i < results.Count; i++)
                {
                    float[] got = new ReadOnlySpan<float>((void*)results[i].DataPointer, results[i].Shape[0] * results[i].Shape[1]).ToArray();
                    float d = MaxDiff(got.AsSpan(got.Length - config.VocabSize).ToArray(), expected[i].AsSpan(expected[i].Length - config.VocabSize).ToArray());
                    Assert.True(d < Tol, $"request {i} did not get exactly its own adapter (last-row max diff {d:E3})");
                }
            }
            finally { foreach (var r in results) r.Dispose(); }
        }
        finally { foreach (var k in kvs) k.Dispose(); foreach (var gd in gdns) gd.Dispose(); }
    }

    /// <summary>
    /// The rank the delta kernel cannot take is refused at admission and BEFORE any request of a batch runs (a [base, over-rank adapter] batch used to run request 0, advancing
    /// its KV and GDN state, then throw after the factors were uploaded). The limit is the kernel's own, not a number in the test.
    /// </summary>
    [SkippableFact]
    public void OverRankAdapter_IsRefusedAtAdmission_AndBeforeAnyRequestOfABatchRuns()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = SyntheticQwen35HybridDenseMtpGguf.Write(Path.Combine(_scratch, "q35r.gguf"), withMtp: false);
        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var device = VulkanDevice.Create();
        using var model = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(device, gguf, config, spv);
        using var over = BuildAdapter(config, "over", 3, rank: VulkanQwen3HybridDenseTransformerModel.MaxLoraRank + 1);
        Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(over));
        Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(model, over));

        using var kv0 = model.CreateKvCache(16); using var kv1 = model.CreateKvCache(16);
        using var g0 = model.CreateGdnStateCache(); using var g1 = model.CreateGdnStateCache();
        var reqs = new[]
        {
            new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = kv0, GdnState = g0 },
            new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = kv1, GdnState = g1, Adapter = over },
        };
        Assert.ThrowsAny<Exception>(() => model.ForwardBatch(reqs, -1));
        Assert.Equal(0, kv0.CurrentLength);   // request 0 never ran: its KV is untouched

        // control: the same batch with a within-rank adapter runs both requests.
        using var ok = BuildAdapter(config, "ok", 3, rank: Math.Min(3, VulkanQwen3HybridDenseTransformerModel.MaxLoraRank));
        var reqs2 = new[]
        {
            new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = kv0, GdnState = g0 },
            new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = kv1, GdnState = g1, Adapter = ok },
        };
        foreach (var r in model.ForwardBatch(reqs2, -1)) r.Dispose();
        Assert.Equal(Tok.Length, kv0.CurrentLength);
    }

    /// <summary>An adapter the model cannot apply is refused before ANY request of the batch runs (the base request in front of it must not advance).</summary>
    [SkippableFact]
    public void ForwardBatch_RefusesAnUnappliableAdapter_BeforeAnyRequestRuns()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = SyntheticQwen35HybridDenseMtpGguf.Write(Path.Combine(_scratch, "q35b.gguf"), withMtp: false);
        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var device = VulkanDevice.Create();
        using var model = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(device, gguf, config, spv);
        using var bad = new LoraAdapter("bad", 2, 1f, ["q_proj"]);
        bad.AddLayerWeights(config.NumLayers + 3, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(2 * 8), LoraAdapter.AllocAligned(2 * 8), 8, 8));   // a layer the model does not have
        using var kv0 = model.CreateKvCache(16); using var kv1 = model.CreateKvCache(16);
        using var g0 = model.CreateGdnStateCache(); using var g1 = model.CreateGdnStateCache();
        var reqs = new[]
        {
            new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = kv0, GdnState = g0 },
            new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = kv1, GdnState = g1, Adapter = bad },
        };
        Assert.ThrowsAny<Exception>(() => model.ForwardBatch(reqs, -1));
        Assert.Equal(0, kv0.CurrentLength);   // the base request ahead of the refused one never ran
    }
}
