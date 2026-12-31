using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// Deterministic F32 LoRA adapters over every adaptable site of the synthetic fixtures (#2143), strong enough to change greedy decoding.
/// Shared by the CPU speculation-under-adapter tests and their Vulkan / CUDA counterparts, so every backend sees the same factors.
/// </summary>
internal static class SyntheticLoraAdapters
{
    /// <summary>A rank-<paramref name="rank"/> adapter over every GDN, attention and FFN site of the synthetic Qwen3.5 dense hybrid.</summary>
    public static unsafe LoraAdapter Qwen35Hybrid(ModelConfig cfg, string name, int seed, float alpha = 24f, int rank = 3, float amp = 0.3f)
    {
        var rng = new Random(seed);
        var kinds = cfg.HybridLayout!.LayerKind;
        var g = cfg.GdnConfig!.Value;
        int hidden = cfg.HiddenSize, inter = cfg.IntermediateSize;
        var adapter = new LoraAdapter(name, rank, alpha, ["q_proj"]);
        for (int l = 0; l < cfg.NumLayers; l++)
        {
            if (kinds[l] == HybridLayerKind.GatedDeltaNet)
            {
                int vDim = g.NVHead * g.DState;
                Add(adapter, rng, rank, amp, l, "in_proj_qkv", hidden, (2 * g.NKHead + g.NVHead) * g.DState);
                Add(adapter, rng, rank, amp, l, "in_proj_z", hidden, vDim);
                Add(adapter, rng, rank, amp, l, "in_proj_a", hidden, g.NVHead);
                Add(adapter, rng, rank, amp, l, "in_proj_b", hidden, g.NVHead);
                Add(adapter, rng, rank, amp, l, "out_proj", vDim, hidden);
            }
            else
            {
                int qOut = cfg.NumAttentionHeads * cfg.GetLayerHeadDim(l);
                int kvOut = cfg.GetLayerKvHeads(l) * cfg.GetLayerHeadDim(l);
                Add(adapter, rng, rank, amp, l, "q_proj", hidden, 2 * qOut);
                Add(adapter, rng, rank, amp, l, "k_proj", hidden, kvOut);
                Add(adapter, rng, rank, amp, l, "v_proj", hidden, kvOut);
                Add(adapter, rng, rank, amp, l, "o_proj", qOut, hidden);
            }
            Add(adapter, rng, rank, amp, l, "gate_proj", hidden, inter);
            Add(adapter, rng, rank, amp, l, "up_proj", hidden, inter);
            Add(adapter, rng, rank, amp, l, "down_proj", inter, hidden);
        }
        return adapter;
    }

    /// <summary>
    /// A rank-<paramref name="rank"/> adapter over the GDN / attention sites of a config-driven qwen35moe model (the GGUF fixture of <c>SyntheticQwen35MoeGguf</c>, whose geometry
    /// differs from <c>Qwen3MoeHybridLoraFixture</c>): trunk mixers and the shared expert (#2291).
    /// </summary>
    public static unsafe LoraAdapter Qwen35MoeFromConfig(ModelConfig cfg, string name, int seed, float alpha = 24f, int rank = 3, float amp = 0.3f)
    {
        var rng = new Random(seed);
        var kinds = cfg.HybridLayout!.LayerKind;
        var g = cfg.GdnConfig!.Value;
        int hidden = cfg.HiddenSize;
        var adapter = new LoraAdapter(name, rank, alpha, ["q_proj"]);
        for (int l = 0; l < cfg.NumLayers; l++)
        {
            if (kinds[l] == HybridLayerKind.GatedDeltaNet)
            {
                int vDim = g.NVHead * g.DState;
                Add(adapter, rng, rank, amp, l, "in_proj_qkv", hidden, (2 * g.NKHead + g.NVHead) * g.DState);
                Add(adapter, rng, rank, amp, l, "in_proj_z", hidden, vDim);
                Add(adapter, rng, rank, amp, l, "in_proj_a", hidden, g.NVHead);
                Add(adapter, rng, rank, amp, l, "in_proj_b", hidden, g.NVHead);
                Add(adapter, rng, rank, amp, l, "out_proj", vDim, hidden);
            }
            else
            {
                int qOut = cfg.NumAttentionHeads * cfg.GetLayerHeadDim(l);
                int kvOut = cfg.GetLayerKvHeads(l) * cfg.GetLayerHeadDim(l);
                Add(adapter, rng, rank, amp, l, "q_proj", hidden, 2 * qOut);
                Add(adapter, rng, rank, amp, l, "k_proj", hidden, kvOut);
                Add(adapter, rng, rank, amp, l, "v_proj", hidden, kvOut);
                Add(adapter, rng, rank, amp, l, "o_proj", qOut, hidden);
            }
        }
        return adapter;
    }

    /// <summary>A rank-<paramref name="rank"/> adapter over q/k/v/o and gate/up/down of every layer of a dense (Llama / Qwen3 layout) model.</summary>
    public static LoraAdapter Dense(ModelConfig cfg, string name, int seed, float alpha = 24f, int rank = 3, float amp = 0.3f)
    {
        var rng = new Random(seed);
        int hidden = cfg.HiddenSize, inter = cfg.IntermediateSize;
        var adapter = new LoraAdapter(name, rank, alpha, ["q_proj"]);
        for (int l = 0; l < cfg.NumLayers; l++)
        {
            int qOut = cfg.NumAttentionHeads * cfg.HeadDim;
            int kvOut = cfg.NumKvHeads * cfg.HeadDim;
            Add(adapter, rng, rank, amp, l, "q_proj", hidden, qOut);
            Add(adapter, rng, rank, amp, l, "k_proj", hidden, kvOut);
            Add(adapter, rng, rank, amp, l, "v_proj", hidden, kvOut);
            Add(adapter, rng, rank, amp, l, "o_proj", qOut, hidden);
            Add(adapter, rng, rank, amp, l, "gate_proj", hidden, inter);
            Add(adapter, rng, rank, amp, l, "up_proj", hidden, inter);
            Add(adapter, rng, rank, amp, l, "down_proj", inter, hidden);
        }
        return adapter;
    }

    /// <summary>
    /// Every site of the synthetic qwen35moe fixture (<c>Qwen3MoeHybridLoraFixture</c>): GDN / attention projections, the shared expert and every routed expert.
    /// </summary>
    public static LoraAdapter Qwen35Moe(string name, float alpha = 9f)
    {
        var fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture.Kinds;
        var sites = new List<(int, string)>();
        for (int l = 0; l < fx.Length; l++)
        {
            bool gdn = fx[l] == HybridLayerKind.GatedDeltaNet;
            string[] own = gdn ? ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"] : ["q_proj", "k_proj", "v_proj", "o_proj"];
            foreach (string s in own.Concat(["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"])) sites.Add((l, s));
            for (int e = 0; e < DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture.NumExperts; e++)
                foreach (string p in new[] { "gate_proj", "up_proj", "down_proj" }) sites.Add((l, $"mlp.experts.{e}.{p}"));
        }
        return DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture.BuildAdapter(name, sites, rank: 3, alpha: alpha, amplitude: 0.3f);
    }

    /// <summary>Every site of the synthetic LFM2-MoE fixture (<c>Lfm2LoraTests.Build</c>): short-conv, attention, the dense FFN and both experts of each MoE layer.</summary>
    public static LoraAdapter Lfm2Moe(string name, int seed = 13, float alpha = 9f, int rank = 3, float amp = 0.3f)
    {
        var rng = new Random(seed);
        var adapter = new LoraAdapter(name, rank, alpha, ["q_proj"]);
        foreach (int l in new[] { 0, 2 })
        {
            Add(adapter, rng, rank, amp, l, "in_proj", 32, 96);
            Add(adapter, rng, rank, amp, l, "out_proj", 32, 32);
        }
        Add(adapter, rng, rank, amp, 1, "q_proj", 32, 32);
        Add(adapter, rng, rank, amp, 1, "k_proj", 32, 16);
        Add(adapter, rng, rank, amp, 1, "v_proj", 32, 16);
        Add(adapter, rng, rank, amp, 1, "o_proj", 32, 32);
        Add(adapter, rng, rank, amp, 0, "gate_proj", 32, 64);
        Add(adapter, rng, rank, amp, 0, "up_proj", 32, 64);
        Add(adapter, rng, rank, amp, 0, "down_proj", 64, 32);
        foreach (int l in new[] { 1, 2 })
            for (int e = 0; e < 2; e++)
            {
                Add(adapter, rng, rank, amp, l, $"mlp.experts.{e}.gate_proj", 32, 64);
                Add(adapter, rng, rank, amp, l, $"mlp.experts.{e}.up_proj", 32, 64);
                Add(adapter, rng, rank, amp, l, $"mlp.experts.{e}.down_proj", 64, 32);
            }
        return adapter;
    }

    /// <summary>The GDN / attention sites of every layer of the tiny Qwen4Exp fixture plus routed-expert sites (the set <c>Qwen4ExpLoraTests</c> validates).</summary>
    public static LoraAdapter Qwen4Exp(ModelConfig cfg, string name, int seed, float alpha = 18f, int rank = 6, float amp = 0.5f)
    {
        var rng = new Random(seed);
        int hidden = cfg.HiddenSize, nH = cfg.NumAttentionHeads, d = cfg.HeadDim;
        var gdn = cfg.GdnConfig!.Value;
        int convDim = (2 * gdn.NKHead + gdn.NVHead) * gdn.DState, vDim = gdn.NVHead * gdn.DState;
        var adapter = new LoraAdapter(name, rank, alpha, ["q_proj"]);
        for (int l = 0; l < cfg.NumLayers; l++)
        {
            if (cfg.HybridLayout!.LayerKind[l] == HybridLayerKind.GatedDeltaNet)
            {
                Add(adapter, rng, rank, amp, l, "in_proj_qkv", hidden, convDim);
                Add(adapter, rng, rank, amp, l, "in_proj_z", hidden, vDim);
                Add(adapter, rng, rank, amp, l, "in_proj_a", hidden, gdn.NVHead);
                Add(adapter, rng, rank, amp, l, "in_proj_b", hidden, gdn.NVHead);
                Add(adapter, rng, rank, amp, l, "out_proj", vDim, hidden);
            }
            else
            {
                int kv = cfg.HybridLayout.HeadCountKv[l] * d;
                Add(adapter, rng, rank, amp, l, "q_proj", hidden, 2 * nH * d);
                Add(adapter, rng, rank, amp, l, "k_proj", hidden, kv);
                Add(adapter, rng, rank, amp, l, "v_proj", hidden, kv);
                Add(adapter, rng, rank, amp, l, "o_proj", nH * d, hidden);
            }
        }
        int inter = cfg.Moe!.MoeIntermediateSize;
        Add(adapter, rng, rank, amp, 1, "mlp.experts.3.gate_proj", hidden, inter);
        Add(adapter, rng, rank, amp, 1, "mlp.experts.3.up_proj", hidden, inter);
        Add(adapter, rng, rank, amp, 2, "mlp.experts.5.down_proj", inter, hidden);
        return adapter;
    }

    private static unsafe void Add(LoraAdapter adapter, Random rng, int rank, float amp, int layer, string proj, int inDim, int outDim)
    {
        nint b = LoraAdapter.AllocAligned((long)inDim * rank);
        nint a = LoraAdapter.AllocAligned((long)rank * outDim);
        var bs = new Span<float>((void*)b, inDim * rank);
        var asp = new Span<float>((void*)a, rank * outDim);
        for (int i = 0; i < bs.Length; i++) bs[i] = (float)((rng.NextDouble() * 2 - 1) * amp);
        for (int i = 0; i < asp.Length; i++) asp[i] = (float)((rng.NextDouble() * 2 - 1) * amp);
        adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inDim, outDim));
    }
}
