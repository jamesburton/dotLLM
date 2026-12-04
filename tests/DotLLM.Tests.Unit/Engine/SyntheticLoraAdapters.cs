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
