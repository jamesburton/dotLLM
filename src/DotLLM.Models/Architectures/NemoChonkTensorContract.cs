using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Models.Gguf;

namespace DotLLM.Models.Architectures;

/// <summary>One tensor the nemochonk forward consumes.</summary>
/// <param name="Name">GGUF tensor name.</param>
/// <param name="Shape">Expected GGUF (ne-order) shape, derived from the model configuration.</param>
/// <param name="F32Only">The tensor must be stored F32 (norms, hyper-connection constants, SSM vectors, biases); false = any weight type the host reads.</param>
public readonly record struct NemoChonkTensorSpec(string Name, long[] Shape, bool F32Only);

/// <summary>
/// The consumed-tensor contract of the <c>nemochonk</c> architecture (#2476; D1 / D2 of the #2464 review): the single list of tensor names, shapes and
/// storage kinds the forward reads, shared by every host (CPU, Vulkan). A host calls <see cref="Enforce"/> before it touches any tensor data, so a
/// mis-shaped tensor never reaches a kernel that is dispatched with configuration dimensions, and a tensor the forward would silently ignore
/// (a bias, an indexer on an SSM layer, an expert bank on a layer the configuration calls dense) is refused by name, as llama.cpp's loader refuses a
/// file holding tensors its architecture did not create.
/// <para>
/// Deliberately not consumed, and accepted: every tensor of the nextn (MTP) block(s) <c>blk.{trunk}..blk.{total-1}</c> (phase 3 of epic #2464), and the
/// optional per-layer KV-cache scale tensors <c>blk.N.attn_k.k_scale</c> / <c>blk.N.attn_v.v_scale</c> (<see cref="AllowedUnconsumedSuffixes"/>; llama.cpp
/// creates them optionally for its FP8 KV cache, dotLLM's KV cache does not use them).
/// </para>
/// </summary>
public static class NemoChonkTensorContract
{
    /// <summary>Per-block tensors (name after <c>blk.N.</c>) that may be present in a trunk block without being consumed.</summary>
    public static readonly IReadOnlyList<string> AllowedUnconsumedSuffixes = ["attn_k.k_scale", "attn_v.v_scale"];

    private static readonly string[] s_ssmOnly =
        ["attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight", "ssm_conv1d.weight", "ssm_a.weight", "ssm_dt.bias", "ssm_norm.weight"];
    private static readonly string[] s_attnOnly =
        ["indexer.attn_q_b.weight", "indexer.attn_k.weight", "indexer.proj.weight", "indexer.q_norm.weight", "indexer.q_norm.bias", "indexer.k_norm.weight", "indexer.k_norm.bias"];
    private static readonly string[] s_ffnCommon = ["ffn_norm.weight", "hc_ffn_read.weight", "hc_ffn_write.weight", "hc_ffn_mix.weight"];
    private static readonly string[] s_denseOnly = ["ffn_up.weight", "ffn_down.weight"];
    private static readonly string[] s_moeOnly =
        ["hc_moe_read.weight", "ffn_pre_exp_norm.weight", "ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_latent_down.weight", "ffn_latent_up.weight",
         "ffn_routed_norm.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];

    /// <summary>Every tensor the trunk forward consumes for <paramref name="config"/>, with its expected shape.</summary>
    /// <param name="config">A nemochonk model configuration.</param>
    public static IReadOnlyList<NemoChonkTensorSpec> Expected(ModelConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        if (config.Architecture != Architecture.NemoChonk || config.NemoChonk is not { } n)
            throw new ArgumentException("NemoChonkTensorContract requires an Architecture.NemoChonk configuration.", nameof(config));
        var list = new List<NemoChonkTensorSpec>();
        void Mat(string name, params long[] shape) => list.Add(new(name, shape, false));
        void F32(string name, params long[] shape) => list.Add(new(name, shape, true));

        int H = config.HiddenSize, V = config.VocabSize, hd = config.HeadDim, nh = config.NumAttentionHeads, S = NemoChonkConfig.Streams;
        int hs = n.SsmHeads, d = n.SsmStateSize, vv = n.SsmValueHeadDim, r = NemoChonkConfig.HouseholderCount;
        int ih = n.IndexerHeads, id = n.IndexerHeadDim, lat = n.MoeLatentSize, E = n.ExpertCount;
        Mat("token_embd.weight", H, V);
        Mat("output.weight", H, V);
        F32("output_norm.weight", H);
        F32("hc_head_read.weight", S);
        for (int il = 0; il < n.TrunkLayers; il++)
        {
            string B(string s) => $"blk.{il}.{s}";
            bool ssm = n.IsSsm(il);
            F32(B("attn_norm.weight"), H);
            F32(B("hc_attn_read.weight"), S); F32(B("hc_attn_write.weight"), S); F32(B("hc_attn_mix.weight"), S, S);
            if (ssm)
            {
                Mat(B("attn_q.weight"), H, hs * d);
                Mat(B("attn_k.weight"), H, r * hs * d);
                Mat(B("attn_v.weight"), H, r * hs * vv);
                Mat(B("attn_output.weight"), hs * vv, H);
                Mat(B("attn_gate.weight"), H, hs * vv);
                Mat(B("ssm_alpha.weight"), H, hs);
                Mat(B("ssm_beta.weight"), H, r * hs);
                F32(B("ssm_conv1d.weight"), n.SsmConvKernel, n.SsmConvChannels);
                F32(B("ssm_a.weight"), hs);
                F32(B("ssm_dt.bias"), hs);
                F32(B("ssm_norm.weight"), hs * vv);
            }
            else
            {
                Mat(B("attn_q.weight"), H, nh * hd);
                Mat(B("attn_k.weight"), H, hd);
                Mat(B("attn_v.weight"), H, hd);
                Mat(B("attn_output.weight"), nh * hd, H);
                Mat(B("indexer.attn_q_b.weight"), H, ih * id);
                Mat(B("indexer.attn_k.weight"), H, id);
                Mat(B("indexer.proj.weight"), H, ih);
                F32(B("indexer.q_norm.weight"), H); F32(B("indexer.q_norm.bias"), H);
                F32(B("indexer.k_norm.weight"), id); F32(B("indexer.k_norm.bias"), id);
            }
            int ff = n.FfnLength[il], ffe = n.ExpertFfLength[il];
            if (ff > 0 || ffe > 0)
            {
                F32(B("ffn_norm.weight"), H);
                F32(B("hc_ffn_read.weight"), S); F32(B("hc_ffn_write.weight"), S); F32(B("hc_ffn_mix.weight"), S, S);
            }
            if (ff > 0)
            {
                Mat(B("ffn_up.weight"), H, ff);
                Mat(B("ffn_down.weight"), ff, H);
            }
            else if (ffe > 0)
            {
                F32(B("hc_moe_read.weight"), S);
                F32(B("ffn_pre_exp_norm.weight"), H);
                Mat(B("ffn_gate_inp.weight"), H, E);
                F32(B("exp_probs_b.bias"), E);
                Mat(B("ffn_latent_down.weight"), H, lat);
                Mat(B("ffn_latent_up.weight"), lat, H);
                F32(B("ffn_routed_norm.weight"), lat);
                Mat(B("ffn_up_shexp.weight"), H, ffe);
                Mat(B("ffn_down_shexp.weight"), ffe, H);
                Mat(B("ffn_up_exps.weight"), lat, ffe, E);
                Mat(B("ffn_down_exps.weight"), ffe, lat, E);
            }
        }
        return list;
    }

    /// <summary>
    /// Checks a GGUF tensor table against the contract. Returns one message per problem, each naming the tensor and the reason: a consumed tensor that
    /// is missing, mis-shaped or not F32 where the contract keeps it F32; and a tensor that is present but not consumed (see the type remarks for the two
    /// accepted classes). Empty when the table matches. Header data only: no tensor data is read.
    /// </summary>
    /// <param name="tensors">The file's tensor table (all shards of a split set).</param>
    /// <param name="config">The nemochonk configuration extracted from the same file.</param>
    public static IReadOnlyList<string> Problems(IEnumerable<GgufTensorDescriptor> tensors, ModelConfig config)
    {
        ArgumentNullException.ThrowIfNull(tensors);
        var expected = Expected(config);
        var n = config.NemoChonk!;
        var byName = new Dictionary<string, GgufTensorDescriptor>(StringComparer.Ordinal);
        foreach (var t in tensors) byName[t.Name] = t;
        var problems = new List<string>();
        var consumed = new HashSet<string>(StringComparer.Ordinal);
        foreach (var spec in expected)
        {
            consumed.Add(spec.Name);
            if (!byName.TryGetValue(spec.Name, out var d)) { problems.Add($"missing {spec.Name}"); continue; }
            bool ok = d.Shape.Rank == spec.Shape.Length;
            for (int i = 0; ok && i < spec.Shape.Length; i++) ok = d.Shape[i] == spec.Shape[i];
            if (!ok)
                problems.Add($"{spec.Name} has shape [{string.Join(",", Enumerable.Range(0, d.Shape.Rank).Select(i => d.Shape[i]))}], expected [{string.Join(",", spec.Shape)}]");
            else if (spec.F32Only && d.QuantizationType != QuantizationType.F32)
                problems.Add($"{spec.Name} is {d.QuantizationType}; nemochonk keeps it F32");
        }
        foreach (string name in byName.Keys.Order(StringComparer.Ordinal))
            if (!consumed.Contains(name) && UnconsumedReason(name, n) is { } reason)
                problems.Add($"unexpected tensor {name}: {reason}");
        return problems;
    }

    /// <summary>Throws when <see cref="Problems"/> reports anything. Call before any tensor data is read or uploaded.</summary>
    /// <param name="tensors">The file's tensor table.</param>
    /// <param name="config">The nemochonk configuration extracted from the same file.</param>
    /// <exception cref="InvalidDataException">The table does not match; the message names the first eight tensors and their reasons.</exception>
    public static void Enforce(IEnumerable<GgufTensorDescriptor> tensors, ModelConfig config)
    {
        var problems = Problems(tensors, config);
        if (problems.Count > 0)
            throw new InvalidDataException("nemochonk tensor table does not match the model contract: " + string.Join("; ", problems.Take(8))
                                           + (problems.Count > 8 ? $"; (+{problems.Count - 8} more)" : ""));
    }

    /// <summary>Why an unconsumed tensor is refused, or null when it is one of the accepted classes (nextn block, allow-list).</summary>
    private static string? UnconsumedReason(string name, NemoChonkConfig n)
    {
        if (!name.StartsWith("blk.", StringComparison.Ordinal))
            return "not a nemochonk top-level tensor (the forward reads token_embd.weight, output.weight, output_norm.weight and hc_head_read.weight only)";
        int dot = name.IndexOf('.', 4);
        if (dot <= 4 || !int.TryParse(name.AsSpan(4, dot - 4), System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int il))
            return "malformed block tensor name";
        if (il >= n.TotalLayers) return $"past block_count {n.TotalLayers}";
        if (il >= n.TrunkLayers) return null;   // nextn (MTP) block: deliberately not loaded (phase 3 of epic #2464)
        string suffix = name[(dot + 1)..];
        if (AllowedUnconsumedSuffixes.Contains(suffix, StringComparer.Ordinal)) return null;
        bool ssm = n.IsSsm(il);
        int ff = n.FfnLength[il], ffe = n.ExpertFfLength[il];
        string ffnKind = ff > 0 ? "dense-FFN" : ffe > 0 ? "MoE" : "FFN-less";
        if (ssm && Array.IndexOf(s_attnOnly, suffix) >= 0)
            return $"an indexer (attention-layer) tensor on layer {il}, which the configuration declares an SSM layer (attention.head_count_kv = 0)";
        if (!ssm && Array.IndexOf(s_ssmOnly, suffix) >= 0)
            return $"an SSM-layer tensor on layer {il}, which the configuration declares an attention layer (attention.head_count_kv > 0)";
        if (ffe == 0 && Array.IndexOf(s_moeOnly, suffix) >= 0)
            return $"a MoE tensor on layer {il}, which the configuration declares {ffnKind} (expert_feed_forward_length = 0)";
        if (ff == 0 && Array.IndexOf(s_denseOnly, suffix) >= 0)
            return $"a dense-FFN tensor on layer {il}, which the configuration declares {ffnKind} (feed_forward_length = 0)";
        if (ff == 0 && ffe == 0 && Array.IndexOf(s_ffnCommon, suffix) >= 0)
            return $"an FFN tensor on layer {il}, which the configuration declares FFN-less";
        return $"the nemochonk forward does not consume it on layer {il} (llama.cpp refuses tensors its architecture does not create; running would silently ignore it)";
    }
}
