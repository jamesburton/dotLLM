using DotLLM.Core.Tensors;

namespace DotLLM.Models.Gguf;

/// <summary>
/// llama.cpp master (c3e91d61) stores three tensor pairs of a <c>qwen4exp</c> file as ONE tensor each, <c>[n_in, n_a + n_b]</c> with the <c>a</c> rows first
/// (<c>create_merged</c> in <c>src/models/qwen4exp.cpp</c>): <c>hc_{attn,ffn}_down_inject</c> = down | inject, <c>attn_qkv_gate</c> = qkv | gate and
/// <c>ssm_beta_alpha</c> = beta | alpha. Files written before that (Qwen3.8-Flash-Next) carry the separate tensors. The loaders here ask for the separate names, so
/// this adds each half as a name alias onto the merged tensor's bytes (rows are whole quantisation blocks, so a half is a byte range of the merged tensor).
/// </summary>
internal static class Qwen4ExpMergedTensors
{
    /// <summary>Adds the split names for every merged tensor present whose split names are absent. Aliases go into the by-name table only, never the tensor list (no byte is counted twice).</summary>
    public static void AddAliases(GgufMetadata metadata, Dictionary<string, GgufTensorDescriptor> byName, Dictionary<string, int>? shardByTensor)
    {
        if (!string.Equals(metadata.GetStringOrDefault("general.architecture"), "qwen4exp", StringComparison.Ordinal))
            return;
        const string arch = "qwen4exp";
        int hc = metadata.TryGetValue($"{arch}.hyper_connection.count", out var h) ? Convert.ToInt32(h.Value, System.Globalization.CultureInfo.InvariantCulture) : 0;
        int inner = metadata.TryGetValue($"{arch}.ssm.inner_size", out var i) ? Convert.ToInt32(i.Value, System.Globalization.CultureInfo.InvariantCulture) : 0;

        int rank = metadata.TryGetValue($"{arch}.ssm.time_step_rank", out var r0) ? Convert.ToInt32(r0.Value, System.Globalization.CultureInfo.InvariantCulture) : 0;

        foreach (var merged in byName.Values.ToArray())
        {
            string n = merged.Name;
            (string a, string b, int rowsB)? rule = null;
            if (n.EndsWith("hc_attn_down_inject.weight", StringComparison.Ordinal))
                rule = ("hc_attn_down.weight", "hc_attn_inject.weight", hc);
            else if (n.EndsWith("hc_ffn_down_inject.weight", StringComparison.Ordinal))
                rule = ("hc_ffn_down.weight", "hc_ffn_inject.weight", hc);
            else if (n.EndsWith("attn_qkv_gate.weight", StringComparison.Ordinal))
                rule = ("attn_qkv.weight", "attn_gate.weight", inner);
            else if (n.EndsWith("ssm_beta_alpha.weight", StringComparison.Ordinal))
                rule = ("ssm_beta.weight", "ssm_alpha.weight", merged.Shape.Rank == 2 && merged.Shape[1] == 2 * rank ? rank : 0);   // beta | alpha, ssm.time_step_rank rows each
            if (rule is not { } r || r.rowsB <= 0 || merged.Shape.Rank != 2) continue;

            string suffix = n.EndsWith("hc_attn_down_inject.weight", StringComparison.Ordinal) ? "hc_attn_down_inject.weight"
                : n.EndsWith("hc_ffn_down_inject.weight", StringComparison.Ordinal) ? "hc_ffn_down_inject.weight"
                : n.EndsWith("attn_qkv_gate.weight", StringComparison.Ordinal) ? "attn_qkv_gate.weight" : "ssm_beta_alpha.weight";
            string prefix = n[..^suffix.Length];
            int nIn = merged.Shape[0], rows = merged.Shape[1], rowsA = rows - r.rowsB;
            if (rowsA <= 0) continue;
            long rowBytes = DotLLM.Cpu.Kernels.Dequantize.RowByteSize(nIn, merged.QuantizationType);
            string nameA = prefix + r.a, nameB = prefix + r.b;
            if (byName.ContainsKey(nameA) || byName.ContainsKey(nameB)) continue;
            byName[nameA] = new GgufTensorDescriptor(nameA, new TensorShape(nIn, rowsA), merged.QuantizationType, merged.DataOffset);
            byName[nameB] = new GgufTensorDescriptor(nameB, new TensorShape(nIn, r.rowsB), merged.QuantizationType, merged.DataOffset + (ulong)(rowBytes * rowsA));
            if (shardByTensor is not null)
            {
                int shard = shardByTensor[n];
                shardByTensor[nameA] = shard;
                shardByTensor[nameB] = shard;
            }
        }
    }
}
