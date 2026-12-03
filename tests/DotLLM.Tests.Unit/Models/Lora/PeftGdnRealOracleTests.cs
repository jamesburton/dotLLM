using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Real-framework oracle for the PEFT GDN loader (#2143), env-gated. A tiny random Qwen3.5-MoE (hidden 64, 3 GDN + 1 attention layers, NKHead 2, NVHead 6 so r = 3, 4 experts + shared expert) is built with
/// Hugging Face transformers; a REAL peft LoRA (rank 3, <c>init_lora_weights=False</c>, random factors) targets <c>linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj}</c>, the attention
/// projections, <c>shared_expert.{gate,up,down}_proj</c> and <c>shared_expert_gate</c>; the reference logits with and without the adapter come from transformers + peft. The model is converted to GGUF F32 by
/// llama.cpp's own <c>convert_hf_to_gguf.py</c> (<c>--no-mtp</c>; this applies the real value-head reorder to the base weights). The test runs the dotLLM CPU qwen35moe on that GGUF with the peft directory loaded by
/// <see cref="PeftAdapterLoader"/> and compares the logits of the last three positions with the transformers + peft reference.
/// <para>
/// Set <c>DOTLLM_PEFT_GDN_ORACLE</c> to the fixture directory (or <c>1</c> for <c>~/.dotllm/test-cache/peft-gdn-oracle</c>). Regenerate with <c>Reference/gen_peft_gdn_oracle.py</c> (uv venv; see its docstring).
/// The router <c>mlp.gate</c> is not a Linear in transformers 5 (peft cannot target it) and the fused expert parameters are not targeted here: those sites are covered by the unit suites.
/// </para>
/// </summary>
public sealed unsafe class PeftGdnRealOracleTests
{
    private static string? Dir(string kind)
    {
        string? v = Environment.GetEnvironmentVariable("DOTLLM_PEFT_GDN_ORACLE");
        if (string.IsNullOrEmpty(v)) return null;
        string dir = v == "1" ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "peft-gdn-oracle") : v;
        dir = Path.Combine(dir, kind);
        return File.Exists(Path.Combine(dir, "model-f32.gguf")) ? dir : null;
    }

    /// <summary>Minimal reader for a C-order float32 .npy (version 1/2).</summary>
    private static (float[] Data, int[] Shape) ReadNpy(string path)
    {
        byte[] b = File.ReadAllBytes(path);
        int hlen = b[6] == 1 ? BitConverter.ToUInt16(b, 8) : (int)BitConverter.ToUInt32(b, 8);
        int start = (b[6] == 1 ? 10 : 12) + hlen;
        string header = System.Text.Encoding.ASCII.GetString(b, b[6] == 1 ? 10 : 12, hlen);
        Assert.Contains("'<f4'", header, StringComparison.Ordinal);
        int open = header.IndexOf("'shape': (", StringComparison.Ordinal) + "'shape': (".Length;
        var shape = header[open..header.IndexOf(')', open)].Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(int.Parse).ToArray();
        var data = new float[(b.Length - start) / 4];
        Buffer.BlockCopy(b, start, data, 0, data.Length * 4);
        return (data, shape);
    }

    private static float[] LastRow(ITensor t)
    {
        int rows = t.Shape[0], cols = t.Shape[1];
        return new ReadOnlySpan<float>((float*)t.DataPointer + (long)(rows - 1) * cols, cols).ToArray();
    }

    private static float MaxAbs(float[] a) { float m = 0; foreach (float v in a) m = MathF.Max(m, MathF.Abs(v)); return m; }

    private static float MaxDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float m = 0;
        for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }

    [SkippableTheory]
    [InlineData("moe")]
    [InlineData("dense")]
    public void PeftAdapterOnTinyQwen35_MatchesTransformersPeftLogits(string kind)
    {
        string? dir = Dir(kind);
        Skip.If(dir is null, "DOTLLM_PEFT_GDN_ORACLE is not set (or the fixture directory has no model-f32.gguf).");
        var (baseRef, bShape) = ReadNpy(Path.Combine(dir!, "base_logits.npy"));
        var (adaptedRef, aShape) = ReadNpy(Path.Combine(dir!, "adapted_logits.npy"));
        int tail = bShape[0], vocab = bShape[1];
        using var meta = System.Text.Json.JsonDocument.Parse(File.ReadAllText(Path.Combine(dir!, "reference.json")));
        int[] ids = meta.RootElement.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();

        var (model, gguf, config) = ModelLoader.LoadFromGguf(Path.Combine(dir!, "model-f32.gguf"));
        using var _m = model; using var _g = gguf;
        using var adapter = PeftAdapterLoader.LoadFromDirectory("real", Path.Combine(dir!, "adapter"), config);
        Assert.Equal(3, adapter.Rank);
        var loadedSites = adapter.EnumerateWeights()!.Select(e => e.Proj).ToHashSet(StringComparer.Ordinal);
        foreach (string site in new[] { "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj", "q_proj", "o_proj" })
            Assert.Contains(site, loadedSites);
        if (kind == "moe")
            foreach (string site in new[] { "mlp.gate", "mlp.shared_expert_gate", "mlp.shared_expert.up_proj", "mlp.experts.0.gate_proj", "mlp.experts.3.up_proj", "mlp.experts.2.down_proj" })
                Assert.Contains(site, loadedSites);
        else
            foreach (string site in new[] { "gate_proj", "up_proj", "down_proj" })
                Assert.Contains(site, loadedSites);

        float refEffect = 0;
        for (int i = 0; i < baseRef.Length; i++) refEffect = MathF.Max(refEffect, MathF.Abs(adaptedRef[i] - baseRef[i]));
        Assert.True(refEffect > 0.5f, $"the reference adapter barely moves the logits ({refEffect:E2}); the comparison would be vacuous");

        float scale = MaxAbs(baseRef);
        for (int t = 0; t < tail; t++)
        {
            int n = ids.Length - (tail - 1 - t);
            int[] prefix = ids.AsSpan(0, n).ToArray();
            int[] pos = Enumerable.Range(0, n).ToArray();
            float[] baseOurs, adaptedOurs;
            using (ITensor p = model.Forward(prefix, pos, -1, kvCache: null)) baseOurs = LastRow(p);
            using (ITensor p = model.Forward(prefix, pos, -1, kvCache: null, adapter)) adaptedOurs = LastRow(p);
            Assert.Equal(vocab, baseOurs.Length);

            var refBase = baseRef.AsSpan(t * vocab, vocab);
            var refAdapted = adaptedRef.AsSpan(t * vocab, vocab);
            float baseErr = MaxDiff(baseOurs, refBase), adaptedErr = MaxDiff(adaptedOurs, refAdapted);
            Assert.True(baseErr < 1e-3f * scale, $"position {t}: base GGUF vs transformers differ by {baseErr:E2} (scale {scale:E2}): the fixture itself is off");
            Assert.True(adaptedErr < 1e-3f * scale, $"position {t}: adapted dotLLM vs transformers + peft differ by {adaptedErr:E2} (scale {scale:E2}, adapter effect {refEffect:E2})");
            Assert.True(adaptedErr * 20 < refEffect, "the adapted run must be far closer to the reference than the un-adapted run is");
        }
    }
}
