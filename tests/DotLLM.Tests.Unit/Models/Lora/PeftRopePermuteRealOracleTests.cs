using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Real-framework oracle for the q/k row permutation of a Hugging Face PEFT adapter loaded onto a llama.cpp-converted GGUF (#2200), env-gated.
/// <para>
/// llama.cpp's <c>convert_hf_to_gguf.py</c> permutes the rows of <c>q_proj</c> / <c>k_proj</c> for the Llama family (<c>LlamaModel.undo_permute</c>: the HF
/// <c>rotate_half</c> order becomes the interleaved order of NORM RoPE), and <c>convert_lora_to_gguf.py</c> permutes <c>lora_B</c> the same way. A PEFT
/// directory is in HF order, so the loader must permute its q/k <c>lora_B</c> rows for such a base, and must not touch an adapter GGUF (already permuted).
/// </para>
/// <para>
/// Fixtures (<c>Reference/gen_peft_rope_permute_oracle.py</c>): per kind, a tiny random HF model (hidden 64, 2 layers, 4 heads, 2 KV heads, head_dim 16), a
/// REAL peft LoRA (rank 4, random factors) on q/k/v/o, transformers + peft logits with and without it, the F32 GGUF from llama.cpp's own converter and the
/// adapter GGUF from llama.cpp's own <c>convert_lora_to_gguf.py</c>. <c>llama</c> is the affected kind (arch <c>llama</c>, permuted q/k); <c>qwen3</c> is the
/// control (arch <c>qwen3</c>, HF order kept). The test runs the dotLLM CPU model on the GGUF with each adapter form and compares the last four positions.
/// </para>
/// <para>Set <c>DOTLLM_PEFT_ROPE_PERMUTE_ORACLE</c> to the fixture directory (or <c>1</c> for <c>~/.dotllm/test-cache/peft-rope-permute-oracle</c>).</para>
/// </summary>
public sealed unsafe class PeftRopePermuteRealOracleTests(Xunit.Abstractions.ITestOutputHelper output)
{
    private static string? Dir(string kind)
    {
        string? v = Environment.GetEnvironmentVariable("DOTLLM_PEFT_ROPE_PERMUTE_ORACLE");
        if (string.IsNullOrEmpty(v)) return null;
        string dir = v == "1" ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "peft-rope-permute-oracle") : v;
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

    private static float MaxDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float m = 0;
        for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }

    /// <summary>
    /// <paramref name="kind"/>: llama (affected), qwen3 (control), llama_dora (affected base, DoRA adapter: the magnitude vector follows the rows).
    /// <paramref name="baseForm"/>: <c>gguf</c> (llama.cpp-converted, q/k permuted for llama) or <c>safetensors</c> (the HF checkpoint, HF order: an adapter
    /// GGUF, which <c>convert_lora_to_gguf.py</c> permuted, must be inverse-permuted for it). <paramref name="adapterForm"/>: <c>peft</c> directory or
    /// <c>gguf</c> adapter.
    /// </summary>
    [SkippableTheory]
    [InlineData("llama", "gguf", "peft")]
    [InlineData("llama", "gguf", "gguf")]
    [InlineData("llama", "safetensors", "gguf")]
    [InlineData("llama", "safetensors", "peft")]
    [InlineData("qwen3", "gguf", "peft")]
    [InlineData("qwen3", "gguf", "gguf")]
    [InlineData("llama_dora", "gguf", "peft")]
    public void AdapterOnLlamaCppGguf_MatchesTransformersPeftLogits(string kind, string baseForm, string adapterForm)
    {
        string? dir = Dir(kind);
        Skip.If(dir is null, "DOTLLM_PEFT_ROPE_PERMUTE_ORACLE is not set (or the fixture directory has no model-f32.gguf).");
        Skip.If(baseForm == "safetensors" && !File.Exists(Path.Combine(dir!, "hf", "model.safetensors")), "the fixture has no hf/ safetensors base.");
        var (baseRef, bShape) = ReadNpy(Path.Combine(dir!, "base_logits.npy"));
        var (adaptedRef, _) = ReadNpy(Path.Combine(dir!, "adapted_logits.npy"));
        int tail = bShape[0], vocab = bShape[1];
        using var meta = System.Text.Json.JsonDocument.Parse(File.ReadAllText(Path.Combine(dir!, "reference.json")));
        int[] ids = meta.RootElement.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();

        IModel model; IDisposable source; ModelConfig config;
        if (baseForm == "gguf")
            (model, source, config) = ModelLoader.LoadFromGguf(Path.Combine(dir!, "model-f32.gguf"));
        else
            (model, source, config) = ModelLoader.LoadFromSafetensors(Path.Combine(dir!, "hf"));
        using var _m = model; using var _g = source;
        using LoraAdapter adapter = adapterForm == "peft"
            ? PeftAdapterLoader.LoadFromDirectory("real", Path.Combine(dir!, "adapter"), config)
            : GgufLoraAdapterLoader.Load("real", Path.Combine(dir!, "adapter-f32.gguf"), config, narrowF32ToF16: false);
        Assert.Equal(LoraQkRowOrders.For(config), adapter.QkRowOrder);
        DotLLM.Core.Lora.LoraAdmission.EnsureSupported(model, adapter);   // the path every engine / server / CLI request takes (and the DoRA norm pass)
        Assert.Equal(4, adapter.Rank);
        var loadedSites = adapter.EnumerateWeights()!.Select(e => e.Proj).ToHashSet(StringComparer.Ordinal);
        foreach (string site in new[] { "q_proj", "k_proj", "v_proj", "o_proj" })
            Assert.Contains(site, loadedSites);

        float refEffect = 0, scale = 0;
        for (int i = 0; i < baseRef.Length; i++)
        {
            refEffect = MathF.Max(refEffect, MathF.Abs(adaptedRef[i] - baseRef[i]));
            scale = MathF.Max(scale, MathF.Abs(baseRef[i]));
        }
        Assert.True(refEffect > 0.5f, $"the reference adapter barely moves the logits ({refEffect:E2}); the comparison would be vacuous");

        // The GGUF adapter is read without the default F16 narrowing (measurement control): the question here is the row order, not the storage precision.
        float tol = 1e-3f * scale;
        var failures = new List<string>();   // every position is measured and logged before any assert, so a failure reports all of them
        for (int t = 0; t < tail; t++)
        {
            int n = ids.Length - (tail - 1 - t);
            int[] prefix = ids.AsSpan(0, n).ToArray();
            int[] pos = Enumerable.Range(0, n).ToArray();
            float[] baseOurs, adaptedOurs;
            using (ITensor p = model.Forward(prefix, pos, -1, kvCache: null)) baseOurs = LastRow(p);
            using (ITensor p = model.Forward(prefix, pos, -1, kvCache: null, adapter)) adaptedOurs = LastRow(p);
            Assert.Equal(vocab, baseOurs.Length);

            float baseErr = MaxDiff(baseOurs, baseRef.AsSpan(t * vocab, vocab));
            float adaptedErr = MaxDiff(adaptedOurs, adaptedRef.AsSpan(t * vocab, vocab));
            output.WriteLine($"[#2200 oracle] {kind}/{baseForm}/{adapterForm} pos {n - 1}: base err {baseErr:E2}, adapted err {adaptedErr:E2}, adapter effect {refEffect:E2}, scale {scale:E2}");
            if (baseErr >= 1e-3f * scale)
                failures.Add($"position {n - 1}: base ({baseForm}) vs transformers differ by {baseErr:E2} (scale {scale:E2}): the fixture itself is off");
            if (adaptedErr >= tol || adaptedErr * 20 >= refEffect)
                failures.Add($"position {n - 1}: adapted dotLLM ({baseForm} base, {adapterForm} adapter) vs transformers + peft differ by {adaptedErr:E2} "
                             + $"(tolerance {tol:E2}, adapter effect {refEffect:E2})");
        }
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }
}
