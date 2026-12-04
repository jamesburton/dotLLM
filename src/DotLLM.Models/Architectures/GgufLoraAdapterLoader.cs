using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Gguf;

namespace DotLLM.Models.Architectures;

/// <summary>
/// Loads a llama.cpp-format LoRA adapter GGUF (<c>general.type = adapter</c>, <c>adapter.type = lora</c>, <c>adapter.lora.alpha</c> (the underscore spelling is a fallback),
/// tensors <c>blk.N.&lt;site&gt;.weight.lora_a</c> / <c>.lora_b</c>) into a runtime <see cref="LoraAdapter"/> (issue #2097). The factors are copied
/// verbatim (no merge into the base weights, no widening): GGUF <c>lora_a</c> is <c>[in, rank]</c> = dotLLM's <c>B</c> (<c>[rank, in]</c> row-major) and
/// <c>lora_b</c> is <c>[rank, out]</c> = dotLLM's <c>A</c> (<c>[out, rank]</c> row-major). The scale is <c>alpha / rank</c> like llama.cpp.
/// </summary>
public static unsafe class GgufLoraAdapterLoader
{
    /// <summary>True when <paramref name="path"/> is a file (not a PEFT directory).</summary>
    public static bool IsGgufAdapterPath(string path) => File.Exists(path) && path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase);

    private static void NarrowToF16(float* src, Half* dst, long n, string path, (int Layer, string Proj) site)
    {
        for (long i = 0; i < n; i++)
        {
            float v = src[i];
            if (Math.Abs(v) > 65504f) throw new InvalidDataException($"LoRA adapter '{path}': layer {site.Layer} '{site.Proj}' has a factor value {v} outside the F16 range.");
            dst[i] = (Half)v;
        }
    }

    /// <summary>Loads a PEFT directory or a GGUF adapter file, whichever <paramref name="path"/> names.</summary>
    public static LoraAdapter LoadAny(string name, string path, ModelConfig? baseConfig)
        => IsGgufAdapterPath(path) ? Load(name, path, baseConfig) : PeftAdapterLoader.LoadFromDirectory(name, path, baseConfig);

    /// <summary>GGUF site name (<c>attn_output</c>) to the projection name the runtime models use (<c>o_proj</c>); null when not a projection site.</summary>
    internal static string? MapSite(string site) => site switch
    {
        "attn_q" => "q_proj",
        "attn_k" => "k_proj",
        "attn_v" => "v_proj",
        "attn_output" => "o_proj",
        "attn_qkv" => "in_proj_qkv",
        "attn_gate" => "in_proj_z",
        "ssm_alpha" => "in_proj_a",
        "ssm_beta" => "in_proj_b",
        "ssm_out" => "out_proj",
        "ffn_gate" => "gate_proj",
        "ffn_up" => "up_proj",
        "ffn_down" => "down_proj",
        _ => null,
    };

    /// <summary>Loads the adapter GGUF at <paramref name="path"/>.</summary>
    /// <exception cref="NotSupportedException">The file is not a LoRA adapter, targets the vision tower or an unsupported tensor, or mixes ranks.</exception>
    /// <param name="name">Adapter name.</param>
    /// <param name="path">The adapter GGUF.</param>
    /// <param name="baseConfig">Unused (shape checks are the model's); kept for symmetry with the PEFT loader.</param>
    /// <param name="narrowF32ToF16">
    /// Store F32 factors as F16 (precision rule 1; the kernels widen per call, F32 accumulate). A value outside the F16 range is refused. Pass false only for a measurement control.
    /// </param>
    public static LoraAdapter Load(string name, string path, ModelConfig? baseConfig = null, bool narrowF32ToF16 = true)
    {
        using var file = GgufFile.Open(path);
        var md = file.Metadata;
        if (md.GetStringOrDefault("general.type", "") != "adapter" || md.GetStringOrDefault("adapter.type", "") != "lora")
            throw new NotSupportedException($"'{path}' is not a LoRA adapter GGUF (general.type = adapter, adapter.type = lora expected).");
        // llama.cpp writes and reads "adapter.lora.alpha" (gguf-py Keys.Adapter.LORA_ALPHA, llama-adapter.cpp); the underscore spelling is accepted as a fallback.
        // A present non-zero value is honoured as is (negative included: scale = alpha / rank). llama.cpp computes `alpha ? scale * alpha / rank : scale`, so an absent key or an alpha of 0 means scale 1.
        // Deliberate difference: llama.cpp ignores the underscore key "adapter.lora_alpha"; we honour it, so a rank-r file that only has that key gets alpha/rank from us and 1 from llama.cpp.
        bool hasAlpha = md.TryGetValue("adapter.lora.alpha", out _) || md.TryGetValue("adapter.lora_alpha", out _);
        float alpha = md.TryGetValue("adapter.lora.alpha", out _) ? md.GetFloat32("adapter.lora.alpha") : md.GetFloat32OrDefault("adapter.lora_alpha", 0f);

        var pairs = new Dictionary<(int Layer, string Proj), (GgufTensorDescriptor A, GgufTensorDescriptor? B)>();
        GgufTensorDescriptor? embdA = null, embdB = null;   // token_embd: lora_a is TRANSPOSED by the converter ([vocab, rank] row-major), see below
        var vision = new List<string>();
        var unsupported = new List<string>();
        foreach (var t in file.Tensors)
        {
            string n = t.Name;
            bool isA = n.EndsWith(".lora_a", StringComparison.Ordinal);
            bool isB = n.EndsWith(".lora_b", StringComparison.Ordinal);
            if (!isA && !isB) { unsupported.Add(n); continue; }
            if (n.StartsWith("v.", StringComparison.Ordinal) || n.StartsWith("mm.", StringComparison.Ordinal) || n.StartsWith("vision", StringComparison.Ordinal)
                || n.StartsWith("clip.", StringComparison.Ordinal) || n.StartsWith("visual.", StringComparison.Ordinal))
            {
                vision.Add(n);
                continue;
            }
            string stem = n[..^7];   // drop ".lora_a" / ".lora_b"
            if (!stem.EndsWith(".weight", StringComparison.Ordinal)) { unsupported.Add(n); continue; }
            stem = stem[..^7];
            // Model-level sites (#2173): llama.cpp names the LM head "output" (an ordinary [hidden, rank] / [rank, vocab] pair) and the embedding "token_embd".
            if (stem == "output") { var okey = (LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite); pairs.TryGetValue(okey, out var ocur); pairs[okey] = isA ? (t, ocur.B) : (ocur.A, t); continue; }
            if (stem == "token_embd") { if (isA) embdA = t; else embdB = t; continue; }
            if (!stem.StartsWith("blk.", StringComparison.Ordinal)) { unsupported.Add(n); continue; }
            int dot = stem.IndexOf('.', 4);
            if (dot < 0 || !int.TryParse(stem.AsSpan(4, dot - 4), out int layer)) { unsupported.Add(n); continue; }
            string? proj = MapSite(stem[(dot + 1)..]);
            if (proj is null) { unsupported.Add(n); continue; }
            var key = (layer, proj);
            pairs.TryGetValue(key, out var cur);
            pairs[key] = isA ? (t, cur.B) : (cur.A, t);
        }
        if (vision.Count > 0)
            throw new NotSupportedException(
                $"LoRA adapter '{path}' targets the vision tower ({string.Join(", ", vision.Take(3))}{(vision.Count > 3 ? ", ..." : "")}): " +
                "adapters on the ViT / multimodal projector are not supported (the image encoder runs the unadapted projector weights). Use a text-model-only adapter.");
        if (unsupported.Count > 0)
            throw new NotSupportedException(
                $"LoRA adapter '{path}' has tensors the runtime cannot apply: {string.Join(", ", unsupported.Take(5))}{(unsupported.Count > 5 ? ", ..." : "")}.");
        if (embdA is null != embdB is null)
            throw new InvalidDataException($"LoRA adapter '{path}': token_embd has only one of lora_a / lora_b.");
        if (pairs.Count == 0 && embdA is null) throw new NotSupportedException($"LoRA adapter '{path}' has no LoRA tensors.");

        int rank = 0;
        foreach (var (key, p) in pairs)
        {
            if (p.A.Name is null || p.B is null)
                throw new InvalidDataException($"LoRA adapter '{path}': layer {key.Layer} '{key.Proj}' has only one of lora_a / lora_b.");
            int r = p.A.Shape[1];
            if (p.B.Value.Shape[0] != r)
                throw new InvalidDataException($"LoRA adapter '{path}': layer {key.Layer} '{key.Proj}' rank mismatch (lora_a {p.A.Shape}, lora_b {p.B.Value.Shape}).");
            if (rank == 0) rank = r;
            else if (rank != r) throw new NotSupportedException($"LoRA adapter '{path}' mixes ranks ({rank} and {r}); one rank per adapter is supported.");
        }
        if (embdA is { } ea)
        {
            // converter: `lora_a = lora_a.T` for token_embd (llm_build_inp_embd gathers rows of it): ggml lora_a [rank, vocab] (torch [vocab, rank]), lora_b [rank, hidden].
            int er = ea.Shape[0];
            if (embdB!.Value.Shape[0] != er)
                throw new InvalidDataException($"LoRA adapter '{path}': token_embd rank mismatch (lora_a {ea.Shape}, lora_b {embdB.Value.Shape}).");
            if (rank == 0) rank = er;
            else if (rank != er) throw new NotSupportedException($"LoRA adapter '{path}' mixes ranks ({rank} and {er}); one rank per adapter is supported.");
        }
        if (!hasAlpha || alpha == 0f) alpha = rank;   // no alpha key, or alpha 0 -> scale 1 (as llama.cpp)

        var targets = pairs.Keys.Select(k => k.Proj).Concat(embdA is null ? [] : [LoraAdapter.EmbedTokensSite]).Distinct().OrderBy(s => s, StringComparer.Ordinal).ToArray();
        var adapter = new LoraAdapter(name, rank, alpha, targets);
        try
        {
            foreach (var (key, p) in pairs.OrderBy(k => k.Key.Layer).ThenBy(k => k.Key.Proj, StringComparer.Ordinal))
            {
                var (aDesc, bDesc) = (p.A, p.B!.Value);
                if (aDesc.QuantizationType != bDesc.QuantizationType)
                    throw new NotSupportedException($"LoRA adapter '{path}': layer {key.Layer} '{key.Proj}' mixes factor types {aDesc.QuantizationType}/{bDesc.QuantizationType}.");
                LoraWeightDType dt = aDesc.QuantizationType switch
                {
                    QuantizationType.F32 => LoraWeightDType.F32,
                    QuantizationType.F16 => LoraWeightDType.F16,
                    QuantizationType.BF16 => LoraWeightDType.BF16,
                    _ => throw new NotSupportedException($"LoRA adapter '{path}': factor type {aDesc.QuantizationType} is not supported (F32, F16 or BF16)."),
                };
                bool narrow = narrowF32ToF16 && dt == LoraWeightDType.F32;
                if (narrow) dt = LoraWeightDType.F16;
                int esz = dt == LoraWeightDType.F32 ? 4 : 2;
                int inDim = aDesc.Shape[0], outDim = bDesc.Shape[1];
                long aBytes = (long)inDim * rank * esz;      // dotLLM B [rank, in]
                long bBytes = (long)outDim * rank * esz;     // dotLLM A [out, rank]
                nint bH = (nint)NativeMemory.AlignedAlloc((nuint)aBytes, 64);
                nint aH = (nint)NativeMemory.AlignedAlloc((nuint)bBytes, 64);
                try
                {
                    if (narrow)
                    {
                        NarrowToF16((float*)file.TensorDataPointer(aDesc), (Half*)bH, (long)inDim * rank, path, key);
                        NarrowToF16((float*)file.TensorDataPointer(bDesc), (Half*)aH, (long)outDim * rank, path, key);
                    }
                    else
                    {
                        Buffer.MemoryCopy((void*)file.TensorDataPointer(aDesc), (void*)bH, aBytes, aBytes);
                        Buffer.MemoryCopy((void*)file.TensorDataPointer(bDesc), (void*)aH, bBytes, bBytes);
                    }
                    adapter.AddLayerWeights(key.Layer, key.Proj, new LoraLayerWeights(aH, bH, inDim, outDim, dt));
                }
                catch
                {
                    NativeMemory.AlignedFree((void*)aH);
                    NativeMemory.AlignedFree((void*)bH);
                    throw;
                }
            }
        }
        catch
        {
            adapter.Dispose();
            throw;
        }
        try
        {
            if (embdA is { } ea2) AddTokenEmbedding(adapter, path, file, ea2, embdB!.Value, rank, narrowF32ToF16);
        }
        catch
        {
            adapter.Dispose();
            throw;
        }
        return adapter;
    }

    /// <summary>
    /// <c>token_embd.weight.lora_a/b</c> into the embedding site: lora_a is [vocab, rank] row-major (the converter transposes the PEFT <c>lora_embedding_A</c> [rank, vocab]); the site
    /// stores B (down) as [rank, vocab] like every other site, so the factor is transposed back here; lora_b is [hidden, rank] verbatim (A, up).
    /// </summary>
    private static void AddTokenEmbedding(LoraAdapter adapter, string path, GgufFile file, GgufTensorDescriptor a, GgufTensorDescriptor b, int rank, bool narrowF32ToF16)
    {
        if (a.QuantizationType != b.QuantizationType)
            throw new NotSupportedException($"LoRA adapter '{path}': token_embd mixes factor types {a.QuantizationType}/{b.QuantizationType}.");
        LoraWeightDType dt = a.QuantizationType switch
        {
            QuantizationType.F32 => LoraWeightDType.F32,
            QuantizationType.F16 => LoraWeightDType.F16,
            QuantizationType.BF16 => LoraWeightDType.BF16,
            _ => throw new NotSupportedException($"LoRA adapter '{path}': factor type {a.QuantizationType} is not supported (F32, F16 or BF16)."),
        };
        bool narrow = narrowF32ToF16 && dt == LoraWeightDType.F32;
        if (narrow) dt = LoraWeightDType.F16;
        int esz = dt == LoraWeightDType.F32 ? 4 : 2;
        int vocab = a.Shape[1], hidden = b.Shape[1];
        long bElems = (long)rank * vocab, aElems = (long)hidden * rank;
        nint bH = (nint)NativeMemory.AlignedAlloc((nuint)(bElems * esz), 64);
        nint aH = (nint)NativeMemory.AlignedAlloc((nuint)(aElems * esz), 64);
        try
        {
            byte* src = (byte*)file.TensorDataPointer(a);
            int srcEsz = dt == LoraWeightDType.F32 || narrow ? 4 : 2;
            for (long v = 0; v < vocab; v++)
                for (int k = 0; k < rank; k++)
                {
                    byte* from = src + ((long)v * rank + k) * srcEsz;
                    long to = (long)k * vocab + v;
                    if (narrow)
                    {
                        float f = *(float*)from;
                        if (Math.Abs(f) > 65504f) throw new InvalidDataException($"LoRA adapter '{path}': token_embd has a factor value {f} outside the F16 range.");
                        ((Half*)bH)[to] = (Half)f;
                    }
                    else Buffer.MemoryCopy(from, (byte*)bH + to * esz, esz, esz);
                }
            if (narrow) NarrowToF16((float*)file.TensorDataPointer(b), (Half*)aH, aElems, path, (LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite));
            else Buffer.MemoryCopy((void*)file.TensorDataPointer(b), (void*)aH, aElems * esz, aElems * esz);
            adapter.AddLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite, new LoraLayerWeights(aH, bH, vocab, hidden, dt));
        }
        catch
        {
            NativeMemory.AlignedFree((void*)aH);
            NativeMemory.AlignedFree((void*)bH);
            throw;
        }
    }
}
