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

    /// <summary>
    /// Maps an mmproj tensor name (<c>v.blk.3.attn_qkv.weight</c>, <c>mm.0.weight</c>, <c>v.patch_embd.weight</c>, <c>v.patch_embd.weight.1</c>) to a vision LoRA
    /// site (<see cref="VisionLoraSites"/>); false for any other tensor (position embeddings, norms, biases, CLS), which stays a named refusal.
    /// </summary>
    internal static bool TryMapVisionSite(string tensor, out int index, out string site)
    {
        index = 0; site = "";
        if (tensor == "v.patch_embd.weight") { site = VisionLoraSites.PatchEmbd; return true; }
        if (tensor == "v.patch_embd.weight.1") { site = VisionLoraSites.PatchEmbd1; return true; }
        if (tensor.StartsWith("mm.", StringComparison.Ordinal) && tensor.EndsWith(".weight", StringComparison.Ordinal))
        {
            string s = tensor[..^7];
            if (s is VisionLoraSites.Mm0 or VisionLoraSites.Mm1 or VisionLoraSites.Mm2) { site = s; return true; }
            return false;
        }
        if (tensor.StartsWith("v.blk.", StringComparison.Ordinal) && tensor.EndsWith(".weight", StringComparison.Ordinal))
        {
            string rest = tensor[6..^7];
            int dot = rest.IndexOf('.');
            if (dot <= 0 || !int.TryParse(rest.AsSpan(0, dot), out index) || index < 0) return false;
            string s = rest[(dot + 1)..];
            if (!VisionLoraSites.IsBlockSite(s)) return false;
            site = s;
            return true;
        }
        return false;
    }

    /// <summary>Loads the adapter GGUF at <paramref name="path"/>.</summary>
    /// <exception cref="NotSupportedException">The file is not a LoRA adapter, has a tensor that is not a text or vision-tower / projector linear site (position embeddings, norms, biases), or mixes ranks.</exception>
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
        var visionPairs = new Dictionary<(int Index, string Site), (GgufTensorDescriptor A, GgufTensorDescriptor? B)>();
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
                // Vision-tower / projector factors (#2170): <mmproj tensor name>.lora_a / .lora_b, named by analogy with the mmproj tensors (llama.cpp has no vision LoRA).
                if (!TryMapVisionSite(n[..^7], out int vIndex, out string vSite)) { unsupported.Add(n); continue; }
                var vkey = (vIndex, vSite);
                visionPairs.TryGetValue(vkey, out var vcur);
                visionPairs[vkey] = isA ? (t, vcur.B) : (vcur.A, t);
                continue;
            }
            string stem = n[..^7];   // drop ".lora_a" / ".lora_b"
            if (!stem.EndsWith(".weight", StringComparison.Ordinal)) { unsupported.Add(n); continue; }
            stem = stem[..^7];
            if (!stem.StartsWith("blk.", StringComparison.Ordinal)) { unsupported.Add(n); continue; }
            int dot = stem.IndexOf('.', 4);
            if (dot < 0 || !int.TryParse(stem.AsSpan(4, dot - 4), out int layer)) { unsupported.Add(n); continue; }
            string? proj = MapSite(stem[(dot + 1)..]);
            if (proj is null) { unsupported.Add(n); continue; }
            var key = (layer, proj);
            pairs.TryGetValue(key, out var cur);
            pairs[key] = isA ? (t, cur.B) : (cur.A, t);
        }
        if (unsupported.Count > 0)
            throw new NotSupportedException(
                $"LoRA adapter '{path}' has tensors the runtime cannot apply: {string.Join(", ", unsupported.Take(5))}{(unsupported.Count > 5 ? ", ..." : "")}.");
        if (pairs.Count == 0 && visionPairs.Count == 0) throw new NotSupportedException($"LoRA adapter '{path}' has no LoRA tensors.");

        int rank = 0;
        var allPairs = pairs.Select(kv => (Label: $"layer {kv.Key.Layer} '{kv.Key.Proj}'", kv.Value))
            .Concat(visionPairs.Select(kv => (Label: $"vision {VisionLoraSites.TensorName(kv.Key.Index, kv.Key.Site)}", kv.Value))).ToArray();
        foreach (var (label, p) in allPairs)
        {
            if (p.A.Name is null || p.B is null)
                throw new InvalidDataException($"LoRA adapter '{path}': {label} has only one of lora_a / lora_b.");
            int r = p.A.Shape[1];
            if (p.B.Value.Shape[0] != r)
                throw new InvalidDataException($"LoRA adapter '{path}': {label} rank mismatch (lora_a {p.A.Shape}, lora_b {p.B.Value.Shape}).");
            if (rank == 0) rank = r;
            else if (rank != r) throw new NotSupportedException($"LoRA adapter '{path}' mixes ranks ({rank} and {r}); one rank per adapter is supported.");
        }
        if (!hasAlpha || alpha == 0f) alpha = rank;   // no alpha key, or alpha 0 -> scale 1 (as llama.cpp)

        var targets = pairs.Keys.Select(k => k.Proj).Distinct().OrderBy(s => s, StringComparer.Ordinal).ToArray();
        var adapter = new LoraAdapter(name, rank, alpha, targets);
        try
        {
            var work = pairs.OrderBy(k => k.Key.Layer).ThenBy(k => k.Key.Proj, StringComparer.Ordinal)
                .Select(kv => (kv.Key.Layer, kv.Key.Proj, Vision: false, kv.Value))
                .Concat(visionPairs.OrderBy(k => k.Key.Index).ThenBy(k => k.Key.Site, StringComparer.Ordinal)
                    .Select(kv => (kv.Key.Index, kv.Key.Site, Vision: true, kv.Value)));
            foreach (var (layerOrIndex, projOrSite, isVision, p) in work)
            {
                var key = (Layer: layerOrIndex, Proj: projOrSite);
                string label = isVision ? $"vision {VisionLoraSites.TensorName(layerOrIndex, projOrSite)}" : $"layer {key.Layer} '{key.Proj}'";
                var (aDesc, bDesc) = (p.A, p.B!.Value);
                if (aDesc.QuantizationType != bDesc.QuantizationType)
                    throw new NotSupportedException($"LoRA adapter '{path}': {label} mixes factor types {aDesc.QuantizationType}/{bDesc.QuantizationType}.");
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
                    var lw = new LoraLayerWeights(aH, bH, inDim, outDim, dt);
                    if (isVision) adapter.AddVisionWeights(layerOrIndex, projOrSite, lw);
                    else adapter.AddLayerWeights(key.Layer, key.Proj, lw);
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
        return adapter;
    }
}
