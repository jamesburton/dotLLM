using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Models.Gguf;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Shared fixture kit for the Gemma 4 / DiffusionGemma LoRA tests (#2159): non-degenerate synthetic checkpoints, a deterministic adapter whose factors are already rounded to F16
/// (so a device that stores F16 factors holds exactly the values the F32 oracle uses), and the same adapter MERGED into the F32 weights of an otherwise identical checkpoint.
/// </summary>
public static class Gemma4LoraKit
{
    /// <summary>
    /// The MoE (26B-shaped) fixture, all-F32 so a merge is exact: 8 layers, global every 4th (sliding 0,1,2,4,5,6, global 3 and 7: two layers of each kind), hidden 256 against
    /// q 64 / 128, kv 32 / 32 and a dense FFN of 64, so no projection is square. The sequence in the tests is longer than the sliding window (8).
    /// </summary>
    public static SyntheticGemma4Config MoeCfg => SyntheticGemma4Gguf.Tiny.AllF32() with { BlockCount = 8, GlobalLayerStride = 4 };

    /// <summary>The dense-PLE (E4B-shaped) fixture: no experts, per-layer embeddings, layers 4-7 share K/V (no k/v projections), V on every layer, all-F32.</summary>
    public static SyntheticGemma4Config DenseCfg => SyntheticGemma4Gguf.E4BLike.AllF32() with { RopeFreqsProportionalPairs = 2, GlobalRopeFreqBase = 20f };   // the proportional {1.0 x n, 1e30 x rest} rope_freqs of the released checkpoints, as the Vulkan / CUDA PLE parity tests use

    /// <summary>How an adapter's sites are chosen.</summary>
    /// <param name="Rank">LoRA rank.</param>
    /// <param name="Alpha">LoRA alpha (scale = alpha / rank).</param>
    /// <param name="Seed">PRNG seed.</param>
    /// <param name="KOnVLessLayers">Include <c>k_proj</c> on V-less global layers: the CPU keeps V = the RAW K projection there, so a merged-weights model (whose K carries the delta into V) differs by design; leave it off for a merge comparison.</param>
    /// <param name="Layers">Layers to adapt (null = all).</param>
    /// <param name="Attention">Include q/k/v/o.</param>
    /// <param name="Ffn">Include the dense gate/up/down.</param>
    /// <param name="Projs">Restrict to these projection names (null = every site the other flags allow): one site kind at a time for the per-site diagnostics.</param>
    /// <param name="Grid">EXACT-MERGE GRID: A on a 2^-3 grid, B on a 2^-6 grid (so scale * A * B is a multiple of 2^-9 for a power-of-two scale), and the base weights rounded to a 2^-9 grid by <see cref="GridBase"/> / <see cref="BuildMerged"/>, so every merged weight is exactly representable in F16 and in F32: a device that narrows every weight to F16 then holds the merged model EXACTLY, and the merged-vs-hook comparison needs no widened prediction.</param>
    /// <param name="FactorsBf16">Round the (F16-exact) factors to BF16, round-to-nearest-even: the values a device that stores BF16 factors holds.</param>
    public sealed record Spec(int Rank = 4, float Alpha = 16f, int Seed = 1, bool KOnVLessLayers = false, int[]? Layers = null, bool Attention = true, bool Ffn = true, bool FactorsBf16 = false, string[]? Projs = null, bool Grid = false);

    private static float F16(float v) => (float)(Half)v;

    /// <summary>Round-to-nearest-even to BF16 (the 16 high bits of the F32), widened back to F32: how a GPU stores a BF16 stage-1 tmp or factor.</summary>
    public static float Bf16(float v)
    {
        if (float.IsNaN(v)) return v;
        uint bits = BitConverter.SingleToUInt32Bits(v);
        bits = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
        return BitConverter.UInt32BitsToSingle(bits);
    }

    /// <summary>The (inDim, outDim) of one site on one layer of <paramref name="cfg"/>.</summary>
    public static (int In, int Out) Dims(SyntheticGemma4Config cfg, int layer, string proj)
    {
        bool global = cfg.IsGlobalLayer(layer);
        int hd = global ? cfg.GlobalHeadDim : cfg.SlidingHeadDim;
        int kv = global ? cfg.GlobalKvHeads : cfg.SlidingKvHeads;
        int ff = cfg.DenseFeedForward * (cfg.DoubleWideSharedKvFfn && cfg.SharedKvLayers > 0 && layer >= cfg.BlockCount - cfg.SharedKvLayers ? 2 : 1);
        return proj switch
        {
            "q_proj" => (cfg.HiddenSize, cfg.HeadCount * hd),
            "k_proj" or "v_proj" => (cfg.HiddenSize, kv * hd),
            "o_proj" => (cfg.HeadCount * hd, cfg.HiddenSize),
            "gate_proj" or "up_proj" => (cfg.HiddenSize, ff),
            "down_proj" => (ff, cfg.HiddenSize),
            _ => throw new ArgumentException(proj),
        };
    }

    /// <summary>The sites <paramref name="spec"/> adapts on <paramref name="cfg"/>.</summary>
    public static IEnumerable<(int Layer, string Proj)> Sites(SyntheticGemma4Config cfg, Spec spec)
        => spec.Projs is null ? AllSites(cfg, spec) : AllSites(cfg, spec).Where(x => Array.IndexOf(spec.Projs, x.Proj) >= 0);

    private static IEnumerable<(int Layer, string Proj)> AllSites(SyntheticGemma4Config cfg, Spec spec)
    {
        for (int l = 0; l < cfg.BlockCount; l++)
        {
            if (spec.Layers is not null && Array.IndexOf(spec.Layers, l) < 0) continue;
            bool global = cfg.IsGlobalLayer(l);
            bool shared = cfg.SharedKvLayers > 0 && l >= cfg.BlockCount - cfg.SharedKvLayers;
            bool vLess = global && !cfg.GlobalLayersHaveV;
            if (spec.Attention)
            {
                yield return (l, "q_proj");
                if (!shared && (!vLess || spec.KOnVLessLayers)) yield return (l, "k_proj");
                if (!shared && !vLess) yield return (l, "v_proj");
                yield return (l, "o_proj");
            }
            if (spec.Ffn)
            {
                yield return (l, "gate_proj");
                yield return (l, "up_proj");
                yield return (l, "down_proj");
            }
        }
    }

    /// <summary>Host factors of one site: <c>A [out, rank]</c> and <c>B [rank, in]</c> row-major, F16-representable.</summary>
    public static (float[] A, float[] B) Factors(SyntheticGemma4Config cfg, Spec spec, int layer, string proj)
    {
        var (inDim, outDim) = Dims(cfg, layer, proj);
        int h = spec.Seed * 7919 + layer * 131;
        foreach (char c in proj) h = h * 31 + c;   // stable across processes (string.GetHashCode is randomised)
        var rng = new Random(h);
        var b = new float[spec.Rank * inDim];
        var a = new float[outDim * spec.Rank];
        for (int i = 0; i < b.Length; i++) b[i] = F16((float)((rng.NextDouble() * 2 - 1) * 0.2));
        for (int i = 0; i < a.Length; i++) a[i] = F16((float)((rng.NextDouble() * 2 - 1) * 0.2));
        if (spec.Grid)
        {
            for (int i = 0; i < b.Length; i++) b[i] = MathF.Round(b[i] * 64f) / 64f;
            for (int i = 0; i < a.Length; i++) a[i] = MathF.Round(a[i] * 8f) / 8f;
        }
        if (spec.FactorsBf16)
        {
            for (int i = 0; i < b.Length; i++) b[i] = Bf16(b[i]);
            for (int i = 0; i < a.Length; i++) a[i] = Bf16(a[i]);
        }
        return (a, b);
    }

    /// <summary>Builds the adapter (host F32 factors, the values already F16-representable).</summary>
    public static unsafe LoraAdapter BuildAdapter(string name, SyntheticGemma4Config cfg, Spec spec)
    {
        var adapter = new LoraAdapter(name, spec.Rank, spec.Alpha, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]);
        foreach (var (layer, proj) in Sites(cfg, spec))
        {
            var (a, b) = Factors(cfg, spec, layer, proj);
            var (inDim, outDim) = Dims(cfg, layer, proj);
            nint bPtr = LoraAdapter.AllocAligned((long)spec.Rank * inDim);
            nint aPtr = LoraAdapter.AllocAligned((long)outDim * spec.Rank);
            b.CopyTo(new Span<float>((void*)bPtr, b.Length));
            a.CopyTo(new Span<float>((void*)aPtr, a.Length));
            adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(aPtr, bPtr, inDim, outDim));
        }
        return adapter;
    }

    /// <summary>
    /// The factors of one site AS A 16-BIT-FACTOR VULKAN DEVICE HOLDS THEM (<c>VulkanLoraAdapter.UploadOne</c>): the host folds <c>scale = alpha / rank</c> into the F16-exact B in F32 and THEN narrows,
    /// so the device holds <c>B' = N(scale * B)</c> and <c>A' = N(A)</c> with the scale already applied (N = F16, or BF16 round-to-nearest-even when <see cref="Spec.FactorsBf16"/>). For a power-of-two
    /// scale <c>N(scale * B) == scale * N(B)</c> and this equals <see cref="Factors"/>; otherwise <c>scale * B</c> needs more significant bits than N keeps (3 * an F16 value needs up to 13), so
    /// B' is a re-rounding of the scaled value: up to 2^-12 relative for F16, and for BF16 a DIFFERENT 2^-9 rounding than <c>scale * BF16(B)</c> (the old emulator's order, #2159 round 6). Goes away when the scale moves into the kernel (#2224).
    /// </summary>
    public static (float[] A, float[] B) DeviceHeldFactors(SyntheticGemma4Config cfg, Spec spec, int layer, string proj)
    {
        float scale = spec.Alpha / spec.Rank;
        Func<float, float> narrow = spec.FactorsBf16 ? Bf16 : F16;
        var (a, b) = Factors(cfg, spec with { FactorsBf16 = false }, layer, proj);   // the host's F16-exact values, before any narrowing
        for (int i = 0; i < b.Length; i++) b[i] = narrow(scale * b[i]);
        for (int i = 0; i < a.Length; i++) a[i] = narrow(a[i]);
        return (a, b);
    }

    /// <summary>
    /// The adapter AS A 16-BIT-FACTOR VULKAN DEVICE HOLDS IT (<see cref="DeviceHeldFactors"/>: scale folded into B before narrowing, then scale 1). With <see cref="Spec.FactorsBf16"/> the factors are
    /// narrowed to BF16 the way the device's BF16-factor arm holds them; the CPU's stage-1 seam then also rounds the same (already scaled) <c>B' x</c> the device's BF16 tmp holds.
    /// The prediction of every Vulkan 16-bit-factor arm when alpha / rank is not a power of two (the rank-1 / scale-3 case).
    /// </summary>
    public static unsafe LoraAdapter BuildDeviceHeldAdapter(string name, SyntheticGemma4Config cfg, Spec spec)
    {
        var adapter = new LoraAdapter(name, spec.Rank, spec.Rank, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]);   // alpha == rank: scale 1, already folded into B
        foreach (var (layer, proj) in Sites(cfg, spec))
        {
            var (a, b) = DeviceHeldFactors(cfg, spec, layer, proj);
            var (inDim, outDim) = Dims(cfg, layer, proj);
            nint bPtr = LoraAdapter.AllocAligned((long)spec.Rank * inDim);
            nint aPtr = LoraAdapter.AllocAligned((long)outDim * spec.Rank);
            b.CopyTo(new Span<float>((void*)bPtr, b.Length));
            a.CopyTo(new Span<float>((void*)aPtr, a.Length));
            adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(aPtr, bPtr, inDim, outDim));
        }
        return adapter;
    }

    /// <summary>
    /// A HOST adapter (scale 1) whose values are exactly the BF16 factors a Vulkan device holds for <paramref name="spec"/> (<see cref="DeviceHeldFactors"/> with BF16), with any value below the F16 normal
    /// range (2^-14) flushed to 0 so every value is ALSO exact in F16: uploaded as F16 or as BF16 factors the device holds bit-identical values, so the two kernel formats can be compared on the very values of
    /// the failing rank-1 arm (#2159 round 6) with no emulator.
    /// </summary>
    public static unsafe LoraAdapter BuildHeldBf16ValuesAdapter(string name, SyntheticGemma4Config cfg, Spec spec)
    {
        var adapter = new LoraAdapter(name, spec.Rank, spec.Rank, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]);
        foreach (var (layer, proj) in Sites(cfg, spec))
        {
            var (a, b) = DeviceHeldFactors(cfg, spec with { FactorsBf16 = true }, layer, proj);
            for (int i = 0; i < b.Length; i++) if (MathF.Abs(b[i]) < 6.103515625e-5f) b[i] = 0f;
            for (int i = 0; i < a.Length; i++) if (MathF.Abs(a[i]) < 6.103515625e-5f) a[i] = 0f;
            var (inDim, outDim) = Dims(cfg, layer, proj);
            nint bPtr = LoraAdapter.AllocAligned((long)spec.Rank * inDim);
            nint aPtr = LoraAdapter.AllocAligned((long)outDim * spec.Rank);
            b.CopyTo(new Span<float>((void*)bPtr, b.Length));
            a.CopyTo(new Span<float>((void*)aPtr, a.Length));
            adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(aPtr, bPtr, inDim, outDim));
        }
        return adapter;
    }

    /// <summary>True when <paramref name="scale"/> is a power of two (folding it into an F16 / BF16 factor is then exact).</summary>
    public static bool IsPowerOfTwoScale(float scale) => scale > 0f && (BitConverter.SingleToInt32Bits(scale) & 0x007FFFFF) == 0;

    private static string? TensorSite(string tensor, out int layer, out string proj)
    {
        layer = -1; proj = "";
        if (!tensor.StartsWith("blk.", StringComparison.Ordinal)) return null;
        int dot = tensor.IndexOf('.', 4);
        if (dot < 0 || !int.TryParse(tensor.AsSpan(4, dot - 4), out layer)) return null;
        string rest = tensor[(dot + 1)..];
        proj = rest switch
        {
            "attn_q.weight" => "q_proj",
            "attn_k.weight" => "k_proj",
            "attn_v.weight" => "v_proj",
            "attn_output.weight" => "o_proj",
            "ffn_gate.weight" => "gate_proj",
            "ffn_up.weight" => "up_proj",
            "ffn_down.weight" => "down_proj",
            _ => "",
        };
        return proj.Length == 0 ? null : proj;
    }

    /// <summary>Which tensors <see cref="BuildMerged"/> narrows to F16 when asked to: only the merged ones (the original prediction), every q/k/v/o/gate/up/down on every layer, or every 2-D matrix (what a device that stores all weights as F16 holds).</summary>
    public enum F16Scope { MergedOnly, AllProjections, EveryMatrix }

    /// <summary>Rounds every weight to the 2^-9 grid (a multiple of 2^-9 below 4 is exactly an F16 value).</summary>
    public static float[] OnGrid(float[] w)
    {
        var r = new float[w.Length];
        for (int i = 0; i < w.Length; i++) r[i] = MathF.Round(w[i] * 512f) / 512f;
        return r;
    }

    /// <summary>The BASE checkpoint of an exact-grid fixture (<see cref="Spec.Grid"/>): every 2-D matrix rounded to the 2^-9 grid, the same transform <see cref="BuildMerged"/> applies before merging.</summary>
    public static byte[] GridBase(SyntheticGemma4Config cfg, bool diffusion, uint seed, bool diffusionAsGemma4Ar = false)
    {
        Func<string, int, int, float[], float[]> t = (name, inK, outM, w) => OnGrid(w);
        return diffusionAsGemma4Ar ? SyntheticGemma4Gguf.BuildDiffusionTensorsAsGemma4(cfg, seed, t) : SyntheticGemma4Gguf.BuildTransformed(cfg, diffusion, seed, t);
    }

    /// <summary>The checkpoint with <paramref name="spec"/>'s adapter merged into its F32 weights: <c>W[o, k] += alpha/rank * sum_r A[o, r] * B[r, k]</c>. <paramref name="deviceHeld"/> merges the factors a 16-bit-factor Vulkan device holds instead (<see cref="DeviceHeldFactors"/>, scale already folded).</summary>
    public static byte[] BuildMerged(SyntheticGemma4Config cfg, bool diffusion, uint seed, Spec spec, bool roundWeightsF16 = false, bool diffusionAsGemma4Ar = false, F16Scope scope = F16Scope.MergedOnly, bool deviceHeld = false)
    {
        var sites = new HashSet<(int, string)>(Sites(cfg, spec));
        float scale = deviceHeld ? 1f : spec.Alpha / spec.Rank;   // deviceHeld: the factors already carry the scale (DeviceHeldFactors)
        Func<string, int, int, float[], float[]> transform = (name, inK, outM, w) =>
        {
            bool isSite = TensorSite(name, out int layer, out string proj) is not null;
            if (spec.Grid) w = OnGrid(w);
            if (!isSite || !sites.Contains((layer, proj)))
            {
                // A device that stores every weight as F16 narrows the UNMERGED tensors too (the seven projections on every layer, or every 2-D matrix): the faithful prediction of its merged model.
                if (roundWeightsF16 && (scope == F16Scope.EveryMatrix || (scope == F16Scope.AllProjections && isSite)))
                {
                    var r = (float[])w.Clone();
                    for (int i = 0; i < r.Length; i++) r[i] = F16(r[i]);
                    return r;
                }
                return w;
            }
            var (a, b) = deviceHeld ? DeviceHeldFactors(cfg, spec, layer, proj) : Factors(cfg, spec, layer, proj);
            var m = (float[])w.Clone();
            for (int o = 0; o < outM; o++)
                for (int r = 0; r < spec.Rank; r++)
                {
                    float ao = scale * a[o * spec.Rank + r];
                    if (ao == 0f) continue;
                    for (int k = 0; k < inK; k++) m[(long)o * inK + k] += ao * b[r * inK + k];
                }
            if (roundWeightsF16) for (int i = 0; i < m.Length; i++) m[i] = F16(m[i]);   // what a device that stores F16 weights holds
            return m;
        };
        return diffusionAsGemma4Ar ? SyntheticGemma4Gguf.BuildDiffusionTensorsAsGemma4(cfg, seed, transform) : SyntheticGemma4Gguf.BuildTransformed(cfg, diffusion, seed, transform);
    }

    /// <summary>
    /// The CPU model on <paramref name="path"/> under <paramref name="adapter"/>, returning the LAST row for an autoregressive forward and every row for a diffusion Hybrid(5) forward.
    /// <paramref name="bf16Tmp"/> rounds the LoRA stage-1 <c>tmp[rows, rank]</c> to BF16 (round-to-nearest-even) exactly where a GPU stores it, so the result PREDICTS the device's default
    /// (BF16-tmp) output from the F32 reference.
    /// </summary>
    public static float[] CpuRun(string path, DotLLM.Core.Lora.ILoraAdapter? adapter, bool diffusion, int[] tok, int[] pos, bool bf16Tmp = false, float stage1Noise = 0f, uint noiseSeed = 0x9E3779B9u)
    {
        var (model, gguf, cfg) = DotLLM.Models.ModelLoader.LoadFromGguf(path, DotLLM.Core.Configuration.ThreadingConfig.SingleThreaded);
        using (gguf) using (model)
        {
            uint noiseState = noiseSeed;   // a different seed = a different perturbation direction
            // stage1Noise: a deterministic relative perturbation of the F32 stage-1 sum BEFORE the BF16 rounding, standing in for the different accumulation order of a GPU reduction (relative error ~1e-6 on a
            // cancelling dot product). It decides which near-tie roundings flip, so emulator-vs-noisy-emulator is the NOISE FLOOR any device-vs-emulator comparison has to be judged against.
            // With bf16Tmp false the noise is applied alone (no rounding): the sensitivity of an arm to a drift-sized perturbation of its delta.
            DotLLM.Cpu.Kernels.LoraDelta.TestStage1Hook = bf16Tmp || stage1Noise != 0f ? span =>
            {
                for (int i = 0; i < span.Length; i++)
                {
                    float v = span[i];
                    if (stage1Noise != 0f)
                    {
                        noiseState = noiseState * 1664525u + 1013904223u;
                        v *= 1f + stage1Noise * (((noiseState >> 8) / (float)(1 << 24)) * 2f - 1f);
                    }
                    span[i] = bf16Tmp ? Bf16(v) : v;
                }
            } : null;
            try
            {
                if (!diffusion)
                {
                    using ITensor t = model.Forward(tok, pos, -1, null, adapter, DotLLM.Core.Attention.AttentionMaskSpec.Causal);
                    return Flat(t)[^cfg.VocabSize..];
                }
                model.SetDiffusionSelfCond(ReadOnlySpan<float>.Empty, 0, scUse: 0f);
                using ITensor d = model.Forward(tok, pos, -1, null, adapter, DotLLM.Core.Attention.AttentionMaskSpec.Hybrid(5));
                return Flat(d);
            }
            finally { DotLLM.Cpu.Kernels.LoraDelta.TestStage1Hook = null; }
        }
    }

    /// <summary>Copies the logits tensor into a flat array.</summary>
    public static unsafe float[] Flat(ITensor t)
    {
        int n = 1;
        for (int i = 0; i < t.Shape.Rank; i++) n *= t.Shape[i];
        return new ReadOnlySpan<float>((void*)t.DataPointer, n).ToArray();
    }

    /// <summary>Largest absolute difference (infinity on a non-finite value).</summary>
    public static float MaxDiff(float[] a, float[] b)
    {
        if (a.Length != b.Length) throw new ArgumentException($"length {a.Length} != {b.Length}");
        float m = 0;
        for (int i = 0; i < a.Length; i++)
        {
            float d = MathF.Abs(a[i] - b[i]);
            if (!float.IsFinite(d)) return float.PositiveInfinity;
            if (d > m) m = d;
        }
        return m;
    }
}
