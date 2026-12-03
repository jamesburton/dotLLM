using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Synthetic Inkling 2 (<c>inkling2_loop</c>) GGUF for the runtime-LoRA suites (#2143), shared by the CPU and Vulkan tests. Geometry (every dimension the model contracts on is distinct, so a swapped
/// in/out dim or a wrong site shape cannot hide in a square matrix): hidden 64, 3 query heads x 128 = 384 against 1 K/V head x 128, 16 relative lanes (48 relative logits), 4 conv taps, 4 experts of
/// width 96 (top-2), controller rank 8, vocabulary 14 (padded 16). Six layers in blocks of two, the loop core is layers 2..3 with two passes: layers 0, 2, 4 are local and 1, 3, 5 are global, so there
/// are two layers of each kind (a wrong-layer bug cannot hide as "skip") and both kinds sit inside and outside the looped core (a slot-keyed or first-pass-only bug shows from the second pass).
/// The head geometry (128 x 3 per K/V head, 16 relative lanes, 4 taps) is the one the Vulkan kernels are written for, so the same fixture runs on both backends.
/// <para>
/// Every base tensor is held as F32 in <see cref="Tensors"/>; the GGUF is written either all-F32 (the CPU merged-weights oracle: <c>W' = W + (alpha / rank) A B</c> is exact in F32) or with Q8_0
/// projection / expert / embedding tensors (the Vulkan model reads only Q8_0 / NVFP4). Seeds are FNV-1a over the tensor name: nothing depends on <c>HashCode</c>.
/// </para>
/// </summary>
internal sealed unsafe class Inkling2LoraFixture : IDisposable
{
    public const int Hidden = 64, NumHeads = 3, NumKvHeads = 1, HeadDim = 128, RelLen = 16, Taps = 4, Experts = 4, TopK = 2, ExpertFf = 96;
    public const int Vocab = 14, PaddedVocab = 16, NumLayers = 6, Block = 2, LoopStart = 2, LoopEnd = 4, Passes = 2, GateRank = 8, Window = 8, Extent = 16;
    public const int QW = NumHeads * HeadDim, KvW = NumKvHeads * HeadDim;
    public static readonly bool[] Local = [true, false, true, false, true, false];

    private readonly List<string> _files = [];

    /// <summary>Every base tensor: GGUF name to (GGUF dims, F32 data, row-major as stored).</summary>
    public readonly Dictionary<string, (int[] Dims, float[] Data)> Tensors = new();

    /// <summary>The per-expert scales of the two banks (the NVFP4 contract, here on F32 banks): index <c>[layer][expert]</c>; the oracle divides the merged delta by them.</summary>
    public readonly float[][] GateUpScale = new float[NumLayers][], DownScale = new float[NumLayers][];

    public Inkling2LoraFixture(int seed = 7)
    {
        Seed = seed;
        Build();
    }

    public int Seed { get; }

    // ───────────────────────────── site table ─────────────────────────────

    /// <summary>The adaptable sites of <paramref name="layer"/> with their base projection's (input, output) dims, taken from the TENSOR table (independent of <c>Inkling2Lora.SiteShape</c>).</summary>
    public static IEnumerable<(string Proj, int In, int Out)> SitesOf(int layer)
    {
        yield return ("q_proj", Hidden, QW);
        yield return ("k_proj", Hidden, KvW);
        yield return ("v_proj", Hidden, KvW);
        yield return ("o_proj", QW, Hidden);
        yield return ("gate_attn", Hidden, QW);
        yield return ("attn_sink_proj", Hidden, NumHeads);
        yield return ("rel_proj", Hidden, RelLen * NumHeads);
        if (!Local[layer])
        {
            yield return ("k_conv_proj", Hidden, Taps * NumKvHeads);
            yield return ("v_conv_proj", Hidden, Taps * NumKvHeads);
        }
        yield return ("mlp.gate", Hidden, Experts);
        for (int e = 0; e < Experts; e++)
        {
            yield return ($"mlp.experts.{e}.gate_proj", Hidden, ExpertFf);
            yield return ($"mlp.experts.{e}.up_proj", Hidden, ExpertFf);
            yield return ($"mlp.experts.{e}.down_proj", ExpertFf, Hidden);
        }
        if (layer >= LoopStart && layer < LoopEnd)
            foreach (string kind in Inkling2Lora.ControllerKinds)
            {
                yield return ($"controllers.{kind}.down_weight", 2 * Hidden, GateRank);
                yield return ($"controllers.{kind}.gain_weight", GateRank, Hidden);
                yield return ($"controllers.{kind}.forget_weight", GateRank, Hidden);
            }
    }

    public static IEnumerable<(int Layer, string Proj)> AllSites(bool withExperts = true)
    {
        for (int l = 0; l < NumLayers; l++)
            foreach (var s in SitesOf(l))
                if (withExperts || !s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal)) yield return (l, s.Proj);
    }

    public static (int In, int Out) DimsOf(int layer, string proj)
    {
        foreach (var s in SitesOf(layer)) if (s.Proj == proj) return (s.In, s.Out);
        throw new ArgumentException($"layer {layer} has no site '{proj}'");
    }

    private static string CtrlTensor(string proj, int layer)
    {
        var parts = proj.Split('.');   // controllers.{kind}.{mat}_weight
        string kind = parts[1] switch { "attn" => "q", "k" => "k", "v" => "v", _ => "ffn" };
        string mat = parts[2][..^7];
        return $"blk.{layer}.loop_{kind}_ctrl_{mat}.weight";
    }

    /// <summary>The GGUF tensor a dense (non-expert) site adapts.</summary>
    public static string TensorOf(int layer, string proj) => proj switch
    {
        "q_proj" => $"blk.{layer}.attn_q.weight",
        "k_proj" => $"blk.{layer}.attn_k.weight",
        "v_proj" => $"blk.{layer}.attn_v.weight",
        "o_proj" => $"blk.{layer}.attn_output.weight",
        "gate_attn" => $"blk.{layer}.attn_gate.weight",
        "attn_sink_proj" => $"blk.{layer}.attn_sink_proj.weight",
        "rel_proj" => $"blk.{layer}.attn_rel.weight",
        "k_conv_proj" => $"blk.{layer}.attn_k_conv_proj.weight",
        "v_conv_proj" => $"blk.{layer}.attn_v_conv_proj.weight",
        "mlp.gate" => $"blk.{layer}.ffn_gate_inp.weight",
        _ => proj.StartsWith("controllers.", StringComparison.Ordinal) ? CtrlTensor(proj, layer) : throw new ArgumentException(proj),
    };

    // ───────────────────────────── base model ─────────────────────────────

    public static uint StableSeed(int seed, string name, int salt = 0)
    {
        uint h = 2166136261u;
        foreach (char c in name) h = (h ^ c) * 16777619u;
        h = (h ^ (uint)seed) * 16777619u;
        h = (h ^ (uint)salt) * 16777619u;
        return h & 0x7FFFFFFF;
    }

    private float[] Random(string name, int count, float amplitude, float offset = 0f)
    {
        var rng = new Random((int)StableSeed(Seed, name));
        var a = new float[count];
        for (int i = 0; i < count; i++) a[i] = offset + ((float)rng.NextDouble() * 2f - 1f) * amplitude;
        return a;
    }

    private void Add(string name, float[] data, params int[] dims) => Tensors[name] = (dims, data);

    private void Mat(string name, int inDim, int outDim, float gain = 1.5f, int experts = 0)
    {
        float amp = gain / MathF.Sqrt(inDim);
        if (experts == 0) Add(name, Random(name, inDim * outDim, amp), inDim, outDim);
        else Add(name, Random(name, inDim * outDim * experts, amp), inDim, outDim, experts);
    }

    private void Build()
    {
        Add("token_embd.weight", Random("token_embd.weight", Hidden * PaddedVocab, 1f), Hidden, PaddedVocab);
        Add("token_embd_norm.weight", Random("token_embd_norm.weight", Hidden, 0.1f, 1f), Hidden);
        Mat("output.weight", Hidden, PaddedVocab, 2f);
        Add("output_norm.weight", Random("output_norm.weight", Hidden, 0.1f, 1f), Hidden);
        Add("output_res_query.weight", Random("output_res_query.weight", Hidden, 0.3f), Hidden);
        for (int il = 0; il < NumLayers; il++)
        {
            string B(string s) => $"blk.{il}.{s}";
            bool local = Local[il];
            Mat(B("attn_q.weight"), Hidden, QW); Mat(B("attn_k.weight"), Hidden, KvW); Mat(B("attn_v.weight"), Hidden, KvW);
            Mat(B("attn_output.weight"), QW, Hidden); Mat(B("attn_gate.weight"), Hidden, QW);
            Mat(B("attn_sink_proj.weight"), Hidden, NumHeads); Mat(B("attn_rel.weight"), Hidden, RelLen * NumHeads);
            Add(B("attn_q_clip.weight"), Random(B("attn_q_clip.weight"), HeadDim * NumHeads, 0.1f, 1f), HeadDim, NumHeads);
            Add(B("attn_rel_bias.weight"), Random(B("attn_rel_bias.weight"), RelLen * (local ? Window : Extent), 0.2f), RelLen, local ? Window : Extent);
            Add(B("attn_rel_clip.weight"), Random(B("attn_rel_clip.weight"), RelLen * NumHeads, 0.1f, 1f), RelLen, NumHeads);
            Add(B("attn_k_conv.weight"), Random(B("attn_k_conv.weight"), Taps * KvW, 0.3f), Taps, KvW);
            Add(B("attn_v_conv.weight"), Random(B("attn_v_conv.weight"), Taps * KvW, 0.3f), Taps, KvW);
            Add(B("attn_post_conv.weight"), Random(B("attn_post_conv.weight"), Taps * Hidden, 0.3f), Taps, Hidden);
            Add(B("ffn_post_conv.weight"), Random(B("ffn_post_conv.weight"), Taps * Hidden, 0.3f), Taps, Hidden);
            Add(B("ffn_res_query.weight"), Random(B("ffn_res_query.weight"), Hidden, 0.3f), Hidden);
            Add(B("ffn_norm.weight"), Random(B("ffn_norm.weight"), Hidden, 0.1f, 1f), Hidden);
            Mat(B("ffn_gate_inp.weight"), Hidden, Experts, 3f);
            Add(B("exp_probs_b.bias"), Random(B("exp_probs_b.bias"), Experts, 0.05f), Experts);
            Mat(B("ffn_gate_up_exps.weight"), Hidden, 2 * ExpertFf, 1.5f, Experts);
            Mat(B("ffn_down_exps.weight"), ExpertFf, Hidden, 1.5f, Experts);
            GateUpScale[il] = Random(B("ffn_gate_up_exps.scale"), Experts, 0.4f, 1f);
            DownScale[il] = Random(B("ffn_down_exps.scale"), Experts, 0.4f, 1f);
            Add(B("ffn_gate_up_exps.scale"), GateUpScale[il], Experts);
            Add(B("ffn_down_exps.scale"), DownScale[il], Experts);
            if (local) Add(B("attn_norm.weight"), Random(B("attn_norm.weight"), Hidden, 0.1f, 1f), Hidden);
            else
            {
                foreach (string n in new[] { "attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight" }) Add(B(n), Random(B(n), Hidden, 0.1f, 1f), Hidden);
                Mat(B("attn_k_conv_proj.weight"), Hidden, Taps * NumKvHeads, 1f); Mat(B("attn_v_conv_proj.weight"), Hidden, Taps * NumKvHeads, 1f);
            }
            if (il > 0) Add(B("attn_res_query.weight"), Random(B("attn_res_query.weight"), Hidden * (local ? 1 : 3), 0.3f), local ? [Hidden] : [Hidden, 3]);
            if (il >= LoopStart && il < LoopEnd)
            {
                Add(B("loop_msg_query.weight"), Random(B("loop_msg_query.weight"), Hidden * 4, 0.3f), Hidden, 4);
                foreach (string kind in new[] { "q", "k", "v", "ffn" })
                {
                    Mat(B($"loop_{kind}_ctrl_down.weight"), 2 * Hidden, GateRank, 1.5f);
                    Mat(B($"loop_{kind}_ctrl_gain.weight"), GateRank, Hidden, 1.5f);
                    Mat(B($"loop_{kind}_ctrl_forget.weight"), GateRank, Hidden, 1.5f);
                }
            }
        }
    }

    // ───────────────────────────── adapters and the merged-weights oracle ─────────────────────────────

    /// <summary>An adapter over <paramref name="sites"/> with distinct random factors per (layer, site): B = [rank, in], A = [out, rank]; the seed mixes the layer and the site name.</summary>
    public static LoraAdapter BuildAdapter(string name, IEnumerable<(int Layer, string Proj)> sites, int rank, float alpha, int seed = 11, float amplitude = 0.15f)
    {
        var adapter = new LoraAdapter(name, rank, alpha, ["fixture"]);
        foreach (var (layer, proj) in sites)
        {
            var (inDim, outDim) = DimsOf(layer, proj);
            var rng = new Random((int)StableSeed(seed, proj, layer));
            nint b = LoraAdapter.AllocAligned((long)rank * inDim), a = LoraAdapter.AllocAligned((long)outDim * rank);
            for (long i = 0; i < (long)rank * inDim; i++) ((float*)b)[i] = ((float)rng.NextDouble() * 2f - 1f) * amplitude;
            for (long i = 0; i < (long)outDim * rank; i++) ((float*)a)[i] = ((float)rng.NextDouble() * 2f - 1f) * amplitude;
            adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inDim, outDim));
        }
        return adapter;
    }

    /// <summary>
    /// Merges <paramref name="adapter"/> into the F32 weights of this fixture in place, with no hook code involved: <c>W[o, i] += (alpha / rank) sum_r A[o, r] B[r, i]</c>. An expert site's delta is
    /// divided by that expert's per-expert scale, because the model multiplies the base matmul output by it and adds the (unscaled) delta after: <c>s (W x) + d == s ((W + d / s) x)</c>.
    /// </summary>
    public void Merge(ILoraAdapter adapter)
    {
        float scale = adapter.Alpha / adapter.Rank;
        int rank = adapter.Rank;
        foreach (var (layer, proj, _, w) in adapter.EnumerateWeights()!)
        {
            float* A = (float*)w.AHandle, B = (float*)w.BHandle;
            string tensor; long rowBase = 0; int rowsPerExpert; float divisor = 1f;
            if (Inkling2Lora.TryParseExpertSite(proj, out int e, out string kind))
            {
                if (kind == "down_proj") { tensor = $"blk.{layer}.ffn_down_exps.weight"; rowsPerExpert = Hidden; divisor = DownScale[layer][e]; rowBase = (long)e * rowsPerExpert; }
                else { tensor = $"blk.{layer}.ffn_gate_up_exps.weight"; rowsPerExpert = 2 * ExpertFf; divisor = GateUpScale[layer][e]; rowBase = (long)e * rowsPerExpert + (kind == "gate_proj" ? 0 : ExpertFf); }
            }
            else tensor = TensorOf(layer, proj);
            float[] W = Tensors[tensor].Data;
            for (int o = 0; o < w.OutputDim; o++)
                for (int i = 0; i < w.InputDim; i++)
                {
                    double d = 0;
                    for (int r = 0; r < rank; r++) d += (double)A[o * rank + r] * B[r * w.InputDim + i];
                    W[(rowBase + o) * w.InputDim + i] += (float)(scale * d / divisor);
                }
        }
    }

    /// <summary>A deep copy (so an oracle can merge into its own weights).</summary>
    public Inkling2LoraFixture Clone()
    {
        var c = new Inkling2LoraFixture(Seed);   // same seed: identical weights, no shared arrays
        return c;
    }

    // ───────────────────────────── GGUF ─────────────────────────────

    private static bool QuantizesToQ8(string name) =>
        name.EndsWith("attn_q.weight") || name.EndsWith("attn_k.weight") || name.EndsWith("attn_v.weight") || name.EndsWith("attn_output.weight") || name.EndsWith("attn_gate.weight") || name.EndsWith("attn_sink_proj.weight")
        || name.EndsWith("attn_rel.weight") || name.EndsWith("_exps.weight") || name.EndsWith("conv_proj.weight")
        || name == "token_embd.weight" || name == "output.weight";

    /// <summary>The GGUF bytes. <paramref name="q8"/>: projections, expert banks, embedding and LM head as Q8_0 (what the Vulkan model reads); otherwise everything is F32.</summary>
    public byte[] BuildGguf(bool q8)
    {
        const string a = "inkling2_loop";
        var w = new GgufWriter();
        w.AddString("general.architecture", a);
        w.AddUInt32($"{a}.block_count", NumLayers); w.AddUInt32($"{a}.embedding_length", Hidden);
        w.AddInt32Array($"{a}.attention.head_count", Enumerable.Repeat(NumHeads, NumLayers).ToArray());
        w.AddInt32Array($"{a}.attention.head_count_kv", Enumerable.Repeat(NumKvHeads, NumLayers).ToArray());
        w.AddUInt32($"{a}.attention.key_length", HeadDim); w.AddUInt32($"{a}.attention.value_length", HeadDim);
        w.AddFloat32($"{a}.attention.layer_norm_rms_epsilon", 1e-6f);
        w.AddUInt32($"{a}.vocab_size", PaddedVocab); w.AddUInt32($"{a}.vocab_size_unpadded", Vocab);
        w.AddUInt32($"{a}.expert_count", Experts); w.AddUInt32($"{a}.expert_used_count", TopK); w.AddUInt32($"{a}.expert_feed_forward_length", ExpertFf);
        w.AddUInt32($"{a}.attention.sliding_window", Window);
        w.AddBoolArray($"{a}.attention.sliding_window_pattern", Local);
        w.AddUInt32($"{a}.shortconv.l_cache", Taps); w.AddFloat32($"{a}.expert_weights_scale", 8f);
        w.AddFloat32($"{a}.activation.situ_beta", 4f); w.AddFloat32($"{a}.activation.situ_linear_beta", 25f);
        w.AddUInt32($"{a}.attn_res.block_size", Block); w.AddFloat32($"{a}.final_logit_softcapping", 30f);
        w.AddUInt32($"{a}.attention.relative_length", RelLen); w.AddUInt32($"{a}.attention.relative_extent", Extent);
        w.AddFloat32($"{a}.attention.qk_clip", 22.6f); w.AddFloat32($"{a}.attention.relative_clip", 8f);
        w.AddUInt32($"{a}.attention.log_scale_floor", 8192); w.AddFloat32($"{a}.attention.log_scale_alpha", 0.1f);
        w.AddUInt32($"{a}.context_length", 64);
        w.AddUInt32($"{a}.loop.start", LoopStart); w.AddUInt32($"{a}.loop.end", LoopEnd); w.AddUInt32($"{a}.loop.count", Passes); w.AddUInt32($"{a}.loop.gate_rank", GateRank);
        w.AddBool($"{a}.loop.varying", false);
        foreach (var (name, (dims, data)) in Tensors)
        {
            if (q8 && QuantizesToQ8(name))
            {
                byte[] q = Quantize.FromFloat32(data, data.Length, QuantizationType.Q8_0);
                w.AddTensor(name, dims, (uint)QuantizationType.Q8_0, q);
            }
            else w.AddTensor(name, dims, (uint)QuantizationType.F32, MemoryMarshal.AsBytes(data.AsSpan()).ToArray());
        }
        return w.Build();
    }

    /// <summary>Writes the GGUF to a unique file under the temp directory and returns its path (deleted on <see cref="Dispose"/>).</summary>
    public string WriteGguf(bool q8)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-ink2lora-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, BuildGguf(q8));
        _files.Add(path);
        return path;
    }

    public void Dispose()
    {
        foreach (string f in _files) { try { File.Delete(f); } catch (IOException) { } catch (UnauthorizedAccessException) { } }
        _files.Clear();
    }
}
