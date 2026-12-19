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
/// width 192 (top-2; a multiple of 64 so the down bank can be NVFP4), controller rank 8, vocabulary 14 (padded 16). Six layers in blocks of two, the loop core is layers 2..3 with two passes: layers 0, 2, 4 are local and 1, 3, 5 are global, so there
/// are two layers of each kind (a wrong-layer bug cannot hide as "skip") and both kinds sit inside and outside the looped core (a slot-keyed or first-pass-only bug shows from the second pass).
/// The head geometry (128 x 3 per K/V head, 16 relative lanes, 4 taps) is the one the Vulkan kernels are written for, so the same fixture runs on both backends.
/// <para>
/// Every base tensor is held as F32 in <see cref="Tensors"/>; the GGUF is written either all-F32 (the CPU merged-weights oracle: <c>W' = W + (alpha / rank) A B</c> is exact in F32) or with Q8_0
/// projection / expert / embedding tensors (the Vulkan model reads only Q8_0 / NVFP4). Seeds are FNV-1a over the tensor name: nothing depends on <c>HashCode</c>.
/// </para>
/// </summary>
internal sealed unsafe class Inkling2LoraFixture : IDisposable
{
    public const int Hidden = 64, NumHeads = 3, NumKvHeads = 1, HeadDim = 128, RelLen = 16, Taps = 4, Experts = 4, TopK = 2, ExpertFf = 192;
    public const int Vocab = 14, PaddedVocab = 16, NumLayers = 6, Block = 2, LoopStart = 2, LoopEnd = 4, Passes = 2, GateRank = 8, Window = 8, Extent = 16;
    public const int QW = NumHeads * HeadDim, KvW = NumKvHeads * HeadDim;
    public static readonly bool[] Local = [true, false, true, false, true, false];

    private readonly List<string> _files = [];

    /// <summary>Every base tensor: GGUF name to (GGUF dims, F32 data, row-major as stored).</summary>
    public readonly Dictionary<string, (int[] Dims, float[] Data)> Tensors = new();

    /// <summary>The per-expert scales of the two banks (the NVFP4 contract, here on F32 banks): index <c>[layer][expert]</c>; the oracle divides the merged delta by them.</summary>
    public readonly float[][] GateUpScale = new float[NumLayers][], DownScale = new float[NumLayers][];

    public Inkling2LoraFixture(int seed = 7, bool q8Exact = false, bool grid = false, bool nvfp4Experts = false)
    {
        Seed = seed;
        Nvfp4Experts = nvfp4Experts;
        grid |= nvfp4Experts;
        Q8Exact = q8Exact || grid;
        Grid = grid;
        Build();
        if (grid) SnapToGrid();
        else if (q8Exact) RoundTripQ8();
    }

    public int Seed { get; }

    /// <summary>
    /// NVFP4 arm (implies grid mode): the routed-expert banks are written NVFP4 (Inkling-2-Mini's production format) instead of Q8_0. Every bank element is <c>k * 2^-4</c> with
    /// <c>|k| &lt;= 2</c> and every NVFP4 sub-block scale is exactly <c>2^-4</c>; a grid adapter puts one <c>+-1</c> step per element on an expert site (two after a 0.5 expert scale), so
    /// the merged values are integers in <c>[-4, 4]</c> steps, all of them E2M1 codes: NVFP4 stores the merged bank exactly too (<see cref="AssertMergedIsExact"/>).
    /// </summary>
    public bool Nvfp4Experts { get; }

    private const int Nvfp4Exp = 4;

    /// <summary>True when <paramref name="name"/> is stored Q8_0 in the quantized GGUF (the expert banks are NVFP4 in the NVFP4 arm).</summary>
    private bool IsQ8(string name) => QuantizesToQ8(name) && !(Nvfp4Experts && IsExpertBank(name));

    private static bool IsExpertBank(string name) => name.EndsWith("_exps.weight", StringComparison.Ordinal);

    /// <summary>E2M1 code of the integer <paramref name="k"/> in <c>[-4, 4]</c> (0, 1, 2, 3, 4 = codes 0, 2, 4, 5, 6; bit 3 is the sign).</summary>
    private static byte E2M1(int k) => (byte)((k < 0 ? 8 : 0) | Math.Abs(k) switch { 0 => 0, 1 => 2, 2 => 4, 3 => 5, 4 => 6, _ => throw new ArgumentOutOfRangeException(nameof(k), k, "not an exact E2M1 integer") });

    /// <summary>NVFP4 blocks of an all-integer-step tensor (every sub-block scale <c>2^-4</c>, UE4M3 byte 0x18; element order as llama.cpp's <c>block_nvfp4</c>).</summary>
    private static byte[] EncodeNvfp4(float[] data)
    {
        float step = MathF.ScaleB(1f, -Nvfp4Exp);
        var b = new byte[data.Length / 64 * 36];
        for (int blk = 0; blk < data.Length / 64; blk++)
            for (int sb = 0; sb < 4; sb++)
            {
                b[blk * 36 + sb] = (7 - Nvfp4Exp) << 3;
                for (int j = 0; j < 8; j++)
                {
                    int lo = (int)(data[blk * 64 + 16 * sb + j] / step), hi = (int)(data[blk * 64 + 16 * sb + 8 + j] / step);
                    b[blk * 36 + 4 + 8 * sb + j] = (byte)(E2M1(lo) | (E2M1(hi) << 4));
                }
            }
        return b;
    }

    // ───────────────────────────── grid mode: a merged-weights oracle that survives Q8_0 / BF16 storage ─────────────────────────────

    /// <summary>
    /// Grid mode (#2143, the Vulkan merged-weights oracle). The Vulkan model reads only Q8_0 / NVFP4 matrices and BF16 controllers, so merging an adapter into F32 weights and
    /// re-quantizing would add a re-quantization error of the same order as the delta. In grid mode every Q8_0-destined tensor is <c>k * 2^-e</c> per 32-block with an anchor
    /// <c>|k| = 127</c> at the block's first column and <c>|k| &lt;= 50</c> elsewhere, so the Q8_0 block scale is exactly <c>2^-e</c>; the controllers and the router are
    /// <c>k * 2^-e</c> with <c>|k| &lt;= 200</c> (exact in BF16); the per-expert scales are 0.5 or 1. A <see cref="BuildGridAdapter"/> delta is an integer multiple of the same
    /// step, at most <c>nnz * gain</c> steps per element (18 at the default gain 3, 36 after an expert scale of 0.5; the Q8_0 headroom is 77, the controllers' 56), and never touches an anchor column, so <c>W + delta</c> (divided by an expert scale) stays exactly representable: the merged model
    /// stores the merged weights without rounding (<see cref="AssertMergedIsExact"/> proves it), and hook vs merged differ only in accumulation order and activation rounding.
    /// </summary>
    public bool Grid { get; }

    /// <summary>Grid step exponent <c>e</c> (step <c>2^-e</c>) of each snapped tensor.</summary>
    public readonly Dictionary<string, int> GridExp = new();

    /// <summary>
    /// The Q8_0 anchor of row <c>R = j / inDim</c> sits at column <c>i = j % inDim</c> with <c>i % 32 == R % 32</c>: one per 32-block per row, on a column that moves with the row, so no
    /// input column is an anchor for every row (the grid adapter keeps <c>B</c> non-zero on every column and zeroes the delta at the anchors through a rank-parity split instead).
    /// </summary>
    internal static bool IsAnchor(long j, int inDim) => (j % inDim) % 32 == (j / inDim) % 32;

    private static bool IsControllerOrRouter(string name) => name.Contains("_ctrl_", StringComparison.Ordinal) || name.EndsWith("ffn_gate_inp.weight", StringComparison.Ordinal);

    private void SnapToGrid()
    {
        foreach (var name in Tensors.Keys.ToList())
        {
            var (dims, data) = Tensors[name];
            if (Nvfp4Experts && IsExpertBank(name))
            {
                GridExp[name] = Nvfp4Exp;
                var r4 = new Random((int)StableSeed(Seed, name, 98));
                Tensors[name] = (dims, data.Select(_ => r4.Next(-2, 3) * MathF.ScaleB(1f, -Nvfp4Exp)).ToArray());
                continue;
            }
            bool q8 = IsQ8(name), bf = IsControllerOrRouter(name);
            if (!q8 && !bf) continue;
            float max = data.Max(MathF.Abs);
            int kMax = q8 ? 50 : 200;
            int e = (int)Math.Ceiling(-Math.Log2(max / kMax));   // step <= max / kMax: the snapped values use most of the range
            GridExp[name] = e;
            float step = MathF.ScaleB(1f, -e);
            var rng = new Random((int)StableSeed(Seed, name, 99));
            var snapped = new float[data.Length];
            for (int j = 0; j < data.Length; j++)
            {
                if (q8 && IsAnchor(j, dims[0])) { snapped[j] = (rng.Next(2) == 0 ? -127 : 127) * step; continue; }
                int k = Math.Clamp((int)MathF.Round(data[j] / step), -kMax, kMax);
                snapped[j] = k * step;
            }
            Tensors[name] = (dims, snapped);
        }
        for (int il = 0; il < NumLayers; il++)
            for (int e = 0; e < Experts; e++)
            {
                // In place (the .scale tensors share these arrays). The down scale is always the other value, so a gate-up / down scale swap, or a delta placed on the wrong side
                // of the scale, moves every expert.
                GateUpScale[il][e] = (StableSeed(Seed, $"gus{il}.{e}") & 1) == 0 ? 0.5f : 1f;
                DownScale[il][e] = GateUpScale[il][e] == 0.5f ? 1f : 0.5f;
            }
    }

    /// <summary>The tensor (and its grid exponent) a site writes, the expert scale its merged delta is divided by, and whether its input dim has Q8_0 anchor columns.</summary>
    private (string Tensor, int Exp, float Divisor, bool Q8) GridSite(int layer, string proj)
    {
        string tensor; float div = 1f;
        if (Inkling2Lora.TryParseExpertSite(proj, out int e, out string kind))
        {
            tensor = kind == "down_proj" ? $"blk.{layer}.ffn_down_exps.weight" : $"blk.{layer}.ffn_gate_up_exps.weight";
            div = kind == "down_proj" ? DownScale[layer][e] : GateUpScale[layer][e];
        }
        else tensor = TensorOf(layer, proj);
        return (tensor, GridExp[tensor], div, IsQ8(tensor));
    }

    /// <summary>
    /// A grid-mode adapter (<c>alpha == rank</c>, so the scale is 1): each row of A has <paramref name="nnzPerRow"/> entries of <c>+-{1 .. gain} * 2^-pa</c> on ranks drawn from
    /// <c>[minRank, rank)</c>, B is <c>{-1, 0, 1} * 2^-pb</c> with zero anchor columns, and <c>pa + pb</c> is the target tensor's grid exponent. The factors are exact in F16 and
    /// BF16 (so this adapter cannot see factor narrowing: the random-factor tests cover that).
    /// </summary>
    public LoraAdapter BuildGridAdapter(string name, IEnumerable<(int Layer, string Proj)> sites, int rank, int seed = 13, int nnzPerRow = 6, int minRank = 0, int gain = 3, int scaleLog2 = 1)
    {
        if (!Grid) throw new InvalidOperationException("grid adapters need a grid-mode fixture");
        // alpha = rank * 2^scaleLog2 (default 2 * rank): the alpha / rank fold is a real factor 2, so a dropped or inverted fold moves the output; the factor exponents absorb it.
        var adapter = new LoraAdapter(name, rank, MathF.ScaleB(rank, scaleLog2), ["fixture-grid"]);
        foreach (var (layer, proj) in sites)
        {
            var (inDim, outDim) = DimsOf(layer, proj);
            var (tensor, exp, _, q8) = GridSite(layer, proj);
            int nnz = nnzPerRow, g = gain;
            if (Nvfp4Experts && IsExpertBank(tensor)) { nnz = 1; g = 1; }   // one +-1 step per element: the merged bank stays on the E2M1 integers
            int pb = (exp + scaleLog2) / 2, pa = exp + scaleLog2 - pb;
            float av = MathF.ScaleB(1f, -pa), bv = MathF.ScaleB(1f, -pb);
            var rng = new Random((int)StableSeed(seed, proj, layer));
            nint b = LoraAdapter.AllocAligned((long)rank * inDim), a = LoraAdapter.AllocAligned((long)outDim * rank);
            // Q8_0 sites: B[r, i] is non-zero only when r and i have the same parity, and row o of A only uses ranks of the other parity than o (every bank row index has the
            // parity of o: the expert row bases are even), so delta[o, i] = 0 whenever i and o share a parity, which includes every anchor (i = o mod 32), while every column of B is used.
            for (long i = 0; i < (long)rank * inDim; i++)
            {
                long r = i / inDim, col = i % inDim;
                ((float*)b)[i] = q8 && (r & 1) != (col & 1) ? 0f : (rng.Next(3) - 1) * bv;
            }
            new Span<float>((void*)a, outDim * rank).Clear();
            for (int o = 0; o < outDim; o++)
            {
                var allowed = Enumerable.Range(minRank, rank - minRank).Where(r => !q8 || (r & 1) != (o & 1)).ToList();
                foreach (int r in allowed.OrderBy(_ => rng.Next()).Take(Math.Min(nnz, allowed.Count)))
                    ((float*)a)[o * rank + r] = (rng.Next(2) == 0 ? -1 : 1) * rng.Next(1, g + 1) * av;
            }
            adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inDim, outDim));
        }
        return adapter;
    }

    /// <summary>
    /// Grid mode: after <see cref="Merge"/>, every merged tensor must still be stored without rounding by the Vulkan loader: each Q8_0-destined tensor round-trips Q8_0 bit-exactly and
    /// each controller round-trips BF16 bit-exactly. A merged block that outgrew its anchor (a changed block scale) would silently turn the oracle noisy: this throws instead.
    /// </summary>
    public void AssertMergedIsExact()
    {
        foreach (var (name, (_, data)) in Tensors)
        {
            if (Nvfp4Experts && IsExpertBank(name))
            {
                float step = MathF.ScaleB(1f, -Nvfp4Exp);
                for (int i = 0; i < data.Length; i++)
                {
                    float k = data[i] / step;
                    if (k != MathF.Round(k) || Math.Abs(k) > 4) throw new InvalidOperationException($"{name}[{i}] = {k} steps is not an exact NVFP4 E2M1 integer: the grid oracle would be noisy");
                }
            }
            else if (IsQ8(name))
            {
                byte[] q = Quantize.FromFloat32(data, data.Length, QuantizationType.Q8_0);
                var back = new float[data.Length];
                fixed (byte* qp = q) Dequantize.ToFloat32((nint)qp, data.Length, QuantizationType.Q8_0, back);
                for (int i = 0; i < data.Length; i++)
                    if (back[i] != data[i]) throw new InvalidOperationException($"{name}[{i}] = {data[i]} does not round-trip Q8_0 ({back[i]}): the grid oracle would be noisy");
            }
            else if (name.Contains("_ctrl_", StringComparison.Ordinal))
                for (int i = 0; i < data.Length; i++)
                {
                    float r = BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(data[i]) & 0xFFFF0000u);
                    if (r != data[i]) throw new InvalidOperationException($"{name}[{i}] = {data[i]} is not exact in BF16: the grid oracle would be noisy");
                }
        }
    }

    /// <summary>
    /// Every Q8_0-destined tensor holds <c>deq(Q8_0(w))</c>, so the all-F32 GGUF and the Q8_0 GGUF carry bit-identical weights: the CPU model on the F32 GGUF then runs the
    /// Vulkan model's exact weights through F32 GEMMs, without the Q8_0 GEMM's activation quantization (the CPU Q8_0 kernels quantize every input row to Q8_0; the Vulkan
    /// kernels read the activations as stored).
    /// </summary>
    public bool Q8Exact { get; }

    private void RoundTripQ8()
    {
        foreach (var name in Tensors.Keys.ToList())
        {
            if (!IsQ8(name)) continue;
            var (dims, data) = Tensors[name];
            byte[] q = Quantize.FromFloat32(data, data.Length, QuantizationType.Q8_0);
            var back = new float[data.Length];
            fixed (byte* qp = q) Dequantize.ToFloat32((nint)qp, data.Length, QuantizationType.Q8_0, back);
            Tensors[name] = (dims, back);
        }
    }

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
        var c = new Inkling2LoraFixture(Seed, Q8Exact, Grid, Nvfp4Experts);   // same seed and options: identical weights, no shared arrays
        return c;
    }

    // ───────────────────────────── GGUF ─────────────────────────────

    private static bool QuantizesToQ8(string name) =>
        name.EndsWith("attn_q.weight") || name.EndsWith("attn_k.weight") || name.EndsWith("attn_v.weight") || name.EndsWith("attn_output.weight") || name.EndsWith("attn_gate.weight") || name.EndsWith("attn_sink_proj.weight")
        || name.EndsWith("attn_rel.weight") || name.EndsWith("_exps.weight") || name.EndsWith("conv_proj.weight")
        || name == "token_embd.weight" || name == "output.weight";

    /// <summary>The GGUF bytes. <paramref name="q8"/>: projections, expert banks, embedding and LM head as Q8_0 (what the Vulkan model reads); otherwise everything is F32.</summary>
    /// <summary>Model-site suites (#2334): the vocabulary of replacement <c>token_embd</c> / <c>output</c> tensors patched into <see cref="Tensors"/> by the caller (written as both the padded and the unpadded vocabulary).</summary>
    public int? VocabOverride { get; set; }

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
        w.AddUInt32($"{a}.vocab_size", (uint)(VocabOverride ?? PaddedVocab)); w.AddUInt32($"{a}.vocab_size_unpadded", (uint)(VocabOverride ?? Vocab));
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
            if (q8 && Nvfp4Experts && IsExpertBank(name))
                w.AddTensor(name, dims, (uint)QuantizationType.NVFP4, EncodeNvfp4(data));
            else if (q8 && IsQ8(name))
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
