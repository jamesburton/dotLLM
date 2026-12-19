using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>Storage of the routed-expert banks of an <see cref="Inkling2CudaFixture"/> GGUF.</summary>
public enum Inkling2ExpertFormat
{
    /// <summary>Q8_0 banks (expert width 96).</summary>
    Q8_0,
    /// <summary>NVFP4 banks with random but valid UE4M3 scales (expert width 128: the down bank's K must be a multiple of 64).</summary>
    Nvfp4,
}

/// <summary>
/// Synthetic Inkling 2 (<c>inkling2_loop</c>) GGUF for the CUDA tests (#2165). The geometry is that of the shared LoRA fixture (<c>Inkling2LoraFixture</c>: hidden 64, 3 query heads x 128 against 1 K/V head,
/// 16 relative lanes, 4 conv taps, 4 experts top-2, controller rank 8, vocabulary 14, six layers in blocks of two, the loop core is layers 2..3 with two passes, layers 0/2/4 local and 1/3/5 global, sliding
/// window 8, relative extent 16) with the expert width a parameter so the SAME model can carry NVFP4 expert banks (the down bank's K = the expert width must be a multiple of 64: 128) as well as Q8_0 ones (96).
/// <para>
/// Three files are written from one set of weights: the CUDA file (Q8_0 projections / embedding / head, Q8_0 or NVFP4 banks) and the ORACLE file, in which every quantized tensor is replaced by its own
/// dequantized F32 values. The CPU model on the oracle file therefore runs the exact same weights as the CUDA model reads in place, with F32 x F32 products (no activation quantization), so the only differences left
/// to the comparison are the CUDA model's F16 activations and accumulation order. A LoRA adapter is merged into the oracle weights (<see cref="Merge"/>) for the merged-weights check.
/// </para>
/// </summary>
internal sealed unsafe class Inkling2CudaFixture : IDisposable
{
    public const int Hidden = 64, NumHeads = 3, NumKvHeads = 1, HeadDim = 128, RelLen = 16, Taps = 4, Experts = 4, TopK = 2;
    public const int Vocab = 14, PaddedVocab = 16, NumLayers = 6, Block = 2, LoopStart = 2, LoopEnd = 4, Passes = 2, GateRank = 8, Window = 8, Extent = 16;
    public const int QW = NumHeads * HeadDim, KvW = NumKvHeads * HeadDim;
    /// <summary>Log-scale floor: 2 (the real model's is 8192), so tau = 1 + 0.1 ln((pos + 1) / 2) differs from 1 from position 2 and the log-scale mutant is observable at fixture lengths.</summary>
    public const int LogFloor = 2;
    public static readonly bool[] Local = [true, false, true, false, true, false];

    private readonly List<string> _files = [];

    /// <summary>Every base tensor in F32 (the values the quantized files round to are in <see cref="Effective"/>).</summary>
    public readonly Dictionary<string, (int[] Dims, float[] Data)> Tensors = new();

    /// <summary>The weights the CUDA file actually encodes: Q8_0 round trips, dequantized NVFP4 banks; everything else as in <see cref="Tensors"/>. The oracle file and <see cref="Merge"/> use these.</summary>
    public readonly Dictionary<string, (int[] Dims, float[] Data)> Effective = new();

    private readonly Dictionary<string, byte[]> _nvfp4 = new();
    public readonly float[][] GateUpScale = new float[NumLayers][], DownScale = new float[NumLayers][];

    private readonly float _logAlpha;

    /// <param name="logAlpha">The global layers' log-scale alpha (0.1 for every suite; the NoLogScale mutant test raises it so the factor's absence is observable).</param>
    public Inkling2CudaFixture(Inkling2ExpertFormat experts = Inkling2ExpertFormat.Q8_0, int seed = 7, float logAlpha = 0.1f)
    {
        _logAlpha = logAlpha;
        Format = experts;
        ExpertFf = experts == Inkling2ExpertFormat.Nvfp4 ? 128 : 96;
        Seed = seed;
        Build();
        Settle();
    }

    public Inkling2ExpertFormat Format { get; }
    public int ExpertFf { get; }
    public int Seed { get; }

    // ───────────────────────────── site table ─────────────────────────────

    /// <summary>The adaptable sites of <paramref name="layer"/> with their base projection's (input, output) dims.</summary>
    public IEnumerable<(string Proj, int In, int Out)> SitesOf(int layer)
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

    public IEnumerable<(int Layer, string Proj)> AllSites(bool withExperts = true)
    {
        for (int l = 0; l < NumLayers; l++)
            foreach (var s in SitesOf(l))
                if (withExperts || !s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal)) yield return (l, s.Proj);
    }

    public (int In, int Out) DimsOf(int layer, string proj)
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

    private float[] Random(string name, int count, float amplitude, float offset = 0f)
    {
        var rng = new Random((int)Inkling2LoraFixture.StableSeed(Seed, name));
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

    private static bool IsBank(string name) => name.EndsWith("_exps.weight", StringComparison.Ordinal);

    private static bool QuantizesToQ8(string name) =>
        name.EndsWith("attn_q.weight") || name.EndsWith("attn_k.weight") || name.EndsWith("attn_v.weight") || name.EndsWith("attn_output.weight") || name.EndsWith("attn_gate.weight") || name.EndsWith("attn_sink_proj.weight")
        || name.EndsWith("attn_rel.weight") || name.EndsWith("conv_proj.weight") || name == "token_embd.weight" || name == "output.weight";

    /// <summary>Random NVFP4 blocks with UE4M3 scale bytes in 0x0C..0x15 (0.0078 .. 0.027 after halving: weights of the size the Q8_0 arm has).</summary>
    private static byte[] RandomNvfp4(Random rng, int elements)
    {
        byte[] b = new byte[elements / 64 * 36];
        rng.NextBytes(b);
        for (int blk = 0; blk < b.Length; blk += 36)
            for (int s = 0; s < 4; s++) b[blk + s] = (byte)rng.Next(0x0C, 0x16);
        return b;
    }

    /// <summary>Fills <see cref="Effective"/>: the values each tensor holds after the CUDA file's quantization.</summary>
    private void Settle()
    {
        foreach (var (name, (dims, data)) in Tensors)
        {
            if (IsBank(name) && Format == Inkling2ExpertFormat.Nvfp4)
            {
                var rng = new Random((int)Inkling2LoraFixture.StableSeed(Seed, name, 99));
                byte[] bytes = RandomNvfp4(rng, data.Length);
                _nvfp4[name] = bytes;
                var eff = new float[data.Length];
                fixed (byte* p = bytes) Dequantize.ToFloat32((nint)p, data.Length, QuantizationType.NVFP4, eff);
                Effective[name] = (dims, eff);
            }
            else if (IsBank(name) || QuantizesToQ8(name))
            {
                byte[] q = Quantize.FromFloat32(data, data.Length, QuantizationType.Q8_0);
                var eff = new float[data.Length];
                fixed (byte* p = q) Dequantize.ToFloat32((nint)p, data.Length, QuantizationType.Q8_0, eff);
                Effective[name] = (dims, eff);
            }
            else Effective[name] = (dims, (float[])data.Clone());
        }
    }

    // ───────────────────────────── adapters and the merged-weights oracle ─────────────────────────────
    /// <summary>
    /// Like <see cref="BuildAdapter"/> but every site carries its OWN rank and scale (<paramref name="pick"/>: site to (rank, scale)); the adapter-wide rank is the largest and its alpha is arbitrary (a site
    /// scale overrides it), so a host that applies the adapter-wide scale or rank to a site is visibly wrong.
    /// </summary>
    public LoraAdapter BuildPerSiteAdapter(string name, IEnumerable<(int Layer, string Proj)> sites, Func<int, string, (int Rank, float Scale)> pick, float alpha = 3f, int seed = 11, float amplitude = 0.15f)
    {
        var list = sites.ToList();
        int maxRank = list.Max(s => pick(s.Layer, s.Proj).Rank);
        var adapter = new LoraAdapter(name, maxRank, alpha, ["fixture"]);
        foreach (var (layer, proj) in list)
        {
            var (rank, siteScale) = pick(layer, proj);
            var (inDim, outDim) = DimsOf(layer, proj);
            var rng = new Random((int)Inkling2LoraFixture.StableSeed(seed, proj, layer));
            nint b = LoraAdapter.AllocAligned((long)rank * inDim), a = LoraAdapter.AllocAligned((long)outDim * rank);
            for (long i = 0; i < (long)rank * inDim; i++) ((float*)b)[i] = ((float)rng.NextDouble() * 2f - 1f) * amplitude;
            for (long i = 0; i < (long)outDim * rank; i++) ((float*)a)[i] = ((float)rng.NextDouble() * 2f - 1f) * amplitude;
            adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inDim, outDim, SiteRank: rank, SiteScale: siteScale));
        }
        return adapter;
    }


    /// <summary>An adapter over <paramref name="sites"/> with distinct random factors per (layer, site): B = [rank, in], A = [out, rank]; the seed mixes the layer and the site name.</summary>
    public LoraAdapter BuildAdapter(string name, IEnumerable<(int Layer, string Proj)> sites, int rank, float alpha, int seed = 11, float amplitude = 0.15f)
    {
        var adapter = new LoraAdapter(name, rank, alpha, ["fixture"]);
        foreach (var (layer, proj) in sites)
        {
            var (inDim, outDim) = DimsOf(layer, proj);
            var rng = new Random((int)Inkling2LoraFixture.StableSeed(seed, proj, layer));
            nint b = LoraAdapter.AllocAligned((long)rank * inDim), a = LoraAdapter.AllocAligned((long)outDim * rank);
            for (long i = 0; i < (long)rank * inDim; i++) ((float*)b)[i] = ((float)rng.NextDouble() * 2f - 1f) * amplitude;
            for (long i = 0; i < (long)outDim * rank; i++) ((float*)a)[i] = ((float)rng.NextDouble() * 2f - 1f) * amplitude;
            adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inDim, outDim));
        }
        return adapter;
    }

    /// <summary>
    /// Merges <paramref name="adapter"/> into the EFFECTIVE weights in place (so a subsequent <see cref="BuildOracleGguf"/> carries them): <c>W[o, i] += (alpha / rank) sum_r A[o, r] B[r, i]</c>. An expert site's
    /// delta is divided by that expert's per-expert scale, because the model multiplies the base matmul output by it and adds the (unscaled) delta after: <c>s (W x) + d == s ((W + d / s) x)</c>.
    /// </summary>
    public void Merge(ILoraAdapter adapter)
    {
        foreach (var (layer, proj, _, w) in adapter.EnumerateWeights()!)
        {
            float scale = adapter.ScaleFor(in w);   // per-site rank and scale (#2172 / #2207)
            int rank = adapter.RankFor(in w);
            float* A = (float*)w.AHandle, B = (float*)w.BHandle;
            string tensor; long rowBase = 0; int rowsPerExpert; float divisor = 1f;
            if (Inkling2Lora.TryParseExpertSite(proj, out int e, out string kind))
            {
                if (kind == "down_proj") { tensor = $"blk.{layer}.ffn_down_exps.weight"; rowsPerExpert = Hidden; divisor = DownScale[layer][e]; rowBase = (long)e * rowsPerExpert; }
                else { tensor = $"blk.{layer}.ffn_gate_up_exps.weight"; rowsPerExpert = 2 * ExpertFf; divisor = GateUpScale[layer][e]; rowBase = (long)e * rowsPerExpert + (kind == "gate_proj" ? 0 : ExpertFf); }
            }
            else tensor = TensorOf(layer, proj);
            float[] W = Effective[tensor].Data;
            for (int o = 0; o < w.OutputDim; o++)
                for (int i = 0; i < w.InputDim; i++)
                {
                    double d = 0;
                    for (int r = 0; r < rank; r++) d += (double)A[o * rank + r] * B[r * w.InputDim + i];
                    W[(rowBase + o) * w.InputDim + i] += (float)(scale * d / divisor);
                }
        }
    }

    // ───────────────────────────── GGUF ─────────────────────────────

    private GgufWriter Header(bool oracle)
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
        w.AddUInt32($"{a}.expert_count", Experts); w.AddUInt32($"{a}.expert_used_count", TopK); w.AddUInt32($"{a}.expert_feed_forward_length", (uint)ExpertFf);
        w.AddUInt32($"{a}.attention.sliding_window", Window);
        w.AddBoolArray($"{a}.attention.sliding_window_pattern", Local);
        w.AddUInt32($"{a}.shortconv.l_cache", Taps); w.AddFloat32($"{a}.expert_weights_scale", 8f);
        w.AddFloat32($"{a}.activation.situ_beta", 4f); w.AddFloat32($"{a}.activation.situ_linear_beta", 25f);
        w.AddUInt32($"{a}.attn_res.block_size", Block); w.AddFloat32($"{a}.final_logit_softcapping", 30f);
        w.AddUInt32($"{a}.attention.relative_length", RelLen); w.AddUInt32($"{a}.attention.relative_extent", Extent);
        w.AddFloat32($"{a}.attention.qk_clip", 22.6f); w.AddFloat32($"{a}.attention.relative_clip", 8f);
        w.AddUInt32($"{a}.attention.log_scale_floor", (uint)LogFloor); w.AddFloat32($"{a}.attention.log_scale_alpha", _logAlpha);
        w.AddUInt32($"{a}.context_length", 64);
        w.AddUInt32($"{a}.loop.start", LoopStart); w.AddUInt32($"{a}.loop.end", LoopEnd); w.AddUInt32($"{a}.loop.count", Passes); w.AddUInt32($"{a}.loop.gate_rank", GateRank);
        w.AddBool($"{a}.loop.varying", false);
        _ = oracle;
        return w;
    }

    /// <summary>The CUDA file: Q8_0 projections / embedding / head, Q8_0 or NVFP4 expert banks, F32 vectors (and the F32 loop controllers, which the CUDA model narrows to BF16 at load).</summary>
    public byte[] BuildCudaGguf()
    {
        var w = Header(false);
        foreach (var (name, (dims, data)) in Tensors)
        {
            if (IsBank(name) && Format == Inkling2ExpertFormat.Nvfp4) w.AddTensor(name, dims, (uint)QuantizationType.NVFP4, _nvfp4[name]);
            else if (IsBank(name) || QuantizesToQ8(name)) w.AddTensor(name, dims, (uint)QuantizationType.Q8_0, Quantize.FromFloat32(data, data.Length, QuantizationType.Q8_0));
            else w.AddTensor(name, dims, (uint)QuantizationType.F32, MemoryMarshal.AsBytes(data.AsSpan()).ToArray());
        }
        return w.Build();
    }

    /// <summary>The oracle file: every tensor F32, holding the EFFECTIVE (post-quantization, post-<see cref="Merge"/>) values.</summary>
    public byte[] BuildOracleGguf()
    {
        var w = Header(true);
        foreach (var (name, (dims, data)) in Effective)
            w.AddTensor(name, dims, (uint)QuantizationType.F32, MemoryMarshal.AsBytes(data.AsSpan()).ToArray());
        return w.Build();
    }

    private string Write(byte[] bytes, string tag)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-ink2cuda-{tag}-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, bytes);
        _files.Add(path);
        return path;
    }

    public string WriteCudaGguf() => Write(BuildCudaGguf(), "cuda");

    public string WriteOracleGguf() => Write(BuildOracleGguf(), "oracle");

    public void Dispose()
    {
        foreach (string f in _files) { try { File.Delete(f); } catch (IOException) { } catch (UnauthorizedAccessException) { } }
        _files.Clear();
    }
}
