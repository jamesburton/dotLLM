using DotLLM.Core.Lora;
using DotLLM.Core.Vision;
using DotLLM.Models.Gguf;

namespace DotLLM.Tests.Unit.Vision;

/// <summary>
/// Synthetic mmproj GGUFs of the two vision towers (issue #2170): the real geometry constants (Qwen3-VL hidden 1152 / head 72, Inkling 2 hidden 1024 / head 64,
/// patch 16 / 20, 2x2 merge) with few blocks and small MLP / projector widths, ALL weights F32 and random (so every linear carries signal and an adapter delta
/// can be merged into the weights exactly). Holds the weights as arrays so the same tower can be written with an adapter merged in (the merged-weights oracle).
/// </summary>
public sealed class SyntheticVisionTower
{
    public enum Kind { Qwen, Inkling }

    internal readonly Kind Tower;
    internal readonly int Blocks, Hidden, Ff, Mid, ProjDim, Heads, PatchLen;
    private readonly List<(string Name, int[] Dims, float[] Data)> _tensors = [];
    private readonly HashSet<string> _mats = [];   // the linear weights (blocks, projector): the tensors a quantized file stores as Q8_0 / F16

    internal static SyntheticVisionTower Qwen(int seed, int blocks = 2, int ff = 64, int mid = 96, int projDim = 256) => new(Kind.Qwen, seed, blocks, ff, mid, projDim);
    internal static SyntheticVisionTower Inkling(int seed, int blocks = 2, int ff = 64, int mid = 96, int projDim = 256) => new(Kind.Inkling, seed, blocks, ff, mid, projDim);

    private SyntheticVisionTower(Kind kind, int seed, int blocks, int ff, int mid, int projDim)
    {
        Tower = kind; Blocks = blocks; Ff = ff; Mid = mid; ProjDim = projDim;
        Hidden = kind == Kind.Qwen ? 1152 : 1024;
        Heads = 16;
        int p = kind == Kind.Qwen ? 16 : 20;
        PatchLen = 3 * p * p;
        var rng = new Random(seed);
        float[] Rand(long n, float std) { var v = new float[n]; for (long i = 0; i < n; i++) v[i] = (float)(Gauss(rng) * std); return v; }
        float[] Gamma(int n) { var v = new float[n]; for (int i = 0; i < n; i++) v[i] = 1f + (float)(Gauss(rng) * 0.05); return v; }
        void Add(string n, int[] dims, float[] d) => _tensors.Add((n, dims, d));
        void Mat(string n, int inDim, int outDim, float std) { Add(n, [inDim, outDim], Rand((long)inDim * outDim, std)); _mats.Add(n); }
        void Vec(string n, int len, float std = 0.02f) => Add(n, [len], Rand(len, std));

        int E = Hidden;
        if (kind == Kind.Qwen)
        {
            Add("v.patch_embd.weight", [16, 16, 3, E], Rand((long)E * PatchLen, 0.04f));
            Add("v.patch_embd.weight.1", [16, 16, 3, E], Rand((long)E * PatchLen, 0.04f));
            Vec("v.patch_embd.bias", E);
            Add("v.position_embd.weight", [E, 48 * 48], Rand((long)E * 48 * 48, 0.05f));
            Add("v.post_ln.weight", [E], Gamma(E)); Vec("v.post_ln.bias", E);
        }
        else
        {
            Add("v.patch_embd.weight", [20, 20, 3, E], Rand((long)E * PatchLen, 0.04f));
            Vec("v.class_embd", E, 0.05f);
            Add("v.class_position_embd.weight", [E], Rand(E, 0.05f));
            Add("v.position_embd.weight", [E, 32 * 32], Rand((long)E * 32 * 32, 0.05f));
            Add("v.pre_ln.weight", [E], Gamma(E)); Vec("v.pre_ln.bias", E);
        }
        for (int il = 0; il < blocks; il++)
        {
            string B(string s) => $"v.blk.{il}.{s}";
            Add(B("ln1.weight"), [E], Gamma(E)); Vec(B("ln1.bias"), E);
            Add(B("ln2.weight"), [E], Gamma(E)); Vec(B("ln2.bias"), E);
            if (kind == Kind.Qwen)
            {
                Mat(B("attn_qkv.weight"), E, 3 * E, 0.03f); Vec(B("attn_qkv.bias"), 3 * E);
            }
            else
            {
                Add(B("ls1.weight"), [E], Rand(E, 0.3f).Select(x => 0.5f + Math.Abs(x)).ToArray());
                Add(B("ls2.weight"), [E], Rand(E, 0.3f).Select(x => 0.5f + Math.Abs(x)).ToArray());
                foreach (string s in new[] { "attn_q", "attn_k", "attn_v" }) { Mat(B(s + ".weight"), E, E, 0.03f); Vec(B(s + ".bias"), E); }
            }
            Mat(B("attn_out.weight"), E, E, 0.03f); Vec(B("attn_out.bias"), E);
            Mat(B("ffn_up.weight"), E, ff, 0.03f); Vec(B("ffn_up.bias"), ff);
            Mat(B("ffn_down.weight"), ff, E, 0.05f); Vec(B("ffn_down.bias"), E);
        }
        if (kind == Kind.Qwen)
        {
            Mat("mm.0.weight", 4 * E, mid, 0.02f); Vec("mm.0.bias", mid);
            Mat("mm.2.weight", mid, projDim, 0.05f); Vec("mm.2.bias", projDim);
        }
        else
        {
            Mat("mm.1.weight", 4 * E, mid, 0.02f);
            Mat("mm.2.weight", mid, projDim, 0.05f);
        }
    }

    private static double Gauss(Random r) => Math.Sqrt(-2 * Math.Log(1 - r.NextDouble())) * Math.Cos(2 * Math.PI * r.NextDouble());

    private SyntheticVisionTower(SyntheticVisionTower o)
    {
        Tower = o.Tower; Blocks = o.Blocks; Hidden = o.Hidden; Ff = o.Ff; Mid = o.Mid; ProjDim = o.ProjDim; Heads = o.Heads; PatchLen = o.PatchLen;
        foreach (var (n, d, a) in o._tensors) _tensors.Add((n, d, (float[])a.Clone()));
        foreach (var m in o._mats) _mats.Add(m);
    }

    /// <summary>The GGUF tensor name a vision LoRA site adapts.</summary>
    internal static string TensorOf(int index, string site)
        => VisionLoraSites.IsBlockSite(site) ? $"v.blk.{index}.{site}.weight" : site == VisionLoraSites.PatchEmbd ? "v.patch_embd.weight" : site == VisionLoraSites.PatchEmbd1 ? "v.patch_embd.weight.1" : site + ".weight";

    internal float[] Weight(string tensor) => _tensors.First(t => t.Name == tensor).Data;

    /// <summary>(in, out) of every adaptable linear of this tower, in the contract's site names.</summary>
    internal IEnumerable<(int Index, string Site, int In, int Out)> Sites()
    {
        int E = Hidden;
        yield return (0, VisionLoraSites.PatchEmbd, PatchLen, E);
        if (Tower == Kind.Qwen) yield return (0, VisionLoraSites.PatchEmbd1, PatchLen, E);
        for (int il = 0; il < Blocks; il++)
        {
            if (Tower == Kind.Qwen) yield return (il, VisionLoraSites.AttnQkv, E, 3 * E);
            else
            {
                yield return (il, VisionLoraSites.AttnQ, E, E); yield return (il, VisionLoraSites.AttnK, E, E); yield return (il, VisionLoraSites.AttnV, E, E);
            }
            yield return (il, VisionLoraSites.AttnOut, E, E);
            yield return (il, VisionLoraSites.FfnUp, E, Ff);
            yield return (il, VisionLoraSites.FfnDown, Ff, E);
        }
        if (Tower == Kind.Qwen) { yield return (0, VisionLoraSites.Mm0, 4 * E, Mid); yield return (0, VisionLoraSites.Mm2, Mid, ProjDim); }
        else { yield return (0, VisionLoraSites.Mm1, 4 * E, Mid); yield return (0, VisionLoraSites.Mm2, Mid, ProjDim); }
    }

    /// <summary>A copy with <paramref name="adapter"/>'s vision factors merged into the F32 weights: <c>W' = W + (alpha / rank) A B</c> (the merged-weights oracle).</summary>
    internal unsafe SyntheticVisionTower MergedWith(ILoraAdapter adapter)
    {
        var copy = new SyntheticVisionTower(this);
        foreach (var (index, site, w) in adapter.EnumerateVisionWeights())
        {
            // per-site rank and scale (#2172): the oracle reads them the way a host must, never the adapter-wide pair
            float scale = adapter.ScaleFor(in w);
            int r = adapter.RankFor(in w);
            var dst = copy.Weight(TensorOf(index, site));
            for (int o = 0; o < w.OutputDim; o++)
                for (int k = 0; k < r; k++)
                {
                    float a = Read(w.AHandle, w.ResolvedAWeightDType, (long)o * r + k) * scale;
                    long row = (long)o * w.InputDim;
                    for (int i = 0; i < w.InputDim; i++) dst[row + i] += a * Read(w.BHandle, w.WeightDType, (long)k * w.InputDim + i);
                }
        }
        return copy;
    }

    private static unsafe float Read(nint p, LoraWeightDType dt, long i) => dt switch
    {
        LoraWeightDType.F16 => (float)((Half*)p)[i],
        LoraWeightDType.BF16 => BitConverter.UInt32BitsToSingle((uint)((ushort*)p)[i] << 16),
        _ => ((float*)p)[i],
    };

    /// <summary>Storage of the linear weights in the written file (everything else stays F32): the Vulkan towers read Q8_0 / F16 matrices in place (Inkling 2: Q8_0 only).</summary>
    public enum MatFormat { F32, F16, Q8_0 }

    /// <summary>Writes the mmproj GGUF to a unique temp file and returns its path (the caller deletes it).</summary>
    internal unsafe string Write(MatFormat fmt = MatFormat.F32)
    {
        var w = new GgufWriter();
        w.AddString("general.architecture", "clip");
        if (Tower == Kind.Qwen)
        {
            w.AddString("clip.projector_type", "qwen3vl_merger");
            w.AddUInt32("clip.vision.patch_size", 16);
            w.AddBoolArray("clip.vision.is_deepstack_layers", new bool[Blocks]);
        }
        else
        {
            w.AddString("clip.vision.projector_type", "inkling2v");
            w.AddUInt32("clip.vision.patch_size", 20);
        }
        w.AddUInt32("clip.vision.spatial_merge_size", 2);
        w.AddUInt32("clip.vision.block_count", (uint)Blocks);
        w.AddUInt32("clip.vision.embedding_length", (uint)Hidden);
        w.AddUInt32("clip.vision.attention.head_count", (uint)Heads);
        w.AddUInt32("clip.vision.feed_forward_length", (uint)Ff);
        w.AddUInt32("clip.vision.projection_dim", (uint)ProjDim);
        w.AddFloat32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
        foreach (var (name, dims, data) in _tensors)
        {
            if (fmt != MatFormat.F32 && _mats.Contains(name))
            {
                int inDim = dims[0], outDim = dims[1];
                byte[] q;
                if (fmt == MatFormat.F16)
                {
                    q = new byte[data.Length * 2];
                    for (long i = 0; i < data.Length; i++) BitConverter.TryWriteBytes(q.AsSpan((int)(i * 2), 2), (Half)data[i]);
                    w.AddTensor(name, dims, 1, q);
                }
                else
                {
                    q = new byte[(long)outDim * (inDim / 32) * 34];
                    fixed (float* src = data) fixed (byte* dst = q) DotLLM.Cpu.Kernels.LoraDelta.Quantize_F32_To_Q8_0(src, dst, outDim, inDim);
                    w.AddTensor(name, dims, 8, q);
                }
                continue;
            }
            var bytes = new byte[data.Length * 4];
            Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
            w.AddTensor(name, dims, 0, bytes);
        }
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-vl-{Tower}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, w.Build());
        return path;
    }

    /// <summary>A non-degenerate test image: smooth gradients plus structure, every channel different.</summary>
    internal static DecodedImage Image(int w, int h, int seed = 5)
    {
        var rgb = new byte[w * h * 3];
        var rng = new Random(seed);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                int o = (y * w + x) * 3;
                rgb[o] = (byte)(x * 255 / Math.Max(1, w - 1));
                rgb[o + 1] = (byte)(y * 255 / Math.Max(1, h - 1));
                rgb[o + 2] = (byte)(((x / 8 + y / 8) % 2) * 160 + rng.Next(0, 90));
            }
        return new DecodedImage(w, h, rgb);
    }

    /// <summary>
    /// A random adapter over <paramref name="sites"/> (filter of <see cref="Sites"/>); F16 factors like the loaders store. <paramref name="strength"/> scales the
    /// delta relative to the base linear's typical output (std ~ weight std * sqrt(in)).
    /// </summary>
    internal unsafe LoraAdapter Adapter(int seed, int rank, float strength, Func<(int Index, string Site), bool>? filter = null, LoraWeightDType dtype = LoraWeightDType.F16, float? alpha = null)
    {
        var rng = new Random(seed);
        var sites = Sites().Where(s => filter?.Invoke((s.Index, s.Site)) ?? true).ToArray();
        var ad = new LoraAdapter("vl-" + seed, rank, alpha ?? rank, sites.Select(s => s.Site).Distinct().ToArray());
        foreach (var (index, site, inDim, outDim) in sites)
        {
            int esz = dtype == LoraWeightDType.F32 ? 4 : 2;
            nint bH = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)((long)rank * inDim * esz), 64);
            nint aH = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)((long)outDim * rank * esz), 64);
            // B ~ N(0, 1/in) so (xB) is O(|x|/sqrt(in)); A ~ strength-scaled so the delta is a fixed fraction of a typical base output.
            for (long i = 0; i < (long)rank * inDim; i++) Store(bH, dtype, i, (float)(Gauss(rng) / Math.Sqrt(inDim)));
            for (long i = 0; i < (long)outDim * rank; i++) Store(aH, dtype, i, (float)(Gauss(rng) * strength));
            ad.AddVisionWeights(index, site, new LoraLayerWeights(aH, bH, inDim, outDim, dtype));
        }
        return ad;
    }

    /// <summary>
    /// An adapter whose sites carry their OWN rank and scale (#2172): <paramref name="perSite"/> returns (rank, scale) for a site, scale null = the adapter-wide <c>alpha / rank</c>.
    /// The adapter-level rank is the maximum site rank, as the loaders produce it; <c>Alpha</c> is <paramref name="alpha"/> over that rank.
    /// </summary>
    internal unsafe LoraAdapter AdapterPerSite(int seed, float strength, Func<(int Index, string Site), (int Rank, float? Scale)> perSite, float alpha = 8f)
    {
        var rng = new Random(seed);
        var sites = Sites().ToArray();
        int maxRank = sites.Max(s => perSite((s.Index, s.Site)).Rank);
        var ad = new LoraAdapter("vl-ps-" + seed, maxRank, alpha, sites.Select(s => s.Site).Distinct().ToArray());
        foreach (var (index, site, inDim, outDim) in sites)
        {
            var (rank, scale) = perSite((index, site));
            nint bH = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)((long)rank * inDim * 2), 64);
            nint aH = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)((long)outDim * rank * 2), 64);
            for (long i = 0; i < (long)rank * inDim; i++) Store(bH, LoraWeightDType.F16, i, (float)(Gauss(rng) / Math.Sqrt(inDim)));
            for (long i = 0; i < (long)outDim * rank; i++) Store(aH, LoraWeightDType.F16, i, (float)(Gauss(rng) * strength));
            bool uniform = rank == maxRank && scale is null;
            ad.AddVisionWeights(index, site, new LoraLayerWeights(aH, bH, inDim, outDim, LoraWeightDType.F16,
                SiteRank: rank == maxRank ? 0 : rank, SiteScale: scale ?? (rank == maxRank ? float.NaN : alpha / rank)));
        }
        return ad;
    }

    private static unsafe void Store(nint p, LoraWeightDType dt, long i, float v)
    {
        if (dt == LoraWeightDType.F32) ((float*)p)[i] = v; else ((Half*)p)[i] = (Half)v;
    }
}
