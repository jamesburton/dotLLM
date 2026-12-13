using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Shared fixture of the Mamba-3 runtime-LoRA suites (CPU <c>Mamba3LoraTests</c>, Vulkan, CUDA; #2164): two layers, SISO (hidden 7, 3 heads x 5, N 8: in_proj 57 x 7, out_proj 7 x 15) and MIMO
/// (hidden 6, 2 heads x 6, N 8, rank 3: in_proj 80 x 6, out_proj 6 x 12), every dimension non-square and pairwise distinct, small cosine-ramp weights written as a real safetensors file, a seeded
/// adapter builder and a merged-weights oracle (<c>W' = W + (alpha / rank) A B</c>) that never goes through any hook code.
/// </summary>
internal static unsafe class Mamba3LoraFixture
{
    public const int Vocab = 16, Layers = 2, Rank = 5;
    public const float Alpha = 7f;
    public static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4];

    /// <summary>
    /// The GPU suites' adapter recipe (<c>gpuAmp: true</c>): per-kind factor amplitudes, an <c>alpha</c> that puts <c>alpha / rank</c> far from 1 (so a dropped scale is a large
    /// error), and a seed. Chosen on the CPU by <c>Mamba3LoraDeltaReferenceTests.GpuSuiteAdapters_MeetEveryGpuPrecondition_WithMargin</c>, which runs EXACTLY the cases the CUDA and
    /// Vulkan suites run (<see cref="GpuCases"/>, last-token logits, the same builder) and requires every effect and every mutant deviation to clear its GPU threshold 3x.
    /// Scale <c>alpha / rank</c> = 0.25 (a power of two: the Vulkan scale fold into F16 <c>B</c> is exact; a dropped scale is a 4x delta). Measured minimum over SISO and MIMO:
    /// single-site / group effect 0.162 (3.2x the 0.05 precondition), mutant deviation 0.37 (7.7x the largest requirement). Seed 2 was the only one of seeds 1-26 at these
    /// amplitudes with every case above 3x (seed 11, the former default, gave the SISO in_proj group 0.08).
    /// </summary>
    public const float GpuInAmp = 3.5f, GpuOutAmp = 19f, GpuAlpha = 1.25f;

    /// <summary>See <see cref="GpuInAmp"/>.</summary>
    public const int GpuSeed = 2;

    /// <summary>Smallest logit effect (any single site or site group) the GPU suites accept as a precondition.</summary>
    public const float GpuMinSiteEffect = 0.05f;

    /// <summary>Every adapter site set the GPU suites build: each site alone, then the in_proj group, the out_proj group and all sites (CUDA <c>EverySiteAlone_AndEveryGroup</c>,
    /// Vulkan <c>F32Factors_..._EverySiteAlone_AndEveryGroup</c>; the skip mutants' preconditions use the groups).</summary>
    public static IEnumerable<(string Name, (int Layer, string Proj)[] Sites)> GpuCases()
    {
        foreach (var x in AllSites()) yield return ($"L{x.Item1} {x.Item2}", new[] { x });
        foreach (string g in new[] { "in_proj", "out_proj", "*" }) yield return ($"group {g}", AllSites().Where(x => g == "*" || x.Item2 == g).ToArray());
    }

    public sealed record Shape(bool Mimo, int Hidden, int Heads, int HeadDim, int State, int MimoRank)
    {
        public int DInner => Heads * HeadDim;
        public int Angles => State / 2 / 2;                                   // int(state * 0.5) / 2
        public int Bc => State * (Mimo ? MimoRank : 1);
        public int InProj => 2 * DInner + 2 * Bc + 3 * Heads + Angles;
    }

    public static readonly Shape Siso = new(false, 7, 3, 5, 8, 1);
    public static readonly Shape Mimo = new(true, 6, 2, 6, 8, 3);
    public static Shape S(bool mimo) => mimo ? Mimo : Siso;

    public static ModelConfig Config(Shape s) => new()
    {
        Architecture = Architecture.Mamba3, VocabSize = Vocab, HiddenSize = s.Hidden, IntermediateSize = 0, NumLayers = Layers,
        NumAttentionHeads = s.Heads, NumKvHeads = s.Heads, HeadDim = s.HeadDim, MaxSequenceLength = 32, AttentionType = AttentionType.GQA,
        PositionEncodingType = PositionEncodingType.None, ActivationFunction = ActivationFunction.SiLU, NormType = NormType.RMSNorm, NormEpsilon = 1e-5f, TiedEmbeddings = false,
        Mamba3Config = new Mamba3Config
        {
            StateSize = s.State, NumHeads = s.Heads, HeadDim = s.HeadDim, Expand = 2, NumGroups = 1, ChunkSize = 2, IsMimo = s.Mimo, MimoRank = s.MimoRank, AFloor = 1e-4f,
            DtInitFloor = 1e-4f, DtMin = 1e-3f, DtMax = 0.1f, UseL2Warp = false, RopeFraction = 0.5f, IsOutProjNorm = false, RescalePrenormResidual = true, ResidualInFp32 = true,
        },
    };

    private static void Ramp(SafetensorsFixtureBuilder b, string name, int[] shape, float amp, int seed)
    {
        long n = 1; foreach (int d in shape) n *= d;
        var v = new float[n];
        for (long i = 0; i < n; i++) v[i] = amp * MathF.Cos(0.61803398875f * (i + 1) + seed * 0.37f);
        b.AddFloat32(name, shape, v);
    }

    /// <summary>Writes the fixture checkpoint to <paramref name="path"/>.</summary>
    public static void WriteFixture(Shape s, string path)
    {
        var b = new SafetensorsFixtureBuilder();
        int r = s.Mimo ? s.MimoRank : 1;
        Ramp(b, Mamba3TensorMapping.TokenEmbedding, [Vocab, s.Hidden], 1.0f, 0);
        Ramp(b, Mamba3TensorMapping.FinalNorm, [s.Hidden], 0.5f, 1);
        Ramp(b, Mamba3TensorMapping.LmHead, [Vocab, s.Hidden], 1.0f, 2);
        for (int i = 0; i < Layers; i++)
        {
            int sb = 10 * (i + 1);
            Ramp(b, Mamba3TensorMapping.LayerNorm(i), [s.Hidden], 0.5f, sb);
            Ramp(b, Mamba3TensorMapping.InProj(i), [s.InProj, s.Hidden], 0.1f, sb + 1);
            Ramp(b, Mamba3TensorMapping.OutProj(i), [s.Hidden, s.DInner], 1.0f, sb + 2);
            Ramp(b, Mamba3TensorMapping.BNorm(i), [s.State], 0.5f, sb + 3);
            Ramp(b, Mamba3TensorMapping.CNorm(i), [s.State], 0.5f, sb + 4);
            Ramp(b, Mamba3TensorMapping.BBias(i), [s.Heads, r, s.State], 0.02f, sb + 5);
            Ramp(b, Mamba3TensorMapping.CBias(i), [s.Heads, r, s.State], 0.02f, sb + 6);
            Ramp(b, Mamba3TensorMapping.D(i), [s.Heads], 0.1f, sb + 7);
            Ramp(b, Mamba3TensorMapping.DtBias(i), [s.Heads], 0.02f, sb + 8);
            if (s.Mimo)
            {
                Ramp(b, Mamba3TensorMapping.MimoX(i), [s.Heads, s.MimoRank, s.HeadDim], 1.0f, sb + 9);
                Ramp(b, Mamba3TensorMapping.MimoZ(i), [s.Heads, s.MimoRank, s.HeadDim], 1.0f, sb + 10);
                Ramp(b, Mamba3TensorMapping.MimoO(i), [s.Heads, s.MimoRank, s.HeadDim], 1.0f, sb + 11);
            }
        }
        b.WriteTo(path);
    }

    /// <summary>
    /// Loads the checkpoint's weights; when <paramref name="merge"/> is given its in_proj / out_proj deltas are folded into private F32 copies (no hook code involved). Ownership of the
    /// copies passes to the returned weights.
    /// </summary>
    public static Mamba3Weights LoadWeights(Shape s, SafetensorsFile sf, ILoraAdapter? merge = null)
    {
        var weights = Mamba3WeightLoader.Load(Config(s), sf);
        if (merge is null) return weights;
        foreach (var (l, proj, _, w) in merge.EnumerateWeights()!)
        {
            // each site's OWN rank and scale (#2172), the way a host must read them, never the adapter-wide pair
            float scale = merge.ScaleFor(in w);
            int siteRank = merge.RankFor(in w);
            var h = proj == "in_proj" ? weights.Layers[l].InProj : weights.Layers[l].OutProj;
            long count = (long)w.InputDim * w.OutputDim;
            float* W = (float*)NativeMemory.AlignedAlloc((nuint)(count * 4), 64);
            new ReadOnlySpan<float>((void*)h.Pointer, (int)count).CopyTo(new Span<float>(W, (int)count));
            float* A = (float*)w.AHandle, B = (float*)w.BHandle;
            for (int o = 0; o < w.OutputDim; o++)
                for (int i = 0; i < w.InputDim; i++)
                {
                    double d = 0;
                    for (int r = 0; r < siteRank; r++) d += (double)A[o * siteRank + r] * B[r * w.InputDim + i];
                    W[(long)o * w.InputDim + i] += (float)(scale * d);
                }
            var merged = new Mamba3TensorHandle((nint)W, h.Shape, SafetensorsDType.F32, OwnsMemory: true);
            weights.Layers[l] = proj == "in_proj" ? weights.Layers[l] with { InProj = merged } : weights.Layers[l] with { OutProj = merged };
        }
        return weights;
    }

    public static uint Seed(int seed, string name, int salt)
    {
        uint h = 2166136261u;
        foreach (char c in name) h = (h ^ c) * 16777619u;
        h = (h ^ (uint)seed) * 16777619u; h = (h ^ (uint)salt) * 16777619u;
        return h & 0x7FFFFFFF;
    }

    public static (int In, int Out) Dims(Shape s, string proj) => proj == "in_proj" ? (s.Hidden, s.InProj) : (s.DInner, s.Hidden);

    /// <summary>A seeded adapter at the given sites. <paramref name="rank"/> defaults to <see cref="Rank"/>; <paramref name="narrowToF16"/> rounds the factors to F16 (what a GPU host stages), so oracles compare the same values.</summary>
    /// <param name="gpuAmp">Use the GPU suites' recipe (<see cref="GpuInAmp"/>, <see cref="GpuOutAmp"/>, <see cref="GpuAlpha"/>, <see cref="GpuSeed"/>) unless <paramref name="alpha"/> / <paramref name="seed"/> are given.</param>
    /// <param name="layerOf">Test-only remap of the layer each site's factors are filed under (the CPU emulation of a wrong-layer mutant); identity when null.</param>
    public static LoraAdapter Adapter(Shape s, string name, IEnumerable<(int Layer, string Proj)> sites, float? alpha = null, int? seed = null, float amp = 0.5f, int rank = Rank, bool narrowToF16 = false, bool gpuAmp = false,
        Func<int, int>? layerOf = null)
    {
        float baseAmp = amp;
        var ad = new LoraAdapter(name, rank, alpha ?? (gpuAmp ? GpuAlpha : Alpha), ["x"]);
        int sd = seed ?? (gpuAmp ? GpuSeed : 11);
        foreach (var (l, proj) in sites)
        {
            var (i, o) = Dims(s, proj);
            var rng = new Random((int)Seed(sd, proj, l));
            amp = gpuAmp ? (proj == "in_proj" ? GpuInAmp : GpuOutAmp) : baseAmp;
            nint b = LoraAdapter.AllocAligned((long)rank * i), a = LoraAdapter.AllocAligned((long)o * rank);
            float Draw() { float v = ((float)rng.NextDouble() * 2f - 1f) * amp; return narrowToF16 ? (float)(Half)v : v; }
            for (long k = 0; k < (long)rank * i; k++) ((float*)b)[k] = Draw();
            for (long k = 0; k < (long)o * rank; k++) ((float*)a)[k] = Draw();
            ad.AddLayerWeights(layerOf?.Invoke(l) ?? l, proj, new LoraLayerWeights(a, b, i, o));
        }
        return ad;
    }

    /// <summary>
    /// An adapter whose sites carry their OWN rank and scale (#2172): <paramref name="perSite"/> gives (rank, scale) of a site, scale null = <c>alpha / rank</c> of that rank. The adapter-level
    /// rank is the maximum site rank and its <c>Alpha / Rank</c> is the scale of a maximum-rank site, as the loaders produce it.
    /// </summary>
    public static LoraAdapter AdapterPerSite(Shape s, string name, Func<(int Layer, string Proj), (int Rank, float? Scale)> perSite, float alpha = Alpha, int seed = 11, float amp = 0.5f, bool poisonZeroScale = false, bool narrowToF16 = false)
    {
        var sites = AllSites().ToArray();
        int maxRank = sites.Max(x => perSite(x).Rank);
        var ad = new LoraAdapter(name, maxRank, alpha, ["x"]);
        foreach (var (l, proj) in sites)
        {
            var (i, o) = Dims(s, proj);
            var (rank, scale) = perSite((l, proj));
            var rng = new Random((int)Seed(seed, proj, l));
            nint b = LoraAdapter.AllocAligned((long)rank * i), a = LoraAdapter.AllocAligned((long)o * rank);
            float Draw() { float v = ((float)rng.NextDouble() * 2f - 1f) * amp; return narrowToF16 ? (float)(Half)v : v; }
            for (long k = 0; k < (long)rank * i; k++) ((float*)b)[k] = Draw();
            for (long k = 0; k < (long)o * rank; k++) ((float*)a)[k] = Draw();
            // A zero-scale site whose factors are NaN: a host that runs it anyway computes 0 * NaN = NaN, so the base-bit-identity assertion cannot pass by luck (adding +0 to a finite y is invisible).
            if (poisonZeroScale && scale == 0f) { for (long k = 0; k < (long)rank * i; k++) ((float*)b)[k] = float.NaN; for (long k = 0; k < (long)o * rank; k++) ((float*)a)[k] = float.NaN; }
            ad.AddLayerWeights(l, proj, new LoraLayerWeights(a, b, i, o, SiteRank: rank == maxRank ? 0 : rank, SiteScale: scale ?? (rank == maxRank ? float.NaN : alpha / rank)));
        }
        return ad;
    }

    public static IEnumerable<(int, string)> AllSites() { for (int l = 0; l < Layers; l++) { yield return (l, "in_proj"); yield return (l, "out_proj"); } }
}
