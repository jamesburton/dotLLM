using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers.Bpe;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Runtime LoRA / DoRA on the Vulkan nemochonk host (#2496) against the MERGED-WEIGHT oracle: the CPU host runs a view of the tiny parity GGUF in which every adapted tensor is replaced by
/// its merged F32 form <c>W' = W + s A B</c> (DoRA: <c>g (W + s A B)</c> per output row, with the host's own F16 g), and no adapter. The Vulkan side runs the unmerged file (MXFP4 routed
/// experts, Q8_0 embedding, F32 dense / head read in place) with the adapter as a side path, on the F32 activation arm with F32 factors and F32 tmp, so the comparison is limited by
/// reduction order only. Every site of <see cref="NemoChonkLoraSites"/> on every trunk layer, every routed expert, the embedding and the LM head are adapted at once; each site group is
/// then shown to matter (SkipSite mutant), plus the wrong-layer, router-after-top-k, delta-after-activation, unweighted-down and DoRA-delta-only mutants.
/// </summary>
public sealed unsafe class NemoChonkVulkanLoraTests
{
    private const int Rank = 4;
    private const float Alpha = 4f;   // scale 1
    private const int Tokens = 40;
    private readonly ITestOutputHelper _out;
    public NemoChonkVulkanLoraTests(ITestOutputHelper output) => _out = output;

    private sealed class Rig : IDisposable
    {
        public required GgufFile File;
        public required ModelConfig Config;
        public required VulkanDevice Device;
        public required VulkanNemoChonkTransformerModel Vk;
        public required int[] Ids;
        public int Vocab => Config.VocabSize;
        public void Dispose() { Vk.Dispose(); Device.Dispose(); File.Dispose(); }
    }

    private static Rig Open(NemoChonkVkActivation act = NemoChonkVkActivation.F32)
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        string path = NemoChonkVulkanTests.TinyPath;
        Skip.IfNot(File.Exists(path), $"tiny nemochonk parity file not generated ({path}); see generate_nemochonk_tiny.py");
        var file = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var dev = VulkanDevice.Create();
        var vk = VulkanNemoChonkTransformerModel.BuildFromGguf(dev, file, cfg, NemoChonkVulkanTests.SpvDir(), new NemoChonkVulkanOptions(act, 512, AllowF32Weights: true));
        var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
        int[] enc = tok.Encode(File.ReadAllText(Path.Combine(Path.GetDirectoryName(path)!, "tiny-corpus.txt")));
        int skip = enc[0] == 1 ? 1 : 0;
        var ids = new int[Tokens];
        ids[0] = 1;
        for (int i = 1; i < Tokens; i++) ids[i] = enc[skip + (i - 1) % (enc.Length - skip)];
        return new Rig { File = file, Config = cfg, Device = dev, Vk = vk, Ids = ids };
    }

    /// <summary>Every adaptable layer site of the tiny parity model (all trunk layers, every expert), plus the embedding and LM head.</summary>
    private static List<(int Layer, string Proj)> AllSites(ModelConfig cfg, bool modelSites = true)
    {
        var n = cfg.NemoChonk!;
        var list = new List<(int, string)>();
        for (int l = 0; l < n.TrunkLayers; l++)
        {
            foreach (string s in NemoChonkLoraSites.DenseSites) if (NemoChonkLoraSites.SiteShape(cfg, l, s) is not null) list.Add((l, s));
            if (n.ExpertFfLength[l] > 0) for (int e = 0; e < n.ExpertCount; e++) { list.Add((l, NemoChonkLoraSites.ExpertUpPrefix + e)); list.Add((l, NemoChonkLoraSites.ExpertDownPrefix + e)); }
        }
        if (modelSites) { list.Add((LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite)); list.Add((LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite)); }
        return list;
    }

    private static (int In, int Out) Dims(ModelConfig cfg, int l, string proj)
        => l == LoraAdapter.ModelLayerIndex
            ? (proj == LoraAdapter.EmbedTokensSite ? (cfg.VocabSize, cfg.HiddenSize) : (cfg.HiddenSize, cfg.VocabSize))
            : NemoChonkLoraSites.SiteShape(cfg, l, proj) ?? throw new ArgumentException($"{l} {proj}");

    /// <summary>
    /// Deterministic factors per site, amplitude scaled by 1/sqrt(in) (B) and 1/sqrt(rank) (A) times <paramref name="amp"/> x the base row RMS, so every site moves its output by a visible
    /// fraction of the base. DoRA magnitudes are 0.6..1.6 x the base row norm.
    /// </summary>
    private static LoraAdapter Adapter(Rig r, string name, IEnumerable<(int Layer, string Proj)> sites, bool dora, float amp = 0.3f)
    {
        var ad = new LoraAdapter(name, Rank, Alpha, ["x"]);
        foreach (var (l, proj) in sites)
        {
            var (i, o) = Dims(r.Config, l, proj);
            var rng = new Random(Seed(name, l, proj));   // stable across processes (string.GetHashCode is randomized)
            double rms = BaseRms(r, l, proj, i, o);
            nint b = LoraAdapter.AllocAligned((long)Rank * i), a = LoraAdapter.AllocAligned((long)o * Rank);
            float bAmp = (float)(amp * Math.Sqrt(3.0) / Math.Sqrt(Rank)), aAmp = (float)(rms * Math.Sqrt(3.0));
            for (long k = 0; k < (long)Rank * i; k++) ((float*)b)[k] = ((float)rng.NextDouble() * 2f - 1f) * bAmp;
            for (long k = 0; k < (long)o * Rank; k++) ((float*)a)[k] = ((float)rng.NextDouble() * 2f - 1f) * aAmp;
            nint m = 0;
            if (dora)
            {
                m = LoraAdapter.AllocAligned(o);
                double norm = rms * Math.Sqrt(i);
                for (int k = 0; k < o; k++) ((float*)m)[k] = (float)(norm * (0.6 + rng.NextDouble()));
            }
            ad.AddLayerWeights(l, proj, new LoraLayerWeights(a, b, i, o, MagnitudeHandle: m));
        }
        return ad;
    }

    private static int Seed(string name, int l, string proj)
    {
        uint h = 2166136261u;
        foreach (char c in name + "|" + proj) h = (h ^ c) * 16777619u;
        h = (h ^ (uint)l) * 16777619u;
        return (int)(h & 0x7FFFFFFF);
    }

    private static (string Name, long RowOffset) TensorOf(ModelConfig cfg, int l, string proj)
    {
        if (l == LoraAdapter.ModelLayerIndex) return (proj == LoraAdapter.EmbedTokensSite ? "token_embd.weight" : "output.weight", 0);
        if (NemoChonkLoraSites.TryParseExpertSite(proj, out int e, out bool up))
        {
            int ffe = cfg.NemoChonk!.ExpertFfLength[l], lat = cfg.NemoChonk.MoeLatentSize;
            return up ? ($"blk.{l}.ffn_up_exps.weight", (long)e * ffe) : ($"blk.{l}.ffn_down_exps.weight", (long)e * lat);
        }
        return ($"blk.{l}.{proj}.weight", 0);
    }

    private static float[] Decode(GgufFile f, string name)
    {
        var d = f.Tensors.First(t => t.Name == name);
        long n = 1; for (int k = 0; k < d.Shape.Rank; k++) n *= d.Shape[k];
        var dst = new float[n];
        Dequantize.ToFloat32(f.TensorDataPointer(d), n, d.QuantizationType, dst);
        return dst;
    }

    private static double BaseRms(Rig r, int l, string proj, int i, int o)
    {
        var (name, rowOff) = TensorOf(r.Config, l, proj);
        float[] w = Decode(r.File, name);
        bool emb = l == LoraAdapter.ModelLayerIndex && proj == LoraAdapter.EmbedTokensSite;
        long start = emb ? 0 : rowOff * i, count = emb ? (long)i * o : (long)o * i;
        double ss = 0; for (long k = 0; k < count; k++) ss += (double)w[start + k] * w[start + k];
        return Math.Sqrt(ss / count);
    }

    /// <summary>The merged view: every tensor of the parity file, the adapted ones replaced by F32 <c>g (W + s A B)</c> (rows of the expert slab / token rows of the embedding).</summary>
    private static GgufFile MergedView(Rig r, ILoraAdapter ad)
    {
        var merged = new Dictionary<string, float[]>();
        foreach (var (l, proj, _, w) in ad.EnumerateWeights()!)
        {
            var (name, rowOff) = TensorOf(r.Config, l, proj);
            if (!merged.TryGetValue(name, out var W)) merged[name] = W = Decode(r.File, name);
            bool emb = l == LoraAdapter.ModelLayerIndex && proj == LoraAdapter.EmbedTokensSite;
            float s = ad.ScaleFor(in w);
            Half* g = w.HasMagnitude ? (Half*)r.Vk.DoraStore.Get(ad, l, proj) : null;
            Assert.True(!w.HasMagnitude || g != null, $"no g for {l} {proj}");
            float* A = (float*)w.AHandle, Bm = (float*)w.BHandle;
            int H = r.Config.HiddenSize;
            for (int o = 0; o < w.OutputDim; o++)
            {
                float go = g == null ? 1f : (float)g[o];
                for (int i = 0; i < w.InputDim; i++)
                {
                    double d = 0;
                    for (int k = 0; k < Rank; k++) d += (double)A[o * Rank + k] * Bm[k * w.InputDim + i];
                    long at = emb ? (long)i * H + o : (rowOff + o) * w.InputDim + i;
                    W[at] = (float)(go * (W[at] + s * d));
                }
            }
        }
        var owner = new NativeBlocks();
        var list = new List<(string, TensorShape, QuantizationType, nint)>();
        foreach (var d in r.File.Tensors)
        {
            if (merged.TryGetValue(d.Name, out var data)) list.Add((d.Name, d.Shape, QuantizationType.F32, owner.Pin(data)));
            else list.Add((d.Name, d.Shape, d.QuantizationType, r.File.TensorDataPointer(d)));
        }
        return GgufFile.CreateExternal(list, owner);
    }

    private sealed class NativeBlocks : IDisposable
    {
        private readonly List<nint> _blocks = new();
        public nint Pin(float[] data)
        {
            nint p = (nint)NativeMemory.AlignedAlloc((nuint)(data.Length * 4L), 64);
            data.AsSpan().CopyTo(new Span<float>((void*)p, data.Length));
            _blocks.Add(p);
            return p;
        }
        public void Dispose() { foreach (var p in _blocks) NativeMemory.AlignedFree((void*)p); _blocks.Clear(); }
    }

    private static float[] Run(IModel m, int[] ids, ILoraAdapter? ad, bool decode = false)
    {
        int V = m.Config.VocabSize;
        m.ResetSequenceState();
        if (!decode)
        {
            using var t = ad is null ? m.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1) : m.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, null, ad);
            return NemoChonkVulkanTests.Rows(t, ids.Length, V);
        }
        // prefill 16 then one token at a time (the rows = 1 kernels)
        const int P = 16;
        var all = new float[ids.Length * V];
        using (var t = ad is null ? m.Forward(ids.AsSpan(0, P), Enumerable.Range(0, P).ToArray(), -1) : m.Forward(ids.AsSpan(0, P), Enumerable.Range(0, P).ToArray(), -1, null, ad))
            NemoChonkVulkanTests.Rows(t, P, V).CopyTo(all, 0);
        for (int p = P; p < ids.Length; p++)
        {
            using var t = ad is null ? m.Forward(ids.AsSpan(p, 1), [p], -1) : m.Forward(ids.AsSpan(p, 1), [p], -1, null, ad);
            NemoChonkVulkanTests.Rows(t, 1, V).CopyTo(all, p * V);
        }
        return all;
    }

    private float[] Oracle(Rig r, ILoraAdapter ad, bool decode = false)
    {
        using var view = MergedView(r, ad);
        using var cpu = NemoChonkTransformerModel.LoadFromGguf(view, r.Config, ThreadingConfig.Auto);
        return Run(cpu, r.Ids, null, decode);
    }

    private void Configure(Rig r)
    {
        r.Vk.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.F32;
        r.Vk.LoraTmpF32Override = true;
    }

    /// <summary>Runtime vs merged gates on the F32 arm (measured; the base parity is 2.9e-9 mean KL): the merged fold rounds W + s A B once in F32, the runtime adds the delta after the base GEMV.</summary>
    private const double MeanGate = 1e-6, MaxGate = 1e-5;

    private (double Max, double Mean, double Effect) Measure(Rig r, ILoraAdapter ad, float[] oracle, bool decode = false)
    {
        var got = Run(r.Vk, r.Ids, ad, decode);
        var c = NemoChonkVulkanTests.Compare(oracle, got, r.Ids.Length, r.Vocab);
        var baseLogits = Run(r.Vk, r.Ids, null, decode);
        var e = NemoChonkVulkanTests.Compare(oracle, baseLogits, r.Ids.Length, r.Vocab);
        return (c.MaxKl, c.MeanKl, e.MeanKl);
    }

    [SkippableTheory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void EverySite_MatchesMergedOracle(bool dora, bool decode)
    {
        using var r = Open();
        Configure(r);
        var ad = Adapter(r, dora ? "all-dora" : "all", AllSites(r.Config), dora);
        r.Vk.RequireAdapterAcceptable(ad);   // builds g before the oracle reads it
        var oracle = Oracle(r, ad, decode);
        var (max, mean, effect) = Measure(r, ad, oracle, decode);
        _out.WriteLine($"{(dora ? "DoRA" : "LoRA")} {(decode ? "decode" : "prefill")}: runtime vs merged max KL {max:E3}, mean {mean:E3}; adapter effect (base vs merged) mean KL {effect:E3}; " +
                       $"dispatches dense {r.Vk.LoraDenseDispatches} router {r.Vk.LoraRouterDispatches} experts {r.Vk.LoraExpertDispatches} emb {r.Vk.LoraEmbeddingDispatches} head {r.Vk.LoraHeadDispatches}");
        Assert.True(effect > 1e3 * MeanGate, $"the adapter barely moves the model (effect {effect:E3}): the oracle cannot discriminate");
        Assert.True(mean < MeanGate && max < MaxGate, $"runtime vs merged: max {max:E3} (gate {MaxGate}), mean {mean:E3} (gate {MeanGate})");
    }

    public static TheoryData<string> SkipGroups()
    {
        var d = new TheoryData<string>();
        foreach (string s in NemoChonkLoraSites.DenseSites) d.Add(s);
        d.Add("ffn_up_exps.0"); d.Add("ffn_down_exps.0"); d.Add(LoraAdapter.EmbedTokensSite); d.Add(LoraAdapter.LmHeadSite);
        return d;
    }

    /// <summary>Each site group matters: skipping it (every layer / every expert of the kind) pushes the runtime-vs-merged mean KL 100x past the gate.</summary>
    [SkippableTheory]
    [MemberData(nameof(SkipGroups))]
    public void SkippingASiteGroup_IsDetected(string site)
    {
        using var r = Open();
        Configure(r);
        var ad = Adapter(r, "all", AllSites(r.Config), dora: false);
        var oracle = Oracle(r, ad);
        r.Vk.LoraMutant = NemoChonkVkLoraMutant.SkipSite;
        r.Vk.LoraMutantSite = site;
        var (_, mean, _) = Measure(r, ad, oracle);
        _out.WriteLine($"SkipSite {site}: mean KL {mean:E3}");
        Assert.True(mean > 100 * MeanGate, $"skipping {site} survived: mean KL {mean:E3}");
    }

    [SkippableTheory]
    [InlineData(nameof(NemoChonkVkLoraMutant.WrongLayer), false)]
    [InlineData(nameof(NemoChonkVkLoraMutant.RouterDeltaAfterTopK), false)]
    [InlineData(nameof(NemoChonkVkLoraMutant.UpDeltaAfterActivation), false)]
    [InlineData(nameof(NemoChonkVkLoraMutant.DownDeltaUnweighted), false)]
    [InlineData(nameof(NemoChonkVkLoraMutant.DoraDeltaOnly), true)]
    public void Mutant_IsDetected(string mutant, bool dora)
    {
        using var r = Open();
        Configure(r);
        var ad = Adapter(r, dora ? "all-dora" : "all", AllSites(r.Config), dora);
        r.Vk.RequireAdapterAcceptable(ad);
        var oracle = Oracle(r, ad);
        r.Vk.LoraMutant = Enum.Parse<NemoChonkVkLoraMutant>(mutant);
        var (_, mean, _) = Measure(r, ad, oracle);
        _out.WriteLine($"{mutant}: mean KL {mean:E3}");
        Assert.True(mean > 100 * MeanGate, $"{mutant} survived: mean KL {mean:E3}");
    }

    /// <summary>
    /// The shipped formats (F16 activations, F16 factors, BF16 tmp) against the same merged oracle, at a realistic amplitude (the adapter still moves the model by 2-15 nats of mean KL).
    /// Gated at the base F16 arm's own tiny-model gates (max 5e-2, mean 2e-3, PR #2495), so the production path is proven to apply the adapter, not only the F32 arm. Measured: LoRA mean 2.1e-4,
    /// DoRA 2.7e-4. At the 6x stronger amplitude of the F32-arm tests the error grows to 1.3e-2: F16 factors alone add 7e-4 and BF16 tmp alone 1.3e-3 on the F32 arm (recorded in the PR).
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void ShippedFormats_MatchMergedOracle(bool dora)
    {
        using var r = Open(NemoChonkVkActivation.F16);
        r.Vk.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.F16;
        r.Vk.LoraTmpF32Override = false;
        var ad = Adapter(r, dora ? "all-dora" : "all", AllSites(r.Config), dora, amp: 0.05f);
        r.Vk.RequireAdapterAcceptable(ad);
        var oracle = Oracle(r, ad);
        var (max, mean, effect) = Measure(r, ad, oracle);
        _out.WriteLine($"shipped formats {(dora ? "DoRA" : "LoRA")}: max KL {max:E3}, mean {mean:E3}; adapter effect {effect:E3}");
        Assert.True(effect > 0.5, $"the adapter barely moves the model (effect {effect:E3})");
        Assert.True(max < 5e-2 && mean < 2e-3, $"shipped formats: max KL {max:E3} (gate 5e-2), mean {mean:E3} (gate 2e-3)");
    }

    /// <summary>An adapter-bound sequence refuses to continue under another adapter (or none); position 0 starts over.</summary>
    [SkippableFact]
    public void SequenceState_IsBoundToItsAdapter()
    {
        using var r = Open();
        var ad = Adapter(r, "bind", [(0, NemoChonkLoraSites.AttnQ)], dora: false);
        r.Vk.ResetSequenceState();
        r.Vk.Forward(r.Ids.AsSpan(0, 4), [0, 1, 2, 3], -1, null, ad).Dispose();
        var ex = Assert.Throws<InvalidOperationException>(() => r.Vk.Forward(r.Ids.AsSpan(4, 1), [4], -1).Dispose());
        Assert.Contains("nemochonk Vulkan sequence state", ex.Message, StringComparison.Ordinal);
        Assert.Equal(4, r.Vk.Length);   // refused before any state change
        r.Vk.Forward(r.Ids.AsSpan(0, 2), [0, 1], -1).Dispose();   // position 0: a new, unbound-to-the-adapter sequence
    }
}
