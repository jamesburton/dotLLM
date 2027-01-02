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

    /// <summary>The Q8_0-dense, MXFP4-expert tiny file whose widths the grouped expert GEMM and the dense GEMM take
    /// (<c>NEMOCHONK_TINY_DENSE=parity NEMOCHONK_TINY_GROUPED=1 NEMOCHONK_TINY_DENSE_Q8=1 NEMOCHONK_TINY_TOPK=2048 generate_nemochonk_tiny.py</c>).</summary>
    internal static string Gq8Path => Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_TINY_PARITY_GQ8")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "nemochonk-tiny-parity-gq8", "nemochonk-tiny-parity-gq8.gguf");

    private static Rig Open(NemoChonkVkActivation act = NemoChonkVkActivation.F32, string? fixture = null, int tokens = Tokens)
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        string path = fixture ?? NemoChonkVulkanTests.TinyPath;
        Skip.IfNot(File.Exists(path), $"tiny nemochonk parity file not generated ({path}); see generate_nemochonk_tiny.py");
        var file = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var dev = VulkanDevice.Create();
        var vk = VulkanNemoChonkTransformerModel.BuildFromGguf(dev, file, cfg, NemoChonkVulkanTests.SpvDir(), new NemoChonkVulkanOptions(act, 512, AllowF32Weights: true));
        int[] ids;
        if (path == NemoChonkVulkanQuantModelTests.MixedPath) ids = NemoChonkVulkanQuantModelTests.Ids(tokens, cfg.VocabSize);   // no tokenizer in that file
        else
        {
            var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
            int[] enc = tok.Encode(File.ReadAllText(Path.Combine(Path.GetDirectoryName(NemoChonkVulkanTests.TinyPath)!, "tiny-corpus.txt")));
            int skip = enc[0] == 1 ? 1 : 0;
            ids = new int[tokens];
            ids[0] = 1;
            for (int i = 1; i < tokens; i++) ids[i] = enc[skip + (i - 1) % (enc.Length - skip)];
        }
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
        => Adapter(r, name, sites, _ => (Rank, dora, float.NaN), amp);

    /// <summary>Per-site rank, DoRA and scale (<see cref="float.NaN"/> = the adapter's alpha / rank).</summary>
    private static LoraAdapter Adapter(Rig r, string name, IEnumerable<(int Layer, string Proj)> sites, Func<(int Layer, string Proj), (int Rank, bool Dora, float Scale)> shape, float amp = 0.3f)
    {
        var ad = new LoraAdapter(name, Rank, Alpha, ["x"]);
        foreach (var (l, proj) in sites)
        {
            var (Rank, dora, siteScale) = shape((l, proj));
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
            ad.AddLayerWeights(l, proj, new LoraLayerWeights(a, b, i, o, MagnitudeHandle: m, SiteRank: Rank == NemoChonkVulkanLoraTests.Rank ? 0 : Rank, SiteScale: siteScale));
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
            int H = r.Config.HiddenSize, rk = ad.RankFor(in w);
            for (int o = 0; o < w.OutputDim; o++)
            {
                float go = g == null ? 1f : (float)g[o];
                for (int i = 0; i < w.InputDim; i++)
                {
                    double d = 0;
                    for (int k = 0; k < rk; k++) d += (double)A[o * rk + k] * Bm[k * w.InputDim + i];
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

    /// <summary>
    /// The runtime adapter on the MIXED-QUANT file (#2525): every linear site, over K-quant / IQ4_XS / BF16 dense bases, a Q5_K embedding and IQ / Q2_K / Q3_K
    /// expert banks, against the CPU host on the merged F32 view. Same gates as the MXFP4 parity file; the adapter effect proves the oracle discriminates.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void MixedQuantFile_EverySite_MatchesMergedOracle(bool decode)
    {
        using var r = Open(fixture: NemoChonkVulkanQuantModelTests.MixedPath, tokens: 32);
        Configure(r);
        var ad = Adapter(r, "all-kq", AllSites(r.Config), dora: false);
        r.Vk.RequireAdapterAcceptable(ad);
        var oracle = Oracle(r, ad, decode);
        var (max, mean, effect) = Measure(r, ad, oracle, decode);
        _out.WriteLine($"mixed-quant LoRA {(decode ? "decode" : "prefill")}: runtime vs merged max KL {max:E3}, mean {mean:E3}; adapter effect mean KL {effect:E3}; " +
                       $"dispatches dense {r.Vk.LoraDenseDispatches} router {r.Vk.LoraRouterDispatches} experts {r.Vk.LoraExpertDispatches} emb {r.Vk.LoraEmbeddingDispatches} head {r.Vk.LoraHeadDispatches}");
        Assert.True(effect > 1e3 * MeanGate, $"the adapter barely moves the model (effect {effect:E3}): the oracle cannot discriminate");
        Assert.True(r.Vk.LoraExpertDispatches > 0 && r.Vk.LoraEmbeddingDispatches > 0 && r.Vk.LoraDenseDispatches > 0);
        Assert.True(mean < MeanGate && max < MaxGate, $"runtime vs merged: max {max:E3} (gate {MaxGate}), mean {mean:E3} (gate {MeanGate})");
    }

    /// <summary>DoRA over the mixed-quant file: report what admission says (row norms need a row-decodable base).</summary>
    [SkippableFact]
    public void MixedQuantFile_Dora_ReportAdmission()
    {
        using var r = Open(fixture: NemoChonkVulkanQuantModelTests.MixedPath, tokens: 32);
        Configure(r);
        var ad = Adapter(r, "all-kq-dora", AllSites(r.Config), dora: true);
        try
        {
            r.Vk.RequireAdapterAcceptable(ad);
            var oracle = Oracle(r, ad);
            var (max, mean, effect) = Measure(r, ad, oracle);
            _out.WriteLine($"mixed-quant DoRA prefill: runtime vs merged max KL {max:E3}, mean {mean:E3}; adapter effect mean KL {effect:E3}");
            Assert.True(mean < MeanGate && max < MaxGate, $"runtime vs merged: max {max:E3}, mean {mean:E3}");
        }
        catch (NotSupportedException e) { _out.WriteLine("DoRA admission refused: " + e.Message); }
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
    [InlineData(nameof(NemoChonkVkLoraMutant.DoraGAfterCombine), true)]
    [InlineData(nameof(NemoChonkVkLoraMutant.DoraSharedRoutedBeforeG), true)]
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
    /// Gated at max 1e-2 / mean 5e-4 (tighter than the base F16 arm's 5e-2 / 2e-3, so a dropped site group cannot hide under it), so the production path is proven to apply the adapter, not only the F32 arm. Measured: LoRA mean 2.1e-4,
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
        var ad = Adapter(r, dora ? "all-dora" : "all", AllSites(r.Config), dora, amp: ShippedAmp);
        r.Vk.RequireAdapterAcceptable(ad);
        var oracle = Oracle(r, ad);
        var (max, mean, effect) = Measure(r, ad, oracle);
        _out.WriteLine($"shipped formats {(dora ? "DoRA" : "LoRA")}: max KL {max:E3}, mean {mean:E3}; adapter effect {effect:E3}");
        Assert.True(effect > 0.5, $"the adapter barely moves the model (effect {effect:E3})");
        Assert.True(max < ShippedMaxGate && mean < ShippedMeanGate, $"shipped formats: max KL {max:E3} (gate {ShippedMaxGate}), mean {mean:E3} (gate {ShippedMeanGate})");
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

    // ───────────────────────────── review follow-ups (#2500) ─────────────────────────────

    /// <summary>The shipped formats on the decode path (prefill 16, then T = 1 rows), at the same amplitude and gates as the prefill test.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void ShippedFormats_Decode_MatchMergedOracle(bool dora)
    {
        using var r = Open(NemoChonkVkActivation.F16);
        r.Vk.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.F16;
        r.Vk.LoraTmpF32Override = false;
        var ad = Adapter(r, dora ? "all-dora" : "all", AllSites(r.Config), dora, amp: ShippedAmp);
        r.Vk.RequireAdapterAcceptable(ad);
        var oracle = Oracle(r, ad, decode: true);
        var (max, mean, effect) = Measure(r, ad, oracle, decode: true);
        _out.WriteLine($"shipped formats decode {(dora ? "DoRA" : "LoRA")}: max KL {max:E3}, mean {mean:E3}; adapter effect {effect:E3}");
        Assert.True(effect > 0.5, $"the adapter barely moves the model (effect {effect:E3})");
        Assert.True(max < ShippedMaxGate && mean < ShippedMeanGate, $"shipped decode: max KL {max:E3}, mean {mean:E3}");
    }

    private const float ShippedAmp = 0.05f;
    // Tightened from the base F16 arm's 5e-2 / 2e-3 (#2500 review): at that mean gate a dropped ffn_latent_up (1.9e-3) slipped through. Clean measures mean 2.05e-4 (LoRA) /
    // 2.67e-4 (DoRA), max 1.7e-3 / 4.4e-3, identical on prefill and decode.
    private const double ShippedMaxGate = 1e-2, ShippedMeanGate = 5e-4;

    /// <summary>The shipped-format gate can see a dropped site group: skipping one moves the shipped arm past its own mean gate.</summary>
    [SkippableTheory]
    [InlineData(NemoChonkLoraSites.LatentUp)]
    [InlineData("ffn_down_exps.0")]
    [InlineData(NemoChonkLoraSites.Router)]
    public void ShippedFormats_SkippingASiteGroup_IsDetected(string site)
    {
        using var r = Open(NemoChonkVkActivation.F16);
        r.Vk.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.F16;
        r.Vk.LoraTmpF32Override = false;
        var ad = Adapter(r, "all", AllSites(r.Config), dora: false, amp: ShippedAmp);
        var oracle = Oracle(r, ad);
        r.Vk.LoraMutant = NemoChonkVkLoraMutant.SkipSite;
        r.Vk.LoraMutantSite = site;
        var (max, mean, _) = Measure(r, ad, oracle);
        _out.WriteLine($"shipped SkipSite {site}: max KL {max:E3}, mean {mean:E3}");
        Assert.True(mean > 2 * ShippedMeanGate, $"skipping {site} on the shipped arm survived: mean KL {mean:E3} (needs > {2 * ShippedMeanGate})");
    }

    /// <summary>An adapter whose every site has scale 0 and no magnitude is bit-identical to no adapter, and records no LoRA dispatch.</summary>
    [SkippableFact]
    public void ZeroScaleAdapter_IsBitIdenticalToNoAdapter()
    {
        using var r = Open(NemoChonkVkActivation.F16);
        var ad = Adapter(r, "zero", AllSites(r.Config), _ => (Rank, false, 0f));
        var a = Run(r.Vk, r.Ids, null);
        var b = Run(r.Vk, r.Ids, ad);
        Assert.Equal(0, r.Vk.LoraDenseDispatches + r.Vk.LoraRouterDispatches + r.Vk.LoraExpertDispatches + r.Vk.LoraEmbeddingDispatches + r.Vk.LoraHeadDispatches);
        Assert.True(a.AsSpan().SequenceEqual(b), "a zero-scale adapter changed the logits");
    }

    /// <summary>
    /// A mixed adapter: a subset of layers (even trunk layers plus every FFN site), ranks 2 / 4 / 8 by site and one site at its own scale, as LoRA and as DoRA (every site
    /// carries a magnitude: the shared admission policy refuses a DoRA adapter with a plain site, see <see cref="DoraAdapterWithAPlainExpert_IsRefusedByName"/>).
    /// </summary>
    [SkippableTheory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void MixedAdapter_MatchesMergedOracle(bool dora, bool decode)
    {
        using var r = Open();
        Configure(r);
        var ad = MixedAdapter(r, dora, plainExpert: false);
        r.Vk.RequireAdapterAcceptable(ad);
        var oracle = Oracle(r, ad, decode);
        var (max, mean, effect) = Measure(r, ad, oracle, decode);
        _out.WriteLine($"mixed {(dora ? "DoRA" : "LoRA")} {(decode ? "decode" : "prefill")}: max KL {max:E3}, mean {mean:E3}; effect {effect:E3}");
        Assert.True(effect > 1e3 * MeanGate, $"effect {effect:E3}");
        Assert.True(mean < MeanGate && max < MaxGate, $"mixed: max {max:E3}, mean {mean:E3}");
    }

    /// <summary>A DoRA adapter whose routed-expert group holds a plain (magnitude-less) expert is refused by name at admission, never run with that expert silently unscaled.</summary>
    [SkippableFact]
    public void DoraAdapterWithAPlainExpert_IsRefusedByName()
    {
        using var r = Open();
        var ad = MixedAdapter(r, dora: true, plainExpert: true);
        var ex = Assert.Throws<LoraNotSupportedException>(() => r.Vk.RequireAdapterAcceptable(ad));
        Assert.Contains("ffn_down_exps.1' has no magnitude vector", ex.Message, StringComparison.Ordinal);
        Assert.Throws<LoraNotSupportedException>(() => Run(r.Vk, r.Ids, ad));
    }

    private static LoraAdapter MixedAdapter(Rig r, bool dora, bool plainExpert)
    {
        var sites = AllSites(r.Config).Where(s => s.Layer == LoraAdapter.ModelLayerIndex || s.Layer % 2 == 0 || s.Proj.StartsWith("ffn_", StringComparison.Ordinal)).ToList();
        return Adapter(r, dora ? "mixed-dora" : "mixed", sites, s =>
        {
            int h = Seed("mix", s.Layer, s.Proj);
            int rank = (h % 3) switch { 0 => 2, 1 => 4, _ => 8 };
            bool siteDora = dora && !(plainExpert && s.Proj == NemoChonkLoraSites.ExpertDownPrefix + "1");
            float scale = s.Proj == NemoChonkLoraSites.LatentUp ? 0.5f : float.NaN;
            return (rank, siteDora, scale);
        });
    }

    /// <summary>Expert groups split across several packed buffers (a forced small packed range): every chunk is dispatched and the result still matches the merged oracle.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void MultiChunkExpertPack_MatchesMergedOracle(bool dora)
    {
        using var r = Open();
        Configure(r);
        string name = dora ? "all-dora" : "all";
        var ad = Adapter(r, name, AllSites(r.Config), dora);
        r.Vk.RequireAdapterAcceptable(ad);
        long d0 = r.Vk.LoraExpertDispatches;
        Run(r.Vk, r.Ids, ad);
        long oneChunk = r.Vk.LoraExpertDispatches - d0;
        var prev = VulkanLoraAdapter.PackedRangeOverride;
        try
        {
            // 2 KiB per packed buffer holds two tiny expert slots, so each 8-expert group splits into 4 chunks. A fresh adapter object (same name, so the same factors) forces a restage.
            VulkanLoraAdapter.PackedRangeOverride = 2048;
            var split = Adapter(r, name, AllSites(r.Config), dora);
            r.Vk.RequireAdapterAcceptable(split);
            var oracle = Oracle(r, split);
            long d1 = r.Vk.LoraExpertDispatches;
            var got = Run(r.Vk, r.Ids, split);
            long splitDispatches = r.Vk.LoraExpertDispatches - d1;
            var c = NemoChonkVulkanTests.Compare(oracle, got, r.Ids.Length, r.Vocab);
            _out.WriteLine($"multi-chunk {(dora ? "DoRA" : "LoRA")}: max KL {c.MaxKl:E3}, mean {c.MeanKl:E3}; expert dispatches {oneChunk} (one chunk) vs {splitDispatches} (split)");
            Assert.True(splitDispatches > oneChunk, $"the packed range did not split the groups ({splitDispatches} vs {oneChunk} dispatches)");
            Assert.True(c.MeanKl < MeanGate && c.MaxKl < MaxGate, $"multi-chunk: max {c.MaxKl:E3}, mean {c.MeanKl:E3}");
        }
        finally { VulkanLoraAdapter.PackedRangeOverride = prev; }
    }

    /// <summary>A sequence advanced under adapter A refuses adapter B without touching its state: A then continues exactly as an uninterrupted A run.</summary>
    [SkippableFact]
    public void BindingAdapterB_OnAnASequence_LeavesStateUntouched()
    {
        using var r = Open();
        Configure(r);
        var a = Adapter(r, "A", AllSites(r.Config, modelSites: false).Where(s => s.Layer < 3), dora: false);
        var b = Adapter(r, "B", AllSites(r.Config, modelSites: false).Where(s => s.Layer < 3), dora: true);
        int V = r.Vocab;
        float[] Step(ILoraAdapter ad, int p) { using var t = r.Vk.Forward(r.Ids.AsSpan(p, 1), [p], -1, null, ad); return NemoChonkVulkanTests.Rows(t, 1, V); }
        r.Vk.ResetSequenceState();
        r.Vk.Forward(r.Ids.AsSpan(0, 8), Enumerable.Range(0, 8).ToArray(), -1, null, a).Dispose();
        var straight = Step(a, 8);
        r.Vk.ResetSequenceState();
        r.Vk.Forward(r.Ids.AsSpan(0, 8), Enumerable.Range(0, 8).ToArray(), -1, null, a).Dispose();
        var ex = Assert.Throws<InvalidOperationException>(() => Step(b, 8));
        Assert.Contains("nemochonk Vulkan sequence state", ex.Message, StringComparison.Ordinal);
        Assert.Equal(8, r.Vk.Length);
        var resumed = Step(a, 8);
        Assert.True(straight.AsSpan().SequenceEqual(resumed), "refusing adapter B changed the A sequence's state");
    }

    /// <summary>
    /// A restage that fails while uploading DoRA's g (fault injected) leaves the previous DoRA adapter fully staged: re-running it is bit-identical to before the failure, so DoRA
    /// never silently runs as plain LoRA with a stale or missing g.
    /// </summary>
    [SkippableFact]
    public void FailedRestage_NeverRunsDoraWithoutItsG()
    {
        using var r = Open();
        Configure(r);
        var sites = AllSites(r.Config);
        var a = Adapter(r, "all-dora", sites, dora: true);
        var b = Adapter(r, "other-dora", sites, dora: true);
        r.Vk.RequireAdapterAcceptable(a);
        r.Vk.RequireAdapterAcceptable(b);
        var before = Run(r.Vk, r.Ids, a);
        var plain = Adapter(r, "all-dora", sites, dora: false);   // the same factors without magnitudes: what a lost g would compute
        var plainLogits = Run(r.Vk, r.Ids, plain);
        Assert.False(before.AsSpan().SequenceEqual(plainLogits), "DoRA and plain LoRA agree: the test cannot see a lost g");
        before = Run(r.Vk, r.Ids, a);
        r.Vk.GUploadFaultAfter = 3;
        try { Assert.Throws<InvalidOperationException>(() => Run(r.Vk, r.Ids, b)); }
        finally { r.Vk.GUploadFaultAfter = null; }
        var after = Run(r.Vk, r.Ids, a);
        double d = 0; for (int i = 0; i < before.Length; i++) d = Math.Max(d, Math.Abs(before[i] - after[i]));
        _out.WriteLine($"after a failed restage: max |dlogit| vs before {d:E3}");
        Assert.True(before.AsSpan().SequenceEqual(after), $"a failed restage changed the staged DoRA adapter's output (max |dlogit| {d:E3})");
    }

    // ───────────── adapters on the grouped expert prefill (#2501) ─────────────

    private const int GroupedMoeLayers = 3;   // trunk blocks 2, 3, 6 of the tiny pattern carry experts
    private const string FirstMoeRoutedLatent = "moe_routed_lat-2";

    private static (float[] Logits, float[] Routed) RunExperts(Rig r, ILoraAdapter? ad, bool grouped, int expectGroupedChunks)
    {
        r.Vk.GroupedMinRowsOverride = grouped ? 1 : 0;
        float[]? routed = null;
        r.Vk.Trace = (name, data, rows, cols) => { if (name == FirstMoeRoutedLatent) routed = data; };
        try
        {
            var logits = Run(r.Vk, r.Ids, ad);
            Assert.Equal(grouped ? expectGroupedChunks : 0, r.Vk.GroupedChunksLastForward);
            return (logits, routed ?? throw new InvalidOperationException($"{FirstMoeRoutedLatent} not traced"));
        }
        finally { r.Vk.Trace = null; r.Vk.GroupedMinRowsOverride = null; }
    }

    private static double RelRms(float[] a, float[] reference)
    {
        double num = 0, den = 0;
        for (int i = 0; i < reference.Length; i++) { double d = a[i] - reference[i]; num += d * d; den += (double)reference[i] * reference[i]; }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    // The grouped path's own gap to the per-row kernels, same F16 arm (NemoChonkVulkanGroupedTests.RoutedRelRmsGate, clean 3.3e-4 there).
    private const double GroupedRoutedGate = 2e-3, GroupedLogitsMeanGate = 1e-3;

    /// <summary>
    /// An adapter on every non-expert site (router, latent down / up, shared expert, mixers, embedding, head) leaves the grouped path in use, and the grouped
    /// path then matches the per-row kernels under that adapter, at the first MoE layer's routed latent (whose inputs, including the adapted router and latent
    /// down, are identical on both paths) and at the logits. Shipped formats: F16 activations, F16 factors, BF16 tmp; 64 tokens, Q8_0 dense, MXFP4 experts.
    /// Substitution: the grouped path run WITHOUT the adapter must miss the per-row-with-adapter routed latent by far more than the gate.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void GroupedExperts_UnderAdapter_MatchPerRow(bool dora)
    {
        using var r = Open(NemoChonkVkActivation.F16, Gq8Path, 64);
        var sites = AllSites(r.Config).Where(s => !NemoChonkLoraSites.TryParseExpertSite(s.Proj, out _, out _)).ToList();
        var ad = Adapter(r, dora ? "nx-dora" : "nx", sites, dora);
        var perRow = RunExperts(r, ad, grouped: false, 0);
        var grouped = RunExperts(r, ad, grouped: true, GroupedMoeLayers);
        var groupedNoAdapter = RunExperts(r, null, grouped: true, GroupedMoeLayers);
        double e = RelRms(grouped.Routed, perRow.Routed), sub = RelRms(groupedNoAdapter.Routed, perRow.Routed);
        var c = NemoChonkVulkanTests.Compare(perRow.Logits, grouped.Logits, r.Ids.Length, r.Vocab);
        _out.WriteLine($"dora={dora}: grouped vs per-row routed latent rel RMS {e:E3} (no-adapter substitution {sub:E3}); logits max KL {c.MaxKl:E3} mean {c.MeanKl:E3} flips {c.Top1Flips}");
        Assert.True(e < GroupedRoutedGate, $"routed latent rel RMS {e:E3}");
        Assert.True(c.MeanKl < GroupedLogitsMeanGate, $"logits mean KL {c.MeanKl:E3}");
        Assert.True(sub > 10 * GroupedRoutedGate, $"substitution too weak: dropping the adapter moves the routed latent only {sub:E3}");
    }

    /// <summary>An expert-site adapter on one MoE layer sends that layer back to the per-row kernels (its delta and DoRA g are per (token, slot) row) and
    /// leaves the other MoE layers grouped; an adapter on every expert sends every layer back.</summary>
    [SkippableFact]
    public void ExpertSiteAdapter_FallsBackToPerRow_PerLayer()
    {
        using var r = Open(NemoChonkVkActivation.F16, Gq8Path, 64);
        var experts = AllSites(r.Config, modelSites: false).Where(s => NemoChonkLoraSites.TryParseExpertSite(s.Proj, out _, out _)).ToList();
        Assert.Equal(new[] { 2, 3, 6 }, experts.Select(s => s.Layer).Distinct().OrderBy(x => x));
        RunExperts(r, Adapter(r, "exp-l3", experts.Where(s => s.Layer == 3), dora: false), grouped: true, GroupedMoeLayers - 1);
        RunExperts(r, Adapter(r, "exp-all", experts, dora: false), grouped: true, 0);
    }

    // ───────────── adapters on the dense prefill GEMM (#2505) ─────────────

    private static readonly string[] DenseGemmSites = ["gdp_out-0", "mixer_out-0", "ffn_out-0", "mixer_out-2"];   // no top-k selection upstream
    private const double DenseGemmSiteGate = 2e-3, DenseGemmLogitsMeanGate = 2e-3;   // NemoChonkVulkanDenseGemmTests' gates

    private static (float[] Logits, Dictionary<string, float[]> Traces) RunDense(Rig r, ILoraAdapter? ad, bool gemm)
    {
        r.Vk.DenseGemmMinTokensOverride = gemm ? 1 : 0;
        var traces = new Dictionary<string, float[]>();
        r.Vk.Trace = (name, data, rows, cols) => traces[name] = data;
        try
        {
            var logits = Run(r.Vk, r.Ids, ad);
            int calls = r.Vk.DenseGemmCallsLastForward;
            Assert.True(gemm ? calls > 0 : calls == 0, $"gemm={gemm}: {calls} projections took the GEMM");
            return (logits, traces);
        }
        finally { r.Vk.Trace = null; r.Vk.DenseGemmMinTokensOverride = null; }
    }

    /// <summary>
    /// An adapter on every site (dense, expert, embedding, head) gives the same result with the dense projections on the coopmat GEMM as on the GEMV: the
    /// adapter's delta is applied after the base projection on both paths, and with relu^2 / residual sites the GEMM path's epilogue pass must run in the
    /// same place relative to it. Shipped formats; 64 tokens; Q8_0 dense. Substitution: the GEMM path WITHOUT the adapter must miss by far more than the gate.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void DenseGemm_UnderAdapter_MatchesGemv(bool dora)
    {
        using var r = Open(NemoChonkVkActivation.F16, Gq8Path, 64);
        var ad = Adapter(r, dora ? "dg-dora" : "dg", AllSites(r.Config), dora);
        var gemv = RunDense(r, ad, gemm: false);
        var gemm = RunDense(r, ad, gemm: true);
        var bare = RunDense(r, null, gemm: true);
        var c = NemoChonkVulkanTests.Compare(gemv.Logits, gemm.Logits, r.Ids.Length, r.Vocab);
        _out.WriteLine($"dora={dora}: logits GEMM vs GEMV max KL {c.MaxKl:E3} mean {c.MeanKl:E3} flips {c.Top1Flips}");
        foreach (var s in DenseGemmSites)
        {
            double e = RelRms(gemm.Traces[s], gemv.Traces[s]), sub = RelRms(bare.Traces[s], gemv.Traces[s]);
            _out.WriteLine($"  {s}: rel RMS {e:E3} (no-adapter substitution {sub:E3})");
            Assert.True(e < DenseGemmSiteGate, $"{s}: rel RMS {e:E3}");
            Assert.True(sub > 10 * DenseGemmSiteGate, $"{s}: substitution too weak ({sub:E3})");
        }
        Assert.True(c.MeanKl < DenseGemmLogitsMeanGate, $"logits mean KL {c.MeanKl:E3}");
    }

    /// <summary>
    /// #2575 review: the packed prefill does not carry an adapter, so a request WITH one is never packed. Three same-size prompts, one with a LoRA adapter (every site): the two plain ones
    /// pack (2 segments, not 3), and all three last-row logits equal their solo prefills bit for bit (the adapted one is the adapter's solo prefill, so the adapter was applied).
    /// </summary>
    [SkippableFact]
    public void PackedPrefill_SkipsARequestWithAnAdapter_AndStillMatchesItsSoloPrefill()
    {
        using var r = Open(NemoChonkVkActivation.F16, Gq8Path);
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_BATCH_DECODE") is not null || Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_BATCH_PREFILL") is not null, "the auto decision is under test");
        Assert.True(r.Vk.BatchDecode);
        int m = r.Vk.PrefillBatchMinTokens;
        Assert.True(m <= Tokens - 2, $"packed minimum {m} leaves no room in {Tokens}-token prompts");
        int[][] ids = [r.Ids[..Tokens], [.. Enumerable.Range(0, Tokens - 1).Select(i => i == 0 ? 1 : r.Ids[1 + (i * 3 + 1) % (Tokens - 1)])], [.. Enumerable.Range(0, Tokens - 2).Select(i => i == 0 ? 1 : r.Ids[1 + (i * 5 + 2) % (Tokens - 1)])]];
        var ad = Adapter(r, "pk", AllSites(r.Config), dora: false);
        Configure(r);
        ILoraAdapter?[] ads = [null, ad, null];
        float[] Solo(int s)
        {
            r.Vk.ResetSequenceState();
            using var t = r.Vk.Forward(ids[s], Enumerable.Range(0, ids[s].Length).ToArray(), -1, null, ads[s], null, true);
            return NemoChonkVulkanTests.Rows(t, 1, r.Vocab);
        }
        var solo = Enumerable.Range(0, 3).Select(Solo).ToArray();
        Assert.False(solo[1].AsSpan().SequenceEqual(Solo2PlainOf(r, ids[1])), "the adapter must change the logits (the test can fail)");
        r.Vk.ResetSequenceState();
        var kv = Enumerable.Range(0, 3).Select(_ => r.Vk.CreateKvCacheHandle(1024)).ToArray();
        var st = Enumerable.Range(0, 3).Select(_ => r.Vk.CreateSequenceState()!).ToArray();
        try
        {
            var reqs = Enumerable.Range(0, 3).Select(s => new SequenceForwardRequest { TokenIds = ids[s], Positions = Enumerable.Range(0, ids[s].Length).ToArray(), KvCache = kv[s], SsmState = st[s] as ISsmState, Adapter = ads[s], LastTokenLogitsOnly = true }).ToList();
            long fw = r.Vk.BatchedPrefillForwards, sg = r.Vk.BatchedPrefillSegments;
            var res = ((IModel)r.Vk).ForwardBatch(reqs, -1);
            Assert.Equal(fw + 1, r.Vk.BatchedPrefillForwards);
            Assert.Equal(sg + 2, r.Vk.BatchedPrefillSegments);   // the adapter request stayed out of the pack
            for (int s = 0; s < 3; s++)
            {
                Assert.True(solo[s].AsSpan().SequenceEqual(NemoChonkVulkanTests.Rows(res[s], 1, r.Vocab)), $"request {s} departed from its solo prefill");
                res[s].Dispose();
            }
        }
        finally { foreach (var k in kv) k.Dispose(); foreach (var x in st) x.Dispose(); }
    }

    private static float[] Solo2PlainOf(Rig r, int[] ids)
    {
        r.Vk.ResetSequenceState();
        using var t = r.Vk.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, null, null, null, true);
        return NemoChonkVulkanTests.Rows(t, 1, r.Vocab);
    }
}
