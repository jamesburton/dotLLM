using System.Reflection;
using System.Runtime.CompilerServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Architectures;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Lfm3;

/// <summary>
/// Shared fixture of the CUDA LFM3 LoRA tests (#2169): adapters over the synthetic tri-hybrid (<see cref="SyntheticLfm3Gguf.Tiny"/>: 7 conv, 3 global and 2 sliding attention layers; hidden 64, 4 query
/// heads over 2 KV heads of 32, FFN 96, so every site is non-square), the merged-weights oracle and the CPU runtime-LoRA oracle. Factors are rounded to F16 so the CPU (F32 factors) and the device
/// (F16 factors) apply bit-identical values.
/// </summary>
internal static unsafe class Lfm3LoraFixture
{
    /// <summary>Site name -> GGUF tensor stem (the merged-weights oracle rewrites <c>blk.{layer}.{stem}.weight</c>).</summary>
    public static readonly (string Proj, string Stem)[] Sites =
    [
        (Lfm3LoraSites.InProj, "shortconv.in_proj"), (Lfm3LoraSites.OutProj, "shortconv.out_proj"),
        (Lfm3LoraSites.QProj, "attn_q"), (Lfm3LoraSites.KProj, "attn_k"), (Lfm3LoraSites.VProj, "attn_v"), (Lfm3LoraSites.OProj, "attn_output"), (Lfm3LoraSites.AttnGate, "attn_gate"),
        (Lfm3LoraSites.GateProj, "ffn_gate"), (Lfm3LoraSites.UpProj, "ffn_up"), (Lfm3LoraSites.DownProj, "ffn_down"),
    ];

    public static int[] Ids(int count, int vocab, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => rng.Next(0, vocab)).ToArray();
    }

    /// <summary>An adapter over the sites picked by <paramref name="select"/> (layer, proj), only where the contract says the layer has the site.</summary>
    /// <param name="perSite">Per-site rank (at most <paramref name="rank"/>, the adapter-level maximum) and scale (#2207; NaN = the adapter default <c>alpha / rank</c>); factors are stored at the site's own rank.</param>
    public static LoraAdapter MakeAdapter(ModelConfig cfg, int rank, float alpha, Func<int, string, bool> select, int seed = 2169, float magnitude = 0.15f,
                                          Func<int, string, (int Rank, float Scale)>? perSite = null)
    {
        var ad = new LoraAdapter($"lfm3-cuda-{seed}", rank, alpha, Sites.Select(s => s.Proj).ToArray());
        foreach (var (proj, _) in Sites)
            for (int layer = 0; layer < cfg.NumLayers; layer++)
            {
                if (!select(layer, proj) || Lfm3LoraSites.SiteShape(cfg, layer, proj) is not { } shape) continue;
                var rng = new Random(seed * 7919 + layer * 101 + proj.Sum(c => (int)c) % 997);
                var (sr, ss) = perSite?.Invoke(layer, proj) ?? (rank, float.NaN);
                if (sr > rank) throw new ArgumentException($"site rank {sr} exceeds the adapter rank {rank}");
                nint a = LoraAdapter.AllocAligned((long)shape.Out * sr), b = LoraAdapter.AllocAligned((long)sr * shape.In);
                for (int i = 0; i < shape.Out * sr; i++) ((float*)a)[i] = (float)(Half)((float)(rng.NextDouble() * 2 - 1) * magnitude);
                for (int i = 0; i < sr * shape.In; i++) ((float*)b)[i] = (float)(Half)((float)(rng.NextDouble() * 2 - 1) * magnitude);
                ad.AddLayerWeights(layer, proj, perSite is null ? new LoraLayerWeights(a, b, shape.In, shape.Out) : new LoraLayerWeights(a, b, shape.In, shape.Out, SiteRank: sr, SiteScale: ss));
            }
        return ad;
    }

    /// <summary>
    /// A deterministic per-site rank in {1, 2, 3, 5, 8} and scale in {0.5, the adapter default, 2, 0.25} (powers of two: the fold stays exact in F16); <paramref name="zero"/> forces scale 0 on the sites it
    /// selects. Build with <c>rank: 8, alpha: 8</c> (default scale 1).
    /// </summary>
    public static Func<int, string, (int Rank, float Scale)> MixedRankAndScale(Func<int, string, bool>? zero = null)
        => (l, proj) =>
        {
            uint h = (uint)((proj.Sum(c => (int)c) * 31 + l * 17) & 0x7FFFFFFF);
            int[] ranks = [1, 2, 3, 5, 8]; float[] scales = [0.5f, float.NaN, 2f, 0.25f];
            return (ranks[h % 5], zero is not null && zero(l, proj) ? 0f : scales[(h / 5) % 4]);
        };

    public static Func<int, string, bool> AllSites => (_, _) => true;
    public static Func<int, string, bool> OnlySite(string proj) => (_, p) => p == proj;

    /// <summary>The adapter folded into the F32 weights: <c>W += alpha / rank * A B</c> (the merged-weights oracle).</summary>
    public static Func<string, float[], float[]> MergeEdit(ModelConfig cfg, LoraAdapter ad)
    {
        return (name, values) =>
        {
            foreach (var (proj, stem) in Sites)
                for (int layer = 0; layer < cfg.NumLayers; layer++)
                {
                    if (name != $"blk.{layer}.{stem}.weight" || ad.GetLayerWeights(layer, proj) is not { } w) continue;
                    float* a = (float*)w.AHandle, b = (float*)w.BHandle;
                    ILoraAdapter site = ad; float scale = site.ScaleFor(in w); int rk = site.RankFor(in w);   // this site's own rank and scale (#2207)
                    for (int o = 0; o < w.OutputDim; o++)
                        for (int i = 0; i < w.InputDim; i++)
                        {
                            float acc = 0;
                            for (int r = 0; r < rk; r++) acc += a[o * rk + r] * b[r * w.InputDim + i];
                            values[o * w.InputDim + i] += scale * acc;
                        }
                }
            return values;
        };
    }

    /// <summary>Prefill (all rows) then one logit row per decode token through a KV cache and a caller-threaded state, on the CPU model with <paramref name="adapter"/> (null = base).</summary>
    public static float[][] CpuRows(Lfm3TransformerModel cpu, ILoraAdapter? adapter, int[] ids, int[] decode)
    {
        using var kv = new SimpleKvCache(cpu.AttentionLayerCount, cpu.Config.NumKvHeads, cpu.Config.HeadDim, ids.Length + decode.Length + 8);
        using var state = cpu.CreateSequenceState()!;
        var rows = new List<float[]>();
        float[][] Take(ITensor t) { using (t) return Enumerable.Range(0, t.Shape[0]).Select(r => Row(t, r)).ToArray(); }
        var first = ((IModel)cpu).ForwardBatch([new() { TokenIds = ids, Positions = Enumerable.Range(0, ids.Length).ToArray(), KvCache = kv, SsmState = (ISsmState)state, Adapter = adapter }], -1);
        rows.AddRange(Take(first[0]));
        for (int i = 0; i < decode.Length; i++)
        {
            var r = ((IModel)cpu).ForwardBatch([new() { TokenIds = new[] { decode[i] }, Positions = new[] { ids.Length + i }, KvCache = kv, SsmState = (ISsmState)state, Adapter = adapter }], -1);
            rows.AddRange(Take(r[0]));
        }
        return rows.ToArray();
    }

    public static float[] Row(ITensor t, int row) => new ReadOnlySpan<float>((void*)(t.DataPointer + (nint)((long)row * t.Shape[1] * 4)), t.Shape[1]).ToArray();

    public static (double RelL2, double Kl) Compare(float[] reference, float[] actual)
    {
        Assert.Equal(reference.Length, actual.Length);
        double num = 0, den = 0;
        for (int i = 0; i < reference.Length; i++) { double d = reference[i] - actual[i]; num += d * d; den += (double)reference[i] * reference[i]; }
        double[] lp = LogSoftmax(reference), lq = LogSoftmax(actual);
        double kl = 0;
        for (int i = 0; i < lp.Length; i++) kl += Math.Exp(lp[i]) * (lp[i] - lq[i]);
        return (Math.Sqrt(num / Math.Max(den, 1e-30)), kl);
    }

    /// <summary>Worst relL2 / KL over all rows of two row sets.</summary>
    public static (double RelL2, double Kl) Worst(float[][] reference, float[][] actual)
    {
        Assert.Equal(reference.Length, actual.Length);
        double rel = 0, kl = 0;
        for (int r = 0; r < reference.Length; r++) { var c = Compare(reference[r], actual[r]); rel = Math.Max(rel, c.RelL2); kl = Math.Max(kl, c.Kl); }
        return (rel, kl);
    }

    public static bool BitEqual(float[][] a, float[][] b)
    {
        if (a.Length != b.Length) return false;
        for (int r = 0; r < a.Length; r++)
        {
            if (a[r].Length != b[r].Length) return false;
            for (int i = 0; i < a[r].Length; i++) if (BitConverter.SingleToInt32Bits(a[r][i]) != BitConverter.SingleToInt32Bits(b[r][i])) return false;
        }
        return true;
    }

    private static double[] LogSoftmax(float[] x)
    {
        double max = x.Max(), sum = 0;
        foreach (float v in x) sum += Math.Exp(v - max);
        double lse = max + Math.Log(sum);
        return x.Select(v => v - lse).ToArray();
    }
}

/// <summary>A CPU LFM3 model over a synthetic GGUF written to a temp file.</summary>
internal sealed class Lfm3CpuFixtureModel : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-lfm3-cudalora-" + Guid.NewGuid().ToString("N"));
    private readonly GgufFile _gguf;
    public Lfm3TransformerModel Model { get; }
    public ModelConfig Config { get; }

    public Lfm3CpuFixtureModel(Func<string, float[], float[]>? edit = null, QuantizationType qt = QuantizationType.F32)
    {
        Directory.CreateDirectory(_dir);
        string path = Path.Combine(_dir, "m.gguf");
        File.WriteAllBytes(path, SyntheticLfm3Gguf.Build(SyntheticLfm3Gguf.Tiny, qt, edit: edit));
        _gguf = GgufFile.Open(path);
        Config = GgufModelConfigExtractor.Extract(_gguf.Metadata);
        Model = Lfm3TransformerModel.LoadFromGguf(_gguf, Config);
    }

    public void Dispose()
    {
        Model.Dispose(); _gguf.Dispose();
        try { Directory.Delete(_dir, true); } catch (IOException) { }
    }
}

/// <summary>
/// CPU-only guards for the CUDA LFM3 LoRA hooks (#2169), runnable without a GPU: the admission and capability contract, a source scan that every one of the ten contract sites has a hook in the
/// CUDA host, and substitution on the CPU oracle showing the synthetic fixture and adapters make each site class, the layer mapping and the scale observable (so the GPU mutants have something
/// to be caught by).
/// </summary>
public sealed class Lfm3CudaLoraContractTests(ITestOutputHelper output)
{
    [Fact]
    public void CudaHost_ReportsRuntimeLora_AndRefusesANullAdapterBeforeTouchingAnyDevice()
    {
        var cuda = (CudaLfm3TransformerModel)RuntimeHelpers.GetUninitializedObject(typeof(CudaLfm3TransformerModel));
        Assert.True(((IModel)cuda).SupportsRuntimeLora);
        Assert.Throws<ArgumentNullException>(() => cuda.RequireAdapterAcceptable(null!));
    }

    /// <summary>The admission the host calls (<see cref="Lfm3LoraSites.Validate"/>) accepts the full contract on the fixture and refuses a site the layer does not have, naming it.</summary>
    [Fact]
    public void Admission_AcceptsEveryContractSite_AndRefusesAnImpossibleOneByName()
    {
        using var fx = new Lfm3CpuFixtureModel();
        using var all = Lfm3LoraFixture.MakeAdapter(fx.Config, 5, 2.5f, Lfm3LoraFixture.AllSites);
        Lfm3LoraSites.Validate(all, "CudaLfm3TransformerModel", fx.Config);
        Assert.Equal(Lfm3LoraSites.AllSites.Count, all.EnumerateWeights()!.Select(e => e.Proj).Distinct().Count());
        using var bad = new LoraAdapter("bad", 2, 2f, ["q_proj"]);
        bad.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(2L * 128), LoraAdapter.AllocAligned(2L * 64), 64, 128));   // layer 0 is a conv layer
        var ex = Assert.Throws<LoraNotSupportedException>(() => Lfm3LoraSites.Validate(bad, "CudaLfm3TransformerModel", fx.Config));
        Assert.Contains("layer 0 'q_proj'", ex.Message);
    }

    /// <summary>Every site constant of the contract is passed to <c>ApplyLora</c> in the CUDA host (a new site, or a deleted hook, fails this).</summary>
    [SkippableFact]
    public void EverySiteOfTheContract_HasAHookInTheCudaHost()
    {
        string file = SourceFile();
        Skip.If(!File.Exists(file), "CUDA host sources not found");
        string src = File.ReadAllText(file);
        var consts = typeof(Lfm3LoraSites).GetFields(BindingFlags.Public | BindingFlags.Static).Where(f => f.IsLiteral && f.FieldType == typeof(string)).Select(f => f.Name).ToArray();
        Assert.Equal(10, consts.Length);
        foreach (string c in consts)
            Assert.Matches($@"ApplyLora\([^;\n]*Lfm3LoraSites\.{c}\b", src);
    }

    /// <summary>
    /// Substitution on the CPU oracle with the exact fixture and adapters the GPU tests use: skipping each site class, shifting the layer mapping, or dropping the scale each moves the
    /// logits well past the GPU parity bound, so the GPU mutants can be caught; and the adapter itself has a measurable effect.
    /// </summary>
    [Fact]
    public void FixtureAndAdapters_MakeEveryMutantClassObservable_OnTheCpuOracle()
    {
        using var fx = new Lfm3CpuFixtureModel();
        var cpu = fx.Model;
        var ids = Lfm3LoraFixture.Ids(37, fx.Config.VocabSize, 11); int[] decode = [5, 17, 3];
        using var ad = Lfm3LoraFixture.MakeAdapter(fx.Config, 4, 2f, Lfm3LoraFixture.AllSites, magnitude: 0.3f);
        var good = Lfm3LoraFixture.CpuRows(cpu, ad, ids, decode);
        var baseRows = Lfm3LoraFixture.CpuRows(cpu, null, ids, decode);
        double effect = Lfm3LoraFixture.Worst(baseRows, good).RelL2;
        output.WriteLine($"adapter effect (base vs adapter) relL2 {effect:E3}");
        Assert.True(effect > 0.05, "the adapter barely moves the CPU logits");
        const double GpuBound = 3e-3;
        foreach (var m in new[] { Lfm3TransformerModel.LoraMutantCpu.SkipConv, Lfm3TransformerModel.LoraMutantCpu.SkipAttention, Lfm3TransformerModel.LoraMutantCpu.SkipAttnGate,
                     Lfm3TransformerModel.LoraMutantCpu.SkipDense, Lfm3TransformerModel.LoraMutantCpu.WrongLayer })
        {
            cpu.LoraMut = m;
            double dev = Lfm3LoraFixture.Worst(good, Lfm3LoraFixture.CpuRows(cpu, ad, ids, decode)).RelL2;
            cpu.LoraMut = Lfm3TransformerModel.LoraMutantCpu.None;
            output.WriteLine($"{m}: relL2 vs the correct adapter run {dev:E3} (GPU parity bound {GpuBound:E1})");
            Assert.True(dev > 10 * GpuBound, $"{m} would not be caught: {dev:E3}");
        }
        using var wrongScale = Lfm3LoraFixture.MakeAdapter(fx.Config, 4, 4f, Lfm3LoraFixture.AllSites, magnitude: 0.3f);   // alpha / rank 1 instead of 0.5: the DropScale mutant
        double scaleDev = Lfm3LoraFixture.Worst(good, Lfm3LoraFixture.CpuRows(cpu, wrongScale, ids, decode)).RelL2;
        output.WriteLine($"DropScale: relL2 {scaleDev:E3}");
        Assert.True(scaleDev > 10 * GpuBound);
    }

    public static IEnumerable<object[]> SiteRanks() => Lfm3LoraFixture.Sites.SelectMany(s => new[] { 3, 17 }.Select(r => new object[] { s.Proj, r, 0.15f }))
        .Concat(new[] { 1, 5, 48 }.Select(r => new object[] { "all", r, r > 8 ? 0.06f : 0.15f }));

    /// <summary>Every (site, rank) the GPU parity theories use moves the CPU oracle's logits by well over their bound, so those theories cannot pass vacuously.</summary>
    [Theory]
    [MemberData(nameof(SiteRanks))]
    public void EveryGpuTheoryCase_HasAMeasurableEffect_OnTheCpuOracle(string site, int rank, float magnitude)
    {
        using var fx = new Lfm3CpuFixtureModel();
        var ids = Lfm3LoraFixture.Ids(37, fx.Config.VocabSize, 11); int[] decode = [5, 17, 3, 29, 41, 7];
        using var ad = Lfm3LoraFixture.MakeAdapter(fx.Config, rank, rank * 0.5f, site == "all" ? Lfm3LoraFixture.AllSites : Lfm3LoraFixture.OnlySite(site), magnitude: magnitude);
        double effect = Lfm3LoraFixture.Worst(Lfm3LoraFixture.CpuRows(fx.Model, null, ids, decode), Lfm3LoraFixture.CpuRows(fx.Model, ad, ids, decode)).RelL2;
        output.WriteLine($"{site} rank {rank}: effect relL2 {effect:E3} (GPU bound 3e-3, required > 3e-2)");
        Assert.True(effect > 3e-2, $"{site} rank {rank}: effect {effect:E3} is too small for the GPU parity bound to mean anything");
    }

    /// <summary>The merged-weights oracle itself works: the CPU runtime adapter equals the same adapter folded into the F32 weights (so the GPU tests compare against a trustworthy reference).</summary>
    [Fact]
    public void CpuRuntimeLora_EqualsMergedWeights_OnTheGpuTestFixture()
    {
        using var baseFx = new Lfm3CpuFixtureModel();
        using var ad = Lfm3LoraFixture.MakeAdapter(baseFx.Config, 5, 2.5f, Lfm3LoraFixture.AllSites);
        using var merged = new Lfm3CpuFixtureModel(Lfm3LoraFixture.MergeEdit(baseFx.Config, ad));
        var ids = Lfm3LoraFixture.Ids(37, baseFx.Config.VocabSize, 11); int[] decode = [5, 17, 3];
        var (rel, kl) = Lfm3LoraFixture.Worst(Lfm3LoraFixture.CpuRows(merged.Model, null, ids, decode), Lfm3LoraFixture.CpuRows(baseFx.Model, ad, ids, decode));
        output.WriteLine($"CPU runtime vs merged: relL2 {rel:E3}, KL {kl:E3}");
        Assert.True(rel < 1e-4 && kl < 1e-6);
    }

    /// <summary>The per-site oracle works: the CPU runtime adapter at mixed per-site ranks and scales equals the same adapter folded into the F32 weights, and its effect is well above the GPU bound (#2207).</summary>
    [Fact]
    public void CpuRuntimeLora_PerSiteRankAndScale_EqualsMergedWeights_WithAMeasurableEffect()
    {
        using var baseFx = new Lfm3CpuFixtureModel();
        using var ad = Lfm3LoraFixture.MakeAdapter(baseFx.Config, 8, 8f, Lfm3LoraFixture.AllSites, perSite: Lfm3LoraFixture.MixedRankAndScale());
        ILoraAdapter view = ad;
        Assert.True(ad.EnumerateWeights()!.Select(e => view.RankFor(in e.Weights)).Distinct().Count() >= 4, "the fixture must exercise several ranks");
        using var merged = new Lfm3CpuFixtureModel(Lfm3LoraFixture.MergeEdit(baseFx.Config, ad));
        var ids = Lfm3LoraFixture.Ids(37, baseFx.Config.VocabSize, 11); int[] decode = [5, 17, 3];
        var (rel, kl) = Lfm3LoraFixture.Worst(Lfm3LoraFixture.CpuRows(merged.Model, null, ids, decode), Lfm3LoraFixture.CpuRows(baseFx.Model, ad, ids, decode));
        double effect = Lfm3LoraFixture.Worst(Lfm3LoraFixture.CpuRows(baseFx.Model, null, ids, decode), Lfm3LoraFixture.CpuRows(baseFx.Model, ad, ids, decode)).RelL2;
        output.WriteLine($"per-site CPU runtime vs merged: relL2 {rel:E3}, KL {kl:E3}; effect {effect:E3}");
        Assert.True(rel < 1e-4 && kl < 1e-6);
        Assert.True(effect > 3e-2, $"effect {effect:E3} is too small for the GPU parity bound to mean anything");
    }

    private static string SourceFile([CallerFilePath] string here = "")
        => Path.GetFullPath(Path.Combine(Path.GetDirectoryName(here)!, "..", "..", "..", "..", "src", "DotLLM.Cuda", "Architectures", "CudaLfm3TransformerModel.cs"));
}
