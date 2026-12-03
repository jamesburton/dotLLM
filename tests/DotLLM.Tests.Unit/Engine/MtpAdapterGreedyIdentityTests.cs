using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.Samplers;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;
using static DotLLM.Tests.Unit.Engine.RecurrentPrefixMtpHarness;
using LoraAdapter = DotLLM.Core.Lora.LoraAdapter;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// MTP self-speculation under a LoRA adapter (#2143). It used to be switched off whenever an adapter was active, because the verify
/// forwards carried none. They now carry it: the target the drafts are verified against is the adapter-applied model, the MTP head stays the
/// base head (it drafts from the adapter-applied trunk's hidden state), so greedy output under an adapter is IDENTICAL with drafting on and
/// off, and MTP engages. Synthetic Qwen3.5 hybrid (GDN + attention, with an MTP head), CPU, deterministic.
/// </summary>
public sealed class MtpAdapterGreedyIdentityTests : IDisposable
{
    private readonly string _scratch = Directory.CreateTempSubdirectory("dotllm-mtp-adapter-").FullName;
    private readonly ITestOutputHelper _out;

    public MtpAdapterGreedyIdentityTests(ITestOutputHelper output) => _out = output;

    public void Dispose()
    {
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
    }

    /// <summary>A deterministic rank-3 adapter over every adaptable site of the synthetic hybrid, strong enough to change greedy decoding.</summary>
    private static unsafe LoraAdapter BuildAdapter(ModelConfig cfg, string name, int seed, float alpha = 24f, int rank = 3, float amp = 0.3f)
    {
        var rng = new Random(seed);
        var kinds = cfg.HybridLayout!.LayerKind;
        var g = cfg.GdnConfig!.Value;
        int hidden = cfg.HiddenSize, inter = cfg.IntermediateSize;
        var adapter = new LoraAdapter(name, rank, alpha, ["q_proj"]);
        void Add(int layer, string proj, int inDim, int outDim)
        {
            nint b = LoraAdapter.AllocAligned((long)inDim * rank);
            nint a = LoraAdapter.AllocAligned((long)rank * outDim);
            var bs = new Span<float>((void*)b, inDim * rank);
            var asp = new Span<float>((void*)a, rank * outDim);
            for (int i = 0; i < bs.Length; i++) bs[i] = (float)((rng.NextDouble() * 2 - 1) * amp);
            for (int i = 0; i < asp.Length; i++) asp[i] = (float)((rng.NextDouble() * 2 - 1) * amp);
            adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inDim, outDim));
        }
        for (int l = 0; l < cfg.NumLayers; l++)
        {
            if (kinds[l] == HybridLayerKind.GatedDeltaNet)
            {
                int vDim = g.NVHead * g.DState;
                Add(l, "in_proj_qkv", hidden, (2 * g.NKHead + g.NVHead) * g.DState);
                Add(l, "in_proj_z", hidden, vDim);
                Add(l, "in_proj_a", hidden, g.NVHead);
                Add(l, "in_proj_b", hidden, g.NVHead);
                Add(l, "out_proj", vDim, hidden);
            }
            else
            {
                int qOut = cfg.NumAttentionHeads * cfg.GetLayerHeadDim(l);
                int kvOut = cfg.GetLayerKvHeads(l) * cfg.GetLayerHeadDim(l);
                Add(l, "q_proj", hidden, 2 * qOut);
                Add(l, "k_proj", hidden, kvOut);
                Add(l, "v_proj", hidden, kvOut);
                Add(l, "o_proj", qOut, hidden);
            }
            Add(l, "gate_proj", hidden, inter);
            Add(l, "up_proj", hidden, inter);
            Add(l, "down_proj", inter, hidden);
        }
        return adapter;
    }

    private (Qwen3HybridDenseTransformerModel Model, GgufFile Gguf, ModelConfig Config) Load(string name, int contextLength = 512)
    {
        var gguf = GgufFile.Open(SyntheticQwen35HybridDenseMtpGguf.Write(Path.Combine(_scratch, name), withMtp: true, contextLength: contextLength));
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        return ((Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config), gguf, config);
    }

    private static TextGenerator Gen(Qwen3HybridDenseTransformerModel model, bool mtp)
        => new(model, new TokenIdsTokenizer(model.Config.VocabSize),
            (cfg, size) => new SimpleKvCache(model.AttentionLayerCount, cfg.NumKvHeads, cfg.HeadDim, size), mtpEnabled: mtp, speculativeCandidates: 3);

    private static InferenceOptions Opts(int max = 40) => new() { Temperature = 0f, RepetitionPenalty = 1f, MaxTokens = max };

    /// <summary>
    /// The core gate: greedy tokens under an adapter are identical with MTP on and off (the plain run is the adapter-applied reference), MTP really engaged on the
    /// adapter request (drafts were made AND some accepted), the adapter changes the output (so the identity is not a base-equals-base accident), and the same
    /// holds on the streaming path.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task GreedyUnderAdapter_MtpOn_EqualsMtpOff_AndMtpEngages(bool streaming)
    {
        var (m1, g1, c1) = Load("a.gguf"); using var _1 = g1; using var __1 = m1;
        var (m2, g2, c2) = Load("b.gguf"); using var _2 = g2; using var __2 = m2;
        var (m3, g3, c3) = Load("c.gguf"); using var _3 = g3; using var __3 = m3;
        using var adapter = BuildAdapter(c1, "style", seed: 5);
        Assert.True(m1.SupportsMtpWithAdapter);
        string prompt = Csv(MtpLongContextHarness.Prompt(24, c1.VocabSize));

        async Task<(int[] Ids, InferenceTimings T)> Run(Qwen3HybridDenseTransformerModel m, bool mtp, ILoraAdapter? a)
        {
            var gen = Gen(m, mtp);
            if (!streaming)
            {
                var r = gen.Generate(prompt, Opts(), adapter: a);
                return (r.GeneratedTokenIds, r.Timings);
            }
            var ids = new List<int>(); InferenceTimings? last = null;
            await foreach (var t in gen.GenerateStreamingTokensAsync(prompt, Opts(), adapter: a)) { ids.Add(t.TokenId); last = t.Timings ?? last; }
            return (ids.ToArray(), last!.Value);
        }

        var (plainAdapter, _) = await Run(m1, mtp: false, adapter);
        var (mtpAdapter, mtpTimings) = await Run(m2, mtp: true, adapter);
        var (plainBase, _) = await Run(m3, mtp: false, null);
        _out.WriteLine($"plain+adapter=[{string.Join(",", plainAdapter)}]\nmtp  +adapter=[{string.Join(",", mtpAdapter)}]\nplain base   =[{string.Join(",", plainBase)}]");
        _out.WriteLine($"drafts={mtpTimings.SpeculativeDraftTokens} accepted={mtpTimings.SpeculativeAcceptedTokens}");

        Assert.NotEqual(plainBase, plainAdapter);                    // the adapter acts
        Assert.Equal(plainAdapter, mtpAdapter);                      // drafting does not change the adapter-applied greedy output
        Assert.True(mtpTimings.SpeculativeDraftTokens > 0, "MTP must engage under an adapter (it was switched off)");
    }

    /// <summary>
    /// Decoder level, with rejections: <c>DraftAndVerify(adapter)</c> reproduces plain greedy decode of the adapter-applied model across rounds that reject
    /// drafts (so the recurrent checkpoint / replay path carries the adapter too). The mutant (verify against the base model, i.e. the adapter dropped) must
    /// diverge from that reference, which is what shows this comparison can fail.
    /// </summary>
    [Fact]
    public void DraftAndVerify_UnderAdapter_MatchesPlainAdapterGreedy_AcrossRejections_AndDroppingTheAdapterDiverges()
    {
        const int start = 3, total = 14, k = 3;
        var (pm, pg, pc) = Load("plain.gguf"); using var _p = pg; using var __p = pm;
        using var adapter = BuildAdapter(pc, "style", seed: 5);
        List<int> plain = PlainGreedy(pm, pc, adapter, start, total);

        List<int> Speculative(string file, bool dropAdapter, out int rejections, out int drafted)
        {
            var (m, g, c) = Load(file); using var _g = g; using var _m = m;
            var decoder = new MtpSpeculativeDecoder(greedy: true);
            var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 0f });
            var ids = new List<int> { start };
            using var kv = new SimpleKvCache(m.AttentionLayerCount, c.NumKvHeads, c.HeadDim, c.MaxSequenceLength);
            using var mtp = m.CreateMtpState()!;
            int pos = 0; rejections = 0; drafted = 0;
            Span<int> buf = stackalloc int[k + 1];
            int guard = 0;
            while (ids.Count - 1 < total && guard++ < total * 4)
            {
                var res = decoder.DraftAndVerify(m, kv, mtp, pipeline, ids, null, pos, c.VocabSize, k, buf, allowZeroDraft: false, adapter: dropAdapter ? null : adapter);
                Assert.True(res.AcceptedCount > 0);
                drafted += res.DraftedCount;
                if (res.AcceptedCount <= res.DraftedCount) rejections++;
                for (int i = 0; i < res.AcceptedCount && ids.Count - 1 < total; i++) ids.Add(buf[i]);
                pos += res.AcceptedCount;
            }
            return ids.Take(total + 1).ToList();
        }

        var spec = Speculative("spec.gguf", dropAdapter: false, out int rej, out int drafted);
        var mutant = Speculative("mutant.gguf", dropAdapter: true, out _, out _);
        _out.WriteLine($"plain  =[{string.Join(",", plain)}]\nspec   =[{string.Join(",", spec)}]\nmutant =[{string.Join(",", mutant)}]  rejections={rej} drafted={drafted}");
        Assert.True(rej > 0, "no rejection round occurred: the rollback-under-adapter path was not exercised");
        Assert.True(drafted > 0);
        Assert.Equal(plain, spec);
        Assert.NotEqual(plain, mutant);   // verifying against the base model is detectably wrong
    }

    private static List<int> PlainGreedy(Qwen3HybridDenseTransformerModel m, ModelConfig c, ILoraAdapter adapter, int start, int total)
    {
        using var kv = new SimpleKvCache(m.AttentionLayerCount, c.NumKvHeads, c.HeadDim, c.MaxSequenceLength);
        var seq = new List<int> { start };
        int token = start;
        for (int pos = 0; pos < total; pos++)
        {
            using ITensor logits = m.Forward([token], [pos], -1, kv, adapter);
            int best = 0;
            unsafe
            {
                var span = new ReadOnlySpan<float>((void*)logits.DataPointer, c.VocabSize);
                for (int i = 1; i < span.Length; i++) if (span[i] > span[best]) best = i;
            }
            seq.Add(best);
            token = best;
        }
        return seq;
    }

    /// <summary>
    /// Prompt-lookup speculation under an adapter (#2143; it was blocked): the n-gram drafts are verified against the adapter-applied target, so greedy output is
    /// identical to plain decode with that adapter, and lookup engages (drafts were made) on a repetitive prompt.
    /// </summary>
    [Fact]
    public void PromptLookup_UnderAdapter_EqualsPlain_AndEngages()
    {
        var (m1, g1, c1) = Load("pl1.gguf"); using var _1 = g1; using var __1 = m1;
        var (m2, g2, c2) = Load("pl2.gguf"); using var _2 = g2; using var __2 = m2;
        using var adapter = BuildAdapter(c1, "style", seed: 5);
        // A short period repeated: every suffix has an earlier occurrence, so the n-gram index hits from the first round.
        string prompt = Csv(Enumerable.Range(0, 30).Select(i => 2 + i % 4).ToArray());

        var plain = new TextGenerator(m1, new TokenIdsTokenizer(c1.VocabSize),
            (cfg, size) => new SimpleKvCache(m1.AttentionLayerCount, cfg.NumKvHeads, cfg.HeadDim, size), mtpEnabled: false)
            .Generate(prompt, Opts(), adapter: adapter);
        var lookup = new TextGenerator(m2, new TokenIdsTokenizer(c2.VocabSize),
            (cfg, size) => new SimpleKvCache(m2.AttentionLayerCount, cfg.NumKvHeads, cfg.HeadDim, size), mtpEnabled: false,
            promptLookup: new PromptLookupOptions(DraftTokens: 4, MaxNgram: 3, MinNgram: 1))
            .Generate(prompt, Opts(), adapter: adapter);
        _out.WriteLine($"plain =[{string.Join(",", plain.GeneratedTokenIds)}] lookup=[{string.Join(",", lookup.GeneratedTokenIds)}] drafts={lookup.Timings.SpeculativeDraftTokens} accepted={lookup.Timings.SpeculativeAcceptedTokens}");
        Assert.Equal(plain.GeneratedTokenIds, lookup.GeneratedTokenIds);
        Assert.True(lookup.Timings.SpeculativeDraftTokens > 0, "prompt lookup must engage under an adapter (it was blocked)");
    }
}
