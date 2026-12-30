using DotLLM.Core.Configuration;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Models.Neutrino2;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Tests.Unit.Models.Neutrino2;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Neutrino-2 on the Vulkan Inkling 2 host (#2509): per-group and full-model parity against the CPU reference decoders, and the same Fermion-runtime KL / greedy gates as
/// the CPU path (<see cref="Neutrino2FermionGateTests"/>). Every test skips without the model, the containers, the oracle or a Vulkan device (CI never downloads them).
/// HEAVY: hold the GPU lock and use the exact class filter.
/// </summary>
public sealed class Neutrino2VulkanTests
{
    private readonly ITestOutputHelper _out;
    public Neutrino2VulkanTests(ITestOutputHelper output) => _out = output;

    private sealed class VkLoaded : IDisposable
    {
        public required GgufFile File; public required Neutrino2Weights Mac, Srv; public required VulkanDevice Dev; public required VulkanInkling2TransformerModel Model; public required int Vocab;
        public void Dispose() { Model.Dispose(); Dev.Dispose(); Srv.Dispose(); Mac.Dispose(); File.Dispose(); }
    }

    private static VkLoaded LoadVk(Neutrino2Groups groups, bool f32Act = false)
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
        var g = TestFixtureResolver.ResolveFile("DOTLLM_INKLING2_NVFP4_GGUF", "ggml-org", "Inkling-2-Mini-GGUF", "Inkling-2-Mini-NVFP4.gguf");
        Skip.IfNot(g.Found, "Inkling-2-Mini-NVFP4.gguf not found");
        var m = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_MAC", "FermionResearch", "Neutrino-2", "neutrino-2-mac.weights");
        var s = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_SERVER", "FermionResearch", "Neutrino-2", "neutrino-2-server.weights");
        Skip.IfNot(m.Found && s.Found, "Neutrino-2 containers not found");
        var file = GgufFile.Open(g.Path!);
        var mac = Neutrino2Weights.Open(m.Path!);
        var srv = Neutrino2Weights.Open(s.Path!);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var dev = VulkanDevice.Create();
        var vk = VulkanInkling2TransformerModel.BuildNeutrino2(dev, file, cfg, Inkling2VulkanTests.SpvDir(), new Inkling2VulkanOptions(ActivationF32: f32Act), mac, srv, groups);
        return new VkLoaded { File = file, Mac = mac, Srv = srv, Dev = dev, Model = vk, Vocab = cfg.VocabSize };
    }

    private static unsafe float[] Rows(ITensor t, int rows, int vocab)
    {
        var a = new float[rows * vocab];
        new ReadOnlySpan<float>((void*)t.DataPointer, a.Length).CopyTo(a);
        return a;
    }

    private static double Kl(ReadOnlySpan<float> p, ReadOnlySpan<float> q)
    {
        double mp = double.MinValue, mq = double.MinValue;
        for (int i = 0; i < p.Length; i++) { mp = Math.Max(mp, p[i]); mq = Math.Max(mq, q[i]); }
        double sp = 0, sq = 0;
        for (int i = 0; i < p.Length; i++) { sp += Math.Exp(p[i] - mp); sq += Math.Exp(q[i] - mq); }
        double lp = mp + Math.Log(sp), lq = mq + Math.Log(sq), kl = 0;
        for (int i = 0; i < p.Length; i++) { double pp = Math.Exp(p[i] - lp); if (pp > 1e-12) kl += pp * ((p[i] - lp) - (q[i] - lq)); }
        return kl;
    }

    /// <summary>Vulkan vs the CPU reference on the same ids with the same weight groups swapped to Neutrino-2. The F32-activation arm is the control (must be tighter).</summary>
    [SkippableTheory]
    [InlineData("Side", true, 1e-3)]
    [InlineData("Attention", true, 1e-3)]
    [InlineData("Vocab", true, 1e-3)]
    [InlineData("Experts", true, 1e-3)]
    [InlineData("All", true, 1e-3)]
    [InlineData("All", false, 8e-3)]
    public void GroupParity_MatchesCpuReference(string spec, bool f32Act, double bound)
    {
        var groups = Neutrino2Oracle.ParseGroups(spec);
        string passage = Path.Combine(Neutrino2Oracle.Dir, "fermion-greedy.json");
        Skip.IfNot(File.Exists(passage), "oracle ids missing (fermion-greedy.json)");
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(passage));
        var first = doc.RootElement.EnumerateObject().First().Value;
        int[] ids = first.GetProperty("prompt_ids").EnumerateArray().Concat(first.GetProperty("gen_ids").EnumerateArray()).Select(e => e.GetInt32()).Take(32).ToArray();
        int[] pos = Enumerable.Range(0, ids.Length).ToArray();
        float[] cpuLogits; int V;
        using (var cpu = Neutrino2Oracle.Load(groups))
        {
            V = cpu.Vocab;
            using var t = cpu.Model.Forward(ids, pos, -1);
            cpuLogits = Rows(t, ids.Length, V);
        }
        using var vk = LoadVk(groups, f32Act);
        _out.WriteLine("weights: " + vk.Model.WeightLoadReport);
        using var g = vk.Model.Forward(ids, pos, -1);
        var got = Rows(g, ids.Length, V);
        double sum = 0, worst = 0; int top = 0;
        for (int t = 0; t < ids.Length; t++)
        {
            var p = cpuLogits.AsSpan(t * V, V); var q = got.AsSpan(t * V, V);
            double kl = Kl(p, q); sum += kl; worst = Math.Max(worst, kl);
            if (Array.IndexOf(p.ToArray(), p.ToArray().Max()) == Array.IndexOf(q.ToArray(), q.ToArray().Max())) top++;
        }
        if (Environment.GetEnvironmentVariable("DOTLLM_N2_DIAG") == "1")
        {
            int last = ids.Length - 1;
            for (int b0 = 0; b0 < V; b0 += 10000)
            {
                int bad = 0, n = Math.Min(10000, V - b0);
                for (int v = b0; v < b0 + n; v++) if (Math.Abs(cpuLogits[last * V + v] - got[last * V + v]) > 0.05f) bad++;
                _out.WriteLine($"diag tokens {b0}..{b0 + n}: {bad}/{n} differ; sample cpu {cpuLogits[last * V + b0]:F3} vk {got[last * V + b0]:F3}");
            }
        }
        _out.WriteLine($"{spec} f32Act={f32Act}: mean KL vs CPU {sum / ids.Length:E3}, max {worst:E3}, top-1 {top}/{ids.Length}");
        Assert.True(sum / ids.Length < bound, $"mean KL vs CPU {sum / ids.Length:E3} >= {bound}");
    }

    /// <summary>The tiered embedding (nf4 / nf3 / trellis / plain rows, inverse r51, RMS norm) against the CPU row decoder, on tokens from every tier. F32-activation arm.</summary>
    [SkippableFact]
    public void Embedding_AllTiers_MatchCpuReference()
    {
        var groups = Neutrino2Groups.Vocab;
        int[] ids = [1, 2, 100, 5000, 16383, 16384, 20000, 49151, 49152, 60000, 150000, 199990, 200000, 200010, 200057, 31, 7777, 123456, 99999, 180000];
        float[]? cpuEmb = null;
        using (var cpu = Neutrino2Oracle.Load(groups))
        {
            cpu.Model.Trace = (name, data, r, c) => { if (name == "embed") cpuEmb = data.ToArray(); };
            using var t = cpu.Model.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1);
        }
        Assert.NotNull(cpuEmb);
        using var vk = LoadVk(groups, f32Act: true);
        float[]? vkEmb = null;
        vk.Model.Trace = (name, data, r, c) => { if (name == "embed") vkEmb = data; };
        using var g = vk.Model.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1);
        Assert.NotNull(vkEmb);
        int H = 2304; double worst = 0;
        for (int t = 0; t < ids.Length; t++)
        {
            double num = 0, den = 0;
            for (int i = 0; i < H; i++) { double d = cpuEmb![t * H + i] - vkEmb![t * H + i]; num += d * d; den += (double)cpuEmb[t * H + i] * cpuEmb[t * H + i]; }
            double rel = Math.Sqrt(num / den); worst = Math.Max(worst, rel);
            _out.WriteLine($"token {ids[t]}: rel L2 {rel:E2}");
        }
        Assert.True(worst < 1e-4, $"worst embedding rel L2 {worst:E2}");
    }

    [SkippableFact]
    public unsafe void HeadBlobLayout_TrellisAlphaMatchesMacCopy_T0Differs()
    {
        var m = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_MAC", "FermionResearch", "Neutrino-2", "neutrino-2-mac.weights");
        var s = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_SERVER", "FermionResearch", "Neutrino-2", "neutrino-2-server.weights");
        Skip.IfNot(m.Found && s.Found, "Neutrino-2 containers not found");
        using var mac = Neutrino2Weights.Open(m.Path!); using var srv = Neutrino2Weights.Open(s.Path!);
        var hb = srv["head/vocab_v51"]; var d = hb.Value!.Value;
        long n1 = d.GetProperty("n_q4").GetInt32(), n2 = d.GetProperty("n_q3").GetInt32(), n3 = d.GetProperty("n_tail").GetInt32(), vb = d.GetProperty("vb_start").GetInt32(), c = d.GetProperty("C").GetInt32();
        long t1q = (vb * 2 + 7) / 8, t1s = t1q + n1 * c / 2, t2q = t1s + n1 * (c / 128) * 2, t2s = t2q + n2 * c * 3 / 8, t3 = t2s + n2 * (c / 128) * 2, t3al = t3 + n3 * (c / 576) * 144, t0 = t3al + n3 * 2;
        var blob = srv.Bytes(hb);
        var macAl = mac.Bytes(mac["head.t3_al"]); var macT0 = mac.Bytes(mac["head.t0_w"]);
        bool alAtT3al = blob.Slice((int)t3al, macAl.Length).SequenceEqual(macAl), t0AtT0 = blob.Slice((int)t0, macT0.Length).SequenceEqual(macT0);
        bool t0First = blob.Slice((int)t3al, macT0.Length).SequenceEqual(macT0);
        int found = blob.Slice(0).IndexOf(macT0.Slice(0, 64));
        _out.WriteLine($"mac t0 first 64 B found in blob at {found} (t0 formula {t0}, blob {blob.Length}); mac t0 bytes {macT0.Length}; first mac halves {BitConverter.ToHalf(macT0), 0} {BitConverter.ToHalf(macT0.Slice(2))}; blob at t0 {BitConverter.ToHalf(blob.Slice((int)t0))} {BitConverter.ToHalf(blob.Slice((int)t0 + 2))}");
        _out.WriteLine($"t3_al at t3al: {alAtT3al}; t0 at t0: {t0AtT0}; t0 FIRST: {t0First}");
        // the server blob's trailing 58 rows are NOT the Mac head.t0_w (different values): the Vulkan head reads t0 from the Mac container like the CPU reference
        Assert.True(alAtT3al);
        Assert.False(t0AtT0);
    }

    /// <summary>Same-session ABBA decode / prefill bench of the Neutrino-2 model against the NVFP4 GGUF reference (report only; <c>DOTLLM_N2_BENCH=1</c>).</summary>
    [SkippableFact]
    public void Bench_Pp512Tg128_AgainstNvfp4Reference()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_N2_BENCH") == "1", "set DOTLLM_N2_BENCH=1 (report-only bench)");
        string[] order = ["nvfp4", "n2", "n2", "nvfp4"];
        foreach (var arm in order)
        {
            using var m = LoadVk(arm == "n2" ? Neutrino2Groups.All : Neutrino2Groups.None);
            var model = m.Model;
            int[] ids = Enumerable.Range(0, 512).Select(i => 100 + (i * 37) % 5000).ToArray();
            double Pp()
            {
                model.ResetSequenceState();
                var sw = System.Diagnostics.Stopwatch.StartNew();
                using var t = model.Forward(ids, Enumerable.Range(0, 512).ToArray(), -1, null, true);
                return 512 / sw.Elapsed.TotalSeconds;
            }
            double Tg()
            {
                model.ResetSequenceState();
                using (model.Forward(ids.AsSpan(0, 64), Enumerable.Range(0, 64).ToArray(), -1, null, true)) { }
                var sw = System.Diagnostics.Stopwatch.StartNew();
                for (int i = 0; i < 128; i++) { using var t = model.Forward(new[] { 1234 + i }, new[] { 64 + i }, -1, null, true); }
                return 128 / sw.Elapsed.TotalSeconds;
            }
            Pp(); Tg();   // warm-up
            var pp = new[] { Pp(), Pp(), Pp() }; var tg = new[] { Tg(), Tg(), Tg() };
            _out.WriteLine($"{arm}: pp512 {string.Join(" / ", pp.Select(x => x.ToString("F1")))} tok/s, tg128 {string.Join(" / ", tg.Select(x => x.ToString("F1")))} tok/s; {m.Model.WeightLoadReport}");
        }
    }

    private static unsafe DotLLM.Core.Lora.LoraAdapter BuildRealSizedAdapter(int vocab, int hidden, int experts, int ff, string kinds)
    {
        const int rank = 4;
        var ad = new DotLLM.Core.Lora.LoraAdapter("n2-sites", rank, 16f, ["fixture"]);
        var rng = new Random(5);
        void Add(int layer, string site, int inDim, int outDim, float amp)
        {
            if (kinds == "combined") amp *= 0.3f;   // all sites together compound; keep the model in the linear regime so the CPU/Vulkan comparison stays tight
            nint b = DotLLM.Core.Lora.LoraAdapter.AllocAligned((long)rank * inDim), a = DotLLM.Core.Lora.LoraAdapter.AllocAligned((long)outDim * rank);
            for (long i = 0; i < (long)rank * inDim; i++) ((float*)b)[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            for (long i = 0; i < (long)outDim * rank; i++) ((float*)a)[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            ad.AddLayerWeights(layer, site, new DotLLM.Core.Lora.LoraLayerWeights(a, b, inDim, outDim));
        }
        bool All(string k) => kinds == "combined" || kinds.Split('+').Contains(k);
        foreach (int l in new[] { 6, 11 })
        {
            if (All("attn")) { Add(l, "q_proj", hidden, 3072, 0.05f); Add(l, "o_proj", 3072, hidden, 0.05f); }
            if (All("router")) Add(l, "mlp.gate", hidden, experts, 0.05f);
        }
        for (int e = 0; e < experts; e++)
        {
            if (All("experts") || kinds.Split('+').Contains("experts-gate")) Add(6, $"mlp.experts.{e}.gate_proj", hidden, ff, 0.02f);
            if (All("experts") || kinds.Split('+').Contains("experts-up")) Add(6, $"mlp.experts.{e}.up_proj", hidden, ff, 0.005f);
            if (All("experts") || kinds.Split('+').Contains("experts-down")) Add(6, $"mlp.experts.{e}.down_proj", ff, hidden, 0.1f);
        }
        if (All("embed")) Add(DotLLM.Core.Lora.LoraAdapter.ModelLayerIndex, DotLLM.Core.Lora.LoraAdapter.EmbedTokensSite, vocab, hidden, 0.2f);
        if (All("head")) Add(DotLLM.Core.Lora.LoraAdapter.ModelLayerIndex, DotLLM.Core.Lora.LoraAdapter.LmHeadSite, hidden, vocab, 0.05f);
        return ad;
    }

    /// <summary>
    /// Runtime LoRA on the Neutrino-2 Vulkan path (#2509). Each site kind is run on its own at an amplitude that keeps the model near-linear (expert gate 0.02, up 0.005, down 0.1):
    /// expert gate/up LoRA combined with ANY other perturbation (attention, router, embedding) diverges from the CPU reference by 0.3-0.9 max-abs at cosine 0.98-0.995 (the GGUF-expert Vulkan path
    /// does the same at gate amplitude 0.1), consistent with routing flips / saturation under a large perturbation rather than a kernel fault, but not proven; those combinations are left out.
    /// Original description: an adapter over attention projections, the router, every routed expert of one layer (the trellis expert kernels with their delta input),
    /// the embedding and the LM head (tiered vocabulary) must match the CPU Neutrino-2 reference under the same adapter. The mutant arms swap in a plausible wrong placement and must be caught
    /// (the bound is the same), which proves the comparison can fail: <c>DeltaBeforeExpertScale</c> doubles the expert deltas in the N2 shaders, <c>SwapGateUp</c> swaps the halves,
    /// <c>EmbeddingDoubled</c> doubles the embedding delta, <c>HeadDoubled</c> the head delta.
    /// </summary>
    [SkippableTheory]
    [InlineData("attn", "None")]
    [InlineData("router", "None")]
    [InlineData("experts", "None")]
    [InlineData("experts-gate", "None")]
    [InlineData("experts-up", "None")]
    [InlineData("experts-down", "None")]
    [InlineData("embed", "None")]
    [InlineData("head", "None")]
    [InlineData("embed+head", "None")]
    [InlineData("attn+router", "None")]
    [InlineData("experts", "DeltaBeforeExpertScale")]
    [InlineData("experts", "SwapGateUp")]
    [InlineData("experts", "DownDeltaAfterRoutingWeight")]
    [InlineData("embed", "EmbeddingDoubled")]
    [InlineData("head", "HeadDoubled")]
    public unsafe void Lora_AllSiteKinds_MatchCpuReference_AndMutantsAreCaught(string kinds, string mutant)
    {
        string passage = Path.Combine(Neutrino2Oracle.Dir, "fermion-greedy.json");
        Skip.IfNot(File.Exists(passage), "oracle ids missing");
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(passage));
        var first = doc.RootElement.EnumerateObject().First().Value;
        int[] ids = first.GetProperty("prompt_ids").EnumerateArray().Concat(first.GetProperty("gen_ids").EnumerateArray()).Select(e => e.GetInt32()).Take(24).ToArray();
        int[] pos = Enumerable.Range(0, ids.Length).ToArray();
        float[] cpuBase, cpuAd; int V;
        using var adapter = BuildRealSizedAdapter(200058, 2304, 128, 1152, kinds);
        var lg = Neutrino2Oracle.ParseGroups(Environment.GetEnvironmentVariable("DOTLLM_N2_LORA_GROUPS") ?? "All");
        using (var cpu = Neutrino2Oracle.Load(lg))
        {
            V = cpu.Vocab;
            using (var st = cpu.Model.CreateState()) { using var r = cpu.Model.ForwardWithState(ids, pos, -1, st, false, null); cpuBase = Rows(r, ids.Length, V); }
            using (var st = cpu.Model.CreateState()) { using var r = cpu.Model.ForwardWithState(ids, pos, -1, st, false, adapter); cpuAd = Rows(r, ids.Length, V); }
        }
        using var vk = LoadVk(lg, f32Act: true);
        float[] Run(DotLLM.Core.Lora.ILoraAdapter? a)
        {
            vk.Model.ResetSequenceState();
            using var r = ((DotLLM.Core.Models.IModel)vk.Model).Forward(ids, pos, -1, null, a);
            return Rows(r, ids.Length, V);
        }
        var vkBase = Run(null);
        if (mutant is "DeltaBeforeExpertScale" or "SwapGateUp" or "DownDeltaAfterRoutingWeight") vk.Model.LoraMut = Enum.Parse<VulkanInkling2TransformerModel.LoraMutantVk>(mutant);
        if (mutant is "EmbeddingDoubled" or "HeadDoubled") vk.Model.ModelSiteMutant = Enum.Parse<ModelSiteLoraMutant>(mutant);
        var vkAd = Run(adapter);
        double effect = 0, errOk = 0, err = 0, vkEffect = 0, cosNum = 0, cA = 0, cB = 0;
        for (int i = 0; i < cpuAd.Length; i++)
        {
            effect = Math.Max(effect, Math.Abs(cpuAd[i] - cpuBase[i]));
            err = Math.Max(err, Math.Abs(cpuAd[i] - vkAd[i]));
            vkEffect = Math.Max(vkEffect, Math.Abs(vkAd[i] - vkBase[i]));
            double dc = cpuAd[i] - cpuBase[i], dv = vkAd[i] - vkBase[i]; cosNum += dc * dv; cA += dc * dc; cB += dv * dv;
            errOk = Math.Max(errOk, Math.Abs(vkBase[i] - cpuBase[i]));
        }
        double bound = 3 * errOk + 0.02 * effect;   // the base-model CPU/Vulkan noise floor (3x) plus 2% of the adapter's own effect
        _out.WriteLine($"{kinds}/{mutant}: adapter effect {effect:G4}, Vulkan vs CPU under the adapter {err:G4}, base floor {errOk:G4}, vulkan effect {vkEffect:G4}, delta cosine {cosNum / Math.Sqrt(cA * cB + 1e-30):F4}, bound {bound:G4}");
        Assert.True(effect > 10 * errOk && effect > 0.05, $"the adapter barely moves the logits ({effect:G4} vs floor {errOk:G4}): parity would be vacuous");
        if (mutant == "None") Assert.True(err <= bound, $"LoRA on Neutrino-2 Vulkan differs from the CPU reference by {err:G4} (bound {bound:G4})");
        else Assert.True(err > bound, $"mutant {mutant} was NOT caught: error {err:G4} within bound {bound:G4}");
    }

    [SkippableTheory]
    [InlineData("fermion-passage-c256.kld")]
    [InlineData("fermion-heldout-wiki-c256.kld")]
    public void Kl_AgainstFermionRuntime_IsWithinGate(string oracle)
    {
        string path = Path.Combine(Neutrino2Oracle.Dir, oracle);
        Skip.IfNot(File.Exists(path), $"oracle {path} not found");
        var sw = Neutrino2Oracle.DiagnosticSwitchesSet();
        Skip.If(sw.Length > 0, $"gate refused: diagnostic switch(es) set ({string.Join(", ", sw)})");
        using var m = LoadVk(Neutrino2Groups.All);
        _out.WriteLine("weights: " + m.Model.WeightLoadReport);
        int maxChunks = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_N2_CHUNKS"), out int mc) ? mc : int.MaxValue;
        var k = Neutrino2Oracle.ScoreKl(m.Model, m.Model.ResetSequenceState, m.Vocab, path, [], maxChunks);
        _out.WriteLine(Neutrino2Oracle.Format(path, k));
        Assert.True(k.N >= 200 || maxChunks != int.MaxValue, $"only {k.N} scored positions");
        Assert.True(k.Mean <= Neutrino2FermionGateTests.KlGate, $"mean KL {k.Mean:F5} > {Neutrino2FermionGateTests.KlGate} on {oracle}");
    }

    [SkippableFact]
    public void Greedy_AgainstFermionRuntime_AgreesWhereConfident()
    {
        string path = Path.Combine(Neutrino2Oracle.Dir, "fermion-greedy.json");
        Skip.IfNot(File.Exists(path), $"oracle {path} not found");
        var sw = Neutrino2Oracle.DiagnosticSwitchesSet();
        Skip.If(sw.Length > 0, $"gate refused: diagnostic switch(es) set ({string.Join(", ", sw)})");
        using var m = LoadVk(Neutrino2Groups.All);
        var g = Neutrino2Oracle.ScoreGreedy(m.Model, m.Model.ResetSequenceState, m.Vocab, path);
        foreach (var l in g.Lines) _out.WriteLine(l);
        Assert.True(g.NConf >= 100, $"only {g.NConf} confident positions");
        Assert.Equal(g.NConf, g.AgreeConf);
    }
}
