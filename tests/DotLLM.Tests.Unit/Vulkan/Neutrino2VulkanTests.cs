using DotLLM.Core.Configuration;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Architectures.DSpark;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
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

    internal sealed class VkLoaded : IDisposable
    {
        public GgufFile? File; public required Neutrino2Weights Mac, Srv; public required VulkanDevice Dev; public required VulkanInkling2TransformerModel Model; public required int Vocab;
        public void Dispose() { Model.Dispose(); Dev.Dispose(); Srv.Dispose(); Mac.Dispose(); File?.Dispose(); }
    }

    /// <summary>
    /// Every skip guard a Vulkan-vs-CPU test needs, in cheap-to-expensive order. Call it FIRST: the CPU oracle load, the glslc mutant compiles and the 5 GB container opens all come after it.
    /// </summary>
    internal static (string Gguf, string Mac, string Srv) RequireRunnable()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1; set it only while holding the GPU lock (see AGENTS.md)");
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
        var g = TestFixtureResolver.ResolveFile("DOTLLM_INKLING2_NVFP4_GGUF", "ggml-org", "Inkling-2-Mini-GGUF", "Inkling-2-Mini-NVFP4.gguf");
        Skip.IfNot(g.Found, "Inkling-2-Mini-NVFP4.gguf not found");
        var m = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_MAC", "FermionResearch", "Neutrino-2", "neutrino-2-mac.weights");
        var s = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_SERVER", "FermionResearch", "Neutrino-2", "neutrino-2-server.weights");
        Skip.IfNot(m.Found && s.Found, "Neutrino-2 containers not found");
        Skip.IfNot(File.Exists(Path.Combine(Neutrino2Oracle.Dir, "fermion-greedy.json")), "oracle ids missing (fermion-greedy.json)");
        return (g.Path!, m.Path!, s.Path!);
    }

    /// <param name="noGguf">Build from the containers alone (#2511: <see cref="VulkanInkling2TransformerModel.BuildNeutrino2FromContainers"/>, the CLI / server path); every group is Neutrino-2.</param>
    internal static VkLoaded LoadVk(Neutrino2Groups groups, bool f32Act = false, string? spvDir = null, bool noGguf = false)
    {
        var (gp, mp, sp) = RequireRunnable();
        if (noGguf)
        {
            Assert.Equal(Neutrino2Groups.All, groups);
            var mac0 = Neutrino2Weights.Open(mp);
            var srv0 = Neutrino2Weights.Open(sp);
            var cfg0 = Neutrino2ConfigExtractor.Extract(mac0.Header.RootElement, "", null);
            var dev0 = VulkanDevice.Create();
            var vk0 = VulkanInkling2TransformerModel.BuildNeutrino2FromContainers(dev0, cfg0, spvDir ?? Inkling2VulkanTests.SpvDir(), new Inkling2VulkanOptions(ActivationF32: f32Act), mac0, srv0);
            return new VkLoaded { File = null, Mac = mac0, Srv = srv0, Dev = dev0, Model = vk0, Vocab = cfg0.VocabSize };
        }
        var file = GgufFile.Open(gp);
        var mac = Neutrino2Weights.Open(mp);
        var srv = Neutrino2Weights.Open(sp);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var dev = VulkanDevice.Create();
        var vk = VulkanInkling2TransformerModel.BuildNeutrino2(dev, file, cfg, spvDir ?? Inkling2VulkanTests.SpvDir(), new Inkling2VulkanOptions(ActivationF32: f32Act), mac, srv, groups);
        return new VkLoaded { File = file, Mac = mac, Srv = srv, Dev = dev, Model = vk, Vocab = cfg.VocabSize };
    }

    internal static unsafe float[] Rows(ITensor t, int rows, int vocab)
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
    // Kernel mutants (a wrong shader, compiled from an edited copy of the source) on the F32-activation control: the mean KL must EXCEED the bound the real kernels meet.
    [InlineData("Experts", true, 1e-3, "TrellisRotationPlusOne")]
    [InlineData("Experts", true, 1e-3, "TrellisSignBitDropped")]
    [InlineData("Attention", true, 1e-3, "NfLevelsSwapped")]
    [InlineData("Side", true, 1e-3, "Q8G64WrongScaleIndex")]
    [InlineData("Attention", true, 1e-3, "R51SignsDropped")]
    public void GroupParity_MatchesCpuReference(string spec, bool f32Act, double bound, string mutant = "None")
    {
        RequireRunnable();   // every skip guard before any glslc compile or CPU oracle load
        string? spvDir = null;
        if (mutant != "None")
        {
            Skip.IfNot(Neutrino2ShaderMutants.Available, "glslc not available: mutant arms need it");
            spvDir = Neutrino2ShaderMutants.ByName(mutant);
        }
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
        using var vk = LoadVk(groups, f32Act, spvDir);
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
        _out.WriteLine($"{spec} f32Act={f32Act} mutant={mutant}: mean KL vs CPU {sum / ids.Length:E3}, max {worst:E3}, top-1 {top}/{ids.Length}");
        if (mutant == "None") Assert.True(sum / ids.Length < bound, $"mean KL vs CPU {sum / ids.Length:E3} >= {bound}");
        else Assert.True(sum / ids.Length >= bound, $"MUTANT {mutant} SURVIVED: mean KL vs CPU {sum / ids.Length:E3} still meets the production bound {bound}");   // i.e. the unmodified assertion above fails on this shader
    }

    /// <summary>The tiered embedding (nf4 / nf3 / trellis / plain rows, inverse r51, RMS norm) against the CPU row decoder, on tokens from every tier. F32-activation arm.</summary>
    [SkippableFact]
    public void Embedding_AllTiers_MatchCpuReference()
    {
        RequireRunnable();   // every skip guard before any glslc compile or CPU oracle load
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
    /// Runtime LoRA on the Neutrino-2 Vulkan path (#2509). Each site kind is run on its own at an amplitude that keeps the model near-linear (expert gate 0.02, up 0.005, down 0.1).
    /// Expert gate/up LoRA combined with another perturbation diverges from the CPU by 0.3-0.9 max-abs through router top-8 flips at near-tie scores, NOT a kernel fault: that is proven by
    /// <c>ExpertLoraCombinations_DivergeOnlyThroughRoutingFlips</c> (with the CPU routing pinned the error is back at the noise floor), and the combinations are covered there.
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
        RequireRunnable();   // every skip guard before any glslc compile or CPU oracle load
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

    /// <summary>Builds an adapter with LoRA factors AND a DoRA magnitude on the embedding and head sites; the magnitudes are set so g = m / ||W0 + sBA|| lies in [0.9, 1.1] (norms streamed through the row decoders).</summary>
    private static unsafe DotLLM.Core.Lora.LoraAdapter BuildDoraAdapter(Neutrino2Vocab host, int vocab, int hidden)
    {
        const int rank = 4;
        var ad = new DotLLM.Core.Lora.LoraAdapter("n2-dora", rank, 16f, ["fixture"]);
        var rng = new Random(11);
        foreach (var (site, inDim, outDim, amp) in new[] { (DotLLM.Core.Lora.LoraAdapter.EmbedTokensSite, vocab, hidden, 0.2f), (DotLLM.Core.Lora.LoraAdapter.LmHeadSite, hidden, vocab, 0.05f) })
        {
            nint b = DotLLM.Core.Lora.LoraAdapter.AllocAligned((long)rank * inDim), a = DotLLM.Core.Lora.LoraAdapter.AllocAligned((long)outDim * rank), m = DotLLM.Core.Lora.LoraAdapter.AllocAligned((long)outDim * 4);
            for (long i = 0; i < (long)rank * inDim; i++) ((float*)b)[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            for (long i = 0; i < (long)outDim * rank; i++) ((float*)a)[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            for (long i = 0; i < outDim; i++) ((float*)m)[i] = 1f;
            ad.AddLayerWeights(DotLLM.Core.Lora.LoraAdapter.ModelLayerIndex, site, new DotLLM.Core.Lora.LoraLayerWeights(a, b, inDim, outDim, MagnitudeHandle: m));
            var g = DotLLM.Models.Architectures.ModelSiteDora.ComputeG(ad, site, site == DotLLM.Core.Lora.LoraAdapter.EmbedTokensSite ? host.EmbedRow : host.HeadRow, vocab, hidden);
            for (long i = 0; i < outDim; i++) ((float*)m)[i] = (1f / g[i]) * (0.9f + 0.2f * (float)rng.NextDouble());   // m = norm * U(0.9, 1.1)
        }
        return ad;
    }

    /// <summary>
    /// Model-site DoRA on the tiered vocabulary (#2509): the F16 g of the embedding columns and head rows is computed by streaming the Neutrino-2 rows one at a time (no dense table), then applied by
    /// the Vulkan embed / head kernels. Vulkan must match the CPU reference under the same adapter (the CPU host applies it through the same <c>ModelSiteDora</c> g); the mutants (g dropped, g shifted by a row)
    /// must be caught. Before this change both hosts refused the adapter.
    /// </summary>
    [SkippableTheory]
    [InlineData("None")]
    [InlineData("DoraDropG")]
    [InlineData("DoraShiftedG")]
    public unsafe void ModelSiteDora_OnTieredVocabulary_MatchesCpuReference_AndMutantsAreCaught(string mutant)
    {
        RequireRunnable();   // every skip guard before any glslc compile or CPU oracle load
        string passage = Path.Combine(Neutrino2Oracle.Dir, "fermion-greedy.json");
        Skip.IfNot(File.Exists(passage), "oracle ids missing");
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(passage));
        var first = doc.RootElement.EnumerateObject().First().Value;
        int[] ids = first.GetProperty("prompt_ids").EnumerateArray().Concat(first.GetProperty("gen_ids").EnumerateArray()).Select(e => e.GetInt32()).Take(16).ToArray();
        int[] pos = Enumerable.Range(0, ids.Length).ToArray();
        float[] cpuBase, cpuAd; int V;
        DotLLM.Core.Lora.LoraAdapter adapter;
        var dSel = new List<int[]>(); var dW = new List<float[]>();   // the CPU adapted run's routing, pinned into every Vulkan arm: a DoRA g on the embedding moves the hidden states enough to flip near-tie routers (see the routing test)
        var lg = Neutrino2Groups.All;   // (a vocabulary-only run compares a GGUF NVFP4 tail across hosts and has a 0.9 base floor)
        using (var cpu = Neutrino2Oracle.Load(lg))
        {
            V = cpu.Vocab;
            var host = new Neutrino2Vocab(cpu.Mac, cpu.Srv);
            adapter = BuildDoraAdapter(host, V, 2304);
            using (var st = cpu.Model.CreateState()) { using var r = cpu.Model.ForwardWithState(ids, pos, -1, st, false, null); cpuBase = Rows(r, ids.Length, V); }
            cpu.Model.RouteWeightTrace = (slot, sl, w) => { dSel.Add(sl); dW.Add(w); };
            using (var st = cpu.Model.CreateState()) { using var r = cpu.Model.ForwardWithState(ids, pos, -1, st, false, adapter); cpuAd = Rows(r, ids.Length, V); }
        }
        using var _a = adapter;
        using var vk = LoadVk(lg, f32Act: true);
        float[] Run(DotLLM.Core.Lora.ILoraAdapter? a)
        {
            vk.Model.ResetSequenceState();
            using var r = ((DotLLM.Core.Models.IModel)vk.Model).Forward(ids, pos, -1, null, a);
            return Rows(r, ids.Length, V);
        }
        var vkBase = Run(null);
        if (mutant != "None") vk.Model.ModelSiteMutant = Enum.Parse<ModelSiteLoraMutant>(mutant);
        int call = 0;
        vk.Model.ForcedRoute = (slot, T) => { var r = (dSel[call], dW[call]); call++; return r; };
        var vkAd = Run(adapter);
        vk.Model.ForcedRoute = null;
        Assert.Equal(dSel.Count, call);   // the pinned routing covered every MoE visit, no more, no less
        double effect = 0, floor = 0, err = 0;
        for (int i = 0; i < cpuAd.Length; i++)
        {
            effect = Math.Max(effect, Math.Abs(cpuAd[i] - cpuBase[i]));
            err = Math.Max(err, Math.Abs(cpuAd[i] - vkAd[i]));
            floor = Math.Max(floor, Math.Abs(vkBase[i] - cpuBase[i]));
        }
        double bound = 3 * floor + 0.02 * effect;
        _out.WriteLine($"dora/{mutant}: adapter effect {effect:G4}, Vulkan vs CPU under the adapter {err:G4}, base floor {floor:G4}, bound {bound:G4}");
        Assert.True(effect > 10 * floor && effect > 0.05, $"the DoRA adapter barely moves the logits ({effect:G4} vs floor {floor:G4}): parity would be vacuous");
        if (mutant == "None") Assert.True(err <= bound, $"model-site DoRA on Neutrino-2 Vulkan differs from the CPU reference by {err:G4} (bound {bound:G4})");
        else Assert.True(err > bound, $"mutant {mutant} was NOT caught: error {err:G4} within bound {bound:G4}");
    }

    /// <summary>
    /// <c>HeadRow</c> (the DoRA norm pass's row source) is the unrotated row the head's logit uses: <c>logit[token] = HeadRow(token) . h</c> against the head GEMM, over tokens of every tier. A row from the
    /// wrong token (substitution) must NOT satisfy it, so the check can fail.
    /// </summary>
    [SkippableFact]
    public unsafe void HeadRow_IsTheUnrotatedRowOfTheHeadGemm()
    {
        using var cpu = Neutrino2Oracle.Load(Neutrino2Groups.Vocab);
        var host = new Neutrino2Vocab(cpu.Mac, cpu.Srv);
        int V = cpu.Vocab, H = host.In;
        var h = new float[H]; var rnd = new Random(7); for (int i = 0; i < H; i++) h[i] = (float)(rnd.NextDouble() * 2 - 1);
        var logits = new float[V];
        fixed (float* hp = h) fixed (float* lp = logits) host.Gemm(hp, lp, 1);
        var row = new float[H]; var other = new float[H];
        double worst = 0;
        int[] toks = [0, 1, 2, 100, 5000, 16383, 20000, 49151, 49152, 60000, 150000, 199000, 199990, 200000, 200010, 200057];
        foreach (int tok in toks)
        {
            host.HeadRow(tok, row); host.HeadRow((tok + 1) % V, other);
            double dot = 0, dotOther = 0; for (int i = 0; i < H; i++) { dot += (double)row[i] * h[i]; dotOther += (double)other[i] * h[i]; }
            double d = Math.Abs(dot - logits[tok]) / (1 + Math.Abs(logits[tok]));
            worst = Math.Max(worst, d);
            _out.WriteLine($"token {tok}: HeadRow.h {dot:F5} vs gemm {logits[tok]:F5}");
        }
        Assert.True(worst < 1e-4, $"HeadRow differs from the head GEMM by {worst:E2}");
        // substitution: the next token's row gives a different logit for at least most probes
        int differing = 0;
        foreach (int tok in toks) { host.HeadRow((tok + 1) % V, other); double dd = 0; for (int i = 0; i < H; i++) dd += (double)other[i] * h[i]; if (Math.Abs(dd - logits[tok]) > 1e-3 * (1 + Math.Abs(logits[tok]))) differing++; }
        Assert.True(differing >= toks.Length - 2, $"the substituted row matched the logit for {toks.Length - differing} tokens: the probe cannot discriminate");
    }

    /// <summary>
    /// Root cause of the expert-LoRA + other-perturbation divergence (#2509): expert gate/up LoRA combined with a second perturbation moved the Vulkan logits from the CPU reference by 0.3-0.9 max-abs while each
    /// alone matched to noise. The theory: a router decision flips between the two hosts (a near-tie that the perturbation moves across the top-8 boundary) and one flipped token swaps an expert. This test checks it
    /// directly: (1) it records every MoE visit's top-8 on both hosts and lists the tokens whose sets differ, with the CPU score gap between the 8th and 9th expert there (a flip must sit on a near-tie);
    /// (2) it re-runs Vulkan with the CPU run's routing PINNED (<c>ForcedRoute</c>), and the divergence must vanish to the base noise floor. If pinning did not fix it, the kernels would be at fault.
    /// </summary>
    [SkippableTheory]
    [InlineData("embed+experts")]
    [InlineData("router+experts")]
    [InlineData("attn+experts")]
    [InlineData("combined")]
    public unsafe void ExpertLoraCombinations_DivergeOnlyThroughRoutingFlips(string kinds)
    {
        RequireRunnable();   // every skip guard before any glslc compile or CPU oracle load
        string passage = Path.Combine(Neutrino2Oracle.Dir, "fermion-greedy.json");
        Skip.IfNot(File.Exists(passage), "oracle ids missing");
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(passage));
        var first = doc.RootElement.EnumerateObject().First().Value;
        int[] ids = first.GetProperty("prompt_ids").EnumerateArray().Concat(first.GetProperty("gen_ids").EnumerateArray()).Select(e => e.GetInt32()).Take(24).ToArray();
        int[] pos = Enumerable.Range(0, ids.Length).ToArray();
        float[] cpuBase, cpuAd; int V;
        var cpuSel = new List<int[]>(); var cpuW = new List<float[]>(); var cpuScores = new List<float[]>();
        using var adapter = BuildRealSizedAdapter(200058, 2304, 128, 1152, kinds);
        var lg = Neutrino2Groups.All;
        using (var cpu = Neutrino2Oracle.Load(lg))
        {
            V = cpu.Vocab;
            using (var st = cpu.Model.CreateState()) { using var r = cpu.Model.ForwardWithState(ids, pos, -1, st, false, null); cpuBase = Rows(r, ids.Length, V); }
            cpu.Model.RouteWeightTrace = (slot, s, w) => { cpuSel.Add(s); cpuW.Add(w); };
            cpu.Model.RouteTrace = (slot, s, sc) => cpuScores.Add(sc);
            using (var st = cpu.Model.CreateState()) { using var r = cpu.Model.ForwardWithState(ids, pos, -1, st, false, adapter); cpuAd = Rows(r, ids.Length, V); }
        }
        using var vk = LoadVk(lg, f32Act: true);
        var vkSel = new List<int[]>();
        float[] Run(DotLLM.Core.Lora.ILoraAdapter? a)
        {
            vk.Model.ResetSequenceState();
            using var r = ((DotLLM.Core.Models.IModel)vk.Model).Forward(ids, pos, -1, null, a);
            return Rows(r, ids.Length, V);
        }
        var vkBase = Run(null);
        vk.Model.RouteTrace = (slot, s) => vkSel.Add(s);
        var vkFree = Run(adapter);
        vk.Model.RouteTrace = null;
        int call = 0;
        vk.Model.ForcedRoute = (slot, T) => { var r = (cpuSel[call], cpuW[call]); call++; return r; };
        var vkPinned = Run(adapter);
        vk.Model.ForcedRoute = null;
        Assert.Equal(cpuSel.Count, call);
        Assert.Equal(vkSel.Count, call);   // the pinned run made as many MoE visits as the traced free run

        double effect = 0, floor = 0, errFree = 0, errPinned = 0;
        for (int i = 0; i < cpuAd.Length; i++)
        {
            effect = Math.Max(effect, Math.Abs(cpuAd[i] - cpuBase[i]));
            floor = Math.Max(floor, Math.Abs(vkBase[i] - cpuBase[i]));
            errFree = Math.Max(errFree, Math.Abs(cpuAd[i] - vkFree[i]));
            errPinned = Math.Max(errPinned, Math.Abs(cpuAd[i] - vkPinned[i]));
        }
        // routing flips: visits where the two hosts' top-8 sets differ, with the CPU gap between the 8th and 9th score
        int topk = 8, E = 128, flips = 0, firstVisit = -1; double maxGap = 0, minGap = double.MaxValue, firstGap = 0;
        Assert.Equal(cpuSel.Count, vkSel.Count);
        for (int v = 0; v < cpuSel.Count; v++)
            for (int t = 0; t < ids.Length; t++)
            {
                var a = cpuSel[v].AsSpan(t * topk, topk).ToArray(); var b = vkSel[v].AsSpan(t * topk, topk).ToArray();
                if (a.OrderBy(x => x).SequenceEqual(b.OrderBy(x => x))) continue;
                var sc = cpuScores[v].AsSpan(t * E, E).ToArray(); Array.Sort(sc); Array.Reverse(sc);
                double gap = sc[topk - 1] - sc[topk];
                flips++; if (firstVisit < 0) firstVisit = v; if (v == firstVisit) firstGap = Math.Max(firstGap, gap); maxGap = Math.Max(maxGap, gap); minGap = Math.Min(minGap, gap);
            }
        double bound = 3 * floor + 0.02 * effect;
        _out.WriteLine($"{kinds}: effect {effect:G4}, floor {floor:G4}; Vulkan free-routing error {errFree:G4}, routing PINNED to the CPU's {errPinned:G4} (bound {bound:G4}); " +
                       $"{flips} flipped (visit, token) pairs over {cpuSel.Count} visits, first at visit {firstVisit}; 8th-vs-9th score gap at the flips: min {(flips > 0 ? minGap : 0):E2}, max {(flips > 0 ? maxGap : 0):E2}; at the FIRST flipped visit (the only one noise can cause; later ones cascade from it) {firstGap:E2}");
        Assert.True(effect > 10 * floor && effect > 0.05, "the adapter barely moves the logits: the comparison would be vacuous");
        Assert.True(errPinned <= bound, $"with the CPU routing pinned Vulkan still differs by {errPinned:G4} (bound {bound:G4}): a kernel fault, not a routing flip");
        if (errFree > bound) { Assert.True(flips > 0, "Vulkan diverged with no routing difference at all"); Assert.True(firstGap < 5e-3, $"the first flip happened where the router was not a near-tie (gap {firstGap:E2})"); }
    }

    /// <summary>
    /// DSpark on a Neutrino-2 target (#2509): the CPU host runs the drafter on the tiered vocabulary (it embeds the anchor through <c>Neutrino2Vocab.EmbedRow</c> and reads logits from its head), so the Vulkan host
    /// does too (n2 embed / head kernels in the drafter block). Greedy speculative decoding must equal plain greedy on the same model bit for bit (the verify path), the drafter must be accepted at a real rate, and the
    /// acceptance metric must be sensitive: a drafter mutant (the anchor embedded from the wrong token's row) lowers it.
    /// </summary>
    [SkippableFact]
    public void DSpark_OnNeutrino2Target_GreedyIdentity_AndAcceptance()
    {
        RequireRunnable();   // every skip guard before any glslc compile or CPU oracle load
        string? draft = Inkling2DSparkTests.FindDraft();
        Skip.If(draft is null, "dspark-Inkling-2-Mini drafter GGUF not found");
        var prompts = Inkling2DSparkTests.GreedyPrompts();
        Skip.If(prompts.Count == 0, "greedy oracle prompts missing");
        using var vk = LoadVk(Neutrino2Groups.All);
        var m = vk.Model;
        m.AttachDFlashDrafter(draft!);
        int V = m.Config.VocabSize;
        static int Arg(ReadOnlySpan<float> r) => System.Numerics.Tensors.TensorPrimitives.IndexOfMax(r);
        static unsafe ReadOnlySpan<float> Last(DotLLM.Core.Tensors.ITensor t, int vocab) => new((float*)t.DataPointer + (long)(t.Shape[0] - 1) * vocab, vocab);
        int[] Plain(int[] prompt, int n)
        {
            m.ResetSequenceState();
            var got = new List<int>();
            using var pre = m.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, null, lastTokenLogitsOnly: true);
            int next = Arg(Last(pre, V));
            for (int j = 0; j < n; j++) { got.Add(next); if (j + 1 == n) break; using var st = m.Forward([next], [prompt.Length + j], -1, null, lastTokenLogitsOnly: true); next = Arg(Last(st, V)); }
            return got.ToArray();
        }
        (int[] Tokens, int Rounds, int Drafted, int Emitted) Spec(int[] prompt, int n, int k)
        {
            m.ResetSequenceState();
            using var mtp = m.CreateMtpState()!;
            var kv = m.CreateKvCacheHandle(prompt.Length + n + 32);
            var decoder = new DotLLM.Engine.MtpSpeculativeDecoder(greedy: true) { UseRecurrentRowSnapshots = true };
            var pipeline = new DotLLM.Engine.Samplers.SamplerPipeline(new DotLLM.Core.Configuration.InferenceOptions { Temperature = 0f });
            var gen = new List<int>();
            using (var pre = m.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, kv, null, mtp, true)) gen.Add(Arg(Last(pre, V)));
            int nRounds = 0, emitted = 1, nDrafted = 0; var buf = new int[k + 1];
            while (gen.Count < n)
            {
                var r = decoder.DraftAndVerify(m, kv, mtp, pipeline, gen, null, prompt.Length + gen.Count - 1, V, Math.Min(k, n - gen.Count), buf);
                for (int i = 0; i < r.AcceptedCount; i++) gen.Add(buf[i]);
                nRounds++; emitted += r.AcceptedCount; nDrafted += r.DraftedCount;
            }
            return (gen.Take(n).ToArray(), nRounds, nDrafted, emitted - 1);
        }
        const int N = 24;
        int rounds = 0, drafted = 0, emittedTot = 0;
        foreach (var (name, prompt, _) in prompts.Take(3))
        {
            var plain = Plain(prompt, N);
            var sp = Spec(prompt, N, 3);
            int same = 0; while (same < N && plain[same] == sp.Tokens[same]) same++;
            _out.WriteLine($"{name}: identical prefix {same}/{N}; rounds {sp.Rounds}, tokens/round {(double)sp.Emitted / sp.Rounds:F2}");
            Assert.Equal(N, same);
            rounds += sp.Rounds; drafted += sp.Drafted; emittedTot += sp.Emitted;
        }
        double perRound = (double)emittedTot / rounds;
        // sensitivity control: the wrong-anchor-row mutant must lower the tokens per round
        m.DrafterMutant = DSparkMutant.NoAnchorNorm;   // on a Neutrino-2 target: the anchor is embedded from the WRONG token's row
        int rounds2 = 0, emitted2 = 0;
        try { foreach (var (_, prompt, _) in prompts.Take(3)) { var sp = Spec(prompt, N, 3); rounds2 += sp.Rounds; emitted2 += sp.Emitted; } }
        finally { m.DrafterMutant = DSparkMutant.None; }
        double perRound2 = (double)emitted2 / rounds2;
        _out.WriteLine($"DSpark on Neutrino-2: {perRound:F2} tokens/round (acceptance {(double)(emittedTot - rounds) / Math.Max(1, drafted):P0}); wrong-anchor mutant {perRound2:F2}");
        Assert.True(perRound > 1.3, $"the drafter is barely accepted on the Neutrino-2 target ({perRound:F2} tokens/round)");
        Assert.True(perRound2 < perRound - 0.1, $"the acceptance metric did not move under the drafter mutant ({perRound:F2} -> {perRound2:F2}): it cannot show drafter damage");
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
