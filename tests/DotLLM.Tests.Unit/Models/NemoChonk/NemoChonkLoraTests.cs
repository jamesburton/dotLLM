using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.NemoChonk;

/// <summary>
/// Runtime LoRA / DoRA on the CPU nemochonk host (#2477) against the merged-weights oracle (<see cref="NemoChonkLoraFixture"/>): the same F32 fixture with every delta folded
/// into the weights must give the same logits as the runtime adapter. Each site group alone (so a dropped site cannot hide behind another), every site together through
/// prefill, internal prefill slicing and token-by-token decode, the embedding and LM head, DoRA on every site, then the mutants (CLAUDE.md "Prove the Test Can Fail"),
/// the state-ownership guard and the refusals.
/// </summary>
public sealed unsafe class NemoChonkLoraTests : IDisposable
{
    /// <summary>
    /// Runtime vs merged tolerance on logits. Both sides are F32 GEMMs with different rounding (delta added after the base GEMM vs folded into the weight), and the
    /// attention layers store K, V and the indexer keys F16, which digitises that ULP-level drift: measured 2e-6 .. 3e-5 on most groups, up to 2.9e-4 (attn_q) and
    /// 5.7e-4 (ssm_alpha) at amplitude 0.3, and the same order (1e-5 .. 1e-4) for an adapter whose whole effect is ULP-sized (amplitude 3e-4), i.e. a floor, not a
    /// systematic error. A dropped or misplaced delta moves logits by 0.86 .. 5.3 on this fixture (see the mutant test).
    /// </summary>
    private const float Tol = 5e-3f;   // ~9x the worst measured floor (CI runners differ in SIMD tier); the weakest mutant (0.86) is still > 150x

    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-nemochonk-lora-" + Guid.NewGuid().ToString("N"));

    public NemoChonkLoraTests(ITestOutputHelper output)
    {
        _out = output;
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private (GgufFile File, NemoChonkTransformerModel Model) Load(string name, ILoraAdapter? merge = null)
    {
        string path = Path.Combine(_dir, name + ".gguf");
        if (!File.Exists(path)) NemoChonkLoraFixture.WriteGguf(path, merge);
        var file = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        return (file, NemoChonkTransformerModel.LoadFromGguf(file, cfg, ThreadingConfig.SingleThreaded));
    }

    private static float[] Prefill(NemoChonkTransformerModel model, ILoraAdapter? adapter, int[]? ids = null)
    {
        ids ??= NemoChonkLoraFixture.Prompt;
        model.ResetSequenceState();
        using var t = model.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, null, adapter);
        return new ReadOnlySpan<float>((void*)t.DataPointer, ids.Length * model.Config.VocabSize).ToArray();
    }

    private static float[] Decode(NemoChonkTransformerModel model, ILoraAdapter? adapter)
    {
        var ids = NemoChonkLoraFixture.Prompt;
        int V = model.Config.VocabSize;
        var all = new float[ids.Length * V];
        model.ResetSequenceState();
        for (int p = 0; p < ids.Length; p++)
        {
            using var t = model.Forward(ids.AsSpan(p, 1), [p], -1, null, adapter, null, lastTokenLogitsOnly: true);
            new ReadOnlySpan<float>((void*)t.DataPointer, V).CopyTo(all.AsSpan(p * V));
        }
        return all;
    }

    private static float MaxAbsDiff(float[] a, float[] b)
    {
        float m = 0; for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i]));
        return m;
    }

    /// <summary>Runtime (adapter on the base fixture) vs merged oracle: the max |dlogit| of prefill.</summary>
    private float RuntimeVsMerged(string name, LoraAdapter adapter, Action<NemoChonkTransformerModel>? arrange = null)
    {
        var (bf, baseModel) = Load("base");
        var (mf, merged) = Load("merged-" + name, adapter);
        using (bf) using (baseModel) using (mf) using (merged)
        {
            arrange?.Invoke(baseModel);
            float d = MaxAbsDiff(Prefill(baseModel, adapter), Prefill(merged, null));
            float effect = MaxAbsDiff(Prefill(baseModel, null), Prefill(merged, null));
            _out.WriteLine($"{name}: runtime vs merged {d:E2}; adapter effect (base vs merged) {effect:E2}");
            Assert.True(effect > 50 * Tol, $"{name}: the adapter barely moves the logits ({effect:E2}); the comparison could not fail");
            return d;
        }
    }

    public static TheoryData<string> Groups()
    {
        var d = new TheoryData<string>();
        foreach (var g in NemoChonkLoraFixture.Groups) d.Add(g);
        return d;
    }

    [Theory]
    [MemberData(nameof(Groups))]
    public void SiteGroup_Alone_MatchesMergedOracle(string group)
    {
        using var ad = NemoChonkLoraFixture.Adapter("g-" + group, NemoChonkLoraFixture.Group(group));
        float d = RuntimeVsMerged("g-" + group.Replace("*", "all"), ad);
        Assert.True(d < Tol, $"{group}: runtime vs merged {d:E2}");
    }

    [Fact]
    public void ModelSites_EmbeddingAndHead_MatchMergedOracle()
    {
        foreach (var site in new[] { LoraAdapter.EmbedTokensSite, LoraAdapter.LmHeadSite })
        {
            using var ad = NemoChonkLoraFixture.Adapter("m-" + site, [(LoraAdapter.ModelLayerIndex, site)]);
            float d = RuntimeVsMerged("m-" + site, ad);
            Assert.True(d < Tol, $"{site}: runtime vs merged {d:E2}");
        }
    }

    /// <summary>Every site at once: prefill, prefill through 2-token internal slices, and token-by-token decode all equal the merged model's prefill.</summary>
    [Fact]
    public void AllSites_PrefillSlicedAndDecode_MatchMergedOracle()
    {
        var sites = NemoChonkLoraFixture.AllSites().Append((LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite)).Append((LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite)).ToList();
        using var ad = NemoChonkLoraFixture.Adapter("all", sites);
        var (bf, baseModel) = Load("base");
        var (mf, merged) = Load("merged-all", ad);
        using (bf) using (baseModel) using (mf) using (merged)
        {
            var want = Prefill(merged, null);
            float dPrefill = MaxAbsDiff(Prefill(baseModel, ad), want);
            float dDecode = MaxAbsDiff(Decode(baseModel, ad), Decode(merged, null));
            baseModel.PrefillSliceTokens = 2;
            float dSliced;
            try { dSliced = MaxAbsDiff(Prefill(baseModel, ad), want); }
            finally { baseModel.PrefillSliceTokens = 512; }
            float effect = MaxAbsDiff(Prefill(baseModel, null), want);
            _out.WriteLine($"{sites.Count} sites: prefill {dPrefill:E2}, 2-token slices {dSliced:E2}, decode {dDecode:E2}; adapter effect {effect:E2}");
            Assert.True(effect > 50 * Tol);
            Assert.True(dPrefill < Tol && dSliced < Tol && dDecode < Tol, $"prefill {dPrefill:E2}, sliced {dSliced:E2}, decode {dDecode:E2}");
        }
    }

    /// <summary>DoRA on every site, including the routed experts, the router and both model sites: <c>y = g (base + delta)</c> with <c>g</c> stored F16.</summary>
    [Fact]
    public void Dora_AllSites_MatchesMergedOracle()
    {
        var sites = NemoChonkLoraFixture.AllSites().Append((LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite)).Append((LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite)).ToList();
        using var ad = NemoChonkLoraFixture.Adapter("dora", sites, dora: true);
        Assert.True(ad.HasDora);
        float d = RuntimeVsMerged("dora", ad);
        Assert.True(d < 5 * Tol, $"DoRA runtime vs merged {d:E2}");
    }

    /// <summary>
    /// DoRA over quantized bases, as on the real model: MXFP4 expert banks and Q8_0 projections. The host's cached <c>g</c> for every expert of both banks and for
    /// the Q8_0 sites must equal <c>F16(m / ||W0 + s B A||_row)</c> with <c>W0</c> decoded here straight from the GGUF tensor (expert <c>j</c> = the j-th slab of
    /// <c>rows x RowByteSize</c>), independently of the host's base resolver. Catches a wrong expert slab offset or a wrong row stride, which the F32 merged
    /// oracle cannot see.
    /// </summary>
    [Fact]
    public void Dora_QuantizedBases_MatchADecodedRowNormOracle()
    {
        var sites = NemoChonkLoraFixture.AllSites().Where(x => NemoChonkLoraFixture.IsMoe(x.Item1)
            && (x.Item2.StartsWith("ffn_up_exps.", StringComparison.Ordinal) || x.Item2.StartsWith("ffn_down_exps.", StringComparison.Ordinal) || x.Item2 is "ffn_latent_up" or "ffn_down_shexp")).ToList();
        using var ad = NemoChonkLoraFixture.Adapter("qdora", sites, dora: true);
        string path = Path.Combine(_dir, "quantized.gguf");
        NemoChonkLoraFixture.WriteGguf(path, quantizedBases: true);
        using var file = GgufFile.Open(path);
        using var model = NemoChonkTransformerModel.LoadFromGguf(file, GgufModelConfigExtractor.Extract(file.Metadata), ThreadingConfig.SingleThreaded);
        model.RequireAdapterAcceptable(ad);
        double worst = 0; int checkedRows = 0;
        foreach (var (l, site) in sites)
        {
            var w = ad.GetLayerWeights(l, site)!.Value;
            string tensor; int slab;
            if (NemoChonkLoraSites.TryParseExpertSite(site, out int e, out bool up)) { tensor = $"blk.{l}.{(up ? "ffn_up_exps" : "ffn_down_exps")}.weight"; slab = e; }
            else { tensor = $"blk.{l}.{site}.weight"; slab = 0; }
            var desc = file.TensorsByName[tensor];
            Assert.Equal(NemoChonkLoraFixture.QuantizedType(tensor), desc.QuantizationType);
            long rowBytes = DotLLM.Cpu.Kernels.Dequantize.RowByteSize(w.InputDim, desc.QuantizationType);
            nint basePtr = file.TensorDataPointer(desc) + (nint)((long)slab * w.OutputDim * rowBytes);
            float s = ((ILoraAdapter)ad).ScaleFor(in w);
            nint g = model.DoraStore.Get(ad, l, site);
            Assert.NotEqual(0, g);
            var row = new float[w.InputDim];
            float* A = (float*)w.AHandle, B = (float*)w.BHandle;
            for (int o = 0; o < w.OutputDim; o++)
            {
                DotLLM.Cpu.Kernels.Dequantize.ToFloat32(basePtr + (nint)(o * rowBytes), w.InputDim, desc.QuantizationType, row);
                double ss = 0;
                for (int i = 0; i < w.InputDim; i++)
                {
                    double d = 0; for (int r = 0; r < NemoChonkLoraFixture.Rank; r++) d += (double)A[o * NemoChonkLoraFixture.Rank + r] * B[r * w.InputDim + i];
                    double v = row[i] + s * d; ss += v * v;
                }
                double want = (double)((float*)w.MagnitudeHandle)[o] / Math.Sqrt(ss);
                double got = (double)((Half*)g)[o];
                worst = Math.Max(worst, Math.Abs(got - want) / want);
                checkedRows++;
            }
        }
        _out.WriteLine($"{sites.Count} quantized-base DoRA sites, {checkedRows} rows: worst relative g error {worst:E2} (F16 storage: <= 4.9e-4)");
        Assert.True(worst < 1e-3, $"worst relative g error {worst:E2}");

        // and the forward runs with them (a decoded base the epilogue reads must exist for every site)
        model.ResetSequenceState();
        model.Forward(NemoChonkLoraFixture.Prompt, Enumerable.Range(0, NemoChonkLoraFixture.Prompt.Length).ToArray(), -1, null, ad).Dispose();
    }

    public static TheoryData<string> Mutants() => new()
    {
        "SkipSite:attn_k", "SkipSite:ssm_beta", "SkipSite:indexer.attn_k", "SkipSite:ffn_gate_inp", "SkipSite:ffn_down_exps.*", "SkipSite:" + LoraAdapter.EmbedTokensSite,
        "WrongLayer", "ExpertDeltaUnweighted", "UpDeltaAfterActivation", "RouterDeltaAfterSigmoid", "DoraDeltaOnly",
    };

    /// <summary>Each deliberately wrong application must fail the merged-oracle gate by a wide margin.</summary>
    [Theory]
    [MemberData(nameof(Mutants))]
    public void Mutant_FailsTheMergedOracle(string mutant)
    {
        string[] parts = mutant.Split(':');
        var kind = Enum.Parse<NemoChonkLoraMutant>(parts[0]);
        var sites = NemoChonkLoraFixture.AllSites().Append((LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite)).Append((LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite)).ToList();
        bool dora = kind == NemoChonkLoraMutant.DoraDeltaOnly;
        using var ad = NemoChonkLoraFixture.Adapter(dora ? "dora" : "all", sites, dora: dora);
        float d = RuntimeVsMerged(dora ? "dora" : "all", ad, m => { m.LoraMutant = kind; m.LoraMutantSite = parts.Length > 1 ? parts[1] : null; });
        _out.WriteLine($"{mutant}: {d:E2}");
        Assert.True(d > 20 * Tol, $"{mutant} survived: runtime vs merged {d:E2}");
    }

    /// <summary>A sequence advanced under one adapter is never continued by another (or by the base model) until it restarts at position 0.</summary>
    [Fact]
    public void State_BoundToItsAdapter_RefusesAnotherUntilReset()
    {
        using var a = NemoChonkLoraFixture.Adapter("a", NemoChonkLoraFixture.Group("attn_q"));
        using var b = NemoChonkLoraFixture.Adapter("b", NemoChonkLoraFixture.Group("attn_q"), seed: 12);
        var (f, model) = Load("base");
        using (f) using (model)
        {
            var ids = NemoChonkLoraFixture.Prompt;
            model.ResetSequenceState();
            model.Forward(ids.AsSpan(0, 4), [0, 1, 2, 3], -1, null, a).Dispose();
            Assert.Contains("cannot be continued under", Assert.Throws<InvalidOperationException>(() => model.Forward(ids.AsSpan(4, 1), [4], -1, null, b).Dispose()).Message);
            Assert.Contains("cannot be continued under", Assert.Throws<InvalidOperationException>(() => model.Forward(ids.AsSpan(4, 1), [4], -1, null, (ILoraAdapter?)null).Dispose()).Message);
            model.Forward(ids.AsSpan(4, 1), [4], -1, null, a).Dispose();   // the owner continues
            model.Forward(ids.AsSpan(0, 2), [0, 1], -1, null, b).Dispose();   // a restart at position 0 rebinds
        }
    }

    [Fact]
    public void ZeroScaleAdapter_IsTheBaseModel()
    {
        using var ad = NemoChonkLoraFixture.Adapter("zero", NemoChonkLoraFixture.AllSites(), alpha: 0f);
        var (f, model) = Load("base");
        using (f) using (model)
            Assert.Equal(0f, MaxAbsDiff(Prefill(model, ad), Prefill(model, null)));
    }

    [Theory]
    [InlineData(0, "attn_norm")]            // a norm gain
    [InlineData(0, "hc_attn_mix")]          // a hyper-connection constant
    [InlineData(0, "ssm_conv1d")]           // the conv kernel
    [InlineData(1, "attn_gate")]            // SSM-only site on an attention layer
    [InlineData(0, "indexer.proj")]         // attention-only site on an SSM layer
    [InlineData(1, "ffn_up")]               // dense site on a MoE layer
    [InlineData(0, "ffn_gate_inp")]         // MoE site on a dense layer
    [InlineData(1, "ffn_up_exps.5")]        // expert index out of range
    [InlineData(6, "attn_q")]               // past the trunk
    public void BadTarget_IsRefusedByName(int layer, string proj)
    {
        using var ad = new LoraAdapter("bad", NemoChonkLoraFixture.Rank, NemoChonkLoraFixture.Alpha, ["x"]);
        ad.AddLayerWeights(layer, proj, new LoraLayerWeights(LoraAdapter.AllocAligned(4 * NemoChonkLoraFixture.Rank), LoraAdapter.AllocAligned(NemoChonkLoraFixture.Rank * NemoChonkLoraFixture.Hidden), NemoChonkLoraFixture.Hidden, 4));
        var (f, model) = Load("base");
        using (f) using (model)
        {
            var ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(ad));
            Assert.Contains(proj.Split('.')[0], ex.Message, StringComparison.Ordinal);
        }
    }

    [Fact]
    public void WrongFactorShape_IsRefused()
    {
        using var ad = new LoraAdapter("shape", NemoChonkLoraFixture.Rank, NemoChonkLoraFixture.Alpha, ["x"]);
        ad.AddLayerWeights(0, "attn_q", new LoraLayerWeights(LoraAdapter.AllocAligned(7 * NemoChonkLoraFixture.Rank), LoraAdapter.AllocAligned(NemoChonkLoraFixture.Rank * NemoChonkLoraFixture.Hidden), NemoChonkLoraFixture.Hidden, 7));
        var (f, model) = Load("base");
        using (f) using (model)
            Assert.Contains("differs from the base projection", Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(ad)).Message);
    }

    [Fact]
    public void Host_DeclaresLoraAndDora_AndSitesMatchTheContract()
    {
        var (f, model) = Load("base");
        using (f) using (model)
        {
            IModel m = model;
            Assert.True(m.SupportsRuntimeLora);
            Assert.True(m.SupportsDoraLora);
            foreach (var (l, s) in NemoChonkLoraFixture.AllSites())
                Assert.Equal(NemoChonkLoraFixture.Dims(l, s), NemoChonkLoraSites.SiteShape(model.Config, l, s));
        }
    }

    // ───────────────────────────── PEFT (Mistral-format checkpoint names) ─────────────────────────────

    private static string CheckpointModule(string site)
    {
        if (NemoChonkLoraSites.TryParseExpertSite(site, out int e, out bool up)) return $"experts.{e}.{(up ? "w1" : "w2")}";
        return site switch
        {
            "attn_q" => "attention.wq", "attn_k" => "attention.wk", "attn_v" => "attention.wv", "attn_output" => "attention.wo", "attn_gate" => "attention.wo_gate",
            "ssm_alpha" => "attention.w_decay", "ssm_beta" => "attention.w_beta",
            "indexer.attn_q_b" => "attention.indexer.wq_b", "indexer.attn_k" => "attention.indexer.wk", "indexer.proj" => "attention.indexer.weights_proj",
            "ffn_up" => "ffn.ffn.w1", "ffn_down" => "ffn.ffn.w2", "ffn_gate_inp" => "gate", "ffn_latent_down" => "routed_expert_down_proj", "ffn_latent_up" => "routed_expert_up_proj",
            "ffn_up_shexp" => "shared_experts.w1", "ffn_down_shexp" => "shared_experts.w2",
            _ => throw new ArgumentException(site),
        };
    }

    private static bool IsFfnSite(string site) => site.StartsWith("ffn_", StringComparison.Ordinal);

    /// <summary>Writes <paramref name="ad"/> as a PEFT directory under checkpoint names: every fixture block has a mixer and an FFN, so block b's mixer is checkpoint layer 2b, its FFN 2b+1.</summary>
    private string WritePeft(LoraAdapter ad, Func<int, string, int>? checkpointLayer = null)
    {
        checkpointLayer ??= (b, site) => 2 * b + (IsFfnSite(site) ? 1 : 0);
        string dir = Path.Combine(_dir, "peft-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), $"{{\"r\":{NemoChonkLoraFixture.Rank},\"lora_alpha\":{NemoChonkLoraFixture.Alpha},\"peft_type\":\"LORA\",\"target_modules\":[\"x\"]}}");
        var st = new SafetensorsFixtureBuilder();
        foreach (var (l, site, _, w) in ad.EnumerateWeights()!)
        {
            string key = $"base_model.model.layers.{checkpointLayer(l, site)}.{CheckpointModule(site)}";
            const int r = NemoChonkLoraFixture.Rank;
            var up = new ReadOnlySpan<float>((void*)w.AHandle, w.OutputDim * r).ToArray();
            if (NemoChonkLoraFixture.IsSsm(l) && site is "attn_k" or "attn_v" or "ssm_beta")
            {
                // The checkpoint keeps these rows head-major [heads][3][x]; the converter (_reorder_updates) writes them update-major [3][heads][x] into the GGUF,
                // which is the order the programmatic adapter is in. Undo it here so the file holds what a PEFT run on the checkpoint would save.
                int H = NemoChonkLoraFixture.SsmHeads, U = NemoChonkLoraFixture.Updates, x = w.OutputDim / (H * U);
                var ckpt = new float[up.Length];
                for (int h = 0; h < H; h++) for (int u = 0; u < U; u++) for (int i = 0; i < x; i++)
                    Array.Copy(up, ((u * H + h) * x + i) * r, ckpt, ((h * U + u) * x + i) * r, r);
                up = ckpt;
            }
            st.AddFloat32(key + ".lora_A.weight", [r, w.InputDim], new ReadOnlySpan<float>((void*)w.BHandle, r * w.InputDim));
            st.AddFloat32(key + ".lora_B.weight", [w.OutputDim, r], up);
        }
        st.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        return dir;
    }

    /// <summary>A PEFT adapter under the checkpoint's module names, every site of every layer, loads to the same sites and gives the same logits as the programmatic adapter.</summary>
    [Fact]
    public void Peft_CheckpointNames_RemapLayers_AndMatchTheProgrammaticAdapter()
    {
        using var ad = NemoChonkLoraFixture.Adapter("prog", NemoChonkLoraFixture.AllSites());
        var (f, model) = Load("base");
        using (f) using (model)
        {
            using var peft = PeftAdapterLoader.LoadFromDirectory("peft", WritePeft(ad), model.Config);
            var want = ad.EnumerateWeights()!.Select(e => (e.Layer, e.Proj)).OrderBy(x => x.Layer).ThenBy(x => x.Proj, StringComparer.Ordinal);
            var got = peft.EnumerateWeights()!.Select(e => (e.Layer, e.Proj)).OrderBy(x => x.Layer).ThenBy(x => x.Proj, StringComparer.Ordinal);
            Assert.Equal(want, got);
            float d = MaxAbsDiff(Prefill(model, peft), Prefill(model, ad));
            _out.WriteLine($"PEFT vs programmatic: {d:E2}");
            Assert.True(d < 1e-5f, $"PEFT vs programmatic {d:E2}");
        }
    }

    /// <summary>
    /// An adapter GGUF in llama.cpp's names (<c>blk.N.&lt;site&gt;.weight.lora_{a,b}</c>, experts as the stacked <c>ffn_{up,down}_exps</c> pairs <c>convert_lora_to_gguf.py</c>
    /// writes, the head as <c>output</c>) loads to the same per-expert sites and gives the same logits as the programmatic adapter.
    /// </summary>
    [Fact]
    public void GgufAdapter_LlamaCppNames_IncludingStackedExperts_MatchTheProgrammaticAdapter()
    {
        using var ad = NemoChonkLoraFixture.Adapter("prog", NemoChonkLoraFixture.AllSites().Append((LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite)));
        const int r = NemoChonkLoraFixture.Rank;
        var w = new GgufWriter();
        w.AddString("general.architecture", "nemochonk");
        w.AddString("general.type", "adapter");
        w.AddString("adapter.type", "lora");
        w.AddFloat32("adapter.lora.alpha", NemoChonkLoraFixture.Alpha);
        static byte[] Bytes(nint h, int n) => new ReadOnlySpan<byte>((void*)h, n * 4).ToArray();
        var stacked = new Dictionary<string, (List<byte[]> B, List<byte[]> A, int In, int Out)>();
        foreach (var (l, site, _, lw) in ad.EnumerateWeights()!)
        {
            if (NemoChonkLoraSites.TryParseExpertSite(site, out _, out bool up))
            {
                string key = $"blk.{l}.{(up ? "ffn_up_exps" : "ffn_down_exps")}.weight";
                if (!stacked.TryGetValue(key, out var st)) stacked[key] = st = ([], [], lw.InputDim, lw.OutputDim);
                st.B.Add(Bytes(lw.BHandle, r * lw.InputDim)); st.A.Add(Bytes(lw.AHandle, lw.OutputDim * r));
                continue;
            }
            string name = l == LoraAdapter.ModelLayerIndex ? "output.weight" : $"blk.{l}.{site}.weight";
            w.AddTensor(name + ".lora_a", [lw.InputDim, r], (uint)QuantizationType.F32, Bytes(lw.BHandle, r * lw.InputDim));
            w.AddTensor(name + ".lora_b", [r, lw.OutputDim], (uint)QuantizationType.F32, Bytes(lw.AHandle, lw.OutputDim * r));
        }
        foreach (var (name, st) in stacked)   // experts were enumerated in index order: slab j is expert j
        {
            w.AddTensor(name + ".lora_a", [st.In, r, st.B.Count], (uint)QuantizationType.F32, st.B.SelectMany(b => b).ToArray());
            w.AddTensor(name + ".lora_b", [r, st.Out, st.A.Count], (uint)QuantizationType.F32, st.A.SelectMany(b => b).ToArray());
        }
        string path = Path.Combine(_dir, "adapter.gguf");
        File.WriteAllBytes(path, w.Build());
        var (f, model) = Load("base");
        using (f) using (model)
        {
            using var gguf = GgufLoraAdapterLoader.Load("gguf", path, model.Config, narrowF32ToF16: false);
            var want = ad.EnumerateWeights()!.Select(e => (e.Layer, e.Proj)).OrderBy(x => x.Layer).ThenBy(x => x.Proj, StringComparer.Ordinal);
            var got = gguf.EnumerateWeights()!.Select(e => (e.Layer, e.Proj)).OrderBy(x => x.Layer).ThenBy(x => x.Proj, StringComparer.Ordinal);
            Assert.Equal(want, got);
            float d = MaxAbsDiff(Prefill(model, gguf), Prefill(model, ad));
            _out.WriteLine($"GGUF adapter vs programmatic: {d:E2}");
            Assert.True(d < 1e-5f, $"GGUF adapter vs programmatic {d:E2}");
        }
    }

    /// <summary>A mixer module on an FFN checkpoint layer (an adapter trained on another layer pattern) is refused by name, not silently mapped to a neighbouring block.</summary>
    [Fact]
    public void Peft_WrongHalfOfBlock_IsRefused()
    {
        using var ad = NemoChonkLoraFixture.Adapter("prog", [(2, "attn_q")]);
        var (f, model) = Load("base");
        using (f) using (model)
        {
            var ex = Assert.Throws<InvalidDataException>(() => PeftAdapterLoader.LoadFromDirectory("peft", WritePeft(ad, (b, _) => 2 * b + 1), model.Config));
            Assert.Contains("not a mixer layer", ex.Message);
        }
    }

    /// <summary>Both adapter overloads that carry an MTP state refuse it (no nextn block loaded yet) instead of running without it.</summary>
    [Fact]
    public void MtpState_WithAdapter_IsRefused()
    {
        using var ad = NemoChonkLoraFixture.Adapter("a", NemoChonkLoraFixture.Group("attn_q"));
        var (f, model) = Load("base");
        using (f) using (model)
        {
            var mtp = new FakeMtp();
            Assert.Throws<NotSupportedException>(() => model.Forward(NemoChonkLoraFixture.Prompt, Enumerable.Range(0, 9).ToArray(), -1, null, ad, mtp).Dispose());
            Assert.Throws<NotSupportedException>(() => model.Forward(NemoChonkLoraFixture.Prompt, Enumerable.Range(0, 9).ToArray(), -1, null, ad, mtp, true).Dispose());
        }
    }

    /// <summary>
    /// The converter's <c>_reorder_updates</c> on SSM wk / wv / w_beta, applied to the up factor: rows <c>[heads][3][x]</c> become <c>[3][heads][x]</c>, checked row by
    /// row against the formula (end to end through PEFT in <see cref="Peft_CheckpointNames_RemapLayers_AndMatchTheProgrammaticAdapter"/>).
    /// </summary>
    [Fact]
    public void ReorderUpdates_IsTheConvertersHeadUpdateTranspose()
    {
        const int heads = 2, updates = 3, x = 4, width = 5;
        var data = new float[heads * updates * x * width];
        for (int i = 0; i < data.Length; i++) data[i] = i;
        fixed (float* p = data) PeftAdapterLoader.ReorderUpdates((byte*)p, heads, updates, x, width * sizeof(float));
        for (int h = 0; h < heads; h++)
            for (int u = 0; u < updates; u++)
                for (int r = 0; r < x; r++)
                    for (int c = 0; c < width; c++)
                        Assert.Equal((((h * updates + u) * x + r) * width) + c, data[(((u * heads + h) * x + r) * width) + c]);
    }

    private sealed class FakeMtp : IMtpState
    {
        public int CurrentLength => 0;
        public void Rollback(int length) { }
        public ReadOnlySpan<float> CapturedHiddenRows => default;
        public int CapturedRowCount => 0;
        public int HiddenSize => 0;
        public void SeedFromCapturedRow(int rowIndex) { }
        public void Dispose() { }
    }
}
