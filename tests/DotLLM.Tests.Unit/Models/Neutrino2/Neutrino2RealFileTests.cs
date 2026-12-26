using System.Runtime.InteropServices;
using DotLLM.Models.Gguf;
using DotLLM.Models.Neutrino2;
using DotLLM.Tests.Integration.Fixtures;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Neutrino2;

/// <summary>
/// Real-file checks against FermionResearch/Neutrino-2 (#2498). The two containers encode the same weights in different layouts,
/// so each one is an exact oracle for the other's layout decoder. Skipped unless both files resolve (never downloaded in CI).
/// </summary>
public sealed class Neutrino2RealFileTests
{
    private static FixtureLocation Mac() =>
        TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_MAC", "FermionResearch", "Neutrino-2", "neutrino-2-mac.weights");

    private static FixtureLocation Server() =>
        TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_SERVER", "FermionResearch", "Neutrino-2", "neutrino-2-server.weights");

    private static (Neutrino2Weights Mac, Neutrino2Weights Server) OpenBoth()
    {
        var m = Mac();
        var s = Server();
        Skip.IfNot(m.Found, m.SkipMessage("FermionResearch/Neutrino-2 neutrino-2-mac.weights (4.8 GB)"));
        Skip.IfNot(s.Found, s.SkipMessage("FermionResearch/Neutrino-2 neutrino-2-server.weights (4.8 GB)"));
        return (Neutrino2Weights.Open(m.Path!), Neutrino2Weights.Open(s.Path!));
    }

    [SkippableFact]
    public void Headers_Parse_AndServerShaMatchesForSampledEntries()
    {
        var (mac, srv) = OpenBoth();
        using (mac)
        using (srv)
        {
            Assert.Equal("fermion_v51_mac_v1", mac.Format);
            Assert.Equal("fermion_v51_wire_v1", srv.Format);
            Assert.Equal(1149, mac.Entries.Count);
            Assert.Equal("inkling2_loop", mac.Header.RootElement.GetProperty("config").GetProperty("model_type").GetString());
            foreach (string key in new[] { "L00/dn::alpha", "L00/gu::rates", "L0.self_attn.q_proj.linear/q", "L6.self_attn.k_proj.linear/sc", "lut/exp_lut_i8" })
                Assert.True(srv.VerifySha256(srv[key]), $"SHA-256 mismatch for {key}");
            // Same alpha bytes in both containers.
            Assert.True(mac.Bytes(mac["L00.moe.dn_al"]).SequenceEqual(srv.Bytes(srv["L00/dn::alpha"])));
        }
    }

    [SkippableTheory]
    [InlineData("L00.attn.q", "L0.self_attn.q_proj.linear", 4)]
    [InlineData("L06.attn.k", "L6.self_attn.k_proj.linear", 5)]
    [InlineData("L00.attn.o", "L0.self_attn.o_proj.linear", 4)]
    public void Nf_MacTiledDecode_EqualsServerRowMajorDecode(string macPrefix, string srvGroup, int bits)
    {
        var (mac, srv) = OpenBoth();
        using (mac)
        using (srv)
        {
            var shape = srv[srvGroup + "/shape"].Value!.Value;
            int n = shape[0].GetInt32(), k = shape[1].GetInt32();
            Assert.Equal(bits, srv[srvGroup + "/bits"].Value!.Value.GetInt32());
            var sSc = srv.Bytes(srv[srvGroup + "/sc"]);
            int group = Neutrino2Codecs.NfGroupSize(n, k, sSc.Length / 2);
            Assert.Equal(srv[srvGroup + "/gsize"].Value!.Value.GetInt32(), group);
            var sPay = srv.Bytes(srv[srvGroup + "/q"]);
            var mPay = mac.Bytes(mac[macPrefix + ".pay"]);
            var mSc = mac.Bytes(mac[macPrefix + ".sc"]);

            var a = new float[k];
            var b = new float[k];
            // Every 7th row covers every tile row and both halves of each 64-row pair.
            for (int r = 0; r < n; r += 7)
            {
                Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Server, sPay, sSc, bits, group, k, r, a);
                Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Mac, mPay, mSc, bits, group, k, r, b);
                Assert.True(a.AsSpan().SequenceEqual(b), $"{macPrefix} row {r} differs between layouts");
            }
        }
    }

    [SkippableFact]
    public void ExpandedLut_EqualsMacCb128k_ForBothCodebooks()
    {
        var (mac, srv) = OpenBoth();
        using (mac)
        using (srv)
        {
            foreach (string pre in new[] { "exp", "vocab" })
            {
                var lut = MemoryMarshal.Cast<byte, sbyte>(srv.Bytes(srv["lut/" + pre + "_lut_i8"]));
                var cb = new float[16384 * 4];
                Neutrino2Codecs.ExpandTrellisCodebook(lut, cb);
                var want = MemoryMarshal.Cast<byte, Half>(mac.Bytes(mac[pre + "_cb128k"]));
                for (int i = 0; i < cb.Length; i++) Assert.True(cb[i] == (float)want[i], $"{pre} cb[{i}] = {cb[i]} vs {(float)want[i]}");
            }
        }
    }

    [SkippableFact]
    public void Q8G64_SideTensor_MatchesMacNativeCopy()
    {
        var (mac, srv) = OpenBoth();
        using (mac)
        using (srv)
        {
            var e = srv["side/layers.0.mlp.gate.weight"];
            int qLen = e.Value!.Value.GetProperty("q_len").GetInt32();
            int g = e.Value!.Value.GetProperty("gsize").GetInt32();
            var got = new float[qLen];
            Neutrino2Codecs.DecodeQ8G64(srv.Bytes(e), qLen, g, got);
            var want = MemoryMarshal.Cast<byte, Half>(mac.Bytes(mac["side.layers.0.mlp.gate.weight"]));
            double num = 0, den = 0, maxAbs = 0;
            for (int i = 0; i < qLen; i++)
            {
                double w = (double)want[i], d = got[i] - w;
                num += d * d; den += w * w; maxAbs = Math.Max(maxAbs, Math.Abs(w));
            }
            // q8 with a per-64 absmax scale: relative RMS error is ~1/(2·127·√3) of the group range; a wrong layout is ~1.4.
            Assert.True(Math.Sqrt(num / den) < 0.03, $"relative RMS {Math.Sqrt(num / den)}");
        }
    }

    [SkippableTheory]
    [InlineData("side/layers.3.mlp.gate.weight", 2304, 128)]
    [InlineData("side/layers.9.k_message_gate.down_proj.weight", 4608, 64)]
    [InlineData("side/layers.9.k_message_gate.forget_gate_proj.weight", 64, 2304)]
    public unsafe void Q8Linear_InPlaceGemm_EqualsScalarDecodeMatmul(string key, int inDim, int outDim)
    {
        var (mac, srv) = OpenBoth();
        using (mac)
        using (srv)
        {
            var e = srv[key];
            var w = new float[inDim * outDim];
            Neutrino2Codecs.DecodeQ8G64(srv.Bytes(e), w.Length, e.Value!.Value.GetProperty("gsize").GetInt32(), w);
            const int n = 3;
            var rng = new Random(2498);
            var x = new float[n * inDim];
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
            var y = new float[n * outDim];
            var lin = new Neutrino2Q8Linear(srv, key, inDim, outDim);
            fixed (float* xp = x, yp = y) lin.Gemm(xp, yp, n);
            for (int t = 0; t < n; t++)
                for (int o = 0; o < outDim; o++)
                {
                    double want = 0;
                    for (int i = 0; i < inDim; i++) want += (double)w[o * inDim + i] * x[t * inDim + i];
                    Assert.True(Math.Abs(y[t * outDim + o] - want) <= 1e-4 * Math.Sqrt(inDim) * (1 + Math.Abs(want)), $"{key} t{t} o{o}: {y[t * outDim + o]} vs {want}");
                }
        }
    }

    private static FixtureLocation Reference() =>
        TestFixtureResolver.ResolveFile("DOTLLM_INKLING2_NVFP4_GGUF", "ggml-org", "Inkling-2-Mini-GGUF", "Inkling-2-Mini-NVFP4.gguf");

    /// <summary>Row <paramref name="row"/> of a Q8_0 GGUF matrix ([N, K], K contiguous) as f32.</summary>
    private static unsafe float[] Q8Row(GgufFile g, string name, int k, int row)
    {
        byte* p = (byte*)g.TensorDataPointer(name) + (long)row * (k / 32) * 34;
        var r = new float[k];
        for (int b = 0; b < k / 32; b++)
        {
            float d = (float)*(Half*)(p + b * 34);
            for (int j = 0; j < 32; j++) r[b * 32 + j] = d * ((sbyte*)(p + b * 34 + 2))[j];
        }
        return r;
    }

    /// <summary>
    /// Substitution gate for r51 + nf (#2498): against the pre-QAD Inkling-2-Mini weights (Q8_0 attention in the ggml-org NVFP4
    /// GGUF), <c>DotNfRow(W', ApplyR51(x))</c> must reproduce <c>W·x</c> in direction (cosine) and magnitude (least-squares scale).
    /// Swapping Q for Qᵀ (a plausible convention error that the dense-matrix unit test cannot see) must break it.
    /// </summary>
    [SkippableTheory]
    [InlineData("L00.attn.q", "blk.0.attn_q.weight", "attn_in", 3072, 2304)]
    [InlineData("L00.attn.o", "blk.0.attn_output.weight", "o_in", 2304, 3072)]
    public void R51Nf_ReproducesReferenceProjection_AndQTransposeDoesNot(string macPrefix, string ggufName, string space, int n, int k)
    {
        var m = Mac();
        var r = Reference();
        Skip.IfNot(m.Found, m.SkipMessage("FermionResearch/Neutrino-2 neutrino-2-mac.weights (4.8 GB)"));
        Skip.IfNot(r.Found, r.SkipMessage("ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-NVFP4.gguf (17.6 GB)"));
        using var mac = Neutrino2Weights.Open(m.Path!);
        using var g = GgufFile.Open(r.Path!);

        float[] sg = MemoryMarshal.Cast<byte, float>(mac.Bytes(mac["L00.sg." + space])).ToArray();
        float[] q = MemoryMarshal.Cast<byte, float>(mac.Bytes(mac["L00.Q." + space])).ToArray();
        int kq = (int)Math.Round(Math.Sqrt(q.Length));
        float[] qt = new float[q.Length];
        for (int i = 0; i < kq; i++) for (int j = 0; j < kq; j++) qt[i * kq + j] = q[j * kq + i];
        var pay = mac.Bytes(mac[macPrefix + ".pay"]);
        var sc = mac.Bytes(mac[macPrefix + ".sc"]);
        int group = Neutrino2Codecs.NfGroupSize(n, k, sc.Length / 2);

        var rng = new Random(2498);
        float[] x = Enumerable.Range(0, k).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        float[] xr = (float[])x.Clone(), xt = (float[])x.Clone();
        Neutrino2Codecs.ApplyR51(xr, sg, q, kq);
        Neutrino2Codecs.ApplyR51(xt, sg, qt, kq);

        double rr = 0, dd = 0, rd = 0, tt = 0, rt = 0;
        for (int row = 0; row < n; row += n / 64)
        {
            float[] w = Q8Row(g, ggufName, k, row);
            double want = 0;
            for (int c = 0; c < k; c++) want += w[c] * x[c];
            double got = Neutrino2Codecs.DotNfRow(Neutrino2Flavor.Mac, pay, sc, 4, group, k, row, xr);
            double bad = Neutrino2Codecs.DotNfRow(Neutrino2Flavor.Mac, pay, sc, 4, group, k, row, xt);
            rr += want * want; dd += got * got; rd += want * got; tt += bad * bad; rt += want * bad;
        }
        double cos = rd / Math.Sqrt(rr * dd), ls = rd / dd, cosBad = rt / Math.Sqrt(rr * tt);
        Assert.True(cos >= 0.98, $"cosine {cos:F4} vs reference");
        Assert.InRange(ls, 0.97, 1.02);
        Assert.True(Math.Abs(cosBad) < 0.5, $"Qᵀ substitution still agrees: cosine {cosBad:F4}");
    }
}

/// <summary>
/// Held-out validation of the fitted trellis hash (#2498): layers 5 and 11 were excluded from the fit. Decoded expert rows must
/// track the rotated Inkling-2-Mini NVFP4 reference (cosine at or above the fit's measured held-out quality, minus a margin), the
/// per-row <c>alpha</c> must track the reference row scale, and a perturbed table (every index moved to its neighbouring lut row)
/// must not.
/// </summary>
public sealed class Neutrino2TrellisRealFileTests
{
    [SkippableFact]
    public void TrellisCodebookNorm_PinnedForBothLuts()
    {
        var m = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_MAC", "FermionResearch", "Neutrino-2", "neutrino-2-mac.weights");
        var s = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_SERVER", "FermionResearch", "Neutrino-2", "neutrino-2-server.weights");
        Skip.IfNot(m.Found && s.Found, "Neutrino-2 containers not found");
        using var mac = Neutrino2Weights.Open(m.Path!);
        using var srv = Neutrino2Weights.Open(s.Path!);
        // The values the fermion-runtime KL sweep was run against (#2498): experts 0.8648, vocabulary tail 0.8857.
        Assert.Equal(0.8648, Neutrino2Codecs.TrellisCodebookNorm(MemoryMarshal.Cast<byte, sbyte>(srv.Bytes(srv["lut/exp_lut_i8"]))), 3);
        Assert.Equal(0.8857, Neutrino2Codecs.TrellisCodebookNorm(MemoryMarshal.Cast<byte, sbyte>(mac.Bytes(mac["vocab_lut_i8"]))), 3);
    }

    /// <summary>
    /// The production expert wiring (<c>Neutrino2Experts</c>) must apply the unit-RMS codebook norm and the per-row alpha: its GEMM
    /// output is compared with an independent decode (<c>DecodeTrellisBlock</c> at <c>alpha · 32/rms(lut)</c>, rms computed here) dotted
    /// with the rotated input. Catches the norm or alpha being dropped in the wiring, which the codec tests cannot see (#2498).
    /// </summary>
    [SkippableTheory]
    [InlineData(5, "gu", 7)]   // rate 4
    [InlineData(11, "dn", 64)]
    public unsafe void ExpertWiring_AppliesCodebookNormAndAlpha(int layer, string kind, int expert)
    {
        var s = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_SERVER", "FermionResearch", "Neutrino-2", "neutrino-2-server.weights");
        var m = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_MAC", "FermionResearch", "Neutrino-2", "neutrino-2-mac.weights");
        Skip.IfNot(s.Found && m.Found, "Neutrino-2 containers not found");
        using var srv = Neutrino2Weights.Open(s.Path!);
        using var mac = Neutrino2Weights.Open(m.Path!);
        const int H = 2304, ff = 1152;
        int rows = kind == "gu" ? 2 * ff : H, cols = kind == "gu" ? H : ff;
        var lut = MemoryMarshal.Cast<byte, sbyte>(srv.Bytes(srv["lut/exp_lut_i8"])).ToArray();
        double ss = 0; foreach (sbyte v in lut) ss += v * v;
        float norm = (float)(32.0 / Math.Sqrt(ss / lut.Length));

        var rng = new Random(layer * 1000 + expert);
        var x = new float[cols];
        for (int i = 0; i < cols; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        var y = new float[rows];
        var experts = new Neutrino2Experts(srv, mac, layer, H, ff) { Scale = 1f };
        fixed (float* xp = x, yp = y)
        {
            if (kind == "gu") experts.GateUp(expert, xp, yp, 1); else experts.Down(expert, xp, yp, 1);
        }

        var xr = new float[cols];
        fixed (float* xp = x) R51Space.FromMac(mac, $"L{layer:00}", kind).Rotate(xp, xr, 1);
        var ex = srv.ExpertTrellis(layer, kind, expert, rows, cols);
        var w = new float[cols];
        double num = 0, den = 0;
        for (int r = 0; r < rows; r += 37)
        {
            for (int b = 0; b < ex.BlocksPerRow; b++)
                Neutrino2Codecs.DecodeTrellisBlock(ex.Block(r, b), ex.Rate, lut, Neutrino2TrellisHash.Map, ex.Alpha(r) * norm, w.AsSpan(b * 576, 576));
            double want = 0; for (int i = 0; i < cols; i++) want += (double)w[i] * xr[i];
            num += (y[r] - want) * (y[r] - want); den += want * want;
        }
        Assert.True(Math.Sqrt(num / den) < 1e-4, $"relative error {Math.Sqrt(num / den)}");
    }

    [SkippableTheory]
    [InlineData(5, "gu", 7, 0.77)]   // rate 4
    [InlineData(5, "dn", 7, 0.79)]   // rate 4
    [InlineData(11, "gu", 64, 0.915)] // rate 7
    public unsafe void MeasuredHash_TracksRotatedReference_OnHeldOutLayers(int layer, string kind, int expert, double minCos)
    {
        var s = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_SERVER", "FermionResearch", "Neutrino-2", "neutrino-2-server.weights");
        var m = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_MAC", "FermionResearch", "Neutrino-2", "neutrino-2-mac.weights");
        var r = TestFixtureResolver.ResolveFile("DOTLLM_INKLING2_NVFP4_GGUF", "ggml-org", "Inkling-2-Mini-GGUF", "Inkling-2-Mini-NVFP4.gguf");
        Skip.IfNot(s.Found, s.SkipMessage("FermionResearch/Neutrino-2 neutrino-2-server.weights (4.8 GB)"));
        Skip.IfNot(m.Found, m.SkipMessage("FermionResearch/Neutrino-2 neutrino-2-mac.weights (4.8 GB)"));
        Skip.IfNot(r.Found, r.SkipMessage("ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-NVFP4.gguf (17.6 GB)"));
        using var srv = Neutrino2Weights.Open(s.Path!);
        using var mac = Neutrino2Weights.Open(m.Path!);
        using var g = GgufFile.Open(r.Path!);

        string L = $"L{layer:00}";
        int n = 2304, k = kind == "gu" ? 2304 : 1152;
        var ex = srv.ExpertTrellis(layer, kind, expert, n, k);
        int rate = ex.Rate, blocksPerRow = ex.BlocksPerRow;
        var lut = MemoryMarshal.Cast<byte, sbyte>(srv.Bytes(srv["lut/exp_lut_i8"]));
        float[] sg = MemoryMarshal.Cast<byte, float>(mac.Bytes(mac[$"{L}.sg.{kind}"])).ToArray();
        float[] q = MemoryMarshal.Cast<byte, float>(mac.Bytes(mac[$"{L}.Q.{kind}"])).ToArray();
        int kq = (int)Math.Round(Math.Sqrt(q.Length));

        var hash = Neutrino2TrellisHash.Map;
        var bad = new ushort[hash.Length];
        for (int i = 0; i < bad.Length; i++) bad[i] = (ushort)(hash[i] ^ 1);

        string gname = kind == "gu" ? $"blk.{layer}.ffn_gate_up_exps.weight" : $"blk.{layer}.ffn_down_exps.weight";
        nint expBase = g.TensorDataPointer(gname) + (nint)((long)expert * n * k / 64 * 36);
        float[] w = new float[k], d = new float[k], db = new float[k];
        double wd = 0, ww = 0, dd = 0, wb = 0, bbs = 0;
        var betas = new List<double>(); var alphas = new List<double>();
        for (int row = 0; row < n; row += n / 64)
        {
            DotLLM.Cpu.Kernels.Dequantize.DequantizeNvfp4(expBase + (nint)((long)row * k / 64 * 36), k, w);
            Neutrino2Codecs.ApplyR51(w, sg, q, kq);
            float a = ex.Alpha(row);
            for (int b = 0; b < blocksPerRow; b++)
            {
                var blk = ex.Block(row, b);
                Neutrino2Codecs.DecodeTrellisBlock(blk, rate, lut, hash, a, d.AsSpan(b * 576, 576));
                Neutrino2Codecs.DecodeTrellisBlock(blk, rate, lut, bad, a, db.AsSpan(b * 576, 576));
            }
            double rwd = 0, rdd = 0;
            for (int c = 0; c < k; c++)
            {
                wd += w[c] * d[c]; ww += w[c] * w[c]; dd += d[c] * d[c]; wb += w[c] * db[c]; bbs += db[c] * db[c];
                rwd += w[c] * d[c] / a; rdd += d[c] / a * (d[c] / a);
            }
            betas.Add(rwd / rdd); alphas.Add(a);
        }
        double cos = wd / Math.Sqrt(ww * dd), cosBad = wb / Math.Sqrt(ww * bbs);
        double corr = Correlation(betas, alphas);
        Assert.True(cos >= minCos, $"held-out cosine {cos:F4} < {minCos} (rate {rate})");
        Assert.True(cosBad < cos - 0.25, $"perturbed table still agrees: {cosBad:F4} vs {cos:F4}");
        Assert.True(corr >= 0.75, $"alpha does not track the reference row scale: corr {corr:F3}");
    }

    private static double Correlation(List<double> x, List<double> y)
    {
        double mx = x.Average(), my = y.Average(), sxy = 0, sxx = 0, syy = 0;
        for (int i = 0; i < x.Count; i++) { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) * (x[i] - mx); syy += (y[i] - my) * (y[i] - my); }
        return sxy / Math.Sqrt(sxx * syy);
    }
}

/// <summary>Vocabulary tiers (#2498) against the Inkling-2-Mini NVFP4 GGUF's Q8_0 embedding and LM head (cosine per tier, sampled rows).</summary>
public sealed class Neutrino2VocabRealFileTests
{
    [SkippableFact]
    public unsafe void EmbedAndHeadTiers_TrackTheReference()
    {
        var s = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_SERVER", "FermionResearch", "Neutrino-2", "neutrino-2-server.weights");
        var m = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_MAC", "FermionResearch", "Neutrino-2", "neutrino-2-mac.weights");
        var r = TestFixtureResolver.ResolveFile("DOTLLM_INKLING2_NVFP4_GGUF", "ggml-org", "Inkling-2-Mini-GGUF", "Inkling-2-Mini-NVFP4.gguf");
        Skip.IfNot(s.Found && m.Found && r.Found, "Neutrino-2 containers or the NVFP4 GGUF not found");
        using var srv = Neutrino2Weights.Open(s.Path!);
        using var mac = Neutrino2Weights.Open(m.Path!);
        using var g = GgufFile.Open(r.Path!);
        var v = new Neutrino2Vocab(mac, srv);
        const int C = 2304;
        float[] Ref(string name, int tok)
        {
            byte* p = (byte*)g.TensorDataPointer(name) + (long)tok * (C / 32) * 34;
            var o = new float[C];
            for (int b = 0; b < C / 32; b++) { float d = (float)*(Half*)(p + b * 34); for (int j = 0; j < 32; j++) o[b * 32 + j] = d * ((sbyte*)(p + b * 34 + 2))[j]; }
            return o;
        }
        static double Cos(float[] a, float[] b) { double ab = 0, aa = 0, bb = 0; for (int i = 0; i < a.Length; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; } return ab / Math.Sqrt(aa * bb); }

        var tier = mac.Bytes(mac["embed.tier_of_tok"]);
        double[] minEmbed = [0.99, 0.98, 0.92, 0.9999];
        var row = new float[C];
        for (int t = 0; t < 4; t++)
        {
            int seen = 0;
            for (int tok = 0; tok < tier.Length && seen < 6; tok++)
            {
                if (tier[tok] != t) continue;
                if (seen++ > 0 && tok % 7 != 0) { seen--; continue; }
                v.EmbedRow(tok, row);
                double c = Cos(row, Ref("token_embd.weight", tok));
                Assert.True(c >= minEmbed[t], $"embed tier {t} token {tok}: cosine {c:F4}");
            }
        }
        // LM head: logits of a random hidden must match the reference head's logits per tier
        var rng = new Random(2498);
        float[] x = Enumerable.Range(0, C).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        float[] logits = new float[v.Out];
        fixed (float* xp = x) fixed (float* lp = logits) v.Gemm(xp, lp, 1);
        var inv = MemoryMarshal.Cast<byte, uint>(mac.Bytes(mac["head.inv_perm"]));
        double[] num = new double[4], dd = new double[4], rr = new double[4];
        for (int tok = 0; tok < v.Out; tok += 97)
        {
            uint p = inv[tok]; int t = p < 32768 ? 0 : p < 98304 ? 1 : p < 200000 ? 2 : 3;
            var w = Ref("output.weight", tok); double want = 0; for (int i = 0; i < C; i++) want += w[i] * x[i];
            num[t] += want * logits[tok]; dd[t] += logits[tok] * logits[tok]; rr[t] += want * want;
        }
        double[] minHead = [0.99, 0.97, 0.85, 0.99];   // t3 measured 0.879 with the earlier fitted table (floor kept; trellis r8)
        for (int t = 0; t < 4; t++)
            if (dd[t] > 0) Assert.True(num[t] / Math.Sqrt(dd[t] * rr[t]) >= minHead[t], $"head tier {t}: cosine {num[t] / Math.Sqrt(dd[t] * rr[t]):F4}");
    }
}

/// <summary>
/// Side-tensor map (#2498): the Mac side tensors, after the layout changes <c>ApplyNeutrino2</c> applies, must match the Inkling-2-Mini
/// GGUF's F32 tensors (QAD changes them only slightly), and must NOT match without the change (substitution arm).
/// </summary>
public sealed class Neutrino2SideMapRealFileTests
{
    [SkippableFact]
    public unsafe void SideTensors_MatchTheGguf_WithTheirLayoutChanges()
    {
        var m = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_MAC", "FermionResearch", "Neutrino-2", "neutrino-2-mac.weights");
        var r = TestFixtureResolver.ResolveFile("DOTLLM_INKLING2_NVFP4_GGUF", "ggml-org", "Inkling-2-Mini-GGUF", "Inkling-2-Mini-NVFP4.gguf");
        Skip.IfNot(m.Found && r.Found, "Neutrino-2 Mac container or the NVFP4 GGUF not found");
        using var mac = Neutrino2Weights.Open(m.Path!);
        using var g = GgufFile.Open(r.Path!);
        float[] G(string name, int count) => new ReadOnlySpan<float>((void*)g.TensorDataPointer(name), count).ToArray();
        float[] M(string name) => MemoryMarshal.Cast<byte, float>(mac.Bytes(mac[name])).ToArray();
        static double Cos(float[] a, float[] b) { double ab = 0, aa = 0, bb = 0; for (int i = 0; i < a.Length; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; } return ab / Math.Sqrt(aa * bb); }

        foreach (int l in new[] { 5, 11, 17, 23 })   // the global layers
            foreach (string q in new[] { "k", "v" })
            {
                float[] src = M($"side.layers.{l}.self_attn.{q}_proj.sconv.static_weight"), want = G($"blk.{l}.attn_{q}_conv.weight", src.Length);
                double ok = Cos(Neutrino2SideLayout.StaticConvToGguf(src, 4), want);
                Assert.True(ok > 0.999, $"L{l} {q} static conv: cosine {ok:F4}");
                // without the time reversal (transpose only) the map must fail
                var tOnly = new float[src.Length]; int c = src.Length / 4;
                for (int k = 0; k < 4; k++) for (int i = 0; i < c; i++) tOnly[i * 4 + k] = src[k * c + i];
                Assert.True(Cos(tOnly, want) < 0.6, $"L{l} {q}: transpose-only still matches");
            }
        foreach (int l in new[] { 0, 5, 11 })
        {
            float[] src = M($"side.layers.{l}.self_attn.relative_position_bias.proj"), want = G($"blk.{l}.attn_rel_bias.weight", src.Length);
            Assert.True(Cos(Neutrino2SideLayout.RelBiasToGguf(src, 16), want) > 0.999, $"L{l} rel bias");
            Assert.True(Math.Abs(Cos(src, want)) < 0.6, $"L{l} rel bias matches untransposed");
            foreach (var (mn, gn) in new[] { ("post_attention_layernorm.weight", "ffn_norm.weight"), ("mlp_input.query", "ffn_res_query.weight"),
                                             ("post_attention_convolution.conv1d.weight", "attn_post_conv.weight"), ("self_attn.q_proj.norm.scale", "attn_q_clip.weight") })
            {
                float[] a = M($"side.layers.{l}.{mn}");
                Assert.True(Cos(a, G($"blk.{l}.{gn}", a.Length)) > 0.999, $"L{l} {mn} -> {gn}");
            }
        }
    }
}
