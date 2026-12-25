using System.Runtime.InteropServices;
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
}
