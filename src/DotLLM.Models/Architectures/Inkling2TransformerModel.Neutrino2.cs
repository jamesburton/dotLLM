using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Models.Neutrino2;

namespace DotLLM.Models.Architectures;

public sealed unsafe partial class Inkling2TransformerModel
{
    private Neutrino2Weights? _n2Mac, _n2Srv;
    private Neutrino2Vocab? _n2Vocab;

    /// <summary>The Neutrino-2 groups this model runs (#2498); <see cref="Neutrino2Groups.None"/> for a plain GGUF model.</summary>
    public Neutrino2Groups Neutrino2Groups { get; private set; }

    /// <summary>The per-layer Neutrino-2 expert decoders (null entries when the experts come from the GGUF).</summary>
    internal Neutrino2Experts?[] Neutrino2ExpertDecoders => _layers.Select(l => l.N2Experts).ToArray();

    /// <summary>
    /// Re-points weight groups of a loaded GGUF Inkling-2-Mini model at the Neutrino-2 containers (#2498), read in place: nf attention
    /// with r51 on the activation and EoRA, trellis experts, and the side tensors (f32 / f16 views of the Mac container; the few that
    /// need a layout change - relative-bias tables and the global layers' static conv taps - are small owned copies). Both
    /// containers must outlive the model.
    /// </summary>
    internal void ApplyNeutrino2(Neutrino2Weights mac, Neutrino2Weights srv, Neutrino2Groups groups)
    {
        if (mac.Flavor != Neutrino2Flavor.Mac || srv.Flavor != Neutrino2Flavor.Server) throw new ArgumentException("Need the Mac and the server containers.");
        _n2Mac = mac; _n2Srv = srv;
        if ((groups & Neutrino2Groups.Vocab) != 0)
        {
            var v = new Neutrino2Vocab(mac, srv);
            if (v.Out != _vocab) throw new InvalidDataException($"Neutrino-2 vocabulary {v.Out} != model vocabulary {_vocab}.");
            _n2Vocab = v;
            _output = new MatRef(0, QuantizationType.F32, _hidden, _vocab, v);
        }
        int H = _hidden, ff = _c.ExpertFfLength;

        F32Ref MacF32(string name, long offsetFloats = 0, int? count = null)
        {
            var e = mac[name];
            if (e.DType != "<f4") throw new InvalidDataException($"{name} is {e.DType}, expected <f4.");
            int n = count ?? checked((int)(e.Bytes / 4));
            return new F32Ref((nint)(mac.Pointer(e) + offsetFloats * 4), n);
        }
        MatRef MacMat(string name, int inDim, int outDim, long offsetElems = 0)
        {
            var e = mac[name];
            var qt = e.DType switch { "<f4" => QuantizationType.F32, "<f2" => QuantizationType.F16, _ => throw new InvalidDataException($"{name}: {e.DType}") };
            int es = qt == QuantizationType.F32 ? 4 : 2;
            if (offsetElems * es + (long)inDim * outDim * es > e.Bytes) throw new InvalidDataException($"{name}: view out of range.");
            return new MatRef((nint)(mac.Pointer(e) + offsetElems * es), qt, inDim, outDim);
        }
        F32Ref Owned(float[] src)
        {
            nint p = (nint)NativeMemory.AlignedAlloc((nuint)(src.Length * 4), 64);
            _owned.Add(p);
            src.CopyTo(new Span<float>((void*)p, src.Length));
            return new F32Ref(p, src.Length);
        }

        if ((groups & Neutrino2Groups.Side) != 0)
        {
            _tokEmbNorm = MacF32("side.embed_tokens.embed_norm.weight");
            _outputNorm = MacF32("side.norm.weight");
            _outputResQuery = MacF32("side.final_input.query");
        }

        for (int il = 0; il < _nPhys; il++)
        {
            var lw = _layers[il];
            string L = $"L{il:00}", S = $"side.layers.{il}.";
            if ((groups & Neutrino2Groups.Experts) != 0)
            {
                lw.N2Experts = new Neutrino2Experts(srv, mac, il, H, ff);
                lw.GateUpScale = default; lw.DownScale = default;   // alpha carries the scale
            }
            if ((groups & Neutrino2Groups.Attention) != 0)
            {
                var ain = R51Space.FromMac(mac, L, "attn_in");
                var oin = R51Space.FromMac(mac, L, "o_in");
                int Bits(string site) => srv[$"L{il}.self_attn.{site}.linear/bits"].Value!.Value.GetInt32();
                MatRef Nf(string macSite, string srvSite, int outDim, int inDim, R51Space rot)
                {
                    int bits = srvSite == "o_proj.gate_proj" ? srv[$"L{il}.self_attn.o_proj.gate_proj/bits"].Value!.Value.GetInt32() : Bits(srvSite);
                    return new MatRef(0, QuantizationType.F32, inDim, outDim, new Neutrino2NfLinear(mac, $"{L}.attn.{macSite}", bits, outDim, inDim, rot));
                }
                // Diagnostic (#2498 gate arms): DOTLLM_N2_ATTN_SITES limits the swap to a comma list of q,k,v,og,rel,o.
                var sites = (Environment.GetEnvironmentVariable("DOTLLM_N2_ATTN_SITES") ?? "q,k,v,og,rel,o").Split(',');
                if (sites.Contains("q")) lw.Wq = Nf("q", "q_proj", _qW, H, ain);
                if (sites.Contains("k")) lw.Wk = Nf("k", "k_proj", _kvW, H, ain);
                if (sites.Contains("v")) lw.Wv = Nf("v", "v_proj", _kvW, H, ain);
                if (sites.Contains("og")) lw.Gate = Nf("og", "o_proj.gate_proj", _qW, H, ain);
                if (sites.Contains("rel")) lw.Rel = Nf("rel", "relative_position_bias", lw.Rel.Out, H, ain);
                if (sites.Contains("o")) lw.Wo = Nf("o", "o_proj", H, _qW, oin);
            }
            if ((groups & Neutrino2Groups.Side) != 0)
            {
                lw.Sink = MacMat(S + "self_attn.sink_proj.weight", H, _heads);
                lw.QClip = MacF32(S + "self_attn.q_proj.norm.scale");
                lw.RelClip = MacF32(S + "self_attn.relative_position_bias.norm.scale");
                {   // [rel, extent] -> GGUF [extent][rel]
                    var src = MacF32(S + "self_attn.relative_position_bias.proj").Span;
                    int rel = _c.RelativeLength, ext = src.Length / rel;
                    var t = new float[src.Length];
                    for (int r = 0; r < rel; r++) for (int x = 0; x < ext; x++) t[x * rel + r] = src[r * ext + x];
                    lw.RelBias = Owned(t);
                }
                lw.PostConv = MacF32(S + "post_attention_convolution.conv1d.weight");
                lw.FfnPostConv = MacF32(S + "post_mlp_convolution.conv1d.weight");
                lw.FfnNorm = MacF32(S + "post_attention_layernorm.weight");
                lw.FfnResQuery = MacF32(S + "mlp_input.query");
                lw.Router = MacMat(S + "mlp.gate.weight", H, _c.ExpertCount);
                lw.ExpBias = MacF32("router_bias", (long)il * _c.ExpertCount, _c.ExpertCount);
                if (il > 0) lw.AttnResQuery = MacF32(S + "attention_input.query");
                if (lw.Local)
                {
                    lw.AttnNorm = MacF32(S + "input_layernorm.weight");
                    lw.KConv = MacF32(S + "self_attn.k_proj.sconv.conv1d.weight");
                    lw.VConv = MacF32(S + "self_attn.v_proj.sconv.conv1d.weight");
                }
                else
                {
                    lw.QInpNorm = MacF32(S + "q_input_layernorm.weight");
                    lw.KInpNorm = MacF32(S + "k_input_layernorm.weight");
                    lw.VInpNorm = MacF32(S + "v_input_layernorm.weight");
                    // static taps [K][C] stored time-reversed relative to the GGUF's [C][K] (verified on all four global layers)
                    F32Ref Static(string name)
                    {
                        var src = MacF32(name).Span; int K = _c.ConvKernel, C = src.Length / K;
                        var t = new float[src.Length];
                        for (int k = 0; k < K; k++) for (int c = 0; c < C; c++) t[c * K + k] = src[(K - 1 - k) * C + c];
                        return Owned(t);
                    }
                    lw.KConv = Static(S + "self_attn.k_proj.sconv.static_weight");
                    lw.VConv = Static(S + "self_attn.v_proj.sconv.static_weight");
                    lw.KConvProj = MacMat(S + "self_attn.k_proj.sconv.weight_proj.weight", H, lw.KConvProj.Out);
                    lw.VConvProj = MacMat(S + "self_attn.v_proj.sconv.weight_proj.weight", H, lw.VConvProj.Out);
                }
                if (lw.Loop is { } loop)
                {
                    int li = il - _c.LoopStart;
                    string[] hf = ["q", "k", "v", "mlp"];
                    for (int k = 0; k < 4; k++)
                    {
                        string g = $"{S}{hf[k]}_message_gate.";
                        loop.Down[k] = MacMat(g + "down_proj.weight", 2 * H, _c.LoopGateRank);
                        loop.Gain[k] = MacMat(g + "message_gate_proj.weight", _c.LoopGateRank, H);
                        loop.Forget[k] = MacMat(g + "forget_gate_proj.weight", _c.LoopGateRank, H);
                    }
                    loop.MsgQuery = MacMat("side.message_input.query", H, 4, (long)li * 4 * H);
                }
            }
        }
        Neutrino2Groups = groups;
    }
}
