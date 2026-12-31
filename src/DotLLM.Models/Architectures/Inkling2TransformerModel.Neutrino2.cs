using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Cpu.Threading;
using DotLLM.Models.Neutrino2;

namespace DotLLM.Models.Architectures;

public sealed unsafe partial class Inkling2TransformerModel
{
    private Neutrino2Weights? _n2Mac, _n2Srv;
    private Neutrino2Vocab? _n2Vocab;
    private Neutrino2Cpu? _n2Cpu;   // #2508: the host pool and the decoders' per-worker tiles (owned)
    private bool _ownsN2Containers;

    /// <summary>
    /// Loads Neutrino-2 straight from its two containers (#2511): no GGUF skeleton. The config (from <see cref="Neutrino2ConfigExtractor"/>) supplies the
    /// geometry, every weight group is read in place from the containers (<see cref="Neutrino2Groups.All"/>), and the model owns both containers (they
    /// are disposed with it; on a failed load they are left to the caller).
    /// </summary>
    /// <param name="mac">The Mac container.</param>
    /// <param name="srv">The server container.</param>
    /// <param name="config">An <see cref="DotLLM.Core.Configuration.Architecture.Inkling2"/> configuration.</param>
    /// <param name="threading">CPU threading.</param>
    /// <param name="options">Storage options.</param>
    /// <param name="ownsContainers">True (default) when the model disposes the containers with itself.</param>
    /// <returns>The model.</returns>
    public static Inkling2TransformerModel LoadNeutrino2(Neutrino2Weights mac, Neutrino2Weights srv, ModelConfig config, ThreadingConfig threading, Inkling2Options options, bool ownsContainers = true)
    {
        ArgumentNullException.ThrowIfNull(mac); ArgumentNullException.ThrowIfNull(srv); ArgumentNullException.ThrowIfNull(options);
        if (config.Architecture != DotLLM.Core.Configuration.Architecture.Inkling2 || config.Inkling2 is not { } c)
            throw new ArgumentException("Inkling2TransformerModel requires an Architecture.Inkling2 configuration.", nameof(config));
        int H = config.HiddenSize;
        // Shape-only placeholders: ApplyNeutrino2(All) re-points every weight at the containers; only the output widths ApplyNeutrino2 reads are real.
        MatRef Shape(int inDim, int outDim) => new(0, QuantizationType.F32, inDim, outDim);
        var layers = new Layer[config.NumLayers];
        for (int il = 0; il < layers.Length; il++)
        {
            bool local = c.IsLocalLayer[il];
            var layer = new Layer
            {
                Local = local,
                Extent = local ? c.SlidingWindow : c.RelativeExtent,
                Wq = default, Wk = default, Wv = default, Wo = default, Gate = default, Sink = default,
                Rel = Shape(H, c.RelativeLength * config.NumAttentionHeads),
                QClip = default, RelClip = default, RelBias = default, KConv = default, VConv = default, PostConv = default,
                FfnPostConv = default, FfnResQuery = default, FfnNorm = default, ExpBias = default,
                Router = default, GateUp = 0, Down = 0, GateUpQt = QuantizationType.F32, DownQt = QuantizationType.F32,
                GateUpExpertBytes = 0, DownExpertBytes = 0,
            };
            if (!local) { layer.KConvProj = Shape(H, c.ConvKernel * config.NumKvHeads); layer.VConvProj = Shape(H, c.ConvKernel * config.NumKvHeads); }
            if (c.LoopPasses > 1 && il >= c.LoopStart && il < c.LoopEnd)
                layer.Loop = new LoopWeights { MsgQuery = default, Down = new MatRef[4], Gain = new MatRef[4], Forget = new MatRef[4] };
            layers[il] = layer;
        }
        var pool = CreatePool(threading);
        var model = new Inkling2TransformerModel(config, null, layers, 0, default, default, default, default, options, pool, ownsPool: pool is not null, [], 0, 0);
        try { model.ApplyNeutrino2(mac, srv, Neutrino2Groups.All); }
        catch { model.Dispose(); throw; }
        model._ownsN2Containers = ownsContainers;
        return model;
    }

    private void DisposeOwnedNeutrino2()
    {
        if (!_ownsN2Containers) return;
        _ownsN2Containers = false;
        _n2Srv?.Dispose(); _n2Mac?.Dispose();
    }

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
        var cpu = _n2Cpu ??= new Neutrino2Cpu(_pool);
        if ((groups & Neutrino2Groups.Vocab) != 0)
        {
            var v = new Neutrino2Vocab(mac, srv) { Cpu = cpu };
            if (v.Out != _vocab) throw new InvalidDataException($"Neutrino-2 vocabulary {v.Out} != model vocabulary {_vocab}.");
            _n2Vocab = v;
            _output = new MatRef(0, QuantizationType.F32, _hidden, _vocab, v);
        }
        int H = _hidden, ff = _c.ExpertFfLength;

        F32Ref MacF32(string name, long offsetFloats = 0, int? count = null)
        {
            var e = mac[name];
            if (e.DType != "<f4") throw new InvalidDataException($"{name} is {e.DType}, expected <f4.");
            int n = Neutrino2Validate.F32Range(name, e.Bytes, offsetFloats, count);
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

        // The runtime reads the server side tensors: bf16/f32 natives are bit-identical to the Mac copies, but the router and the
        // loop message gates are q8_g64 there (~2.5% relative error vs the Mac originals). Default = server (what the oracle runs);
        // DOTLLM_N2_SIDE_SRC=mac is the diagnostic arm.
        bool srvQ8 = !string.Equals(Environment.GetEnvironmentVariable("DOTLLM_N2_SIDE_SRC"), "mac", StringComparison.OrdinalIgnoreCase);
        MatRef SideMat(string name, int inDim, int outDim)
            => srvQ8 && srv.TryGet("side/" + name["side.".Length..], out _)
                ? new MatRef(0, QuantizationType.F32, inDim, outDim, new Neutrino2Q8Linear(srv, "side/" + name["side.".Length..], inDim, outDim) { Cpu = cpu })
                : MacMat(name, inDim, outDim);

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
                lw.N2Experts = new Neutrino2Experts(srv, mac, il, H, ff) { Cpu = cpu };
                lw.GateUpScale = default; lw.DownScale = default;   // alpha carries the scale
            }
            if ((groups & Neutrino2Groups.Attention) != 0 && AttnLayerSelected(il, lw.Local, srv))
            {
                var ain = R51Space.FromMac(mac, L, "attn_in");
                var oin = R51Space.FromMac(mac, L, "o_in");
                int Bits(string site) => srv[$"L{il}.self_attn.{site}.linear/bits"].Value!.Value.GetInt32();
                MatRef Nf(string macSite, string srvSite, int outDim, int inDim, R51Space rot)
                {
                    int bits = srvSite == "o_proj.gate_proj" ? srv[$"L{il}.self_attn.o_proj.gate_proj/bits"].Value!.Value.GetInt32() : Bits(srvSite);
                    return new MatRef(0, QuantizationType.F32, inDim, outDim, new Neutrino2NfLinear(mac, $"{L}.attn.{macSite}", bits, outDim, inDim, rot) { Cpu = cpu });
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
                lw.RelBias = Owned(Neutrino2SideLayout.RelBiasToGguf(MacF32(S + "self_attn.relative_position_bias.proj").Span, _c.RelativeLength));   // 64 KB per layer
                lw.PostConv = MacF32(S + "post_attention_convolution.conv1d.weight");
                lw.FfnPostConv = MacF32(S + "post_mlp_convolution.conv1d.weight");
                lw.FfnNorm = MacF32(S + "post_attention_layernorm.weight");
                lw.FfnResQuery = MacF32(S + "mlp_input.query");
                lw.Router = SideMat(S + "mlp.gate.weight", H, _c.ExpertCount);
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
                    // static taps [K][C] stored time-reversed relative to the GGUF's [C][K] (verified on all four global layers); 16 KB each
                    F32Ref Static(string name) => Owned(Neutrino2SideLayout.StaticConvToGguf(MacF32(name).Span, _c.ConvKernel));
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
                        loop.Down[k] = SideMat(g + "down_proj.weight", 2 * H, _c.LoopGateRank);
                        loop.Gain[k] = SideMat(g + "message_gate_proj.weight", _c.LoopGateRank, H);
                        loop.Forget[k] = SideMat(g + "forget_gate_proj.weight", _c.LoopGateRank, H);
                    }
                    loop.MsgQuery = MacMat("side.message_input.query", H, 4, (long)li * 4 * H);
                }
            }
        }
        Neutrino2Groups = groups;
        // #2508: fault the weight pages in once, in parallel, instead of one soft fault per page under the decode workers. The server
        // file holds the experts and the head; of the Mac file only the attention, vocabulary, rotation and side entries are read
        // (its interleaved "moe" payload, 3.9 GiB, is never touched).
        if ((groups & (Neutrino2Groups.Experts | Neutrino2Groups.Vocab)) != 0)
            Neutrino2Cpu.Populate(srv, e => (groups & Neutrino2Groups.Experts) != 0 || e.Group == "head");
        if ((groups & (Neutrino2Groups.Attention | Neutrino2Groups.Vocab | Neutrino2Groups.Side)) != 0)
            Neutrino2Cpu.Populate(mac, e => !e.Name.Contains(".moe.", StringComparison.Ordinal) && !e.Name.Contains("cb128k", StringComparison.Ordinal));
    }

    /// <summary>
    /// Diagnostic (#2498 attention bisection): <c>DOTLLM_N2_ATTN_LAYERS</c> limits the attention swap to a comma list of layer
    /// selectors - <c>all</c>, a number, a range <c>a-b</c>, <c>global</c>, <c>local</c>, <c>nf5</c> (5-bit k/v layers) - and
    /// <c>!sel</c> removes a selection (e.g. <c>all,!7</c>). Unset = every layer.
    /// </summary>
    private static bool AttnLayerSelected(int il, bool local, Neutrino2Weights srv)
    {
        string? spec = Environment.GetEnvironmentVariable("DOTLLM_N2_ATTN_LAYERS");
        if (string.IsNullOrWhiteSpace(spec)) return true;
        bool Match(string t)
        {
            switch (t)
            {
                case "all": return true;
                case "global": return !local;
                case "local": return local;
                case "nf5": return srv[$"L{il}.self_attn.k_proj.linear/bits"].Value!.Value.GetInt32() == 5;
            }
            int dash = t.IndexOf('-');
            if (dash > 0) return il >= int.Parse(t[..dash]) && il <= int.Parse(t[(dash + 1)..]);
            return il == int.Parse(t);
        }
        bool sel = false;
        foreach (var raw in spec.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (raw.StartsWith('!')) { if (Match(raw[1..])) sel = false; }
            else if (Match(raw)) sel = true;
        }
        return sel;
    }
}
