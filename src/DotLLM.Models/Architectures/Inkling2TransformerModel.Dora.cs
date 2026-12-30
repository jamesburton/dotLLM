using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Kernels;

namespace DotLLM.Models.Architectures;

/// <summary>
/// Layer-site DoRA (<c>use_dora=true</c>) on the CPU Inkling 2 reference (#2516, part of #2143): every adapted projection of the layers (attention, router, routed experts, loop controllers) applies
/// <c>y = g (.) (K W0 x + s B A x)</c>, <c>g = m / ||K W0 + s B A||</c> per output row (norm over the input axis, peft <c>get_weight_norm</c>), where <c>K</c> is the per-expert NVFP4 <c>.scale</c> of the routed
/// banks (it multiplies the base matmul only, so it is part of the base the norm sees) and 1 elsewhere. The two model sites (<c>embed_tokens</c>, <c>lm_head</c>) keep their own g (#2515).
/// </summary>
/// <remarks>
/// g is formed once per (adapter, effective scale) by the shared <see cref="DoraScaleCache"/>, streaming the base rows exactly as the forward multiplies them: the GGUF tensors in place through the shared
/// dequantizers (Q8_0 / NVFP4 / F32 / BF16 ...), and the Neutrino-2 nf / trellis / q8_g64 sites through their own row decoders (<see cref="DotLLM.Models.Neutrino2.IExternalLinear.Row"/>: the unrotated
/// input basis with the EoRA correction folded in). Nothing wider than the stored weights is kept; g is stored F16.
/// </remarks>
public sealed unsafe partial class Inkling2TransformerModel
{
    private DoraScaleCache? _doraCache;
    private int _doraKeyValidated = int.MinValue;

    private DoraScaleCache Dora => LazyInitializer.EnsureInitialized(ref _doraCache, () => new DoraScaleCache(_pool, allowNvfp4: true))!;   // the NVFP4 expert banks: the per-expert .scale rides as the site's BaseScale

    /// <summary>Test seam: the DoRA store (mutants, stored g).</summary>
    internal DoraScaleCache DoraStore => Dora;

    /// <summary>Test seam: a deliberately wrong DoRA application (the mutants of #2516); None in production.</summary>
    internal enum DoraApplyMutant { None, DropEpilogue }

    /// <summary>Test seam: the wrong application in force.</summary>
    internal DoraApplyMutant DoraApplication { get; set; }

    /// <summary>Test seam: DoRA epilogues applied (proof the path ran).</summary>
    internal long DoraEpilogues;

    /// <summary>The base projection <paramref name="proj"/> of physical layer <paramref name="layer"/> for the DoRA norm pass, or null when the layer has no such projection.</summary>
    internal DoraBaseSite? ResolveDoraBase(int layer, string proj)
    {
        if ((uint)layer >= (uint)_layers.Length) return null;
        var lw = _layers[layer];
        int H = _hidden, ff = _c.ExpertFfLength;
        if (Inkling2Lora.TryParseExpertSite(proj, out int e, out string kind))
        {
            if (e >= _c.ExpertCount) return null;
            bool down = kind == "down_proj";
            if (lw.N2Experts is { } n2)
            {
                int half = kind == "up_proj" ? ff : 0;
                return down
                    ? new DoraBaseSite(0, default, H, ff, 1f, (row, dst) => n2.DownRow(e, row, dst))
                    : new DoraBaseSite(0, default, ff, H, 1f, (row, dst) => n2.GateUpRow(e, half + row, dst));
            }
            if (down)
            {
                float k = lw.DownScale.IsEmpty ? 1f : lw.DownScale.Span[e];
                return new DoraBaseSite(lw.Down + (nint)(e * lw.DownExpertBytes), lw.DownQt, H, ff, k);
            }
            long rowBytes = Dequantize.RowByteSize(H, lw.GateUpQt);
            float ku = lw.GateUpScale.IsEmpty ? 1f : lw.GateUpScale.Span[e];
            return new DoraBaseSite(lw.GateUp + (nint)(e * lw.GateUpExpertBytes + (kind == "up_proj" ? ff * rowBytes : 0)), lw.GateUpQt, ff, H, ku);
        }
        return MatOf(layer, proj) is { } m ? FromMat(m) : null;
    }

    /// <summary>The dense projection (attention, router, controllers) <paramref name="proj"/> of <paramref name="layer"/> as the forward multiplies it, or null when the layer has none.</summary>
    private MatRef? MatOf(int layer, string proj)
    {
        var lw = _layers[layer];
        if (Inkling2Lora.TryParseControllerSite(proj, out int ctrl, out int mat))
            return lw.Loop is { } loop ? (mat == 0 ? loop.Down[ctrl] : mat == 1 ? loop.Gain[ctrl] : loop.Forget[ctrl]) : null;
        return proj switch
        {
            "q_proj" => lw.Wq,
            "k_proj" => lw.Wk,
            "v_proj" => lw.Wv,
            "o_proj" => lw.Wo,
            "gate_attn" => lw.Gate,
            "attn_sink_proj" => lw.Sink,
            "rel_proj" => lw.Rel,
            "k_conv_proj" => lw.Local ? null : lw.KConvProj,
            "v_conv_proj" => lw.Local ? null : lw.VConvProj,
            Inkling2Lora.Router => lw.Router,
            _ => null,
        };
    }

    /// <summary>Test seam: the Neutrino-2 decoder behind a dense site, or null when the site reads the GGUF.</summary>
    internal DotLLM.Models.Neutrino2.IExternalLinear? ExternalLinearOf(int layer, string proj) => MatOf(layer, proj)?.Ext;

    /// <summary>Test seam: the Neutrino-2 expert decoder of <paramref name="layer"/>, or null when the experts read the GGUF.</summary>
    internal DotLLM.Models.Neutrino2.Neutrino2Experts? ExpertDecoderOf(int layer) => _layers[layer].N2Experts;

    private static DoraBaseSite? FromMat(MatRef m)
        => m.Ext is { } ext ? new DoraBaseSite(0, default, m.Out, m.In, 1f, (row, dst) => ext.Row(row, dst))
         : m.Ptr == 0 ? null : new DoraBaseSite(m.Ptr, m.Qt, m.Out, m.In);

    /// <summary>Builds (once per adapter and effective scale) g of every layer-site magnitude, refusing by name what cannot be applied.</summary>
    internal void EnsureLayerDora(ILoraAdapter adapter)
    {
        Dora.Ensure(adapter, nameof(Inkling2TransformerModel), ResolveDoraBase, layerSitesOnly: true, allowPlainSites: true);
        _doraKeyValidated = LoraAdapterMath.ScaleKey(adapter);
    }

    /// <summary>Applies g of (<paramref name="layer"/>, <paramref name="proj"/>) to <paramref name="y"/> (<c>[T, outDim]</c> holding base + delta) when the adapter carries a magnitude there.</summary>
    private void ApplyDoraG(ILoraAdapter ad, int layer, string proj, float* y, int T, int outDim)
    {
        if (!ad.HasDora || DoraApplication == DoraApplyMutant.DropEpilogue) return;
        nint g = Dora.Get(ad, layer, proj);
        if (g == 0) return;
        DoraScaleCache.Epilogue(g, default, y, T, outDim);
        DoraEpilogues++;
    }
}
