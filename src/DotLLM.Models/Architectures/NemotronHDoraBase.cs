namespace DotLLM.Models.Architectures;

/// <summary>
/// The base projection of an adapted Nemotron-H / Nemotron-H MoE site for the DoRA norm pass (#2375): weight pointer, type, shape and the per-tensor output scale the forward applies
/// (<c>ssm_in.scale</c> / <c>ssm_out.scale</c>). One resolver shared by the CPU host and the GPU hosts (which keep the host-resident layer weights for exactly this).
/// </summary>
internal static class NemotronHDoraBase
{
    /// <summary>The base projection of (<paramref name="layer"/>, <paramref name="proj"/>) in <paramref name="layers"/>, or null when the model has no such projection.</summary>
    /// <param name="layers">Host-resident layer weights.</param>
    /// <param name="hidden">Model hidden size.</param>
    /// <param name="layer">Layer index.</param>
    /// <param name="proj">Site name (<c>in_proj</c>, <c>mlp.experts.{e}.up_proj</c>, ...).</param>
    public static DoraBaseSite? Resolve(NemotronHLayerWeights[] layers, int hidden, int layer, string proj)
    {
        if ((uint)layer >= (uint)layers.Length) return null;
        var lw = layers[layer];
        int h = hidden;
        if (NemotronHLora.TryParseExpertSite(proj, out int e, out string kind))
        {
            if (lw.Moe is not { } m || e >= m.NumExperts) return null;
            int ed = NemotronHMoeExpertCompute.ExpertDim(m, h);
            return kind == "up_proj"
                ? new DoraBaseSite(NemotronHMoeExpertCompute.UpPointer(m, e), m.UpExpsQuantType, m.MoeIntermediateSize, ed)
                : new DoraBaseSite(NemotronHMoeExpertCompute.DownPointer(m, e), m.DownExpsQuantType, ed, m.MoeIntermediateSize);
        }
        switch (proj)
        {
            case "in_proj": return lw.Ssm is { } s ? new DoraBaseSite(s.InWeight, s.InQuantType, s.InOutputDim, s.InInputDim, s.InScale) : null;
            case "out_proj": return lw.Ssm is { } s2 ? new DoraBaseSite(s2.OutWeight, s2.OutQuantType, s2.OutOutputDim, s2.OutInputDim, s2.OutScale) : null;
            case "q_proj": return lw.Attention is { } a ? new DoraBaseSite(a.QWeight, a.QQuantType, a.QOutputDim, a.QInputDim) : null;
            case "k_proj": return lw.Attention is { } a2 ? new DoraBaseSite(a2.KWeight, a2.KQuantType, a2.KOutputDim, a2.KInputDim) : null;
            case "v_proj": return lw.Attention is { } a3 ? new DoraBaseSite(a3.VWeight, a3.VQuantType, a3.VOutputDim, a3.VInputDim) : null;
            case "o_proj": return lw.Attention is { } a4 ? new DoraBaseSite(a4.OWeight, a4.OQuantType, a4.OOutputDim, a4.OInputDim) : null;
            case "up_proj": return lw.Ffn is { } f ? new DoraBaseSite(f.UpWeight, f.UpQuantType, f.UpOutputDim, f.UpInputDim) : null;
            case "down_proj": return lw.Ffn is { } f2 ? new DoraBaseSite(f2.DownWeight, f2.DownQuantType, f2.DownOutputDim, f2.DownInputDim) : null;
            case NemotronHLora.Router: return lw.Moe is { } m1 ? new DoraBaseSite(m1.GateInpWeight, m1.GateInpQuantType, m1.NumExperts, h) : null;
            case NemotronHLora.LatentDown: return lw.Moe is { HasLatent: true } m2 ? new DoraBaseSite(m2.LatentDownWeight, m2.LatentDownQuantType, m2.LatentSize, h) : null;
            case NemotronHLora.LatentUp: return lw.Moe is { HasLatent: true } m3 ? new DoraBaseSite(m3.LatentUpWeight, m3.LatentUpQuantType, h, m3.LatentSize) : null;
            case NemotronHLora.SharedUp: return lw.Moe is { } m4 ? new DoraBaseSite(m4.UpShexpWeight, m4.UpShexpQuantType, m4.SharedIntermediateSize, h) : null;
            case NemotronHLora.SharedDown: return lw.Moe is { } m5 ? new DoraBaseSite(m5.DownShexpWeight, m5.DownShexpQuantType, h, m5.SharedIntermediateSize) : null;
            default: return null;
        }
    }
}
