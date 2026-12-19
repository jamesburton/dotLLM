using DotLLM.Core.Lora;

namespace DotLLM.Cuda;

/// <summary>
/// Muse Glimmer 1.5 (<c>muse-glimmer</c>) pieces of the dense CUDA host (#2411, epic #2404). The layer-loop changes live in the generic F16 body
/// (<c>ForwardInternalCore</c>, every one behind <c>_isMuse</c>); this file holds the head applied to host-widened rows and the adapter refusal.
/// </summary>
public sealed unsafe partial class CudaTransformerModel
{
    /// <summary>
    /// The Muse head on host-side F32 logit rows (the multi-row exit widens F16 rows on the host): <c>z = logit_scale * z</c>, then
    /// <c>cap * tanh(z / cap)</c>; with <see cref="MuseLogitOrderMutant"/> set, the wrong order.
    /// </summary>
    private void MuseHeadHost(Span<float> logits)
    {
        float scale = _museLogitScale, cap = _museFinalSoftcap;
        if (MuseLogitOrderMutant)
        {
            if (cap > 0f) for (int i = 0; i < logits.Length; i++) logits[i] = cap * MathF.Tanh(logits[i] / cap);
            for (int i = 0; i < logits.Length; i++) logits[i] *= scale;
            return;
        }
        for (int i = 0; i < logits.Length; i++)
        {
            float z = logits[i] * scale;
            logits[i] = cap > 0f ? cap * MathF.Tanh(z / cap) : z;
        }
    }

    /// <summary>Refusal for a LoRA adapter on the Muse Glimmer CUDA host: its <c>attn_gate</c> site has no device delta yet (never silently dropped, #2108).</summary>
    private static LoraNotSupportedException MuseAdapterRefusal(ILoraAdapter adapter)
        => new($"LoRA '{adapter.Name}': the CUDA muse-glimmer host does not apply runtime LoRA yet (the attn_gate site and the q/k/v/o/gate/up/down sites of its gated, sandwich-normed layers are "
             + "not wired on the device; epic #2404 item 'runtime LoRA on every site'). The adapter is refused rather than silently dropped; use --device cpu.");
}
