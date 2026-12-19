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
}
