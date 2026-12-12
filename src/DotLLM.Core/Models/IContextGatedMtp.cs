namespace DotLLM.Core.Models;

/// <summary>
/// A model whose speculative drafter is only worth its memory and its calibration cost above some context length (the Vulkan Inkling 2 DSpark drafter, issue #2046:
/// it never won below several thousand tokens). The engine asks per request, with the request's context (prompt tokens + tokens to generate), whether MTP may run;
/// the model attaches the drafter on demand and answers false below its threshold, in which case nothing is allocated and the request decodes plainly.
/// </summary>
public interface IContextGatedMtp
{
    /// <summary>
    /// Called once per request before the MTP decision. Attaches the drafter when <paramref name="contextTokens"/> reaches the model's threshold (or when it was attached explicitly,
    /// which forces it on at every length) and returns whether this request may speculate.
    /// </summary>
    /// <param name="contextTokens">Prompt tokens plus the generation budget.</param>
    bool PrepareMtpFor(int contextTokens);

    /// <summary>
    /// True when a drafter is attached or configured to attach on demand. <see cref="IModel.SupportsMtp"/> is false until <see cref="PrepareMtpFor"/> attaches it, so the engine
    /// uses this to name speculation it is about to skip (an adapter request on a model whose verify forwards do not claim the adapter, #2143) instead of skipping it silently.
    /// </summary>
    bool HasMtpDrafter => false;
}
