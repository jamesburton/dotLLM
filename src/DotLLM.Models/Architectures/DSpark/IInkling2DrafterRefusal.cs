namespace DotLLM.Models.Architectures.DSpark;

/// <summary>
/// An Inkling 2 target that cannot host the DSpark drafter on its backend yet (the CUDA text model, issue #2177). <see cref="Inkling2DSparkResolver.TryAttach"/> consults it before anything else, so
/// an explicit <c>--dspark</c> is a fatal refusal that NAMES the backend and the follow-up issue, and an auto-detected sibling drafter is logged with the same message and ignored: never a silent no-op.
/// </summary>
public interface IInkling2DrafterRefusal
{
    /// <summary>The refusal, naming the backend and the follow-up issue.</summary>
    string DrafterRefusalMessage { get; }
}
