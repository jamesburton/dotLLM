namespace DotLLM.Core.Lora;

/// <summary>
/// The runtime scale of an adapter, <c>alpha / rank</c>, as every backend computes it (#2131). A zero scale makes the delta exactly zero, and adding a zero delta is not a
/// no-op in floating point (<c>-0 + 0 = +0</c>), so a host that has an adapter-aware forward runs its base forward instead: a weight-0 adapter is bit-identical to no adapter.
/// </summary>
public static class LoraScale
{
    /// <summary><c>alpha / rank</c> of <paramref name="adapter"/>.</summary>
    /// <param name="adapter">The adapter.</param>
    /// <returns>The scale.</returns>
    public static float Of(ILoraAdapter adapter) => adapter.Alpha / adapter.Rank;

    /// <summary>
    /// True when <paramref name="adapter"/> is a plain LoRA adapter whose scale is exactly zero (e.g. <c>--lora path=0</c>): its delta is zero everywhere, so the base forward is the answer.
    /// Never true for a DoRA adapter (<see cref="ILoraAdapter.HasDora"/>): with the delta zeroed it still rescales every output row by <c>m / ||W0||</c>, so it is not the base model and a
    /// host that cannot apply DoRA must still refuse it (<see cref="LoraDora.RequireNone"/>) instead of silently running the base.
    /// </summary>
    /// <param name="adapter">The adapter.</param>
    /// <returns>Whether the base forward is the bit-identical answer.</returns>
    public static bool IsZero(ILoraAdapter adapter) => !adapter.HasDora && Of(adapter) == 0f;
}
