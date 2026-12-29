using System.Runtime.CompilerServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Models;

namespace DotLLM.Engine;

/// <summary>
/// One-time per model pipeline warm-up for a block drafter (DFlash, #2430). The first draft and the first multi-row verify of a process create their
/// compute pipelines and scratch on demand (about 60 ms on Muse Glimmer 1.5 on Vulkan, on top of a 160 ms round), which a short request pays inside
/// its own timed rounds. This runs one throw-away draft plus one verify-shaped forward, then rolls the KV cache back, so no later request is the first.
/// </summary>
/// <remarks>
/// It moves the cost, it does not remove it: the same work now runs once, between prefill and the first decode round of the model's first MTP request
/// (a server pays it at its warm-up request instead). Nothing it computes is kept: the draft is a cached block the next round redrafts (a draft at the
/// context end always starts a new block), and the verify rows are rolled back before anything reads them.
/// </remarks>
internal static class MtpWarmUp
{
    private static readonly ConditionalWeakTable<IModel, object> Warmed = new();

    /// <summary>Env switch: <c>DOTLLM_MTP_WARMUP=0</c> skips the warm-up.</summary>
    internal static readonly bool Disabled = Environment.GetEnvironmentVariable("DOTLLM_MTP_WARMUP") == "0";

    /// <summary>True when <paramref name="model"/> has already been warmed (or the switch is off).</summary>
    internal static bool IsWarm(IModel model) => Disabled || Warmed.TryGetValue(model, out _);

    /// <summary>Test seam: forgets that <paramref name="model"/> was warmed.</summary>
    internal static void Reset(IModel model) => Warmed.Remove(model);

    /// <summary>
    /// Warms <paramref name="model"/> once, when its drafter keeps its context while paused (a block drafter) and the cache has room for a
    /// <paramref name="drafts"/> + 1 row forward past its current length.
    /// </summary>
    /// <returns><see langword="true"/> when the warm-up ran in this call.</returns>
    internal static bool EnsureWarm(IModel model, IKvCache kvCache, IMtpState state, int drafts)
    {
        if (!state.KeepsContextWhilePlain || drafts < 1 || IsWarm(model)) return false;
        int p = kvCache.CurrentLength, rows = drafts + 1;
        if (p + rows > kvCache.MaxLength || !kvCache.CanRollbackAfterAppend(p, p + rows - 1)) return false;
        Warmed.Add(model, new object());
        // A draft at the context end starts a new block, so token 0 here is read by nothing afterwards.
        int ctx = state.CurrentLength;
        if (ctx > 0)
        {
            if (model.SupportsMtpArgMax) model.ForwardMtpArgMax(state, 0, ctx);
            else model.ForwardMtp(state, 0, ctx).Dispose();
        }
        var tokens = new int[rows];
        var positions = new int[rows];
        for (int i = 0; i < rows; i++) positions[i] = p + i;
        try { model.Forward(tokens, positions, deviceId: -1, kvCache).Dispose(); }
        finally { kvCache.Rollback(p); }
        return true;
    }
}
