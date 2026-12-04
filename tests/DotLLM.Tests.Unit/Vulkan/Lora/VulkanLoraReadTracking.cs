using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan.Lora;

/// <summary>
/// #2219: catches an admitted, uploaded LoRA site that the forward never applies (a host that admits and declares a name but forgets the hook call, or a fused fast path
/// that skips the <c>_currentLora</c> check). Every adapter a host uploads while <see cref="Run"/> is active has its <c>Get</c> / <c>GetExperts</c> lookups counted, and the
/// check requires every staged key to have been read. The red arm runs in the same call: after the forward, the counters are restarted with no forward, and the same check
/// must then report every staged key unread (so the assertion is able to fail).
/// </summary>
internal static class VulkanLoraReadTracking
{
    /// <summary>Runs <paramref name="forward"/> with read tracking on every adapter uploaded on this thread, then asserts every staged key was read.</summary>
    /// <param name="forward">Builds a FRESH model and runs the adapter forward(s) (the upload must happen inside, so the seam sees it).</param>
    /// <param name="log">Test output.</param>
    public static void Run(Action forward, Action<string> log)
    {
        var uploaded = new List<VulkanLoraAdapter>();
        VulkanLoraAdapter.OnUploadedForTest = a => { a.TrackReads(); uploaded.Add(a); };
        try { forward(); }
        finally { VulkanLoraAdapter.OnUploadedForTest = null; }
        Assert.True(uploaded.Count > 0, "no adapter was uploaded inside the tracked forward (the seam saw nothing: build the model and run the forward inside it)");
        foreach (var a in uploaded)
        {
            var staged = a.StagedKeys.ToList();
            var unread = a.UnreadKeys();
            log($"adapter '{a.Source.Name}': {staged.Count} staged keys, {a.Reads.Values.Sum()} lookups, unread: {(unread.Count == 0 ? "none" : string.Join(", ", unread.Select(k => $"L{k.Layer} {k.Proj}")))}");
            Assert.True(staged.Count > 0, "the adapter staged nothing");
            Assert.True(unread.Count == 0, "admitted and staged but never applied by the forward: " + string.Join(", ", unread.Select(k => $"layer {k.Layer} '{k.Proj}'")));

            // Red arm: restart the counters without a forward; the same check must now flag every staged key.
            a.TrackReads();
            Assert.Equal(staged.Count, a.UnreadKeys().Count);
        }
    }
}
