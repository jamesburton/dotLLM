using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan.Lora;

/// <summary>
/// #2219: catches an admitted, uploaded LoRA site that a forward never applies. Examples: a host that admits and declares a name but forgets the hook call, or a fused
/// fast path that skips the <c>_currentLora</c> check.
/// <para>
/// Every adapter a host uploads while a tracker is active has its <c>Get</c> / <c>GetExperts</c> lookups counted. Hosts probe with the non-counting <c>Has</c> to choose a
/// path, so only an apply counts.
/// </para>
/// <para>
/// <see cref="Check"/> runs after EACH forward. It requires every staged key to have been read by that forward alone, then restarts the counters. So a decode forward that
/// skipped a site cannot hide behind the prefill that read it.
/// </para>
/// <para>
/// <see cref="AssertRedArm"/> restarts the counters with no forward, and every staged key must then be reported unread, so the check is able to fail.
/// <see cref="Dispose"/> only detaches the hook, so it never masks a failure already in flight.
/// </para>
/// </summary>
internal sealed class VulkanLoraReadTracking : IDisposable
{
    private readonly List<VulkanLoraAdapter> _uploaded = [];
    private readonly Action<string> _log;
    private int _checks;

    /// <summary>Starts tracking every adapter uploaded on this thread from now on (build the model and run its forwards after this).</summary>
    public VulkanLoraReadTracking(Action<string> log)
    {
        _log = log;
        VulkanLoraAdapter.OnUploadedForTest = a => { a.TrackReads(); _uploaded.Add(a); };
    }

    /// <summary>Asserts that the forward(s) since the last check read every staged key of every tracked adapter, then restarts the counters for the next forward.</summary>
    /// <param name="label">What the forward was (prefill, decode), for the message.</param>
    public void Check(string label)
    {
        Assert.True(_uploaded.Count > 0, $"{label}: no adapter was uploaded while tracking (the seam saw nothing: build the model and run the forward after creating the tracker)");
        foreach (var a in _uploaded)
        {
            var staged = a.StagedKeys.ToList();
            var unread = a.UnreadKeys();
            _log($"{label}: adapter '{a.Source.Name}': {staged.Count} staged keys, {a.Reads.Values.Sum()} lookups, unread: {(unread.Count == 0 ? "none" : string.Join(", ", unread.Select(k => $"L{k.Layer} {k.Proj}")))}");
            Assert.True(staged.Count > 0, $"{label}: the adapter staged nothing");
            Assert.True(unread.Count == 0, $"{label}: admitted and staged but never applied by this forward: " + string.Join(", ", unread.Select(k => $"layer {k.Layer} '{k.Proj}'")));
            a.TrackReads();
        }
        _checks++;
    }

    /// <summary>Detaches the upload hook.</summary>
    public void Dispose() => VulkanLoraAdapter.OnUploadedForTest = null;

    /// <summary>The red arm: counters restarted with no forward, every staged key must be reported unread (call last).</summary>
    public void AssertRedArm()
    {
        Assert.True(_checks > 0, "the tracker was never checked");
        foreach (var a in _uploaded)
        {
            a.TrackReads();
            Assert.Equal(a.StagedKeys.Count(), a.UnreadKeys().Count);
        }
    }
}
