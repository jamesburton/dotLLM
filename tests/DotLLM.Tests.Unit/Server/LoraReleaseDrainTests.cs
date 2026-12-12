using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Server;
using Xunit;

namespace DotLLM.Tests.Unit.Server;

/// <summary>
/// #2143: when the registry releases an adapter the live model staged, the server frees that staged copy under the model's gate (never from the releasing
/// thread, never during a forward), so an idle model, or one serving only base requests, does not hold a deleted adapter's device memory until its disposal.
/// The stub model stands in for a GPU host: it watches what it "stages" and counts the drains (and any drain that ran while a forward held the gate).
/// </summary>
public sealed class LoraReleaseDrainTests
{
    private static ServerState NewState(ILoraAdapterRegistry registry, IModel model) =>
        new() { Options = new ServerOptions { Model = "test" }, LoraRegistry = registry, Model = model };

    [Fact]
    public async Task UnloadingAStagedAdapter_DrainsTheIdleModel_UnderTheGate()
    {
        using var registry = new LoraAdapterRegistry((n, _) => new LoraAdapter(n, 1, 1f, ["q_proj"]));
        registry.Load("a", "p");
        var model = new StagingStub();
        using var state = NewState(registry, model);
        using (var lease = registry.Acquire("a")!) model.Stage(lease.Adapter);   // a forward staged it, then the request ended

        registry.Unload("a");                                                     // DELETE /v1/lora/a: the last hold goes
        await state.LoraDrainTask.WaitAsync(TimeSpan.FromSeconds(30));
        Assert.Equal(0, model.StagedCount);                                       // freed with no further forward
        Assert.True(model.Drains >= 1);   // (another test's release may also have scheduled one)
    }

    [Fact]
    public async Task TheDrain_WaitsForTheGate_SoItNeverRunsDuringAForward()
    {
        using var registry = new LoraAdapterRegistry((n, _) => new LoraAdapter(n, 1, 1f, ["q_proj"]));
        registry.Load("a", "p");
        var model = new StagingStub();
        using var state = NewState(registry, model);
        using (var lease = registry.Acquire("a")!) model.Stage(lease.Adapter);

        var inForward = new TaskCompletionSource();
        var endForward = new TaskCompletionSource();
        var forward = state.ExecuteAsync(async () => { model.InForward = true; inForward.SetResult(); await endForward.Task; model.InForward = false; }, CancellationToken.None);
        await inForward.Task.WaitAsync(TimeSpan.FromSeconds(30));

        registry.Unload("a");                                                     // released while another request holds the gate
        await Task.Delay(50);                                                     // (only gives a wrong drain the chance to run early; not needed for the pass)
        Assert.Equal(1, model.StagedCount);                                       // not freed from the releasing thread
        endForward.SetResult();
        await forward;
        await state.LoraDrainTask.WaitAsync(TimeSpan.FromSeconds(30));
        Assert.Equal(0, model.StagedCount);
        Assert.Equal(0, model.DrainsDuringForward);
    }

    [Fact]
    public void Lifetime_WatchingAView_IsPostedTheView_WhenTheInnerAdapterIsReleased()
    {
        var inner = new LoraAdapter("x", 1, 1f, ["q_proj"]);
        var view = new ScaledLoraAdapter(inner, 0.5f);
        var inbox = new LoraReleaseInbox();
        inbox.Watch(view);
        Assert.Same(inner, LoraAdapterLifetime.Unwrap(view));
        Assert.True(LoraAdapterLifetime.SameAdapter(view, inner));
        LoraAdapterLifetime.NotifyReleased(inner);                                // the registry releases ITS instance, never the view
        Assert.True(inbox.TryTake(out var posted));
        Assert.Same(view, posted);                                                // the holder finds what it keyed its state on
        inner.Dispose();
    }

    /// <summary>A model that "stages" adapters (watching them like the GPU hosts do) and frees them in <see cref="DrainReleasedLoraAdapters"/>.</summary>
    private sealed class StagingStub : IModel
    {
        private readonly LoraReleaseInbox _released = new();
        private readonly List<ILoraAdapter> _staged = [];
        public volatile bool InForward;
        public int Drains, DrainsDuringForward;
        public int StagedCount { get { lock (_staged) return _staged.Count; } }

        public void Stage(ILoraAdapter adapter) { lock (_staged) _staged.Add(adapter); _released.Watch(adapter); }

        public void DrainReleasedLoraAdapters()
        {
            if (InForward) Interlocked.Increment(ref DrainsDuringForward);
            while (_released.TryTake(out var a)) lock (_staged) _staged.RemoveAll(s => LoraAdapterLifetime.SameAdapter(s, a));
            Interlocked.Increment(ref Drains);
        }

        public ModelConfig Config => new()
        {
            VocabSize = 8, NumLayers = 1, NumAttentionHeads = 1, NumKvHeads = 1, HiddenSize = 4, IntermediateSize = 8, HeadDim = 4,
            MaxSequenceLength = 16, Architecture = DotLLM.Core.Configuration.Architecture.Llama,
        };
        public long ComputeMemoryBytes => 0;
        public bool SupportsRuntimeLora => true;
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => throw new NotSupportedException();
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv) => throw new NotSupportedException();
        public void Dispose() { }
    }
}
