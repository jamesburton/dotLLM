using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Architectures.NemotronHLoraGpuFixture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// #2143 review HIGH 1, CPU host: the Nemotron-H recurrent state (SSM + conv, model-owned or threaded) and the KV cache are functions of the adapter that wrote them, so a
/// continuation (position &gt; 0) under another adapter or the base model is refused with <see cref="LoraStateConflictException"/> before any work. Each guard has its own
/// case in which it is the ONLY thing that can refuse (the other holder is fresh or absent), and a mutant case shows the refusal disappears when that guard is removed.
/// </summary>
[Collection("NemotronHMoeStatics")]
public sealed class NemotronHLoraOwnershipTests : IDisposable
{
    private readonly Fx _fx = new();
    private readonly NemotronHTransformerModel _cpu;
    private readonly LoraAdapter _a = Fx.RandomAdapter("A", Fx.NonExpertSites(), seed: 11);
    private readonly LoraAdapter _b = Fx.RandomAdapter("B", Fx.NonExpertSites(), seed: 12);
    private readonly LoraAdapter _zero = Fx.RandomAdapter("Z", Fx.NonExpertSites(), alpha: 0f);
    private readonly List<IDisposable> _owned = [];
    private static readonly int[] Pos = Enumerable.Range(0, Fx.Prompt.Length).ToArray();
    private static readonly int[] Next = [4];
    private static readonly int[] NextPos = [Fx.Prompt.Length];

    public NemotronHLoraOwnershipTests() => _cpu = _fx.BuildCpu();

    public void Dispose()
    {
        foreach (var d in _owned) d.Dispose();
        _cpu.Dispose(); _a.Dispose(); _b.Dispose(); _zero.Dispose(); _fx.Dispose();
    }

    private SimpleKvCache Kv() { var k = new SimpleKvCache(KvGeometry.FromConfig(_fx.Config), 32); _owned.Add(k); return k; }
    private ISsmState State() { var s = (ISsmState)_cpu.CreateSequenceState()!; _owned.Add(s); return s; }

    private void Run(int[] tokens, int[] pos, IKvCache? kv, ISsmState? state, ILoraAdapter? ad)
    {
        var outs = ((IModel)_cpu).ForwardBatch([new SequenceForwardRequest { TokenIds = tokens, Positions = pos, KvCache = kv!, SsmState = state, Adapter = ad }], -1);
        foreach (var t in outs) t.Dispose();
    }

    // ── KV guard alone: the state is fresh, only the KV cache carries A's history ──

    private Exception? KvScenario(NemotronHLora.OwnerMutant mutant)
    {
        var kv = Kv();
        Run(Fx.Prompt, Pos, kv, State(), _a);
        _cpu.LoraOwnerMutant = mutant;
        try { return Record.Exception(() => Run(Next, NextPos, kv, State(), _b)); }
        finally { _cpu.LoraOwnerMutant = NemotronHLora.OwnerMutant.None; }
    }

    [Fact]
    public void KvGuard_RefusesAForeignContinuation_WithAFreshState()
        => Assert.Contains("KV cache", Assert.IsType<LoraStateConflictException>(KvScenario(NemotronHLora.OwnerMutant.None)).Message);

    [Fact]
    public void KvGuard_Mutant_SkipKv_LetsTheBlendThrough()
        => Assert.Null(KvScenario(NemotronHLora.OwnerMutant.SkipKv));

    // ── state guard alone (threaded state): no KV cache, only the state carries A's history ──

    private Exception? ThreadedStateScenario(NemotronHLora.OwnerMutant mutant)
    {
        var s = State();
        Run(Fx.Prompt, Pos, null, s, _a);
        _cpu.LoraOwnerMutant = mutant;
        try { return Record.Exception(() => Run(Next, NextPos, null, s, _b)); }
        finally { _cpu.LoraOwnerMutant = NemotronHLora.OwnerMutant.None; }
    }

    [Fact]
    public void StateGuard_Threaded_RefusesAForeignContinuation_WithoutAKvCache()
        => Assert.Contains("SSM / conv state", Assert.IsType<LoraStateConflictException>(ThreadedStateScenario(NemotronHLora.OwnerMutant.None)).Message);

    [Fact]
    public void StateGuard_Threaded_Mutant_SkipState_LetsTheBlendThrough()
        => Assert.Null(ThreadedStateScenario(NemotronHLora.OwnerMutant.SkipState));

    // ── state guard alone (model-owned state): adapter -> base continuation ──

    private Exception? ModelOwnedScenario(NemotronHLora.OwnerMutant mutant, ILoraAdapter? first, ILoraAdapter? second)
    {
        using (var t = _cpu.Forward(Fx.Prompt, Pos, -1, null, first)) { }
        _cpu.LoraOwnerMutant = mutant;
        try { return Record.Exception(() => { using var t = _cpu.Forward(Next, NextPos, -1, null, second); }); }
        finally { _cpu.LoraOwnerMutant = NemotronHLora.OwnerMutant.None; }
    }

    [Fact]
    public void StateGuard_ModelOwned_RefusesAdapterThenBase()
        => Assert.Contains("base model", Assert.IsType<LoraStateConflictException>(ModelOwnedScenario(NemotronHLora.OwnerMutant.None, _a, null)).Message);

    [Fact]
    public void StateGuard_ModelOwned_RefusesBaseThenAdapter()
        => Assert.IsType<LoraStateConflictException>(ModelOwnedScenario(NemotronHLora.OwnerMutant.None, null, _a));

    [Fact]
    public void StateGuard_ModelOwned_Mutant_SkipState_LetsTheBlendThrough()
        => Assert.Null(ModelOwnedScenario(NemotronHLora.OwnerMutant.SkipState, _a, null));

    // ── what stays allowed ──

    [Fact]
    public void SameAdapter_Continues_AndAZeroScaleAdapterContinuesTheBase()
    {
        Assert.Null(ModelOwnedScenario(NemotronHLora.OwnerMutant.None, _a, _a));
        Assert.Null(ModelOwnedScenario(NemotronHLora.OwnerMutant.None, null, _zero));   // zero scale runs (and owns) the base forward
    }

    [Fact]
    public void Position0_UnderAnotherAdapter_RestartsTheState_BitIdenticalToAFreshOne()
    {
        var s = State();
        Run(Fx.Prompt, Pos, null, s, _a);
        var restarted = ((IModel)_cpu).ForwardBatch([new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = Pos, KvCache = null!, SsmState = s, Adapter = _b }], -1);
        var fresh = ((IModel)_cpu).ForwardBatch([new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = Pos, KvCache = null!, SsmState = State(), Adapter = _b }], -1);
        try
        {
            unsafe
            {
                var x = new ReadOnlySpan<float>((void*)restarted[0].DataPointer, (int)restarted[0].ElementCount).ToArray();
                var y = new ReadOnlySpan<float>((void*)fresh[0].DataPointer, (int)fresh[0].ElementCount).ToArray();
                Assert.Equal(y, x);   // the stale A history was reset, not blended
            }
            Assert.Same(_b, LoraOwnership.Get(s).Owner);
        }
        finally { foreach (var t in restarted.Concat(fresh)) t.Dispose(); }
    }

    // ── batch: ownership admitted before any request runs ──

    [Fact]
    public void Batch_WithOneForeignContinuation_RunsNoRequest()
    {
        var s0 = State();
        var s1 = State();
        var kv1 = Kv();
        Run(Fx.Prompt, Pos, kv1, s1, _a);
        int kvBefore = kv1.CurrentLength;
        var ex = Record.Exception(() => ((IModel)_cpu).ForwardBatch(
        [
            new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = Pos, KvCache = null!, SsmState = s0, Adapter = _b },
            new SequenceForwardRequest { TokenIds = Next, Positions = NextPos, KvCache = kv1, SsmState = s1, Adapter = _b },
        ], -1));
        Assert.IsType<LoraStateConflictException>(ex);
        Assert.False(LoraOwnership.Get(s0).Bound, "request 0 ran although the batch was refused");
        Assert.Equal(kvBefore, kv1.CurrentLength);
        Assert.Same(_a, LoraOwnership.Get(s1).Owner);
    }

    [Fact]
    public void Reset_ClearsTheOwner()
    {
        var s = State();
        Run(Fx.Prompt, Pos, null, s, _a);
        Assert.True(LoraOwnership.Get(s).Bound);
        s.Reset();
        Assert.False(LoraOwnership.Get(s).Bound);
        Run(Next, NextPos, null, s, _b);   // an explicitly reset state may be continued under anything
    }
}
