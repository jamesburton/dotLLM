using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>#2359, CPU host: the dense <see cref="TransformerModel"/> binds its KV cache to the adapter that wrote it (see <see cref="DenseKvBindingScenarios"/>).</summary>
public sealed class DenseKvBindingCpuTests : IDisposable
{
    private readonly DenseKvBindingFixture _fx = new();
    private readonly TransformerModel _model;
    private readonly DenseKvBindingScenarios _s;

    public DenseKvBindingCpuTests()
    {
        _model = TransformerModel.BuildFromPrebuiltWeights(_fx.Weights, _fx.Config);
        _s = new DenseKvBindingScenarios((IModel)_model, () => new SimpleKvCache(KvGeometry.FromConfig(_fx.Config), DenseKvBindingFixture.MaxSeq),
            off => _model.LoraOwnershipGuardDisabled = off, _fx);
    }

    public void Dispose() { _model.Dispose(); _fx.Dispose(); }

    [Fact] public void CrossAdapterContinuation_IsRefused() => _s.CrossAdapterContinuation_IsRefused();
    [Fact] public void BaseAfterAdapter_IsRefused() => _s.BaseAfterAdapter_IsRefused();
    [Fact] public void AdapterAfterBase_IsRefused() => _s.AdapterAfterBase_IsRefused();
    [Fact] public void SameOwnerContinuation_Works() => _s.SameOwnerContinuation_Works();
    [Fact] public void RestartAtPositionZero_Rebinds() => _s.RestartAtPositionZero_Rebinds();
    [Fact] public void ZeroScaleAdapter_IsTheBaseModel() => _s.ZeroScaleAdapter_IsTheBaseModel();
    [Fact] public void Batch_AdmitsWhole_AndSchedulerShapedBatchesPass() => _s.Batch_AdmitsWhole_AndSchedulerShapedBatchesPass();
    [Fact] public void SeededCache_CarriesTheOwner() => _s.SeededCache_CarriesTheOwner();
    [Fact] public void Mutant_GuardRemoved_LetsTheBlendThrough() => _s.GuardRemoved_LetsTheBlendThrough();
}
