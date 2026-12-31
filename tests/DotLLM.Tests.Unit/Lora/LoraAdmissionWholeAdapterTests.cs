using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Cuda;
using DotLLM.Models.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Lora;

/// <summary>
/// #2401: every whole-adapter admission validator refuses (typed, <see cref="LoraNotSupportedException"/>) an adapter it cannot see in full, instead of passing it quietly. Two shapes
/// used to pass silently: an adapter that cannot enumerate (the qwen4exp, encoder and model-site validators returned early) and a narrowing view (the five CUDA hosts handed their
/// validator a layer window, which drops every entry outside it). No GPU needed: each refusal fires before the validator reads its configuration, so the config is null here.
/// </summary>
public sealed class LoraAdmissionWholeAdapterTests
{
    /// <summary>An adapter that cannot enumerate its sites (the interface default), the shape of a foreign implementation.</summary>
    private sealed class OpaqueAdapter : ILoraAdapter
    {
        public string Name => "opaque";
        public int Rank => 4;
        public float Alpha => 8f;
        public IReadOnlyList<string> TargetModules => ["q_proj"];
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any) => null;
        public bool IsCompatible(ModelConfig baseConfig) => true;
        public void Dispose() { }
    }

    private static LoraAdapter OutOfRange()
    {
        var a = new LoraAdapter("oor", 2, 4f, ["in_proj"]);
        a.AddLayerWeights(9999, "in_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(16), LoraAdapter.AllocAligned(16), 8, 8));
        return a;
    }

    /// <summary>Every shared validator, each invoked with the adapter under test. The model config is null: the refusal must precede any read of it.</summary>
    private static object[] Case(string name, Action<ILoraAdapter> validate) => [name, validate];

    public static IEnumerable<object[]> Validators() =>
    [
        Case("Lfm2Lora", a => Lfm2Lora.Validate(a, null!, modelSites: ModelSiteSupport.BothWithDora)),
        Case("Lfm3LoraSites", a => Lfm3LoraSites.Validate(a, "m", null!, ModelSiteSupport.BothWithDora)),
        Case("Mamba3Lora", a => Mamba3Lora.Validate(a, "m", 4, _ => (8, 8), ModelSiteSupport.BothWithDora, 16, 8)),
        Case("NemotronHLora", a => NemotronHLora.Validate(a, "m", 4, (_, _) => (8, 8), ModelSiteSupport.BothWithDora, 16, 8)),
        Case("OlalaLoraSites", a => OlalaLoraSites.Validate(a, "m", null!, ModelSiteSupport.BothWithDora)),
        Case("Inkling2Lora", a => Inkling2Lora.Validate(a, null!, "m", ModelSiteSupport.Both)),
        Case("Qwen4ExpLoraContext.Validate", a => Qwen4ExpLoraContext.Validate(a, null!)),
        Case("Qwen4ExpLoraContext.RequireAcceptable", a => Qwen4ExpLoraContext.RequireAcceptable(a, null!, "m", 0, null)),
        Case("Qwen3MoeHybridLora.RequireKnownSites", a => Qwen3MoeHybridLora.RequireKnownSites(a, "m")),
        Case("Qwen3MoeHybridLora.RequireFit", a => Qwen3MoeHybridLora.RequireFit(a, "m", 4, 8, _ => (0, 0), (_, _) => (8, 8))),
        Case("EncoderLoraAdmission", a => EncoderLoraAdmission.RequireAcceptable(a, "m", 4, (_, _) => (8, 8))),
        Case("LoraModelSites.Require", a => LoraModelSites.Require(a, "m", 16, 8, ModelSiteSupport.BothWithDora)),
    ];

    [Theory]
    [MemberData(nameof(Validators))]
    public void AnAdapterThatCannotEnumerate_IsRefused_NotPassedQuietly(string name, Action<ILoraAdapter> validate)
    {
        using var opaque = new OpaqueAdapter();
        Assert.Throws<LoraNotSupportedException>(() => validate(opaque));
        _ = name;
    }

    [Theory]
    [MemberData(nameof(Validators))]
    public void AnAdapterBehindANarrowingView_IsRefused_NotValidatedOnANarrowedCopy(string name, Action<ILoraAdapter> validate)
    {
        // The mutant: the exact wrap the five CUDA hosts used (a DoRA-free view over a layer window). The window drops the layer-9999 entry, so the validator would see an empty adapter.
        using var real = OutOfRange();
        var rewrapped = new CudaDoraFreeLayerView(new LayerWindowLoraAdapter(real, 0, 4));
        Assert.Empty(rewrapped.EnumerateWeights()!);
        if (name == "LoraModelSites.Require") return;   // the model-site validator is also handed windows by the pipeline hosts (CudaWindowLora), which own their own layer bound
        Assert.Throws<LoraNotSupportedException>(() => validate(rewrapped));
        Assert.Throws<LoraNotSupportedException>(() => validate(new LayerWindowLoraAdapter(real, 0, 4)));
    }

    [Fact]
    public void ABlendView_IsAFaithfulView_AndIsAccepted()
    {
        using var real = OutOfRange();
        var blend = new ScaledLoraAdapter(real, 0.5f);
        LoraAdmission.RequireWhole(blend, "m");
        Assert.Single(LoraAdmission.RequireEnumerable(blend, "m"));
    }

    [Fact]
    public void TheRealAdapter_WithAnOutOfRangeLayer_IsRefusedByTheShapeAndLayerChecks()
    {
        // The un-wrapped adapter reaches the validator's own layer-bound check (the check the window used to hide).
        using var real = OutOfRange();
        Assert.Throws<LoraNotSupportedException>(() => Mamba3Lora.Validate(real, "m", 4, _ => (8, 8)));
        Assert.Throws<LoraNotSupportedException>(() => NemotronHLora.Validate(real, "m", 4, (_, _) => (8, 8)));
    }

    [Fact]
    public void HasModelEntries_OnAnAdapterThatCannotEnumerate_SaysYes_SoTheHostRunsTheRefusingCheck()
    {
        using var opaque = new OpaqueAdapter();
        Assert.True(LoraModelSites.HasModelEntries(opaque));
    }
}
