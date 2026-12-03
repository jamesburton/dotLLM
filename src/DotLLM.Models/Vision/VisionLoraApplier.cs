using DotLLM.Core.Lora;
using DotLLM.Cpu.Kernels;

namespace DotLLM.Models.Vision;

/// <summary>Deliberately wrong vision-LoRA applications used to prove the vision-LoRA gates can fail (CLAUDE.md "Prove the Test Can Fail"). Test-only.</summary>
public enum VisionLoraMutant
{
    /// <summary>The correct implementation.</summary>
    None,
    /// <summary>The tower blocks' deltas are skipped (patch embedding and projector still apply).</summary>
    SkipTowerBlocks,
    /// <summary>The projector (<c>mm.*</c>) deltas are skipped.</summary>
    SkipProjector,
    /// <summary>The patch embedding delta is skipped.</summary>
    SkipPatchEmbedding,
    /// <summary>Block <c>i</c> applies the factors of block <c>i + 1</c> (wrapping).</summary>
    WrongLayer,
}

/// <summary>
/// CPU application of vision-tower / projector LoRA factors (issue #2170): <c>y += (alpha / rank) (x B) A</c> after a linear's base GEMM, never merged. Shared
/// by both CPU encoders. One instance per encode call; the adapter is validated against the tower's site geometry before any compute.
/// </summary>
internal sealed unsafe class VisionLoraApplier
{
    private readonly ILoraAdapter _adapter;
    private readonly float _scale;
    private readonly int _blocks;
    private readonly VisionLoraMutant _mutant;

    /// <summary>Optional observer: (site tensor name, applied). Test seam to prove which sites ran.</summary>
    internal Action<string>? Tap { get; set; }

    internal VisionLoraApplier(ILoraAdapter adapter, int blocks, VisionLoraMutant mutant)
    {
        _adapter = adapter; _scale = adapter.Alpha / adapter.Rank; _blocks = blocks; _mutant = mutant;
    }

    /// <summary>
    /// Refuses, naming the site, every factor pair the tower has no linear for (wrong site name for this projector type, block index out of range) or whose
    /// shape differs from the base linear. <paramref name="dims"/> returns (in, out) of a site, or null when the tower has no such linear.
    /// </summary>
    internal static void Validate(ILoraAdapter adapter, string tower, int blocks, Func<int, string, (int In, int Out)?> dims)
    {
        foreach (var (index, site, w) in adapter.EnumerateVisionWeights())
        {
            string name = VisionLoraSites.TensorName(index, site);
            if (VisionLoraSites.IsBlockSite(site) && index >= blocks)
                throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}' targets {name}; the {tower} vision tower has {blocks} blocks.");
            var d = dims(index, site)
                ?? throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}' targets {name}, which is not a linear of the {tower} vision tower / projector.");
            if (w.InputDim != d.In || w.OutputDim != d.Out)
                throw new ArgumentException($"LoRA adapter '{adapter.Name}' {name} is {w.InputDim}x{w.OutputDim}; the base linear is {d.In}x{d.Out}.");
        }
    }

    /// <summary>Adds the delta of (<paramref name="index"/>, <paramref name="site"/>) to <paramref name="y"/> when the adapter targets it.</summary>
    internal void Apply(int index, string site, float* x, float* y, int rows, int inDim, int outDim)
    {
        bool block = VisionLoraSites.IsBlockSite(site);
        bool projector = site is VisionLoraSites.Mm0 or VisionLoraSites.Mm1 or VisionLoraSites.Mm2;
        if (_mutant == VisionLoraMutant.SkipTowerBlocks && block) return;
        if (_mutant == VisionLoraMutant.SkipProjector && projector) return;
        if (_mutant == VisionLoraMutant.SkipPatchEmbedding && site is VisionLoraSites.PatchEmbd or VisionLoraSites.PatchEmbd1) return;
        int at = _mutant == VisionLoraMutant.WrongLayer && block ? (index + 1) % _blocks : index;
        if (_adapter.GetVisionWeights(at, site) is not { } w) return;
        Tap?.Invoke(VisionLoraSites.TensorName(index, site));
        LoraDelta.Apply(x, (void*)w.BHandle, (void*)w.AHandle, y, rows, inDim, outDim, _adapter.Rank, _scale, w.WeightDType, w.ResolvedAWeightDType);
    }
}
