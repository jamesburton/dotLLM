using System.Runtime.InteropServices;
using DotLLM.Core.Models;

namespace DotLLM.Core.Lora;

/// <summary>
/// Composes an ordered stack of LoRA adapters into a single <see cref="LoraAdapter"/>
/// by rank-concatenation, so every backend's existing single-adapter apply path
/// computes the additive stack delta <c>Σᵢ wᵢ·(αᵢ/rᵢ)·(x·Bᵢ)·Aᵢ</c> unchanged.
/// </summary>
/// <remarks>
/// For each adapted <c>(layer, proj)</c> site the composite buffers are
/// <c>B = [B₁;…;Bₙ]</c> (rows stacked on the rank axis) and
/// <c>A = [A₁'|…|Aₙ']</c> (columns concatenated on the rank axis) where each
/// <c>Aᵢ' = (wᵢ·αᵢ/rᵢ)·Aᵢ</c>. The composite's <c>Alpha = Rank = Σrᵢ</c> so the
/// runtime scale (<c>Alpha/Rank</c>) is 1. Stacked adapters must have uniform site
/// coverage (every site targeted by one is targeted by all) and F32 weights.
/// </remarks>
public static unsafe class LoraComposer
{
    private static readonly string[] StandardProjections =
        { "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj" };

    /// <summary>
    /// Composes a stack of LoRA adapters into a single composite <see cref="LoraAdapter"/>
    /// via rank-concatenation. The composite has <c>Rank = Alpha = Σrᵢ</c> so that
    /// the runtime's <c>scale = Alpha/Rank = 1</c> and each adapter's contribution
    /// is pre-baked into the A columns as <c>wᵢ·αᵢ/rᵢ</c>.
    /// </summary>
    /// <param name="stack">
    /// Ordered list of (adapter, weight) pairs. Weight 1.0 means full contribution;
    /// weight 0.5 means half contribution. At least one element required.
    /// </param>
    /// <param name="cfg">
    /// Model configuration used to enumerate layers. Only <see cref="ModelConfig.NumLayers"/>
    /// is consumed; all adapters are expected to be compatible with this config.
    /// </param>
    /// <param name="maxRank">
    /// Optional upper bound on the composite rank; default none (#2143: no device has a rank cap any more).
    /// Throws <see cref="NotSupportedException"/> if the sum exceeds it.
    /// </param>
    /// <returns>
    /// A new <see cref="LoraAdapter"/> that is owned by the caller and must be disposed.
    /// The input adapters are NOT disposed — the caller continues to own them.
    /// </returns>
    /// <exception cref="ArgumentException">Stack is empty.</exception>
    /// <exception cref="NotSupportedException">
    /// Composite rank exceeds <paramref name="maxRank"/>, or an adapter has non-F32 weights.
    /// </exception>
    /// <exception cref="InvalidOperationException">
    /// Adapters have non-uniform coverage (some but not all target a given site), or
    /// incompatible dimensions at a site.
    /// </exception>
    public static LoraAdapter Compose(
        IReadOnlyList<(ILoraAdapter adapter, float weight)> stack,
        ModelConfig cfg,
        int maxRank = int.MaxValue)
    {
        ArgumentNullException.ThrowIfNull(stack);
        ArgumentNullException.ThrowIfNull(cfg);
        if (stack.Count == 0)
            throw new ArgumentException("Stack must contain at least one adapter.", nameof(stack));

        // The composite rank at a site is the SUM of the stacked adapters' ranks AT THAT SITE (#2172: ranks may differ per site); the adapter-level rank is the
        // maximum such sum. It is computed here, before anything is allocated, so the cap check below still refuses up front.
        int totalRank = 0;
        var perSite = new Dictionary<(int, string), int>();
        bool enumerable = true;
        foreach (var (a, _) in stack)
        {
            // DoRA is not additive (g = m / ||W0 + sBA|| depends on the adapter's own delta), so rank-concatenation would drop the magnitude.
            LoraDora.RequireNone(a, "adapter stacking (LoraComposer rank-concatenation)");
            var entries = a.EnumerateWeights();
            if (entries is null) { enumerable = false; break; }
            foreach (var (layer, proj, region, w) in entries)
                if (region == LoraRegion.Any)
                    perSite[(layer, proj)] = perSite.GetValueOrDefault((layer, proj)) + a.RankFor(in w);
        }
        // An adapter that cannot enumerate its sites falls back to the sum of the adapter-level ranks (an over-estimate, so still safe).
        totalRank = enumerable && perSite.Count > 0 ? perSite.Values.Max() : stack.Sum(s => s.adapter.Rank);
        // Vision-tower / projector sites (#2170) stack per site as well; the composite's adapter-level rank must cover the widest of them.
        var visionRank = new Dictionary<(int, string), int>();
        foreach (var (a, _) in stack)
            foreach (var (vIndex, vSite, vw) in a.EnumerateVisionWeights())
                visionRank[(vIndex, vSite)] = visionRank.GetValueOrDefault((vIndex, vSite)) + a.RankFor(in vw);
        if (visionRank.Count > 0) totalRank = Math.Max(totalRank, visionRank.Values.Max());

        if (totalRank > maxRank)
            throw new NotSupportedException(
                $"Composed LoRA rank {totalRank} exceeds the device delta rank cap ({maxRank}). " +
                "Use fewer or lower-rank adapters.");

        var projNames = new HashSet<string>(StringComparer.Ordinal);
        foreach (var (a, _) in stack)
            foreach (var p in a.TargetModules) projNames.Add(p);
        if (projNames.Count == 0)
            foreach (var p in StandardProjections) projNames.Add(p);

        string name = "stack[" + string.Join("+", stack.Select(s => s.adapter.Name)) + "]";
        // q/k row order (#2200): the stack inherits the one stated order; two different stated orders cannot share a base.
        var qkOrder = LoraQkRowOrder.Unspecified;
        foreach (var (a, _) in stack)
        {
            var o = LoraAdapter.AsConcrete(a)?.QkRowOrder ?? LoraQkRowOrder.Unspecified;
            if (o == LoraQkRowOrder.Unspecified) continue;
            if (qkOrder != LoraQkRowOrder.Unspecified && qkOrder != o)
                throw new LoraNotSupportedException(
                    $"LoRA stack mixes adapters whose q_proj / k_proj rows are in different orders (Hugging Face and llama.cpp-permuted, #2200); "
                    + "load every adapter for the same base model.");
            qkOrder = o;
        }

        var composite = new LoraAdapter(name, totalRank, totalRank, projNames.ToArray()) { QkRowOrder = qkOrder };

        try
        {
            for (int layer = 0; layer < cfg.NumLayers; layer++)
            {
                foreach (var proj in projNames)
                {
                    // Coverage at this site: either ALL or NONE of the stack must target it.
                    int covered = 0;
                    foreach (var (a, _) in stack)
                        if (a.GetLayerWeights(layer, proj) is not null) covered++;
                    if (covered == 0) continue;
                    if (covered != stack.Count)
                        throw new InvalidOperationException(
                            $"LoRA stack has non-uniform coverage at layer {layer} '{proj}': " +
                            $"{covered}/{stack.Count} adapters target it. Stacked adapters must target " +
                            "the same (layer, projection) sites.");

                    int inputDim = -1, outputDim = -1, rSum = 0;
                    foreach (var (a, _) in stack)
                    {
                        var w = a.GetLayerWeights(layer, proj)!.Value;
                        if (w.WeightDType == LoraWeightDType.Q8_0 || w.ResolvedAWeightDType == LoraWeightDType.Q8_0)
                            throw new NotSupportedException(
                                $"LoRA stacking supports F32, F16 and BF16 factors (widened into the F32 composite); adapter '{a.Name}' layer {layer} '{proj}' " +
                                $"is {w.WeightDType}.");
                        if (inputDim < 0) { inputDim = w.InputDim; outputDim = w.OutputDim; }
                        else if (w.InputDim != inputDim || w.OutputDim != outputDim)
                            throw new InvalidOperationException(
                                $"Incompatible dims at layer {layer} '{proj}': {w.InputDim}x{w.OutputDim} " +
                                $"vs {inputDim}x{outputDim}.");
                        rSum += a.RankFor(in w);
                    }

                    nint bConcat = LoraAdapter.AllocAligned((long)rSum * inputDim);   // [rSum, inputDim]
                    nint aConcat = LoraAdapter.AllocAligned((long)outputDim * rSum);  // [outputDim, rSum]
                    float* bDst = (float*)bConcat;
                    float* aDst = (float*)aConcat;

                    int rowOffset = 0;
                    foreach (var (a, weight) in stack)
                    {
                        var w = a.GetLayerWeights(layer, proj)!.Value;
                        int rank = a.RankFor(in w);
                        float scale = weight * a.ScaleFor(in w);

                        // B block: contiguous [rank, inputDim] at row offset, widened to F32 (F16 / BF16 factors, e.g. a GGUF adapter narrowed at load).
                        float* bBlock = bDst + (long)rowOffset * inputDim;
                        for (long i = 0, n = (long)rank * inputDim; i < n; i++) bBlock[i] = ReadFactor(w.BHandle, w.WeightDType, i);

                        // A block: per output row, [rank] cols at col offset, pre-scaled, widened.
                        for (int o = 0; o < outputDim; o++)
                        {
                            float* dst = aDst + (long)o * rSum + rowOffset;
                            for (int r = 0; r < rank; r++) dst[r] = ReadFactor(w.AHandle, w.ResolvedAWeightDType, (long)o * rank + r) * scale;
                        }
                        rowOffset += rank;
                    }

                    composite.AddLayerWeights(layer, proj,
                        new LoraLayerWeights(aConcat, bConcat, inputDim, outputDim, SiteRank: rSum));
                }
            }
            ComposeVision(stack, composite);
        }
        catch
        {
            composite.Dispose(); // free any buffers added before the failure
            throw;
        }
        return composite;
    }

    /// <summary>Rank-concatenates the vision-tower / projector sites (#2170) under the same uniform-coverage rule as the text sites.</summary>
    private static void ComposeVision(IReadOnlyList<(ILoraAdapter adapter, float weight)> stack, LoraAdapter composite)
    {
        var keys = new SortedSet<(int Index, string Site)>(Comparer<(int Index, string Site)>.Create(
            (x, y) => x.Index != y.Index ? x.Index.CompareTo(y.Index) : string.CompareOrdinal(x.Site, y.Site)));
        foreach (var (a, _) in stack)
            foreach (var (index, site, _) in a.EnumerateVisionWeights()) keys.Add((index, site));
        foreach (var (index, site) in keys)
        {
            int covered = 0;
            foreach (var (a, _) in stack) if (a.GetVisionWeights(index, site) is not null) covered++;
            if (covered != stack.Count)
                throw new InvalidOperationException(
                    $"LoRA stack has non-uniform vision coverage at {VisionLoraSites.TensorName(index, site)}: {covered}/{stack.Count} adapters target it.");
            int inputDim = -1, outputDim = -1, rSum = 0;
            foreach (var (a, _) in stack)
            {
                var w = a.GetVisionWeights(index, site)!.Value;
                rSum += a.RankFor(in w);
                if (w.WeightDType == LoraWeightDType.Q8_0 || w.ResolvedAWeightDType == LoraWeightDType.Q8_0)
                    throw new NotSupportedException($"LoRA stacking supports F32, F16 and BF16 factors; adapter '{a.Name}' {VisionLoraSites.TensorName(index, site)} is {w.WeightDType}.");
                if (inputDim < 0) { inputDim = w.InputDim; outputDim = w.OutputDim; }
                else if (w.InputDim != inputDim || w.OutputDim != outputDim)
                    throw new InvalidOperationException($"Incompatible dims at {VisionLoraSites.TensorName(index, site)}: {w.InputDim}x{w.OutputDim} vs {inputDim}x{outputDim}.");
            }
            nint bConcat = LoraAdapter.AllocAligned((long)rSum * inputDim);
            nint aConcat = LoraAdapter.AllocAligned((long)outputDim * rSum);
            float* bDst = (float*)bConcat, aDst = (float*)aConcat;
            int rowOffset = 0;
            foreach (var (a, weight) in stack)
            {
                var w = a.GetVisionWeights(index, site)!.Value;
                int rank = a.RankFor(in w);
                float scale = weight * a.ScaleFor(in w);
                float* bBlock = bDst + (long)rowOffset * inputDim;
                for (long i = 0, n = (long)rank * inputDim; i < n; i++) bBlock[i] = ReadFactor(w.BHandle, w.WeightDType, i);
                for (int o = 0; o < outputDim; o++)
                {
                    float* dst = aDst + (long)o * rSum + rowOffset;
                    for (int r = 0; r < rank; r++) dst[r] = ReadFactor(w.AHandle, w.ResolvedAWeightDType, (long)o * rank + r) * scale;
                }
                rowOffset += rank;
            }
            composite.AddVisionWeights(index, site, new LoraLayerWeights(aConcat, bConcat, inputDim, outputDim, SiteRank: rSum));
        }
    }

    private static unsafe float ReadFactor(nint basePtr, LoraWeightDType dtype, long index) => dtype switch
    {
        LoraWeightDType.F32 => ((float*)basePtr)[index],
        LoraWeightDType.F16 => (float)((Half*)basePtr)[index],
        LoraWeightDType.BF16 => BitConverter.UInt32BitsToSingle((uint)((ushort*)basePtr)[index] << 16),
        _ => throw new NotSupportedException($"LoRA factor type {dtype} cannot be widened."),
    };
}
