using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// DoRA at every adapted site of the Vulkan Nemotron-H / Nemotron-H MoE host (#2375, part of #2143): the token-level sites (in/out projections, attention, dense FFN, router, shared expert,
/// latent down/up) and the routed experts. peft: <c>y = g (.) (W0 x + s B A x)</c>, <c>g = m / ||K W0 + s B A||</c> per output row (norm over the input axis), <c>K</c> the per-tensor output scale
/// of <c>ssm_in.scale</c> / <c>ssm_out.scale</c> (already inside <c>y</c> when the delta lands). The delta kernels add <c>s B A x</c> as for plain LoRA, then one epilogue scales the result per output
/// (<see cref="LoraDoraEpilogueKernel"/>; for the routed experts the indexed <see cref="LoraDoraEpilogueExpertsKernel"/>, one F16 table row per expert). Nemotron-H projections carry no bias.
/// </summary>
/// <remarks>
/// g is formed ONCE per (adapter, scale) on the host by the shared <see cref="DoraScaleCache"/> from the host-resident layer weights this model retains (read in place, row by row through the shared
/// dequantizers; no expansion), shared <see cref="DoraGRule"/> included (zero-norm rows), stored F16 and uploaded into buffers owned by the staged <see cref="VulkanLoraAdapter"/>.
/// </remarks>
public sealed partial class VulkanNemotronHTransformerModel
{
    /// <inheritdoc/>
    public bool SupportsDoraLora => true;

    private NemotronHLayerWeights[]? _hostLayers;
    private DoraScaleCache? _doraCache;
    private LoraDoraEpilogueKernel? _doraEpilogue;
    private LoraDoraEpilogueExpertsKernel? _doraExpertEpilogue;

    /// <summary>Test seam: DoRA epilogue dispatches recorded, token sites and expert groups.</summary>
    internal long DoraEpilogueRecords, DoraExpertEpilogueRecords;

    /// <summary>Test seam (mutants): a deliberately wrong DoRA application.</summary>
    internal enum DoraMutantNh { None, DropEpilogue, ShiftedG, WrongExpert }

    /// <summary>Test seam: the wrong application in force (default none).</summary>
    internal DoraMutantNh DoraMutation { get; set; }

    private DoraScaleCache DoraCache => LazyInitializer.EnsureInitialized(ref _doraCache, () => new DoraScaleCache(null, allowMxfp4: true, allowNvfp4: true))!;   // one cache even for concurrent first admissions. MXFP4 / NVFP4 bases are row-decodable (the expert-kernel gap for MXFP4 banks is #402 / #1038, not DoRA); the NVFP4 X.scale rides as the site's BaseScale

    /// <summary>Test seam: the host DoRA store.</summary>
    internal DoraScaleCache DoraStore => DoraCache;

    private DoraBaseSite? ResolveDoraBase(int layer, string proj)
        => _hostLayers is null ? null : NemotronHDoraBase.Resolve(_hostLayers, Config.HiddenSize, layer, proj);

    /// <summary>Builds g for every layer-site magnitude of <paramref name="adapter"/> (once per adapter and scale), refusing by name what cannot be applied.</summary>
    private void EnsureDora(ILoraAdapter adapter)
    {
        if (!adapter.HasDora) return;
        DoraCache.Ensure(adapter, nameof(VulkanNemotronHTransformerModel), ResolveDoraBase, layerSitesOnly: true);
    }

    /// <summary>
    /// Uploads (once per staged adapter) the F16 g of every layer site with a magnitude: one buffer per token-level site, one <c>[numExperts, outDim]</c> table per (layer, expert projection).
    /// Returns true when a buffer was added (descriptor caches must be dropped).
    /// </summary>
    private unsafe bool PrepareLayerDora(VulkanLoraAdapter vkLora)
    {
        var src = vkLora.Source;
        if (!src.HasDora) return false;
        EnsureDora(src);
        bool added = false;
        var expertKinds = new HashSet<(int Layer, string Kind)>();
        foreach (var (layer, proj, _, w) in src.EnumerateWeights()!)
        {
            if (LoraModelSites.IsModelSiteEntry(layer)) continue;   // every other entry carries a magnitude: DoraScaleCache.Ensure refused the adapter otherwise, naming the layer and site
            if (NemotronHLora.TryParseExpertSite(proj, out _, out string kind)) { expertKinds.Add((layer, kind)); continue; }
            if (vkLora.DoraG.ContainsKey((layer, proj))) continue;
            nint g = DoraCache.Get(src, layer, proj);
            long bytes = Math.Max(256, ((w.OutputDim + 1) & ~1) * 2L);
            VulkanLoraAdmission.EnsureFits(_device, $"layer-site DoRA g (layer {layer} '{proj}', {w.OutputDim} features)", bytes);
            var buf = _device.Allocate(bytes);
            var host = new byte[bytes];
            new ReadOnlySpan<byte>((void*)g, w.OutputDim * 2).CopyTo(host);
            _device.Upload(host, buf);
            vkLora.DoraG[(layer, proj)] = buf;
            added = true;
        }
        foreach (var (layer, kind) in expertKinds)
        {
            string key = VulkanLoraAdapter.PackedKeyPrefix + kind;
            if (vkLora.DoraG.ContainsKey((layer, key))) continue;
            var moe = _hostLayers![layer].Moe!;
            int numE = moe.NumExperts, outDim = kind == "up_proj" ? moe.MoeIntermediateSize : NemotronHMoeExpertCompute.ExpertDim(moe, Config.HiddenSize);
            long bytes = Math.Max(256, (((long)numE * outDim + 1) & ~1L) * 2L);
            VulkanLoraAdmission.EnsureFits(_device, $"routed-expert DoRA g table (layer {layer} '{kind}', {numE} experts x {outDim})", bytes);
            var host = new byte[bytes];
            for (int i = 0; i < numE * outDim; i++) BitConverter.TryWriteBytes(host.AsSpan(i * 2, 2), (Half)1f);   // an expert the adapter does not target: g = 1
            for (int e = 0; e < numE; e++)
            {
                string site = $"mlp.experts.{e}.{kind}";
                if (src.GetLayerWeights(layer, site) is null) continue;   // an expert the adapter does not target keeps g = 1
                nint g = DoraCache.Get(src, layer, site);
                new ReadOnlySpan<byte>((void*)g, outDim * 2).CopyTo(host.AsSpan(e * outDim * 2, outDim * 2));
            }
            var buf = _device.Allocate(bytes);
            _device.Upload(host, buf);
            vkLora.DoraG[(layer, key)] = buf;
            added = true;
        }
        if (added) { _doraEpilogue?.InvalidateDescriptorCache(); _doraExpertEpilogue?.InvalidateDescriptorCache(); }
        return added;
    }

    /// <summary>Records the per-output epilogue of a token-level DoRA site (no bias on any Nemotron-H projection).</summary>
    private void RecordDoraEpilogue(nint cmdBuf, VulkanLoraAdapter lora, int key, string proj, VulkanDevice.Buffer y, int rows, int outputDim)
    {
        if (!lora.Source.HasDora || DoraMutation == DoraMutantNh.DropEpilogue) return;
        if (!lora.DoraG.TryGetValue((key, proj), out var g)) return;
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        _doraEpilogue ??= LoraDoraEpilogueKernel.Create(_device, _spvDir);
        LoraDoraEpilogueKernel.TestShiftG = DoraMutation == DoraMutantNh.ShiftedG;
        try { _doraEpilogue.Record(cmdBuf, g, y, bias: null, rows, outputDim); } finally { LoraDoraEpilogueKernel.TestShiftG = false; }
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        DoraEpilogueRecords++;
    }

    /// <summary>Records the epilogue of the routed experts of (<paramref name="key"/>, <paramref name="kind"/>) over the expanded rows.</summary>
    private void RecordDoraExpertEpilogue(nint cmdBuf, VulkanLoraAdapter lora, int key, string kind, VulkanDevice.Buffer y, int rows, int outputDim)
    {
        if (!lora.Source.HasDora || DoraMutation == DoraMutantNh.DropEpilogue) return;
        if (!lora.DoraG.TryGetValue((key, VulkanLoraAdapter.PackedKeyPrefix + kind), out var g)) return;
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        _doraExpertEpilogue ??= LoraDoraEpilogueExpertsKernel.Create(_device, _spvDir);
        LoraDoraEpilogueExpertsKernel.TestShiftG = DoraMutation == DoraMutantNh.ShiftedG;
        LoraDoraEpilogueExpertsKernel.TestExpertOffset = DoraMutation == DoraMutantNh.WrongExpert ? 1 : 0;
        try { _doraExpertEpilogue.Record(cmdBuf, g, y, _state.MoeTopkIndices!, rows, outputDim, _hostLayers![key].Moe!.NumExperts); } finally { LoraDoraEpilogueExpertsKernel.TestShiftG = false; LoraDoraEpilogueExpertsKernel.TestExpertOffset = 0; }
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        DoraExpertEpilogueRecords++;
    }
}
