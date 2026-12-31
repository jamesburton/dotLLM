using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Layer-site DoRA on the Vulkan Inkling 2 host (#2516): <c>y = g (.) (K W0 x + s B A x)</c>, <c>g = m / ||K W0 + s B A||</c> per output row, over every adapted projection (attention, router, routed experts,
/// loop controllers), GGUF and Neutrino-2 weights. g is formed ONCE per adapter on the host by the CPU reference's own norm pass (<see cref="Inkling2TransformerModel.EnsureLayerDora"/>, over a weight-sharing
/// host model: the GGUF tensors are the same mmap, the Neutrino-2 sites go through the same containers and row decoders), so the quantized weights are read in place and nothing wider than them is kept; g is
/// uploaded F16 next to the layer's factor slab (<see cref="VulkanInkling2LoraAdapter.LayerSlab.G"/>). Applying it costs one in-place multiply per dense site (<c>inkling2_dora_epi</c>), a logit scale
/// inside the router shader, and, for routed experts, an F16 per-(token, slot) g table (<c>inkling2_dora_expand</c>) that the MoE gate-up / down LoRA variants multiply in right after the delta joins.
/// </summary>
public sealed unsafe partial class VulkanInkling2TransformerModel
{
    /// <summary>Test seam: a deliberately wrong DoRA application (the mutants of #2516); None in production.</summary>
    internal enum DoraMutantVk
    {
        /// <summary>The real behaviour.</summary>
        None,
        /// <summary>No g is applied anywhere (the adapter runs as plain LoRA).</summary>
        DropG,
        /// <summary>Every g table is read one row late (<c>g[(m + 1) % out]</c>).</summary>
        ShiftedG,
    }

    internal DoraMutantVk DoraMut { get; set; }

    /// <summary>Proof hooks (#2516): in-place g epilogues, expert g expansions and router logit scalings recorded.</summary>
    internal long DoraEpilogueDispatches { get; private set; }
    internal long DoraExpertExpansions { get; private set; }
    internal long DoraRouterScalings { get; private set; }

    /// <inheritdoc/>
    /// <remarks>Layer-site (#2516) and model-site DoRA are applied by this host.</remarks>
    public bool SupportsDoraLora => true;

    private Inkling2TransformerModel? _doraHost;
    private int _doraKeyValidated = int.MinValue;
    private VulkanDevice.Buffer? _doraGUp, _doraGDown;

    /// <summary>
    /// The CPU reference model over the same weights, built on first use by a DoRA adapter: its norm pass forms g (<see cref="Inkling2TransformerModel.EnsureLayerDora"/>) from the weights as the forward
    /// multiplies them. KV is lazy, so it holds only the (shared, mapped) weight views, the small narrowed loop controllers and, with Neutrino-2, the row decoders.
    /// </summary>
    internal Inkling2TransformerModel DoraHost
    {
        get
        {
            if (_doraHost is { } h) return h;
            if (_gguf is null)
            {
                // Built from the containers alone (#2511): the same containers, not owned by the CPU host (this model owns them).
                var n2s = _n2m!.Src;
                return _doraHost = Inkling2TransformerModel.LoadNeutrino2(n2s.Mac, n2s.Srv, Config, ThreadingConfig.Auto, Inkling2Options.FromEnvironment(), ownsContainers: false);
            }
            h = Inkling2TransformerModel.LoadFromGguf(_gguf, Config, ThreadingConfig.Auto, Inkling2Options.FromEnvironment());
            try { if (_n2m is { } n2) h.ApplyNeutrino2(n2.Src.Mac, n2.Src.Srv, n2.Src.Groups); }
            catch { h.Dispose(); throw; }
            return _doraHost = h;
        }
    }

    /// <summary>Allocates the per-(token, slot) expert g scratch (gate-up <c>[chunk * topk, 2 * ff]</c>, down <c>[chunk * topk, hidden]</c>, F16) once, at admission.</summary>
    private void EnsureDoraScratch()
    {
        if (_doraGUp is not null) return;
        _doraGUp = Own(_device.AllocateDeviceLocal(Math.Max(16, (long)_chunk * _topk * 2 * _ff * 2)));
        _doraGDown = Own(_device.AllocateDeviceLocal(Math.Max(16, (long)_chunk * _topk * _H * 2)));
        _deviceBytes += _doraGUp.Size + _doraGDown.Size;
    }

    private static bool HasLayerSiteMagnitude(ILoraAdapter adapter)
    {
        if (!adapter.HasDora) return false;
        foreach (var (layer, _, _, w) in adapter.EnumerateWeights()!)
            if (w.HasMagnitude && !LoraModelSites.IsModelSiteEntry(layer)) return true;
        return false;
    }

    private void PrepareLayerDora(ILoraAdapter adapter)
    {
        if (HasLayerSiteMagnitude(adapter))
        {
            DoraHost.EnsureLayerDora(adapter);
            EnsureDoraScratch();   // sized at admission, before anything is enqueued: a refusal never lands mid-forward
        }
        _doraKeyValidated = LoraAdapterMath.ScaleKey(adapter);   // validated once per (adapter, scale): also for a model-site-only DoRA adapter
    }

    private nint DoraGOf(ILoraAdapter adapter, int layer, string proj) => DoraHost.DoraStore.Get(adapter, layer, proj);

    private bool DoraOn => DoraMut != DoraMutantVk.DropG;
    private uint DoraShift => DoraMut == DoraMutantVk.ShiftedG ? 1u : 0u;

    /// <summary>The in-place g multiply of a dense site's output <paramref name="y"/> (<c>[rows, outDim]</c>, base + delta joined); no-op for a plain-LoRA unit.</summary>
    private void DoraEpilogue(VulkanInkling2LoraAdapter.LayerSlab slab, int unit, VulkanDevice.Buffer y, int rows, int outDim)
    {
        if (!DoraOn || slab.G is not { } g || slab.GOffsets![unit] == VulkanInkling2LoraAdapter.NoG) return;
        var k = Kernel("dorag", "inkling2_dora_epi", 3, 4);
        Run(k, 1u << 2, [(uint)outDim, (uint)rows, (uint)unit, DoraShift], (uint)((outDim + 63) / 64), (uint)rows, 1, g, slab.GUnits!, y);
        DoraEpilogueDispatches++;
    }

    /// <summary>The router's g mode (0 none, 1 DoRA, 2 shifted mutant), its element offset in the layer's g table and the table (the dummy when none).</summary>
    private (uint Mode, uint Off, VulkanDevice.Buffer Buf) DoraRouterG(int slotIx, int ip)
    {
        if (!DoraOn || !LoraDenseSite(slotIx, ip, Inkling2Lora.Router, out var slab, out int unit) || slab.G is not { } g || slab.GOffsets![unit] == VulkanInkling2LoraAdapter.NoG)
            return (0u, 0u, _dummy);
        DoraRouterScalings++;
        return (DoraMut == DoraMutantVk.ShiftedG ? 2u : 1u, slab.GOffsets[unit], g);
    }

    /// <summary>
    /// The F16 g table of the routed experts of the rows in flight, <c>[P, 2 * dim]</c> (gate columns first, up second) for the gate-up pair, <c>[P, dim]</c> for the down projection, with 1.0 for an
    /// expert / half the adapter does not carry a magnitude for; null when neither half has any DoRA expert (the shader then runs with no g).
    /// </summary>
    private VulkanDevice.Buffer? DoraExpertG(VulkanInkling2LoraAdapter.LayerSlab? gate, int gateTab, VulkanInkling2LoraAdapter.LayerSlab? up, int upTab, int rows, int dim, bool down = false)
    {
        bool hg = DoraOn && gate?.G is not null, hu = DoraOn && up?.G is not null;
        if (!hg && !hu) return null;
        int stride = down ? dim : 2 * dim;
        EnsureDoraScratch();
        var scratch = (down ? _doraGDown : _doraGUp)!;
        var k = Kernel("doraex", "inkling2_dora_expand", 5, 7, false);
        void Half(VulkanInkling2LoraAdapter.LayerSlab? slab, bool has, int tabOff, int yOff)
        {
            if (has)
                Run(k, 1u << 4, [(uint)dim, (uint)rows, (uint)tabOff, (uint)stride, (uint)yOff, DoraShift, 1u], (uint)((dim + 63) / 64), (uint)rows, 1, slab!.G!, slab.GUnits!, _sel, slab.Tab, scratch);
            else
                Run(k, 1u << 4, [(uint)dim, (uint)rows, 0u, (uint)stride, (uint)yOff, 0u, 0u], (uint)((dim + 63) / 64), (uint)rows, 1, _dummy, _dummy, _sel, _dummy, scratch);
        }
        if (down) Half(up, hu, upTab, 0);
        else { Half(gate, hg, gateTab, 0); Half(up, hu, upTab, dim); }
        DoraExpertExpansions++;
        return scratch;
    }
}
