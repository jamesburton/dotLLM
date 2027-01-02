using DotLLM.Core.Configuration;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Grouped routed-expert prefill (#2501, epic #2464): the routed (token, slot) rows of a chunk are grouped by expert and each expert's MXFP4 bank is
/// read once per 16-row tile by a coopmat GEMM, instead of one GEMV per row. Every inter-kernel tensor is F16, so the path runs on the F16
/// activation arm only. The sequence is: expert offsets, tile list and indirect arguments; gather of <c>x0[t]</c> into expert order (with the inverse
/// permutation); grouped up projection with the clamped ReLU^2 epilogue; grouped down projection; routing-weighted combine back per token, in fixed
/// slot order. Decode (few rows), the BF16 / F32 arms, Q8_0 expert banks and expert-site LoRA keep the per-row kernels.
/// </summary>
public sealed unsafe partial class VulkanNemoChonkTransformerModel
{
    /// <summary>
    /// Routed rows (<c>tokens * expert_used_count</c>) from which a chunk takes the grouped path. Below it the per-row GEMV wins (the tile list,
    /// gather and combine cost several dispatches, and few rows share an expert). Override with <c>DOTLLM_NEMOCHONK_VK_GROUPED_MIN_ROWS</c>
    /// (0 disables the grouped path).
    /// </summary>
    internal const int DefaultGroupedMinRows = 64;

    /// <summary>Most routed rows one grouped chunk takes: the gather's x dispatch is one workgroup per row, and 65535 is Vulkan's guaranteed maxComputeWorkGroupCount.</summary>
    internal const int MaxGroupedRows = 65535;

    private MoeExpertOffsetsKernel? _gOffsets;
    private MoeBuildTileListKernel? _gTiles;
    private MoeGroupedMatmulMxfp4F16ActKernel? _gGemm;
    private SimpleComputeKernel? _gGather, _gCombine;
    private VulkanDevice.Buffer? _gPacked, _gOut, _gInv, _gCounts, _gCounters, _gOffs, _gArgs;
    private bool _gUnavailable;

    /// <summary>Test seam: the routed-row threshold of the grouped path (null = <see cref="DefaultGroupedMinRows"/> or the env override).</summary>
    internal int? GroupedMinRowsOverride { get; set; }

    /// <summary>Number of MoE layer chunks the last forward ran on the grouped path (test evidence that the path ran).</summary>
    internal int GroupedChunksLastForward { get; private set; }

    private int GroupedMinRows
    {
        get
        {
            if (GroupedMinRowsOverride is { } o) return o;
            // DOTLLM_NEMOCHONK_VK_GROUPED_MIN_ROWS: routed rows (tokens x experts used) from which a nemochonk Vulkan MoE chunk takes the grouped MXFP4 expert GEMM (default 64; 0 disables it, keeping the per-row GEMVs).
            string? env = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_GROUPED_MIN_ROWS");
            return env is not null && int.TryParse(env, out int v) ? v : DefaultGroupedMinRows;
        }
    }

    // DOTLLM_NEMOCHONK_VK_BATCH_GROUPED: 1 lets a batched decode forward of 7+ rows take the grouped coopmat expert GEMM (faster at 8 rows? not bit-identical to single-row decode); default off.
    private static readonly bool s_batchGrouped = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_BATCH_GROUPED") == "1";

    private bool GroupedEligible(Layer l, int T, int ffe)
    {
        if (_opt.Activation != NemoChonkVkActivation.F16 || _gUnavailable) return false;
        // Batched decode rows (#2571) keep the per-row expert kernels: the grouped coopmat GEMM sums in another order, so a row's logits would depend on which other rows share its
        // batch (it measured 3 of 4 greedy streams departing from their solo text at 8 rows, where 8 x top-10 = 80 routed rows cross the 64-row threshold).
        if (_rows is not null && !_rowsPrefill && !s_batchGrouped) return false;   // batched PREFILL segments (#2575) take the grouped GEMM their solo prefill does
        int min = GroupedMinRows;
        if (min <= 0 || T * _K < min) return false;
        if ((long)T * _K > MaxGroupedRows) return false;   // the gather dispatches one workgroup per routed row on x (Vulkan's guaranteed limit 65535)
        if (l.UpExps!.Qt != QuantizationType.MXFP4 || l.DownExps!.Qt != QuantizationType.MXFP4) return false;
        if (_lat % MoeGroupedMatmulMxfp4F16ActKernel.KGroup != 0 || ffe % MoeGroupedMatmulMxfp4F16ActKernel.KGroup != 0) return false;
        // Expert-site LoRA / DoRA runs on the per-row kernels (its delta and DoRA g are per (token, slot) row); other adapter sites do not block.
        if (TryLoraExperts(l.Index, up: true, out _, out _) || TryLoraExperts(l.Index, up: false, out _, out _)) return false;
        return EnsureGrouped();
    }

    private bool EnsureGrouped()
    {
        if (_gGemm is not null) return true;
        if (!MoeGroupedMatmulMxfp4F16ActKernel.IsSupportedOn(_device, _spvDir) || !MoeBuildTileListKernel.IsSupportedOn(_spvDir))
        {
            _gUnavailable = true;   // no coopmat / wave64 / SPIR-V: the per-row kernels stay in use
            return false;
        }
        long rows = (long)_chunk * _K;
        _gOffsets = MoeExpertOffsetsKernel.Create(_device, _spvDir);
        _gTiles = MoeBuildTileListKernel.Create(_device, _spvDir);
        _gGemm = MoeGroupedMatmulMxfp4F16ActKernel.Create(_device, _spvDir);
        _gGather = SimpleComputeKernel.Create(_device, _spvDir, "bert_moe_group_f16", buffers: 6, pushWords: 4);
        _gCombine = SimpleComputeKernel.Create(_device, _spvDir, "nemochonk_moe_combine_grouped_f16", buffers: 4, pushWords: 4);
        // F16 [rows, latent] gathered input and down output (the [rows, ffe] up output reuses the per-row path's _eh); uint permutation and offsets.
        _gPacked = Scratch(rows * _lat, 2); _gOut = Scratch(rows * _lat, 2);
        _gInv = Scratch(rows, 4); _gCounts = Scratch(_E, 4); _gCounters = Scratch(_E, 4);
        _gOffs = Scratch(MoeBuildTileListKernel.OffsetsBufferUints(_E, (int)rows), 4);
        _gArgs = Scratch(2 * MoeBuildTileListKernel.ArgsStrideBytes / 4, 4);
        return true;
    }

    /// <summary>Records the grouped routed experts of one MoE layer: <c>_x0</c> (latent, [T, lat]) and the routing (<c>_esel</c>, <c>_eselW</c>) to <c>_rlat</c>.</summary>
    private void RecordGroupedExperts(Layer l, int T, int ffe)
    {
        int rows = T * _K;
        if (rows > MaxGroupedRows) throw new InvalidOperationException($"grouped expert chunk of {rows} routed rows exceeds the gather's {MaxGroupedRows}-workgroup dispatch");
        uint mx = Mutant switch { NemoChonkVkMutant.Mxfp4NibbleSwap => 1u, NemoChonkVkMutant.Mxfp4ScaleOffByOne => 2u, _ => 0u } << 8;
        uint drop = Mutant == NemoChonkVkMutant.GroupedDropLastTile ? 1u << 16 : Mutant == NemoChonkVkMutant.GroupedLocalRowBaseDropped ? 1u << 17 : 0u;
        uint upAct = Mutant == NemoChonkVkMutant.NoReluClamp ? 1u : 3u;
        uint combineMut = Mutant switch { NemoChonkVkMutant.GroupedCombineUnweighted => 1u, NemoChonkVkMutant.GroupedCombineSlotShift => 2u, NemoChonkVkMutant.GroupedCombineWeightShift => 3u, _ => 0u };

        // These kernels record directly (not through Run), so flush the hazard tracker: the router and latent-down writes must be visible.
        FlushPending();
        _gOffsets!.Record(_cmd, _esel, _gCounts!, _gOffs!, _gCounters!, rows, _E);
        KernelSupport.ComputeToComputeBarrier(_cmd);
        _gTiles!.Record(_cmd, _gOffs!, _gArgs!, _E, MoeGroupedMatmulMxfp4F16ActKernel.MTiles(ffe), MoeGroupedMatmulMxfp4F16ActKernel.MTiles(_lat));
        _gGather!.Record(_cmd, [_x0.Handle, _esel.Handle, _gOffs!.Handle, _gCounters!.Handle, _gPacked!.Handle, _gInv!.Handle],
            [(uint)rows, (uint)_lat, (uint)_E, (uint)_K], (uint)rows);
        KernelSupport.ComputeToIndirectAndComputeBarrier(_cmd);
        _gGemm!.RecordIndirect(_cmd, l.UpExps!.Buf, _gPacked!, _gOffs!, _eh, _gArgs!, 0, ffe, _lat, rows, _E, upAct | mx | drop);
        KernelSupport.ComputeToComputeBarrier(_cmd);
        _gGemm.RecordIndirect(_cmd, l.DownExps!.Buf, _eh, _gOffs!, _gOut!, _gArgs!, MoeBuildTileListKernel.ArgsStrideBytes, _lat, ffe, rows, _E, mx | drop);
        KernelSupport.ComputeToComputeBarrier(_cmd);
        _gCombine!.Record(_cmd, [_gOut!.Handle, _gInv!.Handle, _eselW.Handle, _rlat.Handle], [(uint)(T * _lat), (uint)_lat, (uint)_K, combineMut],
            (uint)(((long)T * _lat + 255) / 256));
        FlushPending();
        GroupedChunksLastForward++;
    }

    private void FlushPending()
    {
        KernelSupport.ComputeToComputeBarrier(_cmd);
        _pendingW.Clear(); _pendingR.Clear();
    }

    private void DisposeGrouped()
    {
        _gOffsets?.Dispose(); _gTiles?.Dispose(); _gGemm?.Dispose(); _gGather?.Dispose(); _gCombine?.Dispose();
        _gOffsets = null; _gTiles = null; _gGemm = null; _gGather = null; _gCombine = null;   // scratch buffers are in _owned
    }
}
