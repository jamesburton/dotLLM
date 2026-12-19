using DotLLM.Core.Attention;
using System.Runtime.InteropServices;
using DotLLM.Core.Diagnostics;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures.DFlash;

namespace DotLLM.Models.Architectures;

/// <summary>
/// DFlash2 block drafting on the CPU generic trunk, for Muse Glimmer 1.5 (issue #2404 phase 3). The drafter takes the MTP slot exactly as on
/// <c>qwen35</c> (#1175), so <c>MtpSpeculativeDecoder</c> verifies its drafts and rolls the target KV back. The trunk is a dense
/// attention stack with no recurrent state, so a rollback is the KV truncation the decoder already does.
/// </summary>
/// <remarks>
/// The drafter conditions on the target's layer inputs at <c>dflash.target_layers</c> (llama.cpp <c>res-&gt;t_layer_inp</c>, taken after the Muse
/// embedding RMSNorm): layer input <c>k</c> is the <see cref="HookPoint.PostLayer"/> residual of layer <c>k - 1</c> (input 0 is
/// <see cref="HookPoint.PostEmbedding"/>), so the capture rides the hidden-state tap host rather than a second copy of the layer loop.
/// The block embedding is the raw <c>token_embd</c> row, as llama.cpp's <c>get_rows(tok_embd)</c> (no embedding norm, no scale); the head is the
/// target's lm-head without <c>logit_scale</c> / soft-cap (the drafter's own hparams carry neither).
/// </remarks>
public sealed unsafe partial class TransformerModel : IDFlashDraftAttachable, IDFlashTargetOps
{
    private DFlashDrafter? _dflash;
    private int[] _dflashSlotForLayerInput = [];   // [layer input 0..NumLayers] -> tap slot, -1 = not tapped
    private HiddenStateTapSubscription? _dflashTapSub;

    /// <summary>Test seam (#2404): apply the target's embedding RMSNorm to the drafter's block embedding (llama.cpp does not).</summary>
    internal static bool DFlashEmbedNorm { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_DFLASH_EMBED_NORM") == "1";

    /// <inheritdoc/>
    public bool HasDFlashDrafter => _dflash is not null;

    /// <inheritdoc/>
    public void AttachDFlashDrafter(string path)
    {
        if (_dflash is not null) throw new InvalidOperationException("A DFlash drafter is already attached.");
        if (Config.MuseGlimmer is null)
            throw new NotSupportedException(
                $"DFlash drafting on the generic CPU trunk is validated for muse-glimmer only (architecture {Config.Architecture}).");
        var drafter = DFlashDrafter.Open(path, Config.HiddenSize, Config.NumLayers, Config.VocabSize,
            new DFlashCpuBackend(_threadPool), _threadPool);
        int[] slots;
        try { slots = drafter.SlotForLayerInput(Config.NumLayers); }
        catch { drafter.Dispose(); throw; }
        _dflashSlotForLayerInput = slots;

        var points = new List<HookPoint>();
        var layers = new List<int>();
        if (slots[0] >= 0) points.Add(HookPoint.PostEmbedding);
        for (int input = 1; input <= Config.NumLayers; input++)
            if (slots[input] >= 0) layers.Add(input - 1);
        if (layers.Count > 0) points.Add(HookPoint.PostLayer);
        _dflashTapSub = new HiddenStateTapSubscription(layers.ToArray(), points.ToArray(), TapRows.All);
        _dflash = drafter;
    }

    /// <summary>
    /// A block drafter is tried first: its cost does not scale with the target's weight bytes (the size prior of <see cref="MtpAdaptiveGate"/> would start a 15 GiB
    /// file mapped from disk on plain decode because its scratch is small), and the in-request round controller drops it when it measures as a loss (#2430).
    /// </summary>
    public long MtpGatePriorBytes => _dflash is not null ? long.MaxValue : ComputeMemoryBytes;

    /// <inheritdoc/>
    public bool SupportsMtp => _dflash is not null;

    /// <summary>Draft tokens per round: the block's drafts, capped by <c>DOTLLM_DFLASH_DRAFT</c> when set.</summary>
    public int MtpPreferredDraftTokens => _dflash is null ? 0 : _dflash.DraftTokensPerRound;

    /// <inheritdoc/>
    public int MtpMaxDraftTokens => _dflash is null ? int.MaxValue : _dflash.DraftTokensPerRound;

    /// <inheritdoc/>
    public IMtpState? CreateMtpState() => _dflash is null ? null : new DFlashMtpState(_dflash);

    /// <inheritdoc/>
    public bool SupportsMtpArgMax => _dflash is not null;

    /// <inheritdoc/>
    public int ForwardMtpArgMax(IMtpState state, int tokenId, int position)
    {
        if (state is not DFlashMtpState dflash)
            throw new NotSupportedException($"{nameof(TransformerModel)} drafts only through an attached DFlash drafter.");
        return dflash.NextDraft(this, tokenId, position, dflash.Drafter.DraftTokensPerRound);
    }

    /// <inheritdoc/>
    public ITensor ForwardMtp(IMtpState state, int tokenId, int position)
    {
        if (state is not DFlashMtpState dflash)
            throw new NotSupportedException($"{nameof(TransformerModel)} drafts only through an attached DFlash drafter.");
        dflash.NextDraft(this, tokenId, position, dflash.Drafter.DraftTokensPerRound);
        var row = dflash.DraftLogits(position);
        var result = UnmanagedTensor.Allocate(new TensorShape(1, row.Length), DType.Float32, -1);
        row.CopyTo(new Span<float>((void*)result.DataPointer, row.Length));
        return result;
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
                           IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState)
        => ForwardDFlash(tokenIds, positions, deviceId, kvCache, adapter, mtpState, lastTokenLogitsOnly: false);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
                           IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState, bool lastTokenLogitsOnly)
        => ForwardDFlash(tokenIds, positions, deviceId, kvCache, adapter, mtpState, lastTokenLogitsOnly);

    private ITensor ForwardDFlash(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
                                  IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState, bool lastTokenLogitsOnly)
    {
        var state = _dflash is not null ? mtpState as DFlashMtpState : null;
        if (state is null)
            return ForwardWithAdapter(tokenIds, positions, deviceId, kvCache, adapter, lastTokenLogitsOnly);

        int seqLen = tokenIds.Length;
        int first = Math.Max(0, seqLen - state.RingCapacity);   // the ring holds no more rows than this
        state.EnsureTapRows(seqLen - first);
        ITensor result;
        using (RegisterTap(_dflashTapSub!, sample => CaptureDFlashSample(state, sample, first)))
            result = ForwardWithAdapter(tokenIds, positions, deviceId, kvCache, adapter, lastTokenLogitsOnly);
        try
        {
            state.InjectCaptured(positions.Slice(first));
            state.TrimTapRows();
        }
        catch
        {
            result.Dispose();
            throw;
        }
        return result;
    }

    private void CaptureDFlashSample(DFlashMtpState state, HiddenStateSample sample, int first)
    {
        if (sample.RowIndex < first) return;
        int input = sample.Point == HookPoint.PostEmbedding ? 0 : sample.LayerIndex + 1;
        int slot = _dflashSlotForLayerInput[input];
        if (slot < 0) return;
        state.CaptureTap(sample.RowIndex - first, slot, sample.Data.Span);
    }

    // ── IDFlashTargetOps ──

    /// <inheritdoc/>
    void IDFlashTargetOps.EmbedForDraft(ReadOnlySpan<int> tokens, nint dst) => EmbedRawRows(tokens, (float*)dst);

    /// <inheritdoc/>
    void IDFlashTargetOps.EmbedHost(ReadOnlySpan<int> tokens, float* dst) => EmbedRawRows(tokens, dst);

    private void EmbedRawRows(ReadOnlySpan<int> tokens, float* dst)
    {
        int h = Config.HiddenSize;
        for (int t = 0; t < tokens.Length; t++)
        {
            if ((uint)tokens[t] >= (uint)Config.VocabSize) throw new ArgumentOutOfRangeException(nameof(tokens));
            var row = new Span<float>(dst + (long)t * h, h);
            DequantEmbeddingRowRaw(tokens[t], row, h);
            if (DFlashEmbedNorm) DotLLM.Cpu.Kernels.RmsNorm.ExecuteUnit(row, Config.NormEpsilon, row);
        }
    }

    /// <inheritdoc/>
    bool IDFlashTargetOps.SupportsDraftVocabLimit => true;

    /// <inheritdoc/>
    void IDFlashTargetOps.ProjectForDraft(nint hiddenRows, int rows, float* logits)
        => Gemm(_weights.OutputWeight, _weights.OutputQuantType, (float*)hiddenRows, logits, _weights.OutputOutputDim, _weights.OutputInputDim, rows);

    /// <inheritdoc/>
    void IDFlashTargetOps.ProjectForDraftLimited(nint hiddenRows, int rows, float* logits, int limit)
        => Gemm(_weights.OutputWeight, _weights.OutputQuantType, (float*)hiddenRows, logits,
            Math.Clamp(limit, 1, _weights.OutputOutputDim), _weights.OutputInputDim, rows);
}
