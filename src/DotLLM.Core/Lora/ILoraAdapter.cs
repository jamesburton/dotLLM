using DotLLM.Core.Models;

namespace DotLLM.Core.Lora;

/// <summary>
/// A loaded LoRA adapter — a collection of low-rank A/B factor pairs keyed
/// by <c>(layerIndex, projName)</c>. Applied at inference time to compute
/// <c>y += alpha × (x · B) · A</c> in addition to the base <c>y = x · W</c>.
/// </summary>
/// <remarks>
/// <para>
/// Per the dotLLM design (see <c>docs/LORA.md</c>), adapters are NEVER
/// merged into base weights. The cost is a small per-layer overhead
/// (typically &lt;5% for r=16); the gain is instant adapter switching with
/// no copies and concurrent multi-adapter serving.
/// </para>
/// <para>
/// All adapter weight buffers live in CPU native memory aligned to 64 bytes
/// (per project conventions). GPU-side adapter staging is a follow-up
/// (Phase 4b) — when that lands, the same <see cref="ILoraAdapter"/> handle
/// will own both the CPU mirror and the device-side mirror.
/// </para>
/// </remarks>
public interface ILoraAdapter : IDisposable
{
    /// <summary>Adapter name (typically the directory name on disk).</summary>
    string Name { get; }

    /// <summary>
    /// LoRA rank — inner dimension of the A/B factorisation. When the adapter's sites have different ranks (PEFT <c>rank_pattern</c>, a GGUF adapter
    /// whose tensors differ in rank) this is the MAXIMUM site rank, so any scratch sized from it is large enough for every site; the rank a kernel
    /// must use for one site is <see cref="RankFor"/>.
    /// </summary>
    int Rank { get; }

    /// <summary>
    /// LoRA alpha — scaling numerator. The runtime applies
    /// <c>scale = Alpha / Rank</c> when accumulating the delta.
    /// </summary>
    float Alpha { get; }

    /// <summary>
    /// The rank of one site: <see cref="LoraLayerWeights.SiteRank"/> when the loader recorded one, else <see cref="Rank"/>. Every kernel rank and every factor
    /// byte count must come from here, never from <see cref="Rank"/> directly (#2172).
    /// </summary>
    int RankFor(in LoraLayerWeights w) => w.SiteRank > 0 ? w.SiteRank : Rank;

    /// <summary>
    /// The delta scale of one site: <see cref="LoraLayerWeights.SiteScale"/> when the loader recorded one (PEFT <c>alpha_pattern</c>, rsLoRA, a GGUF tensor whose
    /// rank differs from the file's), else <c>Alpha / Rank</c>. A blend-weight view (<see cref="ScaledLoraAdapter"/>) multiplies its weight in here, so a per-site
    /// scale is never read straight off the weights.
    /// </summary>
    float ScaleFor(in LoraLayerWeights w) => float.IsNaN(w.SiteScale) ? Alpha / Rank : w.SiteScale;

    /// <summary>
    /// Canonical projection names the adapter declares it targets
    /// (informational — the actual adapted projections live in
    /// the per-layer dictionary).
    /// </summary>
    IReadOnlyList<string> TargetModules { get; }

    /// <summary>
    /// Looks up the (A, B) factor pair for <paramref name="layerIndex"/> /
    /// <paramref name="projName"/> / <paramref name="region"/>. Returns
    /// <c>null</c> when this adapter does not adapt that projection at that
    /// layer/region.
    /// </summary>
    /// <param name="layerIndex">Zero-based transformer layer index.</param>
    /// <param name="projName">
    /// Canonical projection name: <c>q_proj</c>, <c>k_proj</c>,
    /// <c>v_proj</c>, <c>o_proj</c>, <c>gate_proj</c>, <c>up_proj</c>,
    /// <c>down_proj</c>.
    /// </param>
    /// <param name="region">
    /// Sequence region to look up (see <see cref="LoraRegion"/>). Adapters
    /// without a region-specific entry for <paramref name="region"/> fall
    /// back to their <see cref="LoraRegion.Any"/> entry — the single-region
    /// case (every AR model, and diffusion adapters trained without a
    /// separate encoder/decoder split) is unaffected by this parameter.
    /// </param>
    /// <returns>
    /// <see cref="LoraLayerWeights"/> when the adapter targets this site,
    /// otherwise <c>null</c>.
    /// </returns>
    LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any);

    /// <summary>
    /// Verifies the adapter's per-projection input/output dimensions are
    /// compatible with <paramref name="baseConfig"/>. Returns <c>true</c>
    /// when the adapter can be applied to a model built from that config.
    /// </summary>
    bool IsCompatible(ModelConfig baseConfig);

    /// <summary>
    /// Every stored (layer, projection, region) factor pair, whatever the projection is called (<c>q_proj</c>, an MoE expert's
    /// <c>mlp.experts.3.down_proj</c>, <c>kv_b_proj</c>, ...), or <c>null</c> when this adapter cannot enumerate its tensors. Used to
    /// hash an adapter's full content (chunk identity, #1915): an implementation that returns <c>null</c> gets no chunk reuse
    /// rather than a digest that could miss tensors.
    /// </summary>
    /// <returns>The entries, or null.</returns>
    IReadOnlyList<(int Layer, string Proj, LoraRegion Region, LoraLayerWeights Weights)>? EnumerateWeights() => null;

    /// <summary>
    /// Vision-tower / projector factor pair of <paramref name="site"/> (see <see cref="VisionLoraSites"/>) at block <paramref name="index"/> (0 for the
    /// patch embedding and projector sites), or null (issue #2170). Same <c>alpha / rank</c> scale as the text sites. The default adapts nothing.
    /// </summary>
    LoraLayerWeights? GetVisionWeights(int index, string site) => null;

    /// <summary>Every vision-tower / projector factor pair, never part of <see cref="EnumerateWeights"/> (issue #2170). The default is empty.</summary>
    IReadOnlyList<(int Index, string Site, LoraLayerWeights Weights)> EnumerateVisionWeights() => [];
    /// <summary>
    /// True when any site carries a DoRA magnitude vector (<see cref="LoraLayerWeights.MagnitudeHandle"/>). DoRA is not
    /// additive: only a host that declares <c>IModel.SupportsDoraLora</c> may apply such an adapter; every other host,
    /// uploader and composer refuses it by name (<see cref="LoraDora.RequireNone"/>).
    /// </summary>
    bool HasDora => false;
}

/// <summary>
/// Per-projection LoRA factor pair. Both buffers are row-major F32 in
/// 64-byte-aligned native memory owned by the parent <see cref="ILoraAdapter"/>.
/// Layout matches dotLLM's standard "weight as [output, input]" convention so
/// the existing CPU MatMul kernels consume them directly without transposes.
/// </summary>
/// <remarks>
/// <para>
/// Mapping to / from PEFT (<c>peft.tuners.lora.LoraLayer</c>): PEFT's
/// <c>lora_A.weight</c> has shape <c>[r, in_features]</c> — that is dotLLM's
/// <see cref="BHandle"/> buffer (the down-projection). PEFT's
/// <c>lora_B.weight</c> has shape <c>[out_features, r]</c> — that is dotLLM's
/// <see cref="AHandle"/> buffer (the up-projection). The PEFT loader swaps
/// roles when copying so the runtime kernel sees a uniform layout.
/// </para>
/// <para>
/// Math: <c>y += scale × (x · B) · A</c> where
/// <c>tmp[t, r] = sum_i x[t, i] · B[r, i]</c> and
/// <c>delta[t, o] = sum_r A[o, r] · tmp[t, r]</c>.
/// </para>
/// </remarks>
/// <param name="AHandle">
/// Up-projection pointer — row-major <c>[OutputDim, Rank]</c>.
/// </param>
/// <param name="BHandle">
/// Down-projection pointer — row-major <c>[Rank, InputDim]</c>.
/// </param>
/// <param name="InputDim">Input dimension of the projection (d_in).</param>
/// <param name="OutputDim">Output dimension of the projection (d_out).</param>
/// <param name="WeightDType">
/// Element dtype of the B (down-projection) buffer. F32 (default — backward
/// compatible), F16, BF16, or Q8_0 (Phase 4d.4). When the dtype is symmetric
/// (F32/F16/BF16) <see cref="AWeightDType"/> is left at its default and A is
/// implicitly the same dtype. When the dtype is Q8_0 (only valid for B), A
/// is implicitly F16 — see <see cref="LoraWeightDType.Q8_0"/> for why.
/// </param>
/// <param name="AWeightDType">
/// Optional explicit dtype for the A (up-projection) buffer. Defaults to
/// <see cref="LoraWeightDType.F32"/> meaning "use <see cref="WeightDType"/>
/// for both" — the legacy path. Set explicitly when storing A in a different
/// dtype than B (e.g. Q8_0 B + F16 A).
/// </param>
/// <param name="SiteRank">
/// This site's own rank (#2172), or 0 for "the adapter's rank". Set when the sites of one adapter differ in rank (PEFT <c>rank_pattern</c>; a GGUF adapter whose tensors differ).
/// The buffers are exactly <c>[SiteRank, InputDim]</c> and <c>[OutputDim, SiteRank]</c>, not padded to the adapter's maximum.
/// </param>
/// <param name="SiteScale">
/// This site's own scale (<c>alpha / r</c>, <c>alpha / sqrt(r)</c> under rsLoRA, or a PEFT <c>alpha_pattern</c> alpha over the site's rank), or NaN for "<c>Alpha / Rank</c>".
/// Read it through <see cref="ILoraAdapter.ScaleFor"/>, which applies a blend weight.
/// </param>
/// <param name="MagnitudeHandle">
/// DoRA (PEFT <c>use_dora=true</c>) learned magnitude vector <c>m</c>, <c>[OutputDim]</c> F32 in 64-byte-aligned native
/// memory owned by the adapter (0 for plain LoRA). Read ONCE, when the adapter first meets a model, to form the
/// per-output scale <c>g = m / ||W0 + s*B*A||</c>; no forward pass reads it. Load-time storage only
/// (<c>OutputDim * 4</c> bytes per site), so the "no FP32 on hot paths" rule does not apply.
/// </param>
/// <param name="ATransposedHandle">
/// Phase 4d.6 — optional cache of <see cref="AHandle"/> transposed to
/// <c>[rank, OutputDim]</c> row-major F32 layout. When non-zero the
/// stage-2 outer-product fast path
/// (<c>DotLLM.Cpu.Kernels.LoraStage2.ApplyF32_R16</c>) consumes it
/// directly; when zero the runtime either lazy-builds it (via
/// <see cref="ILoraAdapter"/> implementation hooks) or falls back to the
/// per-token GEMV stage-2 path. Loaders may leave this <c>0</c> — the
/// adapter is responsible for materialising it on first use. The buffer,
/// when present, is freed by the adapter at <see cref="IDisposable.Dispose"/>.
/// </param>
public readonly record struct LoraLayerWeights(
    nint AHandle,
    nint BHandle,
    int InputDim,
    int OutputDim,
    LoraWeightDType WeightDType = LoraWeightDType.F32,
    LoraWeightDType AWeightDType = LoraWeightDType.F32,
    nint ATransposedHandle = 0,
    nint MagnitudeHandle = 0,
    int SiteRank = 0,
    float SiteScale = float.NaN)
{
    /// <summary>
    /// True when this site carries a DoRA magnitude vector (<see cref="MagnitudeHandle"/>). A host that does not apply
    /// DoRA must refuse such an adapter, never run it as plain LoRA (see <see cref="LoraDora"/>).
    /// </summary>
    public bool HasMagnitude => MagnitudeHandle != 0;

    /// <summary>
    /// Effective A-buffer dtype. Encodes the "implicit symmetric" rule:
    /// when <see cref="AWeightDType"/> is F32 (the default) the actual
    /// A dtype is whatever <see cref="WeightDType"/> is — except for
    /// <see cref="LoraWeightDType.Q8_0"/> which is B-only and implies F16
    /// for A. Set <see cref="AWeightDType"/> explicitly to override.
    /// </summary>
    public LoraWeightDType ResolvedAWeightDType =>
        AWeightDType != LoraWeightDType.F32 ? AWeightDType
        : WeightDType == LoraWeightDType.Q8_0 ? LoraWeightDType.F16
        : WeightDType;
}

/// <summary>
/// LoRA adapter weight dtype. Most PEFT trainers ship F16; some ship BF16
/// or F32. dotLLM stores adapter buffers in their native dtype to halve
/// memory for typical adapters and avoids an unnecessary up-cast on load.
/// </summary>
/// <remarks>
/// <para>
/// Phase 4d.4 added <see cref="Q8_0"/> for the down-projection (B) buffer
/// only. The asymmetry is deliberate: B has shape <c>[rank, inputDim]</c>
/// where <c>inputDim</c> is the projection input (always a multiple of 32
/// for transformer linear layers), so each B row is a natural Q8_0 row.
/// A has shape <c>[outputDim, rank]</c> where the contracted axis is
/// <c>rank</c> (8–64 typical) — too short for a 32-element Q8_0 block, so
/// A stays F16 / BF16 / F32. This is the layout exercised by the
/// quantised-LoRA bench (see <c>docs/LORA.md</c>).
/// </para>
/// <para>
/// For a Q8_0 B buffer the storage layout is <c>(inputDim / 32)</c>
/// blocks per row, each block 34 bytes (2-byte F16 scale + 32 sbytes),
/// matching the on-disk GGUF Q8_0 layout. Quantisation happens once at
/// adapter load via the helper on <see cref="LoraAdapter"/>.
/// </para>
/// </remarks>
public enum LoraWeightDType : byte
{
    /// <summary>32-bit single-precision float (default).</summary>
    F32 = 0,
    /// <summary>16-bit IEEE half-precision float (PEFT default).</summary>
    F16 = 1,
    /// <summary>16-bit bfloat16 (top 16 bits of an F32).</summary>
    BF16 = 2,
    /// <summary>
    /// Q8_0 block-quantised storage — only valid for the B (down-projection)
    /// buffer, which has rows of length <c>inputDim</c> (multiple of 32).
    /// Each row is <c>(inputDim / 32)</c> blocks × 34 bytes = ~1.0625 B / element.
    /// </summary>
    Q8_0 = 3,
}
