using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.ChunkReuse.Backends;

/// <summary>
/// Model features that change how cached keys must be re-rotated but are not part of <see cref="ModelConfig"/>: a GGUF
/// <c>rope_freqs.weight</c> tensor (Llama-3.x per-pair frequency factors) and attention sinks (<c>blk.N.attn_sinks.weight</c>).
/// </summary>
/// <param name="HasRopeFreqFactors">The weights carry <c>rope_freqs.weight</c>.</param>
/// <param name="HasAttentionSinks">Some layer carries <c>attn_sinks.weight</c>.</param>
public readonly record struct ChunkModelFeatures(bool HasRopeFreqFactors, bool HasAttentionSinks)
{
    /// <summary>Reads the features from the tensor names of <paramref name="gguf"/>.</summary>
    /// <param name="gguf">The model file.</param>
    /// <returns>The features.</returns>
    public static ChunkModelFeatures FromGguf(GgufFile gguf)
    {
        ArgumentNullException.ThrowIfNull(gguf);
        bool factors = gguf.TensorsByName.ContainsKey("rope_freqs.weight");
        bool sinks = false;
        foreach (string name in gguf.TensorsByName.Keys)
        {
            if (name.EndsWith(".attn_sinks.weight", StringComparison.Ordinal))
            {
                sinks = true;
                break;
            }
        }
        return new ChunkModelFeatures(factors, sinks);
    }
}

/// <summary>
/// The Vulkan backend: rows move through <see cref="IPositionedHostKvCache"/> on a <see cref="VulkanKvCache"/> with F32 or F16
/// storage (one mode per backend, <see cref="Storage"/>), and keys are re-rotated on the device with <see cref="RopeShiftKvKernel"/>.
/// Only plain RoPE is accepted (<see cref="CheckModelSupported"/>); a model with YaRN, frequency factors, MLA or attention sinks is
/// refused at construction.
/// </summary>
/// <remarks>
/// <para>
/// <b>Storage modes.</b> <see cref="VulkanKvStorage.F32"/> (default) keeps rows exact. <see cref="VulkanKvStorage.F16"/> matches the
/// dense Vulkan KV default since #1597: <c>WriteRows</c> rounds F32 to binary16 (round-to-nearest-even, saturating at +-65504, never an
/// infinity) and <c>ReadRows</c> widens exactly, so a write-read round trip is idempotent (a second write of what was read changes
/// nothing). Entries stay host F32 arrays in both modes; an F16 backend's entries hold exact widenings of F16 values, and assembling an
/// F32-valued entry into an F16 cache rounds it once (the device key shift then rounds once more at its store). The mode is part of
/// <see cref="Tag"/> (<see cref="ChunkBackendTags.Vulkan"/> vs <see cref="ChunkBackendTags.VulkanF16"/>), hence of the fingerprint,
/// the store key and every entry, so an F16-encoded entry is never taken for an F32-exact one (the assembler refuses a tag mismatch).
/// </para>
/// The backend does not own <see cref="Device"/>. Caches it creates live on that device, so the model that runs on them must be
/// loaded on the same device (<c>VulkanTransformerModel.LoadFromGguf(device, gguf, config, spvDir)</c>).
/// </remarks>
public sealed class VulkanChunkBackend : IChunkBackend, IDisposable
{
    private readonly ModelConfig _config;
    private readonly VulkanKvStorage _storage;
    private readonly RopeShiftKvKernel _shift;
    private readonly VulkanDevice.SubmitContext _submit;
    private readonly RopeParameters _rope;
    private readonly RopeF32Kernel.Variant _variant;
    private bool _disposed;

    /// <summary>Creates the backend after checking that the model's keys can be re-rotated by a plain RoPE delta.</summary>
    /// <param name="device">The device caches are allocated on (not owned).</param>
    /// <param name="spvDir">Directory holding <c>rope_shift_kv_f32.spv</c>.</param>
    /// <param name="config">The model configuration.</param>
    /// <param name="features">Features read from the weights (<see cref="ChunkModelFeatures.FromGguf"/>).</param>
    /// <param name="storage">Element format of the caches this backend creates and accepts: <see cref="VulkanKvStorage.F32"/> (default,
    /// exact rows) or <see cref="VulkanKvStorage.F16"/> (the dense Vulkan KV default; rows rounded to binary16).</param>
    /// <exception cref="NotSupportedException">The model is not plain RoPE (see <see cref="CheckModelSupported"/>), or <paramref name="storage"/> is neither F32 nor F16.</exception>
    public VulkanChunkBackend(VulkanDevice device, string spvDir, ModelConfig config, ChunkModelFeatures features,
        VulkanKvStorage storage = VulkanKvStorage.F32)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentException.ThrowIfNullOrEmpty(spvDir);
        _ = TagFor(storage);
        RopeParameters rope = CheckModelSupported(config, features);
        _storage = storage;
        Device = device;
        _config = config;
        _rope = rope;
        _variant = ToVariant(rope.Type);
        _shift = RopeShiftKvKernel.Create(device, spvDir);
        try
        {
            _submit = device.CreateSubmitContext();
        }
        catch
        {
            _shift.Dispose();
            throw;
        }
    }

    /// <summary>The device caches are allocated on.</summary>
    public VulkanDevice Device { get; }

    /// <summary>The element format of the caches this backend creates and accepts.</summary>
    public VulkanKvStorage Storage => _storage;

    /// <inheritdoc/>
    public string Tag => TagFor(_storage);

    /// <summary>The backend tag of a storage mode: <see cref="ChunkBackendTags.Vulkan"/> (F32) or <see cref="ChunkBackendTags.VulkanF16"/> (F16).</summary>
    /// <param name="storage">The storage mode.</param>
    /// <returns>The tag.</returns>
    /// <exception cref="NotSupportedException">The storage is neither F32 nor F16.</exception>
    public static string TagFor(VulkanKvStorage storage) => storage switch
    {
        VulkanKvStorage.F32 => ChunkBackendTags.Vulkan,
        VulkanKvStorage.F16 => ChunkBackendTags.VulkanF16,
        _ => throw new NotSupportedException($"The Vulkan chunk backend supports F32 and F16 KV storage; {storage} is not supported."),
    };

    /// <inheritdoc/>
    public int ForwardDeviceId => 0;

    /// <summary>The model's checked plain-RoPE parameters; <see cref="ShiftKeys"/> rotates with exactly these and refuses others.</summary>
    public RopeParameters? Rope => _rope;

    /// <summary>
    /// Throws <see cref="NotSupportedException"/> naming the feature unless a plain RoPE delta rotation re-rotates the model's stored
    /// keys exactly: refuses everything <see cref="RopeParameters.FromConfig"/> refuses (YaRN, MLA, per-attention-type RoPE, scaled
    /// RoPE), Llama-3-style frequency factors and attention sinks (the per-query-position attention and the probe do not support sinks).
    /// </summary>
    /// <param name="config">The model configuration.</param>
    /// <param name="features">Features read from the weights.</param>
    /// <returns>The plain-RoPE parameters.</returns>
    public static RopeParameters CheckModelSupported(ModelConfig config, ChunkModelFeatures features)
    {
        ArgumentNullException.ThrowIfNull(config);
        RopeParameters rope = RopeParameters.FromConfig(config);
        if (features.HasRopeFreqFactors)
            throw new NotSupportedException(
                "RoPE frequency factors (GGUF rope_freqs.weight, Llama-3.x) are not supported by the Vulkan chunk backend: its device shift rotates with plain 1/theta^(2i/d) frequencies.");
        if (features.HasAttentionSinks)
            throw new NotSupportedException(
                "Attention sinks are not supported by the Vulkan chunk backend (the per-query-position attention and the relevance probe have no sink path).");
        return rope;
    }

    /// <summary>
    /// Throws <see cref="NotSupportedException"/> unless <paramref name="cache"/> has positioned row IO and stores exact F32 rows: a
    /// <see cref="VulkanKvCache"/> with F32 storage and no compact sliding windows. Same as
    /// <see cref="CheckCacheSupported(IKvCache, VulkanKvStorage)"/> with <see cref="VulkanKvStorage.F32"/>.
    /// </summary>
    /// <param name="cache">The destination.</param>
    public static void CheckCacheSupported(IKvCache cache) => CheckCacheSupported(cache, VulkanKvStorage.F32);

    /// <summary>
    /// Throws <see cref="NotSupportedException"/> unless <paramref name="cache"/> has positioned row IO, is a
    /// <see cref="VulkanKvCache"/> whose storage is exactly <paramref name="expected"/> (F32 or F16; a mismatch is refused, never
    /// converted) and has no compact sliding windows.
    /// </summary>
    /// <remarks>
    /// It cannot check that the cache lives on this backend's <see cref="Device"/>: <see cref="VulkanKvCache"/> exposes no device
    /// (requested from the Vulkan owner). A cache from another device is refused only by <c>CopyRowsFrom</c>, when it is reached; the
    /// assembler then rolls the destination back to its start length.
    /// </remarks>
    /// <param name="cache">The destination.</param>
    /// <param name="expected">The backend's configured storage mode.</param>
    public static void CheckCacheSupported(IKvCache cache, VulkanKvStorage expected)
    {
        ArgumentNullException.ThrowIfNull(cache);
        if (cache is not IPositionedHostKvCache)
            throw new NotSupportedException(
                $"The Vulkan chunk backend needs a cache with {nameof(IPositionedHostKvCache)} positioned row IO; {cache.GetType().Name} has none.");
        if (cache is not VulkanKvCache vk)
            throw new NotSupportedException($"The Vulkan chunk backend shifts keys on the device and needs a {nameof(VulkanKvCache)}; got {cache.GetType().Name}.");
        CheckStorage(vk.Storage, expected, vk.HasCompactWindows);
    }

    /// <summary>The storage rules of <see cref="CheckCacheSupported(IKvCache, VulkanKvStorage)"/>, on plain values (testable without a device).</summary>
    /// <param name="actual">The cache's storage.</param>
    /// <param name="expected">The backend's configured storage mode.</param>
    /// <param name="hasCompactWindows">Whether the cache uses compact sliding windows.</param>
    /// <exception cref="NotSupportedException">The mode is unsupported or differs, or the cache has compact windows.</exception>
    public static void CheckStorage(VulkanKvStorage actual, VulkanKvStorage expected, bool hasCompactWindows)
    {
        _ = TagFor(expected);
        if (actual is not (VulkanKvStorage.F32 or VulkanKvStorage.F16))
            throw new NotSupportedException($"The Vulkan chunk backend supports F32 and F16 KV caches; a {actual} cache is not supported.");
        if (actual != expected)
            throw new NotSupportedException(
                $"Storage mismatch: the Vulkan chunk backend is configured for {expected} rows ('{TagFor(expected)}') but the cache stores {actual}. "
                + "Create the cache with the backend (CreateCache) or construct the backend with the cache's storage; rows are never converted silently.");
        if (hasCompactWindows)
            throw new NotSupportedException("The Vulkan chunk backend addresses rows by absolute position; a compact sliding-window cache is not supported.");
    }

    /// <inheritdoc/>
    public IKvCache CreateCache(int maxSeqLen)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return new VulkanKvCache(Device, KvGeometry.FromConfig(_config, compactSlidingWindows: false), maxSeqLen, _storage);
    }

    /// <inheritdoc/>
    public void RequireCache(IKvCache cache) => CheckCacheSupported(cache, _storage);

    /// <inheritdoc/>
    public void WriteRows(IKvCache cache, int layer, int startPos, ReadOnlySpan<float> k, ReadOnlySpan<float> v)
    {
        VulkanKvCache c = Checked(cache);
        int n = CpuChunkBackend.RowCount(k, v, c.KvStrideOf(layer));
        c.WriteRows(layer, startPos, n, k, v);
    }

    /// <inheritdoc/>
    public void ReadRows(IKvCache cache, int layer, int startPos, int count, Span<float> k, Span<float> v)
        => Checked(cache).ReadRows(layer, startPos, count, k, v);

    /// <inheritdoc/>
    public void CopyRows(IKvCache source, int layer, int srcStart, IKvCache destination, int dstStart, int count)
        => Checked(destination).CopyRowsFrom(Checked(source), layer, srcStart, dstStart, count);

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// All RoPE layers are recorded into one command buffer and submitted once (each layer's K is its own buffer, so the dispatches do
    /// not touch each other's memory; earlier row writes completed on their own fence). One submit per layer cost ~330 ms for 36 layers
    /// together with the row IO; the one-submit shift costs ~0.8 ms per 512-row chunk.
    /// </para>
    /// <para>
    /// <b>Contract:</b> not re-entrant and not thread-safe. It records into the backend's own <see cref="VulkanDevice.SubmitContext"/>,
    /// whose <c>Begin()</c> clears the device-wide hazard tracker, so it must never be called while a model forward on the same device is
    /// being recorded (call it between completed forwards, as the assembler does). The range is validated even when
    /// <paramref name="delta"/> is 0 (nothing is dispatched then).
    /// </para>
    /// </remarks>
    public void ShiftKeys(IKvCache cache, int startPos, int count, int delta, RopeParameters rope)
    {
        VulkanKvCache c = Checked(cache);
        ObjectDisposedException.ThrowIf(_disposed, this);
        // One source of truth: the parameters checked at construction. A caller passing anything else is a bug, not a request.
        if (rope != _rope)
            throw new ArgumentException($"RoPE parameters {rope} differ from the model's checked {_rope}.", nameof(rope));
        int headDim = _config.HeadDim;
        // Record every layer, then submit once. A refused argument throws before the submit, so nothing is applied (no layer is left
        // shifted while another is not); the next Begin resets the abandoned recording.
        _submit.Begin();
        for (int l = 0; l < c.LayerCount; l++)
        {
            if (_config.IsNoRopeLayer(l)) continue;
            int stride = c.KvStrideOf(l);
            _shift.Record(_submit.CommandBuffer, c, l, startPos, count, delta, stride / headDim, headDim, _rope.RopeDim, _rope.Theta, _variant);
        }
        _submit.SubmitAndWait();
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _submit.Dispose();
        _shift.Dispose();
    }

    // Same mapping as VulkanTransformerModel's own Q/K RoPE (NeoX -> NeoX, otherwise Norm).
    private static RopeF32Kernel.Variant ToVariant(RoPEType type) => type switch
    {
        RoPEType.NeoX => RopeF32Kernel.Variant.NeoX,
        RoPEType.Norm => RopeF32Kernel.Variant.Norm,
        _ => throw new NotSupportedException($"RoPE pairing {type} is not supported by the Vulkan chunk backend."),
    };

    private VulkanKvCache Checked(IKvCache cache)
    {
        CheckCacheSupported(cache, _storage);
        return (VulkanKvCache)cache;
    }
}
