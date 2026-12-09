using DotLLM.Core.Attention;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// The attention kernels for one narrow (non-F32) <see cref="VulkanKvStorage"/>, plus the writer that fills such a cache (issue #1102).
/// Every kernel here reads the narrow rows in place: decode (split-KV), prefill (coopmat flash, F32 flash, naive) and the per-token
/// fallback each load their K / V elements through <c>kv_load.glsl</c>, so nothing widens the history into an F32 scratch.
/// </summary>
/// <remarks>
/// Built on demand by a host that selects a narrow cache, with the same gates as its F32 set (the env opt-outs, the head_dim bounds):
/// a host never pays for pipelines it will not dispatch. The writer is mandatory (a cache that cannot be written is useless) and so is
/// the per-token kernel (the fallback every shape can reach).
/// </remarks>
internal sealed class VulkanNarrowKvAttentionKernels : IDisposable
{
    private bool _disposed;

    private VulkanNarrowKvAttentionKernels(
        VulkanKvStorage storage, AttentionF32Kernel attention, VulkanFlashAttentionF32Kernel? flash,
        VulkanFlashAttentionCoopmatKernel? coopmat, VulkanSplitKvAttentionKernel? splitKv, VulkanKvF16WriteKernel? writer,
        TurboQuantLayout? tq = null, TurboQuantEncodeF32Kernel? encode = null, TqRotateKernel? rotate = null)
    {
        Layout = tq; Encode = encode; Rotate = rotate;
        Storage = storage;
        Attention = attention;
        FlashAttention = flash;
        FlashAttentionCoopmat = coopmat;
        SplitKvAttention = splitKv;
        _writer = writer;
    }

    private readonly VulkanKvF16WriteKernel? _writer;

    /// <summary>The TurboQuant layout every kernel of a <see cref="VulkanKvStorage.Tq"/> set is specialised for (#2299); null for F16.</summary>
    public TurboQuantLayout? Layout { get; }

    /// <summary>TurboQuant sets: the encode kernel the cache records its updates with (the K / V rows are encoded from the F32 projections).</summary>
    public TurboQuantEncodeF32Kernel? Encode { get; }

    /// <summary>TurboQuant sets: the in-place query / output rotations around the attention dispatch.</summary>
    public TqRotateKernel? Rotate { get; }

    /// <summary>The KV element format every kernel here reads.</summary>
    public VulkanKvStorage Storage { get; }

    /// <summary>Per-token attention (always present; the fallback for any shape).</summary>
    public AttentionF32Kernel Attention { get; }

    /// <summary>Scalar flash prefill attention, or null when disabled or unable to dispatch the head_dim.</summary>
    public VulkanFlashAttentionF32Kernel? FlashAttention { get; }

    /// <summary>Cooperative-matrix flash prefill attention, or null when unavailable for the device / head_dim.</summary>
    public VulkanFlashAttentionCoopmatKernel? FlashAttentionCoopmat { get; }

    /// <summary>Split-KV decode attention, or null when disabled or the head_dim exceeds its bound.</summary>
    public VulkanSplitKvAttentionKernel? SplitKvAttention { get; }

    /// <summary>The F32-to-F16 row writer the cache records its updates with.</summary>
    public VulkanKvF16WriteKernel Writer => _writer ?? throw new InvalidOperationException($"A {Storage} set has no F16 row writer (a TurboQuant cache is written by the encode kernel).");

    /// <summary>
    /// Builds the set for <paramref name="storage"/> and a model whose heads are <paramref name="headDim"/> wide.
    /// </summary>
    /// <param name="device">The device.</param>
    /// <param name="spvDir">Directory holding the SPIR-V blobs.</param>
    /// <param name="headDim">The model's per-head dimension.</param>
    /// <param name="storage">The narrow storage: <see cref="VulkanKvStorage.F16"/> or <see cref="VulkanKvStorage.Tq"/>.</param>
    /// <param name="tq">The TurboQuant layout (required for <see cref="VulkanKvStorage.Tq"/>).</param>
    /// <returns>The kernel set.</returns>
    /// <exception cref="NotSupportedException">The storage is not narrow, or a mandatory SPIR-V blob is missing.</exception>
    public static VulkanNarrowKvAttentionKernels Create(VulkanDevice device, string spvDir, int headDim, VulkanKvStorage storage, TurboQuantLayout? tq = null)
    {
        if (storage == VulkanKvStorage.Tq) return CreateTq(device, spvDir, headDim, tq ?? throw new ArgumentException("A TurboQuant set needs its layout.", nameof(tq)));
        if (storage != VulkanKvStorage.F16)
            throw new NotSupportedException($"No narrow attention kernels exist for KV storage {storage}.");

        AttentionF32Kernel? attention = null;
        VulkanKvF16WriteKernel? writer = null;
        VulkanFlashAttentionF32Kernel? flash = null;
        VulkanFlashAttentionCoopmatKernel? coopmat = null;
        VulkanSplitKvAttentionKernel? splitKv = null;
        try
        {
            attention = AttentionF32Kernel.Create(device, spvDir, storage);
            writer = VulkanKvF16WriteKernel.Create(device, spvDir);
        }
        catch (FileNotFoundException e)
        {
            attention?.Dispose();
            throw new NotSupportedException($"F16 KV needs SPIR-V that this build lacks ({e.Message}).", e);
        }

        try
        {
            // Same gates as VulkanQwen3MoeHybridKernels.Create for the F32 set.
            if (!VulkanTransformerModel.IsFlashAttentionDisabled())
            {
                var wide = headDim <= VulkanFlashAttentionF32Kernel.MaxHeadDim
                    ? FlashAttentionWideVariant.None
                    : VulkanFlashAttentionF32Kernel.WideVariantFromEnvironment();
                flash = VulkanFlashAttentionF32Kernel.TryCreate(device, spvDir, wide, includeHd512: false, kvStorage: storage);
                if (flash is not null && headDim > flash.SupportedMaxHeadDim)
                {
                    flash.Dispose();
                    flash = null;
                }

                if (!VulkanTransformerModel.IsCoopmatAttentionDisabled() && headDim <= VulkanFlashAttentionCoopmatKernel.WideMaxHeadDim)
                {
                    coopmat = VulkanFlashAttentionCoopmatKernel.TryCreate(device, spvDir, storage);
                    if (coopmat is not null && headDim > coopmat.SupportedMaxHeadDim)
                    {
                        coopmat.Dispose();
                        coopmat = null;
                    }
                }
            }

            if (!VulkanTransformerModel.IsSplitDecodeDisabled() && headDim <= VulkanSplitKvAttentionKernel.MaxHeadDim)
                splitKv = VulkanSplitKvAttentionKernel.TryCreate(device, spvDir, storage);
        }
        catch
        {
            splitKv?.Dispose();
            coopmat?.Dispose();
            flash?.Dispose();
            writer.Dispose();
            attention.Dispose();
            throw;
        }

        return new VulkanNarrowKvAttentionKernels(storage, attention, flash, coopmat, splitKv, writer);
    }

    /// <summary>
    /// The TurboQuant set (#2299): the per-token, flash, coopmat and split-KV decode twins read the code words and norms in place in code space (the
    /// <c>_kvtq</c> shaders), the encode kernel writes the cache and the rotation kernels bracket the dispatch. A twin that does not exist for the head
    /// width or device is null and the per-token twin serves every shape (slower, never wrong); nothing here widens the history.
    /// </summary>
    private static VulkanNarrowKvAttentionKernels CreateTq(VulkanDevice device, string spvDir, int headDim, TurboQuantLayout tq)
    {
        TqKvTwin.Require(VulkanKvStorage.Tq, tq);
        if (tq.HeadDim != headDim) throw new ArgumentException($"TurboQuant layout head dim {tq.HeadDim} != model head dim {headDim}.", nameof(tq));
        AttentionF32Kernel? attention = null; TurboQuantEncodeF32Kernel? encode = null; TqRotateKernel? rotate = null;
        VulkanFlashAttentionF32Kernel? flash = null; VulkanFlashAttentionCoopmatKernel? coopmat = null; VulkanSplitKvAttentionKernel? splitKv = null;
        try
        {
            attention = AttentionF32Kernel.Create(device, spvDir, tq);
            encode = TurboQuantEncodeF32Kernel.Create(device, spvDir);
            rotate = TqRotateKernel.Create(device, spvDir);
            if (!VulkanTransformerModel.IsFlashAttentionDisabled())
            {
                flash = VulkanFlashAttentionF32Kernel.TryCreate(device, spvDir, tq);
                if (flash is not null && headDim > flash.SupportedMaxHeadDim) { flash.Dispose(); flash = null; }
                if (!VulkanTransformerModel.IsCoopmatAttentionDisabled())
                {
                    coopmat = VulkanFlashAttentionCoopmatKernel.TryCreate(device, spvDir, tq);
                    if (coopmat is not null && headDim > coopmat.SupportedMaxHeadDim) { coopmat.Dispose(); coopmat = null; }
                }
            }
            if (!VulkanTransformerModel.IsSplitDecodeDisabled() && headDim <= VulkanSplitKvAttentionKernel.MaxHeadDim)
                splitKv = VulkanSplitKvAttentionKernel.TryCreate(device, spvDir, tq);
        }
        catch (FileNotFoundException e)
        {
            splitKv?.Dispose(); coopmat?.Dispose(); flash?.Dispose(); rotate?.Dispose(); encode?.Dispose(); attention?.Dispose();
            throw new NotSupportedException($"TurboQuant KV needs SPIR-V that this build lacks ({e.Message}).", e);
        }
        catch
        {
            splitKv?.Dispose(); coopmat?.Dispose(); flash?.Dispose(); rotate?.Dispose(); encode?.Dispose(); attention?.Dispose();
            throw;
        }
        return new VulkanNarrowKvAttentionKernels(VulkanKvStorage.Tq, attention, flash, coopmat, splitKv, writer: null, tq, encode, rotate);
    }

    /// <summary>Drops every kernel's cached descriptor sets (a buffer they may name was freed or re-created).</summary>
    public void InvalidateAll()
    {
        Attention.InvalidateDescriptorCache();
        FlashAttention?.InvalidateDescriptorCache();
        FlashAttentionCoopmat?.InvalidateDescriptorCache();
        SplitKvAttention?.InvalidateDescriptorCache();
        _writer?.InvalidateDescriptorCache();
        Encode?.InvalidateDescriptorCache();
        Rotate?.InvalidateDescriptorCache();
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        SplitKvAttention?.Dispose();
        FlashAttentionCoopmat?.Dispose();
        FlashAttention?.Dispose();
        _writer?.Dispose();
        Rotate?.Dispose();
        Encode?.Dispose();
        Attention.Dispose();
    }
}
