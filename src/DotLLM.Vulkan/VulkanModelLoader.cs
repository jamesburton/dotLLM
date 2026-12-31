using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Models.Gguf;

namespace DotLLM.Vulkan;

/// <summary>
/// Per-architecture dispatch point for creating a Vulkan <see cref="IModel"/> from an
/// already-opened GGUF file — the Vulkan mirror of <c>ModelLoader.CreateCpuModelFromGguf</c>
/// and <c>CudaModelLoader.CreateFromGguf</c>.
/// </summary>
/// <remarks>
/// Exists so every Vulkan entry point (<c>bench</c>, <c>perplexity</c>, …) resolves hybrid
/// architectures identically. The plain <see cref="VulkanTransformerModel"/> loader assumes
/// dense-attention tensor naming, so a Gated-DeltaNet layer — which has no
/// <c>attn_output.weight</c> — fails there with "blk.0.attn_output.weight not present"
/// (issue #259). Duplicating the switch per command is how that regression reappears.
/// </remarks>
public static class VulkanModelLoader
{
    private static readonly Lazy<VulkanDevice> SharedDeviceLazy = new(VulkanDevice.Create);

    /// <summary>
    /// Process-wide Vulkan device for long-lived hosts (<c>serve</c>, <c>run</c>). Created on first use and
    /// intentionally never disposed: the model does not own its device, and one device per process is
    /// what the serving paths want across model reloads. Short-lived commands that want deterministic
    /// teardown (<c>bench</c>) create and dispose their own.
    /// </summary>
    public static VulkanDevice SharedDevice => SharedDeviceLazy.Value;

    private static readonly Dictionary<int, VulkanDevice> IndexedDevices = new();
    private static readonly object IndexedLock = new();

    /// <summary>
    /// The process-wide device for physical device <paramref name="index"/> (<c>vkEnumeratePhysicalDevices</c> order, #1704): one
    /// <see cref="VulkanDevice"/> per index, created on first use and never disposed (same lifetime rule as <see cref="SharedDevice"/>).
    /// When the index is the one <see cref="SharedDevice"/> already is (or would be), that instance is returned, so <c>vulkan</c> and
    /// <c>vulkan:N</c> naming the same GPU never create two logical devices.
    /// </summary>
    /// <param name="index">Zero-based physical device index.</param>
    /// <exception cref="Interop.VulkanException">The index is out of range for this machine.</exception>
    public static VulkanDevice GetDevice(int index)
    {
        if (index < 0) throw new ArgumentOutOfRangeException(nameof(index));
        lock (IndexedLock)
        {
            if (IndexedDevices.TryGetValue(index, out var d)) return d;
            if (SharedDeviceLazy.IsValueCreated && SharedDeviceLazy.Value.PhysicalDeviceIndex == index)
                return IndexedDevices[index] = SharedDeviceLazy.Value;
            foreach (var info in VulkanDevice.EnumeratePhysicalDevices())
                if (info.IsDefault && info.Index == index)
                    return IndexedDevices[index] = SharedDevice;   // the default GPU: share with plain "vulkan"
            return IndexedDevices[index] = VulkanDevice.Create(index);   // throws a clear out-of-range error
        }
    }

    /// <summary>
    /// Resolves the SPIR-V blob directory: <c>spv/</c> beside the running assembly (the MSBuild
    /// content-copy layout), falling back to the in-repo <c>native/vulkan/spv</c> for <c>dotnet run</c>
    /// from the source tree.
    /// </summary>
    public static string ResolveSpvDir()
    {
        string[] candidates =
        {
            Path.Combine(AppContext.BaseDirectory, "spv"),
            Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "vulkan", "spv"),
        };
        foreach (string c in candidates)
        {
            string full = Path.GetFullPath(c);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.spv").Length > 0)
                return full;
        }
        throw new InvalidOperationException(
            "SPIR-V blobs not found (looked for spv/ beside the binary and native/vulkan/spv). " +
            "Build them with native/vulkan/build.ps1 (requires the Vulkan SDK).");
    }

    /// <summary>True when a <c>--device</c> string selects the Vulkan backend (<c>vulkan</c>).</summary>
    public static bool IsVulkanDeviceString(string? device) =>
        device is not null && device.StartsWith("vulkan", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// <see cref="CreateFromGguf"/> on the <see cref="SharedDevice"/> with the standard SPIR-V directory —
    /// the one call the serving entry points make.
    /// </summary>
    public static (IModel Model, Func<int, IKvCache> KvCacheFactory) CreateSharedFromGguf(
        GgufFile gguf, ModelConfig config, int nCpuMoeLayers = -1)
        => CreateFromGguf(SharedDevice, gguf, config, ResolveSpvDir(), nCpuMoeLayers);

    /// <summary>
    /// <see cref="CreateFromGguf"/> on physical device <paramref name="physicalIndex"/> (<see cref="GetDevice"/>), or on
    /// <see cref="SharedDevice"/> when null.
    /// </summary>
    public static (IModel Model, Func<int, IKvCache> KvCacheFactory) CreateOnDeviceFromGguf(
        GgufFile gguf, ModelConfig config, int? physicalIndex, int nCpuMoeLayers = -1, int? turboQuantBits = null, VulkanKvStorage? kvStorage = null)
        => CreateFromGguf(physicalIndex is int i ? GetDevice(i) : SharedDevice, gguf, config, ResolveSpvDir(), nCpuMoeLayers, turboQuantBits, kvStorage);

    /// <summary>
    /// Neutrino-2 on the Vulkan Inkling 2 host straight from its two containers (#2511), on physical device <paramref name="physicalIndex"/> (null = the
    /// <see cref="SharedDevice"/>). The model owns both containers. Same direct-load accounting and warnings as <see cref="CreateFromGguf"/>.
    /// </summary>
    public static (IModel Model, Func<int, IKvCache> KvCacheFactory) CreateNeutrino2OnDevice(
        ModelConfig config, DotLLM.Models.Neutrino2.Neutrino2Weights mac, DotLLM.Models.Neutrino2.Neutrino2Weights srv, int? physicalIndex)
    {
        var device = physicalIndex is int i ? GetDevice(i) : SharedDevice;
        VulkanWeightImportPolicy.BeginModelLoad();
        var model = VulkanInkling2TransformerModel.BuildNeutrino2FromContainers(device, config, ResolveSpvDir(), Inkling2VulkanOptions.FromEnvironment(), mac, srv);
        string dsWarn = VulkanWeightImportPolicy.EndModelLoad(device);
        if (dsWarn.Length > 0) Console.Error.WriteLine(dsWarn);
        string committed = VulkanWeightImportPolicy.CommittedRouteNotice();
        if (committed.Length > 0) Console.Error.WriteLine(committed);
        return (model, size => model.CreateKvCacheHandle(size));
    }

    /// <summary>Tensors the DirectStorage tier declined during the most recent model load (#2044); 0 when none or off Vulkan.</summary>
    public static int LastLoadDirectStorageDeclinedTensors => VulkanWeightImportPolicy.ModelDirectDeclinedTensors;

    /// <summary>Bytes copied through host memory during the most recent model load (#2044).</summary>
    public static long LastLoadHostStagedBytes => VulkanWeightImportPolicy.ModelHostStagedBytes;

    /// <summary>
    /// Creates the architecture-appropriate Vulkan model for <paramref name="gguf"/>.
    /// </summary>
    /// <param name="device">An initialized Vulkan device. Not owned; the caller disposes it.</param>
    /// <param name="gguf">An opened GGUF file. Must remain alive for the lifetime of the model.</param>
    /// <param name="config">Model configuration extracted from <paramref name="gguf"/>.</param>
    /// <param name="spvDir">Directory containing compiled SPIR-V blobs.</param>
    /// <param name="nCpuMoeLayers">
    /// MoE expert-bank layers to keep on the CPU (Qwen3MoeHybrid only). <c>-1</c> auto-selects.
    /// Ignored by architectures without a routed expert bank.
    /// </param>
    /// <param name="turboQuantBits">Bits per coordinate of a TurboQuant KV request (#2299); the qwen4exp host sizes its load plan with the codes + norms bytes. Null = no TurboQuant plan; ignored by other architectures.</param>
    /// <param name="kvStorage">The per-instance K/V format of a qwen4exp <c>--cache-type</c> request (F16 or Q8_0, #2309); the load plan charges its bytes and the model keeps it. Null = the process-wide default (<c>DOTLLM_VK_QWEN4EXP_KV</c>); ignored by other architectures.</param>
    /// <returns>
    /// The loaded model together with a factory for the KV-cache it expects. The factory is
    /// returned rather than left to the caller because each architecture needs its own concrete
    /// cache type and there is no common <c>CreateKvCache</c> interface.
    /// </returns>
    /// <exception cref="NotSupportedException">
    /// The architecture has no GGUF representation at all (Mamba-3), or is only wired on the single-device model
    /// (gpt-oss on the pipeline/hybrid models; #737).
    /// </exception>
    public static (IModel Model, Func<int, IKvCache> KvCacheFactory) CreateFromGguf(
        VulkanDevice device, GgufFile gguf, ModelConfig config, string spvDir,
        int nCpuMoeLayers = -1, int? turboQuantBits = null, VulkanKvStorage? kvStorage = null)
    {
        ArgumentNullException.ThrowIfNull(device);
        VulkanWeightImportPolicy.BeginModelLoad();
        var created = CreateFromGgufCore(device, gguf, config, spvDir, nCpuMoeLayers, turboQuantBits, kvStorage);
        // #1994: one DirectStorage-fallback warning per model load (bytes copied through host memory), whatever number of loaders/staging buffers ran.
        string dsWarn = VulkanWeightImportPolicy.EndModelLoad(device);
        if (dsWarn.Length > 0) Console.Error.WriteLine(dsWarn);
        string committed = VulkanWeightImportPolicy.CommittedRouteNotice();   // #2490: proves the Intel route ran; silent where heaps import (Strix)
        if (committed.Length > 0) Console.Error.WriteLine(committed);
        return created;
    }

    private static (IModel Model, Func<int, IKvCache> KvCacheFactory) CreateFromGgufCore(
        VulkanDevice device, GgufFile gguf, ModelConfig config, string spvDir, int nCpuMoeLayers, int? turboQuantBits = null, VulkanKvStorage? kvStorage = null)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(gguf);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(spvDir);

        // #1038: Vulkan NVFP4 runs on the Nemotron-H path only (packed matmul + X.scale). Every other
        // architecture would widen it and drop the scale, so refuse before any upload.
        // #1579: the generic VulkanTransformerModel (default arm below; Flint, MiMo-V2, dense llama-style) also applies NVFP4 scales; the shared
        // loader still refuses any scale it cannot apply.
        if (config.Architecture is (Architecture.Qwen3MoeHybrid or Architecture.Lfm2Moe or Architecture.Qwen3HybridDense
                                    or Architecture.Qwen4Exp or Architecture.Mamba3)
            || config.MlaConfig is not null || config.Gemma4DualFfn || config.PerLayerEmbedding is not null)
            Nvfp4Support.RejectAny(gguf.TensorsByName, "Vulkan");

        switch (config.Architecture)
        {
            case Architecture.Qwen3MoeHybrid:
            {
                var moe = VulkanQwen3MoeHybridTransformerModel.BuildFromGguf(
                    device, gguf, config, spvDir, nCpuMoeLayers);
                return (moe, size => moe.CreateKvCache(size));
            }

            case Architecture.Lfm2Moe:
            {
                // LFM2.5-24B-A2B (#1015): gated short-conv + GQA hybrid, dense-then-MoE FFN; Q4_0 weights are served as exact Q8_0.
                var lfm = VulkanLfm2MoeTransformerModel.BuildFromGguf(device, gguf, config, spvDir);
                return (lfm, size => lfm.CreateKvCache(size));
            }

            case Architecture.Lfm3:
            {
                // LFM3 (#1562): gated short-conv (L_cache 7) + sliding-window / global GQA tri-hybrid, dense FFN, sandwich norms.
                var lfm3 = VulkanLfm3TransformerModel.BuildFromGguf(device, gguf, config, spvDir);
                return (lfm3, size => lfm3.CreateKvCache(size));
            }

            case Architecture.NemotronH:
            case Architecture.NemotronHMoe:   // #402: routed layers are detected per layer by the router tensor
            {
                var nemotron = VulkanNemotronHTransformerModel.BuildFromGguf(
                    device, gguf, config, spvDir);
                return (nemotron, size => nemotron.CreateKvCache(size));
            }

            case Architecture.Qwen3HybridDense:
            {
                var dense = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(
                    device, gguf, config, spvDir);
                return (dense, size => dense.CreateKvCache(size));
            }

            // Explicit rejections. Without these these architectures fall into `default`,
            // where VulkanTransformerModel fails on dense-attention tensor naming — the
            // caller then sees "blk.0.attn_output.weight not present" (or a bare
            // "Hybrid SSM / Mamba architectures are not supported") instead of the actual
            // reason.
            case Architecture.Qwen4Exp:
            {
                // Qwen3.8-Flash-Next (#818 V1, #871): dense-attention QSA fallback, host n-gram branch. Per-sequence state
                // (CreateSequenceState) with the QSA K/V rows in an engine KV cache clamped to the dense-attention limit.
                // #2299: a TurboQuant request plans residency, KV capacity and the default context with the codes + norms bytes per token, not F16.
                var q4 = turboQuantBits is int tqBits
                    ? VulkanQwen4ExpTransformerModel.BuildFromGguf(device, gguf, config, spvDir, tqBits)
                    : VulkanQwen4ExpTransformerModel.BuildFromGguf(device, gguf, config, spvDir, kvStorage);   // #2309: a --cache-type request plans and fixes the instance format; null follows the process default
                return (q4, size => q4.CreateKvCache(size));
            }

            // MiMo-V2 (#955) falls through to `default`: the generic VulkanTransformerModel implements zero-padded-V attention, per-layer
            // KV heads / rope, sink attention and the IQ routed banks.

            // glm4moe (GLM-4.5-Air / REAP, #1600) falls through to `default`: the generic VulkanTransformerModel runs GQA + QKV bias, partial NeoX
            // RoPE, dense layer 0 and the sigmoid + exp_probs_b MoE with packed banks and an ungated packed shared expert.

            case Architecture.Ricursive:
                throw new NotSupportedException(RicursiveConfig.UnsupportedMessage("Vulkan"));

            case Architecture.Mellum:
                throw new NotSupportedException(ModelConfig.MellumUnsupportedMessage("Vulkan"));

            case Architecture.NemoChonk:
            {
                // Mistral 5 Nano (#2493, epic #2464 phase 2): hyper-connections, gated-delta-product SSM, MQA + lightning indexer, latent MoE with MXFP4
                // experts read in place. The model owns its sequence state (like the CPU host), so the engine KV cache is unused.
                Nvfp4Support.RejectAny(gguf.TensorsByName, "Vulkan");
                var nc = VulkanNemoChonkTransformerModel.BuildFromGguf(device, gguf, config, spvDir);
                return (nc, size => nc.CreateKvCacheHandle(size));
            }

            // muse-glimmer (#2410) falls through to `default`: the generic VulkanTransformerModel runs its gated attention, unscaled embedding norm,
            // 1e-8 post-norms, NoPE layers, compact sliding-window ring and the scale-then-cap head.

            case Architecture.Olala:
            {
                // OVHcloud Olala (#1983): Mamba-3 MIMO + differential TPA + latent MoE; BF16 activations, F32 recurrent state, weights read in place.
                // The model owns its sequence state (like the CPU model), so the engine KV cache is unused.
                var olala = VulkanOlalaTransformerModel.BuildFromGguf(device, gguf, config, spvDir);
                return (olala, size => olala.CreateKvCacheHandle(size));
            }

            case Architecture.Inkling2:
            {
                // Thinking Machines Inkling 2 (#2034): looped MoE, depth mixing, relative-position attention. BF16 activations, F16 (or q8_0) ring/linear KV,
                // NVFP4 / Q8_0 weights read in place. The model owns its sequence state (KV + conv state), so the engine KV cache is unused.
                var inkling = VulkanInkling2TransformerModel.BuildFromGguf(device, gguf, config, spvDir);
                return (inkling, size => inkling.CreateKvCacheHandle(size));
            }

            case Architecture.Mamba3:
                throw new NotSupportedException(
                    "Mamba-3 has no GGUF representation: no upstream 'mamba3' value for " +
                    "general.architecture and no GGUF tensor-naming convention, so GgufModelConfigExtractor " +
                    "cannot produce Architecture.Mamba3 in the first place. Mamba-3 is safetensors-first on " +
                    "every backend — load it via VulkanMamba3TransformerModel.LoadFromSafetensors.");

            // gpt-oss (#737) falls through to `default`: VulkanTransformerModel implements its attention
            // sinks, dense YaRN RoPE, OAI SwiGLU and MXFP4 experts. RejectUnsupportedArchitecture still
            // refuses it on the pipeline / hybrid / prebuilt-stage side doors.

            default:
            {
                var model = VulkanTransformerModel.LoadFromGguf(device, gguf, config, spvDir);
                // MLA (DeepSeek-V2/V3, GLM-4.7-Flash) layers read K_nope/V/K_pe from a per-layer
                // MlaVulkanKvCache. A plain GQA VulkanKvCache makes the forward fall back to its
                // cacheless branch (attention sees only the current step's rows): prefill is exact
                // but every decode step after it is garbage (#742 real-weights validation).
                if (model.Config.MlaConfig is not null)
                    return (model, size => model.CreateMlaKvCache(size));
                return (model, size => model.CreateKvCache(size));
            }
        }
    }
}
