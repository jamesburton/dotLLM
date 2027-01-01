using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Models;
using DotLLM.Models.Gguf;
using DotLLM.Models.SafeTensors;

namespace DotLLM.Cuda;

/// <summary>
/// Convenience helper for loading a model onto a GPU from a GGUF or HF
/// safetensors checkpoint.
/// </summary>
public static class CudaModelLoader
{
    /// <summary>
    /// Loads a transformer model from a GGUF file onto the specified GPU.
    /// </summary>
    /// <param name="path">Path to the GGUF model file.</param>
    /// <param name="deviceId">GPU device ordinal (0-based).</param>
    /// <param name="ptxDir">Directory containing compiled PTX files. Null for auto-detect.</param>
    /// <returns>The loaded model, GGUF file handle, and model configuration.</returns>
    public static (CudaTransformerModel Model, GgufFile Gguf, ModelConfig Config) LoadFromGguf(
        string path, int deviceId = 0, string? ptxDir = null)
    {
        var gguf = GgufFile.Open(path);
        try
        {
            // #1038: the plain CudaTransformerModel has no NVFP4 path (only Nemotron-H does, via CreateFromGguf). Refuse before any upload.
            Nvfp4Support.RejectAny(gguf.TensorsByName, "CUDA");
            QuantSupport.RejectAny(gguf.TensorsByName, QuantizationType.PTQ1_0, "CUDA", 1280); // no CUDA PTQ1_0 kernels yet
        }
        catch
        {
            gguf.Dispose();
            throw;
        }

        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var model = CudaTransformerModel.LoadFromGguf(gguf, config, deviceId, ptxDir);
        return (model, gguf, config);
    }

    /// <summary>
    /// Neutrino-2 on the CUDA Inkling 2 host straight from its two containers (#2510), on device <paramref name="deviceId"/>. The model owns both containers
    /// (on a failed load the caller keeps them).
    /// </summary>
    /// <param name="config">The config from the Mac container's embedded HF config.</param>
    /// <param name="mac">The Mac container.</param>
    /// <param name="srv">The server container.</param>
    /// <param name="deviceId">CUDA device ordinal.</param>
    /// <param name="ptxDir">PTX directory, or null to auto-detect.</param>
    /// <returns>The model and its KV-cache factory.</returns>
    public static (IModel Model, Func<int, IKvCache> KvCacheFactory) CreateNeutrino2(
        ModelConfig config, DotLLM.Models.Neutrino2.Neutrino2Weights mac, DotLLM.Models.Neutrino2.Neutrino2Weights srv, int deviceId = 0, string? ptxDir = null)
    {
        var model = Architectures.CudaInkling2TransformerModel.LoadNeutrino2(mac, srv, config, deviceId, ptxDir);
        return (model, size => model.CreateKvCacheHandle(size));
    }

    /// <summary>
    /// Creates the architecture-appropriate CUDA <see cref="IModel"/> for an already-opened
    /// GGUF file. This is THE per-architecture CUDA dispatch point — the mirror of
    /// <see cref="ModelLoader.CreateCpuModelFromGguf"/>, and CLI commands plus the server call
    /// it so hybrid architectures (Qwen3MoeHybrid / Qwen3HybridDense Gated-DeltaNet layers)
    /// route to their dedicated loaders instead of the plain
    /// <see cref="CudaTransformerModel"/>, whose tensor naming they do not follow (e.g. a GDN
    /// layer has no <c>attn_output.weight</c>, so the plain loader fails with
    /// "blk.0.attn_output.weight not present" — issue #259).
    /// </summary>
    /// <param name="gguf">An opened GGUF file. Must remain alive for the lifetime of the model.</param>
    /// <param name="config">Model configuration extracted from <paramref name="gguf"/>.</param>
    /// <param name="deviceId">GPU device ordinal (0-based).</param>
    /// <param name="ptxDir">Directory containing compiled PTX files. Null for auto-detect.
    /// Honoured only by the plain <see cref="CudaTransformerModel"/> path; the hybrid loaders
    /// auto-detect.</param>
    /// <param name="moeOffload">Routed-expert offload: the VRAM expert cache for <c>nemotron_h_moe</c> (issue #1070), CPU-expert
    /// layers (<c>--cpu-moe</c> / <c>--n-cpu-moe</c> / auto) for MoE models on the plain <see cref="CudaTransformerModel"/>
    /// (#1187); null = defaults plus the <c>DOTLLM_MOE_*</c> environment variables.</param>
    /// <returns>
    /// The loaded CUDA model together with a factory for the KV-cache it expects. The factory is
    /// returned rather than left to the caller because each architecture needs its own concrete
    /// cache type and there is no common <c>CreateKvCache</c> interface — capturing it here keeps
    /// the pairing in one place instead of forcing every call site to re-switch on the type.
    /// </returns>
    public static (IModel Model, Func<int, IKvCache> KvCacheFactory) CreateFromGguf(
        GgufFile gguf, ModelConfig config, int deviceId = 0, string? ptxDir = null, MoeOffloadOptions? moeOffload = null)
    {
        ArgumentNullException.ThrowIfNull(gguf);
        ArgumentNullException.ThrowIfNull(config);

        // #1038: CUDA NVFP4 runs on the Nemotron-H path only (dequant/GEMV kernels + X.scale). Every
        // other architecture would widen it and drop the scale, so refuse before any upload.
        // Inkling 2 (#2165) is the other NVFP4 host: its expert banks are read in place by the Inkling 2 kernels, with the per-expert X.scale applied.
        if (config.Architecture is not (Architecture.NemotronH or Architecture.NemotronHMoe or Architecture.Inkling2))
            Nvfp4Support.RejectAny(gguf.TensorsByName, "CUDA");
            QuantSupport.RejectAny(gguf.TensorsByName, QuantizationType.PTQ1_0, "CUDA", 1280); // no CUDA PTQ1_0 kernels yet

        switch (config.Architecture)
        {
            case Architecture.Qwen3HybridDense:
            {
                var dense = Architectures.CudaQwen3HybridDenseTransformerModel
                    .LoadFromGguf(gguf, config, deviceId);
                return (dense, size => dense.CreateKvCache(size));
            }

            case Architecture.Lfm2Moe:
            {
                var lfm = Architectures.CudaLfm2MoeTransformerModel.LoadFromGguf(gguf, config, deviceId, ptxDir);
                return (lfm, size => lfm.CreateKvCache(size));
            }

            case Architecture.Lfm3:
            {
                // #2169: dedicated host; runtime LoRA over the shared LFM3 site contract (Lfm3LoraSites, #2199), see CudaLfm3TransformerModel.Lora.cs.
                var lfm3 = Architectures.CudaLfm3TransformerModel.LoadFromGguf(gguf, config, deviceId, ptxDir);
                return (lfm3, size => lfm3.CreateKvCache(size));
            }

            case Architecture.Qwen3MoeHybrid:
            {
                // #2261: --cpu-moe / --n-cpu-moe / auto keep the routed experts of the leading layers on the CPU when they do not fit.
                var moe = Architectures.CudaQwen3MoeHybridTransformerModel
                    .LoadFromGguf(gguf, config, deviceId, ptxDir, MoeOffloadOptions.WithEnvironmentFallback(moeOffload));
                return (moe, size => moe.CreateKvCache(size));
            }

            // Recurrent-SSM hybrid architectures whose tensor naming the plain
            // CudaTransformerModel does not follow — same category of gap as
            // #259 (Qwen3HybridDense's GDN layers have no attn_output.weight).
            // Neither has a dedicated CUDA loader yet, so fail loudly and
            // specifically instead of either a confusing tensor-not-found
            // error deep in the generic loader, or worse, a silent
            // partial/wrong load on whichever tensors happen to coincide.
            case Architecture.Mamba3:
                throw new NotSupportedException(
                    "Mamba3 has no GGUF tensor-naming convention on ANY dotLLM backend (CPU, Vulkan, "
                    + "or CUDA) — see docs/SUPPORTED_MODELS.md's 'No upstream GGUF mapping' note. "
                    + "Load Mamba3 checkpoints via CudaModelLoader.LoadMamba3FromSafetensors (CUDA), "
                    + "ModelLoader.LoadFromSafetensors (CPU), or VulkanMamba3TransformerModel.LoadFromSafetensors "
                    + "(Vulkan) instead.");

            // DeepSeek-V3 / GLM-4.7-Flash routing (#742): sigmoid scores + selection bias + weight
            // scale. The CUDA MoE router is softmax-only; loading through `default` would silently
            // choose and weight the wrong experts.
            case Architecture.DeepSeekV2 or Architecture.DeepSeekV3 when config.Moe is { SigmoidGating: true }:
                throw new NotSupportedException(
                    "This model uses DeepSeek-V3-style sigmoid MoE routing with an expert-score "
                    + "correction bias (GLM-4.7-Flash, DeepSeek-V3/R1 family), which the CUDA backend "
                    + "does not implement: its router is softmax-only, so loading would silently choose "
                    + "and weight the wrong experts. Use the CPU backend. Tracked in issue #742.");

            case Architecture.Qwen4Exp:
            {
                // #2168: Qwen4Exp runs on the Qwen3.5 hybrid's building blocks (GDN / MoE / quantized GEMM) in "Q4 mode"; see
                // CudaQwen3MoeHybridTransformerModel.Qwen4Exp.cs. The MTP head has no CUDA path yet.
                // #2183: an Edge0 skeleton (experts in a strata pack, 145B) opens its siblings (pack, FP8 n-gram file) and runs through the Edge0 placement
                // (CudaQwen3MoeHybridTransformerModel.Edge0.cs): router and experts read in place on the host, D / U on the device.
                Architectures.CudaQwen3MoeHybridTransformerModel q4e;
                if (DotLLM.Models.Edge0.Edge0Model.IsSkeleton(gguf))
                {
                    var (pack, ple) = DotLLM.Models.Edge0.Edge0Model.OpenSiblings(gguf, config);
                    try
                    {
                        q4e = Architectures.CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(
                            gguf, config, Architectures.CudaQwen4ExpPrecisionSetting.FromEnvironment(), deviceId, ptxDir,
                            MoeOffloadOptions.WithEnvironmentFallback(moeOffload), pack, ple);   // on success the model owns both; both disposals are idempotent
                    }
                    catch { ple.Dispose(); pack.Dispose(); throw; }
                    return (q4e, size => q4e.CreateKvCache(size));
                }
                q4e = Architectures.CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(
                    gguf, config, Architectures.CudaQwen4ExpPrecisionSetting.FromEnvironment(), deviceId, ptxDir,
                    MoeOffloadOptions.WithEnvironmentFallback(moeOffload));   // #2184: --cpu-moe / --n-cpu-moe / auto when the experts do not fit
                return (q4e, size => q4e.CreateKvCache(size));
            }

            case Architecture.Glm4Moe:
                throw new NotSupportedException(ModelConfig.Glm4MoeUnsupportedMessage("CUDA"));

            case Architecture.Ricursive:
                throw new NotSupportedException(RicursiveConfig.UnsupportedMessage("CUDA"));

            case Architecture.NemoChonk:
                throw new NotSupportedException(NemoChonkConfig.UnsupportedMessage("CUDA"));

            case Architecture.Mellum:
                throw new NotSupportedException(ModelConfig.MellumUnsupportedMessage("CUDA"));

            // OVHcloud Olala (#1984): dedicated CUDA forward (Mamba-3 MIMO + differential TPA + latent MoE + geodesic residual).
            // The plain CudaTransformerModel still refuses it (RejectUnsupportedArchitecture): it would silently run a different model.
            case Architecture.Olala:
            {
                var olala = Architectures.CudaOlalaTransformerModel.LoadFromGguf(gguf, config, deviceId, ptxDir);
                return (olala, size => olala.CreateKvCache(size));
            }

            // Thinking Machines Inkling 2 (#2165): text prefill + decode with runtime LoRA. Image input and the DSpark drafter are refused by name (#2176, #2177).
            case Architecture.Inkling2:
            {
                var inkling2 = Architectures.CudaInkling2TransformerModel.LoadFromGguf(gguf, config, deviceId, ptxDir);
                return (inkling2, size => inkling2.CreateKvCacheHandle(size));
            }

            case Architecture.MiMoV2:
                throw new NotSupportedException(ModelConfig.MiMoV2UnsupportedMessage("CUDA"));

            // nemotron_h_moe (Nemotron 3.5 Bolt / Lightning, #403) runs on the same host: its MoE FFN layers keep every
            // expert resident in VRAM when the model fits, else stream them from a host store through a VRAM cache (#1070).
            case Architecture.NemotronH or Architecture.NemotronHMoe:
            {
                // --ctx-size (#1071) is the served context: the offload budget reserves KV for exactly that many tokens, so
                // the model's window is capped to it too, or a longer request would allocate KV past the budget (#1063 rule 1).
                int? ctx = (moeOffload ?? MoeOffloadOptions.WithEnvironmentFallback(null)).ContextTokens;
                if (config.Architecture == Architecture.NemotronHMoe && ctx is > 0 and int c && c < config.MaxSequenceLength)
                    config = config with { MaxSequenceLength = c };
                var nemotronH = Architectures.CudaNemotronHTransformerModel
                    .LoadFromGguf(gguf, config, deviceId, ptxDir, moeOffload);
                return (nemotronH, size => nemotronH.CreateKvCache(size));
            }

            // gpt-oss (llama.cpp LLM_ARCH_OPENAI_MOE) routes to the plain
            // CudaTransformerModel via `default` — it is Llama-shaped (GQA attention +
            // routed-MoE FFN, standard blk.N tensor naming), differing only in three
            // features that are now all implemented on CUDA rather than in model
            // structure, so it needs no dedicated model class. This mirrors the CPU
            // side, where ModelLoader.CreateCpuModelFromGguf's `_` arm sends GptOss to
            // the plain TransformerModel. The three deltas and where each landed:
            //   • Per-expert MoE bias + clamped `swiglu_oai` activation — issue #348
            //     (CudaMoeWeightsLoader.LoadLayerQuant uploads the biases,
            //     CudaMoeFfn.Forward runs LaunchSwiGLUOaiF32).
            //   • Alternating sliding-window/dense attention (window on even layers,
            //     dense on odd; SlidingWindowPattern=2) — issue #366
            //     (CudaSlidingWindowResolver, plumbed into every per-layer attention
            //     dispatch), plus that issue's dense-YaRN RoPE mscale fix, which
            //     gpt-oss's factor=32 scaling depends on.
            //   • Per-head attention sinks — issue #365 (attn_sinks.weight uploaded in
            //     CudaWeights as TransformerLayerWeights.AttnSinksDevice, consumed by
            //     the sink epilogue in the attention_f32 and attention_f16 kernels).
            // Composition of all three is gated by CudaGptOssParitySyntheticTests, which
            // runs a synthetic four-feature gpt-oss GGUF through both this dispatch and
            // the CPU oracle and compares last-token logits.

            default:
            {
                // MoE models honour --cpu-moe / --n-cpu-moe and auto-place experts that do not fit on the CPU (#1187).
                var model = CudaTransformerModel.LoadFromGguf(gguf, config, deviceId, ptxDir, moeOffload);
                return (model, size => model.CreateKvCache(size));
            }
        }
    }

    /// <summary>
    /// THE per-architecture dispatch for a <c>--gpu-layers N</c> request (#729): CPU, all-GPU, or a
    /// partial split, chosen by <see cref="GpuOffloadPlanner"/>. Architectures that cannot split
    /// (Nemotron-H, Qwen3MoeHybrid, Mamba-3) never reach <see cref="HybridTransformerModel"/>, which
    /// only understands dense Llama-style tensor naming; they are loaded all-on-GPU, or the call throws an actionable
    /// <see cref="InvalidOperationException"/> (never a silent CPU fallback), and <paramref name="warn"/> is told why.
    /// </summary>
    /// <param name="gguf">An opened GGUF file; must outlive the model.</param>
    /// <param name="config">Model configuration extracted from <paramref name="gguf"/>.</param>
    /// <param name="requestedGpuLayers">Requested GPU layer count (clamped to [0, NumLayers]).</param>
    /// <param name="deviceId">GPU device ordinal.</param>
    /// <param name="threading">CPU threading for the CPU layers (and the explicit CPU request).</param>
    /// <param name="warn">Receives user-facing warnings. May be <see langword="null"/>.</param>
    /// <param name="moeOffload">Routed-expert offload for <c>nemotron_h_moe</c> (issue #1070); null = defaults plus the
    /// <c>DOTLLM_MOE_*</c> environment variables.</param>
    /// <returns>The model and, for GPU-resident models, the KV-cache factory it needs
    /// (<see langword="null"/> for the CPU model).</returns>
    public static (IModel Model, Func<int, IKvCache>? KvCacheFactory) CreateForGpuLayers(
        GgufFile gguf, ModelConfig config, int requestedGpuLayers, int deviceId,
        ThreadingConfig threading, Action<string>? warn = null, MoeOffloadOptions? moeOffload = null)
        => CreateForGpuLayers(gguf, config, requestedGpuLayers, deviceId, threading, warn, moeOffload, igpuProbe: null, log: null);

    /// <summary>
    /// <inheritdoc cref="CreateForGpuLayers(GgufFile, ModelConfig, int, int, ThreadingConfig, Action{string}?, MoeOffloadOptions?)"/>
    /// <see cref="GpuOffloadPlanner.AutoGpuLayers"/> chooses the count with <see cref="CudaAutoSplit"/> (#1851).
    /// </summary>
    /// <param name="gguf">An opened GGUF file; must outlive the model.</param>
    /// <param name="config">Model configuration.</param>
    /// <param name="requestedGpuLayers">Requested GPU layer count, or <see cref="GpuOffloadPlanner.AutoGpuLayers"/>.</param>
    /// <param name="deviceId">GPU device ordinal.</param>
    /// <param name="threading">CPU threading.</param>
    /// <param name="warn">User-facing warnings.</param>
    /// <param name="moeOffload">Routed-expert offload; its <c>ContextTokens</c> (<c>--ctx-size</c>) is the context auto plans for.</param>
    /// <param name="igpuProbe">Finds an iGPU for the tail under auto; null for none.</param>
    /// <param name="log">Informational messages (the auto placement line).</param>
    /// <param name="prefillChunkTokens">The <c>--prefill-chunk-size</c> value (0 = the split default) auto plans its scratch for.</param>
    /// <param name="kv">The requested KV storage; auto plans a TurboQuant cache's real bytes (#1892). Null = F16.</param>
    /// <returns>The model and its KV-cache factory.</returns>
    public static (IModel Model, Func<int, IKvCache>? KvCacheFactory) CreateForGpuLayers(
        GgufFile gguf, ModelConfig config, int requestedGpuLayers, int deviceId,
        ThreadingConfig threading, Action<string>? warn, MoeOffloadOptions? moeOffload,
        Func<IgpuTier?>? igpuProbe, Action<string>? log, int prefillChunkTokens = 0, KvCacheConfig? kv = null)
    {
        ArgumentNullException.ThrowIfNull(gguf);
        ArgumentNullException.ThrowIfNull(config);

        if (GpuOffloadPlanner.IsAuto(requestedGpuLayers))
        {
            var (m, splitKv, _) = CudaAutoSplit.Load(gguf, config, deviceId, threading, moeOffload, igpuProbe, log ?? warn, prefillChunkTokens, kv);
            return (m, splitKv);
        }

        var plan = GpuOffloadPlanner.Plan(config.Architecture, requestedGpuLayers, config.NumLayers);
        if (plan.Warning is not null) warn?.Invoke(plan.Warning);

        switch (plan.Mode)
        {
            case GpuOffloadMode.Cpu:
                return (ModelLoader.CreateCpuModelFromGguf(gguf, config, threading), null);

            case GpuOffloadMode.FullGpu:
                return CreateFromGguf(gguf, config, deviceId, moeOffload: moeOffload);

            case GpuOffloadMode.Partial:
                Nvfp4Support.RejectAny(gguf.TensorsByName, "CUDA"); // #1038, as in CreateFromGguf
                QuantSupport.RejectAny(gguf.TensorsByName, QuantizationType.PTQ1_0, "CUDA", 1280);
                if (config.Architecture == Architecture.Qwen3HybridDense)
                {
                    // Issue #291: architecture-aware GPU-head/CPU-tail split (GDN layers have no attn_output).
                    var q = Architectures.HybridQwen3HybridDenseTransformerModel.LoadFromGguf(
                        gguf, config, plan.GpuLayers, deviceId, threading);
                    return (q, size => q.CreateKvCache(size));
                }
                else
                {
                    var h = HybridTransformerModel.LoadFromGguf(gguf, config, plan.GpuLayers, deviceId, threading);
                    return (h, size => h.CreateKvCache(size));
                }

            default: // FullGpuOrFail
                try
                {
                    return CreateFromGguf(gguf, config, deviceId, moeOffload: moeOffload);
                }
                catch (Exception ex)
                {
                    // Policy (#729/#733): never run on the CPU behind the user's back when they asked for a GPU.
                    long? total = null;
                    try { total = CudaDevice.GetDevice(deviceId).TotalMemoryBytes; } catch { /* no CUDA device */ }
                    throw new InvalidOperationException(
                        GpuOffloadPlanner.BuildUnsatisfiableMessage(config.Architecture, requestedGpuLayers, config.NumLayers,
                            gguf.DataSectionLength, total, gpuFreeBytes: null, ex.Message), ex);
                }
        }
    }

    /// <summary>
    /// Loads a transformer model from an HF safetensors checkpoint onto the
    /// specified GPU. Delegates to
    /// <see cref="ModelLoader.OpenSafetensorsAndConfig"/> for source+config
    /// resolution, then uploads through
    /// <c>CudaTransformerModel.LoadFromSafetensors</c>. Covers the same
    /// Transformer-family architectures as the CPU safetensors loader; Mamba3
    /// is not loadable via this method (its layer shape is not
    /// <see cref="CudaTransformerModel"/>-compatible) and throws
    /// <see cref="NotSupportedException"/> pointing at the dedicated
    /// <see cref="LoadMamba3FromSafetensors"/> entry point instead.
    /// </summary>
    /// <param name="path">A <c>*.safetensors</c> file, a
    /// <c>model.safetensors.index.json</c>, or a directory containing one.</param>
    /// <param name="deviceId">GPU device ordinal (0-based).</param>
    /// <param name="ptxDir">Directory containing compiled PTX files. Null for auto-detect.</param>
    public static (CudaTransformerModel Model, ISafetensorsTensorSource Source, ModelConfig Config)
        LoadFromSafetensors(string path, int deviceId = 0, string? ptxDir = null)
    {
        var (source, config) = ModelLoader.OpenSafetensorsAndConfig(path);
        try
        {
            if (config.Architecture == Architecture.Mamba3)
                throw new NotSupportedException(
                    "Mamba3 is not loadable via CudaModelLoader.LoadFromSafetensors — its layer "
                    + "shape (no attention, no standard FFN) is not CudaTransformerModel-compatible. "
                    + "Use CudaModelLoader.LoadMamba3FromSafetensors(path, deviceId, ptxDir) instead.");

            var i2sCache = ModelLoader.TryCreateBitNetI2SCache(path, config);
            var model = CudaTransformerModel.LoadFromSafetensors(source, config, deviceId, ptxDir, i2sCache);
            return (model, source, config);
        }
        catch
        {
            source.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Loads a Mamba-3 model from an HF safetensors checkpoint onto the specified GPU.
    /// This is the CUDA safetensors entry point for <see cref="Architecture.Mamba3"/> —
    /// a dedicated method rather than a branch inside <see cref="LoadFromSafetensors"/>
    /// because that method's return type is pinned to the concrete
    /// <see cref="CudaTransformerModel"/>, which <see cref="Architectures.CudaMamba3TransformerModel"/>
    /// is not (Mamba-3's layer shape — no attention, no standard FFN — is not
    /// <see cref="CudaTransformerModel"/>-compatible). Mirrors
    /// <see cref="ModelLoader.LoadFromSafetensors(string, ThreadingConfig?)"/> (CPU) and
    /// <c>VulkanMamba3TransformerModel.LoadFromSafetensors</c>'s dedicated-entry-point
    /// pattern.
    /// </summary>
    /// <param name="path">A <c>*.safetensors</c> file or a directory containing one, plus a sibling <c>config.json</c>.</param>
    /// <param name="deviceId">GPU device ordinal (0-based).</param>
    /// <param name="ptxDir">Directory containing compiled PTX files. Null for auto-detect.</param>
    public static (Architectures.CudaMamba3TransformerModel Model, ISafetensorsTensorSource Source, ModelConfig Config)
        LoadMamba3FromSafetensors(string path, int deviceId = 0, string? ptxDir = null)
    {
        var (source, config) = ModelLoader.OpenSafetensorsAndConfig(path);
        try
        {
            if (config.Architecture != Architecture.Mamba3)
                throw new ArgumentException(
                    $"CudaModelLoader.LoadMamba3FromSafetensors requires a Mamba3 checkpoint, "
                    + $"got Architecture.{config.Architecture}. Use CudaModelLoader.LoadFromSafetensors instead.",
                    nameof(path));

            var model = Architectures.CudaMamba3TransformerModel.LoadFromSafetensors(source, config, deviceId, ptxDir);
            return (model, source, config);
        }
        catch
        {
            source.Dispose();
            throw;
        }
    }
}
