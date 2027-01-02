namespace DotLLM.Tests.Unit.Fixtures;

/// <summary>Files allowed to mention model locations without the size cap, each with its reason (#2450).</summary>
internal static class CoverageAllowList
{
    internal static readonly Dictionary<string, string> Entries = new(StringComparer.Ordinal)
    {
        ["tests/DotLLM.Tests.Unit/ChunkReuse/StoreRegistryTests.cs"] = "JSON text literal naming a model path; no file is opened",
        ["tests/DotLLM.Tests.Unit/Cli/CliJsonTests.cs"] = "redirects DOTLLM_MODELS_DIR/HF_HUB_CACHE to a temp root holding fake stores; no real weights",
        ["tests/DotLLM.Tests.Unit/Cli/ModelVariantCliTests.cs"] = "redirects model-store env vars to a temp root; fake files only",
        ["tests/DotLLM.Tests.Unit/HuggingFace/ModelAdapterVariantsTests.cs"] = "redirects model-store env vars to a temp root; fake files only",
        ["tests/DotLLM.Tests.Unit/HuggingFace/ModelResolverTests.cs"] = "string literal paths fed to a pure resolver; no file is opened",
        ["tests/DotLLM.Tests.Unit/HuggingFace/ModelVariantsTests.cs"] = "redirects model-store env vars to a temp root; fake files only",
        ["tests/DotLLM.Tests.Unit/Server/ModelAliasActivationTests.cs"] = "redirects model-store env vars to a temp root; fake files only",
        ["tests/DotLLM.Tests.Unit/Server/ModelLoadSelectionTests.cs"] = "JSON/string literals; no file is opened",
        ["tests/DotLLM.Tests.Unit/Server/ModelManagementEndpointsTests.cs"] = "doc comment mention; endpoint tests use fake stores in a temp dir",
        ["tests/DotLLM.Tests.Unit/Server/ModelPullHubCacheTests.cs"] = "tests the HF cache path arithmetic in a temp root; fake blobs",
        ["tests/DotLLM.Tests.Unit/Server/ModelSwapReviewTests.cs"] = "redirects model-store env vars to a temp root; fake files only",
        ["tests/DotLLM.Tests.Unit/Server/ModelVariantEndpointsTests.cs"] = "redirects model-store env vars to a temp root; fake files only",
        ["tests/DotLLM.Tests.Unit/Server/OllamaApiEndpointTests.cs"] = "redirects model-store env vars to a temp root; fake files only",
        ["tests/DotLLM.Tests.Unit/Server/SchedulerModelBindingTests.cs"] = "redirects model-store env vars to a temp root; fake files only",
        ["tests/DotLLM.Tests.Unit/Server/Tuning/TuningKeyTests.cs"] = "builds a fake hub layout in a temp dir; env-name literals only",
        ["tests/DotLLM.Tests.Unit/Models/NemoChonk/NemoChonkTensorContractTests.cs"] = "reads only the GGUF header and tensor descriptors of the real grokked-it file (header-only open, no weight pages touched); other cases use tiny generated files",
        ["tests/DotLLM.Tests.Unit/Tokenizers/NemotronHAddBosTests.cs"] = "opens a vocab-only GGUF from the nemotron-h-vocab oracle dir (tokenizer metadata, no weights)",
        ["tests/DotLLM.Tests.Unit/Cpu/Kernels/Mxfp4CausalConsistencyDiagnosticTests.cs"] = "quant-ladder Llama-3.2-1B-pure-MXFP4 fixture, about 0.7 GB",
        ["tests/DotLLM.Tests.Unit/Models/Architectures/CloverBlockDiffusionOracleTests.cs"] = "opens clover-preview-tiny.gguf from the generated oracle dir (tiny model)",
        ["tests/DotLLM.Tests.Unit/Models/Architectures/CloverPreviewOracleTests.cs"] = "opens clover-preview-tiny.gguf from the generated oracle dir (tiny model)",
        ["tests/DotLLM.Tests.Unit/Models/Architectures/OlalaOracleTests.cs"] = "opens the tiny generated Olala oracle GGUF (TinyGguf), not the 7B model",
        ["tests/DotLLM.Tests.Unit/Models/Lora/PeftGdnRealOracleTests.cs"] = "generated peft oracle dir (small tensors and JSON), no model weights",
        ["tests/DotLLM.Tests.Unit/Models/Lora/PeftRopePermuteRealOracleTests.cs"] = "generated peft oracle dir (small tensors and JSON), no model weights",
        ["tests/DotLLM.Tests.Unit/Models/MiMoV2/MiMoV2QuantMixParityTests.cs"] = "generated mimo2-tiny-k256 oracle fixtures (tiny)",
        ["tests/DotLLM.Tests.Unit/Models/MiMoV2/MiMoV2TinyOracleParityTests.cs"] = "generated mimo2-tiny oracle fixtures (tiny)",
        ["tests/DotLLM.Tests.Unit/Vulkan/NemoChonkVulkanTests.cs"] = "generated nemochonk-tiny-parity / -parity-k2048 fixtures (tiny, ~190 MB random weights; generate_nemochonk_tiny.py)",
        ["tests/DotLLM.Tests.Unit/Vulkan/NemoChonkVulkanGroupedTests.cs"] = "generated nemochonk-tiny-parity-grouped fixture (tiny, ~190 MB random weights; generate_nemochonk_tiny.py NEMOCHONK_TINY_GROUPED=1)",
        ["tests/DotLLM.Tests.Unit/Vulkan/NemoChonkVulkanDenseGemmTests.cs"] = "generated nemochonk-tiny-parity-gq8 fixture (tiny, ~190 MB random weights; generate_nemochonk_tiny.py NEMOCHONK_TINY_DENSE_Q8=1)",
        ["tests/DotLLM.Tests.Unit/Vulkan/NemoChonkVulkanLoraTests.cs"] = "generated nemochonk-tiny-parity / -parity-gq8 fixtures (tiny, ~190 MB random weights; generate_nemochonk_tiny.py)",
        ["tests/DotLLM.Tests.Unit/Vulkan/NemoChonkVulkanQuantModelTests.cs"] = "generated nemochonk-tiny-kq mixed-K-quant GGUF plus its F32 twin (tiny, 13 MB and 87 MB random weights; generate_nemochonk_tiny_kq.py)",
        ["tests/DotLLM.Tests.Unit/Vulkan/NemoChonkVulkanSequenceTests.cs"] = "generated nemochonk-tiny-parity-gq8 / -parity-grouped fixtures (tiny, ~190 MB random weights; generate_nemochonk_tiny.py)",
        ["tests/DotLLM.Tests.Unit/Models/NemoChonk/NemoChonkTinyOracleTests.cs"] = "generated nemochonk-tiny oracle fixtures (tiny, ~160 MB random weights; generate_nemochonk_tiny.py)",
        ["tests/DotLLM.Tests.Unit/Models/Qwen4Exp/Qwen4Exp35BNoiseFloorTests.cs"] = "oracle dir literal only; the model comes from Qwen4Exp35BRealModelTests.FindGguf, which is capped",
        ["tests/DotLLM.Tests.Integration/Cuda/RealGgufQ3KCudaDequantParityTests.cs"] = "quant-ladder Llama-3.2-1B-pure-Q3_K fixture, about 0.7 GB",
        ["tests/DotLLM.Tests.Integration/Cuda/RealGgufQ3KCudaForwardParityTests.cs"] = "quant-ladder Llama-3.2-1B-pure-Q3_K fixture, about 0.7 GB",
        ["tests/DotLLM.Tests.Integration/CrossBackend/CrossBackendQuantGateTests.cs"] = "quant-ladder Llama-3.2-1B-pure fixtures (each under 1.5 GB); env var read goes through EnvPath",
        ["tests/DotLLM.Tests.Integration/Models/Lora/CudaLoraF16StagingParityTests.cs"] = "hard-coded SmolLM-135M Q8_0 (about 150 MB)",
        ["tests/DotLLM.Tests.Integration/Models/Lora/LoraStackCudaParityTests.cs"] = "hard-coded SmolLM-135M Q8_0 (about 150 MB)",
    };
}
