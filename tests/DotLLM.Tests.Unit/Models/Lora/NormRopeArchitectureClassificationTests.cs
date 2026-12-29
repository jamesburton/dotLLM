using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Models.Gguf;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Every architecture that the GGUF loader gives NORM (interleaved) RoPE by default must be classified, with a reason, as either permuted by llama.cpp's
/// converter (a PEFT adapter's q/k rows must be permuted to match, #2200) or verified not permuted. A new architecture added to <see cref="Architecture"/>
/// that falls into NORM fails this test until someone decides, so the PEFT row order can never be silently wrong for it.
/// </summary>
public sealed class NormRopeArchitectureClassificationTests
{
    private enum QkLayout { Permuted, NotPermuted }

    /// <summary>The decision and its evidence (llama.cpp master 2026-12-03 <c>conversion/</c> unless stated).</summary>
    private static readonly Dictionary<Architecture, (QkLayout Layout, string Why)> Classified = new()
    {
        [Architecture.Llama] = (QkLayout.Permuted, "llama.py LlamaModel.undo_permute = True (HF Llama / Mistral / Mixtral -> arch llama); llada.py LLaDAModel same permute"),
        [Architecture.Mistral] = (QkLayout.Permuted, "mistral3.py Ministral3Model(LlamaModel) inherits undo_permute; consolidated MistralModel is stored interleaved already"),
        [Architecture.Mixtral] = (QkLayout.Permuted, "legacy arch string mixtral; MixtralForCausalLM converts through LlamaModel"),
        [Architecture.Granite] = (QkLayout.Permuted, "granite.py GraniteModel(LlamaModel) inherits undo_permute = True"),
        [Architecture.GraniteMoe] = (QkLayout.Permuted, "granite.py GraniteMoeModel(GraniteModel) inherits undo_permute = True"),
        [Architecture.MuseGlimmer] = (QkLayout.Permuted, "muse_glimmer.py MuseGlimmerModel._unpermute_for_rope inverts transformers' _permute_for_rope on q_proj / k_proj (HF rotate_half layout -> ggml NORM), llama.cpp 79513e8fb"),
        [Architecture.SmolLM3] = (QkLayout.Permuted, "llama.py SmolLM3Model(LlamaModel) inherits undo_permute = True"),
#pragma warning disable CS0618
        [Architecture.DeepSeek] = (QkLayout.NotPermuted, "legacy placeholder, never loaded by dotLLM (its converter DeepseekModel would permute: classify again before enabling it)"),
#pragma warning restore CS0618
        [Architecture.DeepSeekV2] = (QkLayout.NotPermuted, "MLA; HF DeepSeek stores the rope dims interleaved, DeepseekV2Model does not permute"),
        [Architecture.DeepSeekV3] = (QkLayout.NotPermuted, "MLA; as DeepSeekV2"),
        [Architecture.NemotronH] = (QkLayout.NotPermuted, "no RoPE (#372)"),
        [Architecture.NemotronHMoe] = (QkLayout.NotPermuted, "no RoPE"),
        [Architecture.Mamba3] = (QkLayout.NotPermuted, "no attention q/k RoPE"),
        [Architecture.Gemma4] = (QkLayout.NotPermuted, "BuildGemma4Config sets NeoX; gemma converter does not permute"),
        [Architecture.DiffusionGemma] = (QkLayout.NotPermuted, "Gemma 4 tower, NeoX"),
        [Architecture.Gemma4Assistant] = (QkLayout.NotPermuted, "Gemma 4 drafter, NeoX"),
        [Architecture.Gemma3n] = (QkLayout.NotPermuted, "own config extractor; gemma converter does not permute (NEOX in llama.cpp)"),
        [Architecture.Bert] = (QkLayout.NotPermuted, "encoder, absolute positions / NeoX (GgufModelConfigExtractor.Bert)"),
        [Architecture.NomicBert] = (QkLayout.NotPermuted, "encoder, NeoX (GgufModelConfigExtractor.Bert)"),
        [Architecture.NomicBertMoe] = (QkLayout.NotPermuted, "encoder, NeoX"),
        [Architecture.MiMoV2] = (QkLayout.NotPermuted, "mimo.py MimoV2Model(TextModel), no permute; BuildMimo2Config sets NeoX"),
        [Architecture.Flint] = (QkLayout.NotPermuted, "flint.py FlintModel(Qwen2MoeModel), no permute; NeoX"),
        [Architecture.Ricursive] = (QkLayout.NotPermuted, "ricursive.py RicursiveModel(TextModel); GgufModelConfigExtractor.Ricursive sets NeoX"),
        [Architecture.Olala] = (QkLayout.NotPermuted, "no RoPE (docs/OLALA.md: rope_theta = 0)"),
        [Architecture.NemoChonk] = (QkLayout.NotPermuted, "no RoPE: llama.cpp nemochonk.cpp applies none (rope.freq_base is metadata only), #2466"),
        [Architecture.Inkling2] = (QkLayout.NotPermuted, "no RoPE (BuildInkling2Config refuses rope.dimension_count != 0)"),
    };

    [Fact]
    public void EveryNormRopeArchitecture_IsClassified_AndThePermutedSetMatchesTheLoader()
    {
        var unclassified = new List<Architecture>();
        foreach (var arch in Enum.GetValues<Architecture>())
        {
            bool norm = GgufModelConfigExtractor.DefaultGgufRopeType(arch) == RoPEType.Norm;
            if (norm && !Classified.ContainsKey(arch)) unclassified.Add(arch);
            bool permuted = Classified.TryGetValue(arch, out var c) && c.Layout == QkLayout.Permuted;
            Assert.True(permuted == LoraQkRowOrders.IsPermutingArchitecture(arch),
                $"{arch}: classified {(permuted ? "permuted" : "not permuted")} here but LoraQkRowOrders.IsPermutingArchitecture says {LoraQkRowOrders.IsPermutingArchitecture(arch)}.");
            if (permuted)
                Assert.True(norm, $"{arch} is classified permuted but the GGUF loader does not give it NORM RoPE.");
        }
        Assert.True(unclassified.Count == 0,
            "These architectures get NORM RoPE from the GGUF loader but are not classified for the PEFT q/k row order (#2200): "
            + string.Join(", ", unclassified) + ". Check whether llama.cpp's converter permutes their q/k rows and add them to Classified.");
    }
}
