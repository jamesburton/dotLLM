using DotLLM.Models.Gguf;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Embedding LoRA on DiffusionGemma with self-conditioning active (#2334). The self-conditioning soft-embed reads <c>embed_tokens.weight</c> directly. peft's <c>Embedding</c> LoRA wrapper
/// leaves that tensor untouched (<c>BaseTunerLayer.weight</c> returns <c>base_layer.weight</c>; only the module FORWARD adds the adapter), so the base-table read is the peft-exact one and the
/// old refusal of the embedding site on such models is lifted. Proof: an adapter whose delta is ZERO for every token the forward looks up but LARGE for every other token leaves the logits
/// bit-identical (an implementation that soft-embedded from the adapted table would move them), while the same adapter with the delta on the looked-up tokens moves them.
/// </summary>
public sealed unsafe class DiffusionGemmaModelSiteLoraTests : IDisposable
{
    private const int PromptLen = 3, CanvasLen = 4;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-dg-site-{Guid.NewGuid():N}");
    public DiffusionGemmaModelSiteLoraTests() => Directory.CreateDirectory(_scratch);
    public void Dispose() { try { Directory.Delete(_scratch, true); } catch (IOException) { } }

    private static LoraAdapter EmbeddingAdapter(int vocab, int hidden, int[] zeroTokens, float scale)
    {
        const int rank = 3;
        var rng = new Random(31);
        float[] b = new float[rank * vocab], a = new float[hidden * rank];
        for (int i = 0; i < b.Length; i++) b[i] = (float)((rng.NextDouble() * 2 - 1) * 0.5);
        for (int i = 0; i < a.Length; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * 0.5);
        foreach (int tok in zeroTokens) for (int k = 0; k < rank; k++) b[k * vocab + tok] = 0f;
        nint bh = LoraAdapter.AllocAligned(b.Length), ah = LoraAdapter.AllocAligned(a.Length);
        b.CopyTo(new Span<float>((void*)bh, b.Length)); a.CopyTo(new Span<float>((void*)ah, a.Length));
        var ad = new LoraAdapter("dg-emb", rank, rank * scale, ["embed_tokens"]);
        ad.AddLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite, new LoraLayerWeights(ah, bh, vocab, hidden, SiteRank: rank, SiteScale: scale));
        return ad;
    }

    private float[] Run(string path, ILoraAdapter? adapter, int[] tokens, float[] prevLogits)
    {
        var (model, gguf, _) = ModelLoader.LoadFromGguf(path, ThreadingConfig.SingleThreaded);
        using var _g = gguf; using var _m = model;
        model.SetDiffusionSelfCond(prevLogits, CanvasLen, scUse: 1f);
        using ITensor t = model.Forward(tokens, Enumerable.Range(0, tokens.Length).ToArray(), -1, null, adapter, AttentionMaskSpec.Hybrid(PromptLen));
        return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray();
    }

    [Fact]
    public void SelfConditioningSoftEmbed_ReadsTheBaseTable_AndTheLookupTokensGetTheDelta()
    {
        var cfg = SyntheticGemma4Gguf.Tiny with { BlockCount = 1 };
        string path = Path.Combine(_scratch, "dg.gguf");
        SyntheticGemma4Gguf.WriteDiffusionGemma(path, cfg, seed: 0xC0FFEEu);
        int[] tokens = Enumerable.Range(0, PromptLen + CanvasLen).Select(i => 3 + i).ToArray();
        var rng = new Random(1234);
        float[] prev = new float[CanvasLen * cfg.VocabSize];
        for (int i = 0; i < prev.Length; i++) prev[i] = (float)(rng.NextDouble() * 6.0 - 3.0);

        float[] baseline = Run(path, null, tokens, prev);
        using var onlyUnusedTokens = EmbeddingAdapter(cfg.VocabSize, cfg.HiddenSize, tokens, 2f);
        float[] viaUnused = Run(path, onlyUnusedTokens, tokens, prev);
        Assert.True(baseline.AsSpan().SequenceEqual(viaUnused),
            $"the self-conditioning soft-embed must read the BASE table: an adapter that is zero on every looked-up token changed the logits by {ModelSiteLoraKit.Worst(baseline, viaUnused):E2}");

        using var onUsedTokens = EmbeddingAdapter(cfg.VocabSize, cfg.HiddenSize, [], 2f);
        float[] viaUsed = Run(path, onUsedTokens, tokens, prev);
        Assert.True(ModelSiteLoraKit.Worst(baseline, viaUsed) > 1e-3f, "fixture: the lookup delta must move the logits (else the identity above is vacuous)");
    }
}
