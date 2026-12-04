using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using LoraAdapter = DotLLM.Core.Lora.LoraAdapter;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Partial-offload split LoRA (#2143): the GPU head owns global layers [0, N), the CPU tail owns [N, L) with SLICE-LOCAL indices. The same adapter reaches each half
/// through a <see cref="LayerWindowLoraAdapter"/>. Host-only: the CPU tail is exercised directly (the device-side twin is the CUDA split parity suite).
/// </summary>
public sealed class Qwen3HybridDenseSplitLoraTests : IDisposable
{
    private const int Blocks = 4, Interval = 2, Split = 2;   // [GDN, Attn, GDN, Attn], tail owns layers 2 and 3
    private readonly string _scratch = Directory.CreateTempSubdirectory("dotllm-split-lora-").FullName;

    public void Dispose()
    {
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
    }

    private static int SeedOf(int seed, int globalLayer, string proj) => seed * 7919 + globalLayer * 131 + proj.GetHashCode(StringComparison.Ordinal) % 9973;

    /// <summary>An adapter over every site of global layers [first, first + count), stored at index (globalLayer - indexBase); factor values depend on the GLOBAL layer only.</summary>
    internal static unsafe LoraAdapter Build(ModelConfig full, int first, int count, int indexBase, int seed, int rank = 2, float alpha = 8f, float amp = 0.3f)
    {
        var kinds = full.HybridLayout!.LayerKind;
        var g = full.GdnConfig!.Value;
        int hidden = full.HiddenSize, inter = full.IntermediateSize;
        var adapter = new LoraAdapter("split", rank, alpha, ["q_proj"]);
        for (int l = first; l < first + count; l++)
        {
            void Add(string proj, int inDim, int outDim)
            {
                var rng = new Random(SeedOf(seed, l, proj));
                nint b = LoraAdapter.AllocAligned((long)inDim * rank);
                nint a = LoraAdapter.AllocAligned((long)rank * outDim);
                var bs = new Span<float>((void*)b, inDim * rank);
                var asp = new Span<float>((void*)a, rank * outDim);
                for (int i = 0; i < bs.Length; i++) bs[i] = (float)((rng.NextDouble() * 2 - 1) * amp);
                for (int i = 0; i < asp.Length; i++) asp[i] = (float)((rng.NextDouble() * 2 - 1) * amp);
                adapter.AddLayerWeights(l - indexBase, proj, new LoraLayerWeights(a, b, inDim, outDim));
            }
            if (kinds[l] == HybridLayerKind.GatedDeltaNet)
            {
                int vDim = g.NVHead * g.DState;
                Add("in_proj_qkv", hidden, (2 * g.NKHead + g.NVHead) * g.DState);
                Add("in_proj_z", hidden, vDim);
                Add("in_proj_a", hidden, g.NVHead);
                Add("in_proj_b", hidden, g.NVHead);
                Add("out_proj", vDim, hidden);
            }
            else
            {
                int qOut = full.NumAttentionHeads * full.GetLayerHeadDim(l);
                int kvOut = full.GetLayerKvHeads(l) * full.GetLayerHeadDim(l);
                Add("q_proj", hidden, 2 * qOut);
                Add("k_proj", hidden, kvOut);
                Add("v_proj", hidden, kvOut);
                Add("o_proj", qOut, hidden);
            }
            Add("gate_proj", hidden, inter);
            Add("up_proj", hidden, inter);
            Add("down_proj", inter, hidden);
        }
        return adapter;
    }

    private (GgufFile Gguf, ModelConfig Config) Open()
    {
        var gguf = GgufFile.Open(SyntheticQwen35HybridDenseMtpGguf.Write(Path.Combine(_scratch, "split.gguf"), withMtp: false, blockCount: Blocks, fullAttnInterval: Interval));
        return (gguf, GgufModelConfigExtractor.Extract(gguf.Metadata));
    }

    /// <summary>The window re-indexes, filters and shares the factors without owning them.</summary>
    [Fact]
    public void Window_ReindexesAndFilters_AndDoesNotOwnTheFactors()
    {
        var (gguf, cfg) = Open(); using var _ = gguf;
        using var full = Build(cfg, 0, Blocks, 0, seed: 3);
        var tail = new LayerWindowLoraAdapter(full, Split, Blocks - Split);
        var head = new LayerWindowLoraAdapter(full, 0, Split);

        Assert.Equal(full.GetLayerWeights(Split, "in_proj_qkv"), tail.GetLayerWeights(0, "in_proj_qkv"));
        Assert.Equal(full.GetLayerWeights(3, "o_proj"), tail.GetLayerWeights(1, "o_proj"));
        Assert.Null(tail.GetLayerWeights(Blocks - Split, "o_proj"));          // past the window
        Assert.Null(head.GetLayerWeights(Split, "o_proj"));                   // the head never sees a tail layer
        Assert.All(tail.EnumerateWeights()!, e => Assert.InRange(e.Layer, 0, Blocks - Split - 1));
        Assert.All(head.EnumerateWeights()!, e => Assert.InRange(e.Layer, 0, Split - 1));
        Assert.Equal(full.EnumerateWeights()!.Count, head.EnumerateWeights()!.Count + tail.EnumerateWeights()!.Count);   // every site goes to exactly one half
        tail.Dispose();
        Assert.NotNull(full.GetLayerWeights(Split, "in_proj_qkv"));           // disposing the view freed nothing
    }

    private static unsafe float[] TailLogits(Qwen3HybridDenseTransformerModel tail, ModelConfig cfg, ILoraAdapter? adapter)
    {
        int n = 4, hidden = cfg.HiddenSize;
        var rng = new Random(99);
        var h = new float[n * hidden];
        for (int i = 0; i < h.Length; i++) h[i] = (float)(rng.NextDouble() * 2 - 1);
        tail.ResetSequenceState();
        using ITensor t = tail.ForwardFromHiddenState(h, [0, 1, 2, 3], -1, null, null, adapter);
        var o = new float[t.Shape[0] * t.Shape[1]];
        new ReadOnlySpan<float>((void*)t.DataPointer, o.Length).CopyTo(o);
        return o;
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { float d = MathF.Abs(a[i] - b[i]); if (!float.IsFinite(d)) return float.PositiveInfinity; m = MathF.Max(m, d); }
        return m;
    }

    /// <summary>
    /// The CPU tail under the window of a GLOBAL adapter equals the tail under an adapter built directly with slice-local indices from the same factors; the adapter acts;
    /// and a mis-offset window (the mutant: first = 0, so the tail would read the head's factors) is detected.
    /// </summary>
    [Fact]
    public void Tail_UnderTheWindowOfAGlobalAdapter_EqualsTheSliceLocalReference_AndAMisOffsetWindowIsDetected()
    {
        var (gguf, cfg) = Open(); using var _ = gguf;
        using var tail = Qwen3HybridDenseTransformerModel.LoadTailFromGguf(gguf, cfg, Split, ThreadingConfig.SingleThreaded);
        using var global = Build(cfg, 0, Blocks, 0, seed: 3);
        using var local = Build(cfg, Split, Blocks - Split, Split, seed: 3);   // the tail's layers, stored slice-local

        float[] baseOut = TailLogits(tail, cfg, null);
        float[] viaWindow = TailLogits(tail, cfg, new LayerWindowLoraAdapter(global, Split, Blocks - Split));
        float[] viaLocal = TailLogits(tail, cfg, local);
        float[] misOffset = TailLogits(tail, cfg, new LayerWindowLoraAdapter(global, 0, Blocks - Split));   // mutant: head factors read as the tail's
        float[] again = TailLogits(tail, cfg, null);

        Assert.True(MaxDiff(baseOut, viaLocal) > 1e-3f, "the tail adapter must act");
        Assert.True(MaxDiff(viaWindow, viaLocal) < 1e-6f, "the window of a global adapter must reproduce the slice-local adapter");
        Assert.True(MaxDiff(misOffset, viaLocal) > 1e-3f, "a window at the wrong offset must be detected");
        Assert.True(MaxDiff(again, baseOut) < 1e-6f, "the adapter must not stick to the tail");
    }

    /// <summary>An adapter site that does not exist on the tail's layer kind is refused by the tail's validator before any compute.</summary>
    [Fact]
    public void Tail_RefusesAnAdapterSiteOfTheWrongLayerKind()
    {
        var (gguf, cfg) = Open(); using var _ = gguf;
        using var tail = Qwen3HybridDenseTransformerModel.LoadTailFromGguf(gguf, cfg, Split, ThreadingConfig.SingleThreaded);
        using var good = Build(cfg, 0, Blocks, 0, seed: 3);
        // global layer 2 is GDN: give it an attention-only site.
        using var bad = new LoraAdapter("bad", 1, 1f, ["q_proj"]);
        unsafe
        {
            nint b = LoraAdapter.AllocAligned(cfg.HiddenSize), a = LoraAdapter.AllocAligned(cfg.HiddenSize);
            bad.AddLayerWeights(Split, "k_proj", new LoraLayerWeights(a, b, cfg.HiddenSize, cfg.HiddenSize));
        }
        Assert.ThrowsAny<NotSupportedException>(() => tail.ValidateTailAdapter(new LayerWindowLoraAdapter(bad, Split, Blocks - Split)));
        tail.ValidateTailAdapter(new LayerWindowLoraAdapter(good, Split, Blocks - Split));   // control: the good one passes
    }

    private static unsafe LoraAdapter OneSite(int layer, bool dora = false)
    {
        var a = new LoraAdapter("one", 1, 1f, ["q_proj"]);
        nint f = LoraAdapter.AllocAligned(4), g = LoraAdapter.AllocAligned(4), m = dora ? LoraAdapter.AllocAligned(4) : 0;   // separate blocks: the adapter frees each handle once
        a.AddLayerWeights(layer, "q_proj", dora ? new LoraLayerWeights(f, g, 4, 4, MagnitudeHandle: m) : new LoraLayerWeights(f, g, 4, 4));
        return a;
    }

    /// <summary>
    /// A window silently FILTERS an entry of a layer the model does not have (it belongs to no window), so a split host that validates only the windows would drop it. The
    /// whole-model check refuses it; in-range layers and the self-conditioning sentinel pass. Found on the CUDA pipeline: an adapter with a layer-6 entry on a 4-layer model ran.
    /// </summary>
    [Fact]
    public void RequireWithinModel_RefusesAnEntryOfALayerTheModelDoesNotHave_WhichAWindowWouldSilentlyDrop()
    {
        using var past = OneSite(Blocks + 2);
        using var inRange = OneSite(Blocks - 1);
        Assert.Empty(new LayerWindowLoraAdapter(past, 0, Split).EnumerateWeights()!);          // the hazard: both windows see nothing of it
        Assert.Empty(new LayerWindowLoraAdapter(past, Split, Blocks - Split).EnumerateWeights()!);
        var ex = Assert.Throws<LoraNotSupportedException>(() => LayerWindowLoraAdapter.RequireWithinModel(past, Blocks));
        Assert.Contains("layer 6", ex.Message);
        LayerWindowLoraAdapter.RequireWithinModel(inRange, Blocks);
        using var sentinel = OneSite(LoraAdapter.SelfConditioningLayerIndex);
        LayerWindowLoraAdapter.RequireWithinModel(sentinel, Blocks);
    }

    /// <summary>A window must report the wrapped adapter's DoRA, or a per-host DoRA refusal that sees only the window would run it as plain LoRA.</summary>
    [Fact]
    public void LayerWindow_ForwardsHasDora()
    {
        using var dora = OneSite(0, dora: true);
        using var plain = OneSite(0);
        Assert.True(new LayerWindowLoraAdapter(dora, 0, Split).HasDora);
        Assert.False(new LayerWindowLoraAdapter(plain, 0, Split).HasDora);
        Assert.Throws<LoraNotSupportedException>(() => LoraDora.RequireNone(new LayerWindowLoraAdapter(dora, 0, Split), "window"));
    }
}
