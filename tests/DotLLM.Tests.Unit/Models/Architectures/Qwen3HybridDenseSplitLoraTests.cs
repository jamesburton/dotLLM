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
    // [GDN, Attn, GDN, Attn]. Split 2 keeps the tail in step with the layer pattern, so a tail that read the GLOBAL layer kinds from index 0 would pass there:
    // splits 1 and 3 put the tail out of step (item 6 of the #2152 review; that mutant passed every case at split 2 alone).
    private const int Blocks = 4, Interval = 2, Split = 2;
    private readonly string _scratch = Directory.CreateTempSubdirectory("dotllm-split-lora-").FullName;

    public void Dispose()
    {
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
    }

    // string.GetHashCode is randomised per process: the factors (and so a GPU run's BF16-tmp error) used to differ on every run, which no CPU run could reproduce
    // (#2152 delta review). FNV-1a over the name is stable.
    private static int SeedOf(int seed, int globalLayer, string proj) => seed * 7919 + globalLayer * 131 + (int)(StableHash(proj) % 9973);

    private static uint StableHash(string s)
    {
        uint h = 2166136261;
        foreach (char ch in s) { h ^= ch; h *= 16777619; }
        return h;
    }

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
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void Tail_UnderTheWindowOfAGlobalAdapter_EqualsTheSliceLocalReference_AndAMisOffsetWindowIsDetected(int split)
    {
        var (gguf, cfg) = Open(); using var _ = gguf;
        using var tail = Qwen3HybridDenseTransformerModel.LoadTailFromGguf(gguf, cfg, split, ThreadingConfig.SingleThreaded);
        using var global = Build(cfg, 0, Blocks, 0, seed: 3);
        using var local = Build(cfg, split, Blocks - split, split, seed: 3);   // the tail's layers, stored slice-local (shapes from the GLOBAL layer kinds)

        // First, before any forward: the correct window is admitted at every split. A tail whose layer kinds are out of step with its layers refuses it here with the typed
        // message (the assertion names it), where a forward would only fail later with whatever the mismatched layer block throws.
        Assert.Null(Record.Exception(() => tail.ValidateTailAdapter(new LayerWindowLoraAdapter(global, split, Blocks - split))));
        float[] baseOut = TailLogits(tail, cfg, null);
        float[] viaWindow = TailLogits(tail, cfg, new LayerWindowLoraAdapter(global, split, Blocks - split));
        float[] viaLocal = TailLogits(tail, cfg, local);
        float[] again = TailLogits(tail, cfg, null);

        Assert.True(MaxDiff(baseOut, viaLocal) > 1e-3f, "the tail adapter must act");
        Assert.True(MaxDiff(viaWindow, viaLocal) < 1e-6f, "the window of a global adapter must reproduce the slice-local adapter");
        Assert.True(MaxDiff(again, baseOut) < 1e-6f, "the adapter must not stick to the tail");

        // Mutant: a window at offset 0 reads the head's factors as the tail's. Where the head's layer kinds differ from the tail's (split 1, 3) the shapes do not
        // fit and the tail refuses it; where they agree (split 2) it runs and must differ.
        var misOffset = new LayerWindowLoraAdapter(global, 0, Blocks - split);
        if (split % Interval == 0)
            Assert.True(MaxDiff(TailLogits(tail, cfg, misOffset), viaLocal) > 1e-3f, "a window at the wrong offset must be detected");
        else
        {
            var ex = Assert.ThrowsAny<NotSupportedException>(() => tail.ValidateTailAdapter(misOffset));
            Assert.Contains("is not an adaptable site on layer", ex.Message);   // the typed refusal, not a null dereference of the missing layer block
        }
    }

    /// <summary>An adapter site that does not exist on the tail's layer kind is refused by the tail's validator before any compute.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void Tail_RefusesAnAdapterSiteOfTheWrongLayerKind(int split)
    {
        var (gguf, cfg) = Open(); using var _ = gguf;
        using var tail = Qwen3HybridDenseTransformerModel.LoadTailFromGguf(gguf, cfg, split, ThreadingConfig.SingleThreaded);
        using var good = Build(cfg, 0, Blocks, 0, seed: 3);
        // The tail's first layer gets a site of the OTHER kind (by its GLOBAL kind): an attention-only k_proj on a GDN layer, a GDN-only in_proj_z on an attention layer.
        bool gdn = cfg.HybridLayout!.LayerKind[split] == HybridLayerKind.GatedDeltaNet;
        string wrongSite = gdn ? "k_proj" : "in_proj_z";
        using var bad = new LoraAdapter("bad", 1, 1f, ["q_proj"]);
        unsafe
        {
            nint b = LoraAdapter.AllocAligned(cfg.HiddenSize), a = LoraAdapter.AllocAligned(cfg.HiddenSize);
            bad.AddLayerWeights(split, wrongSite, new LoraLayerWeights(a, b, cfg.HiddenSize, cfg.HiddenSize));
        }
        var ex = Assert.ThrowsAny<NotSupportedException>(() => tail.ValidateTailAdapter(new LayerWindowLoraAdapter(bad, split, Blocks - split)));
        Assert.Contains($"'{wrongSite}' is not an adaptable site on layer 0", ex.Message);
        tail.ValidateTailAdapter(new LayerWindowLoraAdapter(good, split, Blocks - split));   // control: the good one passes
    }

    /// <summary>Counts <see cref="ILoraAdapter.EnumerateWeights"/> calls (the walk that validation does and a step must not).</summary>
    private sealed class CountingAdapter(ILoraAdapter inner) : ILoraAdapter
    {
        public int Enumerations;
        public string Name => inner.Name;
        public int Rank => inner.Rank;
        public float Alpha => inner.Alpha;
        public IReadOnlyList<string> TargetModules => inner.TargetModules;
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any) => inner.GetLayerWeights(layerIndex, projName, region);
        public bool IsCompatible(ModelConfig baseConfig) => inner.IsCompatible(baseConfig);
        public IReadOnlyList<(int Layer, string Proj, LoraRegion Region, LoraLayerWeights Weights)>? EnumerateWeights() { Enumerations++; return inner.EnumerateWeights(); }
        public void Dispose() { }
    }

    /// <summary>
    /// The tail forward does not re-validate (the split host's admission is cached per adapter): steps of interleaved requests with different adapters never walk an
    /// adapter's sites (#2152 delta review; the tail's single-slot memo used to re-walk, and allocate, on every switch).
    /// </summary>
    [Fact]
    public void TailForward_UnderInterleavedAdapters_DoesNotReWalkTheAdapter()
    {
        var (gguf, cfg) = Open(); using var _ = gguf;
        using var tail = Qwen3HybridDenseTransformerModel.LoadTailFromGguf(gguf, cfg, Split, ThreadingConfig.SingleThreaded);
        using var a = Build(cfg, 0, Blocks, 0, seed: 3);
        using var b = Build(cfg, 0, Blocks, 0, seed: 5);
        var ca = new CountingAdapter(a);
        var cb = new CountingAdapter(b);
        var wa = new LayerWindowLoraAdapter(ca, Split, Blocks - Split);
        var wb = new LayerWindowLoraAdapter(cb, Split, Blocks - Split);
        tail.ValidateTailAdapter(wa);   // admission (the split host does this once per adapter)
        tail.ValidateTailAdapter(wb);
        int admittedA = ca.Enumerations, admittedB = cb.Enumerations;
        float[] la = TailLogits(tail, cfg, wa), lb = TailLogits(tail, cfg, wb);
        for (int i = 0; i < 3; i++) { TailLogits(tail, cfg, wa); TailLogits(tail, cfg, wb); }
        Assert.Equal(admittedA, ca.Enumerations);
        Assert.Equal(admittedB, cb.Enumerations);
        Assert.True(MaxDiff(la, lb) > 1e-3f, "the two adapters must act differently");   // control: both were applied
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
    /// whole-model check refuses it; in-range layers pass. Found on the CUDA pipeline: an adapter with a layer-6 entry on a 4-layer model ran. The diffusion
    /// self-conditioning entry belongs to no window either and has no site on a split host: refused by name (#2152 review item 8), not dropped.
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
        Assert.Empty(new LayerWindowLoraAdapter(sentinel, 0, Blocks).EnumerateWeights()!);   // the hazard: no window carries it
        var sc = Assert.Throws<LoraNotSupportedException>(() => LayerWindowLoraAdapter.RequireWithinModel(sentinel, Blocks));
        Assert.Contains("self-conditioning", sc.Message);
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

    /// <summary>Rounds, in place, every factor of <paramref name="adapter"/> on layers below <paramref name="layers"/> to F16 (what the CUDA head stages), leaving the rest F32.</summary>
    internal static unsafe void RoundHeadFactorsToF16(LoraAdapter adapter, int layers)
    {
        foreach (var (layer, _, _, w) in adapter.EnumerateWeights()!)
        {
            if (layer >= layers) continue;
            var b = new Span<float>((void*)w.BHandle, w.InputDim * adapter.Rank);
            var a = new Span<float>((void*)w.AHandle, w.OutputDim * adapter.Rank);
            for (int i = 0; i < b.Length; i++) b[i] = (float)(Half)b[i];
            for (int i = 0; i < a.Length; i++) a[i] = (float)(Half)a[i];
        }
    }

    /// <summary>
    /// CPU prediction of the GPU/CPU split's last-row logits under the parity test's adapter (seed 3, rank 2, alpha 8, amp 0.2): the head's layers (below
    /// <paramref name="split"/>) apply the delta with F16 factors and the stage-1 tmp rounded to BF16 (<paramref name="bf16Tmp"/>, the CUDA default since #2110) or kept
    /// F32; the tail's layers apply the plain CPU delta. Everything else is the CPU forward, so the prediction isolates the LoRA storage formats.
    /// </summary>
    internal static unsafe float[] PredictSplitLogits(GgufFile gguf, ModelConfig cfg, int split, bool bf16Tmp, int[] tokens, int[] positions)
    {
        using var cpu = Qwen3HybridDenseTransformerModel.LoadFromGguf(gguf, cfg, ThreadingConfig.SingleThreaded);
        using var adapter = Build(cfg, 0, cfg.NumLayers, 0, seed: 3, rank: 2, alpha: 8f, amp: 0.2f);
        RoundHeadFactorsToF16(adapter, split);
        cpu.LoraTmpEmulation = bf16Tmp ? 2 : 1;   // sequential F32 stage-1 sum, then (2) RNE to BF16
        cpu.LoraTmpEmuLayerCount = split;
        using ITensor t = cpu.Forward(tokens, positions, -1, null, adapter);
        int vocab = cfg.VocabSize, rows = tokens.Length;
        return new ReadOnlySpan<float>((void*)t.DataPointer, rows * vocab).Slice((rows - 1) * vocab, vocab).ToArray();
    }

    /// <summary>
    /// Measurement for the CUDA split parity failure at 03ccba2d (#2152): how far the BF16 tmp on the head's layers alone moves the logits from the exact CPU oracle,
    /// reported as the GPU test reports it (the first column over <c>1.5e-3 + 5e-3 |cpu|</c>, and the max). The F32-tmp arm (F16 factors only) must stay inside that bar.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public unsafe void SplitPrediction_Bf16TmpOnTheHeadLayers_VersusTheExactOracle(int split)
    {
        var (gguf, cfg) = Open(); using var _ = gguf;
        int[] tokens = [3, 1, 4], positions = [0, 1, 2];
        float[] exact;
        using (var cpu = Qwen3HybridDenseTransformerModel.LoadFromGguf(gguf, cfg, ThreadingConfig.SingleThreaded))
        using (var adapter = Build(cfg, 0, cfg.NumLayers, 0, seed: 3, rank: 2, alpha: 8f, amp: 0.2f))
        using (ITensor t = cpu.Forward(tokens, positions, -1, null, adapter))
            exact = new ReadOnlySpan<float>((void*)t.DataPointer, 3 * cfg.VocabSize).Slice(2 * cfg.VocabSize, cfg.VocabSize).ToArray();
        float[] bf16 = PredictSplitLogits(gguf, cfg, split, bf16Tmp: true, tokens, positions);
        float[] f32 = PredictSplitLogits(gguf, cfg, split, bf16Tmp: false, tokens, positions);

        static (int Col, float Diff, float Bar, float Max) FirstOver(float[] cpu, float[] other)
        {
            int col = -1; float diff = 0, bar = 0, max = 0;
            for (int c = 0; c < cpu.Length; c++)
            {
                float d = MathF.Abs(cpu[c] - other[c]), b = 1.5e-3f + 5e-3f * MathF.Abs(cpu[c]);
                max = MathF.Max(max, d);
                if (col < 0 && d > b) { col = c; diff = d; bar = b; }
            }
            return (col, diff, bar, max);
        }
        var p16 = FirstOver(exact, bf16);
        var p32 = FirstOver(exact, f32);
        Console.WriteLine($"PREDICT split {split}: bf16 tmp first-over col {p16.Col} |diff| {p16.Diff:E3} > {p16.Bar:E3}, max {p16.Max:E3}; f32 tmp first-over col {p32.Col}, max {p32.Max:E3}");
        Assert.Equal(-1, p32.Col);   // F16 factors with an F32 tmp stay inside the GPU test's bar
    }}
