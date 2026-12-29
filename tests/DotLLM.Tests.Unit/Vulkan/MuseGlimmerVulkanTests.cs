using DotLLM.Core.Models;
using DotLLM.Engine.KvCache.Codecs;
using DotLLM.Core.Tensors;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Vulkan <c>muse-glimmer</c> (#2410) against the independent double-precision reference of <see cref="MuseGlimmerGgufTests"/> on the synthetic
/// 4-layer [S,S,S,G] window-4 file: gated attention, unscaled embedding norm, 1e-8 post-norms, NoPE global layer, scale-then-cap head, and the compact
/// sliding-window ring across compactions and an oversized chunk (the default ring is 2 * (4 - 1 + 64) + 255 = 389 rows, so a 450-token stream wraps it).
/// </summary>
[Trait("Category", "GPU")]
public sealed class MuseGlimmerVulkanTests : IDisposable
{
    private const double F32Tol = 2e-3, F16Tol = 3e-2, Separation = 5e-2;
    private readonly ITestOutputHelper _output;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), "dotllm-museglimmer-vk-" + Guid.NewGuid().ToString("N"));

    public MuseGlimmerVulkanTests(ITestOutputHelper output) { _output = output; Directory.CreateDirectory(_scratch); }
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { } }

    private static unsafe float[] Last(ITensor t)
    {
        int rows = t.Shape[0], v = t.Shape[1];
        var r = new float[v];
        new ReadOnlySpan<float>((float*)t.DataPointer + (long)(rows - 1) * v, v).CopyTo(r);
        return r;
    }

    private static double Max(float[] a, double[] b)
    {
        double m = 0;
        for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i]));
        return m;
    }

    private static double Max(double[] a, double[] b)
    {
        double m = 0;
        for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i]));
        return m;
    }

    private static string SpvDir()
    {
        string dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "spv"));
        if (!Directory.Exists(dir) || Directory.GetFiles(dir, "*.spv").Length == 0)
            dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "vulkan", "spv"));
        return dir;
    }

    private static void RequireVulkan()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
    }

    private (VulkanTransformerModel Model, GgufFile Gguf, ModelConfig Config) Load(bool tinySublayers = false)
    {
        string path = Path.Combine(_scratch, $"muse-{Guid.NewGuid():N}.gguf");
        if (tinySublayers) MuseGlimmerGgufTests.WriteTinySublayerGguf(path); else MuseGlimmerGgufTests.WriteSyntheticGguf(path);
        var gguf = GgufFile.Open(path);
        ModelConfig config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        Assert.NotNull(config.MuseGlimmer);
        return (VulkanTransformerModel.LoadFromGguf(gguf, config, SpvDir()), gguf, config);
    }

    private static readonly int[] Prompt = [1, 17, 5, 44, 9, 71, 30, 8, 55, 12, 63, 21];

    [SkippableFact]
    public void CachelessPrefill_MatchesReference_AndTheAblationsAreDistinguishable()
    {
        RequireVulkan();
        var (model, gguf, _) = Load();
        using (gguf) using (model)
        {
            double[] reference = MuseGlimmerGgufTests.ReferenceLastRowLogits(Prompt);
            double d;
            using (ITensor l = model.Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, kvCache: null))
                d = Max(Last(l), reference);
            _output.WriteLine($"cacheless Vulkan vs reference = {d:E3}");
            Assert.True(d < F16Tol, $"cacheless Vulkan vs reference = {d:E3}");

            // The reference arms that would also pass if the device ignored the semantic must be far from the device output.
            foreach (var (name, abl) in new (string, double[])[]
            {
                ("gate off", MuseGlimmerGgufTests.AblatedReferenceLastRowLogits(Prompt, gate: false)),
                ("rope on global", MuseGlimmerGgufTests.AblatedReferenceLastRowLogits(Prompt, ropeOnGlobal: true)),
                ("cap before scale", MuseGlimmerGgufTests.AblatedReferenceLastRowLogits(Prompt, softcapBeforeScale: true)),
                ("no embedding norm", MuseGlimmerGgufTests.AblatedReferenceLastRowLogits(Prompt, embeddingNorm: false)),
                ("window 5", MuseGlimmerGgufTests.AblatedReferenceLastRowLogits(Prompt, window: 5)),
            })
                Assert.True(Max(reference, abl) > Separation, $"the reference with '{name}' ablated is not distinguishable from the reference");
        }
    }

    /// <summary>With attn_output / ffn_down shrunk 1e-3x the post-norm input is tiny, so eps 1e-8 vs 1e-5 changes the output: the device must use 1e-8.</summary>
    [SkippableFact]
    public void PostNormEpsilon_Is1e8()
    {
        RequireVulkan();
        var (model, gguf, _) = Load(tinySublayers: true);
        using (gguf) using (model)
        {
            double[] good = MuseGlimmerGgufTests.TinySublayerReference(Prompt), wrong = MuseGlimmerGgufTests.TinySublayerReference(Prompt, postNormEps: 1e-5);
            Assert.True(Max(good, wrong) > Separation, "eps 1e-8 vs 1e-5 is not observable on this fixture");
            using ITensor l = model.Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, kvCache: null);
            double d = Max(Last(l), good);
            _output.WriteLine($"tiny-sublayer Vulkan vs reference(1e-8) = {d:E3}");
            Assert.True(d < F16Tol, $"tiny-sublayer Vulkan vs reference = {d:E3}");
        }
    }

    /// <summary>
    /// A 450-token stream through a compact ring (F32 and F16 storage) against the reference and against the full-length cache of the same storage:
    /// 8-token prefill then single-token decodes (compactions on the device), and one 150-token chunk then decodes.
    /// </summary>
    [SkippableTheory]
    [InlineData(VulkanKvStorage.F32, 8, F32Tol)]
    [InlineData(VulkanKvStorage.F16, 8, F16Tol)]
    [InlineData(VulkanKvStorage.F16, 150, F16Tol)]
    public void CompactRing_MatchesReferenceAndFullLengthCache_AcrossCompactions(VulkanKvStorage storage, int prefill, double tol)
    {
        RequireVulkan();
        var rng = new Random(11);
        int[] toks = Enumerable.Range(0, 450).Select(_ => rng.Next(1, 96)).ToArray();
        var (model, gguf, _) = Load();
        using (gguf) using (model)
        {
            Assert.True(model.SupportsCompactSlidingKv);
            double[] reference = MuseGlimmerGgufTests.ReferenceLastRowLogits(toks);

            float[] Run(bool compact)
            {
                using var cache = model.CreateKvCache(toks.Length + 1, compact, storage);
                Assert.Equal(compact, cache.HasCompactWindows);
                using (model.Forward(toks[..prefill], Enumerable.Range(0, prefill).ToArray(), -1, cache)) { }
                float[] last = [];
                for (int t = prefill; t < toks.Length; t++)
                {
                    using ITensor lg = model.Forward(toks.AsSpan(t, 1), [t], -1, cache);
                    last = Last(lg);
                }
                if (compact) Assert.True(cache.RowBaseOf(0) > 0, "the ring never compacted: the test would not see the base logic");
                return last;
            }

            float[] compactLast = Run(true), fullLast = Run(false);
            double dRef = Max(compactLast, reference), dFull = Max(compactLast, Array.ConvertAll(fullLast, x => (double)x));
            _output.WriteLine($"{storage} prefill {prefill}: compact vs reference {dRef:E3}, compact vs full-length {dFull:E3}");
            Assert.True(dRef < tol, $"compact ring vs reference = {dRef:E3}");
            Assert.True(dFull < tol / 4, $"compact ring vs full-length cache = {dFull:E3}");
        }
    }

    /// <summary>
    /// The tq8 ring (#2430): the sliding layers hold a ring of packed codes + norms, read in place. The same 450-token stream (the ring is
    /// 2 * (4 - 1 + 64) + 255 = 389 rows, so it wraps and compacts) through a compact tq8 cache and a full-length tq8 cache must give the same
    /// logits: the codes are the same bytes, only their row addresses differ. A prefill of 150 also overflows the ring in one chunk.
    /// </summary>
    [SkippableTheory]
    [InlineData(8)]
    [InlineData(150)]
    public void TqRing_MatchesFullLengthTqCache_AcrossCompactions(int prefill)
    {
        RequireVulkan();
        var rng = new Random(13);
        int[] toks = Enumerable.Range(0, 450).Select(_ => rng.Next(1, 96)).ToArray();
        var (model, gguf, config) = Load();
        using (gguf) using (model)
        {
            var k = new TurboQuantCodec(config.HeadDim, 8, 0x2430UL);
            var v = new TurboQuantCodec(config.HeadDim, 8, 0x2430UL ^ TurboQuantCodec.VSeedMask);
            Skip.IfNot(model.TryUseInPlaceTurboQuantKv(SpvDir(), k.MseBits, k.Centroids, k.RotationSigns, v.RotationSigns, k.InvSqrtD),
                "this host does not build the tq8 twins");
            long attnBefore = model.TurboQuantAttentionCount;

            (float[] Last, long Bytes, int Base) Run(bool compact)
            {
                using var cache = model.CreateKvCache(toks.Length + 1, compact);
                Assert.Equal(VulkanKvStorage.Tq, cache.Storage);
                Assert.Equal(compact, cache.HasCompactWindows);
                using (model.Forward(toks[..prefill], Enumerable.Range(0, prefill).ToArray(), -1, cache)) { }
                float[] last = [];
                for (int t = prefill; t < toks.Length; t++)
                {
                    using ITensor lg = model.Forward(toks.AsSpan(t, 1), [t], -1, cache);
                    last = Last(lg);
                }
                return (last, cache.AllocatedBytes, cache.RowBaseOf(0));
            }

            var ring = Run(true);
            var full = Run(false);
            Assert.True(ring.Base > 0, "the tq8 ring never compacted: the test would not see the base logic");
            // At 451 positions the 389-row ring is no smaller than the context; the saving shows at a long context (allocation only).
            long longRing, longFull;
            using (var a = model.CreateKvCache(65536, true)) longRing = a.AllocatedBytes;
            using (var b = model.CreateKvCache(65536, false)) longFull = b.AllocatedBytes;
            _output.WriteLine($"tq8 allocation at 65536 positions: ring {longRing} B vs full-length {longFull} B ({(double)longFull / longRing:F2}x)");
            Assert.True(longRing < longFull * 0.6, $"the ring must hold far fewer bytes than the full-length cache at a long context ({longRing} vs {longFull})");
            Assert.True(model.TurboQuantAttentionCount > attnBefore, "attention never ran in TurboQuant code space: the test would not see the ring");
            double d = Max(ring.Last, Array.ConvertAll(full.Last, x => (double)x));
            _output.WriteLine($"tq8 prefill {prefill}: ring vs full-length tq8 {d:E3}; bytes {ring.Bytes} vs {full.Bytes}; base {ring.Base}");
            Assert.True(d < 1e-3, $"tq8 ring vs full-length tq8 cache = {d:E3}");
        }
    }
}
