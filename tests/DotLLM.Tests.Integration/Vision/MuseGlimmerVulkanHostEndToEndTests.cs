using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Vision;

/// <summary>Loads the Muse Glimmer 1.5 text model on Vulkan once for the image tests.</summary>
public sealed class GlimmerVulkanTextFixture : IDisposable
{
    private GgufFile? _file;
    private VulkanTransformerModel? _model;

    internal VulkanTransformerModel Model()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
        if (_model is null)
        {
            string path = MuseGlimmerVisionEndToEndTests.ResolveText();
            string spv = Path.Combine(AppContext.BaseDirectory, "spv");
            if (!Directory.Exists(spv)) spv = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "vulkan", "spv"));
            _file = GgufFile.Open(path);
            _model = VulkanTransformerModel.LoadFromGguf(_file, GgufModelConfigExtractor.Extract(_file.Metadata), spv);
        }
        return _model;
    }

    public void Dispose() { _model?.Dispose(); _file?.Dispose(); }
}

/// <summary>
/// Image prompts on the Vulkan Muse Glimmer text host (#2447, PR A): the same oracle cases as the CPU host's <see cref="MuseGlimmerVisionEndToEndTests"/> (llama.cpp 79513e8 CPU, same GGUF +
/// mmproj), with the model's own default KV cache. The oracle-embeddings arm isolates the text host: it runs no encoder at all.
/// </summary>
[Trait("Category", "GPU")]
[Trait("Category", "Heavy")]
[Collection(GpuCollection.Name)]
public sealed class MuseGlimmerVulkanHostEndToEndTests : IClassFixture<GlimmerVulkanTextFixture>
{
    private readonly GlimmerVulkanTextFixture _fx;
    private readonly ITestOutputHelper _out;

    public MuseGlimmerVulkanHostEndToEndTests(GlimmerVulkanTextFixture fx, ITestOutputHelper output) { _fx = fx; _out = output; }

    private MuseGlimmerVisionEndToEndTests.Result Run(MuseGlimmerVisionEndToEndTests.E2eOracle o, ImageEmbeddings emb, int chunk = 512, string arm = "")
    {
        var model = _fx.Model();
        var r = MuseGlimmerVisionEndToEndTests.RunOn(model, len => model.CreateKvCache(len), o, emb, chunk: chunk);
        _out.WriteLine($"{o.Name} {arm} chunk {chunk}: first-position KL {r.Kl:E2} top1 {r.SameTop}; greedy mismatches {r.Mismatch}/{o.Gen.Length} (first at {r.FirstMismatch})");
        return r;
    }

    private static ImageEmbeddings OracleRows(MuseGlimmerVisionEndToEndTests.E2eOracle o)
    {
        var e = new ImageEmbeddings(o.ImageTokens, 1, 6656, "oracle:" + o.Name);
        for (int i = 0; i < e.Rows.Length; i++) e.Rows[i] = (Half)o.Embd[i];
        return e;
    }

    /// <summary>llama.cpp's own image embeddings into the Vulkan text host, in one chunk and in chunks shorter than the image.</summary>
    [SkippableTheory]
    [InlineData("text896x504", 1024)]
    [InlineData("text896x504", 512)]
    [InlineData("text896x504", 100)]
    [InlineData("shapes640x480", 512)]
    [InlineData("shapes640x480", 100)]
    [InlineData("bands350x700", 512)]
    [InlineData("bands350x700", 100)]
    public void OracleEmbeddings_TextSide(string name, int chunk)
    {
        var o = MuseGlimmerVisionEndToEndTests.Load(name, name);
        using var emb = OracleRows(o);
        var r = Run(o, emb, chunk, "oracle embeddings");
        Assert.True(MuseGlimmerVisionEndToEndTests.OracleGate(r), $"KL {r.Kl:E2}, top1 {r.SameTop}, mismatches {r.Mismatch}");   // the CPU host's own gate (measured here: KL 4e-8..5.2e-7, 0 mismatches)
    }

    /// <summary>The image rows leave the 2048-position window of the local layers and the prompt is longer than a chunk.</summary>
    [SkippableTheory]
    [InlineData(512)]
    [InlineData(300)]
    public void LongPrompt_BeyondSwaWindow(int chunk)
    {
        var o = MuseGlimmerVisionEndToEndTests.Load("long", "text896x504");
        using var emb = OracleRows(o);
        Assert.True(o.Before.Length + emb.Tokens + o.After.Length > 2048);
        var r = Run(o, emb, chunk, "oracle embeddings");
        Assert.True(MuseGlimmerVisionEndToEndTests.OracleGate(r), $"KL {r.Kl:E2}, top1 {r.SameTop}, mismatches {r.Mismatch}");   // the CPU host's own gate (measured here: KL 4e-8..5.2e-7, 0 mismatches)
    }

    /// <summary>The shipping configuration of PR A: the CPU vision encoder feeding the Vulkan text host.</summary>
    [SkippableTheory]
    [InlineData("text896x504")]
    [InlineData("shapes640x480")]
    [InlineData("bands350x700")]
    public void CpuEncoder_IntoTheVulkanHost(string name)
    {
        var o = MuseGlimmerVisionEndToEndTests.Load(name, name);
        _fx.Model();
        using var emb = MuseGlimmerVisionEndToEndTests.Encode(o.Image);
        var r = Run(o, emb, 512, "CPU encoder");
        Assert.True(r is { SameTop: true, Mismatch: <= 3 } && r.Kl < 5e-6, $"KL {r.Kl:E2}, top1 {r.SameTop}, mismatches {r.Mismatch}");   // the CPU host's shipping gate
    }

    /// <summary>The shipping configuration on Vulkan: the encoder the model itself provides, through the same dispatch as the CLI and the server.</summary>
    [SkippableTheory]
    [InlineData("text896x504")]
    [InlineData("shapes640x480")]
    [InlineData("bands350x700")]
    public void VulkanEncoder_IntoTheVulkanHost(string name)
    {
        var o = MuseGlimmerVisionEndToEndTests.Load(name, name);
        using var enc = DotLLM.Models.Vision.VisionSupport.LoadEncoderForChecked(_fx.Model(), GlimmerVisionFixtures.ResolveMmproj(), DotLLM.Core.Configuration.ThreadingConfig.Auto);
        var vk = Assert.IsType<VulkanMuseGlimmerVisionEncoder>(enc);
        vk.PosembZeroPadding = false;   // llama.cpp, the oracle, clamps
        using var emb = vk.Encode(o.Image);
        var r = Run(o, emb, 512, "Vulkan encoder");
        Assert.Equal(0, vk.Bf16Fallbacks);
        Assert.True(r is { SameTop: true, Mismatch: <= 3 }, $"KL {r.Kl:E2}, top1 {r.SameTop}, mismatches {r.Mismatch}");
        if (r.Kl < 5e-6) return;   // the CPU host's shipping gate
        // llama.cpp (the oracle) and the shipping CPU encoder quantise GEMM inputs to 8 bits; the Vulkan tower does not. On bands350x700 that alone moves the first-token KL past 5e-6: the CPU
        // encoder with exact GEMM inputs lands at 7.6e-6 there (Vulkan 8.1e-6). Past 5e-6 the Vulkan tower must therefore be no worse than 1.5x that exact-arithmetic arm.
        using var cpu = DotLLM.Models.Vision.MuseGlimmerVisionEncoder.Load(GlimmerVisionFixtures.ResolveMmproj(), DotLLM.Core.Configuration.ThreadingConfig.Auto);
        cpu.PosembZeroPadding = false; cpu.ExactActivations = true;
        using var exact = cpu.Encode(o.Image);
        var re = Run(o, exact, 512, "exact-activation CPU encoder");
        Assert.True(r.Kl < 1.5 * re.Kl, $"KL {r.Kl:E2} against {re.Kl:E2} for the exact-activation CPU encoder");
    }

    /// <summary>
    /// Report: the CPU encoder with exact (unquantised) GEMM inputs, i.e. the arithmetic the Vulkan tower does, into the same host. llama.cpp, the oracle, quantises activations to 8 bits like
    /// the shipping CPU encoder; this arm separates "exact arithmetic drifts from the oracle" from "the Vulkan tower is wrong".
    /// </summary>
    [SkippableTheory]
    [InlineData("bands350x700")]
    [InlineData("text896x504")]
    public void Report_ExactActivationCpuEncoder_IntoTheVulkanHost(string name)
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GLIMMER_EXACT_REPORT") == "1", "set DOTLLM_GLIMMER_EXACT_REPORT=1 (and hold gpu + cpu-bench)");
        var o = MuseGlimmerVisionEndToEndTests.Load(name, name);
        _fx.Model();
        using var cpu = DotLLM.Models.Vision.MuseGlimmerVisionEncoder.Load(GlimmerVisionFixtures.ResolveMmproj(), DotLLM.Core.Configuration.ThreadingConfig.Auto);
        cpu.PosembZeroPadding = false; cpu.ExactActivations = true;
        using var exact = cpu.Encode(o.Image);
        using var vk = VulkanMuseGlimmerVisionEncoder.Load(_fx.Model().Device, GlimmerVisionFixtures.ResolveMmproj(), BonsaiVulkanVisionKernelTests.ResolveSpvDir());
        vk.PosembZeroPadding = false;
        using var gpu = vk.Encode(o.Image);
        _out.WriteLine($"{name}: projected relL2 Vulkan vs exact CPU {GlimmerVisionFixtures.RelL2(BonsaiVulkanVisionEncoderTests.Floats(gpu), BonsaiVulkanVisionEncoderTests.Floats(exact)):E2}; "
            + $"exact CPU vs llama.cpp {GlimmerVisionFixtures.RelL2(BonsaiVulkanVisionEncoderTests.Floats(exact), o.Embd):E2}");
        Run(o, exact, 512, "exact-activation CPU encoder");
    }

    /// <summary>The text gate above can fail: a tower mutant the per-block gate also kills (RoPE axes swapped) must fail it on the image whose gate is relative.</summary>
    [SkippableFact]
    public void VulkanEncoder_TextGate_FailsWithATowerMutant()
    {
        var o = MuseGlimmerVisionEndToEndTests.Load("bands350x700", "bands350x700");
        using var vk = VulkanMuseGlimmerVisionEncoder.Load(_fx.Model().Device, GlimmerVisionFixtures.ResolveMmproj(), BonsaiVulkanVisionKernelTests.ResolveSpvDir());
        vk.PosembZeroPadding = false;
        vk.Mutant = DotLLM.Models.Vision.MuseGlimmerVisionMutant.RopeAxesSwapped;
        using var emb = vk.Encode(o.Image);
        var r = Run(o, emb, 512, "Vulkan encoder, RopeAxesSwapped");
        bool passes = r is { SameTop: true, Mismatch: <= 3 } && r.Kl < 1.5 * 7.61e-6;   // the widest the gate above ever accepts on this image (the exact arm measured 7.61e-6)
        Assert.False(passes, $"mutant passed the text gate: KL {r.Kl:E2}, top1 {r.SameTop}, mismatches {r.Mismatch}");
    }

    /// <summary>Wrong injections on the real model.</summary>
    [SkippableTheory]
    [InlineData("NoInject")]
    [InlineData("AfterNorm")]
    public void InjectionMutants_AreKilled(string mutant)
    {
        var o = MuseGlimmerVisionEndToEndTests.Load("text896x504", "text896x504");
        using var emb = OracleRows(o);
        var good = Run(o, emb, 512, "correct");
        var model = _fx.Model();
        model.ImageMutant = Enum.Parse<VulkanTransformerModel.ImageInjectMutant>(mutant);
        try
        {
            var bad = Run(o, emb, 512, mutant);
            Assert.True(MuseGlimmerVisionEndToEndTests.OracleGate(good), "the correct injection fails the gate");
            Assert.False(MuseGlimmerVisionEndToEndTests.OracleGate(bad), $"mutant {mutant} passed the gate");
        }
        finally { model.ImageMutant = VulkanTransformerModel.ImageInjectMutant.None; }
    }
}
