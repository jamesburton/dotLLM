using System.Diagnostics;
using System.Globalization;
using DotLLM.Core.Configuration;
using DotLLM.Core.Vision;
using DotLLM.Models.Vision;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Vision;

/// <summary>
/// The Vulkan Qwen3-VL ViT (<see cref="VulkanQwenVlVisionEncoder"/>, issue #2073) against the llama.cpp b12780 oracle embeddings and against the CPU encoder.
/// The reference is Q8_0-activation noisy (CPU vs llama.cpp relRMS about 1.2e-2 / 1.4e-2 / 6e-2 on the three images), so every gate is set from measurements at that noise floor.
/// Tests that touch only the GPU hold the <c>gpu</c> lock; <c>Parity_VsCpu_*</c> and <c>EncodeTime_*</c> also run the CPU encoder and need <c>cpu-bench</c> as well.
/// </summary>
[Collection(GpuCollection.Name)]
[Trait("Category", "Heavy")]
public sealed class BonsaiVulkanVisionEncoderTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private VulkanDevice? _dev;
    public BonsaiVulkanVisionEncoderTests(ITestOutputHelper output) => _out = output;
    public void Dispose() => _dev?.Dispose();

    private VulkanDevice Dev()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
        return _dev ??= VulkanDevice.Create();
    }

    private VulkanQwenVlVisionEncoder Load(VisionEmbedPrecision? arm = null)
        => VulkanQwenVlVisionEncoder.Load(Dev(), BonsaiVisionFixtures.ResolveMmproj(), BonsaiVulkanVisionKernelTests.ResolveSpvDir(), ImageOverLimit.Refuse, arm);

    internal static float[] Floats(ImageEmbeddings e)
    {
        var all = new float[e.Tokens * e.Dimension];
        var row = new float[e.Dimension];
        for (int r = 0; r < e.Tokens; r++) { e.ReadRow(r, row); row.CopyTo(all, r * e.Dimension); }
        return all;
    }

    private static (double RelRms, double MinCos) Cmp(float[] got, float[] want, int dim)
    {
        double num = 0, den = 0, minCos = 1;
        for (int t = 0; t < want.Length / dim; t++)
        {
            double dot = 0, a2 = 0, b2 = 0;
            for (int i = 0; i < dim; i++)
            {
                double o = want[t * dim + i], g = got[t * dim + i];
                num += (g - o) * (g - o); den += o * o; dot += g * o; a2 += g * g; b2 += o * o;
            }
            minCos = Math.Min(minCos, dot / Math.Sqrt(a2 * b2));
        }
        return (Math.Sqrt(num / den), minCos);
    }

    // Gates (measured, see docs/INKLING2.md-style notes in the PR): the GPU-vs-llama.cpp gap sits at the CPU encoder's own gap to llama.cpp (Q8_0-activation noise), never tighter.
    private static (double Rel, double Cos) OracleGate(string name) => name switch
    {
        // measured GPU (F16 act) vs llama.cpp: 1.9e-2 / 2.9e-1 / 9.0e-2 (min cos 0.9997 / 0.889 / 0.885) against the CPU encoder's own 1.2e-2 / 1.4e-2 / 6e-2: the oracle carries Q8_0-activation noise
        // that the activation-noise-free GPU tower does not reproduce, and a few outlier channels amplify it (news224x168). These gates only catch gross errors; the sharp gate is the F32 control.
        "rainbow80" => (0.04, 0.995),
        "news224x168" => (0.40, 0.80),
        _ => (0.15, 0.80),
    };

    internal static string ControlDir => Path.Combine(BonsaiVisionFixtures.OracleDir, "f32-control");
    private static string ControlMmproj => Path.Combine(ControlDir, "mmproj-f32.gguf");
    private static string ControlCache(string name) => Path.Combine(ControlDir, $"cpu_f32_{name}.f32");

    /// <summary>
    /// Phase 1 (CPU only, hold <c>cpu-bench</c>; set <c>DOTLLM_VK_VISION_CPU_CACHE=1</c>): the CPU encoder on the F32 control mmproj (every Q8_0 / F16 matrix dequantised to F32 by a script;
    /// F32 activations, so no Q8_0 activation noise) = the sharp reference for the Vulkan tower. Cached next to the oracles.
    /// </summary>
    [SkippableFact]
    public void CpuControl_Populate()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_VK_VISION_CPU_CACHE") == "1", "set DOTLLM_VK_VISION_CPU_CACHE=1 (and hold cpu-bench) to populate the F32-control cache");
        Skip.IfNot(File.Exists(ControlMmproj), $"F32 control mmproj missing: {ControlMmproj}");
        using var enc = QwenVlVisionEncoder.Load(ControlMmproj, ThreadingConfig.Auto);
        foreach (string name in BonsaiVisionFixtures.Images)
        {
            using var e = enc.Encode(BonsaiVisionFixtures.LoadOracle(name).Image);
            var f = Floats(e); var bytes = new byte[f.Length * 4];
            Buffer.BlockCopy(f, 0, bytes, 0, bytes.Length);
            File.WriteAllBytes(ControlCache(name), bytes);
        }
    }

    private static float[] ControlEmbeddings(string name)
    {
        Skip.IfNot(File.Exists(ControlCache(name)), "F32-control cache missing (run CpuControl_Populate with DOTLLM_VK_VISION_CPU_CACHE=1)");
        var bytes = File.ReadAllBytes(ControlCache(name));
        var f = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, f, 0, bytes.Length);
        return f;
    }

    // Sharp gate: the GPU tower against the F32-activation CPU encoder (same weight values): only F16-activation / table rounding and the CPU's F16-LUT GELU remain.
    // Measured (F16 act): relRMS 1.2e-3 / 2.0e-3 / 1.8e-2 (min row cosine 1.0000 / 1.0000 / 0.987; news640x488 is chaotic, a few outlier rows amplify the F16 rounding).
    private static (double Rel, double Cos) ControlGate(string name) => name == "news640x488" ? (3e-2, 0.97) : (1e-2, 0.995);

    [SkippableTheory]
    [InlineData("rainbow80")]
    [InlineData("news224x168")]
    [InlineData("news640x488")]
    public void Embeddings_MatchF32ControlCpu(string name)
    {
        var want = ControlEmbeddings(name);
        var o = BonsaiVisionFixtures.LoadOracle(name);
        using var enc = Load();
        using var e = enc.Encode(o.Image);
        var (rel, cos) = Cmp(Floats(e), want, e.Dimension);
        _out.WriteLine($"{name}: GPU F16-act vs F32-control CPU relRMS {rel:E3} minRowCos {cos:F5}");
        var (cr, cc) = ControlGate(name);
        Assert.True(rel < cr, $"relRMS {rel}");
        Assert.True(cos > cc, $"min row cosine {cos}");
    }

    [SkippableTheory]
    [InlineData("rainbow80", 9)]
    [InlineData("news224x168", 35)]
    [InlineData("news640x488", 300)]
    public void Embeddings_MatchLlamaCpp(string name, int tokens)
    {
        var o = BonsaiVisionFixtures.LoadOracle(name);
        using var enc = Load();
        Assert.Equal(tokens, enc.CountTokens(o.Image.Width, o.Image.Height));
        using var e = enc.Encode(o.Image);
        Assert.Equal(tokens, e.Tokens);
        Assert.Equal(5120, e.Dimension);
        var (rel, cos) = BonsaiVisionFixtures.Compare(e, o.Embd);
        _out.WriteLine($"{name}: act {enc.ActFormat} tokens {e.Tokens} relRMS vs llama.cpp {rel:E3} minRowCos {cos:F5} bf16Fallbacks {enc.Bf16Fallbacks}");
        Assert.Equal(0, enc.Bf16Fallbacks);
        var (gr, gc) = OracleGate(name);
        Assert.True(rel < gr, $"relRMS {rel}");
        Assert.True(cos > gc, $"min row cosine {cos}");
    }

    [SkippableFact]
    public void Report_ActivationArms()
    {
        foreach (string name in BonsaiVisionFixtures.Images)
        {
            var o = BonsaiVisionFixtures.LoadOracle(name);
            foreach (var act in new[] { Inkling2ActFormat.F16, Inkling2ActFormat.Bf16, Inkling2ActFormat.F32 })
            {
                using var enc = Load();
                enc.ActFormat = act;
                using var e = enc.Encode(o.Image);
                var (rel, cos) = BonsaiVisionFixtures.Compare(e, o.Embd);
                _out.WriteLine($"{name} act={act}: relRMS vs llama.cpp {rel:E3} minCos {cos:F5} fallbacks {enc.Bf16Fallbacks}");
            }
            foreach (var prec in new[] { VisionEmbedPrecision.F32, VisionEmbedPrecision.F16, VisionEmbedPrecision.BF16 })
            {
                using var enc = Load(prec);
                using var e = enc.Encode(o.Image);
                var (rel, cos) = BonsaiVisionFixtures.Compare(e, o.Embd);
                _out.WriteLine($"{name} embd={prec} (act F16): relRMS vs llama.cpp {rel:E3} minCos {cos:F5}");
            }
        }
    }

    /// <summary>Peak residual-stream magnitude per image (F16 holds 65,504): the F16-overflow evidence.</summary>
    [SkippableFact]
    public void Report_ResidualPeak_AndGuardEvents()
    {
        foreach (string name in BonsaiVisionFixtures.Images)
        {
            var o = BonsaiVisionFixtures.LoadOracle(name);
            using var enc = Load();
            float peak = 0;
            enc.Trace = (n, d, r, c) => { if (n.StartsWith("layer_out-") || n == "post_ln") foreach (float v in d) peak = Math.Max(peak, Math.Abs(v)); };
            using var e = enc.Encode(o.Image);
            _out.WriteLine($"{name}: max |residual stream / post_ln| over all layers {peak:F1} (F16 limit 65504); F16 guard events {enc.Bf16Fallbacks}");
            Assert.True(peak < 20000f, $"residual peak {peak} is too close to the F16 ceiling for a default-F16 tower");
            Assert.Equal(0, enc.Bf16Fallbacks);
        }
    }

    [SkippableFact]
    public void F16Guard_NonFiniteResult_ReEncodesInBf16()
    {
        var o = BonsaiVisionFixtures.LoadOracle("rainbow80");
        using var enc = Load();
        using var clean = enc.Encode(o.Image);
        var want = Floats(clean);
        enc.AfterDownload = rows => { rows[3] = Half.PositiveInfinity; enc.AfterDownload = null; };   // poison once
        using var e = enc.Encode(o.Image);
        Assert.Equal(1, enc.Bf16Fallbacks);
        var (rel, _) = Cmp(Floats(e), want, e.Dimension);
        _out.WriteLine($"BF16 fallback vs F16 result relRMS {rel:E3}");
        Assert.True(rel < 0.02);
        Assert.Equal(Inkling2ActFormat.F16, enc.ActFormat);
    }

    /// <summary>Each mutant must push at least one image outside the F32-control gate (and the oracle gate is reported alongside); the table is the measured evidence.</summary>
    [SkippableFact]
    public void Mutants_AreKilledByTheControlGate()
    {
        var survivors = new List<string>();
        foreach (var mutant in new[]
        {
            QwenVlVisionMutant.RasterOrder, QwenVlVisionMutant.RopeAxesSwapped, QwenVlVisionMutant.RopeAdjacentPairs, QwenVlVisionMutant.WrongAttnScale, QwenVlVisionMutant.NoPostLn,
            QwenVlVisionMutant.FfnDownZero, QwenVlVisionMutant.FfnDownFirstBlockOnly, QwenVlVisionMutant.GeluErf, QwenVlVisionMutant.PosembHalfPixel,
        })
        {
            var killedBy = new List<string>();
            foreach (string name in BonsaiVisionFixtures.Images)
            {
                var o = BonsaiVisionFixtures.LoadOracle(name);
                using var enc = Load();
                enc.Mutant = mutant;
                using var e = enc.Encode(o.Image);
                var (rel, cos) = Cmp(Floats(e), ControlEmbeddings(name), e.Dimension);
                var (orel, ocos) = BonsaiVisionFixtures.Compare(e, o.Embd);
                var (gr, gc) = OracleGate(name);
                var (cr, cc) = ControlGate(name);
                bool dead = !(rel < cr) || !(cos > cc);
                bool deadOracle = !(orel < gr) || !(ocos > gc);
                _out.WriteLine($"MUTANT {mutant} {name}: vs F32-control relRMS {rel:E3} minCos {cos:F5} -> {(dead ? "KILLED" : "survived")}; vs llama.cpp relRMS {orel:E3} minCos {ocos:F5} -> {(deadOracle ? "KILLED" : "survived")}");
                if (dead) killedBy.Add(name);
            }
            if (killedBy.Count == 0) survivors.Add(mutant.ToString());
        }
        _out.WriteLine("survivors: " + (survivors.Count == 0 ? "none" : string.Join(", ", survivors)));
        // GeluErf and PosembHalfPixel are expected to be subtle; every structural mutant must die.
        Assert.DoesNotContain(survivors, s => s is not ("GeluErf" or "PosembHalfPixel"));
    }

    /// <summary>
    /// The Vulkan tower (F16 activations) against llama.cpp run on the F32-weights mmproj (<c>control/f32-*/embd.f32</c>: no Q8_0 activation noise on either side): the sharp
    /// instrument for the large and portrait images, where the shipped-Q8_0 gap to llama.cpp is mostly the reference's own noise (docs/INKLING2.md section 12d).
    /// </summary>
    [SkippableTheory]
    [InlineData("rainbow80")]
    [InlineData("news224x168")]
    [InlineData("news640x488")]
    [InlineData("news488x640")]
    [InlineData("news1280x960")]
    public void Embeddings_MatchLlamaCppF32Control(string name)
    {
        string emb = Path.Combine(BonsaiVisionFixtures.OracleDir, "control", "f32-" + name, "embd.f32");
        Skip.If(!File.Exists(emb), "F32-weights llama.cpp control not generated");
        var o = BonsaiVisionFixtures.LoadOracle(name);
        var bytes = File.ReadAllBytes(emb);
        var want = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, want, 0, bytes.Length);
        using var enc = Load();
        using var g = enc.Encode(o.Image);
        var (rel, cos) = Cmp(Floats(g), want, g.Dimension);
        _out.WriteLine($"{name}: Vulkan vs llama.cpp F32-weights control relRMS {rel:E3} minCos {cos:F5}");
        // Measured (F16 activations, BF16 tables): 4.2e-3 / 6.8e-2 / 1.5e-2 / 8.1e-3 / 1.2e-2. news224x168 is the chaotic image (the CPU Q8 encoder sits at 2.5e-1 against the shipped
        // reference too); the large image is no worse than news640x488, so there is no growth with the patch count.
        double bound = name == "news224x168" ? 1e-1 : 3e-2;
        Assert.True(rel < bound, $"relRMS {rel} (bound {bound})");
        Assert.True(cos > 0.97, $"min cosine {cos}");
    }

    [SkippableTheory]
    [InlineData("rainbow80")]
    [InlineData("news224x168")]
    [InlineData("news640x488")]
    [InlineData("news488x640")]     // portrait
    [InlineData("news1280x960")]    // 1200 tokens / 4800 patches: the large-image path (over 2048 patches)
    public void Parity_VsCpu(string name)
    {
        var o = BonsaiVisionFixtures.LoadOracle(name);
        float[] cpu;
        using (var cpuEnc = QwenVlVisionEncoder.Load(BonsaiVisionFixtures.ResolveMmproj(), ThreadingConfig.Auto))
        using (var e = cpuEnc.Encode(o.Image)) cpu = Floats(e);
        using var enc = Load();
        using var g = enc.Encode(o.Image);
        var got = Floats(g);
        var (relCpu, cosCpu) = Cmp(got, cpu, g.Dimension);
        var (relOr, cosOr) = BonsaiVisionFixtures.Compare(g, o.Embd);
        var (relCpuOr, cosCpuOr) = Cmp(cpu, o.Embd, g.Dimension);
        _out.WriteLine($"{name}: GPU vs llama.cpp relRMS {relOr:E3} minCos {cosOr:F5} | GPU vs CPU relRMS {relCpu:E3} minCos {cosCpu:F5} | CPU vs llama.cpp relRMS {relCpuOr:E3} minCos {cosCpuOr:F5}");
        // 
        // The CPU encoder carries Q8_0 activation noise that the GPU tower does not reproduce, so GPU-vs-CPU is about the CPU-vs-llama.cpp gap plus the CPU's noise (measured 2.9e-2 / 1.3e-1 /
        // 9.4e-2 against CPU-vs-llama.cpp 1.8e-2 / 2.5e-1 / 8.1e-2): gate at the noise floor; the sharp gate is Embeddings_MatchF32ControlCpu.
        Assert.True(relCpu < 2.5 * relCpuOr + 0.01, $"GPU vs CPU relRMS {relCpu}");
        Assert.True(cosCpu > 0.9, $"GPU vs CPU min cosine {cosCpu}");
    }

    /// <summary>Warm encode time, CPU vs Vulkan, same session, ABBA order (set <c>DOTLLM_VK_VISION_TIMING=1</c>; hold <c>gpu</c> and <c>cpu-bench</c>).</summary>
    [SkippableFact]
    public void EncodeTime_CpuVsVulkan()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_VK_VISION_TIMING") == "1", "set DOTLLM_VK_VISION_TIMING=1 (and hold the gpu + cpu-bench locks)");
        int rounds = int.Parse(Environment.GetEnvironmentVariable("DOTLLM_VK_VISION_TIMING_ROUNDS") ?? "4", CultureInfo.InvariantCulture);
        using var cpuEnc = QwenVlVisionEncoder.Load(BonsaiVisionFixtures.ResolveMmproj(), ThreadingConfig.Auto);
        using var gpuEnc = Load();
        foreach (string name in BonsaiVisionFixtures.Images)
        {
            var img = BonsaiVisionFixtures.LoadOracle(name).Image;
            using (cpuEnc.Encode(img)) { }
            using (gpuEnc.Encode(img)) { }
            using (gpuEnc.Encode(img)) { }
            var cpuT = new List<double>(); var gpuT = new List<double>(); var gpuOnly = new List<double>(); var gpuHost = new List<double>();
            double Time(Func<ImageEmbeddings> f) { var sw = Stopwatch.StartNew(); using var e = f(); return sw.Elapsed.TotalMilliseconds; }
            for (int r = 0; r < rounds; r++)
            {
                // ABBA
                gpuT.Add(Time(() => gpuEnc.Encode(img))); gpuOnly.Add(gpuEnc.LastGpuSeconds * 1000); gpuHost.Add(gpuEnc.LastHostSeconds * 1000);
                cpuT.Add(Time(() => cpuEnc.Encode(img)));
                cpuT.Add(Time(() => cpuEnc.Encode(img)));
                gpuT.Add(Time(() => gpuEnc.Encode(img))); gpuOnly.Add(gpuEnc.LastGpuSeconds * 1000); gpuHost.Add(gpuEnc.LastHostSeconds * 1000);
            }
            double Med(List<double> l) { var s = l.OrderBy(x => x).ToList(); return s[s.Count / 2]; }
            _out.WriteLine($"TIME {name} tokens {BonsaiVisionFixtures.LoadOracle(name).ImageTokens}: CPU median {Med(cpuT):F1} ms (n={cpuT.Count}) | Vulkan median {Med(gpuT):F1} ms (n={gpuT.Count}; GPU part {Med(gpuOnly):F1}, pre-GPU host part {Med(gpuHost):F1}) | speedup {Med(cpuT) / Med(gpuT):F2}x");
        }
    }
}
