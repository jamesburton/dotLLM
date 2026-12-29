using System.Diagnostics;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Vision;
using DotLLM.Models.Architectures;
using DotLLM.Models.Vision;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Vision;

/// <summary>
/// The Vulkan Muse Glimmer tower (<see cref="VulkanMuseGlimmerVisionEncoder"/>, issue #2447) against the CPU encoder. Every block runs on the SAME input on both sides (llama.cpp's recorded
/// hidden state), so a checkpoint shows the error that one block adds and nothing is amplified by the 50 blocks before it.
/// </summary>
/// <remarks>
/// The CPU encoder is compared in two arms. The shipping arm quantises every GEMM input to 8 bits, as ggml's CPU backend does; the Vulkan tower does not. The <c>ExactActivations</c> arm (same
/// weights, same graph, unquantised GEMM inputs) is the reference the gate uses. The tests run the CPU tower as well as the GPU: hold <c>gpu</c>, then <c>cpu-bench</c>.
/// </remarks>
[Collection(GpuCollection.Name)]
[Trait("Category", "GPU")]
[Trait("Category", "Heavy")]
public sealed class MuseGlimmerVulkanVisionEncoderTests : IDisposable
{
    private const double BlockGate = 1e-3;
    /// <summary>
    /// The post-LN output and the projector: measured 1.3e-3..1.7e-3 against the exact CPU arm on the four images (both GEMM arms). The tower's blocks sit at 3e-4..4e-4. The difference is the
    /// post-LN mean: one channel of the residual stream reaches 2e5, so the row mean (about 130) carries that channel's F16 rounding (2e5 x 2^-11 / 1536 = 0.06) into every small channel. Any
    /// 11-bit store of the residual stream has it; only F32 storage would remove it (CLAUDE.md precision rule 1: needs sign-off). The shipping CPU encoder is 7.6e-3..1.1e-2 from the same
    /// reference at these checkpoints.
    /// </summary>
    private const double HeadGate = 2e-3;

    // B factors 10x the CPU LoRA test's: at 0.05 the q / k sites of a block move its output by only 4e-4, below what a 1e-3 gate can see.
    private const float LoraAmp = 0.5f;

    /// <summary>
    /// An adapted site adds the F16 rounding of its factors and of the rank-r intermediate to the block's own 3e-4..6e-4. Measured worst: 1.30e-3 (block 49 k_proj, where the global
    /// attention is sharpest) and 1.26e-3 (patch_embedding, whose delta is as large as the base output). Every adapter moves its checkpoint by more than twice this gate, and every LoRA
    /// mutant by more (WrongLayer least, 5.8e-3).
    /// </summary>
    private const double LoraGate = 2e-3;

    private static double GateOf(string checkpoint) => checkpoint is "encoder_out" or "projected" ? HeadGate : BlockGate;
    private readonly ITestOutputHelper _out;
    private VulkanDevice? _dev;

    public MuseGlimmerVulkanVisionEncoderTests(ITestOutputHelper output) => _out = output;
    public void Dispose() => _dev?.Dispose();

    private VulkanMuseGlimmerVisionEncoder Load(bool coopmat = true)
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
        string mmproj = GlimmerVisionFixtures.ResolveMmproj();
        var enc = VulkanMuseGlimmerVisionEncoder.Load(_dev ??= VulkanDevice.Create(), mmproj, BonsaiVulkanVisionKernelTests.ResolveSpvDir(), allowCoopmat: coopmat);
        enc.PosembZeroPadding = false;   // the recorded hidden states are llama.cpp's, which clamps
        return enc;
    }

    private static readonly string[] Checkpoints = new[] { "after_sp_perm", "pre_ln" }.Concat(Enumerable.Range(0, 50).Select(i => $"layer_out-{i}")).Concat(["encoder_out", "projected"]).ToArray();

    private static float[][] BlockInputs(GlimmerVisionFixtures.Oracle o)
        => Enumerable.Range(0, 50).Select(i => o.Tensor(i == 0 ? "pre_ln" : $"layer_out-{i - 1}")).ToArray();

    private static Dictionary<string, float[]> Cpu(GlimmerVisionFixtures.Oracle o, float[][] inputs, bool exact)
    {
        using var enc = MuseGlimmerVisionEncoder.Load(GlimmerVisionFixtures.ResolveMmproj(), ThreadingConfig.Auto);
        enc.PosembZeroPadding = false; enc.ExactActivations = exact; enc.BlockInputOverride = il => inputs[il];
        var t = new Dictionary<string, float[]>();
        enc.Trace = (n, d, _, _) => { if (Checkpoints.Contains(n)) t[n] = d.ToArray(); };
        enc.Encode(o.Image).Dispose();
        return t;
    }

    private static Dictionary<string, float[]> Gpu(VulkanMuseGlimmerVisionEncoder enc, DecodedImage image, float[][]? inputs, ILoraAdapter? adapter = null)
    {
        var t = new Dictionary<string, float[]>();
        enc.BlockInputOverride = inputs is null ? null : il => inputs[il];
        enc.Trace = (n, d, _, _) => t[n] = d;
        try { enc.Encode(image, adapter).Dispose(); }
        finally { enc.Trace = null; enc.BlockInputOverride = null; }
        return t;
    }

    // the exact CPU reference of one image, kept for the mutants
    private static (string Name, GlimmerVisionFixtures.Oracle O, float[][] Inputs, Dictionary<string, float[]> Exact) _ref;

    private static (GlimmerVisionFixtures.Oracle O, float[][] Inputs, Dictionary<string, float[]> Exact) Reference(string name)
    {
        if (_ref.Name != name)
        {
            _ref = default;
            var o = GlimmerVisionFixtures.LoadOracle(name);
            var inputs = BlockInputs(o);
            _ref = (name, o, inputs, Cpu(o, inputs, exact: true));
        }
        return (_ref.O, _ref.Inputs, _ref.Exact);
    }

    private static List<(string Cp, double Rel)> Errors(Dictionary<string, float[]> got, Dictionary<string, float[]> want)
        => Checkpoints.Select(cp => (cp, GlimmerVisionFixtures.RelL2(got[cp], want[cp]))).ToList();

    private static (string Cp, double Rel) WorstOf(List<(string Cp, double Rel)> e) => e.MaxBy(x => double.IsNaN(x.Rel) ? double.PositiveInfinity : x.Rel);

    /// <summary>Every checkpoint of every block, one block at a time, within 1e-3 of the CPU encoder; the shipping (8-bit activation) CPU arm and llama.cpp are printed beside it.</summary>
    [SkippableTheory]
    [InlineData("gradient336", true)]
    [InlineData("shapes640x480", true)]
    [InlineData("shapes640x480", false)]
    [InlineData("text896x504", true)]
    [InlineData("bands350x700", true)]
    public void PerBlock_MatchesTheCpuEncoder(string name, bool coopmat)
    {
        using var enc = Load(coopmat);
        if (coopmat) Skip.IfNot(enc.UsesCooperativeMatrix, "no cooperative-matrix GEMM on this device");
        var (o, inputs, exact) = Reference(name);
        var gpu = Gpu(enc, o.Image, inputs);
        var err = Errors(gpu, exact);
        _out.WriteLine($"{name} coopmat={coopmat} Vulkan vs CPU (exact): " + string.Join(" ", err.Select(e => $"{e.Cp}:{e.Rel:E1}")));
        _out.WriteLine($"{name}: peak |activation| {Checkpoints.Max(c => gpu[c].Max(MathF.Abs))}; BF16 fallbacks {enc.Bf16Fallbacks}");
        if (coopmat)
        {
            var shipping = Cpu(o, inputs, exact: false);
            _out.WriteLine($"{name}: worst checkpoint, Vulkan vs CPU (shipping) {WorstOf(Errors(gpu, shipping))}; CPU shipping vs CPU exact {WorstOf(Errors(shipping, exact))}");
            double Oracle(Dictionary<string, float[]> t) => Enumerable.Range(0, 50).Max(i => GlimmerVisionFixtures.RelL2(t[$"layer_out-{i}"], o.Tensor($"layer_out-{i}")));
            _out.WriteLine($"{name}: worst block vs llama.cpp: Vulkan {Oracle(gpu):E2}, CPU shipping {Oracle(shipping):E2}, CPU exact {Oracle(exact):E2}");
        }
        Assert.Equal(0, enc.Bf16Fallbacks);
        var worst = WorstOf(err);
        var over = err.Where(e => !(e.Rel < GateOf(e.Cp))).ToList();
        Assert.True(over.Count == 0, $"{name}: " + string.Join(", ", over.Select(e => $"{e.Cp} differs from the CPU encoder by {e.Rel:E2}")));
    }

    /// <summary>Every wrong implementation trips the gate above, at the checkpoint where the defect is. <c>GeluTanh</c> is judged by the kernel tests.</summary>
    [SkippableTheory]
    [InlineData(MuseGlimmerVisionMutant.NoWindows, "layer_out-")]
    [InlineData(MuseGlimmerVisionMutant.GlobalPatternOffByOne, "layer_out-")]
    [InlineData(MuseGlimmerVisionMutant.RopeAxesSwapped, "layer_out-")]
    [InlineData(MuseGlimmerVisionMutant.RopeNeox, "layer_out-")]
    [InlineData(MuseGlimmerVisionMutant.PosembTransposed, "after_sp_perm")]
    [InlineData(MuseGlimmerVisionMutant.PatchW0Only, "after_sp_perm")]
    [InlineData(MuseGlimmerVisionMutant.ShuffleConcat, "encoder_out")]
    [InlineData(MuseGlimmerVisionMutant.NoPostLn, "encoder_out")]
    [InlineData(MuseGlimmerVisionMutant.MissingSecondGelu, "projected")]
    public void Mutant_IsDetected(MuseGlimmerVisionMutant mutant, string at)
    {
        using var enc = Load();
        var (o, inputs, exact) = Reference("shapes640x480");
        enc.Mutant = mutant;
        Dictionary<string, float[]> t;
        try { t = Gpu(enc, o.Image, inputs); }
        catch (InvalidOperationException ex) when (ex.Message.Contains("F16 range"))
        {
            _out.WriteLine($"{mutant}: refused by the F16 output guard ({ex.Message})");
            return;
        }
        var bad = Errors(t, exact).Where(e => !(e.Rel < GateOf(e.Cp))).ToList();
        _out.WriteLine($"{mutant}: {bad.Count} checkpoint(s) over the gate, first {(bad.Count > 0 ? bad[0] : default)}");
        Assert.True(bad.Count > 0, $"mutant {mutant} passed the gate");
        Assert.StartsWith(at, bad[0].Cp, StringComparison.Ordinal);
    }

    /// <summary>The whole tower on its own hidden states, against the CPU encoder and llama.cpp, with the one-LSB-of-input noise floor of the tower as the yardstick (report; the gates are above).</summary>
    [SkippableTheory]
    [InlineData("gradient336", 3.9e-2)]
    [InlineData("shapes640x480", 2.9e-1)]
    [InlineData("text896x504", 1.05e-1)]
    [InlineData("bands350x700", 1.9e-1)]
    public void EndToEnd_StaysNearTheNoiseFloor(string name, double cpuVsLlama)
    {
        var o = GlimmerVisionFixtures.LoadOracle(name);
        using var enc = Load();
        using var emb = enc.Encode(o.Image);
        Assert.Equal(o.ImageTokens, emb.Tokens);
        Assert.Equal(0, enc.Bf16Fallbacks);
        double rel = GlimmerVisionFixtures.RelL2(BonsaiVulkanVisionEncoderTests.Floats(emb), o.Embd());
        _out.WriteLine($"{name}: projected relL2 vs llama.cpp {rel:E2} (CPU encoder: {cpuVsLlama:E2}); max |value| {VulkanMuseGlimmerVisionEncoder.MaxAbs(emb.Rows)}");
        Assert.True(rel < 0.5, $"projected relL2 {rel:E2}");   // the CPU encoder's own gate at this checkpoint
    }

    /// <summary>
    /// Biases and LayerNorm gains / shifts are F32 in the file and stored in 2 bytes on the device (CLAUDE.md rule 1). Every one of them is already a BF16 value (a BF16 checkpoint), so
    /// the default is BF16 and must be bit-identical to the F32-stored measurement arm at every checkpoint. The F16 arm is the sensitivity check: it rounds the values below F16's
    /// normal range, so it must differ from the F32 arm (proving the arm switch reaches the kernels) while staying within half the per-block gate. Judged block by block on llama.cpp's
    /// recorded inputs: a whole encode is NOT the instrument, 50 blocks amplify any perturbation (the CPU encoder itself is 0.04..0.29 from llama.cpp end to end), so those are printed only.
    /// </summary>
    [SkippableFact]
    public void VectorStorage_MatchesTheF32Arm()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
        string mmproj = GlimmerVisionFixtures.ResolveMmproj(), spv = BonsaiVulkanVisionKernelTests.ResolveSpvDir();
        using var def = VulkanMuseGlimmerVisionEncoder.Load(_dev ??= VulkanDevice.Create(), mmproj, spv);
        using var f32 = VulkanMuseGlimmerVisionEncoder.Load(_dev, mmproj, spv, vectorPrecision: VisionEmbedPrecision.F32);
        using var f16 = VulkanMuseGlimmerVisionEncoder.Load(_dev, mmproj, spv, vectorPrecision: VisionEmbedPrecision.F16);
        Assert.Equal(VisionEmbedPrecision.BF16, def.VectorPrecision);
        def.PosembZeroPadding = f32.PosembZeroPadding = f16.PosembZeroPadding = false;
        double worstDef = 0, worstF16 = 0, worstRatio = 0;
        foreach (string name in GlimmerVisionFixtures.Images)
        {
            var o = GlimmerVisionFixtures.LoadOracle(name);
            var inputs = BlockInputs(o);
            var a = Gpu(def, o.Image, inputs); var b = Gpu(f32, o.Image, inputs); var c = Gpu(f16, o.Image, inputs);
            var edef = Errors(a, b); var ef16 = Errors(c, b);
            foreach (var (cp, rel) in ef16) worstRatio = Math.Max(worstRatio, double.IsNaN(rel) ? double.PositiveInfinity : rel / GateOf(cp));
            var wd = WorstOf(edef); var wf = WorstOf(ef16);
            worstDef = Math.Max(worstDef, wd.Rel); worstF16 = Math.Max(worstF16, wf.Rel);
            using var ea = def.Encode(o.Image); using var eb = f32.Encode(o.Image); using var ec = f16.Encode(o.Image);
            float[] fa = BonsaiVulkanVisionEncoderTests.Floats(ea), fb = BonsaiVulkanVisionEncoderTests.Floats(eb), fc = BonsaiVulkanVisionEncoderTests.Floats(ec), want = o.Embd();
            _out.WriteLine($"{name}: per block, worst BF16 (default) vs F32 vectors {wd}, F16 vs F32 {wf}; whole encode (chaotic, report): BF16 vs F32 {GlimmerVisionFixtures.RelL2(fa, fb):E2}, "
                + $"F16 vs F32 {GlimmerVisionFixtures.RelL2(fc, fb):E2}; vs llama.cpp BF16 {GlimmerVisionFixtures.RelL2(fa, want):E2} / F16 {GlimmerVisionFixtures.RelL2(fc, want):E2} / F32 {GlimmerVisionFixtures.RelL2(fb, want):E2}");
        }
        _out.WriteLine($"vector bytes: default arm {def.WeightBytes - f32.WeightBytes:N0} B relative to the F32 arm (negative = saved); worst BF16 {worstDef:E2}, F16 {worstF16:E2} ({worstRatio:F3} of the gate)");
        Assert.Equal(0, worstDef);
        Assert.True(worstF16 > 0, "the F16 arm equals the F32 arm: the vector-precision switch does not reach the kernels, so the BF16 identity proves nothing");
        Assert.True(worstRatio < 0.5, $"F16 vector storage moves a checkpoint by {worstRatio:F2} of its gate");
    }

    /// <summary>Report: the largest |value| of every stored activation, per block, in the BF16 arm (which buffers would overflow F16).</summary>
    [SkippableFact]
    public void Report_ActivationRanges()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_VISION_ACT") == "bf16", "set DOTLLM_VISION_ACT=bf16");
        var o = GlimmerVisionFixtures.LoadOracle("shapes640x480");
        using var enc = Load();
        var max = new SortedDictionary<string, (float Max, int Layer)>();
        enc.TraceInternals = true;
        enc.Trace = (name, d, _, _) =>
        {
            int dash = name.LastIndexOf('-');
            string kind = dash > 0 ? name[..dash] : name;
            float m = d.Max(MathF.Abs);
            if (!max.TryGetValue(kind, out var cur) || m > cur.Max) max[kind] = (m, dash > 0 ? int.Parse(name[(dash + 1)..]) : -1);
        };
        enc.Encode(o.Image).Dispose();
        foreach (var (k, v) in max) _out.WriteLine($"{k}: max |value| {v.Max} (block {v.Layer})");
    }

    /// <summary>Report: the cost of each stage, as the time saved by leaving it out (interleaved arms; DOTLLM_VK_VISION_TIMING=rounds).</summary>
    [SkippableFact]
    public void Report_StageCosts()
    {
        Skip.IfNot(int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_VISION_TIMING"), out int rounds) && rounds > 0, "set DOTLLM_VK_VISION_TIMING=<rounds>");
        using var vk = Load();
        vk.AfterDownload = rows => rows.Clear();   // skipped stages leave garbage: keep the range check quiet
        var img = GlimmerVisionFixtures.LoadOracle("text896x504").Image;
        var arms = new[] { VulkanMuseGlimmerVisionEncoder.Stages.None, VulkanMuseGlimmerVisionEncoder.Stages.Attention, VulkanMuseGlimmerVisionEncoder.Stages.Qkv,
            VulkanMuseGlimmerVisionEncoder.Stages.AttnOut, VulkanMuseGlimmerVisionEncoder.Stages.FfnUp, VulkanMuseGlimmerVisionEncoder.Stages.FfnDown, VulkanMuseGlimmerVisionEncoder.Stages.Projector };
        var t = arms.ToDictionary(a => a, _ => new List<double>());
        vk.Encode(img).Dispose();
        for (int r = 0; r < rounds; r++)
            foreach (var a in arms) { vk.SkipStages = a; vk.Encode(img).Dispose(); t[a].Add(vk.LastGpuSeconds * 1000); }
        double full = t[arms[0]].Order().ElementAt(rounds / 2);
        foreach (var a in arms)
        {
            var s = t[a].Order().ToList();
            _out.WriteLine($"{a,-10} median {s[rounds / 2]:F0} ms ({s[0]:F0}..{s[^1]:F0}); stage cost {full - s[rounds / 2]:F0} ms");
        }
    }

    /// <summary>A non-finite F16 result is recomputed in BF16, and the rows equal the BF16 tower's.</summary>
    [SkippableFact]
    public void NonFiniteF16Result_IsRecomputedInBf16()
    {
        var o = GlimmerVisionFixtures.LoadOracle("gradient336");
        using var enc = Load();
        using var good = enc.Encode(o.Image);
        enc.AfterDownload = rows => rows[12345] = Half.NaN;
        using var emb = enc.Encode(o.Image);
        Assert.Equal(1, enc.Bf16Fallbacks);
        Assert.Equal(Inkling2ActFormat.F16, enc.ActFormat);
        double rel = GlimmerVisionFixtures.RelL2(BonsaiVulkanVisionEncoderTests.Floats(emb), BonsaiVulkanVisionEncoderTests.Floats(good));
        _out.WriteLine($"BF16 fallback vs F16: {rel:E2}");
        Assert.True(float.IsFinite(VulkanMuseGlimmerVisionEncoder.MaxAbs(emb.Rows)) && rel is > 0 and < 0.5);
    }

    // ───────────── vision LoRA ─────────────

    /// <summary>
    /// Every LoRA site of the tower, one adapter per site, against the CPU encoder with the same adapter (exact-activation arm), at the first checkpoint after the site and with the base model's
    /// hidden states as block inputs. The adapter must also move that checkpoint by far more than the gate, and the recorded site must be exactly the adapted one.
    /// </summary>
    [SkippableFact]
    public void EverySite_Lora_MatchesTheCpuEncoder()
    {
        using var vk = Load();
        using var cpu = MuseGlimmerVisionEncoder.Load(GlimmerVisionFixtures.ResolveMmproj(), ThreadingConfig.Auto);
        cpu.PosembZeroPadding = false; cpu.ExactActivations = true;
        var img = MuseGlimmerVisionLoraTests.TestImage();
        var baseTrace = CpuTrace(cpu, img, null, null);
        var inputs = Enumerable.Range(0, 50).Select(i => baseTrace[i == 0 ? "pre_ln" : $"layer_out-{i - 1}"]).ToArray();
        var failures = new List<string>();
        int seed = 100, sites = 0;
        foreach (var s in MuseGlimmerVisionLoraTests.Sites())
        {
            var (a, b, _) = MuseGlimmerVisionLoraTests.Build(s, seed += 10, LoraAmp);
            string dir = MuseGlimmerVisionLoraTests.WriteAdapter([a, b]);
            try
            {
                using var adapter = PeftAdapterLoader.LoadFromDirectory("glimmer-vk", dir);
                var taps = new List<string>();
                vk.LoraTap = taps.Add;
                string cp = MuseGlimmerVisionLoraTests.Checkpoint(s) is "patch_embd" ? "after_sp_perm" : MuseGlimmerVisionLoraTests.Checkpoint(s);
                var want = CpuTrace(cpu, img, adapter, inputs)[cp];
                var got = Gpu(vk, img, inputs, adapter)[cp];
                double gap = GlimmerVisionFixtures.RelL2(got, want), effect = GlimmerVisionFixtures.RelL2(want, baseTrace[cp]);
                _out.WriteLine($"{s.Module} @ {cp}: Vulkan vs CPU {gap:E2}; adapter effect {effect:E2}");
                Assert.Equal([VisionLoraSites.TensorName(s.Index, s.Name)], taps);
                if (!(gap < LoraGate)) failures.Add($"{s.Module}: gap {gap:E2}");
                if (!(effect > 2 * LoraGate)) failures.Add($"{s.Module}: effect {effect:E2} is too small for this gate");
                sites++;
            }
            finally { vk.LoraTap = null; Directory.Delete(dir, true); }
        }
        Assert.Equal(MuseGlimmerVisionLoraTests.Sites().Count(), sites);
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    private static Dictionary<string, float[]> CpuTrace(MuseGlimmerVisionEncoder enc, DecodedImage img, ILoraAdapter? adapter, float[][]? inputs)
    {
        var t = new Dictionary<string, float[]>();
        enc.BlockInputOverride = inputs is null ? null : il => inputs[il];
        enc.Trace = (n, d, _, _) => { if (Checkpoints.Contains(n)) t[n] = d.ToArray(); };
        enc.Encode(img, adapter).Dispose();
        enc.Trace = null; enc.BlockInputOverride = null;
        return t;
    }

    [SkippableTheory]
    [InlineData(VisionLoraMutant.WrongLayer, "layers.3.attn.q_proj")]
    [InlineData(VisionLoraMutant.SkipTowerBlocks, "layers.3.mlp.fc1")]
    [InlineData(VisionLoraMutant.SkipProjector, "vision_projection")]
    [InlineData(VisionLoraMutant.SkipPatchEmbedding, "patch_embedding")]
    public void LoraMutants_AreDetected(VisionLoraMutant mutant, string module)
    {
        using var vk = Load();
        var img = MuseGlimmerVisionLoraTests.TestImage();
        var baseTrace = Gpu(vk, img, null);
        var inputs = Enumerable.Range(0, 50).Select(i => baseTrace[i == 0 ? "pre_ln" : $"layer_out-{i - 1}"]).ToArray();
        var s = MuseGlimmerVisionLoraTests.Sites().First(x => x.Module.Contains(module, StringComparison.Ordinal));
        var (a, b, _) = MuseGlimmerVisionLoraTests.Build(s, 500, LoraAmp);
        string dir = MuseGlimmerVisionLoraTests.WriteAdapter([a, b]);
        try
        {
            using var adapter = PeftAdapterLoader.LoadFromDirectory("glimmer-vk", dir);
            string cp = MuseGlimmerVisionLoraTests.Checkpoint(s) is "patch_embd" ? "after_sp_perm" : MuseGlimmerVisionLoraTests.Checkpoint(s);
            var good = Gpu(vk, img, inputs, adapter)[cp];
            vk.LoraMutant = mutant;
            double gap = GlimmerVisionFixtures.RelL2(Gpu(vk, img, inputs, adapter)[cp], good);
            _out.WriteLine($"{mutant} at {cp}: {gap:E2}");
            Assert.True(gap > 2 * LoraGate, $"mutant {mutant} moved {cp} by only {gap:E2}");
        }
        finally { Directory.Delete(dir, true); }
    }

    // ───────────── speed and memory ─────────────

    /// <summary>
    /// Encode time of the 4 oracle images, Vulkan and CPU interleaved (the machine throttles, so arms measured one after the other are not comparable). Set <c>DOTLLM_VK_VISION_TIMING</c> to the
    /// number of rounds and hold <c>gpu</c> and <c>cpu-bench</c>.
    /// </summary>
    [SkippableFact]
    public void EncodeTime_Report()
    {
        Skip.IfNot(int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_VISION_TIMING"), out int rounds) && rounds > 0, "set DOTLLM_VK_VISION_TIMING=<rounds>");
        using var vk = Load();
        using var cpu = MuseGlimmerVisionEncoder.Load(GlimmerVisionFixtures.ResolveMmproj(), ThreadingConfig.Auto);
        var oracles = GlimmerVisionFixtures.Images.Select(GlimmerVisionFixtures.LoadOracle).ToArray();
        vk.Encode(oracles[0].Image).Dispose(); cpu.Encode(oracles[0].Image).Dispose();   // pipelines, page-in
        var times = oracles.ToDictionary(o => o.Name, _ => (Vk: new List<double>(), Gpu: new List<double>(), Cpu: new List<double>()));
        for (int r = 0; r < rounds; r++)
            foreach (var o in oracles)
            {
                var sw = Stopwatch.StartNew(); vk.Encode(o.Image).Dispose(); times[o.Name].Vk.Add(sw.Elapsed.TotalMilliseconds);
                times[o.Name].Gpu.Add(vk.LastGpuSeconds * 1000);
                if (r >= 3) continue;                                                    // the CPU arm is slow and steady: three rounds
                sw.Restart(); cpu.Encode(o.Image).Dispose(); times[o.Name].Cpu.Add(sw.Elapsed.TotalMilliseconds);
            }
        static string R(List<double> t) { t.Sort(); return $"median {t[t.Count / 2]:F0} ms ({t[0]:F0}..{t[^1]:F0}, n={t.Count})"; }
        foreach (var o in oracles)
        {
            vk.Encode(o.Image).Dispose();
            _out.WriteLine($"{o.Name} ({o.ImageTokens} tokens): Vulkan {R(times[o.Name].Vk)}, of it GPU {R(times[o.Name].Gpu)}; CPU {R(times[o.Name].Cpu)}; Vulkan scratch {vk.LastPeakScratchBytes / 1048576.0:F1} MiB");
        }
        _out.WriteLine($"patch + position tables: F32 -> F16 conversion {vk.TableConvertSeconds * 1000:F1} ms at load; converted on the device {vk.DeviceConvertedTableBytes:N0} B; vectors stored {vk.VectorPrecision}");
        _out.WriteLine($"Vulkan weights {vk.WeightBytes / 1048576.0:F1} MiB (without a host copy {vk.ImportedWeightBytes / 1048576.0:F1} MiB, staged {vk.StagedWeightBytes / 1048576.0:F1} MiB); "
            + $"cooperative matrix {vk.UsesCooperativeMatrix}");
    }
}
