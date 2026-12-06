using DotLLM.Vulkan.Kernels;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>One CPU-oracle + Vulkan model pair loaded from the same random-weight checkpoint.</summary>
internal sealed unsafe class Q4eRig : IDisposable
{
    private readonly string _dir = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "dotllm-q4e-vk-" + Guid.NewGuid().ToString("N"));
    private readonly GgufFile _cpuGguf, _vkGguf;
    public ModelConfig Config { get; }
    public Qwen4ExpTransformerModel Cpu { get; }
    public VulkanDevice Device { get; }
    public VulkanQwen4ExpTransformerModel Vk { get; }
    public string FilePath { get; }

    public Q4eRig(byte[] gguf, string spvDir)
    {
        Directory.CreateDirectory(_dir);
        FilePath = System.IO.Path.Combine(_dir, "q4e.gguf");
        File.WriteAllBytes(FilePath, gguf);
        var (cpu, cg, config) = ModelLoader.LoadFromGguf(FilePath);
        _cpuGguf = cg; Cpu = (Qwen4ExpTransformerModel)cpu; Config = config;
        _vkGguf = GgufFile.Open(FilePath);
        Device = VulkanDevice.Create();
        Vk = VulkanQwen4ExpTransformerModel.BuildFromGguf(Device, _vkGguf, GgufModelConfigExtractor.Extract(_vkGguf.Metadata), spvDir);
    }

    public static float[] Row(ITensor t, int row)
    {
        int v = t.Shape[1];
        return new ReadOnlySpan<float>((void*)(t.DataPointer + (nint)((long)row * v * 4)), v).ToArray();
    }

    public void Dispose()
    {
        Vk.Dispose(); Device.Dispose(); Cpu.Dispose(); _cpuGguf.Dispose(); _vkGguf.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }
}

/// <summary>
/// Whole-model parity of the Vulkan Qwen4-Exp forward (#818 V1) against the CPU oracle <c>Qwen4ExpTransformerModel</c> (#816), which is
/// itself HF-validated. Random-weight checkpoints, never the real file (not yet available): degenerate-shape-proof geometry (2 GDN key
/// heads vs 4 value heads, 4 query heads over 2 KV heads, 3 indexer heads), a 512-expert top-10 router variant, and quantised variants
/// that mirror the real file's mix (Q8_0 projections, Q8_0 / Q5_1 expert banks that take the F32-widened fallback, BF16 indexer, F16
/// table; and a 256-wide geometry whose Q4_K / Q5_K banks take the resident MMVQ / grouped-coopmat kernels).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpParityTests
{
    private readonly ITestOutputHelper _out;
    public VulkanQwen4ExpParityTests(ITestOutputHelper output) => _out = output;

    public static IEnumerable<object[]> Variants() =>
    [
        ["tiny-f32", 0],
        ["tiny-q8q51", 1],
        ["e512-f32", 2],
        ["e512-q8q51", 3],
        ["kq256-kquant", 4],
        ["kq256-f32", 5],
        ["hd256-f32", 6],       // the released attention geometry: head_dim 256, 64 rotary dims, 4 query heads over 2 KV heads
        ["hd256-q8q51", 7],
        // #849: the real file's mix (Q4_K gate/up + Q5_1 / Q8_0 down experts), now resident. Inter 640 is not a multiple of 256; 96 is not a
        // multiple of 64 (grouped prefill must fall back); 512 experts / top-10 with 640-wide experts is the released router shape.
        ["inter640-q4k-q51", 8],
        ["inter640-q4k-q80", 9],
        ["inter96-q4k-q51", 10],
        ["e512x640-q4k-q51", 11],
        // #823: the UD-IQ4_XS mix (IQ3_S / IQ4_XS gate+up, IQ4_NL down) with random IQ blocks; hidden 256 = one super-block per gate/up row.
        ["inter640-iq3s-iq4nl", 12],
        ["inter640-iq4xs-iq4nl", 13],
        ["e512x640-iq3s-iq4nl", 14],
        // ISTA GSQ-RCO mixes: IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS gate+up with upstream Q2_0 down banks (hidden 256, expert 640 = 10 Q2_0 blocks).
        ["inter640-iq2xxs-q20", 15],
        ["inter640-iq2xs-q20", 16],
        ["inter640-iq2s-q20", 17],
        ["inter640-iq3xxs-q20", 18],
        ["inter640-iq1m-q20", 19],
        ["inter640-hc-bf16", 20],
        // #2229: Qwen4-35B-A3B structure at test width (16 heads over 2 KV heads of 256, 16 GDN key heads x 128 over 32 value heads, rope 64 [11,11,10,0], 16-head PLE row 128, indexer 4x128).
        ["q35b-shaped-f32", 21],
        // #2239 V1: the 35B file's layers 0-7 (IQ4_XS gate/up + Q5_K down), 512-wide experts so the down bank has two super-blocks per row.
        ["inter512-iq4xs-q5k", 22],
        ["inter512-iq4xs-q5k-grq8", 23],
    ];

    internal static byte[] Build(int variant) => variant switch
    {
        0 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Tiny, Q4eQuant.F32),
        1 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Tiny, Q4eQuant.Q8Q51),
        2 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Experts512, Q4eQuant.F32),
        3 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Experts512, Q4eQuant.Q8Q51),
        4 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.KQuant256, Q4eQuant.KQuant),
        5 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.KQuant256, Q4eQuant.F32),
        6 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Hd256, Q4eQuant.F32),
        7 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Hd256, Q4eQuant.Q8Q51),
        8 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Inter640, Q4eQuant.RealMixQ51),
        9 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Inter640, Q4eQuant.RealMixQ80),
        10 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Inter96, Q4eQuant.RealMixQ51),
        11 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Real512x640, Q4eQuant.RealMixQ51),
        12 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Inter640, Q4eQuant.RealMixIq4Xs),
        13 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Inter640, Q4eQuant.RealMixIq4XsGate),
        14 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Real512x640, Q4eQuant.RealMixIq4Xs),
        15 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Inter640, Q4eQuant.IstaMix(QuantizationType.IQ2_XXS, QuantizationType.Q2_0)),
        16 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Inter640, Q4eQuant.IstaMix(QuantizationType.IQ2_XS, QuantizationType.Q2_0)),
        17 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Inter640, Q4eQuant.IstaMix(QuantizationType.IQ2_S, QuantizationType.Q2_0)),
        18 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Inter640, Q4eQuant.IstaMix(QuantizationType.IQ3_XXS, QuantizationType.Q2_0)),
        19 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Inter640, Q4eQuant.IstaMix(QuantizationType.IQ1_M, QuantizationType.Q2_0)),
        20 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Inter640, Q4eQuant.HcBf16),
        21 => SyntheticQwen4ExpGguf.Build35BShaped(),
        22 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Inter512, Q4eQuant.ClassA),
        23 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Inter512, Q4eQuant.ClassAGrQ8),
        _ => throw new ArgumentOutOfRangeException(nameof(variant)),
    };

    internal static bool IsQuantised(int variant) => variant is 1 or 3 or 4 or 7 or 8 or 9 or 10 or 11 or 12 or 13 or 14 or 15 or 16 or 17 or 18 or 19 or 20 or 22 or 23;

    internal static int[] Ids(int count, int vocab, int seed = 7)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => rng.Next(0, vocab)).ToArray();
    }

    internal static (double RelL2, double Kl, bool Top1) Compare(float[] reference, float[] actual)
    {
        Assert.Equal(reference.Length, actual.Length);
        double num = 0, den = 0;
        for (int i = 0; i < reference.Length; i++) { double d = reference[i] - actual[i]; num += d * d; den += (double)reference[i] * reference[i]; }
        return (Math.Sqrt(num / Math.Max(den, 1e-30)), Kl(reference, actual), Argmax(reference) == Argmax(actual));
    }

    private static int Argmax(float[] v) { int b = 0; for (int i = 1; i < v.Length; i++) if (v[i] > v[b]) b = i; return b; }

    private static double Kl(float[] p, float[] q)
    {
        double[] lp = LogSoftmax(p), lq = LogSoftmax(q);
        double kl = 0;
        for (int i = 0; i < p.Length; i++) kl += Math.Exp(lp[i]) * (lp[i] - lq[i]);
        return kl;
    }

    private static double[] LogSoftmax(float[] x)
    {
        double max = x.Max(), sum = 0;
        foreach (float v in x) sum += Math.Exp(v - max);
        double lse = max + Math.Log(sum);
        return x.Select(v => v - lse).ToArray();
    }

    [SkippableTheory]
    [MemberData(nameof(Variants))]
    public void Prefill_MatchesOracle_PerLayerAndLogits(string name, int variant)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Q4eRig(Build(variant), spvDir);
        int T = 40;
        var ids = Ids(T, rig.Config.VocabSize);
        var pos = Enumerable.Range(0, T).ToArray();

        var cpuTrace = new Dictionary<string, float[]>();
        rig.Cpu.Trace = (n, d, r, c) => cpuTrace[n] = d.ToArray();
        var vkTrace = new Dictionary<string, float[]>();
        rig.Vk.Trace = (n, d, r, c) => vkTrace[n] = d;

        var cpuLogits = Q4eRig.Row(rig.Cpu.Forward(ids, pos, -1), T - 1);
        var vkLogits = Q4eRig.Row(rig.Vk.Forward(ids, pos, -1), 0);

        bool quant = IsQuantised(variant);
        // #1351: kq256-kquant is the only variant whose geometry (Q4_K gate/up/down, interm % 256 == 0) takes the grouped dp4a MMQ prefill arm. A missing barrier after the MMQ
        // down (merge slip bcfb6804) put its layers at 5.8e-2 / 9.4e-2 - inside the loose 0.08 quantised bound at layer 0 - while the healthy arm sits at <= 1e-2.
        double layerTol = variant is 4 or 22 ? 0.02 : quant ? 0.08 : 3e-3;   // 22 (#2239): a wrong tile-list row tile / dropped barrier hides under 0.08
        for (int il = 0; il < rig.Config.NumLayers; il++)
        {
            var a = cpuTrace[$"blk.{il}.l_out"]; var b = vkTrace[$"blk.{il}.l_out"];
            double num = 0, den = 0;
            for (int i = 0; i < a.Length; i++) { double d = a[i] - b[i]; num += d * d; den += (double)a[i] * a[i]; }
            double rel = Math.Sqrt(num / den);
            _out.WriteLine($"{name} layer {il}: relL2 = {rel:E3}");
            Assert.True(rel < layerTol, $"{name} layer {il} residual relL2 {rel:E3} >= {layerTol}");
        }
        if (variant == 4)
            Assert.True(rig.Vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedMmqPrefill) > 0, "kq256-kquant never took the grouped MMQ prefill arm - the guard above is inert");
        var (rl2, kl, top1) = Compare(cpuLogits, vkLogits);
        _out.WriteLine($"{name} first-token logits: relL2 = {rl2:E3}, KL = {kl:E3}, top1 agree = {top1}");
        Assert.True(kl < (quant ? 0.02 : 1e-4), $"{name}: KL {kl:E3}");
        Assert.True(rl2 < (quant ? 0.08 : 3e-3), $"{name}: logits relL2 {rl2:E3}");
    }

    [SkippableTheory]
    [MemberData(nameof(Variants))]
    public void GreedyDecode_FollowsOracle(string name, int variant)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Q4eRig(Build(variant), spvDir);
        int prompt = 24, steps = 24;
        var ids = Ids(prompt, rig.Config.VocabSize, seed: 11);
        var cpuLogits = Q4eRig.Row(rig.Cpu.Forward(ids, Enumerable.Range(0, prompt).ToArray(), -1), prompt - 1);
        var vkLogits = Q4eRig.Row(rig.Vk.Forward(ids, Enumerable.Range(0, prompt).ToArray(), -1), 0);

        int agree = 0; double worstKl = 0, worstRel = 0;
        for (int s = 0; s < steps; s++)
        {
            var (rl2, kl, top1) = Compare(cpuLogits, vkLogits);
            if (top1) agree++;
            worstKl = Math.Max(worstKl, kl); worstRel = Math.Max(worstRel, rl2);
            int next = Array.IndexOf(cpuLogits, cpuLogits.Max());       // the ORACLE drives both, so the trajectories cannot drift apart
            int p = prompt + s;
            cpuLogits = Q4eRig.Row(rig.Cpu.Forward([next], [p], -1), 0);
            vkLogits = Q4eRig.Row(rig.Vk.Forward([next], [p], -1), 0);
        }
        _out.WriteLine($"{name}: {agree}/{steps} argmax agree, worst KL {worstKl:E3}, worst relL2 {worstRel:E3}");
        bool quant = IsQuantised(variant);
        Assert.True(worstKl < (quant ? 0.05 : 1e-3), $"{name}: worst KL {worstKl:E3}");
        Assert.True(agree >= (quant ? steps * 3 / 4 : steps - 1), $"{name}: only {agree}/{steps} greedy tokens agree");
    }

    [SkippableTheory]
    [InlineData(1)]
    [InlineData(5)]
    [InlineData(17)]
    public void ChunkedPrefill_EqualsSingleShot_OnVulkan(int chunk)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Q4eRig(Build(0), spvDir);
        int T = 36;
        var ids = Ids(T, rig.Config.VocabSize, seed: 3);
        var whole = Q4eRig.Row(rig.Vk.Forward(ids, Enumerable.Range(0, T).ToArray(), -1), 0);

        using var state = rig.Vk.CreateState();
        float[] last = [];
        for (int i = 0; i < T; i += chunk)
        {
            int n = Math.Min(chunk, T - i);
            last = Q4eRig.Row(rig.Vk.Forward(ids.AsSpan(i, n), Enumerable.Range(i, n).ToArray(), -1, state), 0);
        }
        var (rl2, kl, _) = Compare(whole, last);
        _out.WriteLine($"chunk {chunk}: relL2 = {rl2:E3}, KL = {kl:E3}");
        Assert.True(rl2 < 2e-3, $"chunked({chunk}) diverges from single shot: relL2 {rl2:E3}");
    }

    private static float[] Decode(Q4eRig rig, int[] ids, int steps, out float[] prefill)
    {
        int T = ids.Length;
        prefill = Q4eRig.Row(rig.Vk.Forward(ids, Enumerable.Range(0, T).ToArray(), -1), 0);
        float[] last = prefill;
        for (int s = 0; s < steps; s++)
        {
            int next = Array.IndexOf(last, last.Max());
            last = Q4eRig.Row(rig.Vk.Forward([next], [T + s], -1), 0);
        }
        return last;
    }

    /// <summary>
    /// #849: the legacy-quant (Q5_1 / Q8_0) down banks stay PACKED on the device (no F32 expansion) and the layer takes the legacy MMVQ decode and
    /// grouped coopmat prefill arms. Proven two ways, per the "prove a fast path ran" rule: the record-time branch counters, and a perturbation -
    /// disabling the MMVQ / grouped kernels (same resident banks, scalar F32-in path) must change the logits (int8-activation / f16-tile rounding
    /// differ) while both stay oracle-close.
    /// </summary>
    [SkippableTheory]
    [InlineData(8, QuantizationType.Q5_1, true)]
    [InlineData(9, QuantizationType.Q8_0, true)]
    [InlineData(10, QuantizationType.Q5_1, false)]    // inter 96: MMVQ yes (K % 32), grouped no (K % 64)
    public void LegacyDownBanks_AreResident_AndTakeTheFastArms(int variant, QuantizationType down, bool groupedExpected)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        int T = 40;
        var ids = Ids(T, 128, seed: 21);
        float[] cpuPrefill, fastPrefill, fastDecode, slowPrefill, slowDecode;
        using (var rig = new Q4eRig(Build(variant), spvDir))
        {
            Skip.If(groupedExpected && !(rig.Device.HasCooperativeMatrix && rig.Device.SubgroupSize == 64), "the grouped coopmat arm needs VK_KHR_cooperative_matrix and wave64 (absent on Intel Arc)");
            Assert.All(rig.Vk.ExpertBankDeviceTypes, t =>
            {
                Assert.Equal(QuantizationType.Q4_K, t.Gate);
                Assert.Equal(down, t.Down);          // NOT F32: no expansion
                Assert.Equal(QuantizationType.Q4_K, t.Up);
            });
            cpuPrefill = Q4eRig.Row(rig.Cpu.Forward(ids, Enumerable.Range(0, T).ToArray(), -1), T - 1);
            fastDecode = Decode(rig, ids, 3, out fastPrefill);
            Assert.True(rig.Vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.MmvqLegacyDown) > 0, "legacy MMVQ down arm never recorded");
            long grouped = rig.Vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedLegacyDown);
            if (groupedExpected) Assert.True(grouped > 0, "grouped legacy down arm never recorded");
            else Assert.Equal(0, grouped);
        }
        string[] vars = ["DOTLLM_VK_MOE_MMVQ", "DOTLLM_VK_MOE_GROUPED", "DOTLLM_VK_MOE_INDEXED_MMQ"];
        string?[] prior = vars.Select(Environment.GetEnvironmentVariable).ToArray();
        try
        {
            foreach (var v in vars) Environment.SetEnvironmentVariable(v, "0");
            using var rig = new Q4eRig(Build(variant), spvDir);
            Assert.All(rig.Vk.ExpertBankDeviceTypes, t => Assert.Equal(down, t.Down));   // same residency, scalar kernels
            slowDecode = Decode(rig, ids, 3, out slowPrefill);
            Assert.Equal(0, rig.Vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.MmvqLegacyDown));
        }
        finally
        {
            for (int i = 0; i < vars.Length; i++) Environment.SetEnvironmentVariable(vars[i], prior[i]);
        }
        var (fastRel, fastKl, _) = Compare(cpuPrefill, fastPrefill);
        var (slowRel, slowKl, _) = Compare(cpuPrefill, slowPrefill);
        var (armRel, _, _) = Compare(slowDecode, fastDecode);
        var (armPre, _, _) = Compare(slowPrefill, fastPrefill);
        _out.WriteLine($"variant {variant} ({down}): fast vs CPU relL2 {fastRel:E3} KL {fastKl:E3}; scalar vs CPU relL2 {slowRel:E3} KL {slowKl:E3}; fast vs scalar prefill {armPre:E3}, decode {armRel:E3}");
        Assert.True(fastRel < 0.08 && fastKl < 0.02, $"fast arms off the oracle: relL2 {fastRel:E3}, KL {fastKl:E3}");
        Assert.True(slowRel < 0.08 && slowKl < 0.02, $"scalar arms off the oracle: relL2 {slowRel:E3}, KL {slowKl:E3}");
        Assert.True(armPre > 0 || armRel > 0, "perturbation inert: the fast arms produced bit-identical logits to the scalar kernels, so they did not run");
    }

    /// <summary>
    /// #2239 V1: layers 0-7 of the 35B file (IQ4_XS gate/up + Q5_K down) take the GROUPED prefill path in BOTH activation variants. Before this change the layer
    /// fell off it (<c>GroupedKernelsFit</c> wanted a 16-row Q5_K down and got the wave64 32-row <c>m64r2</c> kernel): gate/up ran <c>IqMmvqGateUp</c> and the down
    /// bank the indexed Q5_K MMQ over every expanded row. Proven by the record-time counters (the old selection fails the counter asserts) and by an oracle compare.
    /// <c>q8</c> = dp4a grouped MMQ on Q8_1 activations (default); <c>f16</c> = the f16 cooperative-matrix IQ4_XS kernel + the 16-row Q5_K twin.
    /// </summary>
    [SkippableTheory]
    [InlineData("q8")]
    [InlineData("f16")]
    [InlineData("off")]
    public void ClassA_IqGateUpQ5KDown_TakesTheGroupedPrefillPath(string act)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var prior = VulkanQwen3MoeHybridTransformerModel.ClassAModeSetting;
        try
        {
            VulkanQwen3MoeHybridTransformerModel.ClassAModeSetting = VulkanQwen3MoeHybridTransformerModel.ParseClassA(act);
            using var rig = new Q4eRig(Build(22), spvDir);
            Skip.IfNot(rig.Device.HasCooperativeMatrix && rig.Device.SubgroupSize == 64, "the grouped coopmat arm needs VK_KHR_cooperative_matrix and wave64");
            Assert.All(rig.Vk.ExpertBankDeviceTypes, t =>
            {
                Assert.Equal(QuantizationType.IQ4_XS, t.Gate);
                Assert.Equal(QuantizationType.Q5_K, t.Down);
            });
            int T = 160;   // 16 experts x top-4: ~40 rows per expert, so every expert straddles the 16/32-row tile edge (a wrong row tile would drop rows)
            var ids = Ids(T, rig.Config.VocabSize, seed: 31);
            var pos = Enumerable.Range(0, T).ToArray();
            var cpuTrace = new Dictionary<string, float[]>();
            rig.Cpu.Trace = (n, d, r, c) => cpuTrace[n] = d.ToArray();
            var vkTrace = new Dictionary<string, float[]>();
            rig.Vk.Trace = (n, d, r, c) => vkTrace[n] = d;
            var cpu = Q4eRig.Row(rig.Cpu.Forward(ids, pos, -1), T - 1);
            var before = Enum.GetValues<VulkanQwen3MoeHybridTransformerModel.MoePath>().ToDictionary(p => p, p => rig.Vk.MoePathCount(p));
            var vk = Q4eRig.Row(rig.Vk.Forward(ids, pos, -1), 0);
            long D(VulkanQwen3MoeHybridTransformerModel.MoePath p) => rig.Vk.MoePathCount(p) - before[p];
            int layers = rig.Vk.ExpertBankDeviceTypes.Count;
            var P = VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedPrefill;
            if (act == "off")
            {
                // The old selection (the mutant the other arms must fail against): nothing grouped, IQ gate/up on MMVQ, down on the indexed Q5_K MMQ.
                Assert.Equal(0, D(P));
                Assert.Equal(layers, D(VulkanQwen3MoeHybridTransformerModel.MoePath.IqMmvqGateUp));
                Assert.Equal(layers, D(VulkanQwen3MoeHybridTransformerModel.MoePath.IndexedMmqDown));
            }
            else
            {
                Assert.Equal(layers, D(P));   // every MoE layer grouped
                Assert.Equal(0, D(VulkanQwen3MoeHybridTransformerModel.MoePath.IqMmvqGateUp));
                Assert.Equal(0, D(VulkanQwen3MoeHybridTransformerModel.MoePath.IndexedMmqDown));
                if (act == "q8")
                {
                    Assert.Equal(layers, D(VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedIqMmq));
                    Assert.Equal(layers, D(VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedMmqPrefill));
                    Assert.Equal(0, D(VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedIqGateUp));
                }
                else
                {
                    Assert.Equal(layers, D(VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedIqGateUp));
                    Assert.Equal(0, D(VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedIqMmq));
                    Assert.Equal(0, D(VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedMmqPrefill));
                }
            }
            for (int il = 0; il < rig.Config.NumLayers; il++)
            {
                var a = cpuTrace[$"blk.{il}.l_out"]; var b = vkTrace[$"blk.{il}.l_out"];
                double num = 0, den = 0;
                for (int i = 0; i < a.Length; i++) { double d = a[i] - b[i]; num += d * d; den += (double)a[i] * a[i]; }
                double lrel = Math.Sqrt(num / den);
                _out.WriteLine($"class A [{act}] layer {il}: relL2 = {lrel:E3} over all {T} rows");
                Assert.True(lrel < 0.02, $"class A [{act}] layer {il} residual relL2 {lrel:E3} >= 0.02");
            }
            var (rel, kl, _) = Compare(cpu, vk);
            _out.WriteLine($"class A [{act}]: logits relL2 {rel:E3} KL {kl:E3} vs the CPU oracle");
            Assert.True(rel < 0.08 && kl < 0.02, $"class A [{act}] off the oracle: relL2 {rel:E3}, KL {kl:E3}");
        }
        finally { VulkanQwen3MoeHybridTransformerModel.ClassAModeSetting = prior; }
    }

    /// <summary>
    /// #2239 V4: a long prefill's half-layer boundaries submit WITHOUT a host wait (pipelined ring of fenced command buffers). Same queue, same
    /// barriers, so the logits must be BIT-IDENTICAL to the old submit-and-wait split (depth 0) and to one unsplit command buffer, at every ring
    /// depth, including depth 1 (the ring is full after every split, so every boundary retires the previous half). The counter proves the
    /// pipelined split actually ran (2 boundaries per layer). Variant 22 (grouped MMQ MoE, 160 rows) and 4 (K-quant banks) cover both MoE arms.
    /// <para>
    /// The LAST command buffer of a forward holds only the head, which reads <c>_res</c>; every arm uses the same ids on the same rig, so without
    /// a reset a mutant that drops the earlier submissions still reads the PREVIOUS arm's residual and passes. Each arm therefore runs after a
    /// forward on DIFFERENT ids (the poison) that overwrites <c>_res</c> and the logits scratch; a control asserts that poison forward really
    /// produces different logits, so the poison cannot be inert.
    /// </para>
    /// </summary>
    [SkippableTheory]
    [InlineData(22, 160)]
    [InlineData(4, 96)]
    public void PipelinedHalfLayerSplits_AreBitIdenticalToSubmitAndWait(int variant, int T)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        int priorDepth = VulkanQwen4ExpTransformerModel.PipelinedSplitDepth, priorSplit = VulkanQwen4ExpTransformerModel.SplitAbove;
        bool priorDefer = VulkanQwen4ExpTransformerModel.PleDeferGather;
        try
        {
            VulkanQwen4ExpTransformerModel.PleDeferGather = false;
            using var rig = new Q4eRig(Build(variant), spvDir);
            var ids = Ids(T, rig.Config.VocabSize, seed: 41);
            var other = Ids(T, rig.Config.VocabSize, seed: 977);
            var pos = Enumerable.Range(0, T).ToArray();
            float[] Forward(int[] tokens, int depth, int splitAbove, out long splits)
            {
                VulkanQwen4ExpTransformerModel.PipelinedSplitDepth = depth;
                VulkanQwen4ExpTransformerModel.SplitAbove = splitAbove;
                long s0 = rig.Vk.PipelinedHalfSplits;
                var r = Q4eRig.Row(rig.Vk.Forward(tokens, pos, -1), 0);
                splits = rig.Vk.PipelinedHalfSplits - s0;
                return r;
            }
            float[] Run(int depth, int splitAbove, out long splits)
            {
                Forward(other, 0, 1000000, out _);   // poison: overwrites _res and the logits scratch with a different sequence's values
                return Forward(ids, depth, splitAbove, out splits);
            }
            var poison = Forward(other, 0, 1000000, out _);
            var waited = Run(0, 16, out long w0);
            var one = Run(3, 1000000, out long w1);
            var d3 = Run(3, 16, out long s3);
            var d1 = Run(1, 16, out long s1);
            var d3b = Run(3, 16, out _);
            Assert.Equal(0, w0);
            Assert.Equal(0, w1);
            Assert.Equal(2L * rig.Config.NumLayers, s3);
            Assert.Equal(2L * rig.Config.NumLayers, s1);
            void Same(float[] a, float[] b, string what)
            {
                for (int i = 0; i < a.Length; i++)
                    Assert.True(BitConverter.SingleToInt32Bits(a[i]) == BitConverter.SingleToInt32Bits(b[i]), $"{what}: logit {i} {a[i]:G9} vs {b[i]:G9}");
            }
            // Control: the poison forward must disagree with the arms, else a dropped submission could still pass.
            Assert.True(Enumerable.Range(0, waited.Length).Any(i => BitConverter.SingleToInt32Bits(poison[i]) != BitConverter.SingleToInt32Bits(waited[i])),
                "the poison forward produced the same logits as the measured ids: it cannot expose a dropped submission");
            Same(waited, one, "submit-and-wait split vs one command buffer");
            Same(waited, d3, "pipelined depth 3");
            Same(waited, d1, "pipelined depth 1");
            Same(waited, d3b, "pipelined depth 3, repeat");
            Assert.Contains(waited, x => x != 0f);

            // #2239 split-gap: the PLE gather + projections deferred to the PLE layer (the GPU runs the layers before it meanwhile) must be
            // bit-identical to the gather-first order, at depth 3 and depth 1, and must have actually run (the fixture's PLE is on layer 1).
            Assert.Equal(0, rig.Vk.PleDeferredGathers);
            VulkanQwen4ExpTransformerModel.PleDeferGather = true;
            long g0 = rig.Vk.PleDeferredGathers;
            // Run() poisons first (one unsplit forward over DIFFERENT ids, so never deferred), so projections left over in the PLE scratch (a
            // deferred projection that was skipped, recorded after the host step, or fed a stale gather) cannot reproduce the reference by accident.
            var deferred3 = Run(3, 16, out _);
            var deferred1 = Run(1, 16, out _);
            var deferredWaited = Run(0, 16, out _);   // depth 0 (submit-and-wait splits) keeps the gather-first order
            Assert.Equal(2, rig.Vk.PleDeferredGathers - g0);
            Same(waited, deferred3, "deferred PLE gather, depth 3");
            Same(waited, deferred1, "deferred PLE gather, depth 1");
            Same(waited, deferredWaited, "deferred PLE gather switch with depth 0");
        }
        finally
        {
            VulkanQwen4ExpTransformerModel.PipelinedSplitDepth = priorDepth;
            VulkanQwen4ExpTransformerModel.SplitAbove = priorSplit;
            VulkanQwen4ExpTransformerModel.PleDeferGather = priorDefer;
        }
    }

    /// <summary>
    /// #2239 P3/D3: the host PLE step overlapped with the recording of the layers after it (<c>PleOverlap</c>) gives the inline step's logits bit for bit, on a
    /// short prefill, a run of consecutive 1-row decode steps with DIFFERENT tokens (a stale previous-token PLE or a wrong-row PLE changes the state the next
    /// step reads), a 3-row verify forward and a per-half-layer split prefill. Every arm runs after a poison forward on different ids; a control asserts the
    /// poison really changes the logits; the counter proves the overlapped path ran (and only in the overlap arm).
    /// </summary>
    [SkippableTheory]
    [InlineData(22)]
    [InlineData(4)]
    public void PleOverlap_IsBitIdenticalToInlineStep(int variant)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        bool prior = VulkanQwen4ExpTransformerModel.PleOverlap;
        int priorSplit = VulkanQwen4ExpTransformerModel.SplitAbove;
        try
        {
            using var rig = new Q4eRig(Build(variant), spvDir);
            int V = rig.Config.VocabSize;
            var poisonIds = Ids(40, V, seed: 977);
            var ids = Ids(40, V, seed: 41);
            List<float[]> Run(bool overlap, int splitAbove, out long overlapped)
            {
                VulkanQwen4ExpTransformerModel.PleOverlap = false;
                VulkanQwen4ExpTransformerModel.SplitAbove = 1000000;
                rig.Vk.Forward(poisonIds, Enumerable.Range(0, 40).ToArray(), -1);   // poison: different sequence, resets the state
                VulkanQwen4ExpTransformerModel.PleOverlap = overlap;
                VulkanQwen4ExpTransformerModel.SplitAbove = splitAbove;
                long o0 = rig.Vk.PleOverlapped;
                var outs = new List<float[]>();
                int pos = 0;
                void Step(int n)
                {
                    outs.Add(Q4eRig.Row(rig.Vk.Forward(ids.AsSpan(pos, n), Enumerable.Range(pos, n).ToArray(), -1), 0));
                    pos += n;
                }
                Step(17);                                   // prefill (split per half layer when splitAbove < 17)
                for (int i = 0; i < 4; i++) Step(1);        // consecutive decode steps, distinct tokens
                Step(3);                                    // MTP-style verify rows
                Step(1);
                overlapped = rig.Vk.PleOverlapped - o0;
                return outs;
            }
            foreach (int splitAbove in new[] { 1000000, 8 })
            {
                var inline = Run(false, splitAbove, out long n0);
                var over = Run(true, splitAbove, out long n1);
                var over2 = Run(true, splitAbove, out _);
                Assert.Equal(0, n0);
                Assert.Equal(7, n1);   // every forward (prefill, 4 decode, verify, decode) overlapped
                Assert.Equal(inline.Count, over.Count);
                for (int k = 0; k < inline.Count; k++)
                    for (int i = 0; i < inline[k].Length; i++)
                    {
                        Assert.True(BitConverter.SingleToInt32Bits(inline[k][i]) == BitConverter.SingleToInt32Bits(over[k][i]), $"splitAbove {splitAbove} step {k}: logit {i} {inline[k][i]:G9} vs {over[k][i]:G9}");
                        Assert.True(BitConverter.SingleToInt32Bits(inline[k][i]) == BitConverter.SingleToInt32Bits(over2[k][i]), $"splitAbove {splitAbove} repeat step {k}: logit {i}");
                    }
                Assert.Contains(inline[0], x => x != 0f);
                // Control: the decode steps really carry state (consecutive steps differ).
                Assert.NotEqual(inline[1], inline[2]);
            }
            VulkanQwen4ExpTransformerModel.PleOverlap = false;
            VulkanQwen4ExpTransformerModel.SplitAbove = 1000000;
            var poisonOnly = Q4eRig.Row(rig.Vk.Forward(poisonIds.AsSpan(0, 17), Enumerable.Range(0, 17).ToArray(), -1), 0);
            var idsOnly = Q4eRig.Row(rig.Vk.Forward(ids.AsSpan(0, 17), Enumerable.Range(0, 17).ToArray(), -1), 0);
            Assert.NotEqual(poisonOnly, idsOnly);
        }
        finally
        {
            VulkanQwen4ExpTransformerModel.PleOverlap = prior;
            VulkanQwen4ExpTransformerModel.SplitAbove = priorSplit;
        }
    }

    /// <summary>
    /// #2239 P2: row-blocked gated-residual reads (<c>GrRowBlock</c>) give the unblocked forward's logits bit for bit. Variant 23 carries the released
    /// file's Q8_0 GR down + inject, so the reads take the fused norm + inject arm (the only one that blocks); the counters prove the blocked path ran
    /// with the expected block count. The cases cover an exact split (256 / 128), a trailing partial block (160 / 64: 64 + 64 + 32) and a short tail
    /// folded into the last block (200 / 64: 64 + 64 + 72). Each arm runs after a forward over DIFFERENT ids with the GR scratch poisoned (NaN), so a
    /// block that is skipped or written at the wrong rows cannot pass on stale values (the #2245 lesson). At this geometry the gr.down split-K count is
    /// the same for every block size (so bit identity holds); on the real file it differs above 512 rows, which the KL gates cover.
    /// </summary>
    [SkippableTheory]
    [InlineData(160, 64, 3)]
    [InlineData(200, 64, 3)]
    [InlineData(256, 128, 2)]
    public void RowBlockedGrReads_AreBitIdenticalToUnblocked(int T, int block, int blocksPerRead)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        int prior = VulkanQwen4ExpTransformerModel.GrRowBlock;
        try
        {
            using var rig = new Q4eRig(Build(23), spvDir);
            var ids = Ids(T, rig.Config.VocabSize, seed: 2239);
            var other = Ids(T, rig.Config.VocabSize, seed: 977);
            var pos = Enumerable.Range(0, T).ToArray();
            float[] Forward(int[] tokens, int rowBlock, out long blockedReads, out long blocks)
            {
                VulkanQwen4ExpTransformerModel.GrRowBlock = rowBlock;
                long r0 = rig.Vk.GrBlockedReads, b0 = rig.Vk.GrRowBlocks;
                var r = Q4eRig.Row(rig.Vk.Forward(tokens, pos, -1), 0);
                blockedReads = rig.Vk.GrBlockedReads - r0;
                blocks = rig.Vk.GrRowBlocks - b0;
                return r;
            }
            float[] Run(int rowBlock, out long blockedReads, out long blocks)
            {
                Forward(other, 0, out _, out _);   // poison 1: a different sequence's values in _res, NormOutput, the gains and the logits
                rig.Vk.PoisonScratchForTest();      // poison 2: NaN in the GR scratch, so a skipped or misplaced block surfaces
                return Forward(ids, rowBlock, out blockedReads, out blocks);
            }
            var poison = Forward(other, 0, out _, out _);
            var plain = Run(0, out long plainBlocked, out _);
            var blocked = Run(block, out long reads, out long blocks);
            var plain2 = Run(0, out _, out _);
            var blocked2 = Run(block, out _, out _);
            Assert.Equal(0, plainBlocked);
            Assert.Equal(2L * rig.Config.NumLayers, reads);   // every token-mixer and MoE read of the prefill blocked (the 1-row head read does not)
            Assert.Equal(2L * rig.Config.NumLayers * blocksPerRead, blocks);
            void Same(float[] a, float[] b, string what)
            {
                for (int i = 0; i < a.Length; i++)
                    Assert.True(BitConverter.SingleToInt32Bits(a[i]) == BitConverter.SingleToInt32Bits(b[i]), $"{what}: logit {i} {a[i]:G9} vs {b[i]:G9}");
            }
            Assert.True(Enumerable.Range(0, plain.Length).Any(i => BitConverter.SingleToInt32Bits(poison[i]) != BitConverter.SingleToInt32Bits(plain[i])),
                "the poison forward produced the same logits as the measured ids: it cannot expose a skipped block");
            Assert.All(plain, x => Assert.True(float.IsFinite(x)));
            Same(plain, plain2, "unblocked, repeat");
            Same(plain, blocked, $"row blocks of {block}");
            Same(plain, blocked2, $"row blocks of {block}, repeat");
        }
        finally { VulkanQwen4ExpTransformerModel.GrRowBlock = prior; }
    }

    /// <summary>
    /// #2239 V4: a forward that throws between pipelined splits leaves up to <c>depth</c> submissions in flight. The NEXT forward must drain them
    /// (before <c>Q4EnsureCapacity</c> / descriptor-pool resets / buffer re-creation, which would free resources they still read) and then produce the
    /// exact logits of a clean run, with no fence left tracked. <c>OrphanDrains</c> proves the drain found leftovers (a build without the drain leaves it 0);
    /// the second forward is LONGER so the capacity-growth path runs against the aborted ring.
    /// </summary>
    [SkippableFact]
    public void AbortedPipelinedForward_IsDrained_AndTheNextForwardIsBitExact()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        int priorDepth = VulkanQwen4ExpTransformerModel.PipelinedSplitDepth, priorSplit = VulkanQwen4ExpTransformerModel.SplitAbove;
        try
        {
            using var rig = new Q4eRig(Build(22), spvDir);
            int T = 160, T2 = 192;
            var ids = Ids(T2, rig.Config.VocabSize, seed: 41);
            float[] Fwd(int t, int depth, VulkanQwen4ExpSequenceState? st = null)
            {
                VulkanQwen4ExpTransformerModel.PipelinedSplitDepth = depth;
                VulkanQwen4ExpTransformerModel.SplitAbove = 16;
                var tok = ids.AsSpan(0, t).ToArray();
                var pp = Enumerable.Range(0, t).ToArray();
                return Q4eRig.Row(st is null ? rig.Vk.Forward(tok, pp, -1) : rig.Vk.Forward(tok, pp, -1, st), 0);
            }
            var refShort = Fwd(T, 0);
            var refLong = Fwd(T2, 0);
            void Abort(int t, long afterSplit)
            {
                long s0 = rig.Vk.PipelinedHalfSplits;
                VulkanQwen4ExpTransformerModel.SplitFaultHook = n => { if (n == s0 + afterSplit) throw new InvalidOperationException("injected"); };
                try { Assert.Throws<InvalidOperationException>(() => Fwd(t, 3)); }
                finally { VulkanQwen4ExpTransformerModel.SplitFaultHook = null; }
                Assert.True(rig.Vk.InFlightSplits > 0, "the injected abort must leave pipelined submissions in flight, else this test checks nothing");
            }
            void Same(float[] a, float[] b, string what)
            {
                for (int i = 0; i < a.Length; i++)
                    Assert.True(BitConverter.SingleToInt32Bits(a[i]) == BitConverter.SingleToInt32Bits(b[i]), $"{what}: logit {i} {a[i]:G9} vs {b[i]:G9}");
            }
            Abort(T, 5);
            // Recovery 1: the model-owned state advanced during the aborted forward but its length did not, so the caller resets it. The reset runs
            // host-side against state the leftover submissions still write: it must drain them first.
            long drains = rig.Vk.OrphanDrains;
            rig.Vk.ResetSequenceState();
            Assert.True(rig.Vk.OrphanDrains > drains, "ResetSequenceState did not drain the leftover submissions");
            Assert.Equal(0, rig.Vk.InFlightSplits);
            Same(refShort, Fwd(T, 3), "same-length forward after an aborted pipelined forward");

            // Recovery 2: abort again, then run a LONGER forward on a fresh state: the entry drain must run before the scratch grows.
            Abort(T, 7);
            drains = rig.Vk.OrphanDrains;
            using var fresh = rig.Vk.CreateState();
            Same(refLong, Fwd(T2, 3, fresh), "longer forward (capacity growth) after an aborted pipelined forward");
            Assert.True(rig.Vk.OrphanDrains > drains, "the forward after the abort did not drain the leftover submissions");
            Assert.Equal(0, rig.Vk.InFlightSplits);
        }
        finally
        {
            VulkanQwen4ExpTransformerModel.SplitFaultHook = null;
            VulkanQwen4ExpTransformerModel.PipelinedSplitDepth = priorDepth;
            VulkanQwen4ExpTransformerModel.SplitAbove = priorSplit;
        }
    }

    /// <summary>
    /// #823: IQ3_S / IQ4_XS gate+up and IQ4_NL down banks stay PACKED on the device and take the indexed IQ MMVQ arms. Same proof style as the
    /// legacy-quant test: record-time branch counters plus a perturbation (DOTLLM_VK_IQ_RESIDENT=0 widens the banks to F32 and routes the scalar
    /// kernels; the logits must move, and both must stay oracle-close). Both gate/up and down are checked on 640-wide experts with 256 hidden.
    /// </summary>
    [SkippableTheory]
    [InlineData(12, QuantizationType.IQ3_S, QuantizationType.IQ4_NL)]
    [InlineData(13, QuantizationType.IQ4_XS, QuantizationType.IQ4_NL)]
    [InlineData(14, QuantizationType.IQ3_S, QuantizationType.IQ4_NL)]    // 512 experts, top-10
    [InlineData(15, QuantizationType.IQ2_XXS, QuantizationType.Q2_0)]
    [InlineData(16, QuantizationType.IQ2_XS, QuantizationType.Q2_0)]
    [InlineData(17, QuantizationType.IQ2_S, QuantizationType.Q2_0)]
    [InlineData(18, QuantizationType.IQ3_XXS, QuantizationType.Q2_0)]
    [InlineData(19, QuantizationType.IQ1_M, QuantizationType.Q2_0)]
    public void IqBanks_AreResident_AndTakeTheMmvqArms(int variant, QuantizationType gateUp, QuantizationType down)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        int T = 40;
        var ids = Ids(T, 128, seed: 21);
        float[] cpuPrefill, fastPrefill, fastDecode, slowPrefill, slowDecode;
        using (var rig = new Q4eRig(Build(variant), spvDir))
        {
            Skip.IfNot(rig.Device.HasIntegerDotProduct, "needs VK_KHR_shader_integer_dot_product");
            Assert.All(rig.Vk.ExpertBankDeviceTypes, t =>
            {
                Assert.Equal(gateUp, t.Gate);        // NOT F32: no expansion
                Assert.Equal(down, t.Down);
                Assert.Equal(gateUp, t.Up);
            });
            cpuPrefill = Q4eRig.Row(rig.Cpu.Forward(ids, Enumerable.Range(0, T).ToArray(), -1), T - 1);
            fastDecode = Decode(rig, ids, 3, out fastPrefill);
            Assert.True(rig.Vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.IqMmvqGateUp) > 0, "IQ MMVQ gate/up arm never recorded");
            Assert.True(rig.Vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.IqMmvqDown) > 0, "IQ MMVQ down arm never recorded");
            Assert.True(rig.Vk.MoeFusedLayers > 0, "the 1-token decode steps never took the fused qwen4exp MoE chain (#885) with IQ gate/up banks");
            // The 40-token prefill is above the grouped threshold: where coopmat + native wave64 exist, both banks must take the grouped arms.
            var gateIq = MoeIndexedMatmulIqMmvqKernel.FromQuantizationType(gateUp)!.Value;
            if (MoeGroupedMatmulIqCoopmatKernel.IsSupportedOn(rig.Device, spvDir, gateIq) && MoeGroupedMatmulIqCoopmatKernel.IsSupportedOn(rig.Device, spvDir, MoeIndexedMatmulIqMmvqKernel.FromQuantizationType(down)!.Value))
            {
                Assert.True(rig.Vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedIqGateUp) > 0, "grouped IQ gate/up arm never recorded");
                Assert.True(rig.Vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedIqDown) > 0, "grouped IQ down arm never recorded");
            }
        }
        string? prior = Environment.GetEnvironmentVariable("DOTLLM_VK_IQ_RESIDENT");
        try
        {
            Environment.SetEnvironmentVariable("DOTLLM_VK_IQ_RESIDENT", "0");
            using var rig = new Q4eRig(Build(variant), spvDir);
            Assert.All(rig.Vk.ExpertBankDeviceTypes, t => Assert.Equal(QuantizationType.F32, t.Down));   // widened: the scalar F32 path
            slowDecode = Decode(rig, ids, 3, out slowPrefill);
            Assert.Equal(0, rig.Vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.IqMmvqGateUp));
        }
        finally
        {
            Environment.SetEnvironmentVariable("DOTLLM_VK_IQ_RESIDENT", prior);
        }
        var (fastRel, fastKl, _) = Compare(cpuPrefill, fastPrefill);
        var (slowRel, slowKl, _) = Compare(cpuPrefill, slowPrefill);
        var (armRel, _, _) = Compare(slowDecode, fastDecode);
        var (armPre, _, _) = Compare(slowPrefill, fastPrefill);
        _out.WriteLine($"variant {variant} ({gateUp}/{down}): fast vs CPU relL2 {fastRel:E3} KL {fastKl:E3}; widened vs CPU relL2 {slowRel:E3} KL {slowKl:E3}; fast vs widened prefill {armPre:E3}, decode {armRel:E3}");
        Assert.True(fastRel < 0.08 && fastKl < 0.02, $"IQ MMVQ arms off the oracle: relL2 {fastRel:E3}, KL {fastKl:E3}");
        Assert.True(slowRel < 0.08 && slowKl < 0.02, $"widened arms off the oracle: relL2 {slowRel:E3}, KL {slowKl:E3}");
        Assert.True(armPre > 0 || armRel > 0, "perturbation inert: the resident IQ arms produced bit-identical logits to the widened path, so they did not run");
    }

    [SkippableFact]
    public void SyntheticFixture_MatchesOracle()
    {
        // The in-tree SyntheticQwen4ExpGguf (named by the issue): a different GQA ratio (2 query heads over 1 KV head) and a single GDN key
        // head, so it is the degenerate-shape arm next to the NK != NV rigs above - it must still agree.
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Q4eRig(SyntheticQwen4ExpGguf.Build(), spvDir);
        int V = rig.Config.VocabSize;
        Assert.Equal(11, rig.Vk.DenseContextLimit);   // indexer budget 8 + block 4 - 1
        var ids = Ids(7, V, seed: 5);
        var cpu = Q4eRig.Row(rig.Cpu.Forward(ids, Enumerable.Range(0, 7).ToArray(), -1), 6);
        var vk = Q4eRig.Row(rig.Vk.Forward(ids, Enumerable.Range(0, 7).ToArray(), -1), 0);
        var (rl2, kl, _) = Compare(cpu, vk);
        _out.WriteLine($"synthetic prefill: relL2 {rl2:E3}, KL {kl:E3}");
        Assert.True(rl2 < 3e-3);
        for (int s = 0; s < 4; s++)
        {
            int next = Array.IndexOf(cpu, cpu.Max());
            cpu = Q4eRig.Row(rig.Cpu.Forward([next], [7 + s], -1), 0);
            vk = Q4eRig.Row(rig.Vk.Forward([next], [7 + s], -1), 0);
            (rl2, kl, _) = Compare(cpu, vk);
            Assert.True(rl2 < 3e-3, $"synthetic decode step {s}: relL2 {rl2:E3}");
        }
    }
}
