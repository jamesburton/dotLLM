using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Edge0;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Edge0;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Edge0 (strata pack, latent MoE) on the CUDA Qwen4-Exp host (#2183) against the CPU model on a synthetic Edge0 folder (<see cref="Edge0ModelRig"/>: random skeleton with a BF16 router and a
/// Q8_0 shared expert, a pack with the real record layout, uneven D/U groups and a non-trivial column scale, an FP8 n-gram file). Three placements are covered: every layer's D / U on the
/// device, every layer on the host (<c>--cpu-moe</c>), and a mix (<c>--n-cpu-moe 2</c>); the per-layer tier counters check the plan was honoured, and each device-tier mutant (wrong D or U
/// group, dropped column scale, interchanged group sums, wrong tier) must be caught. Run on the RTX 3060 box (framework); each bound's comment records the measurement it was set from.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen4ExpEdge0Tests
{
    // Same bound families as CudaQwen4ExpParityTests (quantized fixtures: activation quantization of the CUDA paths against the CPU oracle's own). Tightened from measurements below.
    // Measured RTX 3060 (2026-12-05, c97d14ff6 + fixture): Reference prefill worst relL2 4.7e-2 .. 6.1e-2, KL 2.7e-3 .. 5.4e-3 over the three placements (every row 1.3e-2 .. 6.1e-2: the strong routed output amplifies
    // the CUDA paths' F16 / activation-quantization noise; host-all, whose MoE is the CPU arithmetic itself, is no better than device, so the D / U path adds none). Bounds ~2.5x relL2, ~4x KL.
    private const double RefRelL2 = 0.15, RefKl = 2e-2;
    private const double CompactRelL2 = 0.2, CompactKl = 2e-2;   // measured Compact: prefill relL2 6.4e-2 .. 7.4e-2, KL 5.3e-3 .. 5.4e-3; decode relL2 <= 4.0e-2, KL <= 2.1e-3
    // A mutant must move the logits by this much (measured: every mutant 0.89 .. 1.18 against a healthy 0.06; the column scale alone moves the CPU logits by relL2 0.9, Edge0ModelRigTests).
    private const double MutantRelL2 = 0.5;
    private const int Prefill = 37;
    private readonly ITestOutputHelper _out;

    public CudaQwen4ExpEdge0Tests(ITestOutputHelper output) => _out = output;

    private static CudaQwen3MoeHybridTransformerModel LoadCuda(Edge0ModelRig rig, string ptx, CudaQwen4ExpPrecision precision, MoeOffloadOptions? options, out GgufFile gguf)
    {
        gguf = GgufFile.Open(rig.SkeletonPath);
        try
        {
            var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            var (pack, ple) = Edge0Model.OpenSiblings(gguf, config);
            try { return CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(gguf, config, precision, 0, ptx, options, pack, ple); }
            catch { ple.Dispose(); pack.Dispose(); throw; }
        }
        catch { gguf.Dispose(); throw; }
    }

    private static float[] Row(ITensor t, int row) => Q4eCudaRig.Row(t, row);

    private static (double RelL2, double Kl) Worst(ITensor cpu, ITensor cuda, int rows)
    {
        double worstRel = 0, worstKl = 0;
        Assert.Equal(rows, cpu.Shape[0]); Assert.Equal(rows, cuda.Shape[0]);
        for (int r = 0; r < rows; r++)
        {
            var (rel, kl, _) = VulkanQwen4ExpParityTests.Compare(Row(cpu, r), Row(cuda, r));
            worstRel = Math.Max(worstRel, rel); worstKl = Math.Max(worstKl, kl);
        }
        return (worstRel, worstKl);
    }

    /// <summary>Placement named by the number of host-tier layers (of 4): 0 = every D / U on the device, 4 = <c>--cpu-moe</c>, 2 = <c>--n-cpu-moe 2</c>.</summary>
    private static MoeOffloadOptions? OptionsFor(int hostLayers) => hostLayers switch
    {
        0 => null,   // Auto: the synthetic model fits any card, so nothing is moved to the host
        4 => new MoeOffloadOptions { Mode = MoeOffloadMode.On },
        _ => new MoeOffloadOptions { CpuMoeLayers = hostLayers },
    };

    /// <summary>Throws (xunit) unless layer <c>l</c> ran on the host tier exactly when <c>l &lt; hostLayers</c> and on the device tier otherwise.</summary>
    private static void AssertPlacement(CudaQwen3MoeHybridTransformerModel model, int hostLayers)
    {
        var e0 = model.Edge0 ?? throw new Xunit.Sdk.XunitException("not an Edge0 model");
        Assert.Equal(hostLayers, Math.Min(e0.CpuLayers, e0.DeviceTierRuns.Length));
        for (int l = 0; l < e0.DeviceTierRuns.Length; l++)
        {
            if (l < hostLayers)
            {
                Assert.True(e0.HostTierRuns[l] > 0 && e0.DeviceTierRuns[l] == 0, $"layer {l} should run on the host tier (host {e0.HostTierRuns[l]}, device {e0.DeviceTierRuns[l]})");
                Assert.True(e0.D[l] == 0 && e0.U[l] == 0, $"host-tier layer {l} must not hold D / U on the device");
            }
            else
            {
                Assert.True(e0.DeviceTierRuns[l] > 0 && e0.HostTierRuns[l] == 0, $"layer {l} should run on the device tier (host {e0.HostTierRuns[l]}, device {e0.DeviceTierRuns[l]})");
                Assert.True(e0.D[l] != 0 && e0.U[l] != 0, $"device-tier layer {l} must hold D / U on the device");
            }
        }
    }

    public static IEnumerable<object[]> Placements() => [["device", 0], ["host-all", 4], ["mixed", 2]];

    /// <summary>Prefill (all rows) then single-token decode steps through the KV handle, both precision arms, against the CPU Edge0 model.</summary>
    [SkippableTheory]
    [MemberData(nameof(Placements))]
    public void PrefillThenDecode_MatchesCpuEdge0Model(string name, int hostLayers)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Edge0ModelRig();
        var (cpuModel, cpuGguf, config) = rig.LoadCpu();
        using var _g = cpuGguf;
        using var _m = (IDisposable)cpuModel;
        foreach (var precision in new[] { CudaQwen4ExpPrecision.Reference, CudaQwen4ExpPrecision.Compact })
        {
            using var cuda = LoadCuda(rig, ptx, precision, OptionsFor(hostLayers), out var cg);
            using var _cg = cg;
            var kv = cuda.CreateKvCache(config.MaxSequenceLength);
            int V = config.VocabSize, T = Prefill;
            var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 11);
            var pos = Enumerable.Range(0, T).ToArray();
            bool reference = precision == CudaQwen4ExpPrecision.Reference;
            double relBound = reference ? RefRelL2 : CompactRelL2, klBound = reference ? RefKl : CompactKl;
            cpuModel.ResetSequenceState();
            using (var c = cpuModel.Forward(ids, pos, -1))
            using (var g = cuda.Forward(ids, pos, -1, kv))
            {
                var (rel, kl) = Worst(c, g, T);
                _out.WriteLine($"{name} [{precision}] per-row relL2: " + string.Join(" ", Enumerable.Range(0, T).Select(r => VulkanQwen4ExpParityTests.Compare(Row(c, r), Row(g, r)).RelL2.ToString("E1", System.Globalization.CultureInfo.InvariantCulture))));
                _out.WriteLine($"{name} [{precision}] prefill T={T}: worst relL2 {rel:E3}, KL {kl:E3}");
                Assert.True(rel < relBound && kl < klBound, $"{name} [{precision}] prefill: relL2 {rel:E3} (bound {relBound:E1}), KL {kl:E3} (bound {klBound:E1})");
            }
            for (int step = 0; step < 4; step++)
            {
                int tok = (step * 5 + 1) % V, p = T + step;
                using var c = cpuModel.Forward([tok], [p], -1);
                using var g = cuda.Forward([tok], [p], -1, kv);
                var (rel, kl) = Worst(c, g, 1);
                _out.WriteLine($"{name} [{precision}] decode step {step}: relL2 {rel:E3}, KL {kl:E3}");
                Assert.True(rel < relBound && kl < klBound, $"{name} [{precision}] decode step {step}: relL2 {rel:E3}, KL {kl:E3}");
            }
            AssertPlacement(cuda, hostLayers);
            _out.WriteLine(cuda.MoeOffloadSummary ?? "(no placement summary)");
        }
    }

    /// <summary>
    /// Every device-tier mutant must move the logits by more than <see cref="MutantRelL2"/> (a wrong D or U group, a dropped 1/s, interchanged group sums), and the wrong-tier mutant, which is
    /// numerically identical to the right tier, must be caught by the placement assertion instead.
    /// </summary>
    [SkippableFact]
    public void Mutants_AreCaught()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Edge0ModelRig();
        var (cpuModel, cpuGguf, config) = rig.LoadCpu();
        using var _g = cpuGguf;
        using var _m = (IDisposable)cpuModel;
        int V = config.VocabSize, T = Prefill;
        var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 11);
        var pos = Enumerable.Range(0, T).ToArray();
        using var c = cpuModel.Forward(ids, pos, -1);
        foreach (var mutant in new[]
        {
            CudaQwen3MoeHybridTransformerModel.Edge0Mutant.WrongDGroup, CudaQwen3MoeHybridTransformerModel.Edge0Mutant.WrongUGroup,
            CudaQwen3MoeHybridTransformerModel.Edge0Mutant.NoColumnScale, CudaQwen3MoeHybridTransformerModel.Edge0Mutant.SwapGroupSums,
        })
        {
            using var cuda = LoadCuda(rig, ptx, CudaQwen4ExpPrecision.Reference, null, out var cg);
            using var _cg = cg;
            cuda.Edge0Mutation = mutant;
            using var g = cuda.Forward(ids, pos, -1, cuda.CreateKvCache(config.MaxSequenceLength));
            var (rel, kl) = Worst(c, g, T);
            _out.WriteLine($"mutant {mutant}: worst relL2 {rel:E3}, KL {kl:E3}");
            Assert.True(rel > MutantRelL2, $"mutant {mutant} survived: relL2 {rel:E3} is inside the healthy bound ({RefRelL2:E1}) neighbourhood");
        }

        using (var cuda = LoadCuda(rig, ptx, CudaQwen4ExpPrecision.Reference, null, out var cg))
        {
            using var _cg = cg;
            cuda.Edge0Mutation = CudaQwen3MoeHybridTransformerModel.Edge0Mutant.ForceHostTier;
            using var g = cuda.Forward(ids, pos, -1, cuda.CreateKvCache(config.MaxSequenceLength));
            var (rel, _) = Worst(c, g, T);
            _out.WriteLine($"mutant ForceHostTier: relL2 {rel:E3} (numerically the same arithmetic as the device tier)");
            Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertPlacement(cuda, 0));   // the plan said every layer on the device
        }
    }

    /// <summary>
    /// #2183 / #2185 / #2274: an Edge0 model takes no MTP head on CUDA (the head's latent MoE has no routed path on this host) and says so by name, whatever the PTX has; and the routed layer of
    /// every Edge0 MoE forward is the layer the caller passed (the trunk layers 0..N-1 in order), never ambient state.
    /// </summary>
    [SkippableFact]
    public void Edge0_RefusesMtpHeadByName_AndRoutedLayerIsTheLayerPassed()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Edge0ModelRig();
        using var cuda = LoadCuda(rig, ptx, CudaQwen4ExpPrecision.Reference, null, out var cg);
        using var _cg = cg;
        Assert.False(cuda.CanAttachMtpHead);
        Assert.Contains("Edge0", cuda.MtpHeadUnavailableReason, StringComparison.Ordinal);
        using var headFile = GgufFile.Open(rig.SkeletonPath);
        var ex = Assert.Throws<NotSupportedException>(() => cuda.AttachMtpHead(headFile));
        Assert.Contains("Edge0", ex.Message, StringComparison.Ordinal);
        Assert.False(cuda.HasMtpHead);

        var layers = new List<int>();
        cuda.Edge0RoutedLayerProbe = layers.Add;
        int T = 8;
        var ids = VulkanQwen4ExpParityTests.Ids(T, cuda.Config.VocabSize, seed: 3);
        using var _ = cuda.Forward(ids, Enumerable.Range(0, T).ToArray(), -1, cuda.CreateKvCache(cuda.Config.MaxSequenceLength));
        Assert.Equal(Enumerable.Range(0, cuda.Config.NumLayers), layers);
    }

    /// <summary>
    /// #2260: an adapter with a routed-expert target is refused whole, by name, before any device work; one with only Gated-DeltaNet targets is accepted and changes the logits (nothing dropped).
    /// </summary>
    [SkippableFact]
    public unsafe void Lora_ExpertSites_AreRefusedByName_NonMoeSitesStillApply()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Edge0ModelRig();
        using var cuda = LoadCuda(rig, ptx, CudaQwen4ExpPrecision.Reference, null, out var cg);
        using var _cg = cg;
        var cfg = cuda.Config;
        int hidden = cfg.HiddenSize, inter = cfg.Moe!.MoeIntermediateSize;
        var gdn = cfg.GdnConfig!.Value;
        int vDim = gdn.NVHead * gdn.DState;
        const int rank = 4;
        var rng = new Random(9);
        var owned = new List<LoraAdapter>();
        try
        {
            LoraAdapter Make(string name, params (int Layer, string Proj, int In, int Out)[] sites)
            {
                var ad = new LoraAdapter(name, rank, 4f, sites.Select(s => s.Proj).Distinct().ToList());
                foreach (var s in sites)
                {
                    nint a = LoraAdapter.AllocAligned(s.Out * rank), b = LoraAdapter.AllocAligned(rank * s.In);
                    var sa = new Span<float>((void*)a, s.Out * rank); var sb = new Span<float>((void*)b, rank * s.In);
                    for (int i = 0; i < sa.Length; i++) sa[i] = (float)(Half)((float)(rng.NextDouble() * 2 - 1) * 0.5f);
                    for (int i = 0; i < sb.Length; i++) sb[i] = (float)(Half)((float)(rng.NextDouble() * 2 - 1) * 0.1f);
                    ad.AddLayerWeights(s.Layer, s.Proj, new LoraLayerWeights(a, b, s.In, s.Out));
                }
                owned.Add(ad);
                return ad;
            }

            var withExpert = Make("with-expert", (1, "mlp.experts.3.gate_proj", hidden, inter), (0, "in_proj_z", hidden, vDim));
            var ex = Assert.Throws<LoraNotSupportedException>(() => cuda.RequireAdapterAcceptable(withExpert));
            Assert.Contains("mlp.experts.3.gate_proj", ex.Message);
            Assert.Contains("2260", ex.Message);
            var ids = VulkanQwen4ExpParityTests.Ids(8, cfg.VocabSize, seed: 3);
            var pos = Enumerable.Range(0, 8).ToArray();
            Assert.Throws<LoraNotSupportedException>(() => cuda.Forward(ids, pos, -1, null, withExpert));

            var gdnOnly = Make("gdn-only", (0, "in_proj_z", hidden, vDim), (1, "in_proj_z", hidden, vDim));
            cuda.RequireAdapterAcceptable(gdnOnly);
            float[] Run(ILoraAdapter? ad)
            {
                cuda.ResetSequenceState();
                using var t = cuda.Forward(ids, pos, -1, null, ad);
                return Row(t, 7);
            }
            var baseRow = Run(null);
            var adaptedRow = Run(gdnOnly);
            var (rel, _, _) = VulkanQwen4ExpParityTests.Compare(baseRow, adaptedRow);
            _out.WriteLine($"gdn-only adapter effect: relL2 {rel:E3}");
            Assert.True(rel > 1e-3, $"the Gated-DeltaNet adapter did not change the logits (relL2 {rel:E3}): a non-MoE site was dropped");
        }
        finally { foreach (var a in owned) a.Dispose(); }
    }
}

/// <summary>
/// The pure placement / admission arithmetic of an Edge0 model on a 12 GB card (#2183), with the real model's numbers: no GPU needed. D + U of the Q8 latent file are 77,987,840 B per layer
/// (3,743,416,320 B over 48 layers); the skeleton's device weights are about 6 GB.
/// </summary>
public sealed class CudaQwen4ExpEdge0PlacementTests
{
    private const long Gib = 1L << 30;
    private static readonly long[] DuPerLayer = Enumerable.Repeat(77_987_840L, 48).ToArray();
    private static long DuTotal => DuPerLayer.Sum();

    [Fact]
    public void FitsOn12Gb_KeepsEveryLayerOnTheDevice()
    {
        // 6.0 GB trunk + 3.7 GB D/U = 9.7 GB of a 12 GB card with ~11.3 GB free and a 1.3 GB reserve.
        int cpu = CudaQwen3MoeHybridTransformerModel.PlanAndAdmit(new MoeOffloadOptions(), DuPerLayer, 6 * Gib + DuTotal, 11 * Gib + (Gib / 3), Gib + Gib / 3, 0, out long kept);
        Assert.Equal(0, cpu);
        Assert.Equal(0, kept);
    }

    [Fact]
    public void TooLittleFree_AutoMovesLeadingLayersToTheHost_OffRefuses()
    {
        long free = 8 * Gib, reserve = Gib + Gib / 3, weights = 6 * Gib + DuTotal;
        int cpu = CudaQwen3MoeHybridTransformerModel.PlanAndAdmit(new MoeOffloadOptions(), DuPerLayer, weights, free, reserve, 0, out long kept);
        Assert.InRange(cpu, 1, 47);
        Assert.True(weights - kept + reserve <= free, "the planned placement must fit");
        Assert.True(weights - (kept - DuPerLayer[0]) + reserve > free, "and it must not move more layers than needed");
        // Mode Off keeps everything on the device, so the same numbers are refused before any allocation (#1848), never spilled.
        Assert.Throws<DeviceMemoryAdmissionException>(() =>
            CudaQwen3MoeHybridTransformerModel.PlanAndAdmit(new MoeOffloadOptions { Mode = MoeOffloadMode.Off }, DuPerLayer, weights, free, reserve, 0, out _));
    }

    [Fact]
    public void TrunkAloneDoesNotFit_IsRefusedEvenWithEveryDuOnTheHost()
    {
        // 4 GB free cannot hold the 6 GB trunk whatever is moved: refused, not spilled.
        Assert.Throws<DeviceMemoryAdmissionException>(() =>
            CudaQwen3MoeHybridTransformerModel.PlanAndAdmit(new MoeOffloadOptions { Mode = MoeOffloadMode.On }, DuPerLayer, 6 * Gib + DuTotal, 4 * Gib, Gib / 2, 0, out _));
    }
}
