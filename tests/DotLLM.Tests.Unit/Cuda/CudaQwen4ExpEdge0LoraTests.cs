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
/// #2260: runtime LoRA on an Edge0 latent-MoE model on the CUDA Qwen4-Exp host. The routed experts (at the latent width) and the router run on the HOST on this host (the router reads the BF16
/// matrix in place, the experts read the strata pack in place, both for host-tier and device-tier layers), so their deltas are the CPU model's own kernels on the adapter's F32 factors; the shared
/// expert and its gate are device-resident and take the ordinary device hooks. Reference: the CPU Edge0 model with the same adapter (itself checked against merged-weights oracles in
/// <c>Edge0LoraTests</c> / <c>Edge0NonExpertLoraTests</c>). One theory case per placement (device tier, host tier, mixed), one mutant per site family, scale 0, per-site rank and scale.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen4ExpEdge0LoraTests(ITestOutputHelper output)
{
    private const int H = SyntheticEdge0Pack.Hidden, E = SyntheticEdge0Pack.Experts, L = SyntheticEdge0Pack.Latent, F = SyntheticEdge0Pack.Ff, SharedInter = 32;

    private sealed class Rig : IDisposable
    {
        public readonly Edge0ModelRig Files = new();
        public readonly IModel Cpu;
        public readonly CudaQwen3MoeHybridTransformerModel Cuda;
        public readonly ModelConfig Config;
        private readonly GgufFile _cpuGguf, _cudaGguf;

        public Rig(string ptx, int hostLayers)
        {
            var (m, g, c) = Files.LoadCpu();
            Cpu = m; _cpuGguf = g; Config = c;
            _cudaGguf = GgufFile.Open(Files.SkeletonPath);
            var config = GgufModelConfigExtractor.Extract(_cudaGguf.Metadata);
            var (pack, ple) = Edge0Model.OpenSiblings(_cudaGguf, config);
            var options = hostLayers switch { 0 => null, 4 => new MoeOffloadOptions { Mode = MoeOffloadMode.On }, _ => new MoeOffloadOptions { CpuMoeLayers = hostLayers } };
            Cuda = CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(_cudaGguf, config, CudaQwen4ExpPrecision.Reference, 0, ptx, options, pack, ple);
        }

        public void Dispose() { Cuda.Dispose(); _cudaGguf.Dispose(); ((IDisposable)Cpu).Dispose(); _cpuGguf.Dispose(); Files.Dispose(); }
    }

    private static float[] LastRow(ITensor t) => Q4eCudaRig.Row(t, t.Shape[0] - 1);

    private static int[] Bits(float[] a) => a.Select(BitConverter.SingleToInt32Bits).ToArray();

    private static float[] CpuRun(Rig rig, int[] ids, ILoraAdapter? ad)
    {
        rig.Cpu.ResetSequenceState();
        var pos = Enumerable.Range(0, ids.Length).ToArray();
        using var t = ad is null ? rig.Cpu.Forward(ids, pos, -1) : rig.Cpu.Forward(ids, pos, -1, null, ad);
        return LastRow(t);
    }

    private static float[] CudaRun(Rig rig, int[] ids, ILoraAdapter? ad, CudaMoeLoraHook.Mutant mutant = CudaMoeLoraHook.Mutant.None)
    {
        rig.Cuda.ResetSequenceState();
        rig.Cuda.LoraMutation = mutant;
        try
        {
            var pos = Enumerable.Range(0, ids.Length).ToArray();
            using var t = ad is null ? rig.Cuda.Forward(ids, pos, -1) : rig.Cuda.Forward(ids, pos, -1, null, ad);
            return LastRow(t);
        }
        finally { rig.Cuda.LoraMutation = CudaMoeLoraHook.Mutant.None; }
    }

    [Flags]
    public enum Family { None = 0, Experts = 1, Router = 2, Shared = 4, Gate = 8, All = 15 }

    private static LoraAdapter Adapter(Rig rig, Family f, bool perSite = false, float alpha = NonExpertLoraFixture.Alpha)
    {
        int layers = rig.Config.NumLayers;
        var sites = new List<NonExpertLoraFixture.S>();
        for (int l = 0; l < layers; l++)
        {
            if ((f & Family.Router) != Family.None) sites.Add(NonExpertLoraFixture.Make(l, "mlp.gate", H, E, 140 + l, 2f, perSite));
            if ((f & Family.Shared) != Family.None)
            {
                sites.Add(NonExpertLoraFixture.Make(l, "mlp.shared_expert.gate_proj", H, SharedInter, 150 + l, 10f, perSite));
                sites.Add(NonExpertLoraFixture.Make(l, "mlp.shared_expert.up_proj", H, SharedInter, 160 + l, 10f, perSite));
                sites.Add(NonExpertLoraFixture.Make(l, "mlp.shared_expert.down_proj", SharedInter, H, 170 + l, 10f, perSite));
            }
            if ((f & Family.Gate) != Family.None) sites.Add(NonExpertLoraFixture.Make(l, "mlp.shared_expert_gate", H, 1, 180 + l, 5000f, perSite));
            if ((f & Family.Experts) != Family.None)
                for (int e = 0; e < E; e += 2)
                {
                    sites.Add(NonExpertLoraFixture.Make(l, $"mlp.experts.{e}.gate_proj", L, F, 200 + l * 31 + e, 1.5f, perSite));
                    sites.Add(NonExpertLoraFixture.Make(l, $"mlp.experts.{e}.up_proj", L, F, 400 + l * 31 + e, 1.5f, perSite));
                    sites.Add(NonExpertLoraFixture.Make(l, $"mlp.experts.{e}.down_proj", F, L, 600 + l * 31 + e, 1.5f, perSite));
                }
        }
        return NonExpertLoraFixture.Build($"e0-{f}-{perSite}", sites, alpha);
    }

    private static readonly int[] Prompt = Enumerable.Range(0, 24).Select(i => (i * 7 + 3) % 97).ToArray();

    public static IEnumerable<object[]> Placements() => [["device", 0], ["host-all", 4], ["mixed", 2]];

    [SkippableTheory]
    [MemberData(nameof(Placements))]
    public void EveryFamily_MatchesTheCpuModel_OnEachPlacement(string name, int hostLayers)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Rig(ptx, hostLayers);
        var ids = Prompt[..8];
        var cpuBase0 = CpuRun(rig, ids, null); var cudaBase0 = CudaRun(rig, ids, null);
        double noise = ExpertLoraFixture.RelL2(cudaBase0, cpuBase0);
        foreach (var (label, family, perSite) in new[]
        {
            ("experts", Family.Experts, false), ("router", Family.Router, false), ("shared expert", Family.Shared, false), ("shared gate (over shared)", Family.Shared | Family.Gate, false),
            ("all", Family.All, false), ("all, per-site rank 3 / scale 0.7", Family.All, true),
        })
        {
            using var ad = Adapter(rig, family, perSite);
            // the gate vector only scales the shared expert, so it is measured against the same adapter without the gate site
            using var refAd = (family & Family.Gate) != Family.None ? Adapter(rig, Family.Shared, perSite) : null;
            var cpuBase = CpuRun(rig, ids, refAd); var cudaBase = CudaRun(rig, ids, refAd);
            var cpuAd = CpuRun(rig, ids, ad);
            var cudaAd = CudaRun(rig, ids, ad);
            double effect = ExpertLoraFixture.RelL2(cpuAd, cpuBase), agree = ExpertLoraFixture.RelL2(cudaAd, cpuAd);
            output.WriteLine($"{name} / {label}: base cuda-vs-cpu {noise:E2}; adapter cuda-vs-cpu {agree:E2}; adapter effect {effect:E2}");
            Assert.True(effect > 0.02, $"{name} / {label}: the adapter must move the CPU logits (effect {effect:E2})");
            Assert.True(agree < Math.Max(3 * noise, 0.2 * effect), $"{name} / {label}: adapter parity {agree:E2} vs base parity {noise:E2}");
            Assert.True(ExpertLoraFixture.RelL2(cudaAd, cudaBase) > 0.5 * effect, $"{name} / {label}: the adapter must reach the CUDA logits");
        }
    }

    [SkippableTheory]
    [InlineData(CudaMoeLoraHook.Mutant.Edge0SkipExperts, Family.Experts)]
    [InlineData(CudaMoeLoraHook.Mutant.Edge0SwapGateUp, Family.Experts)]
    [InlineData(CudaMoeLoraHook.Mutant.Edge0WrongLayer, Family.Experts | Family.Router)]
    [InlineData(CudaMoeLoraHook.Mutant.SkipRouter, Family.Router)]
    [InlineData(CudaMoeLoraHook.Mutant.SkipShared, Family.Shared)]
    [InlineData(CudaMoeLoraHook.Mutant.SkipSharedGateVector, Family.Shared | Family.Gate)]
    public void Mutants_AreFarFromTheCpuReference(CudaMoeLoraHook.Mutant mutant, Family family)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        foreach (int hostLayers in new[] { 0, 4 })   // the host-side legs run in both tiers
        {
            using var rig = new Rig(ptx, hostLayers);
            var ids = Prompt[..8];
            using var ad = Adapter(rig, family);
            var cpuAd = CpuRun(rig, ids, ad);
            using var refAd = (family & Family.Gate) != Family.None ? Adapter(rig, Family.Shared) : null;
            double effect = ExpertLoraFixture.RelL2(cpuAd, CpuRun(rig, ids, refAd));
            double good = ExpertLoraFixture.RelL2(CudaRun(rig, ids, ad), cpuAd);
            double bad = ExpertLoraFixture.RelL2(CudaRun(rig, ids, ad, mutant), cpuAd);
            output.WriteLine($"{mutant} (host layers {hostLayers}): effect {effect:E2}, real {good:E2}, mutant {bad:E2} (x{bad / Math.Max(good, 1e-9):F1})");
            Assert.True(bad > 4 * good && bad > 0.5 * effect, $"{mutant} must be far from the CPU reference (mutant {bad:E2}, real {good:E2}, effect {effect:E2})");
        }
    }

    [SkippableFact]
    public void ZeroScale_IsBitIdenticalToNoAdapter_AndNoStateLeaks()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Rig(ptx, 2);
        var ids = Prompt[..5];
        var baseRow = CudaRun(rig, ids, null);
        using var zero = Adapter(rig, Family.All, alpha: 0f);
        Assert.Equal(Bits(baseRow), Bits(CudaRun(rig, ids, zero)));
        using var live = Adapter(rig, Family.All);
        var withAd = CudaRun(rig, ids, live);
        Assert.NotEqual(Bits(baseRow), Bits(withAd));
        Assert.Equal(Bits(baseRow), Bits(CudaRun(rig, ids, null)));          // nothing sticks after the adapter forward
        Assert.Equal(Bits(withAd), Bits(CudaRun(rig, ids, live)));           // and the adapter forward is repeatable
    }

    [SkippableFact]
    public void Admission_ChecksTheLatentWidth_AndRefusesNothingElse()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Rig(ptx, 0);
        using var ok = Adapter(rig, Family.All);
        rig.Cuda.RequireAdapterAcceptable(ok);   // router / shared / gate / latent-width experts: all admitted
        using var hiddenWidth = NonExpertLoraFixture.Build("hw", [NonExpertLoraFixture.Make(0, "mlp.experts.1.gate_proj", H, F, 1, 1f)]);
        var ex = Assert.Throws<LoraNotSupportedException>(() => rig.Cuda.RequireAdapterAcceptable(hiddenWidth));
        Assert.Contains("mlp.experts.1.gate_proj", ex.Message);
    }
}
