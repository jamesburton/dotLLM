using DotLLM.Core.Models;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// The device-routed MoE decode body on the released Qwen4-35B-A3B expert layouts (#2239): IQ4_XS / Q4_K / Q5_K gate+up with Q5_K / Q6_K down, which
/// before #2239 synchronised the stream and read the top-k ids back on every resident layer of every decode token.
/// <list type="bullet">
/// <item>Device routing vs host routing of the same grouped body: bit-identical logits (same kernels, same expert order; only the source of the pointer
/// arrays differs), and the device-routed body must actually have run.</item>
/// <item>The grouped warp body vs the legacy body (F16 grouped gate / up + per-expert down loop, <c>DOTLLM_CUDA_MOE_WARP_GEMV=0</c>) and vs the CPU
/// oracle: the new body may not be further from the oracle than the parity suite allows, and stays close to the old one.</item>
/// </list>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen4ExpMoeDeviceRoutingTests(ITestOutputHelper output)
{
    // Warp body vs legacy body: both read the same blocks; the legacy body rounds the hidden row, the gate / up outputs, the SwiGLU row and every down
    // output through F16, so the difference is F16 activation rounding pushed through the remaining layers. Provisional until measured on the RTX 3060.
    private const double WarpVsLegacyRelL2 = 2e-2;
    // The parity suite's quantized Reference-arm bounds (CudaQwen4ExpParityTests.RefQuantRelL2 / RefQuantKl).
    private const double OracleRelL2 = 5e-2, OracleKl = 2e-3;

    public static IEnumerable<object[]> Variants() =>
    [
        ["ud-q4km-mix (IQ4_XS / Q5_K)", CudaQwen4ExpParityTests.RealMixVariant],
        ["Q4_K / Q5_K", CudaQwen4ExpParityTests.RealMixQ4KQ5KVariant],
        ["Q5_K / Q6_K", CudaQwen4ExpParityTests.RealMixQ5KQ6KVariant],
    ];

    private const int T = 13, Steps = 5;

    /// <summary>Prefill then <see cref="Steps"/> decode steps; returns the decode logits and the device-routed MoE calls they took.</summary>
    private static (List<float[]> Logits, long DeviceRouted) Run(Q4eCudaRig rig, string ptx, bool deviceRouting, bool warp)
    {
        bool savedRouting = CudaMoeFfn.DeviceRoutingEnabled, savedWarp = CudaKernels.DisableMoeGroupedGemvWarp;
        CudaMoeFfn.DeviceRoutingEnabled = deviceRouting;
        CudaKernels.DisableMoeGroupedGemvWarp = !warp;
        try
        {
            using var cuda = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Reference, out var cg);
            using var _ = cg;
            var kv = cuda.CreateKvCache(rig.Config.MaxSequenceLength);
            int V = rig.Config.VocabSize;
            var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 23);
            using (cuda.Forward(ids, Enumerable.Range(0, T).ToArray(), -1, kv)) { }
            long before = CudaMoeFfn.DeviceRoutedCalls;
            var rows = new List<float[]>();
            for (int s = 0; s < Steps; s++)
            {
                using var g = cuda.Forward([(s * 7 + 3) % V], [T + s], -1, kv);
                rows.Add(Q4eCudaRig.Row(g, 0));
            }
            return (rows, CudaMoeFfn.DeviceRoutedCalls - before);
        }
        finally
        {
            CudaMoeFfn.DeviceRoutingEnabled = savedRouting;
            CudaKernels.DisableMoeGroupedGemvWarp = savedWarp;
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Variants))]
    public void Decode_DeviceRouted_BitIdenticalToHostRouted(string name, int variant)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(CudaQwen4ExpParityTests.Build(variant));
        var (device, deviceCalls) = Run(rig, ptx, deviceRouting: true, warp: true);
        var (host, hostCalls) = Run(rig, ptx, deviceRouting: false, warp: true);
        int moeLayers = rig.Config.NumLayers;
        output.WriteLine($"{name}: device-routed MoE calls {deviceCalls} (expected {Steps * moeLayers}), host-routed arm {hostCalls}");
        Assert.Equal((long)Steps * moeLayers, deviceCalls);   // every layer of every decode step took the device-routed body
        Assert.Equal(0, hostCalls);
        for (int s = 0; s < Steps; s++)
            for (int i = 0; i < host[s].Length; i++)
                Assert.True(BitConverter.SingleToInt32Bits(host[s][i]) == BitConverter.SingleToInt32Bits(device[s][i]),
                    $"{name} step {s} logit {i}: device-routed {device[s][i]} vs host-routed {host[s][i]}");
    }

    [SkippableTheory]
    [MemberData(nameof(Variants))]
    public void Decode_WarpBody_MatchesLegacyBody_AndCpuOracle(string name, int variant)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(CudaQwen4ExpParityTests.Build(variant));
        var (warp, warpCalls) = Run(rig, ptx, deviceRouting: true, warp: true);
        var (legacy, legacyCalls) = Run(rig, ptx, deviceRouting: true, warp: false);
        Assert.True(warpCalls > 0, "the warp arm never took the device-routed body");
        Assert.Equal(0, legacyCalls);   // the legacy arm is the pre-#2239 code: no device routing for these down types

        int V = rig.Config.VocabSize;
        var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 23);
        using (rig.Cpu.Forward(ids, Enumerable.Range(0, T).ToArray(), -1)) { }
        double worstVsLegacy = 0, worstWarpRel = 0, worstWarpKl = 0, worstLegacyRel = 0;
        for (int s = 0; s < Steps; s++)
        {
            using var c = rig.Cpu.Forward([(s * 7 + 3) % V], [T + s], -1);
            float[] cpu = Q4eCudaRig.Row(c, 0);
            var (wr, wk, _) = VulkanQwen4ExpParityTests.Compare(cpu, warp[s]);
            var (lr, _, _) = VulkanQwen4ExpParityTests.Compare(cpu, legacy[s]);
            var (vl, _, _) = VulkanQwen4ExpParityTests.Compare(legacy[s], warp[s]);
            worstWarpRel = Math.Max(worstWarpRel, wr); worstWarpKl = Math.Max(worstWarpKl, wk);
            worstLegacyRel = Math.Max(worstLegacyRel, lr); worstVsLegacy = Math.Max(worstVsLegacy, vl);
        }
        output.WriteLine($"{name}: warp vs CPU relL2 {worstWarpRel:E3} KL {worstWarpKl:E3}; legacy vs CPU relL2 {worstLegacyRel:E3}; warp vs legacy relL2 {worstVsLegacy:E3}");
        Assert.True(worstWarpRel < OracleRelL2 && worstWarpKl < OracleKl, $"{name}: warp body vs CPU oracle relL2 {worstWarpRel:E3}, KL {worstWarpKl:E3}");
        Assert.True(worstVsLegacy < WarpVsLegacyRelL2, $"{name}: warp body vs legacy body relL2 {worstVsLegacy:E3} (bound {WarpVsLegacyRelL2:E1})");
    }
}
