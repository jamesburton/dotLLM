using DotLLM.Core.Configuration;
using DotLLM.Server;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2299 step 1 on the Vulkan qwen4exp host: the K/V format is per INSTANCE (no static flipped, the environment variable still works), the
/// shared fixture (<see cref="Qwen4ExpRandomGguf.TqQsa"/>) runs sparse rows on the GPU against the CPU oracle, and the host still refuses TurboQuant.
/// Needs <c>DOTLLM_GPU_TESTS=1</c> and the <c>gpu</c> ResourceLock.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpTqBaseTests
{
    private readonly ITestOutputHelper _out;
    public VulkanQwen4ExpTqBaseTests(ITestOutputHelper output) => _out = output;

    private static byte[] Fixture() => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.TqQsa, Q4eQuant.F32);

    /// <summary>
    /// One process, two models, two formats: configuring model A as Q8_0 changes A's states only. Mutant "ConfigureKvStorage sets the static"
    /// (<c>KvStorage = storage</c>) fails the B assertions; mutant "InstanceKvStorage ignores the override" fails the A assertion.
    /// </summary>
    [SkippableFact]
    public void KvFormat_IsPerInstance_AndTheStaticIsLeftAlone()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var staticBefore = VulkanQwen4ExpTransformerModel.KvStorage;
        using var a = new Q4eRig(Fixture(), spvDir);
        using var b = new Q4eRig(Fixture(), spvDir);
        var configured = staticBefore == VulkanKvStorage.Q8_0 ? VulkanKvStorage.F16 : VulkanKvStorage.Q8_0;

        Assert.Equal(VulkanQwen4ExpTransformerModel.EffectiveKvStorage, a.Vk.DefaultStateKvStorage);
        a.Vk.ConfigureKvStorage(configured);

        Assert.Equal(configured, a.Vk.InstanceKvStorage);
        Assert.Equal(configured, a.Vk.DefaultStateKvStorage);                                     // the default state was rebuilt in the new format
        Assert.Equal(configured, a.Vk.CreateKvCache(64).Storage);                                // and so is a cache made for a request
        Assert.Equal(staticBefore, VulkanQwen4ExpTransformerModel.KvStorage);                    // no process-wide switch moved
        Assert.Equal(VulkanQwen4ExpTransformerModel.EffectiveKvStorage, b.Vk.InstanceKvStorage); // model B still follows the process default
        Assert.Equal(VulkanQwen4ExpTransformerModel.EffectiveKvStorage, b.Vk.DefaultStateKvStorage);
        _out.WriteLine($"A={a.Vk.InstanceKvStorage} B={b.Vk.InstanceKvStorage} static={VulkanQwen4ExpTransformerModel.KvStorage}");

        // both still serve a forward
        var ids = VulkanQwen4ExpParityTests.Ids(40, a.Config.VocabSize, seed: 3);
        var pos = Enumerable.Range(0, ids.Length).ToArray();
        Assert.All(Q4eRig.Row(a.Vk.Forward(ids, pos, -1), 0), x => Assert.True(float.IsFinite(x)));
        Assert.All(Q4eRig.Row(b.Vk.Forward(ids, pos, -1), 0), x => Assert.True(float.IsFinite(x)));
    }

    /// <summary>The environment variable / static keeps working for a model that is never configured, and F32 can be asked for per instance.</summary>
    [SkippableFact]
    public void Static_StillSelectsTheFormat_OfAnUnconfiguredModel()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var staticBefore = VulkanQwen4ExpTransformerModel.KvStorage;
        try
        {
            VulkanQwen4ExpTransformerModel.KvStorage = VulkanKvStorage.F32;
            using var a = new Q4eRig(Fixture(), spvDir);
            Assert.Equal(VulkanKvStorage.F32, a.Vk.DefaultStateKvStorage);
            a.Vk.ConfigureKvStorage(VulkanKvStorage.F16);
            Assert.Equal(VulkanKvStorage.F16, a.Vk.DefaultStateKvStorage);
            VulkanQwen4ExpTransformerModel.KvStorage = VulkanKvStorage.Q8_0;
            a.Vk.RebuildDefaultStateForTest();
            Assert.Equal(VulkanKvStorage.F16, a.Vk.DefaultStateKvStorage);   // the instance choice beats the static
        }
        finally { VulkanQwen4ExpTransformerModel.KvStorage = staticBefore; }
    }

    /// <summary>TurboQuant is not a format of this step: the request is refused by the host rule, the capability is false, nothing is built or changed.</summary>
    [SkippableFact]
    public void TurboQuant_IsStillRefused_AndChangesNothing()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Q4eRig(Fixture(), spvDir);
        var tq4 = new KvCacheConfig(KvCacheDType.TurboQuant, KvCacheDType.TurboQuant, TurboQuantBits: 4);
        var before = rig.Vk.InstanceKvStorage;

        Assert.Throws<NotSupportedException>(() => rig.Vk.ConfigureKvStorage(VulkanKvStorage.Tq));
        Assert.Equal(before, rig.Vk.InstanceKvStorage);

        DotLLM.Core.Models.IModel host = rig.Vk;
        Assert.False(rig.Vk.TryPrepareInPlaceTurboQuantKv(tq4));
        Assert.False(host.SupportsInPlaceTurboQuant(tq4));
        Assert.False(host.SupportsInPlaceTurboQuantMtp(tq4));
        Assert.True(host.NeverUsesPagedKv);
        Assert.Contains("#1900", TurboQuantKv.PostLoadRefusal(tq4, null, KvCommand.Run, paged: false, rig.Config, rig.Vk, false, false));
        Assert.Contains("--no-paged", TurboQuantKv.PostLoadRefusal(tq4, null, KvCommand.Serve, paged: true, rig.Config, rig.Vk, false, false));
        Assert.Throws<NotSupportedException>(() => TurboQuantKv.CreateFactory(rig.Vk, tq4));
        Assert.Equal(before, rig.Vk.InstanceKvStorage);
    }

    /// <summary>
    /// The fixture on the GPU: 100 tokens through the dense-to-sparse crossing (chunks of 13 then single decode), Vulkan against the CPU oracle. The sparse
    /// rows are the point: an F16 gather that reads the wrong position or head would diverge here. Same tolerance family as the other QSA parity tests.
    /// </summary>
    [SkippableFact]
    public void Fixture_SparseRows_TrackTheCpuOracle()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Q4eRig(Fixture(), spvDir);
        rig.Vk.ConfigureKvStorage(VulkanKvStorage.F32);   // the oracle is F32: isolate the gather from the F16 rounding
        var ids = VulkanQwen4ExpParityTests.Ids(100, rig.Config.VocabSize, seed: 5);
        double worst = 0;
        var errs = new List<double>();
        int pos = 0;
        while (pos < ids.Length)
        {
            int n = Math.Min(pos < 52 ? 13 : 1, ids.Length - pos);
            var chunk = ids.AsSpan(pos, n).ToArray();
            var p = Enumerable.Range(pos, n).ToArray();
            var cpu = Q4eRig.Row(rig.Cpu.Forward(chunk, p, -1), n - 1);
            var vk = Q4eRig.Row(rig.Vk.Forward(chunk, p, -1), 0);
            pos += n;
            if (pos >= 40)
            {
                var (rl2, _, _) = VulkanQwen4ExpParityTests.Compare(cpu, vk);
                worst = Math.Max(worst, rl2);
                errs.Add(rl2);
            }
        }
        int tight = errs.Count(e => e < 1e-3);
        _out.WriteLine($"TqQsa fixture, Vulkan F32 K/V vs CPU F32 oracle, rows 39..99 ({errs.Count} rows, sparse from 35): {tight} below 1e-3, worst relL2 {worst:E3}");
        // A top-k boundary near-tie can flip one selected block on one row (the other Vulkan QSA parity tests characterise it); everything else is float noise.
        Assert.True(tight >= errs.Count * 95 / 100, $"only {tight}/{errs.Count} rows are within 1e-3");
        Assert.True(worst < 5e-2, $"worst relL2 {worst:E3}");
    }
}
