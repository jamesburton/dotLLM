using DotLLM.Core.Attention;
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
[Collection(QwenMoeVulkanSwitchCollection.Name)]   // reads and writes the process-wide KvStorage static: DisableParallelization serialises it against every other test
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

    /// <summary>
    /// The shared loader (the call run, chat and serve make) sizes the Vulkan qwen4exp load plan for the TurboQuant request: the model reports the planned bits and the
    /// per-token bytes follow the codec. Mutant: <c>LoadExact</c> drops the plan bits (fails <c>PlannedTqBits</c>).
    /// </summary>
    [SkippableFact]
    public void LoadExact_WithATurboQuantRequest_PlansTheVulkanLoadWithTurboQuantBytes()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out _);
        string dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-plan-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, "q4e.gguf");
        File.WriteAllBytes(path, Fixture());
        try
        {
            var tq4 = new KvCacheConfig(KvCacheDType.TurboQuant, KvCacheDType.TurboQuant, TurboQuantBits: 4);
            using var gguf = DotLLM.Models.Gguf.GgufFile.Open(path);
            var config = DotLLM.Models.Gguf.GgufModelConfigExtractor.Extract(gguf.Metadata);
            var threading = new DotLLM.Core.Configuration.ThreadingConfig(0, 0);
            var (m, _) = DeviceModelLoader.LoadExact(gguf, config, "vulkan", null, threading, _ => { }, _ => { }, kv: tq4);
            using var tq = (VulkanQwen4ExpTransformerModel)m;
            Assert.Equal(4, tq.PlannedTqBits);
            // The plan's BYTES, not only the bits: what residency / capacity / default context were sized with is the codes + norms figure of the 4-bit layout.
            var layout4 = new DotLLM.Core.Attention.TurboQuantLayout(config.HeadDim, config.NumKvHeads, 4, DotLLM.Core.Attention.TurboQuantLayout.DefaultNorm);
            long expectedTq = VulkanQwen4ExpTransformerModel.KvBytesPerToken(config, VulkanKvStorage.Tq, layout4);
            Assert.Equal(expectedTq, tq.PlannedKvBytesPerToken);

            var (m2, _) = DeviceModelLoader.LoadExact(gguf, config, "vulkan", null, threading, _ => { }, _ => { });
            using var plain = (VulkanQwen4ExpTransformerModel)m2;
            Assert.Null(plain.PlannedTqBits);
            Assert.True(plain.PlannedKvBytesPerToken > 0);
            // Eager (DOTLLM_VK_QWEN4EXP_KV_LAZY=0) after preparation: the state's own K/V is TurboQuant, allocated whole, never F16 behind the TurboQuant plan.
            bool lazyBefore = VulkanQwen4ExpTransformerModel.LazyKv;
            try
            {
                VulkanQwen4ExpTransformerModel.LazyKv = false;
                Assert.Null(TurboQuantKv.PostLoadRefusal(tq4, null, KvCommand.Run, false, tq.Config, tq, false, false));
                using var eager = tq.CreateState();
                Assert.Equal(VulkanKvStorage.Tq, eager.OwnKv.Storage);
                Assert.True(eager.OwnKv.AllocatedLength > 0);
            }
            finally { VulkanQwen4ExpTransformerModel.LazyKv = lazyBefore; }
            Assert.True(tq.PlannedKvBytesPerToken < plain.PlannedKvBytesPerToken, $"planned {tq.PlannedKvBytesPerToken} B/token for tq4 vs {plain.PlannedKvBytesPerToken} for the default");
            // The same request then configures cleanly (the plan and the codec agree).
            Assert.Null(TurboQuantKv.PostLoadRefusal(tq4, null, KvCommand.Run, false, tq.Config, tq, false, false));
            Assert.True(tq.InstanceKvBytesPerToken < plain.InstanceKvBytesPerToken, $"{tq.InstanceKvBytesPerToken} vs {plain.InstanceKvBytesPerToken}");
        }
        finally { try { Directory.Delete(dir, true); } catch (IOException) { } }
    }

    /// <summary>
    /// F1 flip: <c>ConfigureKvStorage(Tq)</c> still refuses (TurboQuant arrives through the codec constants, never through a bare format switch), the capability is
    /// false until the shared pass has prepared the instance, and then the request is accepted without <c>--no-paged</c>, MTP head included, and the factory builds
    /// the Vulkan in-place cache. QJL and mixed pairs stay refused. Mutant: <c>PrepareHost</c> skips the Vulkan qwen4exp codec hand-off (fails the Null rows).
    /// </summary>
    [SkippableFact]
    public void TurboQuant_IsAcceptedAfterPreparation_AndBareFormatSwitchStillRefuses()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Q4eRig(Fixture(), spvDir);
        var tq4 = new KvCacheConfig(KvCacheDType.TurboQuant, KvCacheDType.TurboQuant, TurboQuantBits: 4);
        var before = rig.Vk.InstanceKvStorage;

        Assert.Throws<NotSupportedException>(() => rig.Vk.ConfigureKvStorage(VulkanKvStorage.Tq));
        Assert.Equal(before, rig.Vk.InstanceKvStorage);

        DotLLM.Core.Models.IModel host = rig.Vk;
        Assert.False(rig.Vk.TryPrepareInPlaceTurboQuantKv(tq4), "no codec constants handed over yet");
        Assert.False(host.SupportsInPlaceTurboQuant(tq4));
        Assert.True(host.NeverUsesPagedKv);
        Assert.NotNull(TurboQuantKv.PostLoadRefusal(tq4 with { TurboQuantUseQjl = true }, null, KvCommand.Run, false, rig.Config, rig.Vk, false, false));

        Assert.Null(TurboQuantKv.PostLoadRefusal(tq4, null, KvCommand.Serve, paged: true, rig.Config, rig.Vk, false, mtpWillAttach: true));
        Assert.Equal(VulkanKvStorage.Tq, rig.Vk.InstanceKvStorage);
        Assert.True(host.SupportsInPlaceTurboQuant(tq4));
        Assert.True(host.SupportsInPlaceTurboQuantMtp(tq4));
        Assert.False(host.SupportsInPlaceTurboQuant(tq4 with { TurboQuantBits = 3 }), "the instance holds 4 bits");
        Assert.False(host.SupportsInPlaceTurboQuant(tq4 with { TurboQuantSeed = tq4.TurboQuantSeed + 1 }), "the instance's rotation signs came from another seed");   // mutant: bits-only compare
        // A second, different request on an instance that already runs TurboQuant K/V is a refusal message, not an exception (state exists after the first forward / cache).
        using (var used = rig.Vk.CreateState())
        {
            string? conflict = TurboQuantKv.PostLoadRefusal(tq4 with { TurboQuantBits = 8 }, null, KvCommand.Run, false, rig.Config, rig.Vk, false, false);
            Assert.NotNull(conflict);
            Assert.Contains("conflicts with the format this model instance already runs", conflict);
        }
        Assert.False(host.SupportsInPlaceTurboQuant(new KvCacheConfig(KvCacheDType.TurboQuant, KvCacheDType.Q8_0, TurboQuantBits: 4)));
        IKvCache? seen = null;
        TurboQuantKv.Observer = k => seen = k;
        try { TurboQuantKv.CreateFactory(rig.Vk, tq4)(rig.Config, 64); } finally { TurboQuantKv.Observer = null; }
        var vkCache = Assert.IsType<VulkanNemotronHKvCache>(seen);
        Assert.Equal(VulkanKvStorage.Tq, vkCache.Storage);
        Assert.Equal(4, vkCache.TurboQuantLayout!.Value.MseBits);
        Assert.NotNull(vkCache.TqConstants);
        Assert.True(vkCache.TqConstants!.SameCodec(vkCache.TqConstants));
        vkCache.Dispose();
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
            using var t = rig.Vk.Forward(chunk, p, -1);
            var vk = Q4eRig.Row(t, t.Shape[0] - 1);   // the LAST row of the chunk, like the CPU row above (all-row logits are off by default, so this is row 0 today)
            pos += n;
            if (pos >= 40)
            {
                var (rl2, _, _) = VulkanQwen4ExpParityTests.Compare(cpu, vk);
                worst = Math.Max(worst, rl2);
                errs.Add(rl2);
                int ac = 0, av = 0;
                for (int i = 1; i < cpu.Length; i++) { if (cpu[i] > cpu[ac]) ac = i; if (vk[i] > vk[av]) av = i; }
                _out.WriteLine($"row end-pos {pos - 1} (chunk {n}): relL2 {rl2:E3} top1 cpu {ac} vk {av}");
            }
        }
        int tight = errs.Count(e => e < 1e-3);
        _out.WriteLine($"TqQsa fixture, Vulkan F32 K/V vs CPU F32 oracle, rows 39..99 ({errs.Count} rows, sparse from 35): {tight} below 1e-3, worst relL2 {worst:E3}");
        // A top-k boundary near-tie can flip one selected block on one row (the other Vulkan QSA parity tests characterise it); everything else is float noise.
        Assert.True(tight >= errs.Count * 95 / 100, $"only {tight}/{errs.Count} rows are within 1e-3");
        Assert.True(worst < 5e-2, $"worst relL2 {worst:E3}");
    }

    /// <summary>
    /// The format is fixed once it has been used: the same format is a no-op at any time, another one is refused after a forward, after a state was handed
    /// out and after a cache was handed out, and the model keeps the format and the K/V it has. Mutant "no liveness check" fails the three Throws.
    /// </summary>
    [SkippableFact]
    public void ConfigureKvStorage_IsIdempotent_AndRefusedOnceTheFormatIsInUse()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Q4eRig(Fixture(), spvDir, VulkanKvStorage.F16);
        Assert.Equal(VulkanKvStorage.F16, rig.Vk.InstanceKvStorage);
        rig.Vk.ConfigureKvStorage(VulkanKvStorage.F16);               // same format before use: no-op
        var ids = VulkanQwen4ExpParityTests.Ids(20, rig.Config.VocabSize, seed: 2);
        var pos = Enumerable.Range(0, ids.Length).ToArray();
        var before = Q4eRig.Row(rig.Vk.Forward(ids, pos, -1), 0);
        rig.Vk.ConfigureKvStorage(VulkanKvStorage.F16);               // same format after use: still a no-op, the live K/V is untouched
        var next = Q4eRig.Row(rig.Vk.Forward([ids[0]], [ids.Length], -1), 0);   // decode continues from the 20 cached positions
        Assert.All(next, x => Assert.True(float.IsFinite(x)));
        Assert.Throws<InvalidOperationException>(() => rig.Vk.ConfigureKvStorage(VulkanKvStorage.Q8_0));   // different, after a forward
        Assert.Equal(VulkanKvStorage.F16, rig.Vk.InstanceKvStorage);
        Assert.Equal(VulkanKvStorage.F16, rig.Vk.DefaultStateKvStorage);

        using var fresh = new Q4eRig(Fixture(), spvDir);
        var other = fresh.Vk.InstanceKvStorage == VulkanKvStorage.Q8_0 ? VulkanKvStorage.F16 : VulkanKvStorage.Q8_0;
        using (fresh.Vk.CreateState()) { }                            // a state was handed out
        Assert.Throws<InvalidOperationException>(() => fresh.Vk.ConfigureKvStorage(other));

        using var cached = new Q4eRig(Fixture(), spvDir);
        var other2 = cached.Vk.InstanceKvStorage == VulkanKvStorage.Q8_0 ? VulkanKvStorage.F16 : VulkanKvStorage.Q8_0;
        _ = cached.Vk.CreateKvCache(32);                              // a cache was handed out
        Assert.Throws<InvalidOperationException>(() => cached.Vk.ConfigureKvStorage(other2));
    }

    /// <summary>
    /// The load plan follows the per-instance format: with a window larger than either default, F16 K/V plans the F16 default capacity and F32 the F32 one,
    /// whatever the process-wide static says. Mutant "plan from the static" gives both models the same capacity.
    /// </summary>
    [SkippableFact]
    public void LoadPlan_UsesThePerInstanceFormat()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        if (Environment.GetEnvironmentVariable("DOTLLM_VK_QWEN4EXP_CONTEXT") is not null) return;   // an explicit window overrides the default under test
        var staticBefore = VulkanQwen4ExpTransformerModel.KvStorage;
        try
        {
            VulkanQwen4ExpTransformerModel.KvStorage = VulkanKvStorage.F16;   // the static says F16 ...
            var big = Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.TqQsa with { Context = 40000 }, Q4eQuant.F32);
            using var f32 = new Q4eRig(big, spvDir, VulkanKvStorage.F32);     // ... this model asks for F32
            using var f16 = new Q4eRig(big, spvDir, VulkanKvStorage.F16);
            _out.WriteLine($"capacity F32={f32.Vk.ContextCapacity} F16={f16.Vk.ContextCapacity}");
            Assert.Equal(VulkanKvStorage.F32, f32.Vk.InstanceKvStorage);
            Assert.Equal(VulkanKvStorage.F32, f32.Vk.DefaultStateKvStorage);
            Assert.Equal(VulkanQwen4ExpTransformerModel.DefaultContextCapacityF16, f16.Vk.ContextCapacity);
            Assert.Equal(VulkanQwen4ExpTransformerModel.DefaultContextCapacity, f32.Vk.ContextCapacity);
        }
        finally { VulkanQwen4ExpTransformerModel.KvStorage = staticBefore; }
    }
}
