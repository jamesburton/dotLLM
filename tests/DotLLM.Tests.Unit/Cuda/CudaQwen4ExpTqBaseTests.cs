using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Attention;
using DotLLM.Cuda.Architectures;
using DotLLM.Server;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2299 step 1 on the CUDA qwen4exp host: the K/V format is per INSTANCE (not read once from <c>DOTLLM_CUDA_QWEN4EXP_KV</c> at load), the shared
/// fixture (<see cref="Qwen4ExpRandomGguf.TqQsa"/>) runs sparse rows on the GPU against the CPU oracle, and the host still refuses TurboQuant.
/// Runs on the framework RTX 3060 (the strix box has no NVIDIA device).
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen4ExpTqBaseTests(ITestOutputHelper output)
{
    private static byte[] Fixture() => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.TqQsa, Q4eQuant.F32);

    /// <summary>
    /// Two models in one process, two formats. Mutant "ConfigureKvStorage ignores its argument" fails the A assertion; a mutant that writes the environment
    /// variable instead of the instance would move B (B is loaded after A is configured).
    /// </summary>
    [SkippableFact]
    public void KvFormat_IsPerInstance()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Fixture());
        using var a = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Reference, out var ga);
        using var _ga = ga;
        Skip.IfNot(a.Q8KvAvailableForTest, "no Q8_0 kernels in qwen4exp.ptx");
        string envBefore = Environment.GetEnvironmentVariable("DOTLLM_CUDA_QWEN4EXP_KV") ?? "";
        string initial = a.KvStorageLabel;
        a.ConfigureKvStorage(q8_0: true);
        using var b = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Reference, out var gb);
        using var _gb = gb;

        Assert.Equal("q8_0", a.KvStorageLabel);
        Assert.Equal(initial, b.KvStorageLabel);                                                    // B follows the process default, not A
        Assert.Equal(envBefore, Environment.GetEnvironmentVariable("DOTLLM_CUDA_QWEN4EXP_KV") ?? "");
        if (initial == "f16") Assert.True(a.KvBytesPerToken < b.KvBytesPerToken);   // q8_0 rows are smaller than F16 rows
        a.ConfigureKvStorage(q8_0: false);
        Assert.Equal("f16", a.KvStorageLabel);
        output.WriteLine($"A: {a.KvStorageLabel}, B: {b.KvStorageLabel} (process default {initial})");
    }

    /// <summary>The class also serves the Qwen3.5-MoE hybrid: only the qwen4exp configuration may skip the paged rule. Needs no device.</summary>
    [Fact]
    public void NeverUsesPagedKv_IsTrueForQwen4ExpOnly()
    {
        var cfg = new ModelConfig { Architecture = Architecture.Llama, VocabSize = 10, HiddenSize = 64, IntermediateSize = 64, NumLayers = 4, NumAttentionHeads = 4, NumKvHeads = 2, HeadDim = 16, MaxSequenceLength = 64 };
        Assert.True(CudaQwen3MoeHybridTransformerModel.NeverUsesPagedKvFor(cfg with { Architecture = Architecture.Qwen4Exp }));
        Assert.False(CudaQwen3MoeHybridTransformerModel.NeverUsesPagedKvFor(cfg with { Architecture = Architecture.Qwen3MoeHybrid }));
        Assert.False(CudaQwen3MoeHybridTransformerModel.NeverUsesPagedKvFor(cfg with { Architecture = Architecture.Llama }));
    }

    /// <summary>Same-format configure is a no-op at any time; another format is refused once a cache handle exists. Mutant "no liveness check" fails the Throws.</summary>
    [SkippableFact]
    public void ConfigureKvStorage_IsIdempotent_AndRefusedOnceACacheIsHandedOut()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Fixture());
        using var cuda = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Reference, out var g);
        using var _g = g;
        Skip.IfNot(cuda.Q8KvAvailableForTest, "no Q8_0 kernels in qwen4exp.ptx");
        cuda.ConfigureKvStorage(q8_0: false);
        cuda.ConfigureKvStorage(q8_0: false);          // idempotent
        using var handle = cuda.CreateKvCache(64);
        cuda.ConfigureKvStorage(q8_0: false);          // same format after use: no-op
        Assert.Throws<InvalidOperationException>(() => cuda.ConfigureKvStorage(q8_0: true));
        Assert.Equal("f16", cuda.KvStorageLabel);
    }

    [SkippableFact]
    public void TurboQuant_IsAccepted_AfterTheFlip_AndOtherRequestsStayRefused()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Fixture());
        using var cuda = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Reference, out var g);
        using var _g = g;
        var tq4 = new KvCacheConfig(KvCacheDType.TurboQuant, KvCacheDType.TurboQuant, TurboQuantBits: 4);
        DotLLM.Core.Models.IModel host = cuda;
        Assert.False(host.SupportsInPlaceTurboQuant(tq4), "not prepared yet: the capability needs the per-instance format");
        Assert.True(host.NeverUsesPagedKv);
        // The shared pass prepares the host, then asks: accepted without --no-paged, MTP head included.
        Assert.Null(TurboQuantKv.PostLoadRefusal(tq4, null, KvCommand.Serve, paged: true, rig.Config, cuda, false, mtpWillAttach: true));
        Assert.True(cuda.TryPrepareInPlaceTurboQuantKv(tq4));
        Assert.True(host.SupportsInPlaceTurboQuant(tq4));
        Assert.True(host.SupportsInPlaceTurboQuantMtp(tq4));
        Assert.True(cuda.Q4eTqActive);
        Assert.False(host.SupportsInPlaceTurboQuant(tq4 with { TurboQuantUseQjl = true }));
        Assert.False(host.SupportsInPlaceTurboQuant(new KvCacheConfig(KvCacheDType.TurboQuant, KvCacheDType.Q8_0, TurboQuantBits: 4)));
        Assert.NotNull(TurboQuantKv.PostLoadRefusal(tq4 with { TurboQuantUseQjl = true }, null, KvCommand.Run, false, rig.Config, cuda, false, false));
        IKvCache? seen = null;
        TurboQuantKv.Observer = k => seen = k;
        try { TurboQuantKv.CreateFactory(cuda, tq4)(rig.Config, 64); } finally { TurboQuantKv.Observer = null; }
        using var built = Assert.IsType<CudaHybridKvCacheHandle>(seen);
        Assert.Equal(4, cuda.Q4eTq!.Bits);
    }

    /// <summary>The fixture on CUDA: 100 tokens through the dense-to-sparse crossing against the CPU oracle (see the Vulkan twin for the near-tie allowance).</summary>
    [SkippableFact]
    public void Fixture_SparseRows_TrackTheCpuOracle()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Fixture());
        using var cuda = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Reference, out var g);
        using var _g = g;
        var ids = VulkanQwen4ExpParityTests.Ids(100, rig.Config.VocabSize, seed: 5);
        var errs = new List<double>();
        int pos = 0;
        using var kv = cuda.CreateKvCache(256);
        while (pos < ids.Length)
        {
            int n = Math.Min(pos < 52 ? 13 : 1, ids.Length - pos);
            var chunk = ids.AsSpan(pos, n).ToArray();
            var p = Enumerable.Range(pos, n).ToArray();
            var cpu = Q4eCudaRig.Row(rig.Cpu.Forward(chunk, p, -1), n - 1);
            using var t = cuda.Forward(chunk, p, -1, kv);
            var gpu = Q4eCudaRig.Row(t, t.Shape[0] - 1);   // this overload returns every row of the chunk: compare the LAST, like the CPU row
            pos += n;
            if (pos >= 40)
            {
                double e = VulkanQwen4ExpParityTests.Compare(cpu, gpu).RelL2;
                errs.Add(e);
                int ac = 0, ag = 0;
                for (int i = 1; i < cpu.Length; i++) { if (cpu[i] > cpu[ac]) ac = i; if (gpu[i] > gpu[ag]) ag = i; }
                output.WriteLine($"row end-pos {pos - 1} (chunk {n}): relL2 {e:E3} top1 cpu {ac} gpu {ag}");
            }
        }
        int tight = errs.Count(e => e < 1e-3);
        output.WriteLine($"TqQsa fixture, CUDA vs CPU oracle: {tight}/{errs.Count} rows below 1e-3, worst relL2 {errs.Max():E3}");
        Assert.True(tight >= errs.Count * 95 / 100, $"only {tight}/{errs.Count} rows are within 1e-3");
        Assert.True(errs.Max() < 5e-2);
    }
}
