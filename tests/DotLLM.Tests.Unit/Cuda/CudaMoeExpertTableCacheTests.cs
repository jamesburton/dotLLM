using DotLLM.Core.Configuration;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using Xunit;
using DotLLM.Cuda.Architectures;
using Fixture = DotLLM.Tests.Unit.Cuda.CudaQwen3MoeHybridParityTests.CudaQwen3MoeHybridFixture;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2342: <c>CudaMoeScratch.ExpertTable</c> caches the per-layer device table of routed-expert pointers. It was keyed by the <see cref="CudaMoeLayerWeights"/> object, and the
/// qwen3moe-hybrid host builds a new one in every MoE call, so the cache never hit: one <c>cuMemAlloc</c> and one synchronous copy per layer per decoded token, all freed only when
/// the model was disposed. Now it is keyed by the bank, and a hit is checked against the pointers.
/// </summary>
/// <remarks>
/// Mutants (each fails a test): the old reference-keyed cache (the live count grows with the calls); a key on the first pointers that skips the content check (a bank that shares only
/// its first pointers reads the other bank's table); a key on the expert count alone (two layers share one table).
/// </remarks>
[Collection(CudaCollection.Name)]
[Trait("Category", "GPU")]
public sealed class CudaMoeExpertTableCacheTests : IDisposable
{
    private const int Experts = 8;

    public void Dispose() => CudaDriverApi.TestLedger = null;

    private static CudaMoeLayerWeights View(nint gate0, nint up0, nint down0, nint tailGate = 0) => new(
        numExperts: Experts, numExpertsPerTok: 2, hiddenSize: 64, moeIntermediateSize: 32, normTopKProb: true, router: 0,
        gateProj: Bank(gate0, tailGate), upProj: Bank(up0), downProj: Bank(down0),
        numSharedExperts: 0, sharedIntermediateSize: 0, sharedGateProj: null, sharedUpProj: null, sharedDownProj: null, sharedExpertGate: 0,
        precision: MoePrecision.F32,
        gateProjQuantType: QuantizationType.F32, upProjQuantType: QuantizationType.F32, downProjQuantType: QuantizationType.F32,
        sharedGateProjQuantType: QuantizationType.F32, sharedUpProjQuantType: QuantizationType.F32, sharedDownProjQuantType: QuantizationType.F32);

    private static nint[] Bank(nint first, nint tail = 0)
    {
        var b = new nint[Experts];
        for (int i = 0; i < Experts; i++) b[i] = first + i * 4096;
        if (tail != 0) b[Experts - 1] = tail;
        return b;
    }

    /// <summary>A small hybrid model, only for the CUDA context it makes current on this thread (the way the other model-based CUDA tests get one).</summary>
    private static Rig NewRig()
    {
        string? ptx = new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") }
            .Select(Path.GetFullPath).FirstOrDefault(d => Directory.Exists(d) && Directory.GetFiles(d, "*.ptx").Length > 0);
        Skip.If(ptx is null, "PTX files not found");
        var f = Fixture.Build(seed: 11);
        var m = CudaQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(f.Config, f.Layers, f.OutputNormWeight, f.TokenEmbedPtr, QuantizationType.F32, f.OutputWeightPtr, QuantizationType.F32,
            f.Config.VocabSize, f.Config.HiddenSize, deviceId: 0, ptxDir: ptx!);
        using (m.Forward([1, 2], [0, 1], -1)) { }
        return new Rig(f, m);
    }

    private sealed class Rig(Fixture f, CudaQwen3MoeHybridTransformerModel m) : IDisposable
    {
        public void Dispose() { m.Dispose(); f.Dispose(); }
    }

    private static unsafe long[] Read(nint table)
    {
        var host = new long[3 * Experts];
        fixed (long* p = host) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, table, (nuint)(host.Length * sizeof(long))).ThrowOnError();
        return host;
    }

    [SkippableFact]
    public void A_new_view_of_the_same_bank_every_call_reuses_one_table()
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
        using var rig = NewRig();
        CudaDriverApi.TestLedger = new();
        using var scratch = new CudaMoeScratch();
        nint first = scratch.ExpertTable(View(0x1000_0000, 0x2000_0000, 0x3000_0000));
        int live = CudaDriverApi.TestLedger.Count;
        for (int token = 0; token < 200; token++)
            Assert.Equal(first, scratch.ExpertTable(View(0x1000_0000, 0x2000_0000, 0x3000_0000)));   // the host's per-call view
        Assert.Equal(live, CudaDriverApi.TestLedger.Count);   // nothing allocated per token
        Assert.Equal(Bank(0x1000_0000).Select(p => (long)p), Read(first)[..Experts]);
    }

    [SkippableFact]
    public void Two_layers_and_a_changed_bank_get_their_own_correct_table()
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
        using var rig = NewRig();
        CudaDriverApi.TestLedger = new();
        var scratch = new CudaMoeScratch();
        nint a = scratch.ExpertTable(View(0x1000_0000, 0x2000_0000, 0x3000_0000));
        nint b = scratch.ExpertTable(View(0x4000_0000, 0x5000_0000, 0x6000_0000));
        Assert.NotEqual(a, b);
        Assert.Equal(Bank(0x4000_0000).Select(p => (long)p), Read(b)[..Experts]);
        // Another bank that shares only its first pointers: it must not read a's table.
        nint c = scratch.ExpertTable(View(0x1000_0000, 0x2000_0000, 0x3000_0000, tailGate: 0x7777_0000));
        Assert.Equal(0x7777_0000, Read(c)[Experts - 1]);
        Assert.Equal(0x7777_0000, Read(scratch.ExpertTable(View(0x1000_0000, 0x2000_0000, 0x3000_0000, tailGate: 0x7777_0000)))[Experts - 1]);
        scratch.Dispose();
        Assert.Empty(CudaDriverApi.TestLedger);   // every table, retired ones too, is freed with the scratch
    }
}
