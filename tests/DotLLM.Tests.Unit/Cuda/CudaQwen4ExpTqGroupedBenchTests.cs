using DotLLM.Core.Attention;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Kernel timing of the grouped TurboQuant QSA gather against its scalar twin (#2299 S1) at the released geometry (head_dim 256, 16 query heads over 2 KV heads, block 64,
/// budget 32 blocks = 2,111 keys). Opt-in (<c>DOTLLM_TQ_GROUPED_BENCH=1</c>; it measures, asserts nothing about speed) and meant for a GPU that nothing else is using.
/// Codes and norms are random (timing does not depend on the values); the selection is spread across the whole depth. The key count caps near 2,111 at both 4K and 32K, so
/// depth changes only the spread of the gathered rows over the cache.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen4ExpTqGroupedBenchTests(ITestOutputHelper output) : IDisposable
{
    private readonly List<IDisposable> _d = [];
    public void Dispose() { for (int i = _d.Count - 1; i >= 0; i--) _d[i].Dispose(); }

    private const int Bs = 64, Budget = 32, NH = 16, NKv = 2, D = 256, Iters = 300;

    private static float Time(CudaStream stream, Action launch)
    {
        CudaDriverApi.cuEventCreate(out nint a, 0).ThrowOnError(); CudaDriverApi.cuEventCreate(out nint b, 0).ThrowOnError();
        for (int i = 0; i < 20; i++) launch();
        stream.Synchronize();
        CudaDriverApi.cuEventRecord(a, stream.Handle).ThrowOnError();
        for (int i = 0; i < Iters; i++) launch();
        CudaDriverApi.cuEventRecord(b, stream.Handle).ThrowOnError();
        CudaDriverApi.cuEventSynchronize(b).ThrowOnError();
        CudaDriverApi.cuEventElapsedTime(out float ms, a, b).ThrowOnError();
        CudaDriverApi.cuEventDestroy_v2(a); CudaDriverApi.cuEventDestroy_v2(b);
        return ms * 1000f / Iters;
    }

    [SkippableTheory]
    [InlineData(8, 4096, 1)]
    [InlineData(8, 32768, 1)]
    [InlineData(4, 4096, 1)]
    [InlineData(4, 32768, 1)]
    [InlineData(8, 4096, 5)]
    [InlineData(8, 32768, 5)]
    public void Bench_GroupedVsScalar(int bits, int depth, int rows)
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_TQ_GROUPED_BENCH") == "1", "set DOTLLM_TQ_GROUPED_BENCH=1 to time the kernels");
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var ctx = CudaContext.Create(0); var stream = CudaStream.Create(); var k = new CudaKernels(ptx);
        _d.Add(ctx); _d.Add(stream); _d.Add(k);
        Skip.IfNot(k.HasQwen4ExpTq && k.HasQwen4ExpGqaTq(bits, D), "TurboQuant / grouped kernels not loaded");
        int cuv = new TurboQuantLayout(D, NKv, bits, TqNormFormat.F16).CodeUintsPerVec;
        int len = depth + 16;
        var rng = new Random(7);
        var words = new uint[(long)len * NKv * cuv + 1];
        for (long i = 0; i < words.Length; i++) words[i] = (uint)rng.NextInt64();
        var vwords = new uint[words.Length];
        for (long i = 0; i < vwords.Length; i++) vwords[i] = (uint)rng.NextInt64();
        var norms = new ushort[(len * NKv + 1) / 2 * 2];
        for (int i = 0; i < norms.Length; i++) norms[i] = BitConverter.HalfToUInt16Bits((Half)(0.5f + (float)rng.NextDouble()));
        var cen = new float[1 << bits];
        for (int i = 0; i < cen.Length; i++) cen[i] = (float)(rng.NextDouble() - 0.5) * 0.2f;
        var q = new float[rows * NH * D];
        for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() - 0.5);
        var positions = new int[rows];
        var sel = new int[rows * Budget];
        for (int r = 0; r < rows; r++)
        {
            positions[r] = depth + r;
            int nb = (positions[r] + 1) / Bs;
            var pool = Enumerable.Range(0, nb).OrderBy(_ => rng.Next()).Take(Budget).ToArray();
            Array.Copy(pool, 0, sel, r * Budget, Budget);
        }
        using var kc = PaddedBuffer.Of(words); using var vc = PaddedBuffer.Of(vwords); using var kn = PaddedBuffer.Of(norms); using var vn = PaddedBuffer.Of(norms);
        using var cb = PaddedBuffer.Of(cen); using var qb = PaddedBuffer.Of(q); using var sb = PaddedBuffer.Of(sel); using var pb = PaddedBuffer.Of(positions);
        using var ob = PaddedBuffer.Zeroed((long)rows * NH * D * 4);
        float scale = 1f / MathF.Sqrt(D);
        nint tkc = Q4ePageTables.Single(kc.Ptr), tvc = Q4ePageTables.Single(vc.Ptr), tkn = Q4ePageTables.Single(kn.Ptr), tvn = Q4ePageTables.Single(vn.Ptr);
        Action scalar = () => k.LaunchQ4eQsaAttentionTq(qb.Ptr, tkc, tvc, tkn, tvn, cb.Ptr, sb.Ptr, pb.Ptr, ob.Ptr, 0, rows, NH, NKv, D, Bs, Budget, scale, bits, cuv, 0, Q4ePageTables.SingleShift, stream.Handle);
        Action Grouped(int slices) => () => { k.Qwen4ExpGqaTqSlices = slices; k.LaunchQ4eQsaAttentionGqaTq(qb.Ptr, tkc, tvc, tkn, tvn, cb.Ptr, sb.Ptr, pb.Ptr, ob.Ptr, 0, rows, NH, NKv, D, Bs, Budget, scale, bits, cuv, 0, Q4ePageTables.SingleShift, stream.Handle); };
        var arms = new (string Name, Action Run)[] { ("scalar", scalar), ("grouped S=1", Grouped(1)), ("grouped S=2", Grouped(2)), ("grouped S=4", Grouped(4)), ("grouped S=8", Grouped(8)) };
        var samples = arms.ToDictionary(a => a.Name, _ => new List<float>());
        // ABBA over all arms, twice: forward then reverse, so clock ramp and drift hit every arm from both sides.
        for (int round = 0; round < 2; round++)
        {
            foreach (var a in arms) samples[a.Name].Add(Time(stream, a.Run));
            foreach (var a in arms.Reverse()) samples[a.Name].Add(Time(stream, a.Run));
        }
        foreach (var a in arms)
        {
            var s = samples[a.Name];
            output.WriteLine($"tq{bits} depth {depth} rows {rows} {a.Name,-12}: mean {s.Average():F1} us, range {s.Min():F1}..{s.Max():F1} us");
        }
        k.Qwen4ExpGqaTqSlices = null;
    }
}
