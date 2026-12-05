using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>
/// #2239 PLE host step: the worker pool is ONE per model, owned by it, created thread-safely and disposed with it (it used to be one never-disposed
/// pool of up to 16 threads per PLE layer with a racy lazy init), and the row-parallel step is only taken for row widths that keep it bit-identical.
/// </summary>
public sealed unsafe class Qwen4ExpPleHostPoolTests : IDisposable
{
    private const int Ngram = 3, Hpn = 5, RowDim = 64, Kernel = 4, Eos = 7;
    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-plehost-" + Guid.NewGuid().ToString("N"));

    public Qwen4ExpPleHostPoolTests(ITestOutputHelper o) { _out = o; Directory.CreateDirectory(_dir); }
    public void Dispose() { try { Directory.Delete(_dir, true); } catch (IOException) { } }

    private static float[] Rand(int n, int seed, float scale = 1f)
    {
        var r = new Random(seed); var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)(r.NextDouble() * 2 - 1) * scale;
        return a;
    }
    private static float[] RandPositive(int n, int seed) { var a = Rand(n, seed); for (int i = 0; i < n; i++) a[i] = 0.5f + MathF.Abs(a[i]); return a; }

    private static (Qwen4ExpPleBranch Branch, GCHandle Pin) Build(int hc, int hidden, Qwen4ExpPleHostPool? pool)
    {
        int heads = (Ngram - 1) * Hpn;
        var vocab = new long[heads]; var offs = new long[heads]; long acc = 0;
        for (int h = 0; h < heads; h++) { vocab[h] = 97 + 13 * h; offs[h] = acc; acc += vocab[h]; }
        var table = Rand((int)acc * RowDim, 5);
        var pin = GCHandle.Alloc(table, GCHandleType.Pinned);
        int row = hc * hidden;
        var branch = new Qwen4ExpPleBranch(
            pin.AddrOfPinnedObject(), QuantizationType.F32, table.Length / RowDim, RowDim, Ngram, Hpn, Eos, Kernel, [1000003, 998244353, 1234567891], offs, vocab,
            hc, hidden, 1e-6f, RandPositive(row, 11), RandPositive(row, 12), RandPositive(row, 13),
            Qwen4ExpPle.TransposeConvWeight(Rand(row * Kernel, 14, 0.5f), row, Kernel),
            (_, _, _) => throw new InvalidOperationException(), (_, _, _) => throw new InvalidOperationException(),
            PleTableOptions.Disabled, hostPool: pool);
        return (branch, pin);
    }

    private static void Residuals(int hc, int hidden, int t, out int[] ids, out float[] res, out float[] key, out float[] val)
    {
        int row = hc * hidden;
        ids = Enumerable.Range(0, t).Select(i => (i * 31) % 190).ToArray();
        res = Rand(t * row, 1); key = Rand(t * row, 2); val = Rand(t * hidden, 3);
    }

    [Fact]
    public void SharedHolder_TwoBranches_UseOnePool_AndDisposeReleasesIt()
    {
        var holder = new Qwen4ExpPleHostPool();
        var (a, pa) = Build(4, 128, holder);
        var (b, pb) = Build(4, 128, holder);
        try
        {
            Assert.Same(a.HostPoolHolder, b.HostPoolHolder);
            Assert.Same(a.HostPool, b.HostPool);
            Assert.NotNull(a.HostPool);
            Assert.True(holder.OwnsPool);
            a.Dispose(); b.Dispose();                       // injected holder: the branches must not tear it down
            Assert.True(holder.OwnsPool);
            Assert.NotNull(b.HostPool);
            holder.Dispose();
            Assert.False(holder.OwnsPool);
            Assert.Null(a.HostPool);                         // disposed holder resolves to serial, never recreates a pool
            Assert.False(holder.OwnsPool);
        }
        finally { pa.Free(); pb.Free(); holder.Dispose(); }
    }

    [Fact]
    public void ConcurrentFirstUse_CreatesExactlyOnePool()
    {
        using var holder = new Qwen4ExpPleHostPool();
        var seen = new ComputeThreadPool?[32];
        using var gate = new ManualResetEventSlim();
        var threads = Enumerable.Range(0, seen.Length).Select(i => new Thread(() => { gate.Wait(); seen[i] = holder.Pool; })).ToArray();
        foreach (var t in threads) t.Start();
        gate.Set();
        foreach (var t in threads) t.Join();
        Assert.NotNull(seen[0]);
        Assert.All(seen, p => Assert.Same(seen[0], p));   // one pool: a racy init would hand different pools to different callers and leak all but one
    }

    [Fact]
    public void BranchWithoutAnInjectedHolder_OwnsOneAndDisposesIt()
    {
        var (a, pa) = Build(4, 128, null);
        try
        {
            Assert.NotNull(a.HostPool);
            var holder = a.HostPoolHolder;
            Assert.True(holder.OwnsPool);
            a.Dispose();
            Assert.False(holder.OwnsPool);
        }
        finally { pa.Free(); }
    }

    /// <summary>Two PLE layers, loaded and disposed twice: one holder per model shared by both layers, and its pool is gone once the model is disposed (the old code leaked one pool per layer per load).</summary>
    [Fact]
    public void ModelWithTwoPleLayers_LoadedAndDisposedTwice_LeavesNoPoolBehind()
    {
        var fx = Qwen4ExpReferenceFixture.Load("tiny_model_ple2.json");
        string path = Path.Combine(_dir, "tiny.gguf");
        File.WriteAllBytes(path, Qwen4ExpTinyGguf.Build(fx));
        var ids = fx.I64("ids").Select(v => (int)v).ToArray();
        for (int round = 0; round < 2; round++)
        {
            // Single-threaded model compute: no pool to borrow, so the PLE host step must create its own, ONCE for both layers.
            var (m, g, cfg) = ModelLoader.LoadFromGguf(path, ThreadingConfig.SingleThreaded);
            var model = (Qwen4ExpTransformerModel)m;
            Qwen4ExpPleHostPool holder;
            using (g) using (m)
            {
                Assert.Equal(2, cfg.Qwen4Exp!.Ple!.Layers.Count);
                m.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1).Dispose();
                holder = model.PleHostPool!;
                var branches = model.PleBranches.ToArray();
                Assert.Equal(2, branches.Length);
                Assert.All(branches, br => Assert.Same(holder, br.HostPoolHolder));
                Assert.True(holder.OwnsPool);
            }
            Assert.False(holder.OwnsPool);
            Assert.Null(holder.Pool);
        }
    }

    [Fact]
    public void RowWidthNotAMultipleOf256_StaysSerial_AndIsBitIdentical()
    {
        // hc * hidden = 288: not a multiple of 256, so the parallel split is not guaranteed bit-identical and must not run.
        var (branch, pin) = Build(3, 96, null);
        var (serial, pin2) = Build(3, 96, null);
        var (safe, pin3) = Build(4, 128, null);
        var (safeSerial, pin4) = Build(4, 128, null);
        try
        {
            Assert.False(branch.ParallelApplySafe);
            Assert.True(safe.ParallelApplySafe);
            Assert.NotNull(branch.HostPool);   // a pool exists: only the width guard keeps it off

            Residuals(3, 96, 96, out var ids, out var res, out var key, out var val);
            var resS = (float[])res.Clone(); var keyS = (float[])key.Clone();
            serial.ApplyProjectedSerial(ids, serial.CreateState(), resS, keyS, val);
            branch.ApplyProjected(ids, branch.CreateState(), res, key, val);
            Assert.Equal(0, branch.ParallelApplies);
            Assert.Equal(resS, res);

            // Evidence for the guard: the UNGUARDED parallel split on this width, against the same serial reference.
            Residuals(3, 96, 96, out _, out var res2, out var key2, out _);
            branch.ApplyProjectedParallelForTest(branch.HostPool!, ids, branch.CreateState(), res2, key2, val);
            int diff = 0; for (int i = 0; i < res2.Length; i++) if (BitConverter.SingleToInt32Bits(res2[i]) != BitConverter.SingleToInt32Bits(resS[i])) diff++;
            _out.WriteLine($"unguarded parallel split at row width 288: {diff} of {res2.Length} residual elements differ from serial");

            // Control: a width that IS a multiple of 256 takes the parallel path and matches.
            Residuals(4, 128, 96, out var ids3, out var res3, out var key3, out var val3);
            var res3S = (float[])res3.Clone(); var key3S = (float[])key3.Clone();
            safeSerial.ApplyProjectedSerial(ids3, safeSerial.CreateState(), res3S, key3S, val3);
            safe.ApplyProjected(ids3, safe.CreateState(), res3, key3, val3);
            Assert.Equal(1, safe.ParallelApplies);
            Assert.Equal(res3S, res3);
        }
        finally { pin.Free(); pin2.Free(); pin3.Free(); pin4.Free(); branch.Dispose(); serial.Dispose(); safe.Dispose(); safeSerial.Dispose(); }
    }
}
