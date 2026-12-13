using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2292 step 3: the in-place MoE expert MMQ (<c>moe_mmq_kquant.cu</c>) against a CPU reference, per weight type, on the shapes and row counts
/// qwen4exp prefill feeds it: gate/up 512 x 2048 and down 2048 x 512, one launch over a group of experts with 2, 7, 8, 63, 64, 65 and 300 rows
/// (tile edges either side of 32 and 64) and an empty expert between them.
/// <para>
/// The reference is the kernel's own contract: the CPU dequantization (<see cref="DotLLM.Cpu.Kernels.Dequantize.ToFloat32"/>) of the same blocks
/// times the activations quantized exactly as the kernel quantizes them (d = amax / 127 stored as F16, q = rne(x / d)), summed in double. Only
/// float rounding separates the two, so the gate is tight (relative L2 1e-4); every decode mutant must exceed it by 100x. The error against the
/// unquantized activations is printed: that is the q8 activation cost, the same as llama.cpp's MMQ.
/// </para>
/// Weight blocks: random blocks with finite scales for every type, plus REAL blocks of the Qwen4-35B-A3B UD-Q4_K_M experts when the model is
/// present (IQ4_XS layer 0 gate, Q4_K layer 8 gate, Q5_K layer 32 gate and layer 0 down, Q6_K layer 32 down).
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaMoeMmqKernelTests(ITestOutputHelper output)
{
    private static readonly int[] Rows = [2, 7, 0, 8, 63, 64, 65, 300];
    private const double Gate = 1e-4;

    private static string? FindPtxDir()
    {
        foreach (var dir in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            var full = Path.GetFullPath(dir);
            if (Directory.Exists(full) && File.Exists(Path.Combine(full, "moe_mmq_kquant.ptx"))) return full;
        }
        return null;
    }

    private static bool DriverPresent()
    {
        string lib = OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1";
        if (!NativeLibrary.TryLoad(lib, out nint h)) return false;
        NativeLibrary.Free(h);
        return Probe();
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static bool Probe() => CudaDevice.IsAvailable();

    internal static int BlockBytes(QuantizationType qt) => qt switch
    {
        QuantizationType.Q4_K => 144,
        QuantizationType.Q5_K => 176,
        QuantizationType.Q6_K => 210,
        QuantizationType.IQ4_XS => 136,
        QuantizationType.Q8_0 => 272,   // 8 blocks of 34 per 256 values
        _ => throw new ArgumentOutOfRangeException(nameof(qt)),
    };

    /// <summary>Random blocks of <paramref name="qt"/> with finite, modest scales (the F16 scale fields are overwritten).</summary>
    internal static byte[] RandomExperts(QuantizationType qt, int experts, int m, int k, int seed)
    {
        int bb = BlockBytes(qt), blocks = experts * m * (k / 256);
        var w = new byte[blocks * bb];
        var rng = new Random(seed);
        rng.NextBytes(w);
        for (int b = 0; b < blocks; b++)
        {
            var blk = w.AsSpan(b * bb, bb);
            float d = 0.002f + 0.01f * rng.NextSingle();
            switch (qt)
            {
                case QuantizationType.Q4_K or QuantizationType.Q5_K:
                    BitConverter.TryWriteBytes(blk[..2], (Half)d);
                    BitConverter.TryWriteBytes(blk.Slice(2, 2), (Half)(0.004f * rng.NextSingle()));
                    break;
                case QuantizationType.Q6_K:
                    BitConverter.TryWriteBytes(blk.Slice(208, 2), (Half)(d * 0.1f));
                    break;
                case QuantizationType.IQ4_XS:
                    BitConverter.TryWriteBytes(blk[..2], (Half)(d * 0.05f));
                    break;
                case QuantizationType.Q8_0:
                    for (int j = 0; j < 8; j++) BitConverter.TryWriteBytes(blk.Slice(34 * j, 2), (Half)(d * 0.1f * (0.5f + rng.NextSingle())));
                    break;
            }
        }
        return w;
    }

    /// <summary>The first <paramref name="experts"/> experts of a real 35B expert tensor, or null when the model is not present.</summary>
    /// <summary>The kernel has no M or K tail: a shape it would truncate (grid m / 64) must be refused, so the caller keeps its own path.</summary>
    [Theory]
    [InlineData(512, 2048, true)]
    [InlineData(2048, 512, true)]
    [InlineData(64, 256, true)]
    [InlineData(96, 2048, false)]
    [InlineData(512, 128, false)]
    [InlineData(0, 256, false)]
    public void ShapeGate_RefusesTilesTheKernelWouldTruncate(int m, int k, bool ok) => Assert.Equal(ok, CudaKernels.MoeMmqShapeOk(m, k));

    private static byte[]? RealExperts(string tensor, QuantizationType qt, int experts, int m, int k)
    {
        string? path = DotLLM.Tests.Unit.Models.Qwen4Exp.Qwen4Exp35BRealModelTests.FindGguf();
        if (path is null) return null;
        using var gguf = GgufFile.Open(path);
        if (!gguf.TensorsByName.TryGetValue(tensor, out var t)) return null;
        long matrix = (long)m * (k / 256) * BlockBytes(qt), bytes = experts * matrix;
        var w = new byte[bytes];
        // A routed bank holds every expert; a shared-expert tensor is one matrix, repeated here for each "expert" of the launch.
        bool bank = t.Shape.Rank >= 3;
        long have = bank ? bytes : matrix;
        if (!bank && t.Shape.ElementCount != (long)m * k) return null;
        var src = new ReadOnlySpan<byte>((void*)gguf.TensorDataPointer(t), (int)have);
        for (long o = 0; o < bytes; o += have) src.CopyTo(w.AsSpan((int)o, (int)have));
        return w;
    }

    /// <summary>Quantizes one row exactly as <c>moe_mmq_quantize_rows_f32</c> does and returns the dequantized activations it implies.</summary>
    internal static float[] EmulateQ8(ReadOnlySpan<float> x)
    {
        var o = new float[x.Length];
        for (int c = 0; c < x.Length; c += 32)
        {
            float a = 0;
            for (int i = 0; i < 32; i++) a = MathF.Max(a, MathF.Abs(x[c + i]));
            float d = a / 127f, id = a > 0 ? 1f / d : 0f;
            float dh = (float)(Half)d;
            for (int i = 0; i < 32; i++)
            {
                int q = (int)MathF.Round(x[c + i] * id, MidpointRounding.ToEven);
                q = Math.Clamp(q, -127, 127);
                o[c + i] = q * dh;
            }
        }
        return o;
    }

    private sealed record Result(double RelEmulated, double RelExact, float[] Y);

    private static Result Run(CudaKernels kernels, nint stream, QuantizationType qt, byte[] w, int m, int k, int seed)
    {
        int experts = Rows.Length, bb = BlockBytes(qt);
        long expertBytes = (long)m * (k / 256) * bb;
        int total = Rows.Sum();
        var rng = new Random(seed);
        var x = new float[(long)total * k];
        for (int i = 0; i < x.Length; i++) x[i] = (rng.NextSingle() * 2 - 1) * (rng.Next(50) == 0 ? 8f : 1f);

        var wf = new float[experts][];
        fixed (byte* wp = w)
            for (int e = 0; e < experts; e++)
            {
                wf[e] = new float[(long)m * k];
                DotLLM.Cpu.Kernels.Dequantize.ToFloat32((nint)(wp + e * expertBytes), (long)m * k, qt, wf[e]);
            }

        nint dw = 0, dx = 0, dy = 0, dq = 0;
        try
        {
            CudaDriverApi.cuMemAlloc_v2(out dw, (nuint)w.Length).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out dx, (nuint)(x.Length * sizeof(float))).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out dy, (nuint)((long)total * m * sizeof(float))).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out dq, (nuint)((long)total * (k + k / 32 * 4))).ThrowOnError();
            fixed (byte* wp = w) CudaDriverApi.cuMemcpyHtoD_v2(dw, (nint)wp, (nuint)w.Length).ThrowOnError();
            fixed (float* xp = x) CudaDriverApi.cuMemcpyHtoD_v2(dx, (nint)xp, (nuint)(x.Length * sizeof(float))).ThrowOnError();
            CudaDriverApi.cuMemsetD8_v2(dy, 0xFF, (nuint)((long)total * m * sizeof(float))).ThrowOnError();   // NaN: a row the kernel skips shows up

            var g = new CudaKernels.MoeMmqGroup();
            int n = 0, row = 0, maxRows = 0;
            var owner = new int[experts];
            for (int e = 0; e < experts; e++)
            {
                if (Rows[e] > 0) { g.W[n] = (ulong)(dw + (nint)(e * expertBytes)); g.RowStart[n] = row; owner[n] = e; n++; }
                row += Rows[e]; maxRows = Math.Max(maxRows, Rows[e]);
            }
            g.RowStart[n] = row;
            nint xmeta = dq + (nint)((long)total * k);
            kernels.LaunchMoeMmqQuantizeRows(dx, dq, xmeta, k, total, stream);
            kernels.LaunchMoeMmq(qt, g, n, maxRows, dq, xmeta, dy, m, k, stream);
            CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError();
            var y = new float[(long)total * m];
            fixed (float* yp = y) CudaDriverApi.cuMemcpyDtoH_v2((nint)yp, dy, (nuint)(y.Length * sizeof(float))).ThrowOnError();

            double num = 0, den = 0, numX = 0, denX = 0;
            row = 0;
            for (int e = 0; e < experts; e++)
            {
                for (int t = 0; t < Rows[e]; t++, row++)
                {
                    var xr = x.AsSpan((int)((long)row * k), k);
                    var xq = EmulateQ8(xr);
                    for (int r = 0; r < m; r++)
                    {
                        var wr = wf[e].AsSpan(r * k, k);
                        double refQ = 0, refX = 0;
                        for (int i = 0; i < k; i++) { refQ += (double)wr[i] * xq[i]; refX += (double)wr[i] * xr[i]; }
                        double got = y[(long)row * m + r];
                        if (double.IsNaN(got)) throw new Xunit.Sdk.XunitException($"row {row} (expert {e}, token {t}) output {r} not written (NaN)");
                        num += (got - refQ) * (got - refQ); den += refQ * refQ;
                        numX += (got - refX) * (got - refX); denX += refX * refX;
                    }
                }
            }
            return new Result(Math.Sqrt(num / den), Math.Sqrt(numX / denX), y);
        }
        finally
        {
            foreach (nint p in new[] { dw, dx, dy, dq }) if (p != 0) CudaDriverApi.cuMemFree_v2(p);
        }
    }

    public static TheoryData<QuantizationType, int, int> Shapes() => new()
    {
        { QuantizationType.IQ4_XS, 512, 2048 },
        { QuantizationType.Q4_K, 512, 2048 },
        { QuantizationType.Q5_K, 512, 2048 },
        { QuantizationType.Q5_K, 2048, 512 },
        { QuantizationType.Q6_K, 2048, 512 },
        { QuantizationType.Q6_K, 512, 2048 },
        { QuantizationType.Q4_K, 2048, 512 },
        { QuantizationType.IQ4_XS, 2048, 512 },
        { QuantizationType.Q8_0, 512, 2048 },   // the qwen4exp shared expert (gate / up)
        { QuantizationType.Q8_0, 2048, 512 },   // its down
        // One superblock (K = 256) and the smallest M tile: the Qwen3.5-MoE offload fixture's shapes (hidden = inter = 256).
        { QuantizationType.Q4_K, 256, 256 },
        { QuantizationType.Q5_K, 256, 256 },
        { QuantizationType.Q6_K, 256, 256 },
        { QuantizationType.IQ4_XS, 256, 256 },
        { QuantizationType.Q4_K, 64, 256 },
        { QuantizationType.Q6_K, 64, 256 },
    };

    /// <summary>Random blocks: every type, both shapes, within the gate of the emulated reference.</summary>
    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void RandomBlocks_MatchTheQ8Reference(QuantizationType qt, int m, int k)
    {
        using var rig = Rig.Create(qt);
        var r = Run(rig.Kernels, rig.Stream.Handle, qt, RandomExperts(qt, Rows.Length, m, k, seed: (int)qt * 31 + m), m, k, seed: 5);
        output.WriteLine($"{qt} {m}x{k} random ({(rig.Kernels.MoeMmqEmulated ? "dp4a emulation" : "mma.sync")}): relL2 vs q8 reference {r.RelEmulated:E2}, vs unquantized activations {r.RelExact:E2}");
        Assert.True(r.RelEmulated < Gate, $"relL2 {r.RelEmulated:E3} >= {Gate:E0}");
    }

    public static TheoryData<string, QuantizationType, int, int> RealTensors() => new()
    {
        { "blk.0.ffn_gate_exps.weight", QuantizationType.IQ4_XS, 512, 2048 },
        { "blk.8.ffn_gate_exps.weight", QuantizationType.Q4_K, 512, 2048 },
        { "blk.32.ffn_gate_exps.weight", QuantizationType.Q5_K, 512, 2048 },
        { "blk.0.ffn_down_exps.weight", QuantizationType.Q5_K, 2048, 512 },
        { "blk.32.ffn_down_exps.weight", QuantizationType.Q6_K, 2048, 512 },
        { "blk.10.ffn_gate_shexp.weight", QuantizationType.Q8_0, 512, 2048 },
        { "blk.10.ffn_down_shexp.weight", QuantizationType.Q8_0, 2048, 512 },
    };

    /// <summary>Real Qwen4-35B-A3B expert blocks (the scale and high-bit patterns random bytes do not have).</summary>
    [SkippableTheory]
    [MemberData(nameof(RealTensors))]
    public void RealExpertBlocks_MatchTheQ8Reference(string tensor, QuantizationType qt, int m, int k)
    {
        using var rig = Rig.Create(qt);
        var w = RealExperts(tensor, qt, Rows.Length, m, k);
        Skip.If(w is null, "Qwen4-35B-A3B UD-Q4_K_M GGUF not found (DOTLLM_QWEN4_35B_GGUF)");
        var r = Run(rig.Kernels, rig.Stream.Handle, qt, w!, m, k, seed: 9);
        output.WriteLine($"{tensor} ({qt} {m}x{k}): relL2 vs q8 reference {r.RelEmulated:E2}, vs unquantized activations {r.RelExact:E2}");
        Assert.True(r.RelEmulated < Gate, $"relL2 {r.RelEmulated:E3} >= {Gate:E0}");
    }

    /// <summary>The dp4a emulation of the m16n8k16 product (the fallback where mma.sync does not compile) gives the tensor-core result bit for bit.</summary>
    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Dp4aEmulation_IsBitIdenticalToMma(QuantizationType qt, int m, int k)
    {
        using var rig = Rig.Create(qt);
        Skip.If(rig.Kernels.MoeMmqEmulated, "mma.sync entry points not available here: nothing to compare the emulation with");
        var w = RandomExperts(qt, Rows.Length, m, k, seed: (int)qt * 31 + m);
        var a = Run(rig.Kernels, rig.Stream.Handle, qt, w, m, k, seed: 5);
        CudaKernels.TestMoeMmqForceDp4a = true;
        Result b;
        try { b = Run(rig.Kernels, rig.Stream.Handle, qt, w, m, k, seed: 5); }
        finally { CudaKernels.TestMoeMmqForceDp4a = false; }
        int diff = 0;
        for (int i = 0; i < a.Y.Length; i++) if (BitConverter.SingleToInt32Bits(a.Y[i]) != BitConverter.SingleToInt32Bits(b.Y[i])) diff++;
        output.WriteLine($"{qt} {m}x{k}: mma vs dp4a differing outputs {diff} of {a.Y.Length}");
        Assert.Equal(0, diff);
    }

    public static TheoryData<QuantizationType, int, int, int> Mutants() => new()
    {
        { QuantizationType.Q4_K, 512, 2048, 1 },     // min term dropped
        { QuantizationType.Q5_K, 512, 2048, 1 },     // min term dropped
        { QuantizationType.Q5_K, 2048, 512, 2 },     // fifth bit dropped
        { QuantizationType.Q6_K, 2048, 512, 3 },     // -32 offset not applied
        { QuantizationType.IQ4_XS, 512, 2048, 4 },   // neighbouring sub-block's scale
        { QuantizationType.Q8_0, 512, 2048, 5 },     // neighbouring block's scale
    };

    /// <summary>Negative controls: each decode mutant must leave the gate by at least 100x, on the same data that passes unmutated.</summary>
    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void DecodeMutant_FailsTheGate(QuantizationType qt, int m, int k, int mutant)
    {
        using var rig = Rig.Create(qt);
        var w = RandomExperts(qt, Rows.Length, m, k, seed: (int)qt * 31 + m);
        var clean = Run(rig.Kernels, rig.Stream.Handle, qt, w, m, k, seed: 5);
        Assert.True(clean.RelEmulated < Gate, $"unmutated arm already fails: {clean.RelEmulated:E3}");
        CudaKernels.TestMoeMmqMutant = mutant;
        try
        {
            var bad = Run(rig.Kernels, rig.Stream.Handle, qt, w, m, k, seed: 5);
            output.WriteLine($"{qt} mutant {mutant}: relL2 {bad.RelEmulated:E2} (clean {clean.RelEmulated:E2})");
            Assert.True(bad.RelEmulated > 100 * Gate, $"mutant {mutant} stayed at relL2 {bad.RelEmulated:E3}: the gate cannot see it");
        }
        finally { CudaKernels.TestMoeMmqMutant = 0; }
    }

    private sealed class Rig : IDisposable
    {
        public required CudaContext Context { get; init; }
        public required CudaStream Stream { get; init; }
        public required CudaKernels Kernels { get; init; }

        public static Rig Create(QuantizationType qt)
        {
            Skip.IfNot(DriverPresent(), "No CUDA GPU available");
            string? ptx = FindPtxDir();
            Skip.If(ptx is null, "moe_mmq_kquant.ptx not found");
            var ctx = CudaContext.Create(0);
            var stream = CudaStream.Create();
            var kernels = new CudaKernels(ptx!);
            if (!kernels.HasMoeMmq(qt))
            {
                string why = kernels.MoeMmqUnavailableReason ?? "disabled";
                kernels.Dispose(); stream.Dispose(); ctx.Dispose();
                Skip.If(true, $"in-place MoE MMQ for {qt} not available: {why}");
            }
            return new Rig { Context = ctx, Stream = stream, Kernels = kernels };
        }

        public void Dispose() { Kernels.Dispose(); Stream.Dispose(); Context.Dispose(); }
    }
}
