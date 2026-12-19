using System.Diagnostics;
using DotLLM.Core.Configuration;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2425 lever-3 gate, opt-in (<c>DOTLLM_GEMM_SHAPE_PROBE=1</c>): the Muse Glimmer 1.5 Q4_K prefill shapes at n rows x {F32-B coopmat, F16-B
/// coopmat (<c>_bh</c>), int8-coopmat on Q8_1 rows (cm1)}. Weights device-local (as in a real run). Activations rotate across enough
/// buffers (>= 96 MB) that no operand is cache-resident from the previous dispatch ("cold"), i.e. the worst case of a GEMM whose producer
/// wrote its input long enough ago. The Q8_1 quantize is timed separately (in the model one quantize serves q/k/v/gate or gate/up).
/// Timing only: buffer contents are arbitrary.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanGlimmerOperandProbe
{
    private readonly ITestOutputHelper _out;
    public VulkanGlimmerOperandProbe(ITestOutputHelper output) => _out = output;

    [SkippableFact]
    public void Probe_GlimmerShapes_F32_F16_Q8_1()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GEMM_SHAPE_PROBE") == "1", "opt-in probe");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(MatMulQ4KGemmCoopmatKernel.IsSupportedOn(device, spvDir), "Q4_K coopmat kernel unsupported here.");
        using var kf32 = MatMulQ4KGemmCoopmatKernel.Create(device, spvDir);
        var kf16 = kf32.F16Activation ?? throw new InvalidOperationException("F16 activation GEMM unavailable");
        using var cm1 = MatMulMmqCm1Kernel.TryCreate(device, spvDir, QuantizationType.Q4_K);
        using var quant = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir);
        _out.WriteLine($"cm1 available: {cm1 is not null}, quantize available: {quant is not null}");
        var cmTiles = new List<(string Tag, MatMulMmqCm1Kernel K)>();
        foreach (var (tm, tn, t512) in new[] { (64, 128, false), (128, 64, false), (128, 128, false), (128, 128, true) })
            if (MatMulMmqCm1Kernel.TryCreateQ4KTileVariant(device, spvDir, tm, tn, t512) is { } kv)
                cmTiles.Add(($"cm1 {tm}x{tn}{(t512 ? "t512" : "")}", kv));
        using var cmTilesDispose = new DisposeAll(cmTiles.Select(t => (IDisposable)t.K));

        int[] ns = Environment.GetEnvironmentVariable("DOTLLM_GLIMMER_PROBE_N") is { Length: > 0 } nv
            ? nv.Split(',').Select(int.Parse).ToArray() : [512, 256];
        (string Name, int M, int K)[] shapes =
        [
            ("ffn down   ", 6656, 19968),
            ("ffn gate/up", 19968, 6656),
            ("attn o     ", 6656, 4096),
            ("attn q/gate", 4096, 6656),
        ];
        const int Reps = 8;
        foreach (int n in ns)
        foreach (var (name, m, k) in shapes)
        {
            long wBytes = (long)m * (k / 256) * 144;
            using var w = device.AllocateDeviceLocal((wBytes + 3) & ~3L);
            using var c = device.AllocateDeviceLocal((long)n * m * 4);
            int rot = (int)Math.Max(2, Math.Ceiling(96.0 * 1024 * 1024 / ((double)n * k * 4)));
            var b32 = Enumerable.Range(0, rot).Select(_ => device.AllocateDeviceLocal((long)n * k * 4)).ToArray();
            var b16 = Enumerable.Range(0, rot).Select(_ => device.AllocateDeviceLocal((long)n * k * 2)).ToArray();
            var xq = Enumerable.Range(0, rot).Select(_ => device.AllocateDeviceLocal(QuantizeQ8_1RowsKernel.PackedBytes(n, k))).ToArray();
            var xds = Enumerable.Range(0, rot).Select(_ => device.AllocateDeviceLocal(QuantizeQ8_1RowsKernel.ScaleBytes(n, k))).ToArray();
            {
                // Random Q4_K weights and activations (zero pages draw less power and can clock higher on this iGPU).
                var rng = new Random(0x2425 + m + k);
                byte[] host = new byte[(wBytes + 3) & ~3L];
                rng.NextBytes(host);
                for (long b = 0; b < wBytes / 144; b++)
                {
                    BitConverter.TryWriteBytes(host.AsSpan((int)(b * 144), 2), (Half)0.002f);
                    BitConverter.TryWriteBytes(host.AsSpan((int)(b * 144 + 2), 2), (Half)0.001f);
                }
                using (var staging = device.Allocate(host.Length)) device.UploadToDeviceLocal(host, staging, w);
                float[] act = new float[(long)n * k];
                for (int i = 0; i < act.Length; i++) act[i] = rng.NextSingle() * 2f - 1f;
                byte[] actBytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(act.AsSpan()).ToArray();
                Half[] actH = act.Select(v => (Half)v).ToArray();
                byte[] actHBytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(actH.AsSpan()).ToArray();
                using var st32 = device.Allocate(actBytes.Length);
                using var st16 = device.Allocate(actHBytes.Length);
                for (int i = 0; i < rot; i++)
                {
                    device.UploadToDeviceLocal(actBytes, st32, b32[i]);
                    device.UploadToDeviceLocal(actHBytes, st16, b16[i]);
                }
                if (quant is not null)
                {
                    using var ctx = device.CreateSubmitContext();
                    ctx.Begin();
                    for (int i = 0; i < rot; i++) quant.Record(ctx.CommandBuffer, b32[i], xq[i], xds[i], n, k);
                    ctx.SubmitAndWait();
                }
            }
            try
            {
                double Time(Action<nint, int> rec)
                {
                    double best = double.MaxValue;
                    for (int trial = 0; trial < 4; trial++)
                    {
                        using var ctx = device.CreateSubmitContext();
                        ctx.Begin();
                        for (int r = 0; r < Reps; r++) { rec(ctx.CommandBuffer, r % rot); KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer); }
                        var sw = Stopwatch.StartNew();
                        ctx.SubmitAndWait();
                        best = Math.Min(best, sw.Elapsed.TotalMilliseconds / Reps);
                    }
                    return best;
                }
                string T(double ms) => $"{ms,7:F3} ms {2.0 * m * k * n / (ms * 1e-3) / 1e12,5:F1} TF";
                // Two passes, arms interleaved, so a clock ramp cannot favour one arm.
                for (int pass = 0; pass < 2; pass++)
                {
                    double t32 = Time((cb, i) => kf32.Record(cb, w, b32[i], c, m, k, n));
                    double t16 = Time((cb, i) => kf16.Record(cb, w, b16[i], c, m, k, n));
                    string line = $"pass {pass} n={n,4} {name} m={m,5} k={k,5} rot={rot,2} | f32 {T(t32)} | f16 {T(t16)}";
                    if (cm1 is not null && cm1.SupportsK(k))
                    {
                        double tq = Time((cb, i) => cm1.Record(cb, w, xq[i], xds[i], c, m, k, n));
                        line += $" | q8_1 cm1 {T(tq)}";
                        foreach (var (tag, kv) in cmTiles)
                            line += $" | {tag} {T(Time((cb, i) => kv.Record(cb, w, xq[i], xds[i], c, m, k, n)))}";
                    }
                    if (quant is not null)
                    {
                        double tz = Time((cb, i) => quant.Record(cb, b32[i], xq[i], xds[i], n, k));
                        line += $" | quantize {tz,6:F3} ms";
                    }
                    _out.WriteLine(line);
                }
            }
            finally
            {
                foreach (var x in b32.Concat(b16).Concat(xq).Concat(xds)) x.Dispose();
            }
        }
    }
}

/// <summary>
/// #2425 D3, opt-in (<c>DOTLLM_GEMM_SHAPE_PROBE=1</c>): Q4_K MMVQ decode GEMV bandwidth at the Muse Glimmer shapes, alone and as the
/// model overlaps them (gate + up back to back with no barrier). Weights device-local and rotated across copies so the 32 MB cache cannot
/// serve a repeat; GB/s = weight bytes / time.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanGlimmerMmvqProbe
{
    private readonly ITestOutputHelper _out;
    public VulkanGlimmerMmvqProbe(ITestOutputHelper output) => _out = output;

    [SkippableFact]
    public void Probe_GlimmerGemvBandwidth()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GEMM_SHAPE_PROBE") == "1", "opt-in probe");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var mmvq8 = MatMulQ4KMmvqKernel.TryCreate(device, spvDir, sixteenPerLane: false);
        using var mmvq16 = MatMulQ4KMmvqKernel.TryCreate(device, spvDir, sixteenPerLane: true);
        Skip.If(mmvq8 is null || mmvq16 is null, "Q4_K MMVQ unavailable");
        (string Name, int M, int K, int Copies)[] shapes =
        [
            ("ffn gate/up", 19968, 6656, 3),
            ("ffn down   ", 6656, 19968, 3),
            ("attn q/gate", 4096, 6656, 8),
            ("attn o     ", 6656, 4096, 8),
            ("lm head    ", 202048, 6656, 1),
        ];
        foreach (var (name, m, k, copies) in shapes)
        {
            long wBytes = (long)m * (k / 256) * 144;
            var ws = Enumerable.Range(0, copies).Select(_ => device.AllocateDeviceLocal((wBytes + 3) & ~3L)).ToArray();
            using var xq = device.AllocateDeviceLocal(QuantizeQ8_1Kernel.PackedBytes(k));
            using var xds = device.AllocateDeviceLocal(QuantizeQ8_1Kernel.ScaleBytes(k));
            var outs = Enumerable.Range(0, 2).Select(_ => device.AllocateDeviceLocal((long)m * 4)).ToArray();
            // Real-looking Q4_K bytes (random quants and scales, small finite d / dmin), not the allocator's zero pages.
            {
                var rng = new Random(0x2425);
                byte[] host = new byte[(wBytes + 3) & ~3L];
                rng.NextBytes(host);
                for (long b = 0; b < wBytes / 144; b++)
                {
                    BitConverter.TryWriteBytes(host.AsSpan((int)(b * 144), 2), (Half)0.002f);
                    BitConverter.TryWriteBytes(host.AsSpan((int)(b * 144 + 2), 2), (Half)0.001f);
                }
                using var staging = device.Allocate(host.Length);
                foreach (var wb in ws) device.UploadToDeviceLocal(host, staging, wb);
            }
            try
            {
                double Time(MatMulQ4KMmvqKernel mmvq, bool pair)
                {
                    const int Reps = 12;
                    double best = double.MaxValue;
                    for (int trial = 0; trial < 4; trial++)
                    {
                        using var ctx = device.CreateSubmitContext();
                        ctx.Begin();
                        for (int r = 0; r < Reps; r++)
                        {
                            mmvq.Record(ctx.CommandBuffer, ws[r % copies], xq, xds, outs[0], m, k);
                            if (pair) mmvq.Record(ctx.CommandBuffer, ws[(r + 1) % copies], xq, xds, outs[1], m, k);
                            KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer);
                        }
                        var sw = Stopwatch.StartNew();
                        ctx.SubmitAndWait();
                        best = Math.Min(best, sw.Elapsed.TotalMilliseconds / Reps);
                    }
                    return best;
                }
                for (int pass = 0; pass < 2; pass++)
                {
                    foreach (var (tag, kern) in new[] { ("k8 ", mmvq8!), ("k16", mmvq16!) })
                    {
                        double t1 = Time(kern, false), t2 = copies > 1 ? Time(kern, true) : double.NaN;
                        _out.WriteLine($"pass {pass} {tag} {name} m={m,6} k={k,5} {wBytes / 1048576.0,6:F1} MiB | alone {t1,7:F3} ms {wBytes / (t1 * 1e-3) / 1e9,6:F1} GB/s"
                            + (copies > 1 ? $" | pair {t2,7:F3} ms {2 * wBytes / (t2 * 1e-3) / 1e9,6:F1} GB/s" : ""));
                    }
                }
            }
            finally
            {
                foreach (var b in ws.Concat(outs)) b.Dispose();
            }
        }
    }
}

internal sealed class DisposeAll(IEnumerable<IDisposable> items) : IDisposable
{
    private readonly List<IDisposable> _items = items.ToList();
    public void Dispose() { foreach (var d in _items) d.Dispose(); }
}
