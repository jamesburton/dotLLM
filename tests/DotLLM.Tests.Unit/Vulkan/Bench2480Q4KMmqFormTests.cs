using DotLLM.Vulkan;
using DotLLM.Vulkan.Interop;
using DotLLM.Vulkan.Kernels;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2480 (gap T3): attributes the dp4a Q4_K MMQ prefill gap on the Intel Arc before any redesign ships. A 2x2 of
/// dot instruction (<c>OpSDotAccSat</c> vs <c>OpSDot</c> + add) x kernel form (ours: 256 threads x 16 outputs, nibbles
/// expanded to bytes in shared memory, four scale arrays; llama.cpp's: 128 threads x 32 outputs, packed nibbles, one
/// vec2 per block), plus the pre-#545 one-level arm, the one-level llama form, and subgroup pins, all in ONE process.
/// </summary>
/// <remarks>
/// <para>Arms (A = shipping):</para>
/// <list type="bullet">
/// <item>A <c>matmul_q4_k_mmq</c>, B <c>_sdot</c> (A with OpSDot), P <c>_pre545</c> (A one-level, register-pressure arm);</item>
/// <item>C <c>_l128_accsat</c> (D with OpSDotAccSat), D <c>_l128</c> (llama layout, OpSDot, two-level, rolled loops, fp16 scales: the
/// Intel default), U <c>_l128_unrolled</c> (the same layout literal-unrolled with f32 scales: the compile-form red arm), S
/// <c>_l128_spec1l</c> (spec-constant tile sizes, one-level: llama.cpp's own compile form);</item>
/// <item><c>A@s</c> / <c>D@s</c>: the same module pinned to <c>requiredSubgroupSize</c> s (8/16/32 where supported). No subgroup
/// operations are used, so pins are numerically inert.</item>
/// </list>
/// <para>
/// Before any timing, every arm is checked against the CPU F32 oracle at a ragged two-tile shape, and output identity is
/// asserted where it must hold: B and every A pin are bit-identical to A; C and every D pin are bit-identical to D. A fast
/// but wrong arm would poison the attribution, so a failing arm aborts the bench.
/// </para>
/// <para>
/// Timing: wall time of one submit + fence wait per dispatch (each dispatch is tens to hundreds of ms on the Arc, so
/// submit overhead is noise), order rotated every pass and reversed on odd passes, medians and min-max. Pipeline
/// statistics (<c>vkGetPipelineExecutableStatisticsKHR</c>: SIMD width, scratch, instructions on Intel) are printed per arm.
/// </para>
/// <para>Opt-in: <c>DOTLLM_2480_BENCH=1</c>. <c>DOTLLM_2480_ARMS</c> = comma list of arm labels to keep (default all);
/// <c>DOTLLM_2480_EXTRA</c> = comma list of extra shader names to add as arms; <c>DOTLLM_2480_STATS_ONLY=1</c> stops after the
/// statistics and the oracle gate;
/// <c>DOTLLM_2480_PASSES</c> (default 7); <c>DOTLLM_2480_SHAPES</c> = <c>glimmer</c> (default) or <c>small</c>.</para>
/// </remarks>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class Bench2480Q4KMmqFormTests
{
    private readonly ITestOutputHelper _out;
    public Bench2480Q4KMmqFormTests(ITestOutputHelper output) => _out = output;

    private static bool Enabled =>
        string.Equals(Environment.GetEnvironmentVariable("DOTLLM_2480_BENCH"), "1", StringComparison.Ordinal);

    private sealed record Arm(string Label, string Shader, uint Pin, string Group);

    /// <summary>(n, m, k): Glimmer 30B's prefill GEMMs at pp512 (FFN gate/up, FFN down, QKV).</summary>
    private static readonly (int n, int m, int k)[] GlimmerShapes =
    [
        (512, 19968, 6656),
        (512, 6656, 19968),
        (512, 4096, 6656),
    ];

    /// <summary>Small shapes for a quick run on a fast device (Strix).</summary>
    private static readonly (int n, int m, int k)[] SmallShapes =
    [
        (512, 8192, 2048),
        (512, 2048, 8192),
    ];

    [SkippableFact]
    public void Q4KMmq_KernelForm_2x2()
    {
        Skip.IfNot(Enabled, "DOTLLM_2480_BENCH=1 to enable.");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);

        // Statistics need CAPTURE_STATISTICS at pipeline creation; set it for this process before any pipeline exists.
        string? savedCapture = Environment.GetEnvironmentVariable(VulkanModule.CapturePipelineStatisticsEnvVar);
        Environment.SetEnvironmentVariable(VulkanModule.CapturePipelineStatisticsEnvVar, "1");
        try
        {
            Run(spvDir);
        }
        finally
        {
            Environment.SetEnvironmentVariable(VulkanModule.CapturePipelineStatisticsEnvVar, savedCapture);
        }
    }

    private void Run(string spvDir)
    {
        using var device = VulkanDevice.Create();
        Skip.IfNot(device.HasIntegerDotProduct, "No VK_KHR_shader_integer_dot_product.");

        var sb = new StringBuilder();
        sb.AppendLine(CultureInfo.InvariantCulture, $"Device: {device.DeviceName} (VendorId 0x{device.VendorId:X4}), subgroup default {device.SubgroupSize}, "
                    + $"control={device.HasSubgroupSizeControl} [{device.MinSubgroupSize}..{device.MaxSubgroupSize}]");

        var arms = new List<Arm>
        {
            new("A", MatMulQ4KMmqKernel.ShippingShaderName, 0, "ours"),
            new("B", "matmul_q4_k_mmq_sdot", 0, "ours"),
            new("P", "matmul_q4_k_mmq_pre545", 0, "ours-1l"),
            new("C", "matmul_q4_k_mmq_l128_accsat", 0, "llama"),
            new("D", MatMulQ4KMmqKernel.L128ShaderName, 0, "llama"),
            new("U", "matmul_q4_k_mmq_l128_unrolled", 0, "llama-unrolled"),
            new("S", "matmul_q4_k_mmq_l128_spec1l", 0, "llama-spec-1l"),
        };
        foreach (uint pin in new uint[] { 8, 16, 32 })
        {
            if (!device.HasSubgroupSizeControl || !device.SupportsRequiredSubgroupSize(pin, VkShaderStageFlags.Compute))
                continue;
            arms.Add(new($"A@{pin}", MatMulQ4KMmqKernel.ShippingShaderName, pin, "ours"));
            arms.Add(new($"D@{pin}", MatMulQ4KMmqKernel.L128ShaderName, pin, "llama"));
        }
        // Extra arms by shader name (any .spv with this kernel's bindings, push constants and 64x64 grid), so a new
        // candidate only needs its .spv dropped into bin/spv: DOTLLM_2480_EXTRA=matmul_q4_k_mmq_x1,matmul_q4_k_mmq_x2
        string? extra = Environment.GetEnvironmentVariable("DOTLLM_2480_EXTRA");
        if (!string.IsNullOrWhiteSpace(extra))
            foreach (string name in extra.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
                arms.Add(new(name.Replace("matmul_q4_k_mmq_", "", StringComparison.Ordinal), name, 0, "extra"));
        string? keep = Environment.GetEnvironmentVariable("DOTLLM_2480_ARMS");
        if (!string.IsNullOrWhiteSpace(keep))
        {
            var set = keep.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToHashSet(StringComparer.Ordinal);
            set.Add("A"); // the anchor is always kept
            arms = arms.Where(a => set.Contains(a.Label)).ToList();
        }

        using var quant = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir)
            ?? throw new Xunit.Sdk.XunitException("quantize_q8_1_rows.spv missing.");

        var kernels = new Dictionary<string, MatMulQ4KMmqKernel>(StringComparer.Ordinal);
        try
        {
            foreach (Arm arm in arms.ToList())
            {
                MatMulQ4KMmqKernel? k = MatMulQ4KMmqKernel.TryCreate(device, spvDir, arm.Shader, arm.Pin);
                if (k is null)
                {
                    sb.AppendLine(CultureInfo.InvariantCulture, $"  arm {arm.Label}: {arm.Shader}.spv missing, dropped");
                    arms.Remove(arm);
                    continue;
                }
                kernels[arm.Label] = k;
            }

            sb.AppendLine();
            sb.AppendLine("Pipeline executables / statistics:");
            foreach (Arm arm in arms)
                sb.AppendLine(CultureInfo.InvariantCulture, $"  {arm.Label,-6} {arm.Shader}{(arm.Pin != 0 ? $" pin={arm.Pin}" : "")}: {Describe(device, kernels[arm.Label].PipelineHandle)}");
            _out.WriteLine(sb.ToString());
            sb.Clear();

            OracleAndIdentityGate(device, quant, arms, kernels);
            if (string.Equals(Environment.GetEnvironmentVariable("DOTLLM_2480_STATS_ONLY"), "1", StringComparison.Ordinal))
                return;

            bool small = string.Equals(Environment.GetEnvironmentVariable("DOTLLM_2480_SHAPES"), "small", StringComparison.OrdinalIgnoreCase);
            int passes = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_2480_PASSES"), System.Globalization.CultureInfo.InvariantCulture, out int p) && p > 0 ? p : 7;
            foreach ((int n, int m, int k) in small ? SmallShapes : GlimmerShapes)
                TimeShape(device, quant, arms, kernels, n, m, k, passes);
        }
        finally
        {
            foreach (var k in kernels.Values) k.Dispose();
        }
    }

    private static string Describe(VulkanDevice device, nint pipeline)
    {
        if (!device.HasPipelineExecutableProperties) return "(VK_KHR_pipeline_executable_properties absent)";
        try
        {
            var execs = device.GetPipelineSubgroupSizes(pipeline);
            var parts = new List<string>();
            for (int i = 0; i < execs.Count; i++)
            {
                var stats = device.GetPipelineExecutableStatistics(pipeline, (uint)i);
                parts.Add($"[{execs[i].Name} subgroupSize={execs[i].SubgroupSize}; "
                        + string.Join("; ", stats.Select(s => $"{s.Name}={s.Value}")) + "]");
            }
            return parts.Count == 0 ? "(no executables)" : string.Join(" ", parts);
        }
        catch (Exception ex)
        {
            return $"(query failed: {ex.Message})";
        }
    }

    /// <summary>Every arm vs the CPU oracle at a ragged two-tile shape, plus the bit-identity groups.</summary>
    private void OracleAndIdentityGate(VulkanDevice device, QuantizeQ8_1RowsKernel quant, List<Arm> arms,
        Dictionary<string, MatMulQ4KMmqKernel> kernels)
    {
        const int n = 70, m = 130, k = 1024;
        var rng = new Random(0x2480);
        byte[] w = Q4KFixture.QuantizeRows(Q4KFixture.RandomFloats(rng, m * k, 0.1f), m, k);
        float[] b = Q4KFixture.RandomFloats(rng, n * k, 1.0f);
        float[] expected = Q4KFixture.CpuGemmQ4K(w, b, m, k, n);

        var outputs = new Dictionary<string, float[]>(StringComparer.Ordinal);
        using (var bufs = new Buffers(device, quant, w, b, n, m, k))
        {
            foreach (Arm arm in arms)
                outputs[arm.Label] = bufs.RunAndDownload(kernels[arm.Label]);
        }

        double ss = 0;
        foreach (float e in expected) ss += (double)e * e;
        double rms = Math.Sqrt(ss / expected.Length);
        var report = new StringBuilder("Oracle gate (n=70, m=130, k=1024; rel RMS error vs CPU F32 oracle):\n");
        foreach (Arm arm in arms)
        {
            float[] a = outputs[arm.Label];
            double es = 0;
            for (int i = 0; i < a.Length; i++) { double d = a[i] - expected[i]; es += d * d; }
            double rel = Math.Sqrt(es / a.Length) / rms;
            report.AppendLine(CultureInfo.InvariantCulture, $"  {arm.Label,-6} {rel:E3}");
            Assert.True(rel < 2e-2, $"arm {arm.Label} ({arm.Shader}) fails the oracle gate: rel RMS {rel:E3}");
        }
        foreach ((string anchor, string[] group) in new[] { ("A", new[] { "B", "A@8", "A@16", "A@32" }), ("D", new[] { "C", "D@8", "D@16", "D@32" }) })
        {
            if (!outputs.TryGetValue(anchor, out float[]? reference)) continue;
            foreach (string label in group)
            {
                if (!outputs.TryGetValue(label, out float[]? other)) continue;
                int diff = 0;
                for (int i = 0; i < reference.Length; i++)
                    if (BitConverter.SingleToInt32Bits(reference[i]) != BitConverter.SingleToInt32Bits(other[i])) diff++;
                report.AppendLine(CultureInfo.InvariantCulture, $"  bit-identity {label} vs {anchor}: {diff} differing of {reference.Length}");
                Assert.True(diff == 0, $"arm {label} must be bit-identical to {anchor}; {diff} outputs differ.");
            }
        }
        _out.WriteLine(report.ToString());
    }

    private void TimeShape(VulkanDevice device, QuantizeQ8_1RowsKernel quant, List<Arm> arms,
        Dictionary<string, MatMulQ4KMmqKernel> kernels, int n, int m, int k, int passes)
    {
        // Random valid Q4_K blocks: dp4a cost does not depend on the values, and CPU-quantizing 133M floats per shape
        // would dominate the run. fp16 d/dmin are kept small and finite.
        var rng = new Random(0x2480 + m + k);
        byte[] w = RandomQ4KBlocks(rng, m, k);
        float[] b = Q4KFixture.RandomFloats(rng, n * k, 1.0f);

        using var bufs = new Buffers(device, quant, w, b, n, m, k);
        var times = arms.ToDictionary(a => a.Label, _ => new List<double>(), StringComparer.Ordinal);

        foreach (Arm arm in arms) bufs.Time(kernels[arm.Label]); // warm-up: pipeline first-use, clocks
        for (int pass = 0; pass < passes; pass++)
        {
            var order = Enumerable.Range(0, arms.Count).Select(i => arms[(i + pass) % arms.Count]).ToList();
            if ((pass & 1) == 1) order.Reverse();
            foreach (Arm arm in order)
                times[arm.Label].Add(bufs.Time(kernels[arm.Label]));
        }

        // Cross-arm output agreement at the real shape (same random data): max |diff| vs A, relative to A's RMS.
        float[] refOut = bufs.RunAndDownload(kernels["A"]);
        double ss = 0;
        foreach (float v in refOut) ss += (double)v * v;
        double rms = Math.Sqrt(ss / refOut.Length);

        double flop = 2.0 * n * m * k;
        double aMed = Median(times["A"]);
        var sb = new StringBuilder();
        sb.AppendLine(CultureInfo.InvariantCulture, $"Shape n={n} m={m} k={k}: {passes} passes (median, min-max ms), ratio = A / arm (>1 = faster than shipping)");
        sb.AppendLine("| arm | shader | pin | ms median (min-max) | TFLOP/s | A/arm | max|d| vs A / rms |");
        sb.AppendLine("|---|---|---:|---:|---:|---:|---:|");
        foreach (Arm arm in arms)
        {
            var t = times[arm.Label];
            t.Sort();
            double med = Median(t);
            float[] o = bufs.RunAndDownload(kernels[arm.Label]);
            double maxD = 0;
            for (int i = 0; i < o.Length; i++) maxD = Math.Max(maxD, Math.Abs(o[i] - refOut[i]));
            sb.AppendLine(CultureInfo.InvariantCulture, $"| {arm.Label} | {arm.Shader} | {arm.Pin} | {med:F2} ({t[0]:F2}-{t[^1]:F2}) | {flop / (med * 1e9):F2} | {aMed / med:F3} | {maxD / rms:E2} |");
        }
        _out.WriteLine(sb.ToString());
    }

    private static double Median(List<double> xs)
    {
        var s = xs.OrderBy(x => x).ToList();
        return s.Count % 2 == 1 ? s[s.Count / 2] : 0.5 * (s[s.Count / 2 - 1] + s[s.Count / 2]);
    }

    private static byte[] RandomQ4KBlocks(Random rng, int m, int k)
    {
        int blocks = m * (k / Q4KFixture.Q4KGroupSize);
        var bytes = new byte[(long)blocks * Q4KFixture.Q4KBlockBytes];
        rng.NextBytes(bytes);
        for (long blk = 0; blk < blocks; blk++)
        {
            long o = blk * Q4KFixture.Q4KBlockBytes;
            ushort d = BitConverter.HalfToUInt16Bits((Half)(0.001f + 0.004f * rng.NextSingle()));
            ushort dmin = BitConverter.HalfToUInt16Bits((Half)(0.001f + 0.004f * rng.NextSingle()));
            bytes[o] = (byte)d; bytes[o + 1] = (byte)(d >> 8);
            bytes[o + 2] = (byte)dmin; bytes[o + 3] = (byte)(dmin >> 8);
        }
        return bytes;
    }

    /// <summary>Device buffers for one shape; the activation is quantized once (common to every arm, untimed).</summary>
    private sealed class Buffers : IDisposable
    {
        private readonly VulkanDevice _device;
        private readonly VulkanDevice.Buffer _w, _b, _xq, _xds, _c;
        private readonly int _n, _m, _k;

        public Buffers(VulkanDevice device, QuantizeQ8_1RowsKernel quant, byte[] w, float[] b, int n, int m, int k)
        {
            _device = device; _n = n; _m = m; _k = k;
            _w = device.Allocate(((long)w.Length + 3) & ~3L);
            _b = device.Allocate((long)n * k * sizeof(float));
            _xq = device.Allocate(QuantizeQ8_1RowsKernel.PackedBytes(n, k));
            _xds = device.Allocate(QuantizeQ8_1RowsKernel.ScaleBytes(n, k));
            _c = device.Allocate((long)n * m * sizeof(float));
            device.Upload(new ReadOnlySpan<byte>(w), _w);
            device.Upload(b, _b);
            using var ctx = device.CreateSubmitContext();
            ctx.Begin();
            quant.Record(ctx.CommandBuffer, _b, _xq, _xds, n, k);
            ctx.SubmitAndWait();
        }

        public double Time(MatMulQ4KMmqKernel kernel)
        {
            var sw = Stopwatch.StartNew();
            using var ctx = _device.CreateSubmitContext();
            ctx.Begin();
            kernel.Record(ctx.CommandBuffer, _w, _xq, _xds, _c, _m, _k, _n);
            ctx.SubmitAndWait();
            return sw.Elapsed.TotalMilliseconds;
        }

        public float[] RunAndDownload(MatMulQ4KMmqKernel kernel)
        {
            Time(kernel);
            var o = new float[(long)_n * _m];
            _device.Download(_c, o);
            return o;
        }

        public void Dispose()
        {
            _w.Dispose(); _b.Dispose(); _xq.Dispose(); _xds.Dispose(); _c.Dispose();
        }
    }
}
