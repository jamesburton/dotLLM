using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Tolerance + argmax parity test for the dp4a Q4_K MMQ prefill GEMM (issue #340):
/// <c>QuantizeQ8_1RowsKernel</c> (F32 B[N,K] → Q8_1 row-wise) followed by
/// <c>MatMulQ4KMmqKernel</c> (integer-dot GEMM against Q4_K weights, nibble-decoded
/// to int8 with the per-sub-block scale and the asymmetric min term).
/// </summary>
/// <remarks>
/// MMQ is NOT bit-exact vs the F32-in Q4_K GEMM (the activation rows are Q8_1-quantized
/// to int8 first). Compared against the byte-identical CPU F32 oracle
/// <see cref="Q4KFixture.CpuGemmQ4K"/> with per-token argmax (a wrong nibble-unpack /
/// scale / min term / row index shifts the argmax; int8-activation quant does not) plus
/// a loose abs/rel tolerance sized to the activation-quant floor. Skipped when the device
/// lacks <c>VK_KHR_shader_integer_dot_product</c>.
/// </remarks>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public class VulkanMatMulQ4KMmqKernelTests
{
    private const int Q4KGroupSize = 256;
    private const float RelTol = 3e-2f;

    private static readonly (int n, int m, int k)[] Shapes =
    [
        (2, 4, 256),          // one super-block per row, partial tile (bounds)
        (1, 1, 256),          // single-cell output
        (17, 33, 512),        // non-multiple-of-tile N/M, 2 super-blocks
        (8, 2048, 2048),      // Llama-3.2-1B q/o projection (small prefill batch)
        (16, 8192, 2048),     // Llama-3.2-1B gate/up projection
        (16, 2048, 8192),     // Llama-3.2-1B down projection
        (7, 4, 768),          // K=768, blocksPerRow=3 (odd)
        (70, 130, 1024),      // #2480: >1 tile on both axes with ragged M and N tails, 4 super-blocks
    ];

    /// <summary>
    /// Every Q4_K MMQ form a device can be routed to (#2480): the shipping 256-thread kernel, the llama.cpp-layout
    /// <c>l128</c> form (the Intel default), and the 2x2 probe arms. Each runs on any integer-dot device, so Strix
    /// exercises the Intel form too.
    /// </summary>
    public static IEnumerable<object[]> Cases()
    {
        string[] shaders =
        [
            MatMulQ4KMmqKernel.ShippingShaderName,
            MatMulQ4KMmqKernel.L128ShaderName,
            "matmul_q4_k_mmq_sdot",
            "matmul_q4_k_mmq_l128_accsat",
            "matmul_q4_k_mmq_l128_unrolled",
            "matmul_q4_k_mmq_l128_spec1l",
            "matmul_q4_k_mmq_l128_f32b",
        ];
        foreach (string shader in shaders)
            foreach ((int n, int m, int k) in Shapes)
                yield return [shader, n, m, k];
    }

    /// <summary>The forms that stage the scale pairs as fp16x2 in shared memory (<c>MMQ_L128_F16SCALE=1</c>).</summary>
    private static readonly HashSet<string> F16ScaleShaders =
    [
        MatMulQ4KMmqKernel.L128ShaderName,
        "matmul_q4_k_mmq_l128_accsat",
        "matmul_q4_k_mmq_l128_spec1l",
    ];

    private static readonly (int n, int m, int k)[] HeterogeneousShapes =
    [
        (2, 4, 256),
        (17, 33, 512),
        (7, 4, 768),
        (70, 130, 1024),
    ];

    public static IEnumerable<object[]> HeterogeneousCases()
    {
        foreach (object[] c in Cases())
        {
            var shape = ((int)c[1], (int)c[2], (int)c[3]);
            if (Array.IndexOf(HeterogeneousShapes, shape) >= 0)
                yield return c;
        }
    }

    public static IEnumerable<object[]> SmallActivationCases()
    {
        foreach (object[] c in Cases())
        {
            if ((int)c[1] != 17) continue;   // one shape, (17, 33, 512)
            yield return [c[0], 1e-3f];
            yield return [c[0], 1e-5f];
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void Mmq_MatchesF32Oracle_ArgmaxAndTolerance(string shader, int n, int m, int k)
    {
        var rng = new Random(0x4C + n * 13 + m * 7 + k * 3);
        float[] weightsF32 = Q4KFixture.RandomFloats(rng, m * k, range: 0.1f);
        float[] inputB = Q4KFixture.RandomFloats(rng, n * k, range: 1.0f);
        (float[] expected, float[] actual) = Run(shader, weightsF32, inputB, n, m, k);
        AssertParity(expected, actual, m, k, n);
    }

    /// <summary>
    /// #2480 review: the uniform fixture above quantises every sub-block's 6-bit scale and min near 63, so the high
    /// two bits of every packed scale byte are 3 and a kernel reading them from the wrong byte (or swapping the scale
    /// and min sources) passes. <see cref="Q4KFixture.HeterogeneousWeights"/> spreads the scales over 0..63 and
    /// decouples the mins; <see cref="Q4KFixtureStrengthTests"/> proves the bits really vary.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(HeterogeneousCases))]
    public void Mmq_HeterogeneousSubBlocks_MatchesF32Oracle(string shader, int n, int m, int k)
    {
        var rng = new Random(0x2480 + n * 13 + m * 7 + k * 3);
        float[] weightsF32 = Q4KFixture.HeterogeneousWeights(rng, m, k, range: 0.1f);
        float[] inputB = Q4KFixture.RandomFloats(rng, n * k, range: 1.0f);
        (float[] expected, float[] actual) = Run(shader, weightsF32, inputB, n, m, k);
        AssertParity(expected, actual, m, k, n);
    }

    /// <summary>
    /// #2480 review: small activations. The fp16x2 forms stage (d_x, s_x) as fp16, where d_x = amax/127 turns
    /// subnormal below amax ~7.8e-3 and flushes below amax ~3.8e-6. amax 1e-3 must stay in tolerance on every form;
    /// amax 1e-5 (d_x ~7.9e-8, about one fp16 subnormal step) is a documented limit of the fp16 forms
    /// (docs/PRECISION.md; llama.cpp's block_q8_1 stores the same pair as fp16) and must pass on the f32 forms.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(SmallActivationCases))]
    public void Mmq_SmallActivations_WithinToleranceOrDocumentedLimit(string shader, float amax)
    {
        const int n = 17, m = 33, k = 512;
        var rng = new Random(0x2481 + (int)(1.0f / amax));
        float[] weightsF32 = Q4KFixture.HeterogeneousWeights(rng, m, k, range: 0.1f);
        float[] inputB = Q4KFixture.RandomFloats(rng, n * k, range: amax);
        (float[] expected, float[] actual) = Run(shader, weightsF32, inputB, n, m, k);

        if (amax < 1e-4f && F16ScaleShaders.Contains(shader))
        {
            double se = 0, ss = 0;
            for (int i = 0; i < expected.Length; i++)
            {
                double d = expected[i] - actual[i];
                se += d * d;
                ss += (double)expected[i] * expected[i];
            }
            Skip.If(true, $"documented fp16 (d_x, s_x) limit at amax {amax:G2}: rel RMS error " +
                          $"{Math.Sqrt(se / Math.Max(ss, 1e-300)):G3} (docs/PRECISION.md, #2480)");
        }

        AssertParity(expected, actual, m, k, n);
    }

    private static (float[] expected, float[] actual) Run(string shader, float[] weightsF32, float[] inputB, int n, int m, int k)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);

        using var device = VulkanDevice.Create();
        Skip.IfNot(device.HasIntegerDotProduct,
            "Device does not advertise VK_KHR_shader_integer_dot_product — MMQ path is unavailable here.");

        using var quant = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir)
            ?? throw new Xunit.Sdk.XunitException("quantize_q8_1_rows.spv missing.");
        using var mmq = MatMulQ4KMmqKernel.TryCreate(device, spvDir, shader)
            ?? throw new Xunit.Sdk.XunitException($"{shader}.spv missing or unsupported.");

        byte[] weightsQ4K = Q4KFixture.QuantizeRows(weightsF32, m, k);
        float[] expected = Q4KFixture.CpuGemmQ4K(weightsQ4K, inputB, m, k, n);

        long weightsBufBytes = ((long)weightsQ4K.Length + 3) & ~3L;
        using var bufW = device.Allocate(weightsBufBytes);
        using var bufB = device.Allocate((long)n * k * sizeof(float));
        using var bufXq = device.Allocate(QuantizeQ8_1RowsKernel.PackedBytes(n, k));
        using var bufXds = device.Allocate(QuantizeQ8_1RowsKernel.ScaleBytes(n, k));
        using var bufC = device.Allocate((long)n * m * sizeof(float));

        device.Upload(new ReadOnlySpan<byte>(weightsQ4K), bufW);
        device.Upload(inputB, bufB);

        using (var ctx = device.CreateSubmitContext())
        {
            ctx.Begin();
            quant.Record(ctx.CommandBuffer, bufB, bufXq, bufXds, n, k);
            DotLLM.Vulkan.Kernels.KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer);
            mmq.Record(ctx.CommandBuffer, bufW, bufXq, bufXds, bufC, m, k, n);
            ctx.SubmitAndWait();
        }

        float[] actual = new float[n * m];
        device.Download(bufC, actual);
        return (expected, actual);
    }

    private static void AssertParity(float[] expected, float[] actual, int m, int k, int n)
    {
        Assert.Equal(expected.Length, actual.Length);

        double ss = 0;
        for (int i = 0; i < expected.Length; i++) ss += (double)expected[i] * expected[i];
        float rms = (float)Math.Sqrt(ss / Math.Max(1, expected.Length));
        float absTol = MathF.Max(rms, 1e-6f) * RelTol;

        // Per-token argmax; near-tied maxima can flip under activation quant, so a
        // mismatch only fails when the oracle ranks the kernel's pick materially lower.
        for (int t = 0; t < n; t++)
        {
            int argE = 0, argA = 0;
            for (int i = 1; i < m; i++)
            {
                if (expected[t * m + i] > expected[t * m + argE]) argE = i;
                if (actual[t * m + i] > actual[t * m + argA]) argA = i;
            }
            float oracleMax = expected[t * m + argE];
            float oracleAtMmqArg = expected[t * m + argA];
            Assert.True(argE == argA || (oracleMax - oracleAtMmqArg) <= absTol,
                $"Argmax mismatch (n={n},m={m},k={k}) row {t}: oracle={argE} " +
                $"({oracleMax:G6}), mmq={argA} (oracle@{argA}={oracleAtMmqArg:G6}, " +
                $"gap={oracleMax - oracleAtMmqArg:G6} > absTol={absTol:G6}).");
        }

        int errors = 0;
        float maxAbs = 0, maxRel = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            float e = expected[i], a = actual[i];
            float diff = MathF.Abs(e - a);
            float rel = diff / MathF.Max(MathF.Abs(e), 1e-7f);
            if (diff > maxAbs) maxAbs = diff;
            if (rel > maxRel) maxRel = rel;
            if (diff > absTol && rel > RelTol) errors++;
        }
        Assert.True(errors == 0,
            $"MMQ drift exceeded tolerance (n={n},m={m},k={k}): errors={errors}/{expected.Length}, " +
            $"maxAbs={maxAbs:G9}, maxRel={maxRel:G9}, absTol={absTol:G9}.");
    }
}

/// <summary>
/// CPU-only guard that <see cref="Q4KFixture.HeterogeneousWeights"/> can discriminate what it was built for (#2480 review):
/// the packed high bits of the sub-block 4..7 scales (bits 6-7 of bytes 0..3) and mins (bits 6-7 of bytes 4..7) must take
/// several values and must differ from each other, or a wrong-source-byte mutant is unobservable.
/// </summary>
public class Q4KFixtureStrengthTests
{
    [Fact]
    public void HeterogeneousWeights_SpreadScaleAndMinHighBits()
    {
        const int m = 33, k = 512;
        byte[] q = Q4KFixture.QuantizeRows(Q4KFixture.HeterogeneousWeights(new Random(7), m, k, 0.1f), m, k);
        var scHi = new HashSet<int>();
        var mnHi = new HashSet<int>();
        int differ = 0, scNeMn = 0;
        for (int blk = 0; blk < q.Length / Q4KFixture.Q4KBlockBytes; blk++)
        {
            int s = blk * Q4KFixture.Q4KBlockBytes + 4;
            for (int j = 0; j < 4; j++)
            {
                int a = q[s + j] >> 6, b = q[s + j + 4] >> 6;
                scHi.Add(a);
                mnHi.Add(b);
                if (a != b) differ++;
                if ((q[s + j] & 63) != (q[s + j + 4] & 63)) scNeMn++;
            }
        }
        Assert.True(scHi.Count >= 3 && mnHi.Count >= 3, $"high-bit values: sc {scHi.Count}, mn {mnHi.Count}");
        Assert.True(differ > 0 && scNeMn > 0, $"sc/mn high bits differ in {differ} slots, low bits in {scNeMn}");
    }

    [Fact]
    public void UniformWeights_HaveConstantHighBits_WhichIsWhyTheyCannotDiscriminate()
    {
        const int m = 33, k = 512;
        byte[] q = Q4KFixture.QuantizeRows(Q4KFixture.RandomFloats(new Random(7), m * k, 0.1f), m, k);
        var hi = new HashSet<int>();
        for (int blk = 0; blk < q.Length / Q4KFixture.Q4KBlockBytes; blk++)
            for (int j = 0; j < 8; j++)
                hi.Add(q[blk * Q4KFixture.Q4KBlockBytes + 4 + j] >> 6);
        Assert.True(hi.Count <= 2, $"uniform fixture high bits took {hi.Count} values");
    }
}
