using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239: the opt-in (<c>DOTLLM_MOE_ROUTER=q8_0</c>) router path (Q8_0 weights, no side-by-side copies, <c>RouterSelect == 0</c>) on Vulkan, against an independent double-precision reference built from the
/// checkpoint's own F32 <c>ffn_gate_inp</c> tensors, quantized here with <c>Quantize.FromFloat32</c>. The contract is F32 activations at EVERY row count: 1 row (the fused decode
/// chain, <c>xqReady: true</c>, which must NOT read the Q8_1 row), 8 rows (verify), 12 rows (the 9..16 multi-row GEMV) and 64 rows (the tiled GEMM, not coopmat). The control arm reads
/// the same weights with Q8_1 activations (selector 2, the pre-contract path) and MUST fall outside the bound, otherwise the bound could not see an activation-format bug.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanMoeRouterQ8DefaultPathTests
{
    private readonly ITestOutputHelper _out;
    public VulkanMoeRouterQ8DefaultPathTests(ITestOutputHelper output) => _out = output;

    /// <summary>Max relative L2 of the default Vulkan router logits against the double reference (only F32 accumulation order separates them).</summary>
    private const double Tol = 1e-5;

    private static double RelL2(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double n = 0, d = 0;
        for (int i = 0; i < a.Length; i++) { double x = a[i] - b[i]; n += x * x; d += (double)b[i] * b[i]; }
        return Math.Sqrt(n / Math.Max(d, 1e-30));
    }

    private (double contract, double q8Act, double f32Router, int slots) Measure(int rows, int select)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        string? prior = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER_ALL");
        if (select != 0) Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER_ALL", "1");
        try
        {
            VulkanQwen3MoeMoeUpload.RouterFormatOverride = QuantizationType.Q8_0;   // Q8_0 is opt-in (default F32)
            using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(21), spvDir);   // q35b-shaped, resident
            VulkanQwen3MoeMoeUpload.LayerBundle.RouterSelect = select;
            VulkanQwen3MoeHybridTransformerModel.RouterCapture = true;
            int V = rig.Config.VocabSize;
            var ids = VulkanQwen4ExpParityTests.Ids(rows, V, 13 + rows);
            rig.Vk.ResetSequenceState();
            rig.Vk.RouterShadowReset();
            using var t = rig.Vk.Forward(ids, Enumerable.Range(0, rows).ToArray(), -1);
            var (inp, lg, slots, r, e, h) = rig.Vk.RouterCaptureTake();
            Assert.Equal(rows, r);
            Assert.True(slots >= rig.Config.NumLayers, $"captured {slots} router sites");
            using var gguf = GgufFile.Open(rig.FilePath);
            double worstContract = 0, worstQ8Act = 0, worstF32Router = 0;
            for (int s = 0; s < slots; s++)
            {
                var d = gguf.TensorsByName[$"blk.{s}.ffn_gate_inp.weight"];
                var w = new float[(long)e * h];
                Dequantize.ToFloat32(gguf.TensorDataPointer(d), w.Length, d.QuantizationType, w);
                byte[] wq = Quantize.FromFloat32(w, w.Length, QuantizationType.Q8_0);
                var wdq = new float[w.Length]; fixed (byte* pq = wq) Dequantize.ToFloat32((nint)pq, w.Length, QuantizationType.Q8_0, wdq);
                var x = inp.AsSpan(s * r * h, r * h).ToArray();
                var refContract = new float[r * e]; var refF32 = new float[r * e]; var refQ8Act = new float[r * e];
                fixed (byte* pw = wq) fixed (float* px = x) fixed (float* po = refQ8Act) MatMul.GemmQ8_0(pw, px, po, e, h, r);   // the Q8-activation variant
                for (int tkn = 0; tkn < r; tkn++)
                    for (int ex = 0; ex < e; ex++)
                    {
                        double a = 0, b = 0;
                        for (int i = 0; i < h; i++) { a += (double)wdq[ex * h + i] * x[tkn * h + i]; b += (double)w[ex * h + i] * x[tkn * h + i]; }
                        refContract[tkn * e + ex] = (float)a; refF32[tkn * e + ex] = (float)b;
                    }
                var got = lg.AsSpan(s * r * e, r * e);
                worstContract = Math.Max(worstContract, RelL2(got, refContract));
                worstQ8Act = Math.Max(worstQ8Act, RelL2(got, refQ8Act));
                worstF32Router = Math.Max(worstF32Router, RelL2(got, refF32));
            }
            return (worstContract, worstQ8Act, worstF32Router, slots);
        }
        finally
        {
            VulkanQwen3MoeHybridTransformerModel.RouterCapture = false;
            VulkanQwen3MoeMoeUpload.LayerBundle.RouterSelect = 0;
            VulkanQwen3MoeMoeUpload.RouterFormatOverride = null;
            Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER_ALL", prior);
        }
    }

    [SkippableTheory]
    [InlineData(1)]    // fused decode chain, xqReady: true
    [InlineData(8)]    // verify rows (the Q8_1 multi-row MMVQ range before the contract)
    [InlineData(12)]   // 9..16-row multi GEMV
    [InlineData(64)]   // above 16 rows: tiled GEMM, not coopmat
    public void DefaultRouter_MatchesF32ActivationReference_AtEveryRowCount(int rows)
    {
        var (contract, q8Act, f32Router, slots) = Measure(rows, select: 0);
        _out.WriteLine($"rows={rows} over {slots} layers: relL2 vs the Q8-weight / F32-activation reference {contract:E3}; vs the Q8-activation variant {q8Act:E3}; vs the F32 router {f32Router:E3}");
        Assert.True(contract < Tol, $"default router logits are {contract:E3} from the reference");
        Assert.True(q8Act > 20 * Tol && f32Router > 20 * Tol, $"the bound cannot tell the default from a Q8-activation ({q8Act:E3}) or F32 router ({f32Router:E3}) path");
    }

    [SkippableTheory]
    [InlineData(1)]
    [InlineData(8)]
    public void Control_Q8WeightsWithQ8Activations_FallsOutsideTheBound(int rows)
    {
        // Selector 2 = the SAME Q8_0 weights read with Q8_1 activations (the pre-contract path, and the "Q8 input fed to the F32 contract" mutant).
        var (contract, q8Act, _, _) = Measure(rows, select: 2);
        _out.WriteLine($"control (select 2, rows={rows}): relL2 vs the contract {contract:E3}; vs the Q8-activation variant {q8Act:E3}");
        Assert.True(contract > 20 * Tol, $"control arm inert: the Q8-activation path stayed within {Tol:E1} of the contract ({contract:E3}), so the bound cannot see an activation-format bug");
    }
}
