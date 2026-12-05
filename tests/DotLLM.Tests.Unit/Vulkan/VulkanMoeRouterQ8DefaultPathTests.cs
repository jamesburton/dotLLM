using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239: the DEFAULT router path (Q8_0 weights, no side-by-side copies, <c>RouterSelect == 0</c>) on Vulkan, against an independent CPU Q8_0 reference built from the
/// checkpoint's own F32 <c>ffn_gate_inp</c> tensors. The 1-row case runs the fused decode chain, where the router reads the Q8_1 row the norm already quantized
/// (<c>xqReady: true</c>); the 8-row case runs the verify path (Q8_1 quantized in the router call). The control arm feeds F32 activations to the same Q8_0 weights
/// (diagnostic selector 5) and MUST fall outside the bound, otherwise the bound could not see an activation-format bug.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanMoeRouterQ8DefaultPathTests
{
    private readonly ITestOutputHelper _out;
    public VulkanMoeRouterQ8DefaultPathTests(ITestOutputHelper output) => _out = output;

    /// <summary>Max relative L2 of the default Vulkan router logits against the CPU Q8 reference (measured worst ~ see test output; F16 activation scale + FMA order only).</summary>
    private const double Tol = 2e-3;

    private static double RelL2(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double n = 0, d = 0;
        for (int i = 0; i < a.Length; i++) { double x = a[i] - b[i]; n += x * x; d += (double)b[i] * b[i]; }
        return Math.Sqrt(n / Math.Max(d, 1e-30));
    }

    private (double q8Act, double f32Act, double f32Router, int slots) Measure(int rows, int select)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        string? prior = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER_ALL");
        if (select != 0) Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER_ALL", "1");
        try
        {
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
            double worstQ8 = 0, worstF32Act = 0, worstF32Router = 0;
            for (int s = 0; s < slots; s++)
            {
                var d = gguf.TensorsByName[$"blk.{s}.ffn_gate_inp.weight"];
                var w = new float[(long)e * h];
                Dequantize.ToFloat32(gguf.TensorDataPointer(d), w.Length, d.QuantizationType, w);
                byte[] wq = Quantize.FromFloat32(w, w.Length, QuantizationType.Q8_0);
                var refQ8 = new float[r * e]; var refF32Act = new float[r * e]; var refF32 = new float[r * e];
                var x = inp.AsSpan(s * r * h, r * h).ToArray();
                fixed (byte* pw = wq) fixed (float* px = x) fixed (float* po = refQ8)
                    MatMul.GemmQ8_0(pw, px, po, e, h, r);
                var wdq = new float[w.Length]; fixed (byte* pq = wq) Dequantize.ToFloat32((nint)pq, w.Length, QuantizationType.Q8_0, wdq);
                for (int tkn = 0; tkn < r; tkn++)
                    for (int ex = 0; ex < e; ex++)
                    {
                        double a = 0, b = 0;
                        for (int i = 0; i < h; i++) { a += (double)wdq[ex * h + i] * x[tkn * h + i]; b += (double)w[ex * h + i] * x[tkn * h + i]; }
                        refF32Act[tkn * e + ex] = (float)a; refF32[tkn * e + ex] = (float)b;
                    }
                var got = lg.AsSpan(s * r * e, r * e);
                worstQ8 = Math.Max(worstQ8, RelL2(got, refQ8));
                worstF32Act = Math.Max(worstF32Act, RelL2(got, refF32Act));
                worstF32Router = Math.Max(worstF32Router, RelL2(got, refF32));
            }
            return (worstQ8, worstF32Act, worstF32Router, slots);
        }
        finally
        {
            VulkanQwen3MoeHybridTransformerModel.RouterCapture = false;
            VulkanQwen3MoeMoeUpload.LayerBundle.RouterSelect = 0;
            Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER_ALL", prior);
        }
    }

    [SkippableTheory]
    [InlineData(1)]   // fused decode chain, xqReady: true
    [InlineData(8)]   // verify rows, Q8_1 quantized in the call
    public void DefaultRouter_MatchesCpuQ8Reference_AndIsNotF32(int rows)
    {
        var (q8, f32Act, f32Router, slots) = Measure(rows, select: 0);
        _out.WriteLine($"rows={rows} over {slots} layers: relL2 vs CPU Q8 reference {q8:E3}; vs F32-activation reference {f32Act:E3}; vs F32 router {f32Router:E3}");
        Assert.True(q8 < Tol, $"default router logits are {q8:E3} from the CPU Q8_0 reference");
        // The reference gap must be wide enough to see: the default path reads Q8 activations, so it must be closer to the Q8 reference than to either alternative.
        Assert.True(f32Act > 3 * q8 && f32Router > 3 * q8, $"the bound cannot tell the default from an F32-activation ({f32Act:E3}) or F32 router ({f32Router:E3}) path");
    }

    [SkippableFact]
    public void Control_Q8WeightsWithF32Activations_FallsOutsideTheBound()
    {
        // Selector 5 = the SAME Q8_0 weights read with F32 activations (the "F32 input fed to the Q8 path" mutant). Rows = 1 so the diagnostic branch applies.
        var (q8, f32Act, _, _) = Measure(1, select: 5);
        _out.WriteLine($"control (select 5, rows=1): relL2 vs CPU Q8 reference {q8:E3}; vs F32-activation reference {f32Act:E3}");
        Assert.True(q8 > Tol, $"control arm inert: the F32-activation variant stayed within {Tol:E1} of the Q8 reference ({q8:E3}), so the default-path bound cannot see an activation-format bug");
        Assert.True(f32Act < Tol, $"control arm did not read F32 activations: {f32Act:E3} from the F32-activation reference");
    }
}
