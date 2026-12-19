using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Rounding-mode probe of every F32 -> F16 conversion path our Vulkan shaders use (#2246): <c>float16_t(x)</c>, <c>f16vec4(v)</c>, <c>f16vec2(v)</c>, <c>packHalf2x16</c>,
/// a register convert read back through <c>packFloat2x16</c>, and the explicit-RNE helpers of <c>f16_rne.glsl</c>. Each path is run on the same inputs and classified against
/// two CPU references: round-to-nearest-even (.NET <see cref="Half"/>) and round-toward-zero (RNE, then one ULP back toward zero when the RNE value is larger in magnitude).
/// The inputs are exact ties, their F32 neighbours, sub-/super-half-ULP values, subnormal-range and overflow-range values, so the two modes disagree on a large share of them
/// (asserted: a probe that cannot tell RTZ from RNE is worthless). Two kernels: default conversions, and the module-level <c>RoundingModeRTE</c> execution mode.
/// </summary>
public sealed class F16RoundingProbeTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly VulkanDevice? _dev;
    private readonly string _spv = Inkling2VulkanTests.SpvDir();

    public F16RoundingProbeTests(ITestOutputHelper output)
    {
        _output = output;
        if (Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") != "1" && VulkanDevice.IsAvailable()) _dev = VulkanDevice.Create();
    }

    public void Dispose() => _dev?.Dispose();

    private static readonly string[] PathNames = ["float16_t(x) store", "uint(packFloat2x16(float16_t(x)))", "f16vec4(v) store", "f16vec2(v) store", "packHalf2x16(v.xy)", "f32ToF16Rne(x)", "f32ToF16Rne(vec4)", "packHalf2x16Rne(v.xy)"];

    /// <summary>Round-toward-zero reference: the RNE half, stepped one ULP back toward zero when it overshoots |x|. Overflow gives 65504, infinity stays infinity.</summary>
    internal static ushort RtzBits(float f)
    {
        Half h = (Half)f;
        if (Half.IsNaN(h) || float.IsInfinity(f)) return BitConverter.HalfToUInt16Bits(h);
        if (Math.Abs((double)(float)h) > Math.Abs((double)f)) h = (h > Half.Zero || (h == Half.Zero && !Half.IsNegative(h))) ? Half.BitDecrement(h) : Half.BitIncrement(h);
        return BitConverter.HalfToUInt16Bits(h);
    }

    private static bool IsHalfNaN(ushort h) => (h & 0x7C00) == 0x7C00 && (h & 0x03FF) != 0;

    internal static uint[] Inputs()
    {
        var l = new List<uint>(Inkling2F16RoundingTests.Inputs());
        // quarter / three-quarter points of every half interval (clearly below / above the tie) in the normal and subnormal range: RTZ and RNE differ above the tie only
        for (int h = 0; h < 0x7BFF; h += 7)
        {
            double a = (double)BitConverter.UInt16BitsToHalf((ushort)h), b = (double)BitConverter.UInt16BitsToHalf((ushort)(h + 1));
            foreach (double fr in new[] { 0.25, 0.75, 0.999 }) { float f = (float)(a + (b - a) * fr); l.Add(BitConverter.SingleToUInt32Bits(f)); l.Add(BitConverter.SingleToUInt32Bits(-f)); }
        }
        while (l.Count % 4 != 0) l.Add(0);
        return [.. l];
    }

    private ushort[][] Run(string kernel, uint[] bits)
    {
        var dev = _dev!;
        using var k = new OlalaKernel(dev, _spv, kernel, 9, 1);
        int n = bits.Length;
        var inB = dev.AllocateDeviceLocal(n * 4L); dev.Upload(MemoryMarshal.AsBytes(bits.AsSpan()), inB);
        var outs = new VulkanDevice.Buffer[8];
        for (int i = 0; i < outs.Length; i++) outs[i] = dev.AllocateDeviceLocal(n * 4L);
        // bindings: in, scalar, vec4, vec2, pack, bitsReg, helper, helper4
        using (var sub = dev.CreateSubmitContext())
        {
            sub.Begin();
            KernelSupport.HostToComputeBarrier(sub.CommandBuffer);
            k.Record(sub.CommandBuffer, [inB, outs[0], outs[1], outs[2], outs[3], outs[4], outs[5], outs[6], outs[7]], [(uint)(n / 4)], (uint)((n / 4 + 63) / 64), 1, 1);
            sub.SubmitAndWait();
        }
        // result order: scalar, bitsReg, vec4, vec2, pack, helper, helper4 (matches PathNames)
        int[] sel = [0, 4, 1, 2, 3, 5, 6, 7];
        var res = new ushort[8][];
        for (int p = 0; p < 8; p++)
        {
            var raw = new float[n]; dev.Download(outs[sel[p]], raw);
            var words = MemoryMarshal.Cast<float, ushort>(raw.AsSpan());
            res[p] = p == 1 ? Enumerable.Range(0, n).Select(i => (ushort)(BitConverter.SingleToUInt32Bits(raw[i]) & 0xFFFF)).ToArray() : words[..n].ToArray();
        }
        inB.Dispose(); foreach (var o in outs) o.Dispose();
        return res;
    }

    /// <summary>Per path: counts of inputs matching RNE / RTZ / neither, split into normal / subnormal / overflow range.</summary>
    private (string Verdict, int Neither) Classify(string name, ushort[] got, uint[] bits, int[] sep) => Classify(name, got, bits.Select(BitConverter.UInt32BitsToSingle).ToArray(), sep);

    private (string Verdict, int Neither) Classify(string name, ushort[] got, float[] vals, int[] sep)
    {
        int[,] c = new int[3, 3];   // [range][rne, rtz, neither]
        int total = 0; string first = "";
        for (int i = 0; i < vals.Length; i++)
        {
            float f = vals[i];
            if (float.IsNaN(f)) { if (!IsHalfNaN(got[i])) { c[0, 2]++; if (first.Length == 0) first = $"NaN->0x{got[i]:X4}"; } continue; }
            ushort rne = BitConverter.HalfToUInt16Bits((Half)f), rtz = RtzBits(f);
            float a = MathF.Abs(f);
            int r = a >= 65520f ? 2 : (a < 6.103515625e-5f ? 1 : 0);
            bool isRne = got[i] == rne, isRtz = got[i] == rtz;
            // inputs where the two modes agree are uninformative: they match both
            if (rne == rtz) continue;
            total++;
            if (isRne) c[r, 0]++; else if (isRtz) c[r, 1]++; else { c[r, 2]++; if (first.Length == 0) first = $"({f:R}) got 0x{got[i]:X4} rne 0x{rne:X4} rtz 0x{rtz:X4}"; }
        }
        int rneAll = c[0, 0] + c[1, 0] + c[2, 0], rtzAll = c[0, 1] + c[1, 1] + c[2, 1], neither = c[0, 2] + c[1, 2] + c[2, 2];
        string verdict = neither > 0 ? "OTHER" : rtzAll == 0 ? "RNE" : rneAll == 0 ? "RTZ" : "MIXED";
        _output.WriteLine($"  {name,-40} {verdict,-6} informative={total}  normal[rne {c[0,0]} rtz {c[0,1]} other {c[0,2]}]  subnormal[rne {c[1,0]} rtz {c[1,1]} other {c[1,2]}]  overflow[rne {c[2,0]} rtz {c[2,1]} other {c[2,2]}] {first}");
        sep[0] = total;
        return (verdict, neither);
    }

    private string[] RunAndClassify(string kernel)
    {
        var bits = Inputs();
        _output.WriteLine($"{kernel} on {_dev!.DeviceName}, {bits.Length} inputs");
        var res = Run(kernel, bits);
        var sep = new int[1];
        var verdicts = new string[res.Length];
        for (int p = 0; p < res.Length; p++) verdicts[p] = Classify(PathNames[p], res[p], bits, sep).Verdict;
        // the probe must be able to tell the modes apart: a large share of the inputs separate RNE from RTZ (ties with an odd lower half, anything above the tie)
        Assert.True(sep[0] > 100_000, $"only {sep[0]} inputs separate RNE from RTZ");
        return verdicts;
    }

    [SkippableFact]
    public void Probe_DefaultConversions_ReportsRoundingModePerPath()
    {
        Skip.If(_dev is null, "No Vulkan device");
        var v = RunAndClassify("f16_round_probe");
        _output.WriteLine("verdicts: " + string.Join("; ", PathNames.Zip(v, (n, x) => $"{n} = {x}")));
        Assert.Equal("RNE", v[5]);   // the explicit helpers are RNE whatever the raw conversions do
        Assert.Equal("RNE", v[6]);
        Assert.Equal("RNE", v[7]);
    }

    [SkippableFact]
    public void Probe_RoundingModeRteExecutionMode_ReportsRoundingModePerPath()
    {
        Skip.If(_dev is null, "No Vulkan device");
        var v = RunAndClassify("f16_round_probe_rte");
        _output.WriteLine("verdicts: " + string.Join("; ", PathNames.Zip(v, (n, x) => $"{n} = {x}")));
        Assert.Equal("RNE", v[5]);
        Assert.Equal("RNE", v[6]);
        Assert.Equal("RNE", v[7]);
    }

    private static ushort[] DownloadHalves(VulkanDevice dev, VulkanDevice.Buffer b, int n)
    {
        var raw = new float[(n + 1) / 2 + 1]; dev.Download(b, raw);
        return MemoryMarshal.Cast<float, ushort>(raw.AsSpan())[..n].ToArray();
    }

    /// <summary>Computed-value contexts: the dequant mul-sub feeding the convert, a shared F16 tile, F16 arithmetic.</summary>
    [SkippableFact]
    public void Probe_ComputedValueContexts_ReportsRoundingModePerPath()
    {
        Skip.If(_dev is null, "No Vulkan device");
        var dev = _dev!;
        const int n = 1 << 20;
        var rnd = new Random(2246);
        var w = new uint[n * 4];
        var mulSub = new float[n]; var mulOnly = new float[n]; var h16 = new float[n];
        for (int i = 0; i < n; i++)
        {
            // a: 16 significant mantissa bits (so a * q is exact in F32); magnitude such that a * q lands in the half range incl. subnormals
            int q = rnd.Next(1, 128) * (rnd.Next(2) == 0 ? 1 : -1);
            float a = BitConverter.UInt32BitsToSingle(((uint)rnd.Next(0x70, 0x7B) << 23) | ((uint)rnd.Next(0, 1 << 16) << 7) | (rnd.Next(2) == 0 ? 0u : 0x80000000u));
            float mn = (float)((double)a * q * (1 + (rnd.NextDouble() - 0.5) * 0.02));
            w[i * 4] = BitConverter.SingleToUInt32Bits(a); w[i * 4 + 1] = (uint)q; w[i * 4 + 2] = BitConverter.SingleToUInt32Bits(mn);
            mulSub[i] = (float)((double)q * a - mn); mulOnly[i] = (float)((double)q * a);
            h16[i] = (float)((Half)a) * (float)((Half)q);   // product of two halves is exact in F32; the F16 multiply result then rounds once
        }
        using var k = new OlalaKernel(dev, _spv, "f16_round_probe_ctx", 5, 1);
        var inB = dev.AllocateDeviceLocal(n * 16L); dev.Upload(MemoryMarshal.AsBytes(w.AsSpan()), inB);
        var outs = Enumerable.Range(0, 4).Select(_ => dev.AllocateDeviceLocal(n * 4L)).ToArray();
        using (var sub = dev.CreateSubmitContext())
        {
            sub.Begin();
            KernelSupport.HostToComputeBarrier(sub.CommandBuffer);
            k.Record(sub.CommandBuffer, [inB, outs[0], outs[1], outs[2], outs[3]], [(uint)n], (uint)((n + 63) / 64), 1, 1);
            sub.SubmitAndWait();
        }
        var sep = new int[1];
        var verdicts = new List<string>();
        string[] names = ["float16_t(a*q-mn) store", "float16_t(a*q-mn) via shared F16 tile", "float16_t(a*q) store", "float16_t(a)*float16_t(q) (F16 mul)"];
        float[][] refs = [mulSub, mulSub, mulOnly, h16];
        _output.WriteLine($"f16_round_probe_ctx on {dev.DeviceName}, {n} groups");
        for (int p = 0; p < 4; p++)
        {
            verdicts.Add(Classify(names[p], DownloadHalves(dev, outs[p], n), refs[p], sep).Verdict);
            Assert.True(sep[0] > 20_000, $"{names[p]}: only {sep[0]} inputs separate RNE from RTZ");
        }
        inB.Dispose(); foreach (var o in outs) o.Dispose();
        _output.WriteLine("verdicts: " + string.Join("; ", names.Zip(verdicts, (a, b) => $"{a} = {b}")));
    }

    /// <summary>Cooperative-matrix F32 -> F16 accumulator conversion.</summary>
    [SkippableFact]
    public void Probe_CooperativeMatrixConversion_ReportsRoundingMode()
    {
        Skip.If(_dev is null, "No Vulkan device");
        var dev = _dev!;
        var bits = Inputs();
        int n = (bits.Length + 255) / 256 * 256;
        var f = new float[n];
        for (int i = 0; i < bits.Length; i++) f[i] = float.IsNaN(BitConverter.UInt32BitsToSingle(bits[i])) ? 0f : BitConverter.UInt32BitsToSingle(bits[i]);
        string spv = Path.Combine(_spv, "f16_round_probe_cm.spv");
        Skip.IfNot(File.Exists(spv), "probe not built");
        using var k = new OlalaKernel(dev, _spv, "f16_round_probe_cm", 2, 0);
        var inB = dev.AllocateDeviceLocal(n * 4L); dev.Upload(MemoryMarshal.AsBytes(f.AsSpan()), inB);
        var outB = dev.AllocateDeviceLocal(n * 4L);
        using (var sub = dev.CreateSubmitContext())
        {
            sub.Begin();
            KernelSupport.HostToComputeBarrier(sub.CommandBuffer);
            k.Record(sub.CommandBuffer, [inB, outB], [], (uint)(n / 256), 1, 1);
            sub.SubmitAndWait();
        }
        var sep = new int[1];
        _output.WriteLine($"f16_round_probe_cm on {dev.DeviceName}, {n} inputs");
        var v = Classify("coopmat<float16_t>(acc F32) store", DownloadHalves(dev, outB, n), f, sep).Verdict;
        Assert.True(sep[0] > 100_000, $"only {sep[0]} separating inputs");
        _output.WriteLine("verdict: coopmat convert = " + v);
        inB.Dispose(); outB.Dispose();
    }

    /// <summary>
    /// CPU arm (#2246, cross-backend rule): <see cref="System.Numerics.Tensors.TensorPrimitives.ConvertToHalf"/> (the vector F16C path, every host F32 -> F16 store of the engine) and the scalar
    /// <c>(Half)</c> cast must both be round-to-nearest-even over the separating inputs; the RTZ reference must differ from them on a large share (the control).
    /// </summary>
    [Fact]
    public void Cpu_ConvertToHalf_IsRne_AndTheInputsSeparateRneFromRtz()
    {
        var bits = Inputs();
        var f = bits.Select(BitConverter.UInt32BitsToSingle).Where(x => !float.IsNaN(x)).ToArray();
        var vec = new Half[f.Length];
        System.Numerics.Tensors.TensorPrimitives.ConvertToHalf(f, vec);
        int sep = 0, bad = 0, rtzHits = 0;
        for (int i = 0; i < f.Length; i++)
        {
            ushort rne = BitConverter.HalfToUInt16Bits((Half)f[i]), rtz = RtzBits(f[i]);
            if (BitConverter.HalfToUInt16Bits(vec[i]) != rne) bad++;
            if (rne != rtz) { sep++; if (BitConverter.HalfToUInt16Bits(vec[i]) == rtz) rtzHits++; }
        }
        _output.WriteLine($"CPU ConvertToHalf: {f.Length} inputs, {sep} separate RNE from RTZ, {bad} differ from (Half) RNE, {rtzHits} equal the RTZ result");
        Assert.True(sep > 100_000, $"only {sep} separating inputs");
        Assert.Equal(0, bad);
        Assert.Equal(0, rtzHits);
    }
}
