using System.Runtime.InteropServices;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2084: the Inkling 2 short-conv carried state as IEEE half (<c>ST_F16</c> spec constant of <c>inkling2_conv</c>) against BF16. Op-level: the F32-activation twin is checked against the CPU
/// reference with F16 state storage; the store routine is checked against .NET <see cref="Half"/> over the #2075 rounding fixture (through the verify-row snapshot, which stores every input in the state
/// format); row invariance (8 rows == 8 single rows, bit for bit) holds in both state formats and needs the in-batch rounding unless the state format equals the activation format; mutants are compiled
/// copies of the shader loaded from a temp directory (the tracked .spv are never edited).
/// </summary>
public sealed class Inkling2VulkanConvStateF16Tests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly VulkanDevice? _dev;
    private readonly string _spv = Inkling2VulkanTests.SpvDir();
    private readonly Random _rnd = new(2084);

    public Inkling2VulkanConvStateF16Tests(ITestOutputHelper output)
    {
        _output = output;
        if (Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") != "1" && VulkanDevice.IsAvailable()) _dev = VulkanDevice.Create();
    }

    public void Dispose() => _dev?.Dispose();

    private VulkanDevice Dev { get { Skip.If(_dev is null, "No Vulkan device"); return _dev!; } }

    private float[] Rand(int n, float s = 1f) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(_rnd.NextDouble() * 2 - 1) * s; return a; }
    private VulkanDevice.Buffer UpBytes(byte[] a) { var b = Dev.AllocateDeviceLocal(Math.Max(16, (a.Length + 3L) / 4 * 4)); Dev.Upload(a.Length % 4 == 0 ? a : a.Concat(new byte[4 - a.Length % 4]).ToArray(), b); return b; }
    private VulkanDevice.Buffer UpF(float[] a) { var b = Dev.AllocateDeviceLocal(Math.Max(16, a.Length * 4L)); Dev.Upload(a, b); return b; }
    private VulkanDevice.Buffer UpH(float[] a) => UpBytes(MemoryMarshal.AsBytes(a.Select(x => BitConverter.HalfToUInt16Bits((Half)x)).ToArray().AsSpan()).ToArray());
    private VulkanDevice.Buffer Zero(long bytes) { var b = Dev.AllocateDeviceLocal(Math.Max(16, (bytes + 3) / 4 * 4)); Dev.FillBufferSynchronous(b, 0); return b; }
    private float[] DownF(VulkanDevice.Buffer b, int n) { var r = new float[n]; Dev.Download(b, r); return r; }
    private ushort[] DownU16(VulkanDevice.Buffer b, int n) { var raw = new float[(n + 1) / 2]; Dev.Download(b, raw); return MemoryMarshal.Cast<float, ushort>(raw.AsSpan())[..n].ToArray(); }
    private float[] DownH(VulkanDevice.Buffer b, int n) => DownU16(b, n).Select(u => (float)BitConverter.UInt16BitsToHalf(u)).ToArray();

    private OlalaKernel K(string? dir, string name, params uint[] spec) => new(Dev, dir ?? _spv, name, 7, 6, spec);

    private void Run(OlalaKernel k, uint[] push, uint gx, params VulkanDevice.Buffer[] bufs)
    {
        using var sub = Dev.CreateSubmitContext();
        sub.Begin();
        KernelSupport.HostToComputeBarrier(sub.CommandBuffer);
        k.Record(sub.CommandBuffer, bufs, push, gx, 1, 1);
        sub.SubmitAndWait();
        k.Dispose();
    }

    private static string ShadersDir()
    {
        string d = AppContext.BaseDirectory;
        for (int i = 0; i < 10 && d is not null; i++, d = Path.GetDirectoryName(d)!)
            if (Directory.Exists(Path.Combine(d, "native", "vulkan", "shaders"))) return Path.Combine(d, "native", "vulkan", "shaders");
        throw new DirectoryNotFoundException("native/vulkan/shaders");
    }

    /// <summary>Compiles the conv shader (arm: <c>f32act</c> or <c>f16act</c>) with its source edited (a mutant) into a fresh directory; null when glslc is unavailable.</summary>
    private static string? CompileMutant(string arm, string find, string replace)
    {
        string src = File.ReadAllText(Path.Combine(ShadersDir(), "inkling2_conv.glsl")).ReplaceLineEndings("\n");
        Assert.Contains(find, src);
        string dir = Path.Combine(Path.GetTempPath(), "conv16-mutant-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "inkling2_conv.glsl"), src.Replace(find, replace));
        string def = arm == "f32act" ? "#define ACT_F32 1\n" : "#define ACT_F16 1\n";
        File.WriteAllText(Path.Combine(dir, $"inkling2_conv_{arm}.comp"), "#version 450\n#extension GL_GOOGLE_include_directive : require\n" + def + "#include \"inkling2_conv.glsl\"\n");
        try
        {
            var psi = new System.Diagnostics.ProcessStartInfo("glslc", $"--target-env=vulkan1.2 -O -I \"{ShadersDir()}\" -o \"{Path.Combine(dir, $"inkling2_conv_{arm}.spv")}\" \"{Path.Combine(dir, $"inkling2_conv_{arm}.comp")}\"")
            { RedirectStandardError = true, UseShellExecute = false };
            using var pr = System.Diagnostics.Process.Start(psi)!;
            string err = pr.StandardError.ReadToEnd();
            pr.WaitForExit();
            Assert.True(pr.ExitCode == 0, err);
            return dir;
        }
        catch (System.ComponentModel.Win32Exception) { return null; }
    }

    // ───────────────────────────── CPU parity ─────────────────────────────

    /// <summary>The F16-state conv (F32 activations) against <c>Inkling2ConvState</c> with F16 storage over two chained calls (the second reads the state the first wrote), with and without dynamic taps / residual.</summary>
    [SkippableTheory]
    [InlineData(true, true)]
    [InlineData(false, false)]
    public void ConvF16State_MatchesCpuReference(bool dyn, bool add)
    {
        int C = 192, heads = 3, T = 5;
        var w = Rand(C * 4);
        using var cpu = new Inkling2ConvState(C, 4, Inkling2ConvStateStorage.F16);
        var state = Zero(C * 3 * 2L);
        for (int call = 0; call < 2; call++)
        {
            var x = Rand(T * C, 300f); var d = Rand(T * heads * 4); var a = Rand(T * C);   // |x| up to 300: the measured conv maximum is 269
            var want = new float[T * C]; var scratch = new float[cpu.ScratchFloats(T)];
            cpu.Run(T, x, w, dyn ? d : default, heads, want, scratch);
            if (add) for (int i = 0; i < want.Length; i++) want[i] += a[i];
            var y = Zero(want.Length * 4L);
            Run(K(null, "inkling2_conv_f32act", dyn ? 1u : 0u, add ? 1u : 0u, 0u, 1u), [(uint)C, (uint)T, (uint)heads, 0, 0, 0], (uint)((C + 63) / 64), UpF(x), UpF(w), UpF(d), state, UpF(a), y, UpF(d));
            var got = DownF(y, want.Length);
            double worst = 0;
            for (int i = 0; i < want.Length; i++) worst = Math.Max(worst, Math.Abs(want[i] - got[i]) / (1.0 + Math.Abs(want[i])));
            _output.WriteLine($"call {call}: worst normalised error {worst:E2}");
            Assert.True(worst < 1e-5, $"call {call}: worst normalised error {worst:E3}");
        }
    }

    // ───────────────────────────── the store routine ─────────────────────────────

    /// <summary>The state store (read back through the verify-row snapshot, which holds every input in the state format) against .NET Half over the #2075 rounding fixture.</summary>
    private (int Bad, string First) RoundingMismatches(string? dir)
    {
        var bits = Inkling2F16RoundingTests.Inputs();
        const int C = 1024;
        int T = (bits.Length + C - 1) / C;
        var x = new float[T * C];
        for (int i = 0; i < x.Length; i++) x[i] = BitConverter.UInt32BitsToSingle(i < bits.Length ? bits[i] : 0u);
        var snap = Zero((3L + T) * C * 2);
        Run(K(dir, "inkling2_conv_f32act", 0u, 0u, 1u, 1u), [(uint)C, (uint)T, 1, 0, 0, 0], (uint)(C / 64), UpF(x), UpF(new float[C * 4]), UpF(new float[16]), Zero(C * 3 * 2L), UpF(new float[16]), Zero(T * C * 4L), snap);
        var words = DownU16(snap, (3 + T) * C);
        int bad = 0; string first = "";
        for (int i = 0; i < bits.Length; i++)
        {
            float f = x[i];
            ushort want = BitConverter.HalfToUInt16Bits((Half)f);
            ushort got = words[3 * C + i];
            bool ok = float.IsNaN(f) ? (got & 0x7C00) == 0x7C00 && (got & 0x03FF) != 0 : got == want;
            if (!ok) { bad++; if (first.Length == 0) first = $"input 0x{bits[i]:X8} ({f:R}): got 0x{got:X4}, .NET Half 0x{want:X4}"; }
        }
        return (bad, first);
    }

    [SkippableFact]
    public void F16StateStore_MatchesNetHalf_RneTiesSubnormalsOverflowNaN()
    {
        var (bad, first) = RoundingMismatches(null);
        _output.WriteLine($"{bad} mismatches; {first}");
        Assert.True(bad == 0, $"{bad} F16 state stores differ from .NET Half; first: {first}");
    }

    /// <summary>Mutants of the F16 store routine must each fail the fixture (truncation instead of RNE; ties rounded up; the overflow boundary moved).</summary>
    [SkippableTheory]
    [InlineData("uint r = a + 0xfffu + ((a >> 13u) & 1u);", "uint r = a;", "truncation")]
    [InlineData("uint r = a + 0xfffu + ((a >> 13u) & 1u);", "uint r = a + 0x1000u;", "ties up")]
    [InlineData("if (a >= 0x477ff000u) return uint16_t(sg | 0x7c00u);", "if (a >= 0x48000000u) return uint16_t(sg | 0x7c00u);", "overflow boundary 131072")]
    [InlineData("if (a > 0x7f800000u) return uint16_t(sg | 0x7e00u);\n    if (a >= 0x477ff000u)", "if (a >= 0x477ff000u)", "NaN not special-cased")]
    public void F16StateStore_Mutant_IsCaught(string find, string replace, string name)
    {
        string? dir = CompileMutant("f32act", find, replace);
        Skip.If(dir is null, "glslc not on PATH");
        var (bad, first) = RoundingMismatches(dir);
        _output.WriteLine($"mutant '{name}': {bad} mismatches; {first}");
        Assert.True(bad > 0, $"the '{name}' mutant survived");
    }

    // ───────────────────────────── row invariance ─────────────────────────────

    /// <summary>8 rows in one call vs 8 single-row calls: outputs and carried state words. <paramref name="f16Act"/> selects the F16-activation twin (inputs F16-exact), else the F32 arm (inputs not exact in either format).</summary>
    private (float[] Y8, float[] Y1, ushort[] St8, ushort[] St1) EightVsSingles(string? dir, bool f16Act, bool f16State, bool dyn)
    {
        int C = 300, T = 8, heads = 3;
        var rnd = new Random(77);   // fixed: two calls of this helper must see the same inputs
        float[] R(int n, float sc = 1f) { var r = new float[n]; for (int i = 0; i < n; i++) r[i] = (float)(rnd.NextDouble() * 2 - 1) * sc; return r; }
        var x = R(T * C, 3f);
        if (f16Act) x = x.Select(v => (float)(Half)v).ToArray();
        var w = R(C * 4); var dynv = R(T * heads * 4);
        if (f16Act) dynv = dynv.Select(v => (float)(Half)v).ToArray();
        string kern = f16Act ? "inkling2_conv_f16act" : "inkling2_conv_f32act";
        var up = f16Act ? (Func<float[], VulkanDevice.Buffer>)UpH : UpF;
        var down = f16Act ? (Func<VulkanDevice.Buffer, int, float[]>)DownH : DownF;
        uint[] spec(bool d) => [d ? 1u : 0u, 0u, 0u, f16State ? 1u : 0u];
        long actBytes = f16Act ? 2 : 4;

        var st0 = Zero(C * 3 * 2L); var y8b = Zero(T * C * actBytes);
        Run(K(dir, kern, spec(dyn)), [(uint)C, (uint)T, (uint)heads, 0, 0, 0], (uint)((C + 63) / 64), up(x), UpF(w), up(dynv), st0, up(dynv), y8b, up(dynv));
        var y8 = down(y8b, T * C);
        var st8 = DownU16(st0, C * 3);

        var st1b = Zero(C * 3 * 2L); var y1 = new float[T * C];
        for (int t = 0; t < T; t++)
        {
            var yb = Zero(C * actBytes);
            var d1 = up(dynv.AsSpan(t * heads * 4, heads * 4).ToArray());
            Run(K(dir, kern, spec(dyn)), [(uint)C, 1, (uint)heads, 0, 0, 0], (uint)((C + 63) / 64), up(x.AsSpan(t * C, C).ToArray()), UpF(w), d1, st1b, d1, yb, d1);
            Array.Copy(down(yb, C), 0, y1, t * C, C);
        }
        return (y8, y1, st8, DownU16(st1b, C * 3));
    }

    private static int Differ(float[] a, float[] b) => a.Where((v, i) => BitConverter.SingleToInt32Bits(v) != BitConverter.SingleToInt32Bits(b[i])).Count();

    [SkippableTheory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void Conv_EightRows_EqualSingleRows_BitForBit_InBothStateFormats(bool f16State, bool dyn)
    {
        var (y8, y1, s8, s1) = EightVsSingles(null, false, f16State, dyn);
        Assert.Equal(0, Differ(y8, y1));
        Assert.True(s8.AsSpan().SequenceEqual(s1), "carried state differs");
    }

    /// <summary>F16 activations over the F16 state: invariant by construction, in both the shipped shader and one WITHOUT the in-batch rounding (the rounding is the identity there).</summary>
    [SkippableFact]
    public void Conv_F16Act_F16State_IsInvariant_EvenWithoutTheInBatchRounding()
    {
        var (y8, y1, s8, s1) = EightVsSingles(null, true, true, true);
        Assert.Equal(0, Differ(y8, y1));
        Assert.True(s8.AsSpan().SequenceEqual(s1));
        string? dir = CompileMutant("f16act", "s2 = stToF(fToSt(x));", "s2 = x;");
        Skip.If(dir is null, "glslc not on PATH");
        var (m8, m1, ms8, ms1) = EightVsSingles(dir, true, true, true);
        Assert.Equal(0, Differ(m8, m1));
        Assert.True(ms8.AsSpan().SequenceEqual(ms1));
    }

    /// <summary>F16 activations over the BF16 state (the #2075 configuration): the rounding is a real F16 -> BF16 step, and removing it breaks invariance (the #2065 mutant).</summary>
    [SkippableFact]
    public void Conv_F16Act_Bf16State_NeedsTheInBatchRounding()
    {
        var (y8, y1, s8, s1) = EightVsSingles(null, true, false, true);
        Assert.Equal(0, Differ(y8, y1));
        Assert.True(s8.AsSpan().SequenceEqual(s1));
        string? dir = CompileMutant("f16act", "s2 = stToF(fToSt(x));", "s2 = x;");
        Skip.If(dir is null, "glslc not on PATH");
        var (m8, m1, _, _) = EightVsSingles(dir, true, false, true);
        _output.WriteLine($"mutant (F16 acts, BF16 state, history unrounded): {Differ(m8, m1)} of {m8.Length} outputs differ");
        Assert.True(Differ(m8, m1) > 0, "the unrounded-history mutant survived");
    }

    /// <summary>F16 state in the F32 arm: removing the rounding breaks invariance.</summary>
    [SkippableFact]
    public void Conv_F16State_WithoutInBatchRounding_Mutant_IsCaught()
    {
        string? dir = CompileMutant("f32act", "s2 = stToF(fToSt(x));", "s2 = x;");
        Skip.If(dir is null, "glslc not on PATH");
        var (m8, m1, _, _) = EightVsSingles(dir, false, true, true);
        Assert.True(Differ(m8, m1) > 0, "the unrounded-history mutant survived");
    }

    /// <summary>A store that ignores the state format (always BF16 words) must fail the CPU parity of the F16 state: a mutant of the end-of-chunk state write only.</summary>
    [SkippableFact]
    public void F16State_StoreIgnoringFormat_Mutant_IsCaught()
    {
        string? dir = CompileMutant("f32act", "st[c * 3u] = fToSt(s0);", "st[c * 3u] = fToBf16(s0);");
        Skip.If(dir is null, "glslc not on PATH");
        var (_, _, s8, s1) = EightVsSingles(dir, false, true, false);
        // both runs use the mutant, so compare against the shipped shader's state instead
        var (_, _, g8, _) = EightVsSingles(null, false, true, false);
        Assert.False(s8.AsSpan().SequenceEqual(g8), "the format-ignoring store mutant survived");
    }
}
