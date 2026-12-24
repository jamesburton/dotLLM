using System.Text.RegularExpressions;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2468 review: the two-level subgroup reductions (subgroupAdd/Max, then subgroup 0 combines one partial per subgroup) must handle MORE subgroups than a
/// subgroup has lanes. A pure C# emulation of the second stage (no GPU, so it cannot be driver-dependent) plus a source guard over every shader that was fixed.
/// </summary>
public sealed class SubgroupSecondStageReductionTests
{
    /// <summary>The old read: lane i reads partial i only when i &lt; numSubgroups, then ONE subgroup-wide combine.</summary>
    internal static float OldSecondStage(float[] partials, int subgroupSize, bool max)
    {
        float acc = max ? float.NegativeInfinity : 0f;
        for (int lane = 0; lane < subgroupSize; lane++)
        {
            float x = lane < partials.Length ? partials[lane] : (max ? float.NegativeInfinity : 0f);
            acc = max ? MathF.Max(acc, x) : acc + x;
        }
        return acc;
    }

    /// <summary>The new read: each lane folds partials lane, lane + subgroupSize, ... then one subgroup-wide combine.</summary>
    internal static float NewSecondStage(float[] partials, int subgroupSize, bool max)
    {
        float acc = max ? float.NegativeInfinity : 0f;
        for (int lane = 0; lane < subgroupSize; lane++)
        {
            float x = max ? float.NegativeInfinity : 0f;
            for (int pi = lane; pi < partials.Length; pi += subgroupSize) x = max ? MathF.Max(x, partials[pi]) : x + partials[pi];
            acc = max ? MathF.Max(acc, x) : acc + x;
        }
        return acc;
    }

    public static IEnumerable<object[]> Grid()
    {
        foreach (int sg in new[] { 4, 8, 16, 32, 64 })
            foreach (int wg in new[] { 64, 128, 256 })
                yield return new object[] { sg, wg };
    }

    private static float[] Partials(int count, int seed)
    {
        var rng = new Random(seed);
        var p = new float[count];
        for (int i = 0; i < count; i++) p[i] = (float)(rng.NextDouble() * 2 - 1) + 0.25f;
        return p;
    }

    [Theory]
    [MemberData(nameof(Grid))]
    public void NewStridedForm_IsExact_AtEveryWidthAndWorkgroup(int sg, int wg)
    {
        int numSubgroups = Math.Max(1, wg / sg);
        var partials = Partials(numSubgroups, sg * 1000 + wg);
        Assert.Equal(partials.Max(), NewSecondStage(partials, sg, max: true));
        double exact = partials.Sum(v => (double)v);
        Assert.True(Math.Abs(NewSecondStage(partials, sg, max: false) - exact) <= 1e-5, $"sum at sg={sg} wg={wg}");
    }

    [Theory]
    [InlineData(8, 256)]
    [InlineData(8, 128)]
    [InlineData(4, 128)]
    [InlineData(4, 64)]
    public void OldLaneForm_DropsPartials_WhenSubgroupsExceedLanes(int sg, int wg)
    {
        var partials = Partials(wg / sg, 7);
        partials[partials.Length - 1] = 100f; // the largest partial sits beyond the readable lanes
        Assert.NotEqual(partials.Max(), OldSecondStage(partials, sg, max: true));
        Assert.True(Math.Abs(OldSecondStage(partials, sg, max: false) - partials.Sum(v => (double)v)) > 1.0);
    }

    [Theory]
    [MemberData(nameof(Grid))]
    public void OldLaneForm_IsOnlyRightWhenLanesCoverSubgroups(int sg, int wg)
    {
        int n = Math.Max(1, wg / sg);
        var partials = Partials(n, 3);
        partials[n - 1] = 50f;
        bool old = Math.Abs(OldSecondStage(partials, sg, max: false) - partials.Sum(v => (double)v)) <= 1e-5;
        Assert.Equal(n <= sg, old);
    }

    private static readonly string[] FixedShaders =
    {
        "attention_f32_sg.glsl", "attention_f32_splitkv.glsl", "attention_f32_splitkv_merge.comp", "attention_f32_splitkv_rows.glsl",
        "attention_f32_splitkv_rows_merge.comp", "matmul_i2_s_f32_gemv_sg.comp", "matmul_q8_0_sg.comp", "qsa_attention_f16kv.comp",
        "qsa_attention_f32.comp", "qsa_attention_kvtq.comp", "qsa_attention_q8kv.comp", "rmsnorm_add_f32.comp", "rmsnorm_f16out_f32.comp",
        "rmsnorm_f32_sg.comp", "rmsnorm_quantize_q8_1.comp",
    };

    private static string ShaderDir()
    {
        for (var d = new DirectoryInfo(AppContext.BaseDirectory); d is not null; d = d.Parent)
        {
            string c = Path.Combine(d.FullName, "native", "vulkan", "shaders");
            if (Directory.Exists(c)) return c;
        }
        throw new DirectoryNotFoundException("native/vulkan/shaders not found above " + AppContext.BaseDirectory);
    }

    [Fact]
    public void EveryFixedShader_UsesTheStridedSecondStage()
    {
        string dir = ShaderDir();
        foreach (string f in FixedShaders)
        {
            string src = File.ReadAllText(Path.Combine(dir, f));
            Assert.True(Regex.IsMatch(src, @"pi\s*\+=\s*gl_SubgroupSize", RegexOptions.None, TimeSpan.FromSeconds(5)), $"{f}: second stage must read partials with the `pi += gl_SubgroupSize` loop");
        }
    }

    [Fact]
    public void NoShader_ReadsSecondStagePartialsByLaneTernary()
    {
        string dir = ShaderDir();
        var bad = Directory.EnumerateFiles(dir).Where(f => f.EndsWith(".comp") || f.EndsWith(".glsl"))
            .Where(f => Regex.IsMatch(File.ReadAllText(f), @"gl_SubgroupInvocationID\s*<\s*gl_NumSubgroups", RegexOptions.None, TimeSpan.FromSeconds(5)))
            .Select(Path.GetFileName).ToList();
        Assert.True(bad.Count == 0, "lane-indexed second-stage read drops partials when subgroups outnumber lanes: " + string.Join(", ", bad));
    }
}
