using System.Globalization;
using DotLLM.Server.ChunkCache;
using Xunit;

namespace DotLLM.Tests.Unit.Server.ChunkCache;

/// <summary>
/// The Vulkan cost-model defaults against the G2b measurements (tiled ATTN_QPOS, Qwen3-4B F32 K/V, one Strix Halo box;
/// <c>experiments/I1-shadow-cost</c> in the research repo): the predicted recompute and assembly times must land near the
/// measured ones. The CSV has no per-row positions, so a row's visible keys are taken as L / 2 on average.
/// </summary>
public sealed class ChunkCostModelTests
{
    private static readonly (string Arm, long Tokens, long Rows, double Ms)[] G2b = Load();

    [Fact]
    public void CostModel_PredictsG2bRecomputeWithin25Percent()
    {
        ChunkCostModel model = ChunkCostModel.For("vulkan");
        double[] errors = G2b.Where(r => r.Arm == "single").Select(r =>
        {
            // Average-position placement: rows * start + rows (rows + 1) / 2 == rows * L / 2.
            long start = Math.Max(0, (r.Tokens - r.Rows - 1) / 2);
            return Math.Abs(model.RecomputeMs(start, r.Rows) - r.Ms) / r.Ms;
        }).OrderBy(e => e).ToArray();

        Assert.True(errors.Length >= 100, $"rows: {errors.Length}");
        Assert.True(Median(errors) <= 0.25, $"median relative error {Median(errors):P0}");
        Assert.True(errors[(int)(errors.Length * 0.9)] <= 0.40, $"p90 relative error {errors[(int)(errors.Length * 0.9)]:P0}");
    }

    [Fact]
    public void CostModel_PredictsG2bAssemblyWithin25Percent()
    {
        ChunkCostModel model = ChunkCostModel.For("vulkan");
        // Device-copy assembly has heavy run-to-run outliers (up to 4x): compare medians, not the worst row.
        var rows = G2b.Where(r => r.Arm == "asm_device").ToArray();
        Assert.True(rows.Length >= 10, $"rows: {rows.Length}");
        double measured = Median(rows.Select(r => r.Ms / (r.Tokens / 1000.0)).OrderBy(x => x).ToArray());
        double predicted = model.AssemblyMs(1000);
        Assert.True(Math.Abs(predicted - measured) / measured <= 0.25, $"predicted {predicted:F1} vs measured {measured:F1} ms per 1,000 tokens");
    }

    [Fact]
    public void CostModel_CpuKeepsItsPerRowKeyShape()
    {
        // Control: the CPU model has no per-row term, so its prediction is exactly the row-key cost (the shape before the Vulkan calibration).
        ChunkCostModel cpu = ChunkCostModel.For("cpu");
        Assert.Equal(cpu.UsPerRowKey * (10 * 100.0 + 10 * 11 / 2.0) / 1000.0, cpu.RecomputeMs(100, 10), 9);
    }

    private static double Median(double[] sorted) => sorted[sorted.Length / 2];

    private static (string, long, long, double)[] Load()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "ChunkCache", "Fixtures", "cost", "g2b-timing.csv");
        return File.ReadLines(path).Skip(1).Where(l => l.Length > 0).Select(l =>
        {
            string[] f = l.Split(',');
            return (f[0], long.Parse(f[1], CultureInfo.InvariantCulture), long.Parse(f[2], CultureInfo.InvariantCulture), double.Parse(f[3], CultureInfo.InvariantCulture));
        }).ToArray();
    }
}
