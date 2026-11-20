using System.Globalization;
using DotLLM.Server.ChunkCache;
using Xunit;

namespace DotLLM.Tests.Unit.Server.ChunkCache;

/// <summary>
/// The Vulkan cost-model defaults against the G2b measurements (tiled ATTN_QPOS, Qwen3-4B, one Strix Halo box;
/// <c>experiments/I1-shadow-cost</c> in the research repo). The recompute coefficients were fitted to the F32 rows; the F16
/// rows (the default Vulkan KV dtype) were not used for that fit, so they are its out-of-sample check. Assembly and the
/// fallback prefill rate are per dtype and come from the F16 rows. The CSV has no per-row positions, so a row's visible
/// keys are taken as L / 2 on average.
/// </summary>
public sealed class ChunkCostModelTests
{
    private static readonly (string Dtype, string Arm, long Tokens, long Rows, double Ms)[] G2b = Load();

    [Theory]
    [InlineData("f32", 0.25, 0.40)] // the rows the coefficients were fitted to (a calibration check)
    [InlineData("f16", 0.25, 0.30)] // rows the fit never saw
    public void CostModel_PredictsG2bRecompute(string dtype, double medianBound, double p90Bound)
    {
        ChunkCostModel model = ChunkCostModel.For("vulkan");
        double[] errors = G2b.Where(r => r.Arm == "single" && r.Dtype == dtype).Select(r =>
        {
            // Average-position placement: rows * start + rows (rows + 1) / 2 == rows * L / 2.
            long start = Math.Max(0, (r.Tokens - r.Rows - 1) / 2);
            return Math.Abs(model.RecomputeMs(start, r.Rows) - r.Ms) / r.Ms;
        }).OrderBy(e => e).ToArray();

        Assert.True(errors.Length >= 100, $"rows: {errors.Length}");
        Assert.True(Median(errors) <= medianBound, $"median relative error {Median(errors):P0}");
        Assert.True(errors[(int)(errors.Length * 0.9)] <= p90Bound, $"p90 relative error {errors[(int)(errors.Length * 0.9)]:P0}");
    }

    [Fact]
    public void CostModel_PredictsF16AssemblyWithin25Percent()
    {
        ChunkCostModel model = ChunkCostModel.For("vulkan");
        // Device-copy assembly has heavy run-to-run outliers (up to 4x): compare medians, not the worst row.
        var rows = G2b.Where(r => r.Arm == "asm_device" && r.Dtype == "f16").ToArray();
        Assert.True(rows.Length >= 10, $"rows: {rows.Length}");
        double measured = Median(rows.Select(r => r.Ms / (r.Tokens / 1000.0)).OrderBy(x => x).ToArray());
        double predicted = model.AssemblyMs(1000);
        Assert.True(Math.Abs(predicted - measured) / measured <= 0.25, $"predicted {predicted:F1} vs measured {measured:F1} ms per 1,000 tokens");
    }

    [Fact]
    public void CostModel_FallbackPrefillRateIsInsideTheF16Range()
    {
        // Ordinary prefill slows with context length (2K to 8K); the single fallback rate must sit inside the measured range.
        double[] rates = G2b.Where(r => r.Arm == "full512" && r.Dtype == "f16").Select(r => r.Tokens * 1000.0 / r.Ms).OrderBy(x => x).ToArray();
        Assert.True(rates.Length >= 10, $"rows: {rates.Length}");
        Assert.InRange(ChunkCostModel.For("vulkan").PrefillTokensPerSec, rates[0], rates[^1]);
    }

    [Fact]
    public void CostModel_CpuKeepsItsPerRowKeyShape()
    {
        // Control: the CPU model has no per-row term, so its prediction is exactly the row-key cost (the shape before the Vulkan calibration).
        ChunkCostModel cpu = ChunkCostModel.For("cpu");
        Assert.Equal(0.0, cpu.MsPerRow);
        Assert.Equal(cpu.UsPerRowKey * (10 * 100.0 + 10 * 11 / 2.0) / 1000.0, cpu.RecomputeMs(100, 10), 9);
    }

    private static double Median(double[] sorted) => sorted[sorted.Length / 2];

    private static (string, string, long, long, double)[] Load()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "ChunkCache", "Fixtures", "cost", "g2b-timing.csv");
        return File.ReadLines(path).Skip(1).Where(l => l.Length > 0).Select(l =>
        {
            string[] f = l.Split(',');
            return (f[0], f[1], long.Parse(f[2], CultureInfo.InvariantCulture), long.Parse(f[3], CultureInfo.InvariantCulture), double.Parse(f[4], CultureInfo.InvariantCulture));
        }).ToArray();
    }
}
