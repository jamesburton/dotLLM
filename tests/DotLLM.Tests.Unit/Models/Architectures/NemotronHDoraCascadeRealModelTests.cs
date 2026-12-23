using System.Diagnostics;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// #2375 real-model checks on Nemotron Cascade-3 30B-A3B (nemotron_h_moe, Q5_0 GGUF; set <c>DOTLLM_CASCADE3_GGUF</c>). Opt-in (RealModel), run under the <c>cpu-bench</c> lock.
/// (1) the DoRA norm pass over EVERY routed expert bank: wall time at half and all cores, and peak private memory. (2) a base-reading check on real quantized sites: with B = 0 and
/// the magnitude set to the independently computed row norm of the dequantized base, g = 1 exactly, so the DoRA run must reproduce the base logits bit for bit; every wrong norm
/// (wrong axis, magnitude ignored) must not.
/// </summary>
[Trait("Category", "RealModel")]
public sealed unsafe class NemotronHDoraCascadeRealModelTests
{
    private readonly ITestOutputHelper _out;
    public NemotronHDoraCascadeRealModelTests(ITestOutputHelper o) => _out = o;
    private void Log(string s) { _out.WriteLine(s); Console.Error.WriteLine(s); }

    private static NemotronHTransformerModel Load(out GgufFile gguf, out ModelConfig config)
    {
        string? path = Environment.GetEnvironmentVariable("DOTLLM_CASCADE3_GGUF");
        Skip.If(string.IsNullOrWhiteSpace(path) || !File.Exists(path), "Set DOTLLM_CASCADE3_GGUF to the Cascade-3 GGUF.");
        TestModelSizeCap.SkipIfOver(path);   // #2450
        gguf = GgufFile.Open(path!);
        config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var m = NemotronHTransformerModel.LoadFromGguf(gguf, config, ThreadingConfig.Auto);
        Assert.True(m.ComputeThreadsForTest > 1, "the model pool is single-threaded: timings would be void");
        return m;
    }

    private static readonly string[] LayerSites = ["in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", NemotronHLora.Router, NemotronHLora.LatentDown, NemotronHLora.LatentUp, NemotronHLora.SharedUp, NemotronHLora.SharedDown];

    /// <summary>Adds a rank-<paramref name="rank"/> DoRA site; B zero when <paramref name="zeroB"/>; magnitude from <paramref name="mag"/>(row) or 1.</summary>
    private static void AddSite(LoraAdapter ad, int layer, string proj, int inDim, int outDim, int rank, bool zeroB, Func<int, float>? mag)
    {
        nint b = LoraAdapter.AllocAligned((long)rank * inDim), a = LoraAdapter.AllocAligned((long)outDim * rank), m = LoraAdapter.AllocAligned(outDim);
        var rng = new Random(layer * 7919 + proj.Length);
        for (long k = 0; k < (long)rank * inDim; k++) ((float*)b)[k] = zeroB ? 0f : ((float)rng.NextDouble() - 0.5f) * 0.02f;
        for (long k = 0; k < (long)outDim * rank; k++) ((float*)a)[k] = ((float)rng.NextDouble() - 0.5f) * 0.02f;
        for (int o = 0; o < outDim; o++) ((float*)m)[o] = mag?.Invoke(o) ?? 1f;
        ad.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inDim, outDim, MagnitudeHandle: m));
    }

    [SkippableFact]
    public void NormPass_OverEveryExpertBank_TimeAndPeakMemory_HalfAndAllCores()
    {
        using var model = Load(out var gguf, out var config);
        using (gguf)
        {
            int layers = model.LayerCountForTest; long experts = 0;
            foreach (int threads in new[] { Environment.ProcessorCount / 2, Environment.ProcessorCount })
            {
                var ad = new LoraAdapter($"norm-{threads}", 2, 4f, ["x"]);
                experts = 0;
                for (int l = 0; l < layers; l++)
                    for (int e = 0, n = model.ExpertCountForTest(l); e < n; e++)
                        foreach (string kind in new[] { "up_proj", "down_proj" })
                        {
                            string site = $"mlp.experts.{e}.{kind}";
                            if (model.LoraSiteShape(l, site) is { } s) { AddSite(ad, l, site, s.In, s.Out, 2, false, null); experts++; }
                        }
                DoraScaleCache.NormPassThreadsOverride = threads;
                var proc = Process.GetCurrentProcess();
                double idle = OtherCpu();
                proc.Refresh(); long priv0 = proc.PrivateMemorySize64;
                var sw = Stopwatch.StartNew();
                model.DoraStore.Ensure(ad, "cascade3", model.ResolveDoraBase);
                sw.Stop();
                proc.Refresh();
                Log($"[cascade3 norm pass] {threads} threads: {sw.Elapsed.TotalSeconds:F1} s over {experts:N0} expert sites ({layers} layers); private memory {priv0 / 1048576.0:F0} -> peak {proc.PeakPagedMemorySize64 / 1048576.0:F0} MiB (peak commit; the GGUF is mmap, not counted); other processes {idle:F1} % CPU just before");
                DoraScaleCache.NormPassThreadsOverride = 0;
                ad.Dispose();
            }
        }
    }

    private static double OtherCpu()
    {
        int self = Environment.ProcessId; double cpu = 0; var a = new Dictionary<int, TimeSpan>();
        foreach (var p in Process.GetProcesses()) { try { if (p.Id != self) a[p.Id] = p.TotalProcessorTime; } catch { } finally { p.Dispose(); } }
        Thread.Sleep(3000);
        foreach (var p in Process.GetProcesses()) { try { if (a.TryGetValue(p.Id, out var t)) cpu += (p.TotalProcessorTime - t).TotalSeconds; } catch { } finally { p.Dispose(); } }
        return 100 * cpu / (3.0 * Environment.ProcessorCount);
    }

    [SkippableFact]
    public void RealQuantizedSites_ZeroB_MagnitudeEqualsRowNorm_ReproducesTheBase_AndWrongNormsDoNot()
    {
        using var model = Load(out var gguf, out var config);
        using (gguf)
        {
            int layers = model.LayerCountForTest;
            var ad = new LoraAdapter("g-is-one", 2, 4f, ["x"]);
            var sitesDone = new List<string>();
            var zeroRowSites = new List<string>();
            for (int l = 0; l < layers; l++)
            {
                var names = new List<string>(LayerSites);
                int ne = model.ExpertCountForTest(l);
                if (ne > 0) foreach (int e in new[] { 0, 1, ne - 1 }) { names.Add($"mlp.experts.{e}.up_proj"); names.Add($"mlp.experts.{e}.down_proj"); }
                foreach (string proj in names)
                {
                    if (model.LoraSiteShape(l, proj) is not { } shape || model.ResolveDoraBase(l, proj) is not { } b) continue;
                    var norms = RowNorms(b);
                    if (norms.Any(n => n == 0)) zeroRowSites.Add($"{l}:{proj} ({norms.Count(n => n == 0)} zero rows)");   // m = 0 there: g = 1 by the shared zero-row rule
                    AddSite(ad, l, proj, shape.In, shape.Out, 2, zeroB: true, mag: o => (float)norms[o]);
                    sitesDone.Add($"{l}:{proj}:{b.QuantType}");
                }
            }
            Log($"[cascade3 g=1] sites with zero-norm rows (accepted, g = 1): {zeroRowSites.Count}; first: {string.Join("; ", zeroRowSites.Take(6))}");
            Log($"[cascade3 g=1] {sitesDone.Count} sites over {layers} layers; quant types: {string.Join(", ", sitesDone.Select(s => s.Split(':')[^1]).Distinct())}");
            int[] ids = Enumerable.Range(0, 32).Select(i => 100 + i * 13 % 4000).ToArray(), pos = Enumerable.Range(0, 32).ToArray();
            float[] Go(ILoraAdapter? a) { model.ResetSequenceState(); using var r = ((IModel)model).Forward(ids, pos, -1, null, a); return new ReadOnlySpan<float>((void*)r.DataPointer, r.Shape[0] * r.Shape[1]).ToArray(); }
            var baseRow = Go(null);
            var dora = Go(ad);
            double d0 = Max(baseRow, dora);
            Log($"[cascade3 g=1] max|dlogit| base vs DoRA(B=0, m=||W0||) = {d0:E2} (expect 0)");
            foreach (var mut in new[] { DoraScaleCache.DoraMutant.WrongAxis, DoraScaleCache.DoraMutant.IgnoreMagnitude })
            {
                var ad2 = new LoraAdapter($"mut-{mut}", 2, 4f, ["x"]);
                foreach (var (layer, proj, _, w) in ad.EnumerateWeights()!) ad2.AddLayerWeights(layer, proj, w);
                model.DoraStore.Mutant = mut;
                try { double d = Max(baseRow, Go(ad2)); Log($"[cascade3 g=1] mutant {mut}: max|dlogit| vs base = {d:E2}"); Assert.True(d > 1e-3, $"mutant {mut} is not detected ({d:E2})"); }
                catch (LoraNotSupportedException ex) { Log($"[cascade3 g=1] mutant {mut}: refused at admission (detected): {ex.Message[..Math.Min(110, ex.Message.Length)]}"); }
                finally { model.DoraStore.Mutant = DoraScaleCache.DoraMutant.None; }
            }
            // the real layer-0 in_proj with its zero rows: small m on them is accepted (output stays the base), a large m is refused by name
            {
                int l0 = 0; var b0 = model.ResolveDoraBase(l0, "in_proj")!.Value; var n0 = RowNorms(b0); var nz = n0.Where(x => x > 0).OrderBy(x => x).ToArray();
                double med = nz[nz.Length / 2];
                Log($"[cascade3 zero rows] layer 0 in_proj: {n0.Count(x => x == 0)} zero rows of {n0.Length}; nonzero row norms: min {nz[0]:G4} = {nz[0] / med:P1} of the median {med:G4}, max {nz[^1]:G4}");
                foreach (double frac in new[] { 0.0, 0.005, 0.5 })
                {
                    var a1 = new LoraAdapter($"l0-{frac}", 2, 4f, ["x"]); var sh = model.LoraSiteShape(l0, "in_proj")!.Value;
                    AddSite(a1, l0, "in_proj", sh.In, sh.Out, 2, zeroB: true, mag: o => n0[o] > 0 ? (float)n0[o] : (float)(frac * med));
                    if (frac < 0.01) { double d = Max(baseRow, Go(a1)); Log($"[cascade3 zero rows] m on zero rows = {frac:P1} of median: max|dlogit| vs base {d:E2}; {model.DoraStore.LastZeroRowReport}"); Assert.True(d == 0 || d < 1e-5); }
                    else { var ex = Assert.Throws<LoraNotSupportedException>(() => Go(a1)); Log($"[cascade3 zero rows] m = {frac:P1} of median: refused: {ex.Message[..Math.Min(150, ex.Message.Length)]}"); }
                }
            }
            Assert.True(d0 == 0 || d0 < 1e-5, $"g != 1 somewhere: DoRA run differs from the base by {d0:E2}");
        }
    }

    private static double Max(float[] a, float[] b) { double m = 0; for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i])); return m; }

    /// <summary>Independent row norms (double) of the dequantized base: BaseScale x row.</summary>
    private static double[] RowNorms(DoraBaseSite b)
    {
        var norms = new double[b.OutputDim];
        long rowBytes = Dequantize.RowByteSize(b.InputDim, b.QuantType);
        Parallel.For(0, b.OutputDim, () => new float[b.InputDim], (o, _, row) =>
        {
            Dequantize.ToFloat32(b.Weight + (nint)(o * rowBytes), b.InputDim, b.QuantType, row);
            double ss = 0; foreach (float v in row) { double x = (double)v * b.BaseScale; ss += x * x; }
            norms[o] = Math.Sqrt(ss); return row;
        }, _ => { });
        return norms;
    }
}
