using System.Text;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using Xunit;
using Xunit.Abstractions;
using static DotLLM.Tests.Unit.Cuda.Inkling2CudaRig;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// DIAGNOSTIC (#2181), not a gate. The RTX 3060 run of CudaInkling2 failed three tests that the same card's other 198 passed (control arm of the NoLogScale mutant at 63 tokens, the experts:up_proj LoRA site,
/// adapted decode after a ring wrap). These runs replay those fixtures on the CPU reference and the CUDA host with a trace after the embedding, every layer visit and the final norm, and print the relative L2
/// of CUDA against CPU per stage plus the first stage above <see cref="Flag"/> and the experts each routing step selected, so ONE run names the first stage to diverge (a stage with a large relative error that is
/// followed by identical routing is a kernel fault; a routing difference with small stage errors before it is a near-tie flip). They assert only that traces were captured.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaInkling2StageDiagnostics
{
    private const double Flag = 0.02;   // F16 activation noise is ~1e-3 relative; 2% names a real divergence

    private static readonly int[] Long = [3, 5, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11, 13, 0, 5, 7, 3, 9, 2, 8, 1, 6, 4, 10, 12, 5, 3, 7, 11, 2, 9, 4];

    private readonly ITestOutputHelper _out;
    public CudaInkling2StageDiagnostics(ITestOutputHelper output) => _out = output;

    private sealed class Capture
    {
        public readonly List<string> Order = [];
        public readonly Dictionary<string, List<float>> Stages = [];
        public readonly SortedDictionary<int, List<int>> Routes = [];
        public void Add(string name, ReadOnlySpan<float> d)
        {
            if (!Stages.TryGetValue(name, out var l)) { Stages[name] = l = []; Order.Add(name); }
            foreach (float v in d) l.Add(v);
        }
        public void Route(int slot, int[] sel) { if (!Routes.TryGetValue(slot, out var l)) Routes[slot] = l = []; l.AddRange(sel); }
    }

    private sealed record Step(int[] Ids, int Start, bool LastOnly);

    private static List<Step> Plan(int[] prompt, int[] decode)
    {
        var steps = new List<Step> { new(prompt, 0, decode.Length > 0) };
        for (int i = 0; i < decode.Length; i++) steps.Add(new([decode[i]], prompt.Length + i, false));
        return steps;
    }

    private static (Capture Cpu, Capture Cuda)[] Run(Inkling2CudaRig rig, List<Step> steps, ILoraAdapter? adapter)
    {
        var result = new (Capture, Capture)[steps.Count];
        using var st = rig.Cpu.CreateState();
        rig.Cuda.ResetSequenceState();
        for (int i = 0; i < steps.Count; i++)
        {
            var s = steps[i];
            int[] pos = Enumerable.Range(s.Start, s.Ids.Length).ToArray();
            var cpu = new Capture(); var cuda = new Capture();
            rig.Cpu.Trace = (n, d, r, c) => cpu.Add(n, d);
            rig.Cpu.RouteTrace = (slot, sel, _) => cpu.Route(slot, sel);
            rig.Cuda.Trace = (n, d, r, c) => cuda.Add(n, d);
            rig.Cuda.RouteTrace = (slot, sel, _) => cuda.Route(slot, sel);
            try
            {
                using (rig.Cpu.ForwardWithState(s.Ids, pos, -1, st, s.LastOnly, adapter)) { }
                using (((IModel)rig.Cuda).Forward(s.Ids, pos, -1, null, adapter, null, s.LastOnly)) { }
            }
            finally { rig.Cpu.Trace = null; rig.Cpu.RouteTrace = null; rig.Cuda.Trace = null; rig.Cuda.RouteTrace = null; }
            result[i] = (cpu, cuda);
        }
        return result;
    }

    private static double RelL2(List<float> a, List<float> b, out int worstRow, int cols)
    {
        double num = 0, den = 0, worst = -1; worstRow = -1;
        int n = Math.Min(a.Count, b.Count);
        for (int r = 0; r * cols < n; r++)
        {
            double rn = 0, rd = 0;
            for (int c = 0; c < cols && r * cols + c < n; c++) { double d = a[r * cols + c] - b[r * cols + c]; rn += d * d; rd += (double)a[r * cols + c] * a[r * cols + c]; }
            num += rn; den += rd;
            double rel = Math.Sqrt(rn / (rd + 1e-12));
            if (rel > worst) { worst = rel; worstRow = r; }
        }
        return Math.Sqrt(num / (den + 1e-12));
    }

    /// <summary>Prints every stage of one call and returns the name of the first stage above the flag (or null).</summary>
    private string? Report(string title, Capture cpu, Capture cuda, int hidden, int topk, bool verbose)
    {
        var sb = new StringBuilder();
        sb.AppendLine($"--- {title}");
        string? first = null;
        foreach (string name in cpu.Order)
        {
            if (!cuda.Stages.TryGetValue(name, out var u)) { sb.AppendLine($"  {name,-16} MISSING on CUDA"); continue; }
            var c = cpu.Stages[name];
            double rel = c.Count == u.Count ? RelL2(c, u, out int row, hidden) : double.NaN;
            int w = -1; if (c.Count == u.Count) RelL2(c, u, out w, hidden);
            bool bad = double.IsNaN(rel) || rel > Flag;
            if (bad && first is null) first = $"{name} (rel L2 {rel:E2}, worst row {w}, {c.Count / hidden} rows)";
            if (verbose || bad) sb.AppendLine($"  {name,-16} rel L2 {rel:E3}  worst row {w}{(bad ? "   <-- above flag" : "")}");
        }
        // routing: rows whose selected expert SET differs
        foreach (var (slot, sel) in cpu.Routes)
        {
            if (!cuda.Routes.TryGetValue(slot, out var us) || us.Count != sel.Count) { sb.AppendLine($"  route slot {slot}: CUDA missing or different row count"); continue; }
            var diffRows = new List<int>();
            for (int r = 0; r * topk < sel.Count; r++)
                if (!sel.Skip(r * topk).Take(topk).OrderBy(x => x).SequenceEqual(us.Skip(r * topk).Take(topk).OrderBy(x => x))) diffRows.Add(r);
            if (diffRows.Count > 0) sb.AppendLine($"  route slot {slot}: {diffRows.Count} of {sel.Count / topk} rows select a different expert set: rows {string.Join(",", diffRows.Take(12))}");
        }
        sb.AppendLine($"  FIRST stage above {Flag:P0}: {first ?? "none"}");
        _out.WriteLine(sb.ToString());
        return first;
    }

    private void RunScenario(string title, Inkling2CudaRig rig, List<Step> steps, ILoraAdapter? adapter)
    {
        var caps = Run(rig, steps, adapter);
        Assert.True(caps.All(c => c.Cpu.Order.Count > 0 && c.Cuda.Order.Count > 0), "no traces were captured (the Trace seams did not fire)");
        int H = rig.Config.HiddenSize, topk = rig.Config.Moe?.NumExpertsPerTok ?? 1;
        var firsts = new List<string>();
        for (int i = 0; i < caps.Length; i++)
        {
            bool verbose = i == 0 || caps.Length <= 3;
            string? f = Report($"{title} call {i} ({steps[i].Ids.Length} token(s) from pos {steps[i].Start})", caps[i].Cpu, caps[i].Cuda, H, topk, verbose);
            firsts.Add($"call {i}: {f ?? "clean"}");
        }
        _out.WriteLine($"SUMMARY {title}: " + string.Join(" | ", firsts));
    }

    /// <summary>The NoLogScale mutant's CONTROL arm: 63 tokens in one chunk (positions up to 62), real implementation only.</summary>
    [SkippableFact]
    public void Diag_Control63Tokens_Chunk128()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        int[] tokens = Long.Concat(Long[..31]).ToArray();
        RunScenario("control63/chunk128", rig, Plan(tokens, []), null);
    }

    /// <summary>The same 63 tokens in chunks of 8: separates a position/length fault from a chunk-size one.</summary>
    [SkippableFact]
    public void Diag_Control63Tokens_Chunk8()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 8);
        int[] tokens = Long.Concat(Long[..31]).ToArray();
        RunScenario("control63/chunk8", rig, Plan(tokens, []), null);
    }

    /// <summary>Ring-wrap decode, base model: chunk 4 (ring 12), prompt 20, 12 decode steps.</summary>
    [SkippableFact]
    public void Diag_RingWrapDecode_Base()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        RunScenario("ringwrap/base", rig, Plan(Long[..20], Long[20..]), null);
    }

    /// <summary>Ring-wrap decode with the all-sites adapter of the failing test (rank 5, alpha 7).</summary>
    [SkippableFact]
    public void Diag_RingWrapDecode_AllSitesAdapter()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        using var adapter = rig.Fx.BuildAdapter("all", rig.Fx.AllSites(), 5, 7f);
        RunScenario("ringwrap/adapter", rig, Plan(Long[..20], Long[20..]), adapter);
    }

    /// <summary>The experts:up_proj site group at the amplitudes the failing test used (0.08 clean on the 3060, 0.10 and 0.12 failed).</summary>
    [SkippableTheory]
    [InlineData(0.08f)]
    [InlineData(0.10f)]
    [InlineData(0.12f)]
    public void Diag_ExpertsUpProj_Adapter(float amplitude)
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        var sites = rig.Fx.AllSites().Where(s => s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal) && s.Proj.EndsWith("up_proj", StringComparison.Ordinal));
        using var adapter = rig.Fx.BuildAdapter("g", sites, 5, 7f, amplitude: amplitude);
        int[] prompt = [3, 5, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11];
        RunScenario($"up_proj/amp{amplitude}", rig, Plan(prompt, []), adapter);
    }
}
