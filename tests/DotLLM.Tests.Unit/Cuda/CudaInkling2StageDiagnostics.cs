using System.Text;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Architectures;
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
        public readonly SortedDictionary<int, List<float>> Scores = [];   // CPU only: sigmoid + bias per expert, [rows * experts]
        public readonly SortedDictionary<int, List<float>> Weights = [];  // CPU only
        public void Add(string name, ReadOnlySpan<float> d)
        {
            if (!Stages.TryGetValue(name, out var l)) { Stages[name] = l = []; Order.Add(name); }
            foreach (float v in d) l.Add(v);
        }
        public void Route(int slot, int[] sel, float[]? scores)
        {
            if (!Routes.TryGetValue(slot, out var l)) Routes[slot] = l = [];
            l.AddRange(sel);
            if (scores is { Length: > 0 }) { if (!Scores.TryGetValue(slot, out var sc)) Scores[slot] = sc = []; sc.AddRange(scores); }
        }
        public void RouteWeights(int slot, float[] w) { if (!Weights.TryGetValue(slot, out var l)) Weights[slot] = l = []; l.AddRange(w); }
    }

    private sealed record Step(int[] Ids, int Start, bool LastOnly);

    private static List<Step> Plan(int[] prompt, int[] decode)
    {
        var steps = new List<Step> { new(prompt, 0, decode.Length > 0) };
        for (int i = 0; i < decode.Length; i++) steps.Add(new([decode[i]], prompt.Length + i, false));
        return steps;
    }

    /// <summary>Runs the CPU and the CUDA host over the same calls. With <paramref name="forced"/> the CUDA host replays the CPU's expert selections and routing weights of the same call (every other kernel is the real one).</summary>
    private static (Capture Cpu, Capture Cuda)[] Run(Inkling2CudaRig rig, List<Step> steps, ILoraAdapter? adapter, bool forced)
    {
        var result = new (Capture, Capture)[steps.Count];
        using var st = rig.Cpu.CreateState();
        rig.Cuda.ResetSequenceState();
        for (int i = 0; i < steps.Count; i++)
        {
            var s = steps[i];
            int[] pos = Enumerable.Range(s.Start, s.Ids.Length).ToArray();
            var cpu = new Capture(); var cuda = new Capture();
            int T = s.Ids.Length;
            rig.Cpu.Trace = (n, d, r, c) => cpu.Add(n, d);
            rig.Cpu.RouteTrace = (slot, sel, sc) => cpu.Route(slot, sel, sc);
            rig.Cpu.RouteWeightTrace = (slot, sel, w) => cpu.RouteWeights(slot, w);
            rig.Cuda.Trace = (n, d, r, c) => cuda.Add(n, d);
            rig.Cuda.RouteTrace = (slot, sel, _) => cuda.Route(slot, sel, null);
            try
            {
                using (rig.Cpu.ForwardWithState(s.Ids, pos, -1, st, s.LastOnly, adapter)) { }
                if (forced)
                {
                    int start = s.Start;
                    rig.Cuda.ForcedRoute = (slot, pos0, t) =>
                    {
                        if (!cpu.Routes.TryGetValue(slot, out var sel) || !cpu.Weights.TryGetValue(slot, out var w)) return null;
                        int k = sel.Count / T;
                        return (sel.Skip((pos0 - start) * k).Take(t * k).ToArray(), w.Skip((pos0 - start) * k).Take(t * k).ToArray());
                    };
                }
                using (((IModel)rig.Cuda).Forward(s.Ids, pos, -1, null, adapter, null, s.LastOnly)) { }
            }
            finally { rig.Cpu.Trace = null; rig.Cpu.RouteTrace = null; rig.Cpu.RouteWeightTrace = null; rig.Cuda.Trace = null; rig.Cuda.RouteTrace = null; rig.Cuda.ForcedRoute = null; }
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

    private static double RowRel(List<float> a, List<float> b, int row, int cols)
    {
        double rn = 0, rd = 0;
        for (int c = 0; c < cols; c++) { double d = a[row * cols + c] - b[row * cols + c]; rn += d * d; rd += (double)a[row * cols + c] * a[row * cols + c]; }
        return Math.Sqrt(rn / (rd + 1e-12));
    }

    /// <summary>Layer-output stages in visit order (<c>pre.l*</c>, <c>pass*.l*</c>, <c>post.l*</c>); the CPU's trace also holds embed, result_norm and per-slot attention/FFN rows, which would misalign the visit index.</summary>
    private static List<string> LayerStages(List<string> order) => order.Where(n => n.StartsWith("pre.l") || n.StartsWith("pass") || n.StartsWith("post.l")).ToList();

    /// <summary>Routing slot of each stage after the embedding, in visit order (prelude, every pass of the loop, postlude), from the fixture's loop layout.</summary>
    private static List<int> VisitSlots()
    {
        int n = Inkling2CudaFixture.NumLayers, start = Inkling2CudaFixture.LoopStart, end = Inkling2CudaFixture.LoopEnd, passes = Inkling2CudaFixture.Passes, core = end - start;
        var slots = new List<int>();
        for (int il = 0; il < start; il++) slots.Add(il);
        for (int pass = 0; pass < passes; pass++) for (int ip = start; ip < end; ip++) slots.Add(pass == 0 ? ip : n + (pass - 1) * core + (ip - start));
        for (int il = end; il < n; il++) slots.Add(il);
        return slots;
    }

    /// <summary>Prints every stage of one call and returns (first stage above the flag, worst stage rel L2 over every stage after the embedding).</summary>
    private (string? First, double Worst) Report(string title, Capture cpu, Capture cuda, int hidden, int tokens, bool verbose)
    {
        var sb = new StringBuilder();
        sb.AppendLine($"--- {title}");
        string? first = null; double worstAll = 0;
        foreach (string name in cpu.Order)
        {
            if (!cuda.Stages.TryGetValue(name, out var u)) { sb.AppendLine($"  {name,-16} MISSING on CUDA"); continue; }
            var c = cpu.Stages[name];
            double rel = c.Count == u.Count ? RelL2(c, u, out int w, hidden) : double.NaN;
            w = -1; if (c.Count == u.Count) RelL2(c, u, out w, hidden);
            bool bad = double.IsNaN(rel) || rel > Flag;
            if (name != "embed") worstAll = Math.Max(worstAll, double.IsNaN(rel) ? double.PositiveInfinity : rel);
            if (bad && first is null) first = $"{name} (rel L2 {rel:E2}, worst row {w}, {c.Count / hidden} rows)";
            if (verbose || bad) sb.AppendLine($"  {name,-16} rel L2 {rel:E3}  worst row {w}{(bad ? "   <-- above flag" : "")}");
        }
        // routing: rows whose selected expert SET differs; K comes from the row count of THIS call (the config's NumExpertsPerTok is not the host's top-k).
        var slots = VisitSlots(); var stageNames = LayerStages(cpu.Order);
        // the FIRST flip of a call in visit order is the one whose input was only perturbed by F16 noise; later flips may be downstream of it
        int firstFlipVisit = int.MaxValue;
        foreach (var (slot0, sel0) in cpu.Routes)
        {
            if (!cuda.Routes.TryGetValue(slot0, out var us0) || us0.Count != sel0.Count) continue;
            int k0 = sel0.Count / tokens;
            for (int r = 0; r < tokens; r++)
                if (!sel0.Skip(r * k0).Take(k0).OrderBy(x => x).SequenceEqual(us0.Skip(r * k0).Take(k0).OrderBy(x => x))) { firstFlipVisit = Math.Min(firstFlipVisit, slots.IndexOf(slot0)); break; }
        }
        foreach (var (slot, sel) in cpu.Routes.OrderBy(kv => slots.IndexOf(kv.Key)))
        {
            if (!cuda.Routes.TryGetValue(slot, out var us) || us.Count != sel.Count) { sb.AppendLine($"  route slot {slot}: CUDA missing or different row count"); continue; }
            int k = sel.Count / tokens;
            var diffRows = new List<int>();
            for (int r = 0; r < tokens; r++)
                if (!sel.Skip(r * k).Take(k).OrderBy(x => x).SequenceEqual(us.Skip(r * k).Take(k).OrderBy(x => x))) diffRows.Add(r);
            if (diffRows.Count == 0) continue;
            sb.AppendLine($"  route slot {slot}{(slots.IndexOf(slot) == firstFlipVisit ? " [FIRST FLIP IN VISIT ORDER]" : " [downstream of the first flip]")}: {diffRows.Count} of {tokens} tokens select a different expert set (K={k}): tokens {string.Join(",", diffRows.Take(12))}");
            // the input of this slot's layer is the previous stage; its per-token error is the perturbation the router saw
            int visit = slots.IndexOf(slot);
            string? prevName = visit <= 0 ? "embed" : stageNames[visit - 1];
            foreach (int r in diffRows.Take(8))
            {
                string margin = "n/a";
                if (cpu.Scores.TryGetValue(slot, out var sc) && sc.Count >= tokens * (sc.Count / tokens))
                {
                    int E = sc.Count / tokens;
                    var row = sc.Skip(r * E).Take(E).OrderByDescending(x => x).ToArray();
                    margin = $"{row[k - 1] - row[k]:E2} (kth {row[k - 1]:F4}, next {row[k]:F4})";
                }
                string inErr = cpu.Stages.TryGetValue(prevName, out var pc) && cuda.Stages.TryGetValue(prevName, out var pu) && pc.Count == pu.Count && pc.Count >= (r + 1) * hidden ? RowRel(pc, pu, r, hidden).ToString("E2") : "n/a";
                sb.AppendLine($"    token {r}: CPU margin between the last selected and first rejected expert {margin}; input row ({prevName}) rel error {inErr}");
            }
        }
        sb.AppendLine($"  FIRST stage above {Flag:P0}: {first ?? "none"}; worst stage rel L2 {worstAll:E2}");
        _out.WriteLine(sb.ToString());
        return (first, worstAll);
    }

    private double RunScenario(string title, Inkling2CudaRig rig, List<Step> steps, ILoraAdapter? adapter, bool forced)
    {
        var caps = Run(rig, steps, adapter, forced);
        Assert.True(caps.All(c => c.Cpu.Order.Count > 0 && c.Cuda.Order.Count > 0), "no traces were captured (the Trace seams did not fire)");
        int H = rig.Config.HiddenSize;
        var firsts = new List<string>(); double worst = 0;
        for (int i = 0; i < caps.Length; i++)
        {
            bool verbose = i == 0 || caps.Length <= 3;
            var (f, w) = Report($"{title}{(forced ? " [CPU routes forced]" : "")} call {i} ({steps[i].Ids.Length} token(s) from pos {steps[i].Start})", caps[i].Cpu, caps[i].Cuda, H, steps[i].Ids.Length, verbose);
            worst = Math.Max(worst, w);
            firsts.Add($"call {i}: {f ?? "clean"}");
        }
        _out.WriteLine($"SUMMARY {title}{(forced ? " [forced]" : "")}: worst stage rel L2 {worst:E2}; " + string.Join(" | ", firsts));
        return worst;
    }

    // ───────────── the CPU's own F16 floor (no GPU) ─────────────

    private sealed record CpuOnly(Inkling2CudaFixture Fx, DotLLM.Models.Architectures.Inkling2TransformerModel Cpu, IDisposable File) : IDisposable
    {
        public void Dispose() { Cpu.Dispose(); File.Dispose(); Fx.Dispose(); }
    }

    private static CpuOnly BuildCpuOnly()
    {
        var fx = new Inkling2CudaFixture();
        var file = DotLLM.Models.Gguf.GgufFile.Open(fx.WriteOracleGguf());
        var cpu = DotLLM.Models.Architectures.Inkling2TransformerModel.LoadFromGguf(file, DotLLM.Models.Gguf.GgufModelConfigExtractor.Extract(file.Metadata), DotLLM.Core.Configuration.ThreadingConfig.SingleThreaded,
            new DotLLM.Models.Architectures.Inkling2Options(ConvState: DotLLM.Models.Architectures.Inkling2ConvStateStorage.BF16));
        return new CpuOnly(fx, cpu, file);
    }

    /// <summary>Per-call worst layer-stage rel L2 of the CPU with layer outputs rounded to F16 (and the F32 CPU run's routes forced) against the plain F32 CPU run.</summary>
    private static double[] CpuF16Floor(CpuOnly c, List<Step> steps, ILoraAdapter? adapter, bool forceRoutes, int hidden, bool inner)
    {
        var worst = new double[steps.Count];
        using var st32 = c.Cpu.CreateState(); using var st16 = c.Cpu.CreateState();
        for (int i = 0; i < steps.Count; i++)
        {
            var s = steps[i]; int[] pos = Enumerable.Range(s.Start, s.Ids.Length).ToArray();
            var f32 = new Capture(); var f16 = new Capture();
            c.Cpu.Trace = (n, d, r, cc) => f32.Add(n, d); c.Cpu.RouteWeightTrace = (slot, sel, w) => { f32.Route(slot, sel, null); f32.RouteWeights(slot, w); };
            using (c.Cpu.ForwardWithState(s.Ids, pos, -1, st32, s.LastOnly, adapter)) { }
            c.Cpu.Trace = (n, d, r, cc) => f16.Add(n, d); c.Cpu.RouteWeightTrace = null; c.Cpu.RoundLayerOutputsToF16 = true; c.Cpu.RoundInnerActivationsToF16 = inner; c.Cpu.LoraEmulateBf16Tmp = inner;
            if (forceRoutes) c.Cpu.ForcedRoute = (slot, rows) => f32.Routes.TryGetValue(slot, out var sel) ? (sel.ToArray(), f32.Weights[slot].ToArray()) : null;
            try { using (c.Cpu.ForwardWithState(s.Ids, pos, -1, st16, s.LastOnly, adapter)) { } }
            finally { c.Cpu.Trace = null; c.Cpu.RoundLayerOutputsToF16 = false; c.Cpu.RoundInnerActivationsToF16 = false; c.Cpu.LoraEmulateBf16Tmp = false; c.Cpu.ForcedRoute = null; }
            foreach (string name in LayerStages(f32.Order))
                if (f16.Stages.TryGetValue(name, out var u)) worst[i] = Math.Max(worst[i], RelL2(f32.Stages[name], u, out _, hidden));
        }
        return worst;
    }

    private static readonly int[] Long20 = Long[..20];

    /// <summary>Prints (and returns the per-call worst of) the CPU moving against ITSELF when every layer output is stored as F16, in the ring-wrap adapter scenario.</summary>
    [Fact]
    public void CpuOnly_F16ActivationFloor_RingWrapAdapter()
    {
        using var c = BuildCpuOnly();
        using var adapter = c.Fx.BuildAdapter("all", c.Fx.AllSites(), 5, 7f);
        var steps = Plan(Long20, Long[20..]);
        int H = Inkling2CudaFixture.Hidden;
        var rows = new (string Name, double[] V)[]
        {
            ("outputs only, adapter, forced", CpuF16Floor(c, steps, adapter, true, H, false)),
            ("INNER, base, forced", CpuF16Floor(c, steps, null, true, H, true)),
            ("INNER, base, unforced", CpuF16Floor(c, steps, null, false, H, true)),
            ("INNER, adapter, forced", CpuF16Floor(c, steps, adapter, true, H, true)),
            ("INNER, adapter, unforced", CpuF16Floor(c, steps, adapter, false, H, true)),
        };
        _out.WriteLine("per-call worst layer-stage rel L2 of the F16-storing CPU against the F32 CPU (same calls; CUDA forced ring-wrap: call 4 = 1.52E-2 with the adapter; base unforced 8.85E-3):");
        _out.WriteLine("call  " + string.Join("  ", rows.Select(r => r.Name)));
        for (int i = 0; i < steps.Count; i++) _out.WriteLine($"{i,4}  " + string.Join("  ", rows.Select(r => r.V[i].ToString("E2"))));
        foreach (var r in rows) _out.WriteLine($"{r.Name,-28} worst {r.V.Max():E2}");
    }

    /// <summary>The decisive bound: with the CPU's expert selections replayed on CUDA, no stage may exceed this (the unforced baseline floor is about 2.5e-3).</summary>
    private const double ForcedBound = 0.01;

    /// <summary>
    /// The ring-wrap decode bound, DERIVED from the CPU storing F16 at the points where the CUDA host does (<see cref="CpuOnly_F16ActivationFloor_RingWrapAdapter"/>; measured, same 13 calls, routes forced):
    /// base worst 8.4E-3 (CUDA base, unforced: 8.85E-3), all-sites adapter worst 1.08E-2 at call 4 (CUDA: 1.52E-2 at call 4); per call 3.5E-3..8.4E-3 base, 4.1E-3..1.08E-2 adapter. The bound is 2 x the CPU adapter worst
    /// (the two engines' noise adds), so ForcedBound's 1E-2 sat just under the floor of the scenario itself, not under a fault.
    /// </summary>
    private const double RingWrapBound = 0.022;

    /// <summary>The NoLogScale mutant's CONTROL arm: 63 tokens in one chunk (positions up to 62), real implementation only.</summary>
    [SkippableFact]
    public void Diag_Control63Tokens_Chunk128()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        int[] tokens = Long.Concat(Long[..31]).ToArray();
        RunScenario("control63/chunk128", rig, Plan(tokens, []), null, forced: false);
    }

    /// <summary>The same 63 tokens in chunks of 8: separates a position/length fault from a chunk-size one.</summary>
    [SkippableFact]
    public void Diag_Control63Tokens_Chunk8()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 8);
        int[] tokens = Long.Concat(Long[..31]).ToArray();
        RunScenario("control63/chunk8", rig, Plan(tokens, []), null, forced: false);
    }

    /// <summary>Ring-wrap decode, base model: chunk 4 (ring 12), prompt 20, 12 decode steps.</summary>
    [SkippableFact]
    public void Diag_RingWrapDecode_Base()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        RunScenario("ringwrap/base", rig, Plan(Long[..20], Long[20..]), null, forced: false);
    }

    /// <summary>Ring-wrap decode with the all-sites adapter of the failing test (rank 5, alpha 7).</summary>
    [SkippableFact]
    public void Diag_RingWrapDecode_AllSitesAdapter()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        using var adapter = rig.Fx.BuildAdapter("all", rig.Fx.AllSites(), 5, 7f);
        RunScenario("ringwrap/adapter", rig, Plan(Long[..20], Long[20..]), adapter, forced: false);
    }

    /// <summary>The experts:up_proj site group at the amplitudes the failing test used (0.08 clean on the 3060, 0.10 and 0.12 failed).</summary>
    [SkippableTheory]
    [InlineData(0.08f)]
    [InlineData(0.10f)]
    [InlineData(0.12f)]
    public void Diag_ExpertsUpProj_Adapter(float amplitude)
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        using var adapter = UpProjAdapter(rig, amplitude);
        RunScenario($"up_proj/amp{amplitude}", rig, Plan(Prompt12, []), adapter, forced: false);
    }

    private static readonly int[] Prompt12 = [3, 5, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11];

    private static LoraAdapter UpProjAdapter(Inkling2CudaRig rig, float amplitude) =>
        rig.Fx.BuildAdapter("g", rig.Fx.AllSites().Where(s => s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal) && s.Proj.EndsWith("up_proj", StringComparison.Ordinal)), 5, 7f, amplitude: amplitude);

    // ───────────── the decisive arm: the CPU's expert selections replayed on the CUDA forward ─────────────
    // If the divergence is a top-k near-tie flip seeded by the ordinary ~2.5e-3 activation error, forcing the CPU's selections must leave EVERY stage near that floor in all three failing cases.
    // A stage above ForcedBound with the routes forced is a real kernel / state fault.

    [SkippableFact]
    public void Forced_Control63Tokens_StaysNearTheFloor()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        int[] tokens = Long.Concat(Long[..31]).ToArray();
        double worst = RunScenario("control63/chunk128", rig, Plan(tokens, []), null, forced: true);
        Assert.True(worst < ForcedBound, $"with the CPU's routes forced a stage still diverges by {worst:E2}: a kernel / state fault, not a routing flip");
    }

    [SkippableFact]
    public void Forced_RingWrapDecode_AllSitesAdapter_StaysNearTheFloor()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        using var adapter = rig.Fx.BuildAdapter("all", rig.Fx.AllSites(), 5, 7f);
        double worst = RunScenario("ringwrap/adapter", rig, Plan(Long[..20], Long[20..]), adapter, forced: true);
        Assert.True(worst < RingWrapBound, $"with the CPU's routes forced a stage still diverges by {worst:E2}: a kernel / state fault, not a routing flip");
    }

    private static readonly string[] SiteGroups = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_attn", "attn_sink_proj", "rel_proj", "k_conv_proj", "v_conv_proj", "mlp.gate",
        "experts:gate_proj", "experts:up_proj", "experts:down_proj", "controllers:attn", "controllers:k", "controllers:v", "controllers:mlp"];

    private static bool InGroup((int Layer, string Proj) s, string g) =>
        g.StartsWith("experts:", StringComparison.Ordinal) ? s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal) && s.Proj.EndsWith(g["experts:".Length..], StringComparison.Ordinal)
        : g.StartsWith("controllers:", StringComparison.Ordinal) ? s.Proj.StartsWith("controllers." + g["controllers:".Length..] + ".", StringComparison.Ordinal)
        : s.Proj == g;

    /// <summary>
    /// DIAGNOSTIC (#2181): the forced ring-wrap decode sits at 1.5e-2 on the 3060 while the CPU against ITSELF with F16 layer outputs and the same routes forced is 2.9e-3
    /// (<see cref="CpuOnly_F16ActivationFloor_RingWrapAdapter"/>). This prints the forced worst stage with the base model, the all-sites adapter, each site group alone and the adapter with each group left out, so the stage / LoRA site that
    /// carries the excess is named by one run.
    /// </summary>
    [SkippableFact]
    public void Diag_RingWrapDecode_Forced_BySiteGroup()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        var plan = Plan(Long[..20], Long[20..]);
        var all = rig.Fx.AllSites().ToArray();
        var table = new List<string> { $"base                    {RunScenario("ringwrap/base", rig, plan, null, forced: true):E2}" };
        using (var a = rig.Fx.BuildAdapter("all", all, 5, 7f)) table.Add($"all sites                {RunScenario("ringwrap/all", rig, plan, a, forced: true):E2}");
        foreach (string g in SiteGroups)
        {
            using var only = rig.Fx.BuildAdapter("only", all.Where(x => InGroup(x, g)).ToArray(), 5, 7f);
            using var without = rig.Fx.BuildAdapter("without", all.Where(x => !InGroup(x, g)).ToArray(), 5, 7f);
            table.Add($"{g,-24} alone {RunScenario($"ringwrap/only {g}", rig, plan, only, forced: true):E2}   all-but {RunScenario($"ringwrap/without {g}", rig, plan, without, forced: true):E2}");
        }
        _out.WriteLine("RING-WRAP FORCED worst stage rel L2 by site group:" + Environment.NewLine + string.Join(Environment.NewLine, table));
    }

    /// <summary>The ring-indexing mutant must break the forced ring-wrap bound (base model: no adapter involved) while the real host holds it.</summary>
    [SkippableFact]
    public void Forced_RingWrapDecode_RingTooSmallMutant_BreaksTheBound()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        var plan = Plan(Long[..20], Long[20..]);
        double real = RunScenario("ringwrap/base", rig, plan, null, forced: true);
        rig.Cuda.Mutant = CudaInkling2Mutant.RingTooSmall;
        double mutant;
        try { mutant = RunScenario("ringwrap/base RingTooSmall", rig, plan, null, forced: true); }
        finally { rig.Cuda.Mutant = CudaInkling2Mutant.None; }
        _out.WriteLine($"ring-wrap forced worst: real {real:E2}, RingTooSmall mutant {mutant:E2}, bound {RingWrapBound:E2}");
        Assert.True(real < RingWrapBound, $"the real host already exceeds the bound ({real:E2})");
        Assert.True(mutant > RingWrapBound, $"RingTooSmall survived: worst stage {mutant:E2} is not above the bound {RingWrapBound:E2}");
    }

    /// <summary>Wrong-site adapter mutants must break the settled ring-wrap bound (the real arm is <see cref="Forced_RingWrapDecode_AllSitesAdapter_StaysNearTheFloor"/>).</summary>
    [SkippableTheory]
    [InlineData("LoraWrongLayer")]
    [InlineData("LoraSlotKeyed")]
    [InlineData("LoraPass0Only")]
    public void Forced_RingWrapDecode_WrongSiteAdapterMutants_BreakTheBound(string mutantName)
    {
        var mutant = Enum.Parse<CudaInkling2Mutant>(mutantName);
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        using var adapter = rig.Fx.BuildAdapter("all", rig.Fx.AllSites(), 5, 7f);
        rig.Cuda.Mutant = mutant;
        double worst;
        try { worst = RunScenario($"ringwrap/adapter {mutant}", rig, Plan(Long[..20], Long[20..]), adapter, forced: true); }
        finally { rig.Cuda.Mutant = CudaInkling2Mutant.None; }
        Assert.True(worst > RingWrapBound, $"{mutant} survived: worst stage {worst:E2} is not above the bound {RingWrapBound:E2}");
    }

    [SkippableTheory]
    [InlineData(0.10f)]
    [InlineData(0.12f)]
    public void Forced_ExpertsUpProj_StaysNearTheFloor(float amplitude)
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        using var adapter = UpProjAdapter(rig, amplitude);
        double worst = RunScenario($"up_proj/amp{amplitude}", rig, Plan(Prompt12, []), adapter, forced: true);
        Assert.True(worst < ForcedBound, $"with the CPU's routes forced a stage still diverges by {worst:E2}: a kernel / state fault, not a routing flip");
    }
}
