using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Shared harness of the CUDA Inkling 2 suites (#2165): one synthetic fixture written as the CUDA file (Q8_0 projections, Q8_0 or NVFP4 expert banks) and as the F32 oracle file (the same effective weights),
/// the CPU reference model on the oracle, and the CUDA model on the CUDA file. <b>Build-verified only on the dev host (no NVIDIA GPU): the RTX 3060 run is the evidence.</b>
/// </summary>
internal sealed unsafe class Inkling2CudaRig : IDisposable
{
    private readonly List<IDisposable> _owned = [];

    public Inkling2CudaFixture Fx { get; }
    public ModelConfig Config { get; }
    public Inkling2TransformerModel Cpu { get; }
    public CudaInkling2TransformerModel Cuda { get; }
    public int Vocab => Config.VocabSize;

    private Inkling2CudaRig(Inkling2CudaFixture fx, ModelConfig config, Inkling2TransformerModel cpu, CudaInkling2TransformerModel cuda, List<IDisposable> owned)
    {
        Fx = fx; Config = config; Cpu = cpu; Cuda = cuda; _owned = owned;
    }

    // ───────────────────────────── environment ─────────────────────────────

    /// <summary>True when a CUDA device and the driver are usable (the probe that never throws).</summary>
    public static bool CudaAvailable() => OperatingSystem.IsWindows()
        ? NativeLibrary.TryLoad("nvcuda.dll", out nint h) && Free(h) && DeviceOk()
        : NativeLibrary.TryLoad("libcuda.so.1", out nint h2) && Free(h2) && DeviceOk();

    private static bool Free(nint h) { NativeLibrary.Free(h); return true; }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static bool DeviceOk() => CudaDevice.IsAvailable();

    /// <summary>The PTX directory holding <c>inkling2.ptx</c> (the test output's <c>ptx</c> folder, else <c>native/ptx</c>), or null.</summary>
    public static string? Ptx()
    {
        foreach (var d in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            string full = Path.GetFullPath(d);
            if (File.Exists(Path.Combine(full, "inkling2.ptx"))) return full;
        }
        return null;
    }

    /// <summary>Skips the calling test unless a GPU and the Inkling 2 PTX are present.</summary>
    public static string RequireGpu()
    {
        Skip.IfNot(CudaAvailable(), "No CUDA GPU available");
        string? ptx = Ptx();
        Skip.If(ptx is null, "inkling2.ptx not found (run native/build_ptx.bat)");
        return ptx!;
    }

    // ───────────────────────────── construction ─────────────────────────────

    /// <summary>Builds the rig. <paramref name="chunk"/> is the CUDA prefill chunk (a small value makes the 8-position window ring wrap and exercises carried state across chunks).</summary>
    public static Inkling2CudaRig Build(Inkling2ExpertFormat format = Inkling2ExpertFormat.Q8_0, int chunk = 4, bool convStateF16 = false, bool roundHistory = true, int seed = 7, float logAlpha = 0.1f)
    {
        string ptx = RequireGpu();
        var owned = new List<IDisposable>();
        var fx = new Inkling2CudaFixture(format, seed, logAlpha);
        owned.Add(fx);
        var cudaFile = GgufFile.Open(fx.WriteCudaGguf());
        owned.Add(cudaFile);
        var oracleFile = GgufFile.Open(fx.WriteOracleGguf());
        owned.Add(oracleFile);
        var cfg = GgufModelConfigExtractor.Extract(cudaFile.Metadata);
        var cpu = Inkling2TransformerModel.LoadFromGguf(oracleFile, GgufModelConfigExtractor.Extract(oracleFile.Metadata), ThreadingConfig.SingleThreaded,
            new Inkling2Options(ConvState: convStateF16 ? Inkling2ConvStateStorage.F16 : Inkling2ConvStateStorage.BF16));
        owned.Add(cpu);
        var cuda = CudaInkling2TransformerModel.LoadFromGguf(cudaFile, cfg, 0, ptx, new CudaInkling2Options(MaxChunk: chunk, ConvStateF16: convStateF16, RoundConvHistory: roundHistory));
        owned.Add(cuda);
        return new Inkling2CudaRig(fx, cfg, cpu, cuda, owned);
    }

    /// <summary>A CPU model on the oracle weights with <paramref name="adapter"/> MERGED into them (<c>W + (alpha / rank) A B</c>, no hook code involved).</summary>
    public Inkling2TransformerModel MergedOracle(ILoraAdapter adapter, Inkling2ExpertFormat format, int seed = 7)
    {
        var fx = new Inkling2CudaFixture(format, seed);
        _owned.Add(fx);
        fx.Merge(adapter);
        var file = GgufFile.Open(fx.WriteOracleGguf());
        _owned.Add(file);
        var m = Inkling2TransformerModel.LoadFromGguf(file, GgufModelConfigExtractor.Extract(file.Metadata), ThreadingConfig.SingleThreaded, new Inkling2Options(ConvState: Inkling2ConvStateStorage.BF16));
        _owned.Add(m);
        return m;
    }

    public void Dispose() { for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); }

    // ───────────────────────────── runs ─────────────────────────────

    private static float[] Copy(ITensor t) => new ReadOnlySpan<float>((void*)t.DataPointer, (int)(t.Shape[0] * t.Shape[1])).ToArray();

    /// <summary>CPU logits of every row of <paramref name="tokens"/> on a fresh sequence (<c>[n * vocab]</c>).</summary>
    public static float[] CpuRun(Inkling2TransformerModel m, int[] tokens, ILoraAdapter? adapter = null, bool lastOnly = false)
    {
        using var st = m.CreateState();
        int[] pos = Enumerable.Range(0, tokens.Length).ToArray();
        using var r = m.ForwardWithState(tokens, pos, -1, st, lastOnly, adapter);
        return Copy(r);
    }

    /// <summary>CPU logits rows of a prefill followed by one-token decode steps (all on one sequence state): the rows of the decode steps only (<c>[steps * vocab]</c>).</summary>
    public static float[] CpuDecode(Inkling2TransformerModel m, int[] prompt, int[] steps, ILoraAdapter? adapter = null)
    {
        using var st = m.CreateState();
        using (var _ = m.ForwardWithState(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, st, true, adapter)) { }
        var rows = new List<float>();
        for (int i = 0; i < steps.Length; i++)
        {
            using var r = m.ForwardWithState([steps[i]], [prompt.Length + i], -1, st, false, adapter);
            rows.AddRange(Copy(r));
        }
        return rows.ToArray();
    }

    /// <summary>CUDA logits of every row of <paramref name="tokens"/> on a fresh sequence.</summary>
    public float[] CudaRun(int[] tokens, ILoraAdapter? adapter = null, bool lastOnly = false)
    {
        Cuda.ResetSequenceState();
        int[] pos = Enumerable.Range(0, tokens.Length).ToArray();
        using var r = ((IModel)Cuda).Forward(tokens, pos, -1, null, adapter, null, lastOnly);
        return Copy(r);
    }

    /// <summary>CUDA decode rows after a prefill (the same shape as <see cref="CpuDecode"/>).</summary>
    public float[] CudaDecode(int[] prompt, int[] steps, ILoraAdapter? adapter = null)
    {
        Cuda.ResetSequenceState();
        using (var _ = ((IModel)Cuda).Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, null, adapter, null, true)) { }
        var rows = new List<float>();
        for (int i = 0; i < steps.Length; i++)
        {
            using var r = ((IModel)Cuda).Forward([steps[i]], [prompt.Length + i], -1, null, adapter, null, false);
            rows.AddRange(Copy(r));
        }
        return rows.ToArray();
    }

    // ───────────────────────────── CPU routes, replayed on CUDA (#2181) ─────────────────────────────

    /// <summary>The experts the CPU reference selected (and their routing weights) per routing slot, for one forward call: what <see cref="CudaRunForced"/> replays on the CUDA host.</summary>
    public sealed class CpuRoutes
    {
        public readonly SortedDictionary<int, List<int>> Sel = [];
        public readonly SortedDictionary<int, List<float>> Weights = [];
        public int TopK;
        internal void Add(int slot, int[] sel, float[] w, int rows)
        {
            if (!Sel.TryGetValue(slot, out var l)) { Sel[slot] = l = []; Weights[slot] = []; }
            l.AddRange(sel); Weights[slot].AddRange(w);
            TopK = rows > 0 ? sel.Length / rows : TopK;
        }
        /// <summary>The CPU's choice for rows <paramref name="row0"/>.. of <paramref name="slot"/>, or null when this slot was not routed on the CPU (the router kernel then decides).</summary>
        public (int[] Sel, float[] Weights)? Slice(int slot, int row0, int rows)
        {
            if (!Sel.TryGetValue(slot, out var l) || TopK == 0) return null;
            return (l.Skip(row0 * TopK).Take(rows * TopK).ToArray(), Weights[slot].Skip(row0 * TopK).Take(rows * TopK).ToArray());
        }
    }

    /// <summary>CPU logits of every row on a fresh sequence, with the routes the CPU took.</summary>
    public static (float[] Logits, CpuRoutes Routes) CpuRunRouted(Inkling2TransformerModel m, int[] tokens, ILoraAdapter? adapter = null, bool lastOnly = false)
    {
        var routes = new CpuRoutes();
        m.RouteWeightTrace = (slot, sel, w) => routes.Add(slot, sel, w, tokens.Length);
        try { return (CpuRun(m, tokens, adapter, lastOnly), routes); }
        finally { m.RouteWeightTrace = null; }
    }

    /// <summary>CUDA logits of every row with the router replaced by the CPU's selections and weights (every other kernel is the real one).</summary>
    public float[] CudaRunForced(int[] tokens, CpuRoutes routes, ILoraAdapter? adapter = null, bool lastOnly = false)
    {
        Cuda.ForcedRoute = (slot, pos0, t) => routes.Slice(slot, pos0, t);
        try { return CudaRun(tokens, adapter, lastOnly); }
        finally { Cuda.ForcedRoute = null; }
    }

    /// <summary>CPU decode rows with the routes of every call (the prefill first, then one per step).</summary>
    public static (float[] Rows, List<CpuRoutes> Calls) CpuDecodeRouted(Inkling2TransformerModel m, int[] prompt, int[] steps, ILoraAdapter? adapter = null)
    {
        var calls = new List<CpuRoutes>();
        using var st = m.CreateState();
        var cur = new CpuRoutes(); int curRows = prompt.Length;
        m.RouteWeightTrace = (slot, sel, w) => cur.Add(slot, sel, w, curRows);
        try
        {
            using (var _ = m.ForwardWithState(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, st, true, adapter)) { }
            calls.Add(cur);
            var rows = new List<float>();
            for (int i = 0; i < steps.Length; i++)
            {
                cur = new CpuRoutes(); curRows = 1;
                using var r = m.ForwardWithState([steps[i]], [prompt.Length + i], -1, st, false, adapter);
                rows.AddRange(Copy(r));
                calls.Add(cur);
            }
            return (rows.ToArray(), calls);
        }
        finally { m.RouteWeightTrace = null; }
    }

    /// <summary>CUDA decode rows (the shape of <see cref="CpuDecodeRouted"/>) replaying the CPU's routes call by call.</summary>
    public float[] CudaDecodeForced(int[] prompt, int[] steps, List<CpuRoutes> calls, ILoraAdapter? adapter = null)
    {
        Cuda.ResetSequenceState();
        int call = 0, start = 0;
        Cuda.ForcedRoute = (slot, pos0, t) => calls[call].Slice(slot, pos0 - start, t);
        try
        {
            using (var _ = ((IModel)Cuda).Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, null, adapter, null, true)) { }
            var rows = new List<float>();
            for (int i = 0; i < steps.Length; i++)
            {
                call = i + 1; start = prompt.Length + i;
                using var r = ((IModel)Cuda).Forward([steps[i]], [prompt.Length + i], -1, null, adapter, null, false);
                rows.AddRange(Copy(r));
            }
            return rows.ToArray();
        }
        finally { Cuda.ForcedRoute = null; }
    }

    // ───────────────────────────── comparisons ─────────────────────────────

    public static float MaxAbs(float[] a) { float m = 0; foreach (float v in a) m = Math.Max(m, Math.Abs(v)); return m; }

    public static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { Assert.True(float.IsFinite(a[i]) && float.IsFinite(b[i]), $"non-finite value at {i}: {a[i]} vs {b[i]}"); m = Math.Max(m, Math.Abs(a[i] - b[i])); }
        return m;
    }

    public static float[] Sub(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        var d = new float[a.Length];
        for (int i = 0; i < d.Length; i++) { d[i] = a[i] - b[i]; Assert.True(float.IsFinite(d[i]), $"non-finite at {i}"); }
        return d;
    }

    /// <summary>True when every element agrees within <c>absTol + relTol |ref|</c>.</summary>
    public static bool Close(float[] reference, float[] actual, float absTol, float relTol, out float worst, out int at)
    {
        Assert.Equal(reference.Length, actual.Length);
        worst = 0; at = -1;
        bool ok = true;
        for (int i = 0; i < reference.Length; i++)
        {
            if (!float.IsFinite(actual[i])) { worst = float.PositiveInfinity; at = i; return false; }
            float d = Math.Abs(reference[i] - actual[i]), bar = absTol + relTol * Math.Abs(reference[i]);
            if (d > bar) ok = false;
            if (d - bar > worst || at < 0) { worst = d - bar; at = i; }
        }
        return ok;
    }

    public static void AssertClose(float[] reference, float[] actual, float absTol, float relTol, string what)
    {
        bool ok = Close(reference, actual, absTol, relTol, out float worst, out int at);
        Assert.True(ok, $"{what}: element {at} reference {reference[Math.Max(at, 0)]:F6} cuda {actual[Math.Max(at, 0)]:F6} exceeds absTol {absTol} + relTol {relTol} * |ref| by {worst:E3}");
    }

    /// <summary>Bit-for-bit equality of two logit arrays (a failure names the first differing element).</summary>
    public static void AssertBitIdentical(float[] a, float[] b, string what)
    {
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(a[i]) == BitConverter.SingleToInt32Bits(b[i]), $"{what}: element {i} differs bitwise ({a[i]:R} vs {b[i]:R})");
    }
}
