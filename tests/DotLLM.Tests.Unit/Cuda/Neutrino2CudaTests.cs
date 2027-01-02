using System.Diagnostics;
using DotLLM.Core.Configuration;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;
using DotLLM.Models.Neutrino2;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Tests.Unit.Models.Neutrino2;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Neutrino-2 on the CUDA Inkling 2 host (#2510): full-model parity against the CPU reference (<see cref="Inkling2TransformerModel.LoadNeutrino2"/>) with the kernels' own mutants,
/// chunked-vs-single-token consistency, and the same Fermion-runtime KL / greedy gates as the CPU and Vulkan paths. Every test skips without <c>DOTLLM_GPU_TESTS=1</c>, a CUDA device,
/// the two containers or the oracle files (CI never downloads them). HEAVY: hold the GPU lock and use the exact class filter.
/// </summary>
/// <remarks>
/// The CPU reference forward is slow, so its logits are cached under <c>~/.dotllm/test-cache/neutrino2-cpu-ref/</c> keyed by the token ids and the containers' sizes
/// (<c>DOTLLM_N2_MAKE_CPU_REF=1</c> runs <see cref="CpuReferenceCache_Generate"/>, which needs no GPU).
/// </remarks>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class Neutrino2CudaTests
{
    /// <summary>Mean KL vs the CPU reference over the parity tokens: the bound the Vulkan F16-activation arm uses (<c>Neutrino2VulkanTests.GroupParity_MatchesCpuReference</c>, "All").</summary>
    private const double CpuParityBound = 8e-3;

    /// <summary>
    /// The tighter bound this host is held to, from the RTX 3060 measurement (1.24e-4, bit-reproducible run to run; the Vulkan F16 arm measures 1.2e-4 on its own hardware): the F16-activation noise
    /// floor with 1.6x headroom. It exists because the Vulkan bound cannot see a dropped EoRA correction (3.4e-4 on these tokens, a surviving mutant at 8e-3); every mutant must fail THIS bound.
    /// </summary>
    private const double MeasuredParityBound = 2e-4;

    private readonly ITestOutputHelper _out;
    public Neutrino2CudaTests(ITestOutputHelper output) => _out = output;

    private static (string Mac, string Srv) Containers()
    {
        var m = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_MAC", "FermionResearch", "Neutrino-2", "neutrino-2-mac.weights");
        var s = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_SERVER", "FermionResearch", "Neutrino-2", "neutrino-2-server.weights");
        Skip.IfNot(m.Found && s.Found, "Neutrino-2 containers not found");
        return (m.Path!, s.Path!);
    }

    private static (string Mac, string Srv) RequireRunnable()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1; set it only while holding the GPU lock (see AGENTS.md)");
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
        var c = Containers();
        Skip.IfNot(File.Exists(Path.Combine(Neutrino2CudaKernelTests.PtxDir(), CudaNeutrino2Kernels.PtxName)), "neutrino2.ptx not found");
        return c;
    }

    private sealed class Loaded : IDisposable
    {
        public required CudaInkling2TransformerModel Model; public required int Vocab;
        public void Dispose() => Model.Dispose();   // the model owns the containers
    }

    private Loaded Load(int maxChunk = 32)
    {
        var (mp, sp) = RequireRunnable();
        var mac = Neutrino2Weights.Open(mp);
        Neutrino2Weights? srv = null;
        try
        {
            srv = Neutrino2Weights.Open(sp);
            var cfg = Neutrino2ConfigExtractor.Extract(mac.Header.RootElement, "", null);
            var sw = Stopwatch.StartNew();
            var model = CudaInkling2TransformerModel.LoadNeutrino2(mac, srv, cfg, 0, Neutrino2CudaKernelTests.PtxDir(), new CudaInkling2Options(MaxChunk: maxChunk));
            CudaDriverApi.cuMemGetInfo_v2(out nuint free, out nuint total).ThrowOnError();
            long plan = model.Neutrino2Plan.Sum(p => p.Bytes);
            _out.WriteLine($"load {sw.Elapsed.TotalSeconds:F1} s; plan {plan / 1048576.0:F0} MiB; device free after load {(long)free / 1048576.0:F0} of {(long)total / 1048576.0:F0} MiB");
            var up = model.Neutrino2Upload;
            _out.WriteLine($"load route: {up.Bytes / 1048576.0:F0} MiB in {up.Calls} cuMemcpyHtoD copies from pageable mmap pages; {up.CopySeconds:F2} s in the copies ({up.Bytes / 1048576.0 / Math.Max(1e-9, up.CopySeconds):F0} MiB/s), {up.AllocSeconds:F2} s in cuMemAlloc, {sw.Elapsed.TotalSeconds:F1} s total");
            foreach (var (c, b) in model.Neutrino2Plan) _out.WriteLine($"  {b / 1048576.0,8:F1} MiB  {c}");
            return new Loaded { Model = model, Vocab = cfg.VocabSize };
        }
        catch { srv?.Dispose(); mac.Dispose(); throw; }
    }

    private static int[] ParityIds(int n)
    {
        string passage = Path.Combine(Neutrino2Oracle.Dir, "fermion-greedy.json");
        Skip.IfNot(File.Exists(passage), "oracle ids missing (fermion-greedy.json)");
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(passage));
        var first = doc.RootElement.EnumerateObject().First().Value;
        return first.GetProperty("prompt_ids").EnumerateArray().Concat(first.GetProperty("gen_ids").EnumerateArray()).Select(e => e.GetInt32()).Take(n).ToArray();
    }

    private static string CpuRefPath(int[] ids, string mac, string srv)
    {
        ulong h = 14695981039346656037UL;
        void Mix(long v) { for (int i = 0; i < 8; i++) { h ^= (byte)(v >> (8 * i)); h *= 1099511628211UL; } }
        foreach (int id in ids) Mix(id);
        Mix(new FileInfo(mac).Length); Mix(new FileInfo(srv).Length);
        string dir = Environment.GetEnvironmentVariable("DOTLLM_N2_CPU_REF_DIR")
            ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "neutrino2-cpu-ref");
        return Path.Combine(dir, $"cpu-logits-{ids.Length}-{h:x16}.f32");
    }

    /// <summary>All-row logits of the CPU reference on <paramref name="ids"/>, from the cache or computed (and cached).</summary>
    private float[] CpuReference(int[] ids, string macPath, string srvPath, int vocab)
    {
        string path = CpuRefPath(ids, macPath, srvPath);
        var got = new float[ids.Length * vocab];
        if (File.Exists(path) && new FileInfo(path).Length == (long)got.Length * 4)
        {
            using var fs = File.OpenRead(path);
            fs.ReadExactly(System.Runtime.InteropServices.MemoryMarshal.AsBytes(got.AsSpan()));
            _out.WriteLine($"CPU reference: cached {path}");
            return got;
        }
        var sw = Stopwatch.StartNew();
        var mac = Neutrino2Weights.Open(macPath);
        var srv = Neutrino2Weights.Open(srvPath);
        var cfg = Neutrino2ConfigExtractor.Extract(mac.Header.RootElement, "", null);
        using (var cpu = Inkling2TransformerModel.LoadNeutrino2(mac, srv, cfg, ThreadingConfig.Auto, Inkling2Options.FromEnvironment()))
        using (var t = cpu.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1))
            new ReadOnlySpan<float>((void*)t.DataPointer, got.Length).CopyTo(got);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllBytes(path + ".tmp", System.Runtime.InteropServices.MemoryMarshal.AsBytes(got.AsSpan()).ToArray());
        File.Move(path + ".tmp", path, overwrite: true);
        _out.WriteLine($"CPU reference: computed in {sw.Elapsed.TotalSeconds:F0} s, cached {path}");
        return got;
    }

    /// <summary>Writes the CPU reference cache of the parity ids (no GPU): run once with <c>DOTLLM_N2_MAKE_CPU_REF=1</c>, then copy the file to the CUDA runner.</summary>
    [SkippableFact]
    public void CpuReferenceCache_Generate()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_N2_MAKE_CPU_REF") == "1", "set DOTLLM_N2_MAKE_CPU_REF=1 to compute the CPU reference logits (slow, CPU only)");
        var (mp, sp) = Containers();
        int[] ids = ParityIds(32);
        using var mac = Neutrino2Weights.Open(mp);
        int vocab = Neutrino2ConfigExtractor.Extract(mac.Header.RootElement, "", null).VocabSize;
        float[] l = CpuReference(ids, mp, sp, vocab);
        Assert.True(float.IsFinite(System.Numerics.Tensors.TensorPrimitives.SumOfMagnitudes<float>(l)));
    }

    private static double Kl(ReadOnlySpan<float> p, ReadOnlySpan<float> q)
    {
        double mp = double.MinValue, mq = double.MinValue;
        for (int i = 0; i < p.Length; i++) { mp = Math.Max(mp, p[i]); mq = Math.Max(mq, q[i]); }
        double sp = 0, sq = 0;
        for (int i = 0; i < p.Length; i++) { sp += Math.Exp(p[i] - mp); sq += Math.Exp(q[i] - mq); }
        double lp = mp + Math.Log(sp), lq = mq + Math.Log(sq), kl = 0;
        for (int i = 0; i < p.Length; i++) { double pp = Math.Exp(p[i] - lp); if (pp > 1e-12) kl += pp * ((p[i] - lp) - (q[i] - lq)); }
        return kl;
    }

    private static (double Mean, double Max, int Top1) Compare(float[] want, float[] got, int rows, int V)
    {
        double sum = 0, worst = 0; int top = 0;
        for (int t = 0; t < rows; t++)
        {
            var p = want.AsSpan(t * V, V); var q = got.AsSpan(t * V, V);
            double kl = Kl(p, q); sum += kl; worst = Math.Max(worst, kl);
            if (System.Numerics.Tensors.TensorPrimitives.IndexOfMax<float>(p) == System.Numerics.Tensors.TensorPrimitives.IndexOfMax<float>(q)) top++;
        }
        return (sum / rows, worst, top);
    }

    private static float[] Rows(ITensor t, int rows, int vocab)
    {
        Assert.Equal(rows, t.Shape[0]);
        var a = new float[rows * vocab];
        new ReadOnlySpan<float>((void*)t.DataPointer, a.Length).CopyTo(a);
        return a;
    }

    /// <summary>
    /// The whole model against the CPU reference on 32 oracle tokens (one prefill chunk), within the Vulkan F16-activation bound and the tighter measured one; then every kernel mutant on the
    /// same loaded model, each of which must FAIL the measured bound (the production assertion, unmodified, rejects the defect). A mutant that survives fails the test.
    /// </summary>
    [SkippableFact]
    public void Parity_MatchesCpuReference_AndEveryKernelMutantFails()
    {
        var (mp, sp) = RequireRunnable();
        int[] ids = ParityIds(32);
        int[] pos = Enumerable.Range(0, ids.Length).ToArray();
        using var m = Load();
        int V = m.Vocab;
        float[] cpu = CpuReference(ids, mp, sp, V);
        float[] Run() { using var t = m.Model.Forward(ids, pos, -1); return Rows(t, ids.Length, V); }

        var real = Compare(cpu, Run(), ids.Length, V);
        _out.WriteLine($"CUDA vs CPU [None]: mean KL {real.Mean:E3}, max {real.Max:E3}, top-1 {real.Top1}/{ids.Length}");
        Assert.True(real.Mean < CpuParityBound, $"mean KL vs CPU {real.Mean:E3} >= {CpuParityBound}");
        Assert.True(real.Mean < MeasuredParityBound, $"mean KL vs CPU {real.Mean:E3} >= the measured bound {MeasuredParityBound}");

        var survivors = new List<string>();
        foreach (var mutant in new[] { N2KernelMutant.TrellisRotationPlusOne, N2KernelMutant.TrellisSignBitDropped, N2KernelMutant.TrellisWindowShifted, N2KernelMutant.TrellisAlphaNextRow,
                                       N2KernelMutant.NfLevelsSwapped, N2KernelMutant.EoraDropped, N2KernelMutant.R51SignsDropped, N2KernelMutant.R51QTransposed,
                                       N2KernelMutant.Q8G64WrongScaleIndex, N2KernelMutant.HeadPermutationDropped })
        {
            m.Model.Neutrino2Mutant = mutant;
            (double Mean, double Max, int Top1) r;
            try { r = Compare(cpu, Run(), ids.Length, V); }
            catch (InvalidOperationException ex) when (ex.Message.Contains("non-finite")) { r = (double.PositiveInfinity, double.PositiveInfinity, 0); }   // the host's finite guard is also a rejection
            finally { m.Model.Neutrino2Mutant = N2KernelMutant.None; }
            _out.WriteLine($"CUDA vs CPU [{mutant}]: mean KL {r.Mean:E3}, max {r.Max:E3}, top-1 {r.Top1}/{ids.Length}");
            if (r.Mean < MeasuredParityBound) survivors.Add($"{mutant} ({r.Mean:E3})");
            else if (r.Mean < CpuParityBound) _out.WriteLine($"  note: {mutant} fails only the measured bound {MeasuredParityBound} (it is inside the Vulkan bound {CpuParityBound})");
        }
        // the real kernels again after the mutants: the switch is clean and the forward is deterministic
        var again = Compare(cpu, Run(), ids.Length, V);
        Assert.True(Math.Abs(again.Mean - real.Mean) < 1e-9, $"the forward is not reproducible after the mutant arms ({real.Mean:E6} vs {again.Mean:E6})");
        Assert.True(survivors.Count == 0, "MUTANT(S) SURVIVED the CPU parity bound: " + string.Join(", ", survivors));
    }

    /// <summary>
    /// Decode consistency: the last-row logits after one 32-token prefill chunk against the same sequence fed as 20 + 5 + 1 x 7 tokens (the NC = 8 tiles, the single-row tiles and the
    /// KV / conv state carried across calls). The two differ only by F16 rounding order; a state or tile defect moves them by orders of magnitude.
    /// </summary>
    [SkippableFact]
    public void ChunkedPrefill_MatchesTokenByTokenDecode()
    {
        RequireRunnable();
        int[] ids = ParityIds(32);
        using var m = Load();
        int V = m.Vocab;
        float[] whole;
        using (var t = m.Model.Forward(ids, Enumerable.Range(0, 32).ToArray(), -1)) whole = Rows(t, 32, V);
        var parts = new float[32 * V];
        int at = 0;
        foreach (int len in new[] { 20, 5, 1, 1, 1, 1, 1, 1, 1 })
        {
            using var t = m.Model.Forward(ids.AsSpan(at, len), Enumerable.Range(at, len).ToArray(), -1);
            Rows(t, len, V).CopyTo(parts, at * V);
            at += len;
        }
        Assert.Equal(32, at);
        var r = Compare(whole, parts, 32, V);
        _out.WriteLine($"one chunk vs 20+5+7x1: mean KL {r.Mean:E3}, max {r.Max:E3}, top-1 {r.Top1}/32");
        Assert.True(r.Mean < 1e-3, $"chunked and token-by-token forwards differ: mean KL {r.Mean:E3}");
        // #2542: measured bit-identical on the RTX 3060 (and it is the identity oracle of the decode graph and the fused launches), so hold it to exactly that
        float worst = 0; for (int i = 0; i < whole.Length; i++) worst = Math.Max(worst, Math.Abs(whole[i] - parts[i]));
        _out.WriteLine($"one chunk vs 20+5+7x1: max |delta logit| {worst:E3}");
        Assert.Equal(0f, worst);
        // negative control: the same comparison with the single-token calls shifted by one token must be far outside the bound
        var shifted = new float[32 * V];
        Array.Copy(parts, 0, shifted, V, 31 * V);
        Array.Copy(parts, 0, shifted, 0, V);
        var bad = Compare(whole, shifted, 32, V);
        Assert.True(bad.Mean > 100 * 1e-3, $"the comparison cannot see a one-token shift (mean KL {bad.Mean:E3})");
    }

    /// <summary>
    /// #2542: every decode fast path (the CUDA graph, the batched loop-controller launches, both) is bit-identical to the plain per-kernel launches on the real model (max |delta logit| = 0 over 24
    /// single-row steps, each of which runs the looped core), and each deliberately wrong fast path (stale graph position; each batched controller kernel reading controller 0's operands) moves the logits.
    /// </summary>
    [SkippableFact]
    public void DecodeFastPaths_AreBitIdenticalToPlainLaunches_AndEveryMutantFails()
    {
        RequireRunnable();
        int[] ids = ParityIds(48);
        using var m = Load();
        int V = m.Vocab;
        var model = m.Model;
        bool graph0 = model.UseDecodeGraph, fuse0 = model.FuseDecode;   // restored below: the loader's defaults are what the wiring test pins, not this test's business
        float[] Run(bool graph, bool fuse, CudaInkling2Mutant mutant)
        {
            model.UseDecodeGraph = graph; model.FuseDecode = fuse; model.Mutant = mutant;
            model.ResetSequenceState();
            using (var _ = model.Forward(ids.AsSpan(0, 24), Enumerable.Range(0, 24).ToArray(), -1, null, true)) { }
            var rows = new float[24 * V];
            for (int i = 0; i < 24; i++)
            {
                using var t = model.Forward(ids.AsSpan(24 + i, 1), [24 + i], -1);
                Rows(t, 1, V).CopyTo(rows, i * V);
            }
            return rows;
        }
        static float Worst(float[] a, float[] b) { float w = 0; for (int i = 0; i < a.Length; i++) w = Math.Max(w, Math.Abs(a[i] - b[i])); return w; }
        try
        {
            float[] plain = Run(false, false, CudaInkling2Mutant.None);
            foreach (var (graph, fuse) in new[] { (false, true), (true, false), (true, true) })
            {
                int c0 = model.GraphCaptures, r0 = model.GraphReplays;
                float[] got = Run(graph, fuse, CudaInkling2Mutant.None);
                _out.WriteLine($"graph {graph}, fuse {fuse} vs plain: max |delta logit| {Worst(plain, got):E3}; captures {model.GraphCaptures - c0}, replays {model.GraphReplays - r0}");
                Assert.Equal(0f, Worst(plain, got));
                if (graph) { Assert.Equal(1, model.GraphCaptures - c0); Assert.Equal(23, model.GraphReplays - r0); }
            }
            foreach (var (mutant, graph, fuse) in new[] { (CudaInkling2Mutant.GraphStalePos, true, false), (CudaInkling2Mutant.CtrlInBatchReadsFirst, false, true),
                                                           (CudaInkling2Mutant.CtrlGemmBatchReadsFirst, false, true), (CudaInkling2Mutant.CtrlOutBatchReadsFirst, false, true) })
            {
                float d = Worst(plain, Run(graph, fuse, mutant));
                _out.WriteLine($"mutant {mutant}: max |delta logit| {d:E3}");
                Assert.True(d > 1e-2f, $"mutant {mutant} is invisible (max |delta| {d:E3})");
            }
        }
        finally { model.Mutant = CudaInkling2Mutant.None; model.UseDecodeGraph = graph0; model.FuseDecode = fuse0; }
    }

    /// <summary>
    /// #2542 review: the decode switches come from <see cref="CudaInkling2TransformerModel.ReadDecodeSwitches"/> (the loader's only source): both ON with no <c>DOTLLM_N2_CUDA_*</c> variable set, and each turned OFF
    /// by <c>=0</c> alone (any other value leaves it on). Needs no GPU.
    /// </summary>
    [Fact]
    public void DecodeSwitches_AreOnByDefault_AndEachTurnsOffWithZero()
    {
        string? f0 = Environment.GetEnvironmentVariable("DOTLLM_N2_CUDA_FUSE"), g0 = Environment.GetEnvironmentVariable("DOTLLM_N2_CUDA_GRAPH");
        try
        {
            void Set(string? fuse, string? graph) { Environment.SetEnvironmentVariable("DOTLLM_N2_CUDA_FUSE", fuse); Environment.SetEnvironmentVariable("DOTLLM_N2_CUDA_GRAPH", graph); }
            Set(null, null);
            Assert.Equal((true, true), CudaInkling2TransformerModel.ReadDecodeSwitches());
            Set("0", null);
            Assert.Equal((false, true), CudaInkling2TransformerModel.ReadDecodeSwitches());
            Set(null, "0");
            Assert.Equal((true, false), CudaInkling2TransformerModel.ReadDecodeSwitches());
            Set("0", "0");
            Assert.Equal((false, false), CudaInkling2TransformerModel.ReadDecodeSwitches());
            Set("1", "1");
            Assert.Equal((true, true), CudaInkling2TransformerModel.ReadDecodeSwitches());
        }
        finally { Environment.SetEnvironmentVariable("DOTLLM_N2_CUDA_FUSE", f0); Environment.SetEnvironmentVariable("DOTLLM_N2_CUDA_GRAPH", g0); }
    }

    /// <summary>#2542: the single-row trellis kernels are ON by default and <c>DOTLLM_N2_CUDA_TRELLIS_R1=0</c> alone turns them off (any other value leaves them on). Needs no GPU.</summary>
    [Fact]
    public void SingleRowTrellisSwitch_IsOnByDefault_AndTurnsOffWithZero()
    {
        string? v0 = Environment.GetEnvironmentVariable("DOTLLM_N2_CUDA_TRELLIS_R1");
        try
        {
            Environment.SetEnvironmentVariable("DOTLLM_N2_CUDA_TRELLIS_R1", null);
            Assert.True(CudaNeutrino2Kernels.SingleRowDefault);
            Environment.SetEnvironmentVariable("DOTLLM_N2_CUDA_TRELLIS_R1", "1");
            Assert.True(CudaNeutrino2Kernels.SingleRowDefault);
            Environment.SetEnvironmentVariable("DOTLLM_N2_CUDA_TRELLIS_R1", "0");
            Assert.False(CudaNeutrino2Kernels.SingleRowDefault);
        }
        finally { Environment.SetEnvironmentVariable("DOTLLM_N2_CUDA_TRELLIS_R1", v0); }
    }

    /// <summary>#2542 review: a model LOADED with no <c>DOTLLM_N2_CUDA_*</c> switch set has the decode graph and the batched launches on (the default the speed claim rests on). Skips when a switch is set in the environment.</summary>
    [SkippableFact]
    public void LoadedModel_HasDecodeGraphAndFusionOnByDefault()
    {
        RequireRunnable();
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_N2_CUDA_GRAPH") is not null || Environment.GetEnvironmentVariable("DOTLLM_N2_CUDA_FUSE") is not null, "a DOTLLM_N2_CUDA_* switch is set: the default cannot be observed");
        using var m = Load();
        _out.WriteLine($"loaded defaults: UseDecodeGraph {m.Model.UseDecodeGraph}, FuseDecode {m.Model.FuseDecode}");
        Assert.True(m.Model.UseDecodeGraph);
        Assert.True(m.Model.FuseDecode);
    }

    /// <summary>
    /// #2542: the single-row trellis kernels (persistent blocks, state table in shared memory) are bit-identical to the general trellis kernels on the real model: max |delta logit| = 0 over 24 single-row steps
    /// (each of which runs every layer's routed experts), with plain launches and under the CUDA graph, and switching the kernels mid-stream re-records the graph (a graph that baked the old choice in would
    /// replay it: two captures, at the two switches). The launch counter proves the single-row kernels ran (a general-against-general comparison would pass trivially).
    /// </summary>
    [SkippableFact]
    public void SingleRowTrellis_IsBitIdenticalToTheGeneralKernels_OnTheRealModel_EagerAndUnderTheGraph()
    {
        RequireRunnable();
        int[] ids = ParityIds(48);
        using var m = Load();
        int V = m.Vocab;
        var model = m.Model;
        Skip.IfNot(model.SingleRowTrellisAvailable, "the device or the PTX cannot run the single-row trellis kernels");
        bool graph0 = model.UseDecodeGraph, fuse0 = model.FuseDecode, r10 = model.SingleRowTrellis;
        float[] Run(bool graph, bool r1, bool toggle = false)
        {
            model.UseDecodeGraph = graph; model.SingleRowTrellis = r1;
            model.ResetSequenceState();
            using (var _ = model.Forward(ids.AsSpan(0, 24), Enumerable.Range(0, 24).ToArray(), -1, null, true)) { }
            var rows = new float[24 * V];
            for (int i = 0; i < 24; i++)
            {
                if (toggle && (i == 8 || i == 16)) model.SingleRowTrellis = !model.SingleRowTrellis;
                using var t = model.Forward(ids.AsSpan(24 + i, 1), [24 + i], -1);
                Rows(t, 1, V).CopyTo(rows, i * V);
            }
            return rows;
        }
        static float Worst(float[] a, float[] b) { float w = 0; for (int i = 0; i < a.Length; i++) w = Math.Max(w, Math.Abs(a[i] - b[i])); return w; }
        try
        {
            long l0 = model.SingleRowTrellisLaunches;
            float[] general = Run(false, false);
            Assert.Equal(l0, model.SingleRowTrellisLaunches);   // the general run issued no single-row launch
            foreach (bool graph in new[] { false, true })
            {
                long b = model.SingleRowTrellisLaunches; int c0 = model.GraphCaptures, r0 = model.GraphReplays;
                float[] got = Run(graph, true);
                long issued = model.SingleRowTrellisLaunches - b;
                _out.WriteLine($"single-row trellis, graph {graph}, vs general kernels: max |delta logit| {Worst(general, got):E3}; single-row launches issued {issued}; captures {model.GraphCaptures - c0}, replays {model.GraphReplays - r0}");
                Assert.True(issued > 0, "the single-row kernels never ran");
                Assert.Equal(0f, Worst(general, got));
                if (graph) { Assert.Equal(1, model.GraphCaptures - c0); Assert.Equal(23, model.GraphReplays - r0); }
            }
            int cc = model.GraphCaptures, rr = model.GraphReplays;
            float[] toggled = Run(true, true, toggle: true);   // on (the graph of the previous run is still valid: no capture), off at step 8 (capture), on at step 16 (capture)
            _out.WriteLine($"single-row trellis toggled mid-stream under the graph: max |delta logit| {Worst(general, toggled):E3}; captures {model.GraphCaptures - cc}, replays {model.GraphReplays - rr}");
            Assert.Equal(0f, Worst(general, toggled));
            Assert.Equal(2, model.GraphCaptures - cc);
            Assert.Equal(22, model.GraphReplays - rr);
        }
        finally { model.UseDecodeGraph = graph0; model.FuseDecode = fuse0; model.SingleRowTrellis = r10; }
    }

    /// <summary>
    /// #2542 review: on the real model the decode graph stays bit-identical to the plain launches across a <c>FuseDecode</c> toggle mid-stream (off, then back on: the signature changes each time, so two more
    /// captures) and a position reset to 0 (a new sequence: the position word is refreshed, the same graph is replayed). The logits-address trigger is covered by the synthetic fixture
    /// (<c>CudaInkling2ModelTests</c>): forcing a logits re-allocation here would need a wider step than the test's chunk, which the synthetic test does cheaply.
    /// </summary>
    [SkippableFact]
    public void DecodeGraph_StaysBitIdentical_AcrossFuseToggleAndPositionReset_OnTheRealModel()
    {
        RequireRunnable();
        int[] ids = ParityIds(48);
        using var m = Load();
        int V = m.Vocab;
        var model = m.Model;
        bool graph0 = model.UseDecodeGraph, fuse0 = model.FuseDecode;
        const int Steps = 20;
        float[] Run(bool graph)
        {
            model.UseDecodeGraph = graph; model.FuseDecode = false;
            model.ResetSequenceState();
            using (var _ = model.Forward(ids.AsSpan(0, 24), Enumerable.Range(0, 24).ToArray(), -1, null, true)) { }
            int pos = 24;
            var rows = new float[Steps * V];
            for (int i = 0; i < Steps; i++)
            {
                if (i == 4) model.FuseDecode = true;
                if (i == 8) model.FuseDecode = false;
                if (i == 12)
                {
                    model.ResetSequenceState();
                    using (var _ = model.Forward(ids.AsSpan(0, 24), Enumerable.Range(0, 24).ToArray(), -1, null, true)) { }
                    pos = 24;
                }
                using var t = model.Forward(ids.AsSpan(24 + i, 1), [pos], -1);
                Rows(t, 1, V).CopyTo(rows, i * V);
                pos++;
            }
            return rows;
        }
        try
        {
            int c0 = model.GraphCaptures, r0 = model.GraphReplays;
            float[] graph = Run(true);
            int captures = model.GraphCaptures - c0, replays = model.GraphReplays - r0;
            float[] plain = Run(false);
            float worst = 0; for (int i = 0; i < plain.Length; i++) worst = Math.Max(worst, Math.Abs(plain[i] - graph[i]));
            _out.WriteLine($"graph with fuse toggles + position reset vs plain: max |delta logit| {worst:E3}; captures {captures}, replays {replays}");
            Assert.Equal(0f, worst);
            Assert.Equal(3, captures);                   // first step, fuse on, fuse off again; the position reset re-records nothing
            Assert.Equal(Steps - 3, replays);
        }
        finally { model.UseDecodeGraph = graph0; model.FuseDecode = fuse0; }
    }

    /// <summary>
    /// Report-only bench (<c>DOTLLM_N2_BENCH=1</c>): pp512 (one 512-token forward, last-row logits) and tg128 (128 single-token forwards after a 64-token prefill) on CUDA and on the Vulkan
    /// host on the same card, same process, ABBA (<c>DOTLLM_N2_BENCH_ARMS</c> overrides the order, e.g. <c>cuda</c>), each arm loaded fresh, one warm-up discarded, 3 repetitions.
    /// The protocol of <c>Neutrino2VulkanTests.Bench_Pp512Tg128_AgainstNvfp4Reference</c>.
    /// </summary>
    [SkippableFact]
    public void Bench_Pp512Tg128_CudaAgainstVulkan()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_N2_BENCH") == "1", "set DOTLLM_N2_BENCH=1 (report-only bench)");
        var (mp, sp) = RequireRunnable();
        string[] order = (Environment.GetEnvironmentVariable("DOTLLM_N2_BENCH_ARMS") ?? "cuda,vulkan,vulkan,cuda").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        int[] ids = Enumerable.Range(0, 512).Select(i => 100 + (i * 37) % 5000).ToArray();
        int[] pos512 = Enumerable.Range(0, 512).ToArray(), pos64 = Enumerable.Range(0, 64).ToArray();
        foreach (string arm in order)
        {
            DotLLM.Core.Models.IModel model; Action reset; IDisposable owner; string note;
            if (arm == "cuda")
            {
                var l = Load(maxChunk: int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_N2_BENCH_CHUNK"), out int ch) ? ch : 128);
                model = l.Model; reset = l.Model.ResetSequenceState; owner = l; note = "";
            }
            else
            {
                Skip.IfNot(DotLLM.Vulkan.VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
                var mac = Neutrino2Weights.Open(mp); var srv = Neutrino2Weights.Open(sp);
                var cfg = Neutrino2ConfigExtractor.Extract(mac.Header.RootElement, "", null);
                var dev = DotLLM.Vulkan.VulkanDevice.Create();
                var vk = DotLLM.Vulkan.VulkanInkling2TransformerModel.BuildNeutrino2FromContainers(dev, cfg, DotLLM.Tests.Unit.Vulkan.Inkling2VulkanTests.SpvDir(), new DotLLM.Vulkan.Inkling2VulkanOptions(), mac, srv);
                model = vk; reset = vk.ResetSequenceState; note = $" ({dev.DeviceName})";
                owner = new Disposer(() => { vk.Dispose(); dev.Dispose(); srv.Dispose(); mac.Dispose(); });
            }
            using (owner)
            {
                double Pp()
                {
                    reset();
                    var sw = Stopwatch.StartNew();
                    using var t = model.Forward(ids, pos512, -1, null, true);
                    return 512 / sw.Elapsed.TotalSeconds;
                }
                double Tg()
                {
                    reset();
                    using (model.Forward(ids.AsSpan(0, 64), pos64, -1, null, true)) { }
                    (model as CudaInkling2TransformerModel)?.StageProfileReport();   // the 64-token prefill is not decode: drop its profile
                    var sw = Stopwatch.StartNew();
                    for (int i = 0; i < 128; i++) { using var t = model.Forward(new[] { 1234 + i }, new[] { 64 + i }, -1, null, true); }
                    return 128 / sw.Elapsed.TotalSeconds;
                }
                Pp(); Tg();   // warm-up
                (model as CudaInkling2TransformerModel)?.StageProfileReport();   // discard the warm-up's profile
                var pp = new[] { Pp(), Pp(), Pp() };
                if (model is CudaInkling2TransformerModel c1 && c1.StageProfileReport() is { Length: > 0 } rp) _out.WriteLine("PROFILE pp512 x3 (stage-synchronised, slower than unprofiled): " + rp);
                var tg = new[] { Tg(), Tg(), Tg() };
                if (model is CudaInkling2TransformerModel c2 && c2.StageProfileReport() is { Length: > 0 } rt) _out.WriteLine("PROFILE tg128 x3 (decode forwards only): " + rt);
                _out.WriteLine($"BENCH {arm}{note}: pp512 {string.Join(" / ", pp.Select(x => x.ToString("F1")))} tok/s, tg128 {string.Join(" / ", tg.Select(x => x.ToString("F1")))} tok/s");
            }
        }
    }

    private sealed class Disposer(Action a) : IDisposable { public void Dispose() => a(); }

    /// <summary>The Fermion-runtime KL gate of the CPU and Vulkan paths (<see cref="Neutrino2FermionGateTests.KlGate"/>), on CUDA.</summary>
    [SkippableTheory]
    [InlineData("fermion-passage-c256.kld")]
    [InlineData("fermion-heldout-wiki-c256.kld")]
    public void Kl_AgainstFermionRuntime_IsWithinGate(string oracle)
    {
        RequireRunnable();
        string path = Path.Combine(Neutrino2Oracle.Dir, oracle);
        Skip.IfNot(File.Exists(path), $"oracle {path} not found");
        var sw = Neutrino2Oracle.DiagnosticSwitchesSet();
        Skip.If(sw.Length > 0, $"gate refused: diagnostic switch(es) set ({string.Join(", ", sw)})");
        using var m = Load();
        int maxChunks = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_N2_CHUNKS"), out int mc) ? mc : int.MaxValue;
        var k = Neutrino2Oracle.ScoreKl(m.Model, m.Model.ResetSequenceState, m.Vocab, path, [], maxChunks);
        _out.WriteLine(Neutrino2Oracle.Format(path, k));
        Assert.True(k.N >= 200 || maxChunks != int.MaxValue, $"only {k.N} scored positions");
        Assert.True(k.Mean <= Neutrino2FermionGateTests.KlGate, $"mean KL {k.Mean:F5} > {Neutrino2FermionGateTests.KlGate} on {oracle}");
    }

    /// <summary>Teacher-forced greedy agreement with the Fermion runtime wherever its own top-1 margin is at least 1.</summary>
    [SkippableFact]
    public void Greedy_AgainstFermionRuntime_AgreesWhereConfident()
    {
        RequireRunnable();
        string path = Path.Combine(Neutrino2Oracle.Dir, "fermion-greedy.json");
        Skip.IfNot(File.Exists(path), $"oracle {path} not found");
        var sw = Neutrino2Oracle.DiagnosticSwitchesSet();
        Skip.If(sw.Length > 0, $"gate refused: diagnostic switch(es) set ({string.Join(", ", sw)})");
        using var m = Load();
        var g = Neutrino2Oracle.ScoreGreedy(m.Model, m.Model.ResetSequenceState, m.Vocab, path);
        foreach (var l in g.Lines) _out.WriteLine(l);
        Assert.True(g.NConf >= 100, $"only {g.NConf} confident positions");
        Assert.Equal(g.NConf, g.AgreeConf);
    }
}
