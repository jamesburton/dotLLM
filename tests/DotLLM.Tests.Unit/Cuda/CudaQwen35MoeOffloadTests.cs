using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Engine.KvCache;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2261: routed experts on the CPU leg for the CUDA Qwen3.5 / 3.6 MoE hybrid host (<c>--cpu-moe</c> / <c>--n-cpu-moe</c> / auto), on the quantized
/// <see cref="Qwen35MoeOffloadGguf"/> fixture (two bank layouts, a block-quantized token table). A CPU-expert layer reads its banks from the mmap'd GGUF with the
/// CPU model's expert kernels; the router, shared expert, attention / GDN and everything else stay on the device. Checked against the CPU oracle and against the same
/// model with every expert resident, with the multi-token GPU streaming leg on and off.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen35MoeOffloadTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-q35-offload-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _d = [];
    public CudaQwen35MoeOffloadTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }

    public void Dispose()
    {
        for (int i = _d.Count - 1; i >= 0; i--) _d[i].Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch { /* best effort */ }
    }

    // Measured on the RTX 3060 (2026-12-05, a66292d80): vs resident 6.4e-2 .. 6.8e-2, vs CPU oracle relL2 5.2e-2 .. 6.5e-2 and KL 6.0e-3 .. 2.5e-2 (the resident model itself is 7.8e-2 from the oracle: a router gain of 16 makes the fixture sensitive to arithmetic), streaming isolation arms 4.1e-2 .. 6.7e-2 (decode rows <= 3.9e-2). Bounds are 1.5x the worst. The discriminating arms are the mutants (effect relL2 0.75 .. 1.05 vs healthy 8.5e-3 .. 1.9e-2) and the bit-identity of the all-GPU split.
    // The streaming arms add the F16 narrowing of the CPU part of a split layer (the product design, CudaMoeExpertStream.AddCpuPart); a router with margins below that rounding flips an expert
    // downstream (router gain 4 scored 0.26-0.30, gain 16 0.04-0.07), so the fixture has decisive margins and the bounds below carry the measured F16 effect.
    private const double VsResidentRelL2 = 1e-1, VsOracleRelL2 = 1e-1, VsOracleKl = 4e-2, StreamRelL2 = 1e-1;

    /// <summary>
    /// Streamed-vs-resident bound. With the expert int8 MMQ on (#2292) the GPU experts add their own q8_1 activation noise on top of the CPU leg's Q8_K noise, so the two
    /// legs disagree by about sqrt(2) more than with the widen path, on this synthetic router-gain-16 fixture. Measured on the RTX 3060, worst prefill relL2 over the isolation
    /// cases: widen (DOTLLM_CUDA_MOE_MMQ=0) 0.0671, MMQ 0.1203 (AllQ4K), 0.1035 (AllKQuant, split mode 2); decode rows are unchanged (about 0.011-0.04). The MMQ bound is 0.16 = 1.33x the
    /// measured worst; the widen bound stays 0.1. Real-model accuracy is gated separately (Qwen4 KL vs llama.cpp 0.0251 against 0.0389).
    /// </summary>
    private static double StreamBound => CudaKernels.DisableMoeMmq ? StreamRelL2 : 1.6e-1;

    private string Fixture(string name = "q35.gguf", Func<byte[]>? build = null)
    {
        string p = Path.Combine(_dir, name);
        if (!File.Exists(p)) File.WriteAllBytes(p, (build ?? (() => Qwen35MoeOffloadGguf.Build()))());
        return p;
    }

    private CudaQwen3MoeHybridTransformerModel LoadCuda(string path, string ptx, MoeOffloadOptions? offload)
    {
        var g = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(g.Metadata);
        CudaQwen3MoeHybridTransformerModel m;
        try { m = CudaQwen3MoeHybridTransformerModel.LoadFromGguf(g, cfg, 0, ptx, offload); }
        catch { g.Dispose(); throw; }
        var w = new CudaWithGguf(m, g);
        _d.Add(w);
        return m;
    }

    private Qwen3MoeHybridTransformerModel LoadCpu(string path, out ModelConfig cfg)
    {
        var (cm, cg, c) = ModelLoader.LoadFromGguf(path);
        _d.Add(cg); _d.Add(cm);
        cfg = c;
        return (Qwen3MoeHybridTransformerModel)cm;
    }

    private static unsafe float[] Row(ITensor t, int row, int v) => new ReadOnlySpan<float>((float*)t.DataPointer + (long)row * v, v).ToArray();

    internal static int[] Ids(int n, int vocab, int seed)
    {
        var r = new Random(seed);
        var ids = new int[n];
        for (int i = 0; i < n; i++) ids[i] = 3 + r.Next(vocab - 3);
        return ids;
    }

    internal static double RelL2(float[] want, float[] got)
    {
        double num = 0, den = 0;
        for (int i = 0; i < want.Length; i++) { double d = got[i] - want[i]; num += d * d; den += (double)want[i] * want[i]; }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    internal static double Kl(float[] p, float[] q)
    {
        double mp = p.Max(), mq = q.Max(), zp = 0, zq = 0;
        for (int i = 0; i < p.Length; i++) { zp += Math.Exp(p[i] - mp); zq += Math.Exp(q[i] - mq); }
        double lzp = Math.Log(zp), lzq = Math.Log(zq), kl = 0;
        for (int i = 0; i < p.Length; i++) { double lp = p[i] - mp - lzp, lq = q[i] - mq - lzq; kl += Math.Exp(lp) * (lp - lq); }
        return kl;
    }

    private List<float[]> RunCuda(CudaQwen3MoeHybridTransformerModel cuda, int[] ids, int decodeSteps, int vocab)
    {
        var kv = cuda.CreateKvCache(cuda.Config.MaxSequenceLength);
        var rows = new List<float[]>();
        int T = ids.Length;
        using (var g = cuda.Forward(ids, Enumerable.Range(0, T).ToArray(), -1, kv)) for (int r = 0; r < T; r++) rows.Add(Row(g, r, vocab));
        for (int s = 0; s < decodeSteps; s++) using (var g = cuda.Forward([(s * 5 + 1) % vocab], [T + s], -1, kv)) rows.Add(Row(g, 0, vocab));
        return rows;
    }

    private List<float[]> RunCpu(Qwen3MoeHybridTransformerModel cpu, ModelConfig cfg, int[] ids, int decodeSteps, ILoraAdapter? adapter = null)
    {
        using var kv = new SimpleKvCache(cpu.AttentionLayerCount, cfg.NumKvHeads, cfg.HeadDim, cfg.MaxSequenceLength);
        var rows = new List<float[]>();
        int T = ids.Length, V = cfg.VocabSize;
        using (var c = cpu.Forward(ids, Enumerable.Range(0, T).ToArray(), -1, kv, adapter)) for (int r = 0; r < T; r++) rows.Add(Row(c, r, V));
        for (int s = 0; s < decodeSteps; s++) using (var c = cpu.Forward([(s * 5 + 1) % V], [T + s], -1, kv, adapter)) rows.Add(Row(c, 0, V));
        return rows;
    }

    public static IEnumerable<object[]> Cases()
    {
        foreach (int cpuLayers in new[] { 2, MoeOffloadOptions.AllLayers })
            foreach (bool stream in new[] { true, false })
                yield return [cpuLayers, stream];
    }

    /// <summary>Prefill then 4 decode steps with the first <paramref name="cpuLayers"/> layers' experts on the CPU: matches the CPU oracle and the all-resident CUDA model.</summary>
    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void CpuExpertLayers_MatchResident_AndCpuOracle(int cpuLayers, bool stream)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        bool saved = CudaTransformerModelStreamSwitch.Get();
        CudaTransformerModelStreamSwitch.Set(stream);
        if (stream)
        {
            // Force both legs: on a fixture this small the cost model keeps every expert on the CPU, which would leave the streaming leg unexercised.
            CudaMoeExpertStream.TestWaveExperts = 2;
            CudaMoeExpertStream.TestSplit = experts => experts / 2;
        }
        try
        {
            string path = Fixture();
            var cpu = LoadCpu(path, out var cfg);
            int V = cfg.VocabSize, T = 37;
            var ids = Ids(T, V, seed: 11);
            var oracle = RunCpu(cpu, cfg, ids, 4);
            var resident = RunCuda(LoadCuda(path, ptx, null), ids, 4, V);
            var leg = LoadCuda(path, ptx, new MoeOffloadOptions { CpuMoeLayers = cpuLayers, CpuThreads = 4 });
            Assert.Equal(cpuLayers, leg.CpuMoeLayers);   // AllLayers stays the sentinel
            var offloaded = RunCuda(leg, ids, 4, V);
            long computed = leg.CpuMoeExpertsComputed, streamed = leg.CpuMoeExpertsStreamed;

            double relRes = 0, relOracle = 0, klOracle = 0;
            for (int r = 0; r < oracle.Count; r++)
            {
                relRes = Math.Max(relRes, RelL2(resident[r], offloaded[r]));
                relOracle = Math.Max(relOracle, RelL2(oracle[r], offloaded[r]));
                klOracle = Math.Max(klOracle, Kl(oracle[r], offloaded[r]));
            }
            double resVsOracle = 0;
            for (int r = 0; r < oracle.Count; r++) resVsOracle = Math.Max(resVsOracle, RelL2(oracle[r], resident[r]));
            _out.WriteLine($"CPU layers {leg.CpuMoeLayers}, stream {stream}: vs resident relL2 {relRes:E3}; vs CPU oracle relL2 {relOracle:E3} KL {klOracle:E3} (resident vs oracle {resVsOracle:E3}); " +
                           $"CPU-leg experts {computed}, streamed {streamed}; {leg.MoeOffloadSummary}");
            Assert.True(computed > 0, "the CPU leg computed no experts: the layers were not offloaded");
            // stream=true must really have streamed experts to the GPU (the forced split sends half of each layer's experts there); stream=false must not.
            if (stream) Assert.True(streamed > 0, "the GPU streaming leg moved no experts with streaming on");
            else Assert.Equal(0, streamed);
            Assert.True(relRes < (stream ? StreamBound : VsResidentRelL2), $"CPU-expert layers diverge from the resident CUDA model: relL2 {relRes:E3}");
            Assert.True(relOracle < VsOracleRelL2 && klOracle < VsOracleKl, $"CPU-expert layers diverge from the CPU oracle: relL2 {relOracle:E3}, KL {klOracle:E3}");
        }
        finally
        {
            CudaTransformerModelStreamSwitch.Set(saved);
            CudaMoeExpertStream.TestWaveExperts = null;
            CudaMoeExpertStream.TestSplit = null;
        }
    }

    /// <summary>
    /// #2292 diagnostic: on the isolation fixtures (router gain 16), how far the resident CUDA model is from the CPU oracle with the expert MMQ on and off
    /// (worst and mean row). The MMQ is a q8-activation approximation like the CPU leg's; it may not land further from the oracle than the widen path.
    /// </summary>
    [SkippableTheory]
    [InlineData(Qwen35MoeOffloadGguf.BankLayout.AllKQuant)]
    [InlineData(Qwen35MoeOffloadGguf.BankLayout.AllQ4K)]
    [InlineData(Qwen35MoeOffloadGguf.BankLayout.AllQ8)]
    public void ExpertMmq_ResidentVsOracle_OnIsolationFixtures(Qwen35MoeOffloadGguf.BankLayout layout)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        string path = Fixture($"iso-{layout}-16.gguf", () => Qwen35MoeOffloadGguf.Build(routerGain: 16f, bankLayout: layout));
        var cpu = LoadCpu(path, out var cfg);
        int V = cfg.VocabSize, T = 37;
        var ids = Ids(T, V, seed: 11);
        var oracle = RunCpu(cpu, cfg, ids, 4);
        bool prior = CudaKernels.DisableMoeMmq;
        try
        {
            (double Worst, double Mean) Arm(bool off)
            {
                CudaKernels.DisableMoeMmq = off;
                var res = RunCuda(LoadCuda(path, ptx, null), ids, 4, V);
                double w = 0, m = 0;
                for (int r = 0; r < oracle.Count; r++) { double e = RelL2(oracle[r], res[r]); w = Math.Max(w, e); m += e; }
                return (w, m / oracle.Count);
            }
            var on = Arm(false); var offArm = Arm(true);
            _out.WriteLine($"{layout}: resident vs CPU oracle, MMQ worst {on.Worst:E3} mean {on.Mean:E3}; widen worst {offArm.Worst:E3} mean {offArm.Mean:E3}");
            Assert.True(on.Mean < 1.5 * offArm.Mean + 1e-3, $"{layout}: MMQ mean {on.Mean:E3} further from the oracle than widen {offArm.Mean:E3}");
        }
        finally { CudaKernels.DisableMoeMmq = prior; }
    }

    /// <summary>Isolation of a streaming divergence: bank layout x CPU layer count, streaming forced on; prefill and decode rows reported apart.</summary>
    [SkippableTheory]
    [InlineData(Qwen35MoeOffloadGguf.BankLayout.AllKQuant, 1, 0)]
    [InlineData(Qwen35MoeOffloadGguf.BankLayout.AllKQuant, 1, 1)]
    [InlineData(Qwen35MoeOffloadGguf.BankLayout.AllKQuant, 1, 2)]
    [InlineData(Qwen35MoeOffloadGguf.BankLayout.AllQ4K, 1, 0)]
    [InlineData(Qwen35MoeOffloadGguf.BankLayout.AllQ8, 1, 0)]
    [InlineData(Qwen35MoeOffloadGguf.BankLayout.AllKQuant, int.MaxValue, 0)]
    [InlineData(Qwen35MoeOffloadGguf.BankLayout.Mixed, int.MaxValue, 0)]
    public void Streaming_Isolation_ByLayoutAndLayerCount(Qwen35MoeOffloadGguf.BankLayout layout, int cpuLayers, int splitMode, double gain = 16)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        bool saved = CudaTransformerModelStreamSwitch.Get();
        CudaTransformerModelStreamSwitch.Set(true);
        CudaMoeExpertStream.TestWaveExperts = 2;
        // splitMode 0: half the experts on the GPU, 1: all of them (no CPU part), 2: one (nearly all on the CPU part).
        CudaMoeExpertStream.TestSplit = experts => splitMode == 1 ? experts : splitMode == 2 ? 1 : experts / 2;
        try
        {
            string path = Fixture($"iso-{layout}-{gain}.gguf", () => Qwen35MoeOffloadGguf.Build(routerGain: (float)gain, bankLayout: layout));
            var cpu = LoadCpu(path, out var cfg);
            int V = cfg.VocabSize, T = 37;
            var ids = Ids(T, V, seed: 11);
            var resident = RunCuda(LoadCuda(path, ptx, null), ids, 4, V);
            var leg = LoadCuda(path, ptx, new MoeOffloadOptions { CpuMoeLayers = cpuLayers, CpuThreads = 4 });
            var off = RunCuda(leg, ids, 4, V);
            // #2292: the CPU oracle shares the CPU leg's Q8_K activation quantisation, so it separates "offloaded differs from resident" into the two arms' distance to a common reference.
            var oracle = RunCpu(cpu, cfg, ids, 4);
            double offOr = 0, resOr = 0; for (int r = 0; r < off.Count; r++) { offOr = Math.Max(offOr, RelL2(oracle[r], off[r])); resOr = Math.Max(resOr, RelL2(oracle[r], resident[r])); }
            _out.WriteLine($"ISO-ORACLE {layout}/{cpuLayers}/{splitMode}: offloaded vs oracle worst relL2 {offOr:E3}; resident vs oracle {resOr:E3}");
            double pre = 0, dec = 0;
            for (int r = 0; r < off.Count; r++) { double e = RelL2(resident[r], off[r]); if (r < T) pre = Math.Max(pre, e); else dec = Math.Max(dec, e); }
            _out.WriteLine($"{layout}, CPU layers {cpuLayers}, split mode {splitMode}, router gain {gain}: prefill rows vs resident relL2 {pre:E3}, decode rows {dec:E3}; streamed {leg.CpuMoeExpertsStreamed}, computed {leg.CpuMoeExpertsComputed}");
            if (splitMode == 1) Assert.Equal(0.0, pre);   // every expert streamed, no CPU part: the GPU leg reads the same bytes with the same kernels, so it is bit-identical to resident
            Assert.True(pre < StreamBound && dec < StreamBound, $"{layout}/{cpuLayers}: prefill {pre:E3}, decode {dec:E3}");
        }
        finally
        {
            CudaTransformerModelStreamSwitch.Set(saved);
            CudaMoeExpertStream.TestWaveExperts = null;
            CudaMoeExpertStream.TestSplit = null;
        }
    }

    /// <summary>
    /// Streaming counts experts of EVERY bank layout (#2244 review S7): with all four layers on the CPU there are two layouts (Q8_0 on layer 0, Q4_K / Q5_K on 1-3), and the
    /// forced half split sends E/2 experts of each layer to the GPU. Counting only the last-selected ring would report 3 layers' worth instead of 4.
    /// </summary>
    [SkippableFact]
    public void Streamed_Counter_SumsOverAllBankLayouts()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        bool saved = CudaTransformerModelStreamSwitch.Get();
        CudaTransformerModelStreamSwitch.Set(true);
        CudaMoeExpertStream.TestWaveExperts = 2;
        CudaMoeExpertStream.TestSplit = experts => experts / 2;
        try
        {
            string path = Fixture();
            var cuda = LoadCuda(path, ptx, new MoeOffloadOptions { CpuMoeLayers = MoeOffloadOptions.AllLayers, CpuThreads = 4 });
            var kv = cuda.CreateKvCache(cuda.Config.MaxSequenceLength);
            int V = cuda.Config.VocabSize, T = 48;
            using (cuda.Forward(Ids(T, V, seed: 5), Enumerable.Range(0, T).ToArray(), -1, kv)) { }
            _out.WriteLine($"streamed {cuda.CpuMoeExpertsStreamed}, computed {cuda.CpuMoeExpertsComputed}");
            // 4 CPU layers x (8 experts / 2 sent to the GPU) x 3 banks (the counter counts bank copies: gate, up, down); the last-ring-only count would be 36. Every expert is active at 48 tokens x top-2 of 8 on these weights.
            Assert.Equal(4 * (Qwen35MoeOffloadGguf.Experts / 2) * 3, cuda.CpuMoeExpertsStreamed);
        }
        finally
        {
            CudaTransformerModelStreamSwitch.Set(saved);
            CudaMoeExpertStream.TestWaveExperts = null;
            CudaMoeExpertStream.TestSplit = null;
        }
    }

    /// <summary>Auto keeps a model that fits resident, an explicit count is honoured, <c>--cpu-moe</c> takes every layer.</summary>
    [SkippableFact]
    public void Auto_KeepsASmallModelResident_ExplicitCountIsHonoured()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        string path = Fixture();
        var auto = LoadCuda(path, ptx, MoeOffloadOptions.Default);
        _out.WriteLine($"auto: {auto.MoeOffloadSummary}");
        Assert.Equal(0, auto.CpuMoeLayers);
        var two = LoadCuda(path, ptx, new MoeOffloadOptions { CpuMoeLayers = 2 });
        _out.WriteLine($"explicit 2: {two.MoeOffloadSummary}");
        Assert.Equal(2, two.CpuMoeLayers);
        var all = LoadCuda(path, ptx, new MoeOffloadOptions { CpuMoeLayers = MoeOffloadOptions.AllLayers });
        Assert.Equal(MoeOffloadOptions.AllLayers, all.CpuMoeLayers);
    }

    /// <summary>F32 routed banks (synthetic checkpoints only) cannot go to the CPU leg: refused by name, naming this host, before any upload.</summary>
    [SkippableFact]
    public void F32Banks_OnTheCpuLeg_AreRefusedByName()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        string path = Fixture("f32.gguf", () => SyntheticQwen35MoeGguf.Build());
        var ex = Assert.Throws<NotSupportedException>(() => LoadCuda(path, ptx, new MoeOffloadOptions { CpuMoeLayers = 1 }));
        _out.WriteLine(ex.Message);
        Assert.Contains("ffn_", ex.Message);
        Assert.Contains("Qwen3.5/3.6", ex.Message);
    }

    // ── Runtime LoRA with the experts on the CPU leg ──

    private const int Rank = 4;

    private static unsafe LoraAdapter ExpertAdapter(ModelConfig cfg, float alpha, int seed = 7, float amplitude = 0.4f)
    {
        var adapter = new LoraAdapter("moe-lora", Rank, alpha, ["experts.gate_proj", "experts.up_proj", "experts.down_proj"]);
        var rng = new Random(seed);
        int hidden = cfg.HiddenSize, inter = cfg.Moe!.MoeIntermediateSize, E = cfg.Moe.NumExperts;
        void Fill(float* p, int n) { for (int i = 0; i < n; i++) p[i] = ((float)rng.NextDouble() * 2f - 1f) * amplitude; }
        for (int layer = 0; layer < cfg.NumLayers; layer++)
            for (int e = 0; e < E; e++)
                foreach (var (kind, inDim, outDim) in new[] { ("gate_proj", hidden, inter), ("up_proj", hidden, inter), ("down_proj", inter, hidden) })
                {
                    nint b = LoraAdapter.AllocAligned((long)Rank * inDim);
                    nint a = LoraAdapter.AllocAligned((long)outDim * Rank);
                    Fill((float*)b, Rank * inDim);
                    Fill((float*)a, outDim * Rank);
                    adapter.AddLayerWeights(layer, $"mlp.experts.{e}.{kind}", new LoraLayerWeights(a, b, inDim, outDim));
                }
        return adapter;
    }

    private List<float[]> RunCudaAdapter(CudaQwen3MoeHybridTransformerModel cuda, int[] ids, ILoraAdapter? adapter, bool decode)
    {
        var kv = cuda.CreateKvCache(cuda.Config.MaxSequenceLength);
        var rows = new List<float[]>();
        int T = ids.Length, V = cuda.Config.VocabSize;
        using (var g = cuda.Forward(ids, Enumerable.Range(0, T).ToArray(), -1, kv, adapter)) for (int r = 0; r < T; r++) rows.Add(Row(g, r, V));
        if (decode) using (var g = cuda.Forward([3], [T], -1, kv, adapter)) rows.Add(Row(g, 0, V));
        return rows;
    }

    private static float[] Flat(List<float[]> rows) => rows.SelectMany(r => r).ToArray();
    private static float[] Diff(float[] a, float[] b) => a.Zip(b, (x, y) => x - y).ToArray();

    private sealed record LegResult(double RelL2VsResident, double EffectResident, double EffectCpuLeg, long Computed, double RelL2VsOracle);

    /// <summary>
    /// The adapter's EFFECT (adapted minus base logits) on the CPU-leg model against the effect on the all-resident CUDA model and on the CPU oracle: the base
    /// quantization noise between the CPU kernels and the device kernels cancels in the difference.
    /// </summary>
    private LegResult CpuLegEffect(string ptx, bool decode, CudaMoeHostExperts.LoraMutant mutant)
    {
        string path = Fixture();
        var cpu = LoadCpu(path, out var cfg);
        var resident = LoadCuda(path, ptx, null);
        var leg = LoadCuda(path, ptx, new MoeOffloadOptions { CpuMoeLayers = MoeOffloadOptions.AllLayers, CpuThreads = 2 });
        resident.LoraTmpBf16Override = false; leg.LoraTmpBf16Override = false;
        Assert.Equal(0, resident.CpuMoeLayers);
        Assert.True(leg.CpuMoeLayers > 0);
        using var adapter = ExpertAdapter(cfg, alpha: 8f);
        int T = 24;
        var ids = Ids(T, cfg.VocabSize, seed: 9);
        float[] cpuBase = Flat(RunCpuAdapter(cpu, cfg, ids, null, decode)), cpuAd = Flat(RunCpuAdapter(cpu, cfg, ids, adapter, decode));
        float[] resBase = Flat(RunCudaAdapter(resident, ids, null, decode)), resAd = Flat(RunCudaAdapter(resident, ids, adapter, decode));
        long before = leg.CpuMoeExpertsComputed;
        float[] legBase = Flat(RunCudaAdapter(leg, ids, null, decode));
        CudaMoeHostExperts.TestLoraMutant = mutant;
        float[] legAd;
        try { legAd = Flat(RunCudaAdapter(leg, ids, adapter, decode)); }
        finally { CudaMoeHostExperts.TestLoraMutant = CudaMoeHostExperts.LoraMutant.None; }
        var r = new LegResult(RelL2(Diff(resAd, resBase), Diff(legAd, legBase)), Norm(Diff(resAd, resBase)), Norm(Diff(legAd, legBase)),
            leg.CpuMoeExpertsComputed - before, RelL2(Diff(cpuAd, cpuBase), Diff(legAd, legBase)));
        _out.WriteLine($"[{mutant}] decode={decode}: |effect| resident {r.EffectResident:E3}, CPU leg {r.EffectCpuLeg:E3}; effect relL2 leg vs resident {r.RelL2VsResident:E3}, leg vs CPU oracle {r.RelL2VsOracle:E3}; "
                       + $"base relL2 leg vs resident {RelL2(resBase, legBase):E3}; CPU-leg experts {r.Computed}");
        return r;
    }

    private List<float[]> RunCpuAdapter(Qwen3MoeHybridTransformerModel cpu, ModelConfig cfg, int[] ids, ILoraAdapter? adapter, bool decode)
    {
        using var kv = new SimpleKvCache(cpu.AttentionLayerCount, cfg.NumKvHeads, cfg.HeadDim, cfg.MaxSequenceLength);
        var rows = new List<float[]>();
        int T = ids.Length, V = cfg.VocabSize;
        using (var c = cpu.Forward(ids, Enumerable.Range(0, T).ToArray(), -1, kv, adapter)) for (int r = 0; r < T; r++) rows.Add(Row(c, r, V));
        if (decode) using (var c = cpu.Forward([3], [T], -1, kv, adapter)) rows.Add(Row(c, 0, V));
        return rows;
    }

    private static double Norm(float[] x) { double s = 0; foreach (float v in x) s += (double)v * v; return Math.Sqrt(s); }

    // Healthy effect relL2 of the CPU-leg model against the all-resident CUDA model; the mutants below must exceed it (set from the measurements in the PR).
    private const double CpuLegEffectRelL2 = 0.1;

    /// <summary>With every layer's routed experts on the CPU leg, the adapter's effect equals its effect on the all-resident CUDA model (and has a real size).</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void ExpertLora_WithCpuExpertLayers_MatchesResidentCuda_AndCpuOracle(bool decode)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var r = CpuLegEffect(ptx, decode, CudaMoeHostExperts.LoraMutant.None);
        Assert.True(r.Computed > 0, "the CPU leg computed no experts");
        Assert.True(r.EffectResident > 1e-2 && r.EffectCpuLeg > 1e-2, "the adapter has no measurable effect: the comparison would be vacuous");
        Assert.True(r.RelL2VsResident < CpuLegEffectRelL2, $"the adapter's effect on the CPU-expert layers differs from the resident CUDA effect by relL2 {r.RelL2VsResident:E3}");
        Assert.True(r.RelL2VsOracle < CpuLegEffectRelL2 * 1.5, $"the adapter's effect on the CPU-expert layers differs from the CPU oracle's by relL2 {r.RelL2VsOracle:E3}");
    }

    /// <summary>Partial failures of the CPU leg's adapter (drop down_proj only, halve the scale, look up the wrong expert) must each exceed the healthy bound.</summary>
    [SkippableTheory]
    [InlineData("DropDown")]
    [InlineData("HalfScale")]
    [InlineData("WrongExpert")]
    public void ExpertLora_CpuLegMutants_BreakTheResidentComparison(string mutantName)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var mutant = Enum.Parse<CudaMoeHostExperts.LoraMutant>(mutantName);
        var r = CpuLegEffect(ptx, decode: false, mutant);
        Assert.True(r.RelL2VsResident > CpuLegEffectRelL2, $"mutant {mutant} survived: effect relL2 vs resident {r.RelL2VsResident:E3} <= {CpuLegEffectRelL2:E1}");
    }
}

/// <summary>No-GPU checks of the hybrid host's placement arithmetic (#2261): the device-byte estimate and the refusal.</summary>
public sealed class Qwen35MoeOffloadPlanningTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-q35-plan-" + Guid.NewGuid().ToString("N"));
    public Qwen35MoeOffloadPlanningTests() => Directory.CreateDirectory(_dir);
    public void Dispose() { try { Directory.Delete(_dir, recursive: true); } catch { /* best effort */ } }

    /// <summary>
    /// The Qwen3.5 / 3.6 host widens the shared expert to F32 on the device (<c>UploadMoeLayer sharedRaw: false</c>); the qwen4exp host keeps it quantized. An estimate that counts
    /// the quantized size for this host is ~4x too small for those tensors, so auto would keep too many experts resident and the upload would overflow (or spill).
    /// </summary>
    [Fact]
    public void Estimate_CountsTheSharedExpertAsF32_OnTheQwen35Host_ButNotOnQwen4Exp()
    {
        string p = Path.Combine(_dir, "shexp-q8.gguf");
        File.WriteAllBytes(p, Qwen35MoeOffloadGguf.Build(sharedQt: QuantizationType.Q8_0));
        using var g = GgufFile.Open(p);
        var cfg = GgufModelConfigExtractor.Extract(g.Metadata);
        long q4 = CudaQwen3MoeHybridTransformerModel.EstimateDeviceWeightBytes(g, cfg, qwen4Exp: true);
        long q35 = CudaQwen3MoeHybridTransformerModel.EstimateDeviceWeightBytes(g, cfg, qwen4Exp: false);
        int H = Qwen35MoeOffloadGguf.Hidden, S = Qwen35MoeOffloadGguf.SharedInter;
        long f32 = 3L * H * S * sizeof(float);
        long q8 = 2 * Dequantize.RowByteSize(H, QuantizationType.Q8_0) * S + Dequantize.RowByteSize(S, QuantizationType.Q8_0) * H;
        Assert.Equal(Qwen35MoeOffloadGguf.Layers * (f32 - q8), q35 - q4);
        Assert.True(q35 > q4);
    }

    /// <summary>The fixture is a valid qwen35moe checkpoint for the CPU oracle: quantized banks in two layouts, a Q4_K token table, finite and non-degenerate logits.</summary>
    [Fact]
    public unsafe void Fixture_LoadsOnTheCpuOracle_WithNonDegenerateLogits()
    {
        string p = Path.Combine(_dir, "fixture.gguf");
        File.WriteAllBytes(p, Qwen35MoeOffloadGguf.Build());
        var (m, g, cfg) = ModelLoader.LoadFromGguf(p);
        using (g) using (m)
        {
            Assert.Equal(QuantizationType.Q8_0, g.TensorsByName["blk.0.ffn_gate_exps.weight"].QuantizationType);
            Assert.Equal(QuantizationType.Q5_K, g.TensorsByName["blk.1.ffn_down_exps.weight"].QuantizationType);
            Assert.Equal(QuantizationType.Q4_K, g.TensorsByName["token_embd.weight"].QuantizationType);
            var cpu = Assert.IsType<Qwen3MoeHybridTransformerModel>(m);
            int T = 12;
            using var kv = new DotLLM.Engine.KvCache.SimpleKvCache(cpu.AttentionLayerCount, cfg.NumKvHeads, cfg.HeadDim, cfg.MaxSequenceLength);
            using var t = cpu.Forward(CudaQwen35MoeOffloadTests.Ids(T, cfg.VocabSize, 3), Enumerable.Range(0, T).ToArray(), -1, kv);
            var logits = new ReadOnlySpan<float>((void*)t.DataPointer, T * cfg.VocabSize).ToArray();
            Assert.All(logits, v => Assert.True(float.IsFinite(v)));
            double mean = logits.Average(), sd = Math.Sqrt(logits.Select(v => (v - mean) * (v - mean)).Average());
            Assert.True(sd > 0.5, $"logits are near-constant (sd {sd:F3}): a parity test over them could not fail");
        }
    }

    /// <summary>The fit check runs in every mode, naming the host: <c>off</c> refuses a model that does not fit, and so does an explicit layer count that is too small.</summary>
    [Fact]
    public void Admission_RefusesInEveryMode_NamingTheHost()
    {
        const long GiB = 1L << 30;
        var routed = Enumerable.Repeat(19L * GiB / 40, 40).ToArray();   // ~19 GiB of banks over 40 layers
        long weights = 21 * GiB, free = 11 * GiB, reserve = GiB;
        var off = Assert.Throws<DeviceMemoryAdmissionException>(() => CudaQwen3MoeHybridTransformerModel.PlanAndAdmit(
            new MoeOffloadOptions { Mode = MoeOffloadMode.Off }, routed, weights, free, reserve, 0, out _, "Qwen3.5/3.6 MoE hybrid"));
        Assert.Contains("Qwen3.5/3.6", off.Message);
        Assert.Throws<DeviceMemoryAdmissionException>(() => CudaQwen3MoeHybridTransformerModel.PlanAndAdmit(
            new MoeOffloadOptions { CpuMoeLayers = 5 }, routed, weights, free, reserve, 0, out _, "Qwen3.5/3.6 MoE hybrid"));
        int auto = CudaQwen3MoeHybridTransformerModel.PlanAndAdmit(MoeOffloadOptions.Default, routed, weights, free, reserve, 0, out long kept, "Qwen3.5/3.6 MoE hybrid");
        Assert.InRange(auto, 1, 40);
        Assert.True(weights - kept + reserve <= free, "auto left more on the device than fits");
    }
}
