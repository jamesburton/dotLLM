using System.Runtime.InteropServices;
using System.Diagnostics;
using System.Text.Json;
using DotLLM.Core.Models;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Tests.Unit.Models.NemoChonk;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Mistral 5 Nano 95B-A7B (<c>nemochonk</c>, MXFP4 experts + Q8_0 projections, 55 GB) on the Vulkan host (#2493): KL against the cached llama.cpp CPU
/// oracle (phase 1's <c>wiki-c512.kld</c> / <c>wiki-c4096.kld</c>, BOS substituted at each chunk start), greedy ids against the CPU host's own cached ids
/// (<c>greedy-cpuhost.json</c>, <see cref="NemoChonkCpuHostGreedyOracle"/>) under the phase-1 near-tie rule, and a no-expansion check.
/// HEAVY: loads 55 GB onto the GPU. Run alone (no other model resident), under the gpu lock, with an exact class filter.
/// <c>DOTLLM_NEMOCHONK_VK_ACT</c> = F16 (default) | BF16 | F32 selects the activation arm for measurements.
/// </summary>
public sealed class NemoChonkVulkanRealModelTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkVulkanRealModelTests(ITestOutputHelper output) => _output = output;

    /// <summary>The KL gate for this model (James's, #2464): do not change it.</summary>
    private const double KlGate = 0.0389;

    private static NemoChonkVkActivation Arm => Enum.TryParse<NemoChonkVkActivation>(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_ACT"), true, out var a) ? a : NemoChonkVkActivation.F16;

    private sealed class Loaded : IDisposable
    {
        public required GgufFile File;
        public required VulkanDevice Device;
        public required VulkanNemoChonkTransformerModel Model;
        public void Dispose() { Model.Dispose(); Device.Dispose(); File.Dispose(); }
    }

    private Loaded Load()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        var fx = NemoChonkCpuHostGreedyOracle.Model;
        Skip.IfNot(fx.Found, fx.SkipMessage("Mistral-5-Nano-95B-A7B-MXFP4-Q8_0.gguf (55 GB)"));
        var proc = Process.GetCurrentProcess();
        proc.Refresh();
        long privBefore = proc.PrivateMemorySize64;
        var sw = Stopwatch.StartNew();
        var file = GgufFile.Open(fx.Path!);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var dev = VulkanDevice.Create();
        VulkanNemoChonkTransformerModel model;
        if (Arm == NemoChonkVkActivation.F16)
        {
            // The production entry point (CLI / server path).
            var (m, _) = VulkanModelLoader.CreateFromGguf(dev, file, cfg, NemoChonkVulkanTests.SpvDir());
            model = Assert.IsType<VulkanNemoChonkTransformerModel>(m);
        }
        else model = VulkanNemoChonkTransformerModel.BuildFromGguf(dev, file, cfg, NemoChonkVulkanTests.SpvDir(), new NemoChonkVulkanOptions(Arm));
        proc.Refresh();
        _output.WriteLine($"arm {Arm}: load {sw.Elapsed.TotalSeconds:F1} s; weights {model.WeightBytes / (1L << 20)} MiB on the device, host-staged {VulkanModelLoader.LastLoadHostStagedBytes / (1L << 20)} MiB; " +
                          $"private bytes +{(proc.PrivateMemorySize64 - privBefore) / (1L << 20)} MiB; activations + state + caches {model.ComputeMemoryBytes / (1L << 20)} MiB " +
                          $"(F32 recurrent state {model.RecurrentStateBytes / (1L << 20)} MiB, F16 K/V/indexer caches {model.KvCacheBytes / (1L << 20)} MiB)");
        // Precision rule 2 (no expansion) and rule 3 (no host bounce): the device weights fit inside the GGUF (an F16 copy of the MXFP4 banks alone would be
        // ~3.8x the file), and nothing went through a host staging copy. The staging ledger is fed by the same UploadRawQuantMatrix path this host uses.
        long fileBytes;   // via an opened stream: FileInfo.Length on an HF snapshot symlink is the link's 0 B
        fileBytes = 0;
        // A split set (the unsloth UD-Q4_K_XL, #2525) holds its tensors across shards: the bound is the sum of every shard.
        foreach (var shard in file.IsSplit ? file.ShardPaths : [fx.Path!]) using (var fs = File.OpenRead(shard)) fileBytes += fs.Length;
        Assert.True(fileBytes > 1L << 30, $"GGUF size {fileBytes} B");
        Assert.True(model.WeightBytes <= fileBytes, $"device weights {model.WeightBytes} B exceed the GGUF's {fileBytes} B: something was expanded");
        if (Arm == NemoChonkVkActivation.F16)
            Assert.True(VulkanModelLoader.LastLoadHostStagedBytes < 64L << 20, $"host-staged {VulkanModelLoader.LastLoadHostStagedBytes} B: weights bounced through host memory");
        return new Loaded { File = file, Device = dev, Model = model };
    }

    [SkippableFact]
    public void Kl_MatchesLlamaCppCpu_NoExpansion()
    {
        string c512 = Path.Combine(NemoChonkCpuHostGreedyOracle.OracleDir, "wiki-c512.kld"), c4096 = Path.Combine(NemoChonkCpuHostGreedyOracle.OracleDir, "wiki-c4096.kld");
        using var l = Load();
        foreach (var need in new[] { c512, c4096 }) Assert.True(File.Exists(need), $"oracle {need} missing");
        var failures = new List<string>();
        var proc = Process.GetCurrentProcess();
        proc.Refresh();
        long privStart = proc.PrivateMemorySize64;
        foreach (var path in new[] { c512, c4096 })
        {
            var r = Inkling2RealModelTests.LoadKlRefAt(path);
            var sw = Stopwatch.StartNew();
            var (mean, max, top1) = NemoChonkTinyOracleTests.Score(l.Model, r, 512);
            _output.WriteLine($"{Path.GetFileName(path)}: n_ctx {r.NCtx} x {r.NChunk} chunks: mean KL {mean:E3}, max {max:E3}, top-1 {top1:P2} ({sw.Elapsed.TotalSeconds:F0} s)");
            if (!(mean <= KlGate)) failures.Add($"{Path.GetFileName(path)} mean KL {mean:E3} > {KlGate}");
        }
        proc.Refresh();
        long grew = proc.PrivateMemorySize64 - privStart;
        _output.WriteLine($"after forward: private bytes grew {grew / (1L << 20)} MiB during the runs; device compute {l.Model.ComputeMemoryBytes / (1L << 20)} MiB, caches {l.Model.KvCacheBytes / (1L << 20)} MiB");
        // No expansion: an F16/F32 copy of the expert banks alone would be > 100 GiB; the 4096-token caches and scratch are well under 4 GiB.
        if (l.Model.ComputeMemoryBytes > 4L << 30) failures.Add($"device compute memory {l.Model.ComputeMemoryBytes / (1L << 20)} MiB: something expanded?");
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    /// <summary>
    /// Greedy ids against the CPU host's cached ids. A prompt that differs passes in exactly two ways:
    /// (a) the Vulkan ids equal llama.cpp's own greedy ids (<c>greedy.json</c>, the reference) on a prompt where the CPU host itself departs from llama.cpp
    /// (phase 1 recorded the CPU host's <c>story</c> flip at step 17, a 0.014-nat near-tie), so the disagreement is the CPU host's near-tie, not ours;
    /// (b) the phase-1 near-tie rule, teacher-forced on the CPU host's ids.
    /// </summary>
    [SkippableFact]
    public void Greedy_MatchesCpuHost()
    {
        string path = NemoChonkCpuHostGreedyOracle.CpuHostGreedyPath;
        Skip.IfNot(File.Exists(path), $"{path} not generated (NemoChonkCpuHostGreedyOracle, CPU, heavy)");
        using var l = Load();
        var tok = GgufBpeTokenizerFactory.Load(l.File.Metadata);
        using var doc = JsonDocument.Parse(File.ReadAllText(path));
        using var llama = JsonDocument.Parse(File.ReadAllText(Path.Combine(NemoChonkCpuHostGreedyOracle.OracleDir, "greedy.json")));
        var failures = new List<string>();
        foreach (var p in doc.RootElement.EnumerateObject())
        {
            if (p.Name.StartsWith('_')) continue;
            var (want, got, common) = NemoChonkTinyOracleTests.Greedy(l.Model, p.Value);
            _output.WriteLine($"greedy/{p.Name}: {common}/{want.Length} ids identical to the CPU host");
            if (common == want.Length) continue;
            _output.WriteLine($"  cpu: {JsonSerializer.Serialize(tok.Decode(want))}\n  vk:  {JsonSerializer.Serialize(tok.Decode(got))}");
            if (llama.RootElement.TryGetProperty(p.Name, out var lp)
                && lp.GetProperty("prompt_ids").EnumerateArray().Select(e => e.GetInt32()).SequenceEqual(p.Value.GetProperty("prompt_ids").EnumerateArray().Select(e => e.GetInt32()))
                && AcceptsAsCpuHostNearTie(p.Name, want, got, lp.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray()))
            {
                _output.WriteLine($"  vk ids are identical to llama.cpp's greedy ids ({got.Length}/{got.Length}); the CPU host departs from llama.cpp at the same step {common} (its recorded story/17 near-tie): accepted");
                continue;
            }
            var tf = NemoChonkTinyOracleTests.TeacherForced(l.Model, p.Value);
            foreach (var m in tf)
                _output.WriteLine($"  teacher-forced step {m.Step}: vk {m.Ours} {JsonSerializer.Serialize(tok.Decode([m.Ours]))} vs cpu {m.Oracle} {JsonSerializer.Serialize(tok.Decode([m.Oracle]))}, gap {m.Gap:F3} nats");
            string? why = tf.Count == 0 ? "no teacher-forced mismatch explains it" : NemoChonkTinyOracleTests.NearTieViolation(tf);
            if (why is not null) failures.Add($"greedy/{p.Name} diverges at id {common}, not a near-tie: {why}");
        }
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    /// <summary>The one recorded CPU-host near-tie (phase 1, #2466): prompt <c>story</c>, step 17, a 0.014-nat gap between " who" and ",".</summary>
    internal const string KnownNearTiePrompt = "story";
    internal const int KnownNearTieStep = 17;

    /// <summary>
    /// The greedy gate's single widening (#2495 review: pinned): a Vulkan run that differs from the CPU host is accepted only on <see cref="KnownNearTiePrompt"/>,
    /// only when both the Vulkan and CPU-host ids first differ from each other at <see cref="KnownNearTieStep"/>, only when the CPU host departs from llama.cpp at
    /// that same step, and only when the Vulkan ids equal llama.cpp's greedy ids exactly. Anything else goes through the near-tie rule.
    /// </summary>
    internal static bool AcceptsAsCpuHostNearTie(string prompt, int[] cpuIds, int[] vkIds, int[] llamaIds)
    {
        if (prompt != KnownNearTiePrompt) return false;
        static int Common(int[] a, int[] b) { int n = 0; while (n < a.Length && n < b.Length && a[n] == b[n]) n++; return n; }
        return Common(cpuIds, vkIds) == KnownNearTieStep && Common(cpuIds, llamaIds) == KnownNearTieStep
            && vkIds.Length == llamaIds.Length && vkIds.AsSpan().SequenceEqual(llamaIds);
    }

    /// <summary>
    /// Prove the widening can fail (#2495 review), on the cached oracle ids, no GPU: llama.cpp's ids as the "Vulkan" output are accepted on story; perturbing one
    /// id after the flip, the same ids under another prompt name, or a flip at another step are all refused.
    /// </summary>
    [SkippableFact]
    public void GreedyWidening_IsPinnedToStoryStep17_AndCanFail()
    {
        string cpuPath = NemoChonkCpuHostGreedyOracle.CpuHostGreedyPath, llamaPath = Path.Combine(NemoChonkCpuHostGreedyOracle.OracleDir, "greedy.json");
        Skip.IfNot(File.Exists(cpuPath) && File.Exists(llamaPath), "greedy oracles not cached");
        using var c = JsonDocument.Parse(File.ReadAllText(cpuPath));
        using var l = JsonDocument.Parse(File.ReadAllText(llamaPath));
        int[] Ids(JsonDocument d, string k) => d.RootElement.GetProperty(k).GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        int[] cpu = Ids(c, "story"), llamaIds = Ids(l, "story");
        Assert.True(AcceptsAsCpuHostNearTie("story", cpu, llamaIds, llamaIds));
        var perturbed = (int[])llamaIds.Clone(); perturbed[^1] ^= 1;
        Assert.False(AcceptsAsCpuHostNearTie("story", cpu, perturbed, llamaIds));
        Assert.False(AcceptsAsCpuHostNearTie("code", cpu, llamaIds, llamaIds));
        var early = (int[])llamaIds.Clone(); early[5] ^= 1;   // a "Vulkan" flip at step 5
        Assert.False(AcceptsAsCpuHostNearTie("story", cpu, early, early));
    }

    /// <summary>
    /// Measurement for the activation-storage choice (precision rule 1): max |x| per traced site on the F32 control arm over a 512-token wikitext chunk.
    /// F16 overflows at 65,504; the report states the headroom. Run with DOTLLM_NEMOCHONK_VK_ACT=F32.
    /// </summary>
    [SkippableFact]
    public void ActivationRange_F32Arm()
    {
        Skip.IfNot(Arm == NemoChonkVkActivation.F32, "set DOTLLM_NEMOCHONK_VK_ACT=F32 (measurement only)");
        string c512 = Path.Combine(NemoChonkCpuHostGreedyOracle.OracleDir, "wiki-c512.kld");
        using var l = Load();
        var r = Inkling2RealModelTests.LoadKlRefAt(c512);
        int[] ids = NemoChonkTinyOracleTests.ChunkIds(r, 0);
        var maxBy = new Dictionary<string, double>();
        l.Model.Trace = (name, data, rows, cols) =>
        {
            string kind = name.Contains('-') ? name[..name.LastIndexOf('-')] : name;
            double m = 0; foreach (float v in data) m = Math.Max(m, Math.Abs(v));
            maxBy[kind] = Math.Max(maxBy.GetValueOrDefault(kind), m);
        };
        l.Model.ResetSequenceState();
        using (l.Model.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, null, lastTokenLogitsOnly: true)) { }
        l.Model.Trace = null;
        foreach (var (k, v) in maxBy.OrderByDescending(kv => kv.Value))
            _output.WriteLine($"{k,-14} max |x| {v:E3}  (F16 headroom x{65504 / Math.Max(v, 1e-30):F0})");
    }
    private static unsafe (int[] Ids, ulong Hash, double TokS) DecodeRun(VulkanNemoChonkTransformerModel m, int depth, int steps)
    {
        int V = m.Config.VocabSize;
        int[] prompt = Enumerable.Range(0, Math.Max(16, depth)).Select(i => i == 0 ? 1 : 100 + (i * 37) % 5000).ToArray();
        m.ResetSequenceState();
        int next;
        using (var p = m.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, null, lastTokenLogitsOnly: true))
            next = NemoChonkVulkanTests.Argmax(new ReadOnlySpan<float>((void*)p.DataPointer, V));
        var ids = new int[steps];
        ulong h = 14695981039346656037UL;
        long ticks = 0;
        for (int j = 0; j < steps; j++)
        {
            long t0 = Stopwatch.GetTimestamp();
            using var r = m.Forward([next], [prompt.Length + j], -1, null, lastTokenLogitsOnly: true);
            ticks += Stopwatch.GetTimestamp() - t0;   // the forward only, like `dotllm bench` (argmax and hashing are outside)
            var row = new ReadOnlySpan<float>((void*)r.DataPointer, V);
            ids[j] = next = NemoChonkVulkanTests.Argmax(row);
            foreach (uint w in MemoryMarshal.Cast<float, uint>(row)) h = (h ^ w) * 1099511628211UL;
        }
        return (ids, h, steps / (ticks / (double)Stopwatch.Frequency));
    }

    /// <summary>
    /// Router-before-mixer on the real model (#2517): 32 greedy decode steps with the router recorded late and early give the same ids and the same bits in every logit
    /// (FNV-1a over all 32 rows), and the early order was actually taken.
    /// </summary>
    [SkippableFact]
    public void RouteBeforeMixer_GreedyIdsAndLogitBits_AreIdenticalToTheLateOrder()
    {
        using var l = Load();
        try
        {
            l.Model.RouteBeforeMixer = false;
            var late = DecodeRun(l.Model, 16, 32);
            l.Model.RouteBeforeMixer = true;
            long e0 = l.Model.EarlyRouteLayers;
            var early = DecodeRun(l.Model, 16, 32);
            _output.WriteLine($"late hash {late.Hash:X16}, early hash {early.Hash:X16}; early-routed layers {l.Model.EarlyRouteLayers - e0}; ids {string.Join(",", early.Ids)}");
            Assert.True(l.Model.EarlyRouteLayers - e0 > 0, "the router was never recorded before the mixer");
            Assert.Equal(late.Ids, early.Ids);
            Assert.Equal(late.Hash, early.Hash);
        }
        finally { l.Model.RouteBeforeMixer = true; }
    }

    /// <summary>The #2517 depth levers as one arm: 'N' = split indexer + four-wave attention (the defaults), 'O' = the one-workgroup indexer and the one-wave attention kernel, 'I' = split indexer only, 'M' = four-wave attention only.</summary>
    private static void DepthArm(VulkanNemoChonkTransformerModel m, char a)
    {
        m.SplitIndexer = a is 'N' or 'I';
        m.MqaMultiWave = a is 'N' or 'M';
    }

    /// <summary>
    /// The depth kernels on the real model (#2517): 24 greedy decode steps at depth 4,096 (sparse attention: the indexer picks 2,048 of 4,100+ keys in all 8 attention layers)
    /// with the split indexer and the four-wave attention kernel give the same ids and the same bits in every logit (FNV-1a over all rows) as the one-workgroup indexer and the one-wave
    /// attention kernel, each lever alone as well, and both new kernels were actually taken. Proof the run can see the indexer at all, on the same data: the halved-top-k mutant must give
    /// another hash through BOTH indexers. Skips when the context is too short for the depth.
    /// </summary>
    [SkippableFact]
    public void DepthKernels_GreedyIdsAndLogitBits_AreIdenticalToTheOneWorkgroupKernels()
    {
        using var l = Load();
        var m = l.Model;
        const int Depth = 4096, Steps = 24;
        Skip.IfNot(m.Config.MaxSequenceLength >= Depth + Steps + 1, "context too short");
        bool split0 = m.SplitIndexer, waves0 = m.MqaMultiWave;
        try
        {
            DepthArm(m, 'O');
            var old = DecodeRun(m, Depth, Steps);
            DepthArm(m, 'N');
            long d0 = m.SplitIndexerDispatches, a0 = m.MqaMultiWaveDispatches;
            var neu = DecodeRun(m, Depth, Steps);
            long taken = m.SplitIndexerDispatches - d0, mhTaken = m.MqaMultiWaveDispatches - a0;
            DepthArm(m, 'I');
            var idx = DecodeRun(m, Depth, Steps);
            DepthArm(m, 'M');
            var mqa = DecodeRun(m, Depth, Steps);
            m.Mutant = NemoChonkVkMutant.IndexerTopKHalved;
            DepthArm(m, 'N');
            var halfNew = DecodeRun(m, Depth, Steps);
            DepthArm(m, 'O');
            var halfOld = DecodeRun(m, Depth, Steps);
            m.Mutant = NemoChonkVkMutant.None;
            _output.WriteLine($"one-workgroup indexer + one-wave attention {old.Hash:X16}; split + four-wave {neu.Hash:X16} ({taken} split selections, key scratch {m.SplitIndexerKeyBytes} B); split only {idx.Hash:X16}; four-wave only {mqa.Hash:X16}; " +
                              $"halved top-k mutant: split {halfNew.Hash:X16}, one-workgroup {halfOld.Hash:X16}; ids {string.Join(",", neu.Ids)}");
            Assert.Equal(8L * Steps, mhTaken);
            Assert.Equal(8L * Steps, taken);   // 8 attention layers per decode forward (the prompt is one prefill chunk above the split's row limit)
            Assert.Equal(old.Ids, neu.Ids);
            Assert.Equal(old.Hash, neu.Hash);
            Assert.Equal(old.Hash, idx.Hash);
            Assert.Equal(old.Hash, mqa.Hash);
            Assert.NotEqual(old.Hash, halfNew.Hash);
            Assert.Equal(halfOld.Hash, halfNew.Hash);   // the mutant acts identically through both indexers
        }
        finally { m.Mutant = NemoChonkVkMutant.None; m.SplitIndexer = split0; m.MqaMultiWave = waves0; }
    }

    /// <summary>
    /// Same-session decode A/B of the #2517 depth levers on ONE loaded model (report only, <c>DOTLLM_NEMOCHONK_DEPTH_AB=1</c>; hold the GPU lock): 'O' the one-workgroup
    /// indexer + the one-wave attention kernel, 'N' split indexer + four-wave attention, 'I' / 'M' each lever alone. Arms alternate O N I M M I N O per round with
    /// <c>DOTLLM_NEMOCHONK_DEPTH_AB_IDLE_S</c> (default 30) seconds idle before every round; <c>DOTLLM_NEMOCHONK_DEPTH_AB_DEPTHS</c> (default "4096") lists the depths.
    /// Logit hashes are compared across arms at every depth.
    /// </summary>
    /// <summary>
    /// Same-session bench of the batched decode forward (#2575, report only, <c>DOTLLM_NEMOCHONK_BATCH_AB=1</c>; hold the GPU lock) on ONE loaded model: B streams (default 1,2,4,8 via
    /// <c>DOTLLM_NEMOCHONK_BATCH_AB_ROWS</c>) decoded greedily as one batched forward per step, arms (repeat letters of <c>DOTLLM_NEMOCHONK_BATCH_AB_ARMS</c>, default "OO": one arm, run twice, shows the run-to-run spread; a kernel A/B maps letters to switches)
    /// interleaved for <c>..._ROUNDS</c> rounds, with the wall ms per step, the logits hash (bit-identity across arms) and, when <c>DOTLLM_NEMOCHONK_VK_STAGE_PROFILE=1</c>, the routed-expert stage times.
    /// </summary>
    [SkippableFact]
    public void Bench_BatchedExpertDecode()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_BATCH_AB") == "1", "set DOTLLM_NEMOCHONK_BATCH_AB=1 (report-only bench)");
        using var l = Load();
        var m = l.Model;
        m.CountSelectionOverlap = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_BATCH_AB_OVERLAP") == "1";
        var tok = GgufBpeTokenizerFactory.Load(l.File.Metadata);
        int[] rowsList = (Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_BATCH_AB_ROWS") ?? "1,2,4,8").Split(',').Select(int.Parse).ToArray();
        int rounds = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_BATCH_AB_ROUNDS"), out int rr) ? rr : 2;
        int steps = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_BATCH_AB_STEPS"), out int ss) ? ss : 64;
        int idle = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_BATCH_AB_IDLE_S"), out int ii) ? ii : 20;
        string order = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_BATCH_AB_ARMS") ?? "OO";
        string[] texts = ["The capital of France is", "Write a short poem about the sea and the ships that cross it.", "List three uses of a paperclip:", "In the twentieth century, the history of computing",
            "Explain how a transformer language model predicts the next token.", "The recipe for a good sourdough starts with", "Once upon a time, in a village by the mountains,", "Summarise the causes of the First World War:"];
        if (Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_BATCH_AB_SAME") == "1") texts = [texts[0]];
        foreach (var t in l.File.Tensors.Where(t => t.Name.Contains("exps.weight")).Take(3)) _output.WriteLine($"tensor {t.Name} shape {t.Shape} {t.QuantizationType}");
        int V = m.Config.VocabSize;
        try
        {
            foreach (int B in rowsList)
            {
                foreach (char a in order.Distinct()) { BatchRun(m, tok.Encode, texts, B, 8); }   // warm-up of every arm
                var runs = order.Distinct().ToDictionary(a => a, _ => new List<(double MsStep, ulong Hash, float[] Sample)>());
                var prof = order.Distinct().ToDictionary(a => a, _ => new Dictionary<string, (double Ms, int Count)>());
                for (int r = 0; r < rounds; r++)
                {
                    Thread.Sleep(idle * 1000);
                    foreach (char a in order)
                    {
                        m.TakeStageProfile();
                        runs[a].Add(BatchRun(m, tok.Encode, texts, B, steps));
                        foreach (var (lab, ms, cnt) in m.TakeStageProfile()) { prof[a].TryGetValue(lab, out var v); prof[a][lab] = (v.Ms + ms, v.Count + cnt); }
                    }
                    _output.WriteLine($"B={B} round {r}: " + string.Join("  ", runs.Keys.Select(a => $"{a} {string.Join(" / ", runs[a].TakeLast(order.Count(c => c == a)).Select(x => x.MsStep.ToString("F2")))} ms/step")));
                }
                foreach (char a in runs.Keys)
                {
                    double best = runs[a].Min(x => x.MsStep), worst = runs[a].Max(x => x.MsStep);
                    _output.WriteLine($"B={B} arm {a}: {best:F2}-{worst:F2} ms/step = {1000.0 * B / worst:F1}-{1000.0 * B / best:F1} tok/s total; logits hash {runs[a][0].Hash:X16}");
                    foreach (var kv in prof[a].Where(k => k.Key.StartsWith("moe_exp") || k.Key is "moe_route" or "moe_latdown").OrderBy(k => k.Key))
                        _output.WriteLine($"    {kv.Key,-14} {kv.Value.Ms / Math.Max(1, prof[a].GetValueOrDefault("embed").Count):F3} ms/step");
                }
                foreach (char a in runs.Keys) { var x = runs[order[0]][0].Sample; var y = runs[a][0].Sample; float mx = 0; int nd = 0; for (int q = 0; q < x.Length; q++) { float dd = Math.Abs(x[q] - y[q]); if (dd > 0) nd++; mx = Math.Max(mx, dd); } _output.WriteLine($"B={B} arm {a} vs arm {order[0]}: {nd} of {x.Length} sampled logits differ, max |dlogit| {mx:E2}"); }
                if (m.SelectionPairs > 0) { _output.WriteLine($"B={B}: expert selection (row, slot) pairs {m.SelectionPairs}, distinct experts per layer-step {m.SelectionDistinct} ({100.0 * m.SelectionDistinct / m.SelectionPairs:F1} % of pairs)"); m.SelectionPairs = m.SelectionDistinct = 0; }
                _output.WriteLine($"B={B}: every run of every arm has the same logits hash: {runs.Values.SelectMany(x => x).All(x => x.Hash == runs[order[0]][0].Hash)}");
            }
        }
        finally { m.CountSelectionOverlap = false; }
    }

    /// <summary>B prompts prefilled alone, then <paramref name="steps"/> greedy decode steps as one batched forward each (B = 1 runs the single-row path); returns the wall ms per step and a hash over every logits row.</summary>
    private static unsafe (double MsStep, ulong Hash, float[] Sample) BatchRun(VulkanNemoChonkTransformerModel m, Func<string, int[]> enc, string[] texts, int B, int steps)
    {
        int V = m.Config.VocabSize;
        var kv = Enumerable.Range(0, B).Select(_ => m.CreateKvCacheHandle(1024)).ToArray();
        var st = Enumerable.Range(0, B).Select(_ => m.CreateSequenceState()!).ToArray();
        try
        {
            var next = new int[B]; var pos = new int[B];
            for (int s = 0; s < B; s++)
            {
                var p = enc(texts[s % texts.Length]);
                using var r = m.Forward(p, Enumerable.Range(0, p.Length).ToArray(), -1, kv[s], st[s] as ISsmState);
                next[s] = NemoChonkVulkanTests.Argmax(NemoChonkVulkanTests.Rows(r, r.Shape[0], V)[^V..]); pos[s] = p.Length;
            }
            ulong h = 14695981039346656037UL;
            var sample = new List<float>();
            double total = 0;
            for (int i = 0; i < steps; i++)
            {
                var reqs = Enumerable.Range(0, B).Select(s => new SequenceForwardRequest { TokenIds = new[] { next[s] }, Positions = new[] { pos[s] }, KvCache = kv[s], SsmState = st[s] as ISsmState, LastTokenLogitsOnly = true }).ToArray();
                long t0 = Stopwatch.GetTimestamp();
                var res = m.ForwardBatch(reqs, -1);
                total += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                for (int s = 0; s < B; s++)
                {
                    var row = NemoChonkVulkanTests.Rows(res[s], 1, V);
                    if (i == 0 || i == steps - 1) sample.AddRange(row);
                    foreach (float f in row) { h ^= BitConverter.SingleToUInt32Bits(f); h *= 1099511628211UL; }
                    next[s] = NemoChonkVulkanTests.Argmax(row); pos[s]++; res[s].Dispose();
                }
            }
            return (total / steps, h, sample.ToArray());
        }
        finally { foreach (var k in kv) k.Dispose(); foreach (var x in st) x.Dispose(); }
    }

    [SkippableFact]
    public void Bench_DepthLevers()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_DEPTH_AB") == "1", "set DOTLLM_NEMOCHONK_DEPTH_AB=1 (report-only bench)");
        using var l = Load();
        var m = l.Model;
        int[] depths = (Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_DEPTH_AB_DEPTHS") ?? "4096").Split(',').Select(int.Parse).ToArray();
        int rounds = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_DEPTH_AB_ROUNDS"), out int rr) ? rr : 3;
        int idle = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_DEPTH_AB_IDLE_S"), out int ii) ? ii : 30;
        int steps = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_DEPTH_AB_STEPS"), out int ss) ? ss : 128;
        string order = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_DEPTH_AB_ARMS") ?? "ONIMMINO";
        bool split0 = m.SplitIndexer, waves0 = m.MqaMultiWave;
        try
        {
            foreach (int depth in depths)
            {
                foreach (char a in order.Distinct()) { DepthArm(m, a); DecodeRun(m, depth, 16); }   // warm-up of every arm
                var runs = order.Distinct().ToDictionary(a => a, _ => new List<(int[] Ids, ulong Hash, double TokS)>());
                for (int r = 0; r < rounds; r++)
                {
                    Thread.Sleep(idle * 1000);
                    foreach (char a in order) { DepthArm(m, a); runs[a].Add(DecodeRun(m, depth, steps)); }
                    _output.WriteLine($"depth {depth} round {r}: " + string.Join("  ", runs.Keys.Select(a => $"{a} {string.Join(" / ", runs[a].TakeLast(order.Count(c => c == a)).Select(x => x.TokS.ToString("F2")))}")));
                }
                foreach (char a in runs.Keys)
                    _output.WriteLine($"depth {depth} arm {a}: tg{steps} {runs[a].Min(x => x.TokS):F2}-{runs[a].Max(x => x.TokS):F2} tok/s (median {runs[a].Select(x => x.TokS).OrderBy(x => x).ElementAt(runs[a].Count / 2):F2}); hash {runs[a][0].Hash:X16}");
                _output.WriteLine($"depth {depth}: every run of every arm has the same logit hash: {runs.Values.SelectMany(x => x).All(x => x.Hash == runs[order[0]][0].Hash)}");
            }
        }
        finally { m.SplitIndexer = split0; m.MqaMultiWave = waves0; }
    }

    /// <summary>
    /// KL through the depth kernels (#2517). <see cref="Kl_MatchesLlamaCppCpu_NoExpansion"/> scores 512-row prefill chunks, which keep the one-workgroup indexer and the
    /// one-wave attention kernel (the new ones serve chunks of up to 8 rows), so it cannot see them. Here the ctx-4096 oracle is scored in 8-row chunks, where every
    /// attention layer of every chunk takes the split indexer and the four-wave kernel (top-k 2048 is active for the 2,047 scored rows past position 2048): the mean KL
    /// must pass the gate and equal, to the last bit, the mean KL of the same 8-row pass with both levers off.
    /// </summary>
    [SkippableFact]
    public void Kl_DepthKernels_EightRowChunks_EqualTheOneWorkgroupKernels()
    {
        string c4096 = Path.Combine(NemoChonkCpuHostGreedyOracle.OracleDir, "wiki-c4096.kld");
        using var l = Load();
        Assert.True(File.Exists(c4096), $"oracle {c4096} missing");
        var m = l.Model;
        Skip.IfNot(m.SplitIndexer && m.MqaMultiWave, "a depth lever is switched off by the environment");
        var r = Inkling2RealModelTests.LoadKlRefAt(c4096);
        bool split0 = m.SplitIndexer, waves0 = m.MqaMultiWave;
        try
        {
            long d0 = m.SplitIndexerDispatches, w0 = m.MqaMultiWaveDispatches;
            DepthArm(m, 'N');
            var sw = Stopwatch.StartNew();
            var neu = NemoChonkTinyOracleTests.Score(m, r, VulkanNemoChonkTransformerModel.IndexerSplitMaxRows);
            long splitRuns = m.SplitIndexerDispatches - d0, waveRuns = m.MqaMultiWaveDispatches - w0;
            _output.WriteLine($"ctx {r.NCtx} x {r.NChunk}, 8-row chunks, split indexer + four-wave attention: mean KL {neu.Mean:R}, max {neu.Max:E3}, top-1 {neu.Top1:P3} ({sw.Elapsed.TotalSeconds:F0} s; {splitRuns} split selections, {waveRuns} four-wave dispatches)");
            DepthArm(m, 'O');
            sw.Restart();
            var old = NemoChonkTinyOracleTests.Score(m, r, VulkanNemoChonkTransformerModel.IndexerSplitMaxRows);
            _output.WriteLine($"ctx {r.NCtx} x {r.NChunk}, 8-row chunks, one-workgroup indexer + one-wave attention: mean KL {old.Mean:R}, max {old.Max:E3}, top-1 {old.Top1:P3} ({sw.Elapsed.TotalSeconds:F0} s)");
            Assert.True(splitRuns > 0 && waveRuns >= 8L * r.NChunk * (r.NCtx / 8), $"the depth kernels were not taken on every chunk: {splitRuns} split selections, {waveRuns} four-wave dispatches");
            Assert.True(neu.Mean <= KlGate, $"mean KL {neu.Mean:E3} > {KlGate}");
            Assert.Equal(BitConverter.DoubleToInt64Bits(old.Mean), BitConverter.DoubleToInt64Bits(neu.Mean));
            Assert.Equal(BitConverter.DoubleToInt64Bits(old.Max), BitConverter.DoubleToInt64Bits(neu.Max));
            Assert.Equal(old.Top1, neu.Top1);
        }
        finally { m.SplitIndexer = split0; m.MqaMultiWave = waves0; }
    }

    /// <summary>
    /// Opt-in A/B that a throttling box cannot bend (<c>DOTLLM_NEMOCHONK_DEPTH_AB=2</c>, hold the GPU lock): ONE prefill to each depth
    /// (<c>DOTLLM_NEMOCHONK_DEPTH_AB_DEPTHS</c>), then the arms of <see cref="DepthArm"/> take turns on the SAME growing sequence in blocks of
    /// <c>DOTLLM_NEMOCHONK_DEPTH_AB_STEPS</c> greedy steps (default 24, a few hundred ms to a second per block) in the mirrored order
    /// <c>DOTLLM_NEMOCHONK_DEPTH_AB_ARMS</c> (default "ONIMMINO"), <c>DOTLLM_NEMOCHONK_DEPTH_AB_ROUNDS</c> times (default 6). Clock state, temperature and depth drift are
    /// shared by neighbouring blocks, so the per-round ratios hold when the absolute rates fall. Prints the median step time (ms) per arm and block, ranges and the N / O ratio per
    /// round; asserts nothing (identity is <see cref="DepthKernels_GreedyIdsAndLogitBits_AreIdenticalToTheOneWorkgroupKernels"/>).
    /// </summary>
    [SkippableFact]
    public unsafe void Bench_DepthLevers_Interleaved()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_DEPTH_AB") == "2", "set DOTLLM_NEMOCHONK_DEPTH_AB=2 (report-only bench)");
        using var l = Load();
        var m = l.Model;
        int V = m.Config.VocabSize;
        int[] depths = (Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_DEPTH_AB_DEPTHS") ?? "4096").Split(',').Select(int.Parse).ToArray();
        int rounds = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_DEPTH_AB_ROUNDS"), out int rr) ? rr : 6;
        int steps = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_DEPTH_AB_STEPS"), out int ss) ? ss : 24;
        int idle = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_DEPTH_AB_IDLE_S"), out int ii) ? ii : 30;
        string order = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_DEPTH_AB_ARMS") ?? "ONIMMINO";
        bool split0 = m.SplitIndexer, waves0 = m.MqaMultiWave;
        try
        {
            foreach (int depth in depths)
            {
                int[] prompt = Enumerable.Range(0, Math.Max(16, depth)).Select(i => i == 0 ? 1 : 100 + (i * 37) % 5000).ToArray();
                m.ResetSequenceState();
                int next, pos = prompt.Length;
                var swp = Stopwatch.StartNew();
                using (var p = m.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, null, lastTokenLogitsOnly: true))
                    next = NemoChonkVulkanTests.Argmax(new ReadOnlySpan<float>((void*)p.DataPointer, V));
                _output.WriteLine($"depth {depth}: prefill {prompt.Length / swp.Elapsed.TotalSeconds:F0} tok/s ({swp.Elapsed.TotalSeconds:F1} s)");
                double Block(char a, int n)
                {
                    DepthArm(m, a);
                    var t = new double[n];
                    for (int j = 0; j < n; j++)
                    {
                        long t0 = Stopwatch.GetTimestamp();
                        using var r = m.Forward([next], [pos++], -1, null, lastTokenLogitsOnly: true);
                        t[j] = (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;
                        next = NemoChonkVulkanTests.Argmax(new ReadOnlySpan<float>((void*)r.DataPointer, V));
                    }
                    Array.Sort(t);
                    return t[n / 2];   // the block's MEDIAN step: the box throttles in bursts of 2.4x-slower steps, which a mean would smear into the arm
                }
                foreach (char a in order.Distinct()) Block(a, 8);
                Thread.Sleep(idle * 1000);
                var ms = order.Distinct().ToDictionary(a => a, _ => new List<double>());
                var ratios = new List<double>();
                for (int r = 0; r < rounds; r++)
                {
                    var round = order.Distinct().ToDictionary(a => a, _ => new List<double>());
                    foreach (char a in order) round[a].Add(Block(a, steps));
                    foreach (var (a, v) in round) ms[a].Add(v.Average());
                    if (round.ContainsKey('N') && round.ContainsKey('O')) ratios.Add(round['O'].Average() / round['N'].Average());
                    _output.WriteLine($"depth {depth} round {r} (pos {pos}) ms/token: " + string.Join("  ", round.Select(kv => $"{kv.Key} {string.Join(" / ", kv.Value.Select(x => x.ToString("F2")))}")));
                }
                foreach (var (a, v) in ms)
                    _output.WriteLine($"depth {depth} arm {a}: {v.Min():F2}-{v.Max():F2} ms/token per round (median {v.OrderBy(x => x).ElementAt(v.Count / 2):F2}) = {1000 / v.Max():F1}-{1000 / v.Min():F1} tok/s");
                if (ratios.Count > 0) _output.WriteLine($"depth {depth}: N over O speed-up per round {string.Join(", ", ratios.Select(x => x.ToString("F3")))} (range {ratios.Min():F3}-{ratios.Max():F3})");
            }
        }
        finally { m.SplitIndexer = split0; m.MqaMultiWave = waves0; }
    }

    private static void SplitArm(VulkanNemoChonkTransformerModel m, char a, int rows = 8)
    {
        m.RouteBeforeMixer = true;
        m.SplitRouterRows = a == 'O' ? 0 : rows;
        m.SplitRouterLogits = a switch { 'H' => NemoChonkSplitLogits.Activation, 'G' => NemoChonkSplitLogits.F32Gemv, _ => NemoChonkSplitLogits.F32 };
    }
    private static string SplitArmName(char a) => a switch { 'O' => "split off        ", 'H' => "split, F16 logits", 'G' => "split, F32 (GEMV)", _ => "split, F32 logits" };

    /// <summary>
    /// Split router with F32 logits on the real model (#2517): 32 greedy decode steps at depth 16 give the same ids and the same bits in every logit (FNV-1a over all
    /// rows) as the one-dispatch router, and the split was actually taken. Proof the test can fail, on the same data: the F16-logit split must give another hash (if it
    /// did not, 32 steps of this model could not see the logit storage at all).
    /// </summary>
    [SkippableFact]
    public void SplitRouterF32_GreedyIdsAndLogitBits_AreIdenticalToTheOneDispatchRouter()
    {
        using var l = Load();
        var m = l.Model;
        Skip.IfNot(l.Device.SubgroupSize == 64, $"the F32 split-router scan kernel is only taken on wave64 devices (subgroup size {l.Device.SubgroupSize})");
        int rows0 = m.SplitRouterRows; var logits0 = m.SplitRouterLogits;
        try
        {
            SplitArm(m, 'O');
            var one = DecodeRun(m, 16, 32);
            SplitArm(m, 'F');
            long d0 = m.SplitRouterDispatches;
            var f32 = DecodeRun(m, 16, 32);
            long taken = m.SplitRouterDispatches - d0;
            SplitArm(m, 'H');
            var f16 = DecodeRun(m, 16, 32);
            SplitArm(m, 'G');
            var gemv = DecodeRun(m, 16, 32);
            _output.WriteLine($"one-dispatch hash {one.Hash:X16}, split F32 {f32.Hash:X16} ({taken} split routers), split F16 {f16.Hash:X16}, split F32-GEMV {gemv.Hash:X16}; ids {string.Join(",", f32.Ids)}");
            Assert.True(taken > 0, "the split router was never recorded");
            Assert.Equal(one.Ids, f32.Ids);
            Assert.Equal(one.Hash, f32.Hash);
            Assert.NotEqual(one.Hash, f16.Hash);
        }
        finally { m.SplitRouterRows = rows0; m.SplitRouterLogits = logits0; }
    }

    /// <summary>
    /// KL against the llama.cpp CPU oracle for the three router forms on ONE loaded model (report only, <c>DOTLLM_NEMOCHONK_ROUTER_AB=kl</c>; hold the GPU lock): split off,
    /// split with F16 logits, split with F32 logits, each over every chunk (the oracle scores prefill rows), plus the F32-GEMV form and a repeat of split off. The means are printed round-trip, so an
    /// identical double is evidence of identical logits and not of a rounded figure.
    /// </summary>
    [SkippableFact]
    public void Kl_SplitRouterArms()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_ROUTER_AB") == "kl", "set DOTLLM_NEMOCHONK_ROUTER_AB=kl (report-only)");
        using var l = Load();
        var m = l.Model;
        int rows0 = m.SplitRouterRows; var logits0 = m.SplitRouterLogits;
        try
        {
            foreach (string name in new[] { "wiki-c512.kld", "wiki-c4096.kld" })
            {
                var r = Inkling2RealModelTests.LoadKlRefAt(Path.Combine(NemoChonkCpuHostGreedyOracle.OracleDir, name));
                foreach (char a in (Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_ROUTER_AB_ARMS") ?? "OHFGO"))
                {
                    SplitArm(m, a, int.MaxValue);
                    long d0 = m.SplitRouterDispatches;
                    var sw = Stopwatch.StartNew();
                    var (mean, max, top1) = NemoChonkTinyOracleTests.Score(m, r, 512);
                    _output.WriteLine($"{name} {SplitArmName(a)}: mean KL {mean:R}, max {max:R}, top-1 {top1:P3} ({m.SplitRouterDispatches - d0} split routers, {sw.Elapsed.TotalSeconds:F0} s)");
                }
            }
        }
        finally { m.SplitRouterRows = rows0; m.SplitRouterLogits = logits0; }
    }

    /// <summary>
    /// Same-session decode A/B of the #2517 split router on ONE loaded model (report only, <c>DOTLLM_NEMOCHONK_ROUTER_AB=1</c>; hold the GPU lock): split off (the
    /// one-dispatch router), split with F16 logits, split with F32 logits. Arms alternate O H F F H O per round so drift lands on all three, with
    /// <c>DOTLLM_NEMOCHONK_ROUTER_AB_IDLE_S</c> (default 30) seconds idle before every round. <c>DOTLLM_NEMOCHONK_ROUTER_AB_DEPTHS</c> (default "0") lists the context
    /// depths; greedy ids and logit hashes are compared across arms at every depth.
    /// </summary>
    [SkippableFact]
    public void Bench_RouterLevers()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_ROUTER_AB") == "1", "set DOTLLM_NEMOCHONK_ROUTER_AB=1 (report-only bench)");
        using var l = Load();
        var m = l.Model;
        int[] depths = (Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_ROUTER_AB_DEPTHS") ?? "0").Split(',').Select(int.Parse).ToArray();
        int rounds = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_ROUTER_AB_ROUNDS"), out int rr) ? rr : 3;
        int idle = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_ROUTER_AB_IDLE_S"), out int ii) ? ii : 30;
        int rows0 = m.SplitRouterRows; var logits0 = m.SplitRouterLogits;
        try
        {
            foreach (int depth in depths)
            {
                foreach (char a in "OHF") { SplitArm(m, a); DecodeRun(m, depth, 32); }   // warm-up of every arm
                SplitArm(m, 'G');
                var gemv = DecodeRun(m, depth, 128);
                var runs = new Dictionary<char, List<(int[] Ids, ulong Hash, double TokS)>> { ['O'] = [], ['H'] = [], ['F'] = [] };
                for (int r = 0; r < rounds; r++)
                {
                    Thread.Sleep(idle * 1000);
                    foreach (char a in "OHFFHO") { SplitArm(m, a); runs[a].Add(DecodeRun(m, depth, 128)); }
                    _output.WriteLine($"depth {depth} round {r}: " + string.Join("  ", "OHF".Select(a => $"{SplitArmName(a).Trim()} {runs[a][^2].TokS:F2} / {runs[a][^1].TokS:F2}")));
                }
                foreach (char a in "OHF")
                    _output.WriteLine($"depth {depth} {SplitArmName(a)}: tg128 {runs[a].Min(x => x.TokS):F2}-{runs[a].Max(x => x.TokS):F2} tok/s " +
                                      $"(median {runs[a].Select(x => x.TokS).OrderBy(x => x).ElementAt(runs[a].Count / 2):F2}); runs {string.Join(" / ", runs[a].Select(x => x.TokS.ToString("F2")))}; hash {runs[a][0].Hash:X16}");
                int Common(int[] x, int[] y) { int c = 0; while (c < x.Length && x[c] == y[c]) c++; return c; }
                bool stable = "OHF".All(a => runs[a].All(x => x.Hash == runs[a][0].Hash));
                _output.WriteLine($"depth {depth}: every arm's hash is the same in all of its runs: {stable}. vs split off over 128 steps: " +
                                  $"F32 ids {Common(runs['F'][0].Ids, runs['O'][0].Ids)}/128, logits bit-identical {runs['F'][0].Hash == runs['O'][0].Hash}; " +
                                  $"F16 ids {Common(runs['H'][0].Ids, runs['O'][0].Ids)}/128, bit-identical {runs['H'][0].Hash == runs['O'][0].Hash}; " +
                                  $"F32-GEMV ids {Common(gemv.Ids, runs['O'][0].Ids)}/128, bit-identical {gemv.Hash == runs['O'][0].Hash}");
            }
        }
        finally { m.RouteBeforeMixer = true; m.SplitRouterRows = rows0; m.SplitRouterLogits = logits0; }
    }

    /// <summary>
    /// The same three arms as <see cref="Bench_RouterLevers"/>, alternated every 8 decode tokens inside ONE decode (O H F F H O ...), so a drifting box (power-limit
    /// throttling, foreign CPU load) lands on all arms within a quarter of a second. The switches are per-forward recording choices over the same state, so any arm can
    /// continue any other's sequence. Reports ms/token per arm for the first <c>fast</c> tokens and for the rest. Report only: <c>DOTLLM_NEMOCHONK_ROUTER_AB=interleaved</c>;
    /// <c>DOTLLM_NEMOCHONK_ROUTER_AB_DEPTHS</c> sets the prompt depth (first value).
    /// </summary>
    [SkippableFact]
    public void Bench_RouterLevers_Interleaved()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_ROUTER_AB") == "interleaved", "set DOTLLM_NEMOCHONK_ROUTER_AB=interleaved (report-only bench)");
        using var l = Load();
        var m = l.Model;
        int V = m.Config.VocabSize;
        int total = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_ROUTER_AB_TOKENS"), out int tt) ? tt : 1536, fast = 384, block = 8;
        int depth = int.TryParse((Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_ROUTER_AB_DEPTHS") ?? "0").Split(',')[0], out int dd) ? dd : 0;
        const string order = "OHFFHO";
        int rows0 = m.SplitRouterRows; var logits0 = m.SplitRouterLogits;
        try
        {
            int[] prompt = Enumerable.Range(0, Math.Max(16, depth)).Select(i => i == 0 ? 1 : 100 + (i * 37) % 5000).ToArray();
            m.ResetSequenceState();
            int next;
            unsafe
            {
                using var p = m.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, null, lastTokenLogitsOnly: true);
                next = NemoChonkVulkanTests.Argmax(new ReadOnlySpan<float>((void*)p.DataPointer, V));
            }
            var ms = new Dictionary<(char, bool), List<double>> ();
            foreach (char a in "OHF") { ms[(a, true)] = []; ms[(a, false)] = []; }
            for (int j = 0; j < total; j++)
            {
                char a = order[(j / block) % order.Length];
                SplitArm(m, a);
                long t0 = Stopwatch.GetTimestamp();
                using var r = m.Forward([next], [prompt.Length + j], -1, null, lastTokenLogitsOnly: true);
                double dt = (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;
                if (j % block != 0) ms[(a, j < fast)].Add(dt);   // the first token after a switch is dropped (a kernel / descriptor that arm has not used recently)
                unsafe { next = NemoChonkVulkanTests.Argmax(new ReadOnlySpan<float>((void*)r.DataPointer, V)); }
            }
            foreach (bool f in new[] { true, false })
            {
                if (ms[('O', f)].Count == 0) continue;
                double Mean(char a) => ms[(a, f)].Average();
                double Med(char a) => ms[(a, f)].OrderBy(x => x).ElementAt(ms[(a, f)].Count / 2);
                _output.WriteLine($"depth {prompt.Length}, {(f ? $"first {fast} tokens" : $"tokens {fast}..{total}")}: split off {Mean('O'):F2} ms/token (median {Med('O'):F2}, n {ms[('O', f)].Count}), split F16 {Mean('H'):F2} ({Med('H'):F2}), split F32 {Mean('F'):F2} ({Med('F'):F2}); " +
                                  $"F16 / off speed {Mean('O') / Mean('H'):F3}x (median {Med('O') / Med('H'):F3}x), F32 / off {Mean('O') / Mean('F'):F3}x (median {Med('O') / Med('F'):F3}x), F32 / F16 {Mean('H') / Mean('F'):F3}x (median {Med('H') / Med('F'):F3}x); off {1000 / Med('O'):F1} tok/s at the median");
            }
        }
        finally { m.RouteBeforeMixer = true; m.SplitRouterRows = rows0; m.SplitRouterLogits = logits0; }
    }

    /// <summary>
    /// #2571: four sequences decoded as ONE batched forward per step (per-sequence state) against each alone on the model-owned state, on the real model, comparing LOGITS (not only
    /// greedy text): bitwise equality count, max |dlogit|, max KL and argmax flips over 4 x 13 rows. The solo run's greedy tokens are fed to both, so the rows are comparable.
    /// </summary>
    [SkippableFact]
    public void BatchedDecodeRows_LogitsMatchSoloRows_OnTheRealModel()
    {
        using var l = Load();
        var tok = GgufBpeTokenizerFactory.Load(l.File.Metadata);
        string[] texts = ["The capital of France is", "Write a short poem about the sea and the ships that cross it.", "List three uses of a paperclip:", "In the twentieth century, the history of computing"];
        int[][] prompts = [.. texts.Select(t => tok.Encode(t))];
        int V = l.Model.Config.VocabSize, steps = 12;
        var toks = new int[4][]; var solo = new float[4][][];
        for (int s = 0; s < 4; s++)
        {
            l.Model.ResetSequenceState();
            var rows = new List<float[]>(); var ids = new List<int>(prompts[s]);
            using (var r = l.Model.Forward(prompts[s], Enumerable.Range(0, prompts[s].Length).ToArray(), -1, null, lastTokenLogitsOnly: true)) rows.Add(NemoChonkVulkanTests.Rows(r, 1, V));
            for (int i = 0; i < steps; i++)
            {
                int next = NemoChonkVulkanTests.Argmax(rows[^1]); ids.Add(next);
                using var r = l.Model.Forward([next], [ids.Count - 1], -1, null, lastTokenLogitsOnly: true);
                rows.Add(NemoChonkVulkanTests.Rows(r, 1, V));
            }
            toks[s] = [.. ids]; solo[s] = [.. rows];
        }
        l.Model.ResetSequenceState();
        var kv = Enumerable.Range(0, 4).Select(_ => l.Model.CreateKvCacheHandle(1024)).ToArray();
        var st = Enumerable.Range(0, 4).Select(_ => l.Model.CreateSequenceState()!).ToArray();
        try
        {
            var got = Enumerable.Range(0, 4).Select(_ => new List<float[]>()).ToArray();
            for (int s = 0; s < 4; s++)
                using (var r = l.Model.Forward(toks[s].AsSpan(0, prompts[s].Length), Enumerable.Range(0, prompts[s].Length).ToArray(), -1, kv[s], st[s] as DotLLM.Core.Models.ISsmState)) got[s].Add(NemoChonkVulkanTests.Rows(r, r.Shape[0], V)[^V..]);
            long before = l.Model.BatchedForwards;
            for (int i = 0; i < steps; i++)
            {
                var reqs = Enumerable.Range(0, 4).Select(s => new SequenceForwardRequest { TokenIds = toks[s].AsMemory(prompts[s].Length + i, 1), Positions = new[] { prompts[s].Length + i }, KvCache = kv[s], SsmState = st[s] as DotLLM.Core.Models.ISsmState, LastTokenLogitsOnly = true }).ToArray();
                var res = l.Model.ForwardBatch(reqs, -1);
                for (int s = 0; s < 4; s++) { got[s].Add(NemoChonkVulkanTests.Rows(res[s], 1, V)); res[s].Dispose(); }
            }
            Assert.Equal(steps, l.Model.BatchedForwards - before);
            int diff = 0, rowsN = 0, flips = 0; double maxKl = 0; float maxAbs = 0;
            for (int s = 0; s < 4; s++) for (int r = 0; r < solo[s].Length; r++)
            {
                rowsN++; if (!solo[s][r].AsSpan().SequenceEqual(got[s][r])) diff++;
                maxKl = Math.Max(maxKl, NemoChonkVulkanTests.Kl(solo[s][r], got[s][r]));
                if (NemoChonkVulkanTests.Argmax(solo[s][r]) != NemoChonkVulkanTests.Argmax(got[s][r])) flips++;
                for (int v = 0; v < V; v++) maxAbs = Math.Max(maxAbs, Math.Abs(solo[s][r][v] - got[s][r][v]));
            }
            _output.WriteLine($"batched vs solo logits, real model: {diff}/{rowsN} rows differ bitwise, max |dlogit| {maxAbs:E2}, max KL {maxKl:E2}, argmax flips {flips}");
            Assert.Equal(0, flips);
            Assert.True(maxKl < 1e-4, $"max KL {maxKl}");
        }
        finally { foreach (var k in kv) k.Dispose(); foreach (var x in st) x.Dispose(); }
    }

    /// <summary>
    /// #2575: four chat-sized prompts prefilled in ONE packed forward against each prefilled alone, on the real model (the routed experts read the weights once for all of them), then decoded
    /// batched: bitwise equality count, max |dlogit|, max KL and argmax flips over 4 x 7 rows. The solo run's greedy tokens feed both. Also proves the packed forward ran.
    /// </summary>
    [SkippableFact]
    public void BatchedPrefill_LogitsMatchSoloPrefills_OnTheRealModel()
    {
        using var l = Load();
        var tok = GgufBpeTokenizerFactory.Load(l.File.Metadata);
        string[] texts = ["Explain how a transformer language model generates text, briefly, in two sentences.", "Write a short poem about the sea at night and the ships that cross it.",
            "List three differences between TCP and UDP, and say when each one is the better choice.", "What is the capital of Australia, and why was it chosen over Sydney and Melbourne?"];
        int[][] prompts = [.. texts.Select(t => tok.Encode(t))];
        Assert.All(prompts, p => Assert.True(p.Length >= l.Model.PrefillBatchMinTokens, $"prompt of {p.Length} tokens is below the packed minimum {l.Model.PrefillBatchMinTokens}"));
        int V = l.Model.Config.VocabSize, steps = 6;
        var toks = new int[4][]; var solo = new float[4][][];
        for (int s = 0; s < 4; s++)
        {
            l.Model.ResetSequenceState();
            var rows = new List<float[]>(); var ids = new List<int>(prompts[s]);
            using (var r = l.Model.Forward(prompts[s], Enumerable.Range(0, prompts[s].Length).ToArray(), -1, null, lastTokenLogitsOnly: true)) rows.Add(NemoChonkVulkanTests.Rows(r, 1, V));
            for (int i = 0; i < steps; i++)
            {
                int next = NemoChonkVulkanTests.Argmax(rows[^1]); ids.Add(next);
                using var r = l.Model.Forward([next], [ids.Count - 1], -1, null, lastTokenLogitsOnly: true);
                rows.Add(NemoChonkVulkanTests.Rows(r, 1, V));
            }
            toks[s] = [.. ids]; solo[s] = [.. rows];
        }
        l.Model.ResetSequenceState();
        var kv = Enumerable.Range(0, 4).Select(_ => l.Model.CreateKvCacheHandle(1024)).ToArray();
        var st = Enumerable.Range(0, 4).Select(_ => l.Model.CreateSequenceState()!).ToArray();
        try
        {
            var got = Enumerable.Range(0, 4).Select(_ => new List<float[]>()).ToArray();
            long before = l.Model.BatchedPrefillForwards;
            var pre = Enumerable.Range(0, 4).Select(s => new SequenceForwardRequest { TokenIds = toks[s].AsMemory(0, prompts[s].Length), Positions = Enumerable.Range(0, prompts[s].Length).ToArray(), KvCache = kv[s], SsmState = st[s] as DotLLM.Core.Models.ISsmState, LastTokenLogitsOnly = true }).ToList();
            var pres = l.Model.ForwardBatch(pre, -1);
            for (int s = 0; s < 4; s++) { got[s].Add(NemoChonkVulkanTests.Rows(pres[s], 1, V)); pres[s].Dispose(); }
            Assert.Equal(before + 1, l.Model.BatchedPrefillForwards);
            for (int i = 0; i < steps; i++)
            {
                var reqs = Enumerable.Range(0, 4).Select(s => new SequenceForwardRequest { TokenIds = toks[s].AsMemory(prompts[s].Length + i, 1), Positions = new[] { prompts[s].Length + i }, KvCache = kv[s], SsmState = st[s] as DotLLM.Core.Models.ISsmState, LastTokenLogitsOnly = true }).ToList();
                var res = l.Model.ForwardBatch(reqs, -1);
                for (int s = 0; s < 4; s++) { got[s].Add(NemoChonkVulkanTests.Rows(res[s], 1, V)); res[s].Dispose(); }
            }
            int diff = 0, rowsN = 0, flips = 0, prefillDiff = 0; double maxKl = 0; float maxAbs = 0;
            for (int s = 0; s < 4; s++) for (int r = 0; r < solo[s].Length; r++)
            {
                rowsN++; if (!solo[s][r].AsSpan().SequenceEqual(got[s][r])) { diff++; if (r == 0) prefillDiff++; }
                maxKl = Math.Max(maxKl, NemoChonkVulkanTests.Kl(solo[s][r], got[s][r]));
                if (NemoChonkVulkanTests.Argmax(solo[s][r]) != NemoChonkVulkanTests.Argmax(got[s][r])) flips++;
                for (int v = 0; v < V; v++) maxAbs = Math.Max(maxAbs, Math.Abs(solo[s][r][v] - got[s][r][v]));
            }
            _output.WriteLine($"packed prefill (prompts {string.Join("/", prompts.Select(p => p.Length))} tokens) vs solo, real model: {diff}/{rowsN} rows differ bitwise ({prefillDiff} prefill rows), max |dlogit| {maxAbs:E2}, max KL {maxKl:E2}, argmax flips {flips}");
            Assert.Equal(0, diff);
        }
        finally { foreach (var k in kv) k.Dispose(); foreach (var x in st) x.Dispose(); }
    }

    /// <summary>
    /// #2575 review: the last-row logits of a 1,700-token prompt prefilled whole against the same prompt fed in chunks of c on one sequence state, on the real model. The scheduler chunks on the host's
    /// own split (512), so sizes that are multiples of it must be bit-identical; the others (100, 256, 700, ...) are MEASURED and reported: their kernel choice depends on the forward's row count.
    /// </summary>
    [SkippableFact]
    public void ChunkedPrefill_AtHostBoundaries_IsBitIdenticalToWholePrompt_UnalignedSizesMeasured()
    {
        using var l = Load();
        var tok = GgufBpeTokenizerFactory.Load(l.File.Metadata);
        string text = string.Concat(Enumerable.Repeat("The quick brown fox jumps over the lazy dog while the engineers discuss how a transformer generates text, one token at a time, across many layers. ", 200));
        int[] ids = tok.Encode(text);
        Assert.True(ids.Length >= 1700, $"prompt of {ids.Length} tokens");
        ids = ids[..1700];
        int V = l.Model.Config.VocabSize;
        float[] Last(int c)
        {
            l.Model.ResetSequenceState();
            float[] row = [];
            for (int a = 0; a < ids.Length; a += c)
            {
                int n = Math.Min(c, ids.Length - a);
                using var r = l.Model.Forward(ids.AsSpan(a, n), Enumerable.Range(a, n).ToArray(), -1, null, lastTokenLogitsOnly: true);
                row = NemoChonkVulkanTests.Rows(r, 1, V)[..V];
            }
            return row;
        }
        var whole = Last(ids.Length);
        int hostChunk = l.Model.PreferredPrefillChunkTokens;
        var report = new List<string>(); bool alignedOk = true;
        foreach (int c in new[] { 8, 16, 32, 64, 100, 256, 512, 700, 1024 })
        {
            var got = Last(c);
            bool same = whole.AsSpan().SequenceEqual(got);
            float maxAbs = 0; for (int v = 0; v < V; v++) maxAbs = Math.Max(maxAbs, Math.Abs(whole[v] - got[v]));
            report.Add($"{c}{(c % hostChunk == 0 ? " (aligned)" : "")}: {(same ? "bit-identical" : $"DIFFERS max |dlogit| {maxAbs:E2}, KL {NemoChonkVulkanTests.Kl(whole, got):E2}")}");
            if (c % hostChunk == 0 && !same) alignedOk = false;
        }
        _output.WriteLine($"last-row logits, chunked vs whole-prompt prefill (1700 tokens, host chunk {hostChunk}): " + string.Join("; ", report));
        Assert.True(alignedOk, "a chunk that is a multiple of the host split must equal the whole-prompt prefill bitwise");
    }
}
