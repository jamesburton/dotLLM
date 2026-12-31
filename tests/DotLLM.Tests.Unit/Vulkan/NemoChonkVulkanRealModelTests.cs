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

    /// <summary>
    /// Same-session decode A/B of the #2517 router levers on ONE loaded model (report only, <c>DOTLLM_NEMOCHONK_ROUTER_AB=1</c>; hold the GPU lock): late router (the pre-#2517-lever
    /// order), early router (router before the mixer), early + split router (F16 logits between two dispatches). Arms alternate L E S S E L per round so drift lands on all three.
    /// <c>DOTLLM_NEMOCHONK_ROUTER_AB_DEPTHS</c> (default "0") lists the context depths; greedy ids and logit hashes are compared across arms at every depth.
    /// </summary>
    [SkippableFact]
    public void Bench_RouterLevers()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_ROUTER_AB") == "1", "set DOTLLM_NEMOCHONK_ROUTER_AB=1 (report-only bench)");
        using var l = Load();
        var m = l.Model;
        int[] depths = (Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_ROUTER_AB_DEPTHS") ?? "0").Split(',').Select(int.Parse).ToArray();
        int rounds = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_ROUTER_AB_ROUNDS"), out int rr) ? rr : 3;
        void Arm(char a) { m.RouteBeforeMixer = a != 'L'; m.SplitRouterRows = a == 'S' ? 8 : 0; }
        try
        {
            foreach (int depth in depths)
            {
                foreach (char a in "LES") { Arm(a); DecodeRun(m, depth, 32); }   // warm-up of every arm
                var runs = new Dictionary<char, List<(int[] Ids, ulong Hash, double TokS)>> { ['L'] = [], ['E'] = [], ['S'] = [] };
                for (int r = 0; r < rounds; r++)
                    foreach (char a in "LESSEL") { Arm(a); runs[a].Add(DecodeRun(m, depth, 128)); }
                foreach (char a in "LES")
                    _output.WriteLine($"depth {depth} {(a == 'L' ? "late router      " : a == 'E' ? "early router     " : "early + split F16")}: tg128 {runs[a].Min(x => x.TokS):F2}-{runs[a].Max(x => x.TokS):F2} tok/s " +
                                      $"(median {runs[a].Select(x => x.TokS).OrderBy(x => x).ElementAt(runs[a].Count / 2):F2}); runs {string.Join(" / ", runs[a].Select(x => x.TokS.ToString("F2")))}; hash {runs[a][0].Hash:X16}");
                bool le = runs['L'].Concat(runs['E']).All(x => x.Hash == runs['L'][0].Hash);
                int common = 0; while (common < 128 && runs['S'][0].Ids[common] == runs['E'][0].Ids[common]) common++;
                _output.WriteLine($"depth {depth}: late vs early logits bit-identical over 128 steps in every run: {le}; split vs early greedy ids identical for {common}/128 steps, logits bit-identical: {runs['S'][0].Hash == runs['E'][0].Hash}");
                Assert.True(le, "router-before-mixer changed a logit bit");
            }
        }
        finally { m.RouteBeforeMixer = true; m.SplitRouterRows = 0; }
    }
    /// <summary>
    /// The same three arms as <see cref="Bench_RouterLevers"/>, alternated every 8 decode tokens inside ONE decode (L E S S E L ...), so a drifting box (power-limit throttling,
    /// foreign CPU load) lands on all arms within a quarter of a second. The switches are per-forward recording choices over the same state, so any arm can continue any other's
    /// sequence. Reports ms/token per arm for the first <c>fast</c> tokens and for the rest. Report only: <c>DOTLLM_NEMOCHONK_ROUTER_AB=interleaved</c>.
    /// </summary>
    [SkippableFact]
    public void Bench_RouterLevers_Interleaved()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_ROUTER_AB") == "interleaved", "set DOTLLM_NEMOCHONK_ROUTER_AB=interleaved (report-only bench)");
        using var l = Load();
        var m = l.Model;
        int V = m.Config.VocabSize;
        int total = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_ROUTER_AB_TOKENS"), out int tt) ? tt : 1536, fast = 384, block = 8;
        const string order = "LESSEL";
        void Arm(char a) { m.RouteBeforeMixer = a != 'L'; m.SplitRouterRows = a == 'S' ? 8 : 0; }
        try
        {
            int[] prompt = Enumerable.Range(0, 16).Select(i => i == 0 ? 1 : 100 + (i * 37) % 5000).ToArray();
            m.ResetSequenceState();
            int next;
            unsafe
            {
                using var p = m.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, null, lastTokenLogitsOnly: true);
                next = NemoChonkVulkanTests.Argmax(new ReadOnlySpan<float>((void*)p.DataPointer, V));
            }
            var ms = new Dictionary<(char, bool), List<double>> ();
            foreach (char a in "LES") { ms[(a, true)] = []; ms[(a, false)] = []; }
            for (int j = 0; j < total; j++)
            {
                char a = order[(j / block) % order.Length];
                Arm(a);
                long t0 = Stopwatch.GetTimestamp();
                using var r = m.Forward([next], [prompt.Length + j], -1, null, lastTokenLogitsOnly: true);
                double dt = (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;
                if (j % block != 0) ms[(a, j < fast)].Add(dt);   // the first token after a switch is dropped (a kernel / descriptor that arm has not used recently)
                unsafe { next = NemoChonkVulkanTests.Argmax(new ReadOnlySpan<float>((void*)r.DataPointer, V)); }
            }
            foreach (bool f in new[] { true, false })
            {
                double Mean(char a) => ms[(a, f)].Average();
                double Med(char a) => ms[(a, f)].OrderBy(x => x).ElementAt(ms[(a, f)].Count / 2);
                _output.WriteLine($"{(f ? $"first {fast} tokens" : $"tokens {fast}..{total}")}: late {Mean('L'):F2} ms/token (median {Med('L'):F2}, n {ms[('L', f)].Count}), early {Mean('E'):F2} ({Med('E'):F2}), early + split F16 {Mean('S'):F2} ({Med('S'):F2}); " +
                                  $"early / late speed {Mean('L') / Mean('E'):F3}x (median {Med('L') / Med('E'):F3}x), split / early {Mean('E') / Mean('S'):F3}x (median {Med('E') / Med('S'):F3}x); late {1000 / Mean('L'):F1} tok/s");
            }
        }
        finally { m.RouteBeforeMixer = true; m.SplitRouterRows = 0; }
    }
}
