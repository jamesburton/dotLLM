using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>
/// #2239 P1 / #2254: the K/V storage formats of the Vulkan qwen4exp host scored against the llama.cpp CPU oracle (whose own cache is F16) in ONE process and
/// one model load, so every arm sees the same weights, kernels and per-process speed state. Arms: F32 (the pre-P1 default, control), F16 (the default since
/// P1), F16 with one gather KV split (a pure summation-order change: the noise band the F16-vs-F32 delta must be compared with, #898) and Q8_0.
/// Datasets: wiki-c256 (8 x 256, 32-row forwards), the 8K chunk in 128-row forwards (QSA selects past 2051 tokens) and the same chunk in 512-row
/// forwards (the pp512 geometry). Heavy: a 35 GB model, ~1 h for every arm; <c>DOTLLM_Q4E_KV_ARMS</c> (comma list of the arms in <see cref="Arm"/>, plus the TurboQuant arms tq8, tq4 and the mutant controls tq8mutd and tq8mutc, a fresh model each, #2299) and
/// <c>DOTLLM_Q4E_KV_SETS</c> (c256, 8k, 8k512) narrow it.
/// </summary>
[Collection(QwenMoeVulkanSwitchCollection.Name)]
public sealed class Qwen4Exp35BKvFormatTests
{
    /// <summary>
    /// Sets the switches of one arm: <c>f32</c> (dense F32 kernels), <c>f16g</c> (F16 cache, gather kernel for every dense query: the pre-P1 F16 path),
    /// <c>f16s1</c> (as f16g with one KV split: inert at 32-row forwards, kept for the sparse half), <c>f16</c> (F16 cache, dense flash kernel default: plain
    /// f16 QK^T, 16-key tiles), <c>f16t32</c> (as f16 with 32-key tiles: a tiling / summation-order change, the dense kernel's noise band), <c>f16sp</c> (dense
    /// flash with the hd256 hi/lo Q split, 16-key tiles: the precision probe arm), <c>q8_0</c> (Q8_0 cache, dense flash default), <c>q8sp</c> (Q8_0, split).
    /// </summary>
    internal static void Arm(string arm)
    {
        VulkanQwen4ExpTransformerModel.KvStorage = VulkanQwen4ExpTransformerModel.ParseKvStorage(arm.StartsWith("f16") ? "f16" : arm.StartsWith("q8") ? "q8_0" : arm);
        VulkanQwen4ExpQsa.SplitsOverride = arm == "f16s1" ? 1 : 0;
        DotLLM.Vulkan.Kernels.Qwen4ExpQsaKernels.DenseFlash = arm switch { "f16g" or "f16s1" => 0, "f16sp" => 2, "f16t32" => 4, "q8sp" => 2, _ => 1 };
    }

    // #2299 M1a: TurboQuant arms "tq8" / "tq4" (MSE stage, in place, the default seed of KvCacheConfig) and the mutant controls tq8mutd (invSqrtD x2) and tq8mutc (centroids x0.25).
    private const ulong TqSeed = 0x5DEECE66DUL;
    private const double TqSanityBound = 0.10;
    private static bool IsTq(string arm) => arm.StartsWith("tq", StringComparison.Ordinal);
    private static int TqBits(string arm) => arm[2] - '0';

    private readonly ITestOutputHelper _output;
    public Qwen4Exp35BKvFormatTests(ITestOutputHelper output) => _output = output;

    private static unsafe float[] Rows(ITensor t, int rows, int vocab)
    {
        var a = new float[rows * vocab];
        new ReadOnlySpan<float>((void*)t.DataPointer, a.Length).CopyTo(a);
        return a;
    }

    private static string[] List(string env, string dflt)
        => (Environment.GetEnvironmentVariable(env) ?? dflt).Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

    [SkippableFact]
    [Trait("Category", "GPU")]
    public void Vulkan_Kl_PerKvFormat_SameProcess_AllWithinTheGate()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1 (hold the GPU lock)");
        string? gguf = Qwen4Exp35BRealModelTests.FindGguf();
        Skip.If(gguf is null, "Qwen4-35B-A3B UD-Q4_K_M not in the HF cache");
        Skip.IfNot(File.Exists(Path.Combine(Qwen4Exp35BRealModelTests.OracleDir, "wiki-c256.kld")), "oracle missing");
        Skip.IfNot(VulkanDevice.IsAvailable(), "no Vulkan device");

        var arms = List("DOTLLM_Q4E_KV_ARMS", "f32,f16g,f16,f16t32,f16sp,q8_0");
        var sets = List("DOTLLM_Q4E_KV_SETS", "c256,8k,8k512");
        string spvDir = Path.Combine(AppContext.BaseDirectory, "spv");
        using var ggufFile = GgufFile.Open(gguf!);
        var cfg = GgufModelConfigExtractor.Extract(ggufFile.Metadata);
        var oldKv = VulkanQwen4ExpTransformerModel.KvStorage;
        int oldSplits = VulkanQwen4ExpQsa.SplitsOverride, oldDense = DotLLM.Vulkan.Kernels.Qwen4ExpQsaKernels.DenseFlash;
        using var device = VulkanDevice.Create();
        double gate = Qwen4Exp35BRealModelTests.VulkanGateFactor * Qwen4Exp35BRealModelTests.NoiseFloorKl;
        var failures = new List<string>();
        var table = new List<string>();

        void RunArm(VulkanQwen4ExpTransformerModel vk, string arm, bool tq)
        {
            long perToken, kvOnly;
            if (tq)
            {
                var layout = new DotLLM.Core.Attention.TurboQuantLayout(cfg.HeadDim, cfg.NumKvHeads, TqBits(arm), DotLLM.Core.Attention.TurboQuantLayout.DefaultNorm);
                perToken = vk.InstanceKvBytesPerToken;
                kvOnly = Qwen4ExpResidencyPlan.KvBytes(cfg, 4096, VulkanQwen4ExpTransformerModel.KvElementBytes(VulkanKvStorage.Tq, layout)) / 4096;
                Assert.Equal(VulkanKvStorage.Tq, vk.InstanceKvStorage);
            }
            else
            {
                Arm(arm);
                vk.RebuildDefaultStateForTest();
                Assert.Equal(VulkanQwen4ExpTransformerModel.KvStorage, vk.DefaultStateKvStorage);
                perToken = VulkanQwen4ExpTransformerModel.KvBytesPerToken(cfg);
                kvOnly = Qwen4ExpResidencyPlan.KvBytes(cfg, 4096, VulkanQwen4ExpTransformerModel.KvElementBytes(VulkanQwen4ExpTransformerModel.KvStorage)) / 4096;
            }
            foreach (string set in sets)
            {
                (string file, int chunks, int sub) = set switch
                {
                    "c256" => ("wiki-c256.kld", int.MaxValue, 32),
                    "8k" => ("wiki-c8192.kld", 1, 128),
                    "8k512" => ("wiki-c8192.kld", 1, 512),
                    _ => throw new ArgumentException($"unknown set {set}"),
                };
                if (!File.Exists(Path.Combine(Qwen4Exp35BRealModelTests.OracleDir, file))) { _output.WriteLine($"{arm}/{set}: oracle {file} missing, skipped"); continue; }
                var sw = System.Diagnostics.Stopwatch.StartNew();
                // Routing guard (the "QSA mask ignored" mutant): the dense flash kernel may serve exactly the QSA-layer recordings of forwards that end
                // at or below the dense limit; a forward that reaches the sparse regime must keep the indexer's selection (gather kernel).
                // Not applied to TurboQuant arms (their dense twin is a different dispatch; the sparse gather is exercised by the 8k set).
                long dense0 = vk.Qsa.QsaKernels.DenseFlashDispatches, expectDense = 0;
                int qsaLayers = vk.Qsa.Ordinal.Count(o => o >= 0);
                bool denseOn = !tq && VulkanQwen4ExpTransformerModel.KvStorage != VulkanKvStorage.F32 && DotLLM.Vulkan.Kernels.Qwen4ExpQsaKernels.DenseFlash > 0;
                var s = Qwen4Exp35BRealModelTests.Score((ids, at) =>
                {
                    if (at == 0) vk.ResetSequenceState();
                    if (denseOn && ids.Length >= DotLLM.Vulkan.Kernels.Qwen4ExpQsaKernels.DenseFlashMinQueries && at + ids.Length <= vk.Qsa.DenseLimit) expectDense += qsaLayers;
                    using var t = vk.Forward(ids, Enumerable.Range(at, ids.Length).ToArray(), -1);
                    return Rows(t, ids.Length, cfg.VocabSize);
                }, cfg.VocabSize, file, chunks, sub);
                long denseRan = vk.Qsa.QsaKernels.DenseFlashDispatches - dense0;
                if (!tq && denseRan != expectDense) failures.Add($"{arm}/{set}: dense flash ran {denseRan} times, expected {expectDense} (routing past the QSA dense limit?)");
                string line = $"| {arm} | {set} | {s.MeanKl:F5} | {s.MaxKl:F3} | {s.Top1:P2} | {s.N} | {kvOnly} | {perToken} | {sw.Elapsed.TotalSeconds:F0}s |";
                table.Add(line);
                _output.WriteLine(line);
                // tq8 is gated like every other format. tq4 ships opt-in with a warning whatever it measures (user decision D7, #2299): it is REPORTED, and only
                // finiteness plus a loose sanity bound is asserted so a broken codec still fails. The tq8mut* arms are mutant controls, reported only: tq8mutd (invSqrtD x 2) and tq8mutc (centroids x 0.25, forces clipping) are real corruptions the tq8 gate must be shown to see. A CPU simulation showed a consistent centroid scale of x1.25 and a V-sign swap are self-consistent and reconstruct fine, so they are NOT mutants.
                if (arm.StartsWith("tq8mut", StringComparison.Ordinal)) continue;
                double bound = arm == "tq4" ? TqSanityBound : gate;
                if (!double.IsFinite(s.MeanKl) || s.MeanKl >= bound) failures.Add($"{arm}/{set}: mean KL {s.MeanKl:E3} >= bound {bound:E3}");
                if (arm != "tq4" && s.Top1 <= 0.9) failures.Add($"{arm}/{set}: top-1 {s.Top1:P1}");
            }
        }

        try
        {
            var plain = arms.Where(a => !IsTq(a)).ToArray();
            if (plain.Length > 0)
            {
                using var vk = VulkanQwen4ExpTransformerModel.BuildFromGguf(device, ggufFile, cfg, spvDir);
                Assert.True(vk.TrySetAllRowLogitsLimit(512), "all-row logits of a 512-row sub-chunk");
                foreach (string arm in plain) RunArm(vk, arm, tq: false);
            }
            // TurboQuant arms: a fresh model per arm, sized for its bit width. The format cannot change once a state or forward is live, and the plain
            // model above is disposed first so two 35 GB loads never coexist.
            foreach (string arm in arms.Where(IsTq))
            {
                int bits = TqBits(arm);
                using var vk = VulkanQwen4ExpTransformerModel.BuildFromGguf(device, ggufFile, cfg, spvDir, bits);
                Assert.True(vk.TrySetAllRowLogitsLimit(512), "all-row logits of a 512-row sub-chunk");
                var k = new DotLLM.Engine.KvCache.Codecs.TurboQuantCodec(cfg.HeadDim, bits, TqSeed);
                var v = new DotLLM.Engine.KvCache.Codecs.TurboQuantCodec(cfg.HeadDim, bits, TqSeed ^ DotLLM.Engine.KvCache.Codecs.TurboQuantCodec.VSeedMask);
                // Mutant controls (see the assertion comment above): a gate that cannot see them is not a gate.
                bool mutD = arm == "tq8mutd", mutC = arm == "tq8mutc";
                var signsV = v.RotationSigns;
                var cents = mutC ? k.Centroids.ToArray().Select(c => c * 0.25f).ToArray() : k.Centroids.ToArray();
                Assert.True(vk.TryUseInPlaceTurboQuantKv(k.MseBits, cents, k.RotationSigns, signsV, mutD ? k.InvSqrtD * 2f : k.InvSqrtD, seed: TqSeed), "TurboQuant in place on this host");
                RunArm(vk, arm, tq: true);
            }
        }
        finally
        {
            VulkanQwen4ExpTransformerModel.KvStorage = oldKv;
            VulkanQwen4ExpQsa.SplitsOverride = oldSplits;
            DotLLM.Vulkan.Kernels.Qwen4ExpQsaKernels.DenseFlash = oldDense;
        }
        _output.WriteLine("| arm | set | mean KL | max KL | top-1 | n | K/V B/token | K/V+indexer B/token | time |");
        foreach (var l in table) _output.WriteLine(l);
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    /// <summary>
    /// Greedy text (G3) per K/V format: the first 96 tokens of each of 8 wiki-c256 chunks as the prompt (one prefill forward), then 32 greedy single-row decode
    /// steps (the decode path: gather kernel on a narrow cache, dense split-KV on F32). Reports each arm's first divergence from F32 and from the F16 default.
    /// The CONTROL is the F16 default against its own 32-key-tile twin (a tiling / summation-order change only): on this chaotic model (#909, #2229) such a
    /// change already flips near-tie tokens within a few steps, so greedy identity cannot be required. The assertion is relative: no narrow arm may diverge
    /// from F32 on average more than twice as early as the control pair diverges from itself.
    /// DIAGNOSTIC, not a gate (no pass/fail claim): the relative rule it used to assert (<c>d * 2 &gt;= control</c>) was never shown to fail against a wrong
    /// implementation, and on a chaotic model a rounding bias (e.g. truncating F16 converts, #2246) moves the divergence by less than its spread. The correctness
    /// gates are the KL tests above (<c>&lt; 0.0389</c>); this one reports divergence points for a human to read.
    /// </summary>
    [SkippableFact]
    [Trait("Category", "GPU")]
    [Trait("Kind", "Diagnostic")]
    public void Vulkan_GreedyText_PerKvFormat_SameProcess_Diagnostic()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1 (hold the GPU lock)");
        string? gguf = Qwen4Exp35BRealModelTests.FindGguf();
        Skip.If(gguf is null, "Qwen4-35B-A3B UD-Q4_K_M not in the HF cache");
        string kld = Path.Combine(Qwen4Exp35BRealModelTests.OracleDir, "wiki-c256.kld");
        Skip.IfNot(File.Exists(kld), "oracle missing");
        Skip.IfNot(VulkanDevice.IsAvailable(), "no Vulkan device");
        var arms = new[] { "f32", "f16g", "f16", "f16t32", "q8_0" };
        int oldDense = DotLLM.Vulkan.Kernels.Qwen4ExpQsaKernels.DenseFlash;
        var r = Inkling2RealModelTests.LoadKlRef(kld)!;
        string spvDir = Path.Combine(AppContext.BaseDirectory, "spv");
        using var ggufFile = GgufFile.Open(gguf!);
        var cfg = GgufModelConfigExtractor.Extract(ggufFile.Metadata);
        var oldKv = VulkanQwen4ExpTransformerModel.KvStorage;
        using var device = VulkanDevice.Create();
        using var vk = VulkanQwen4ExpTransformerModel.BuildFromGguf(device, ggufFile, cfg, spvDir);
        const int Prompt = 96, Gen = 32, Prompts = 8;
        var outputs = new Dictionary<string, int[][]>();
        try
        {
            foreach (string arm in arms)
            {
                Arm(arm);
                vk.RebuildDefaultStateForTest();
                var gens = new int[Prompts][];
                for (int p = 0; p < Prompts; p++)
                {
                    vk.ResetSequenceState();
                    var ids = r.Tokens.AsSpan(p * r.NCtx, Prompt).ToArray();
                    var gen = new int[Gen];
                    int next;
                    using (var t = vk.Forward(ids, Enumerable.Range(0, Prompt).ToArray(), -1)) next = ArgmaxLast(t, Prompt, cfg.VocabSize);
                    for (int g = 0; g < Gen; g++)
                    {
                        gen[g] = next;
                        using var t = vk.Forward([next], [Prompt + g], -1);
                        next = ArgmaxLast(t, 1, cfg.VocabSize);
                    }
                    gens[p] = gen;
                }
                outputs[arm] = gens;
            }
        }
        finally { VulkanQwen4ExpTransformerModel.KvStorage = oldKv; DotLLM.Vulkan.Kernels.Qwen4ExpQsaKernels.DenseFlash = oldDense; }
        double MeanDivergence(string x, string y)
        {
            double sum = 0;
            for (int p = 0; p < Prompts; p++)
            {
                int d = 0; while (d < Gen && outputs[x][p][d] == outputs[y][p][d]) d++;
                sum += d;
                _output.WriteLine($"{x} vs {y}, prompt {p}: {(d == Gen ? "identical over " + Gen : "first divergence at generated token " + d)}");
            }
            _output.WriteLine($"{x} vs {y}: mean first divergence {sum / Prompts:F1} of {Gen}");
            return sum / Prompts;
        }
        double control = MeanDivergence("f16", "f16t32");
        foreach (string arm in new[] { "f16g", "f16", "q8_0" })
        {
            double d = MeanDivergence(arm, "f32");
            _output.WriteLine($"{arm}: diverges from F32 after {d:F1} tokens on average; tiling control {control:F1} (diagnostic: ratio {d / Math.Max(control, 1e-9):F2}, no pass/fail claim)");
        }
        MeanDivergence("q8_0", "f16");
    }

    private static unsafe int ArgmaxLast(ITensor t, int rows, int vocab)
    {
        // Forward returns either every row or only the last one (all-row logits limit); take the last row either way.
        int n = (int)(t.Shape.ElementCount / vocab);
        Assert.True(n == 1 || n == rows);
        var row = new ReadOnlySpan<float>((void*)t.DataPointer, n * vocab).Slice((n - 1) * vocab, vocab);
        int a = 0; for (int v = 1; v < vocab; v++) if (row[v] > row[a]) a = v;
        return a;
    }
}
