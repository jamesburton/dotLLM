using System.Diagnostics;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Measurement harness for #2228 on the real Qwen4-35B-A3B (UD-Q4_K_M) on CUDA: (A) host staging of the n-gram (PLE) residual, F32 vs BF16; (B) the LoRA stage-1 tmp, BF16 vs q8_0.
/// These print the data tables; they assert only that the runs happened and the exactness statements that must hold (BF16 staging bit-identical to F32). Opt-in on top of the GPU
/// gate: <c>DOTLLM_GPU_TESTS=1</c> and <c>DOTLLM_Q4E_PRECISION_STUDY=1</c> (each takes minutes on the 12 GB eGPU with the experts on the CPU leg).
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen4Exp35BPrecisionStudyTests(ITestOutputHelper output)
{
    private static void SkipUnlessReady(string file, out string ptx)
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1; set it only while holding the GPU lock (see AGENTS.md)");
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_Q4E_PRECISION_STUDY") == "1", "the #2228 study is opt-in: DOTLLM_Q4E_PRECISION_STUDY=1");
        Q4eCudaEnv.SkipUnlessReady(out ptx);
        Skip.If(Qwen4Exp35BRealModelTests.FindGguf() is null, "Qwen4-35B-A3B UD-Q4_K_M not found");
        Skip.IfNot(File.Exists(Path.Combine(Qwen4Exp35BRealModelTests.OracleDir, file)), $"oracle {file} missing");
    }

    private static string Stats(List<double> v)
    {
        var s = v.OrderBy(x => x).ToList();
        return $"min {s[0]:F1} / med {s[s.Count / 2]:F1} / max {s[^1]:F1}";
    }

    private static float[] Rows(DotLLM.Core.Tensors.ITensor t)
    {
        var a = new float[t.Shape[0] * t.Shape[1]];
        new ReadOnlySpan<float>((void*)t.DataPointer, a.Length).CopyTo(a);
        return a;
    }

    private static int ArgmaxLast(float[] logits, int vocab)
    {
        int o = logits.Length - vocab, a = 0;
        for (int v = 1; v < vocab; v++) if (logits[o + v] > logits[o + a]) a = v;
        return a;
    }

    // ── A: PLE staging ──

    [SkippableFact]
    public void PleStaging_F32_vs_Bf16_RealModel()
    {
        SkipUnlessReady("wiki-c256.kld", out string ptx);
        using var gguf = GgufFile.Open(Qwen4Exp35BRealModelTests.FindGguf()!);
        var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        const int Ctx = 8192;
        var offload = MoeOffloadOptions.WithEnvironmentFallback(new MoeOffloadOptions { ContextTokens = Ctx, ReserveMib = 1024, Log = output.WriteLine });
        var precision = CudaQwen4ExpPrecisionSetting.FromEnvironment();
        using var cuda = CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(gguf, cfg, precision, 0, ptx, offload);
        output.WriteLine($"precision {precision}; placement: {cuda.MoeOffloadSummary ?? "all experts resident"}");
        int vocab = cfg.VocabSize;
        var r = Inkling2RealModelTests.LoadKlRef(Path.Combine(Qwen4Exp35BRealModelTests.OracleDir, "wiki-c256.kld"))!;
        var tokens512 = r.Tokens.AsSpan(0, 512).ToArray();

        // Bytes first, on the fresh model: the BF16 arm alone, then the F32 arm (which adds the F32 copy to the BF16 bounce it keeps).
        var kv0 = cuda.CreateKvCache(1024);
        cuda.PleStageBf16Override = true;
        using (cuda.Forward(tokens512, Enumerable.Range(0, 512).ToArray(), -1, kv0, null, mtpState: null, lastTokenLogitsOnly: true)) { }
        long bytesBf16 = cuda.PleStagingBytes;
        var kv1 = cuda.CreateKvCache(1024);
        cuda.PleStageBf16Override = false;
        using (cuda.Forward(tokens512, Enumerable.Range(0, 512).ToArray(), -1, kv1, null, mtpState: null, lastTokenLogitsOnly: true)) { }
        long bytesF32 = cuda.PleStagingBytes;
        output.WriteLine($"BYTES host staging of the n-gram residual at 512 rows: bf16 arm {bytesBf16 / 1048576.0:F1} MiB; f32 arm {bytesF32 / 1048576.0:F1} MiB (F32 copy {(bytesF32 - bytesBf16) / 1048576.0:F1} MiB + the BF16 bounce)");

        // KL against the llama.cpp CPU oracle, plus a bit-hash of every scored logit row, per arm.
        var arms = new (string Name, bool Bf16)[] { ("f32", false), ("bf16", true) };
        var kl = new Dictionary<string, (Qwen4Exp35BRealModelTests.KlScore C256, Qwen4Exp35BRealModelTests.KlScore K8, ulong H256, ulong H8k)>();
        foreach (var (name, bf16) in arms)
        {
            cuda.PleStageBf16Override = bf16;
            ulong hash = 14695981039346656037UL;
            Qwen4Exp35BRealModelTests.KlScore Run(string file, int chunks, int sub, int ctx)
            {
                DotLLM.Core.Attention.IKvCache? kv = null;
                var sw = Stopwatch.StartNew();
                var s = Qwen4Exp35BRealModelTests.Score((ids, at) =>
                {
                    if (at == 0) kv = cuda.CreateKvCache(ctx);
                    using var t = cuda.Forward(ids, Enumerable.Range(at, ids.Length).ToArray(), -1, kv);
                    var a = Rows(t);
                    foreach (float lv in a.AsSpan(0, Math.Min(a.Length, 4096))) hash = (hash ^ BitConverter.SingleToUInt32Bits(lv)) * 1099511628211UL;
                    return a;
                }, vocab, file, chunks, sub);
                output.WriteLine($"  [{name}] {file}: mean KL {s.MeanKl:E4} max {s.MaxKl:E3} top-1 {s.Top1:P2} over {s.N} positions ({sw.Elapsed.TotalSeconds:F0}s)");
                return s;
            }
            var c = Run("wiki-c256.kld", 4, 32, 256); ulong h1 = hash;
            Qwen4Exp35BRealModelTests.KlScore k8 = default!; ulong h2 = 0;
            if (File.Exists(Path.Combine(Qwen4Exp35BRealModelTests.OracleDir, "wiki-c8192.kld"))) { k8 = Run("wiki-c8192.kld", 1, 128, 8192); h2 = hash; }
            kl[name] = (c, k8, h1, h2);
        }
        var f = kl["f32"]; var b = kl["bf16"];
        output.WriteLine($"KL TABLE (gate {CudaQwen4Exp35BRealModelTests.CudaGateFactor * Qwen4Exp35BRealModelTests.NoiseFloorKl:F4}, noise floor {Qwen4Exp35BRealModelTests.NoiseFloorKl})");
        output.WriteLine($"  wiki-c256  f32 KL {f.C256.MeanKl:E4} top-1 {f.C256.Top1:P2} | bf16 KL {b.C256.MeanKl:E4} top-1 {b.C256.Top1:P2} | argmax identical {f.C256.Argmax.AsSpan().SequenceEqual(b.C256.Argmax)} | logit hash equal {f.H256 == b.H256}");
        if (f.K8 is not null)
            output.WriteLine($"  wiki-8K    f32 KL {f.K8.MeanKl:E4} top-1 {f.K8.Top1:P2} | bf16 KL {b.K8.MeanKl:E4} top-1 {b.K8.Top1:P2} | argmax identical {f.K8.Argmax.AsSpan().SequenceEqual(b.K8.Argmax)}");

        // Greedy identity on three prompts (token ids from distinct oracle chunks, 48 greedy tokens each).
        var prompts = new[] { (Chunk: 0, Len: 24), (Chunk: 3, Len: 48), (Chunk: 5, Len: 96) };
        bool allSame = true;
        foreach (var (chunk, len) in prompts)
        {
            var seqs = new List<int>[2];
            for (int a = 0; a < 2; a++)
            {
                cuda.PleStageBf16Override = arms[a].Bf16;
                var kv = cuda.CreateKvCache(512);
                var ids = r.Tokens.AsSpan(chunk * r.NCtx, len).ToArray();
                var outTok = new List<int>();
                float[] lg;
                using (var t = cuda.Forward(ids, Enumerable.Range(0, len).ToArray(), -1, kv)) lg = Rows(t);
                int next = ArgmaxLast(lg, vocab);
                for (int s = 0; s < 48; s++)
                {
                    outTok.Add(next);
                    using var t = cuda.Forward([next], [len + s], -1, kv);
                    next = ArgmaxLast(Rows(t), vocab);
                }
                seqs[a] = outTok;
            }
            bool same = seqs[0].SequenceEqual(seqs[1]);
            allSame &= same;
            output.WriteLine($"  greedy prompt chunk {chunk} len {len}: 48 tokens identical f32 vs bf16 = {same}");
        }

        // Timing, interleaved A B A B ...: pp512 (one 512-token prefill call) and tg (decode after a 64-token prefill).
        const int Reps = 4;
        var pp = new Dictionary<string, List<double>> { ["f32"] = [], ["bf16"] = [] };
        var tg = new Dictionary<string, List<double>> { ["f32"] = [], ["bf16"] = [] };
        for (int rep = 0; rep < Reps; rep++)
            foreach (var (name, bf16) in rep % 2 == 0 ? arms : arms.Reverse().ToArray())
            {
                cuda.PleStageBf16Override = bf16;
                var kv = cuda.CreateKvCache(1024);
                var sw = Stopwatch.StartNew();
                using (cuda.Forward(tokens512, Enumerable.Range(0, 512).ToArray(), -1, kv, null, mtpState: null, lastTokenLogitsOnly: true)) { }
                if (rep > 0) pp[name].Add(512 / sw.Elapsed.TotalSeconds);   // rep 0 warms the arm pair
                var kv2 = cuda.CreateKvCache(512);
                using (cuda.Forward(tokens512.AsSpan(0, 64).ToArray(), Enumerable.Range(0, 64).ToArray(), -1, kv2, null, mtpState: null, lastTokenLogitsOnly: true)) { }
                sw.Restart();
                const int N = 24;
                for (int s = 0; s < N; s++) using (cuda.Forward([700 + s], [64 + s], -1, kv2)) { }
                if (rep > 0) tg[name].Add(N / sw.Elapsed.TotalSeconds);
            }
        output.WriteLine($"TIMING (interleaved, {Reps - 1} reps after warm-up; framework eGPU shared box)");
        foreach (var (name, _) in arms) output.WriteLine($"  {name}: pp512 {Stats(pp[name])} tok/s | tg {Stats(tg[name])} tok/s");

        Assert.True(f.C256.Argmax.AsSpan().SequenceEqual(b.C256.Argmax), "BF16 staging changed an argmax (it must be bit-identical)");
        Assert.True(allSame, "BF16 staging changed greedy output (it must be bit-identical)");
    }

    // ── B: LoRA stage-1 tmp ──

    private static LoraAdapter SyntheticAdapter(ModelConfig cfg, int rank, float alpha, int seed, List<IDisposable> keep)
    {
        var rng = new Random(seed);
        int hidden = cfg.HiddenSize, nH = cfg.NumAttentionHeads, d = cfg.HeadDim;
        var gdn = cfg.GdnConfig!.Value;
        int convDim = (2 * gdn.NKHead + gdn.NVHead) * gdn.DState, vDim = gdn.NVHead * gdn.DState;
        var sites = new List<(int L, string P, int In, int Out)>();
        for (int l = 0; l < cfg.NumLayers; l++)
        {
            if (cfg.HybridLayout!.LayerKind[l] == HybridLayerKind.GatedDeltaNet)
            {
                sites.Add((l, "in_proj_qkv", hidden, convDim)); sites.Add((l, "in_proj_z", hidden, vDim));
                sites.Add((l, "in_proj_a", hidden, gdn.NVHead)); sites.Add((l, "in_proj_b", hidden, gdn.NVHead)); sites.Add((l, "out_proj", vDim, hidden));
            }
            else
            {
                int kv = cfg.HybridLayout.HeadCountKv[l] * d;
                sites.Add((l, "q_proj", hidden, 2 * nH * d)); sites.Add((l, "k_proj", hidden, kv)); sites.Add((l, "v_proj", hidden, kv)); sites.Add((l, "o_proj", nH * d, hidden));
            }
        }
        var ad = new LoraAdapter("study", rank, alpha, sites.Select(s => s.P).Distinct().ToList());
        float[] R(int n, float s) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(Half)((float)(rng.NextDouble() * 2 - 1) * s); return a; }
        foreach (var (l, p, inD, outD) in sites)
        {
            var A = R(outD * rank, 0.05f); var B = R(rank * inD, 0.5f / MathF.Sqrt(inD));
            nint a = LoraAdapter.AllocAligned(A.Length), b = LoraAdapter.AllocAligned(B.Length);
            A.AsSpan().CopyTo(new Span<float>((void*)a, A.Length)); B.AsSpan().CopyTo(new Span<float>((void*)b, B.Length));
            ad.AddLayerWeights(l, p, new LoraLayerWeights(a, b, inD, outD));
        }
        keep.Add(ad);
        return ad;
    }

    private static double RelL2(float[] want, float[] got)
    {
        double num = 0, den = 0;
        for (int i = 0; i < want.Length; i++) { double d = got[i] - want[i]; num += d * d; den += (double)want[i] * want[i]; }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    [SkippableFact]
    public void LoraStage1Tmp_Bf16_vs_Q8_RealModel()
    {
        SkipUnlessReady("wiki-c256.kld", out string ptx);
        using var gguf = GgufFile.Open(Qwen4Exp35BRealModelTests.FindGguf()!);
        var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var offload = MoeOffloadOptions.WithEnvironmentFallback(new MoeOffloadOptions { ContextTokens = 2048, ReserveMib = 1024, Log = output.WriteLine });
        using var cuda = CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(gguf, cfg, CudaQwen4ExpPrecisionSetting.FromEnvironment(), 0, ptx, offload);
        output.WriteLine($"placement: {cuda.MoeOffloadSummary ?? "all experts resident"}");
        var keep = new List<IDisposable>();
        try
        {
            const int Rank = 16;
            var adapter = SyntheticAdapter(cfg, Rank, alpha: 24f, seed: 11, keep);   // scale 1.5; non-expert sites (attention + Gated-DeltaNet) of every layer
            var r = Inkling2RealModelTests.LoadKlRef(Path.Combine(Qwen4Exp35BRealModelTests.OracleDir, "wiki-c256.kld"))!;
            int[] ids = r.Tokens.AsSpan(0, 128).ToArray();
            int[] pos = Enumerable.Range(0, 128).ToArray();
            float[] Run(ILoraAdapter? ad, CudaMoeLoraHook.TmpStorage? mode)
            {
                cuda.LoraTmpStorageOverride = mode;
                var kv = cuda.CreateKvCache(512);
                using var t = cuda.Forward(ids, pos, -1, kv, ad);
                var pre = Rows(t);
                using var t2 = cuda.Forward([ids[^1]], [128], -1, kv, ad);
                return pre.Concat(Rows(t2)).ToArray();
            }
            var baseline = Run(null, null);
            var f32 = Run(adapter, CudaMoeLoraHook.TmpStorage.F32);
            var effF32 = f32.Zip(baseline, (x, y) => x - y).ToArray();
            output.WriteLine($"adapter: rank {Rank}, non-expert sites of {cfg.NumLayers} layers; effect norm vs logits: {RelL2(baseline, f32):E3} relL2 of the base");
            foreach (var mode in new[] { CudaMoeLoraHook.TmpStorage.Bf16, CudaMoeLoraHook.TmpStorage.Q8_0 })
            {
                var got = Run(adapter, mode);
                var eff = got.Zip(baseline, (x, y) => x - y).ToArray();
                output.WriteLine($"EFFECT {mode}: relL2 of (effect - effect with F32 tmp) / |effect F32| = {RelL2(effF32, eff):E3}; max |logit diff vs F32 tmp| {got.Zip(f32, (x, y) => MathF.Abs(x - y)).Max():E3}");
            }

            // Timing, interleaved: LoRA prefill (128 rows) and decode with the adapter active, BF16 vs q8_0 tmp.
            const int Reps = 3;
            var arms = new[] { CudaMoeLoraHook.TmpStorage.Bf16, CudaMoeLoraHook.TmpStorage.Q8_0 };
            var pp = arms.ToDictionary(a => a, _ => new List<double>());
            var tg = arms.ToDictionary(a => a, _ => new List<double>());
            for (int rep = 0; rep <= Reps; rep++)
                foreach (var mode in rep % 2 == 0 ? arms : arms.Reverse().ToArray())
                {
                    cuda.LoraTmpStorageOverride = mode;
                    var kv = cuda.CreateKvCache(512);
                    var sw = Stopwatch.StartNew();
                    using (cuda.Forward(ids, pos, -1, kv, adapter)) { }
                    double ppRate = 128 / sw.Elapsed.TotalSeconds;
                    sw.Restart();
                    const int N = 8;
                    for (int s = 0; s < N; s++) using (cuda.Forward([700 + s], [128 + s], -1, kv, adapter)) { }
                    double tgRate = N / sw.Elapsed.TotalSeconds;
                    if (rep > 0) { pp[mode].Add(ppRate); tg[mode].Add(tgRate); }
                }
            output.WriteLine($"LORA TIMING (adapter active, interleaved, {Reps} reps after warm-up; per-expert MoE loop is forced while an adapter is active)");
            foreach (var mode in arms) output.WriteLine($"  {mode}: prefill128 {Stats(pp[mode])} tok/s | decode {Stats(tg[mode])} tok/s");
            cuda.LoraTmpStorageOverride = null;
        }
        finally { for (int i = keep.Count - 1; i >= 0; i--) keep[i].Dispose(); }
    }

    /// <summary>The stage-1 + stage-2 kernel pair at the real model's LoRA shapes: BF16 tmp vs q8_0 tmp, microseconds per site call, and the tmp bytes.</summary>
    [SkippableFact]
    public void LoraKernelPair_Bf16_vs_Q8_AtRealShapes()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1");
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_Q4E_PRECISION_STUDY") == "1", "opt-in: DOTLLM_Q4E_PRECISION_STUDY=1");
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var k = new CudaKernels(ptx);
        Skip.IfNot(k.HasLoraDeltaF16 && k.HasLoraDeltaQ8, "lora kernels not loaded");
        var rng = new Random(3);
        nint Dev(long bytes) { CudaDriverApi.cuMemAlloc_v2(out nint p, (nuint)bytes).ThrowOnError(); CudaDriverApi.cuMemsetD8_v2(p, 0x3c, (nuint)bytes).ThrowOnError(); return p; }
        var shapes = new (string Name, int In, int Out)[] { ("q_proj", 2048, 8192), ("o_proj", 4096, 2048), ("in_proj_qkv", 2048, 8192), ("expert gate/up", 2048, 512), ("expert down", 512, 2048) };
        output.WriteLine("KERNEL PAIR (us per site call, min of 5 blocks of 50 launches) and stage-1 tmp bytes");
        output.WriteLine("  site            rows rank |   BF16 us    q8_0 us   ratio | tmp BF16 B   tmp q8_0 B");
        foreach (var (name, inD, outD) in shapes)
            foreach (int rank in new[] { 16, 64 })
                foreach (int rows in new[] { 1, 8, 512 })
                {
                    nint x = Dev((long)rows * inD * 4), y = Dev((long)rows * outD * 4), a = Dev((long)outD * rank * 2), b = Dev((long)rank * inD * 2);
                    long bfBytes = (long)rows * rank * 2, q8Bytes = CudaKernels.LoraQ8TmpBytes(rows, rank);
                    nint tbf = Dev(bfBytes), tq = Dev(q8Bytes);
                    double Time(Action launch)
                    {
                        for (int i = 0; i < 10; i++) launch();
                        stream.Synchronize();
                        double best = double.MaxValue;
                        for (int blk = 0; blk < 5; blk++)
                        {
                            var sw = Stopwatch.StartNew();
                            for (int i = 0; i < 50; i++) launch();
                            stream.Synchronize();
                            best = Math.Min(best, sw.Elapsed.TotalMilliseconds * 1000 / 50);
                        }
                        return best;
                    }
                    double bf = Time(() => k.LaunchLoraDeltaF16(x, b, a, tbf, y, rows, inD, outD, rank, 1.5f, stream.Handle, rank, true));
                    double q8 = Time(() => k.LaunchLoraDeltaQ8(x, b, a, tq, y, rows, inD, outD, rank, 1.5f, stream.Handle));
                    output.WriteLine($"  {name,-15} {rows,4} {rank,4} | {bf,9:F1} {q8,10:F1} {q8 / bf,7:F2}x | {bfBytes,10} {q8Bytes,12}");
                    foreach (nint p in new[] { x, y, a, b, tbf, tq }) CudaDriverApi.cuMemFree_v2(p);
                }
    }
}
