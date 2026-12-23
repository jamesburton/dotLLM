using DotLLM.Core.Configuration;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.NemoChonk;

/// <summary>
/// Op-level oracle for the nemochonk CPU host (#2466): a tiny random-weight nemochonk GGUF (<c>generate_nemochonk_tiny.py</c>) scored against llama.cpp
/// master's CPU <c>llama-perplexity --kl-divergence-base</c> on the same file. The tiny model makes every op observable where the real file cannot:
/// non-diagonal hyper-connection mixes, an indexer top_k of 8 (fires inside a 64-token chunk), FFN pre-activations large enough for the relu^2 clamp to bind,
/// MXFP4 experts. Every mutant (<see cref="NemoChonkKernelMutant"/>, <see cref="NemoChonkModelMutant"/>) must push KL well past the clean figure.
/// Skipped unless <c>~/.dotllm/test-cache/nemochonk-tiny/</c> holds the GGUF and <c>tiny-c64.kld</c> (or <c>DOTLLM_NEMOCHONK_TINY_DIR</c>).
/// </summary>
public sealed class NemoChonkTinyOracleTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkTinyOracleTests(ITestOutputHelper output) => _output = output;

    /// <summary>Clean KL gate: the tiny model's logits are peaked (the oracle PPL is ~1e13), so remaining differences are Q8_0-activation rounding in llama.cpp.</summary>
    private const double CleanGate = 0.02;

    /// <summary>A mutant must at least quadruple the clean gate.</summary>
    private const double MutantFloor = 4 * CleanGate;

    private static string Dir => Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_TINY_DIR")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "nemochonk-tiny");

    private static (GgufFile File, NemoChonkTransformerModel Model, Inkling2RealModelTests.KlRef Ref) Open()
    {
        string gguf = Path.Combine(Dir, "nemochonk-tiny.gguf"), kld = Path.Combine(Dir, "tiny-c64.kld");
        Skip.IfNot(File.Exists(gguf) && File.Exists(kld), $"tiny nemochonk oracle not generated ({Dir}); see generate_nemochonk_tiny.py");
        var file = GgufFile.Open(gguf);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var model = NemoChonkTransformerModel.LoadFromGguf(file, cfg, ThreadingConfig.Auto);
        return (file, model, Inkling2RealModelTests.LoadKlRefAt(kld));
    }

    private static unsafe float[] Logits(NemoChonkTransformerModel model, int[] ids, int sub)
    {
        int V = model.Config.VocabSize;
        var got = new float[ids.Length * V];
        model.ResetSequenceState();
        for (int at = 0; at < ids.Length; at += sub)
        {
            int len = Math.Min(sub, ids.Length - at);
            using var part = model.Forward(ids.AsSpan(at, len), Enumerable.Range(at, len).ToArray(), -1);
            new ReadOnlySpan<float>((void*)part.DataPointer, len * V).CopyTo(got.AsSpan(at * V));
        }
        return got;
    }

    private static (double Mean, double Max, double Top1) Score(NemoChonkTransformerModel model, Inkling2RealModelTests.KlRef r, int sub)
    {
        int first = r.NCtx / 2, nScored = r.NCtx - 1 - first, V = model.Config.VocabSize;
        double sum = 0, max = 0; int top = 0, n = 0;
        for (int chunk = 0; chunk < r.NChunk; chunk++)
        {
            var rows = Inkling2RealModelTests.ReadChunk(r, chunk);
            var got = Logits(model, r.Tokens.AsSpan(chunk * r.NCtx, r.NCtx).ToArray(), sub);
            for (int i = 0; i < nScored; i++)
            {
                var (kl, same) = Inkling2RealModelTests.Kl(rows[i], got.AsSpan((first + i) * V, V));
                sum += kl; max = Math.Max(max, kl); if (same) top++; n++;
            }
        }
        return (sum / n, max, (double)top / n);
    }

    [SkippableFact]
    public void Tiny_MatchesLlamaCppCpu_Kl()
    {
        var (file, model, r) = Open();
        using (file) using (model)
        {
            Assert.Equal(64, r.NCtx);
            foreach (int sub in new[] { 64, 20, 1 })
            {
                var (mean, max, top1) = Score(model, r, sub);
                _output.WriteLine($"sub-chunk {sub}: mean KL {mean:E3}, max {max:E3}, top-1 {top1:P1}");
                Assert.True(mean <= CleanGate, $"sub-chunk {sub}: mean KL {mean:E3} > {CleanGate}");
            }
        }
    }

    /// <summary>Chunked prefill must reproduce single-shot prefill: the conv/SSM state and the KV / indexer-K caches carry across calls.</summary>
    [SkippableFact]
    public void ChunkedPrefill_EqualsSingleShot()
    {
        var (file, model, r) = Open();
        using (file) using (model)
        {
            int[] ids = r.Tokens.AsSpan(0, r.NCtx).ToArray();
            var a = Logits(model, ids, ids.Length);
            var b = Logits(model, ids, 7);
            double maxAbs = 0;
            for (int i = 0; i < a.Length; i++) maxAbs = Math.Max(maxAbs, Math.Abs(a[i] - b[i]));
            _output.WriteLine($"single-shot vs 7-token chunks: max |dlogit| {maxAbs:E3}");
            Assert.True(maxAbs < 1e-2, $"chunked prefill diverges from single-shot: {maxAbs:E3}");
        }
    }

    public static TheoryData<string> Mutants()
    {
        var d = new TheoryData<string>();
        foreach (var m in Enum.GetValues<NemoChonkKernelMutant>()) if (m != NemoChonkKernelMutant.None) d.Add("k:" + m);
        foreach (var m in Enum.GetValues<NemoChonkModelMutant>()) if (m != NemoChonkModelMutant.None) d.Add("m:" + m);
        return d;
    }

    /// <summary>CLAUDE.md, Prove the Test Can Fail: each deliberately wrong implementation must fail the clean gate by a wide margin.</summary>
    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_IsDetected(string mutant)
    {
        var (file, model, r) = Open();
        using (file) using (model)
        {
            try
            {
                if (mutant.StartsWith("k:")) NemoChonkOps.Mutant = Enum.Parse<NemoChonkKernelMutant>(mutant[2..]);
                else model.Mutant = Enum.Parse<NemoChonkModelMutant>(mutant[2..]);
                var (mean, max, top1) = Score(model, r, 20);
                _output.WriteLine($"{mutant}: mean KL {mean:E3}, max {max:E3}, top-1 {top1:P1}");
                Assert.True(mean > MutantFloor, $"{mutant} survived: mean KL {mean:E3} <= {MutantFloor}");
            }
            finally
            {
                NemoChonkOps.Mutant = NemoChonkKernelMutant.None;
            }
        }
    }
}
