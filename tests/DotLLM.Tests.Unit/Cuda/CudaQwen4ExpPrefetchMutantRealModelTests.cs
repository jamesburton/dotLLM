using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2292 / #2370 mutants 4 (prefetched ids dropped) and 5 (wave End check removed) on the REAL Qwen4-35B-A3B, where the synthetic fixture never reuses a prefetched wave.
/// Split mode Fixed makes the clean run a pure function of the routing (control: it repeats bit-identically), so a mutant that changes what a reused wave holds shows as a
/// logit difference, and the process-wide <see cref="CudaMoeExpertStream.PrefetchReuseCalls"/> / <see cref="CudaMoeExpertStream.WaveEndMismatches"/> counters say whether the
/// mutated branch was reached at all. Opt-in (<c>DOTLLM_GPU_TESTS=1</c>, GPU lock). Mutant 5 can fault the device: run it alone.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen4ExpPrefetchMutantRealModelTests(ITestOutputHelper output)
{
    private (float[] Logits, long Reuse, long Mismatch) Run(string ptx, int T)
    {
        using var gguf = GgufFile.Open(Qwen4Exp35BRealModelTests.FindGguf()!);
        var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var offload = MoeOffloadOptions.WithEnvironmentFallback(new MoeOffloadOptions { ContextTokens = 512, Log = output.WriteLine });
        using var cuda = CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(gguf, cfg, CudaQwen4ExpPrecisionSetting.FromEnvironment(), 0, ptx, offload);
        int[] ids = Enumerable.Range(0, T).Select(i => (1000 + 37 * i + (i * i) % 911) % (cfg.VocabSize - 1)).ToArray();
        long reuse0 = CudaMoeExpertStream.PrefetchReuseCalls, mis0 = CudaMoeExpertStream.WaveEndMismatches;
        cuda.ResetSequenceState();
        var kv = cuda.CreateKvCache(512);
        using var t = cuda.Forward(ids, Enumerable.Range(0, T).ToArray(), -1, kv);
        var a = new float[(long)t.Shape[0] * cfg.VocabSize];
        new ReadOnlySpan<float>((void*)t.DataPointer, a.Length).CopyTo(a);
        (kv as IDisposable)?.Dispose();
        return (a, CudaMoeExpertStream.PrefetchReuseCalls - reuse0, CudaMoeExpertStream.WaveEndMismatches - mis0);
    }

    private static long Diff(float[] a, float[] b) { long n = 0; for (long i = 0; i < a.LongLength; i++) if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i])) n++; return n; }

    [SkippableFact] public void RealModel_Mutant4_PrefetchedIdsDropped_ReducesReuse() => Go(4);
    [SkippableFact] public void RealModel_Mutant5_WaveEndCheckRemoved_ChangesLogits() => Go(5);

    private void Go(int mutant)
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "needs DOTLLM_GPU_TESTS=1 and the GPU lock");
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        Skip.If(Qwen4Exp35BRealModelTests.FindGguf() is null, "Qwen4-35B-A3B not found");
        int T = int.Parse(Environment.GetEnvironmentVariable("PROBE_T") ?? "256");
        var prior = MoeSplitCostModel.ModeByDefault;
        MoeSplitCostModel.ModeByDefault = MoeSplitMode.Fixed;
        try
        {
            var clean = Run(ptx, T);
            var repeat = Run(ptx, T);
            output.WriteLine($"MUTANT-REAL clean: reuse {clean.Reuse}, End mismatches {clean.Mismatch}; repeat control differing logits {Diff(clean.Logits, repeat.Logits)}, reuse {repeat.Reuse}");
            Assert.Equal(0, Diff(clean.Logits, repeat.Logits));   // control: only then can a difference below be the mutant
            Skip.If(clean.Reuse == 0, "the clean real-model prefill reused no prefetched wave on this device");
            CudaMoeExpertStream.TestPrefetchedIdsMutant = mutant == 4;
            CudaMoeExpertStream.TestWaveEndMutant = mutant == 5;
            var m = Run(ptx, T);
            long diff = Diff(clean.Logits, m.Logits);
            output.WriteLine($"MUTANT-REAL {mutant}: reuse {m.Reuse} (clean {clean.Reuse}), End mismatches {m.Mismatch} (clean {clean.Mismatch}), differing logits vs clean {diff}");
            if (mutant == 4) Assert.True(m.Reuse < clean.Reuse, $"dropping prefetched ids did not reduce reuse ({m.Reuse} vs {clean.Reuse})");
            else
            {
                Skip.If(clean.Mismatch == 0, "no wave started right and ended elsewhere on the real model either: the End check is unobservable here (surviving mutant)");
                Assert.True(diff > 0, "the wave End mutant left the logits bit-identical although mismatching waves exist: the check is untested");
            }
        }
        finally { CudaMoeExpertStream.TestPrefetchedIdsMutant = false; CudaMoeExpertStream.TestWaveEndMutant = false; MoeSplitCostModel.ModeByDefault = prior; }
    }
}
