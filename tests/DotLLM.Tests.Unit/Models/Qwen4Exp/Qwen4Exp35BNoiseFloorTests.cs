using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.Architectures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>
/// How sensitive is Qwen4-35B-A3B to activation noise (#2229)? The CPU model against ITSELF with a calibrated relative perturbation of every MoE input
/// (<see cref="Qwen4ExpTransformerModel.DiagMoeInputNoise"/>) and with F32 (unquantised) activations, plus each arm's KL against the llama.cpp CPU oracle.
/// Reported, not asserted: it exists to bound what a KL against llama.cpp can mean. Heavy; skipped without the model or the oracle file.
/// </summary>
public sealed class Qwen4Exp35BNoiseFloorTests
{
    private readonly ITestOutputHelper _output;
    public Qwen4Exp35BNoiseFloorTests(ITestOutputHelper output) => _output = output;

    private static unsafe float[] Rows(ITensor t, int rows, int vocab)
    {
        var a = new float[rows * vocab];
        new ReadOnlySpan<float>((void*)t.DataPointer, a.Length).CopyTo(a);
        return a;
    }

    private static double SelfKl(ReadOnlySpan<float> p, ReadOnlySpan<float> q)
    {
        static double Lse(ReadOnlySpan<float> x) { float m = float.NegativeInfinity; foreach (float v in x) if (v > m) m = v; double s = 0; foreach (float v in x) s += Math.Exp(v - m); return m + Math.Log(s); }
        double lp = Lse(p), lq = Lse(q), kl = 0;
        for (int i = 0; i < p.Length; i++) { double lpi = p[i] - lp; kl += Math.Exp(lpi) * (lpi - (q[i] - lq)); }
        return kl;
    }

    /// <summary>Logits of the scored positions (second half) of the first <paramref name="chunks"/> oracle chunks.</summary>
    private static List<float[]> Run(Qwen4ExpTransformerModel q, Inkling2RealModelTests.KlRef r, int chunks, int vocab)
    {
        var res = new List<float[]>();
        int first = r.NCtx / 2;
        for (int c = 0; c < chunks; c++)
        {
            q.ResetSequenceState();
            var ids = r.Tokens.AsSpan(c * r.NCtx, r.NCtx).ToArray();
            var got = new float[r.NCtx * vocab];
            for (int at = 0; at < r.NCtx; at += 32)
            {
                int len = Math.Min(32, r.NCtx - at);
                using var t = q.Forward(ids.AsSpan(at, len), Enumerable.Range(at, len).ToArray(), -1);
                Rows(t, len, vocab).CopyTo(got, at * vocab);
            }
            for (int i = first; i < r.NCtx - 1; i++) res.Add(got.AsSpan(i * vocab, vocab).ToArray());
        }
        return res;
    }

    [SkippableFact]
    public void Cpu_SelfKl_UnderNoiseAndF32Activations()
    {
        string? gguf = Qwen4Exp35BRealModelTests.FindGguf();
        Skip.If(gguf is null, "Qwen4-35B-A3B UD-Q4_K_M not in the HF cache");
        string kld = Path.Combine(Environment.GetEnvironmentVariable("DOTLLM_QWEN4_35B_ORACLE_DIR")
            ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "token-oracles", "qwen4-35b"), "wiki-c256.kld");
        Skip.IfNot(File.Exists(kld), "oracle wiki-c256.kld missing");
        var r = Inkling2RealModelTests.LoadKlRef(kld)!;
        const int chunks = 2;
        var (model, file, cfg) = ModelLoader.LoadFromGguf(gguf!);
        using (file) using (model)
        {
            var q = (Qwen4ExpTransformerModel)model;
            int V = cfg.VocabSize, n = r.NCtx - 1 - r.NCtx / 2;
            double OracleKl(List<float[]> logits)
            {
                double s = 0; int k = 0;
                for (int c = 0; c < chunks; c++)
                {
                    var rows = Inkling2RealModelTests.ReadChunk(r, c);
                    for (int i = 0; i < n; i++) { s += Inkling2RealModelTests.Kl(rows[i], logits[c * n + i]).Kl; k++; }
                }
                return s / k;
            }
            double MeanSelf(List<float[]> a, List<float[]> b) => a.Select((x, i) => SelfKl(x, b[i])).Average();

            var baseLogits = Run(q, r, chunks, V);
            _output.WriteLine($"base: KL vs llama.cpp {OracleKl(baseLogits):E3} (2 chunks)");

            float savedNoise = Qwen4ExpTransformerModel.DiagMoeInputNoise;
            try
            {
                foreach (float eps in new[] { 0f, 1e-5f, 1e-4f, 1e-3f, 4e-3f, 5e-2f })
                {
                    Qwen4ExpTransformerModel.DiagMoeInputNoise = eps;
                    var noisy = Run(q, r, chunks, V);
                    _output.WriteLine($"MoE-input noise {eps:E1} (0 = run-to-run repeat): self-KL vs base {MeanSelf(baseLogits, noisy):E3}, KL vs llama.cpp {OracleKl(noisy):E3}");
                }
            }
            finally { Qwen4ExpTransformerModel.DiagMoeInputNoise = savedNoise; }

            bool sm = MoeSwiGluMlp.DiagF32Activations, sd = MoeSwiGluMlp.DiagF32ActivationsDense;
            try
            {
                MoeSwiGluMlp.DiagF32Activations = true; MoeSwiGluMlp.DiagF32ActivationsDense = true;
                var f32 = Run(q, r, chunks, V);
                _output.WriteLine($"F32 activations (experts + dense): self-KL vs base {MeanSelf(baseLogits, f32):E3}, KL vs llama.cpp {OracleKl(f32):E3}");
            }
            finally { MoeSwiGluMlp.DiagF32Activations = sm; MoeSwiGluMlp.DiagF32ActivationsDense = sd; }
        }
    }
}
