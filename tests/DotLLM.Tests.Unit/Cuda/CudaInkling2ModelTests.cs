using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Architectures.DSpark;
using Xunit;
using Xunit.Abstractions;
using static DotLLM.Tests.Unit.Cuda.Inkling2CudaRig;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// The CUDA Inkling 2 text model (#2165) against the CPU reference on the synthetic fixture (<see cref="Inkling2CudaFixture"/>: hidden 64, 3:1 GQA with head dim 128, 16 relative lanes, 4 taps, 4 experts top-2, a looped core of two layers
/// run twice, sliding window 8, relative extent 16, log-scale floor 2). The CPU model runs the ORACLE file (every quantized tensor replaced by its own dequantized F32 values) with F32 x F32 products, so what remains between the two sides is
/// the CUDA model's F16 activation storage and accumulation order. Covers every layer kind end to end (local / global attention, the looped core with controllers on pass 2, dense and routed-MoE FFN of the same layer, Q8_0 and NVFP4
/// banks), prefill, decode with a ring that WRAPS (prompt + decode well past window + chunk), chunk invariance, <c>ForwardBatch</c>, refusals, and a mutant set that must each move the output.
/// <para>
/// <b>Tolerances are PROVISIONAL</b> (<see cref="AbsTol"/>, <see cref="RelTol"/>, <see cref="MutantFloorBars"/>): chosen from the precision of F16 storage, not measured; every test prints the observed maximum so the RTX 3060 run
/// can set them. <b>Not run on the dev host (no NVIDIA GPU).</b>
/// </para>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaInkling2ModelTests
{
    // PROVISIONAL until measured on the RTX 3060 runner: logits of the synthetic fixture are O(1); F16 activations round to 2^-11 relative per store.
    private const float AbsTol = 0.1f, RelTol = 0.05f;
    // A mutant must move the logits by at least this much (provisional; above AbsTol so a mutant cannot hide inside the parity band).
    private const float MutantFloorBars = 12f;   // the bar is 4x the 3x-floor parity bound, floor = max|CUDA - CPU| of the real implementation on the same prompt (and never below AbsTol)
    // Row / chunk invariance is expected to be bit-exact (every kernel is per-token); a small bound keeps the gate meaningful if a launch-shape detail ever changes rounding.
    private const float InvariantTol = 1e-4f;

    private readonly ITestOutputHelper _out;
    public CudaInkling2ModelTests(ITestOutputHelper output) => _out = output;

    private static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11];
    private static readonly int[] Long = [3, 5, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11, 13, 0, 5, 7, 3, 9, 2, 8, 1, 6, 4, 10, 12, 5, 3, 7, 11, 2, 9, 4];   // 32 tokens: past window + chunk and the relative extent

    // ───────────────────────────── decode graph (#2542) ─────────────────────────────

    /// <summary>
    /// The single-row decode step replayed as a CUDA graph equals the eager launches EXACTLY (max |delta logit| = 0), across a K/V reallocation (the graph must be re-recorded: its baked addresses changed),
    /// and the stale-position mutant (the device position word is not refreshed) must move the logits.
    /// </summary>
    [SkippableTheory]
    [InlineData(Inkling2ExpertFormat.Q8_0)]
    [InlineData(Inkling2ExpertFormat.Nvfp4)]
    public void DecodeGraph_IsBitIdenticalToEagerLaunches_AcrossKvReallocation_AndStalePositionMutantFails(Inkling2ExpertFormat format)
    {
        using var rig = Inkling2CudaRig.Build(format, chunk: 4);
        var cuda = rig.Cuda;
        int[] prompt = Long[..6], steps = Long[6..30];
        float[] Run(bool graph, bool move, CudaInkling2Mutant mutant)
        {
            cuda.UseDecodeGraph = graph; cuda.Mutant = mutant;
            cuda.ResetSequenceState();
            using (var _ = ((IModel)cuda).Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, null, null, null, true)) { }
            var rows = new List<float>();
            for (int i = 0; i < steps.Length; i++)
            {
                if (move && i == 9) cuda.MoveKvForTest();
                using var r = ((IModel)cuda).Forward([steps[i]], [prompt.Length + i], -1, null, null, null, false);
                rows.AddRange(new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray());
            }
            return rows.ToArray();
        }
        try
        {
            float[] eager = Run(false, false, CudaInkling2Mutant.None);
            int c0 = cuda.GraphCaptures, r0 = cuda.GraphReplays;
            float[] graph = Run(true, true, CudaInkling2Mutant.None);
            int captures = cuda.GraphCaptures - c0, replays = cuda.GraphReplays - r0;
            _out.WriteLine($"{format}: graph vs eager max |delta| {MaxDiff(eager, graph):E3}; captures {captures}, replays {replays}");
            Assert.Equal(2, captures);                       // the first step and the one after the K/V move
            Assert.Equal(steps.Length - 2, replays);
            Assert.Equal(0f, MaxDiff(eager, graph));
            float[] stale = Run(true, false, CudaInkling2Mutant.GraphStalePos);
            float d = MaxDiff(eager, stale);
            _out.WriteLine($"{format}: stale-position mutant moves the logits by {d:E3}");
            Assert.True(d > 1e-3f, $"the stale-position mutant is invisible (max |delta| {d:E3})");
        }
        finally { cuda.UseDecodeGraph = false; cuda.Mutant = CudaInkling2Mutant.None; }
    }

    /// <summary>
    /// #2542 review: the recorded graph bakes the step's head shape (<c>logitRows</c>; with 0 no head / soft-cap / logits write is recorded at all). With a chunk of 1, the non-last chunks of a last-row-only prefill are
    /// single-row steps that want NO logits: they capture a head-less graph, and the final chunk (which wants the last row) must not replay it. Before the signature carried <c>logitRows</c> / <c>lastOnly</c> the final
    /// chunk replayed it and returned the PREVIOUS call's logits (the logits buffer was already allocated, so the address did not move either).
    /// </summary>
    [SkippableTheory]
    [InlineData(Inkling2ExpertFormat.Q8_0)]
    [InlineData(Inkling2ExpertFormat.Nvfp4)]
    public void DecodeGraph_HeadlessStepIsNeverReplayedForAStepThatWantsLogits_ChunkOfOne(Inkling2ExpertFormat format)
    {
        using var rig = Inkling2CudaRig.Build(format, chunk: 1);
        var cuda = rig.Cuda;
        int[] prompt = Long[..6];
        float[] Last(bool graph)
        {
            cuda.UseDecodeGraph = graph;
            cuda.ResetSequenceState();
            // a different sequence first, eager: it leaves ITS logits in the (already allocated) logits buffer, which is what a wrongly replayed head-less graph would return
            cuda.UseDecodeGraph = false;
            using (var _ = ((IModel)cuda).Forward([Long[20]], [0], -1, null, null, null, false)) { }
            cuda.UseDecodeGraph = graph;
            cuda.ResetSequenceState();
            using var r = ((IModel)cuda).Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, null, null, null, true);
            return Enumerable.Range(0, (int)(r.Shape[0] * r.Shape[1])).Select(i => ((float*)r.DataPointer)[i]).ToArray();
        }
        try
        {
            float[] eager = Last(false);
            int c0 = cuda.GraphCaptures;
            float[] graph = Last(true);
            _out.WriteLine($"{format}: last-row-only prefill, chunk 1: graph vs eager max |delta| {MaxDiff(eager, graph):E3}; captures {cuda.GraphCaptures - c0}");
            Assert.Equal(0f, MaxDiff(eager, graph));
            Assert.Equal(2, cuda.GraphCaptures - c0);   // one head-less capture (the 5 non-last chunks), one with the head (the last chunk)
        }
        finally { cuda.UseDecodeGraph = false; }
    }

    /// <summary>
    /// #2542 review: every other re-record trigger keeps the graph exactly equal to the eager launches mid-stream: the fusion switch toggled (the signature changes: one more capture), the position reset to 0 (a new sequence:
    /// the position is read from a device word, so the SAME graph is replayed and must see position 0 again), and the logits buffer re-allocated by a wider step and moved to a fresh address (its address is baked: one more capture).
    /// </summary>
    [SkippableTheory]
    [InlineData(Inkling2ExpertFormat.Q8_0)]
    [InlineData(Inkling2ExpertFormat.Nvfp4)]
    public void DecodeGraph_StaysBitIdentical_AcrossFuseToggle_PositionReset_AndLogitsReallocation(Inkling2ExpertFormat format)
    {
        using var rig = Inkling2CudaRig.Build(format, chunk: 4);
        var cuda = rig.Cuda;
        int[] prompt = Long[..6];
        const int Steps = 24;
        float[] Run(bool graph)
        {
            cuda.UseDecodeGraph = graph;
            cuda.ResetSequenceState();
            int pos = 0;
            using (var _ = ((IModel)cuda).Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, null, null, null, true)) { }
            pos = prompt.Length;
            var rows = new List<float>();
            for (int i = 0; i < Steps; i++)
            {
                if (i == 5) cuda.FuseDecode = !cuda.FuseDecode;                      // fusion switch toggled mid-stream
                if (i == 9)                                                           // position reset to 0: a new sequence
                {
                    cuda.ResetSequenceState();
                    using (var _ = ((IModel)cuda).Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, null, null, null, true)) { }
                    pos = prompt.Length;
                }
                if (i == 14)                                                          // a wider step re-allocates the logits buffer, then it is moved to a new address
                {
                    using var w = ((IModel)cuda).Forward(Long[8..12], Enumerable.Range(pos, 4).ToArray(), -1, null, null, null, false);
                    rows.AddRange(new ReadOnlySpan<float>((void*)w.DataPointer, (int)(w.Shape[0] * w.Shape[1])).ToArray());
                    pos += 4;
                    cuda.MoveLogitsForTest();                                         // and its address is forced to change (a re-allocation may hand the same address back)
                }
                using var r = ((IModel)cuda).Forward([Long[(6 + i) % Long.Length]], [pos], -1, null, null, null, false);
                rows.AddRange(new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray());
                pos++;
            }
            return rows.ToArray();
        }
        bool fuse0 = cuda.FuseDecode;
        try
        {
            // the graph run goes FIRST: the logits buffer only grows, so the re-allocation at step 14 happens in it (and not in the eager run that follows)
            int c0 = cuda.GraphCaptures, r0 = cuda.GraphReplays;
            float[] graph = Run(true);
            int captures = cuda.GraphCaptures - c0, replays = cuda.GraphReplays - r0;
            cuda.FuseDecode = fuse0;
            float[] eager = Run(false);
            _out.WriteLine($"{format}: graph vs eager max |delta| {MaxDiff(eager, graph):E3}; captures {captures}, replays {replays}");
            Assert.Equal(0f, MaxDiff(eager, graph));
            Assert.Equal(3, captures);                       // first step, the fuse toggle, the moved logits; the position reset re-records nothing
            Assert.Equal(Steps - 3, replays);
        }
        finally { cuda.FuseDecode = fuse0; cuda.UseDecodeGraph = false; }
    }

    // ───────────────────────────── prefill parity ─────────────────────────────

    [SkippableTheory]
    [InlineData(Inkling2ExpertFormat.Q8_0, 1)]
    [InlineData(Inkling2ExpertFormat.Q8_0, 5)]
    [InlineData(Inkling2ExpertFormat.Q8_0, 12)]
    [InlineData(Inkling2ExpertFormat.Nvfp4, 1)]
    [InlineData(Inkling2ExpertFormat.Nvfp4, 12)]
    public void Prefill_AllRows_MatchesTheCpuOracle(Inkling2ExpertFormat format, int n)
    {
        using var rig = Inkling2CudaRig.Build(format, chunk: 128);
        int[] tok = Prompt[..n];
        float[] cpu = CpuRun(rig.Cpu, tok), cuda = rig.CudaRun(tok);
        _out.WriteLine($"{format} n={n}: max |cpu - cuda| = {MaxDiff(cpu, cuda):E3} (max |logit| {MaxAbs(cpu):F3})");
        AssertClose(cpu, cuda, AbsTol, RelTol, $"{format} prefill n={n}");
    }

    /// <summary>A chunk of 4 splits the prompt into 4 + 4 + 4: carried KV, conv state and the ring across chunks, every layer kind.</summary>
    [SkippableTheory]
    [InlineData(Inkling2ExpertFormat.Q8_0)]
    [InlineData(Inkling2ExpertFormat.Nvfp4)]
    public void ChunkedPrefill_MatchesTheCpuOracle(Inkling2ExpertFormat format)
    {
        using var rig = Inkling2CudaRig.Build(format, chunk: 4);
        float[] cpu = CpuRun(rig.Cpu, Prompt), cuda = rig.CudaRun(Prompt);
        _out.WriteLine($"{format} chunked: max |cpu - cuda| = {MaxDiff(cpu, cuda):E3}");
        AssertClose(cpu, cuda, AbsTol, RelTol, $"{format} chunked prefill");
    }

    /// <summary>The prompt is 32 tokens against a window of 8 + chunk 4 = a 12-position ring and a relative extent of 16: the ring wraps twice and the bias runs out.</summary>
    [SkippableTheory]
    [InlineData(Inkling2ExpertFormat.Q8_0)]
    [InlineData(Inkling2ExpertFormat.Nvfp4)]
    public void PrefillThenDecode_RingWraps_MatchesTheCpuOracle(Inkling2ExpertFormat format)
    {
        using var rig = Inkling2CudaRig.Build(format, chunk: 4);
        int[] prompt = Long[..20], steps = Long[20..];
        float[] cpu = CpuDecode(rig.Cpu, prompt, steps), cuda = rig.CudaDecode(prompt, steps);
        _out.WriteLine($"{format} decode with KV: max |cpu - cuda| = {MaxDiff(cpu, cuda):E3} over {steps.Length} steps");
        AssertClose(cpu, cuda, AbsTol, RelTol, $"{format} decode");
    }

    // ───────────────────────────── invariants ─────────────────────────────

    /// <summary>The chunk size must not change the logits (per-token kernels, conv history rounded through the state format, #2039): 1, 3 and 128 token chunks agree.</summary>
    [SkippableFact]
    public void Prefill_IsChunkInvariant()
    {
        using var a = Inkling2CudaRig.Build(chunk: 128);
        using var b = Inkling2CudaRig.Build(chunk: 3);
        using var c = Inkling2CudaRig.Build(chunk: 1);
        float[] whole = a.CudaRun(Prompt), three = b.CudaRun(Prompt), one = c.CudaRun(Prompt);
        float d3 = MaxDiff(whole, three), d1 = MaxDiff(whole, one);
        _out.WriteLine($"chunk 128 vs 3: {d3:E3}; chunk 128 vs 1: {d1:E3} (expected 0)");
        Assert.True(d3 <= InvariantTol && d1 <= InvariantTol, $"the chunk size changed the logits (3: {d3:E3}, 1: {d1:E3})");
    }

    /// <summary>An N-row forward equals N single-row forwards (the speculative-verify precondition of docs/INKLING2.md section 14).</summary>
    [SkippableFact]
    public void RowInvariance_BatchEqualsSequentialDecode()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        float[] batch = rig.CudaRun(Prompt);
        rig.Cuda.ResetSequenceState();
        var seq = new List<float>();
        for (int i = 0; i < Prompt.Length; i++)
        {
            using var r = ((IModel)rig.Cuda).Forward([Prompt[i]], [i], -1, null, null, null, false);
            seq.AddRange(new ReadOnlySpan<float>((void*)r.DataPointer, rig.Vocab).ToArray());
        }
        float d = MaxDiff(batch, seq.ToArray());
        _out.WriteLine($"batch vs sequential rows: {d:E3} (expected 0)");
        Assert.True(d <= InvariantTol, $"an N-row forward differs from N single-row forwards by {d:E3}");
    }

    /// <summary>The same model run twice gives bit-identical logits (no race, no uninitialised scratch).</summary>
    [SkippableFact]
    public void Forward_IsDeterministic_AndRestartsAtPositionZero()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        float[] a = rig.CudaRun(Prompt), b = rig.CudaRun(Prompt);
        AssertBitIdentical(a, b, "second run of the same prompt");
        float[] other = rig.CudaRun(Prompt[..5]);
        float[] again = rig.CudaRun(Prompt);
        AssertBitIdentical(a, again, "after another sequence");
        Assert.Equal(5 * rig.Vocab, other.Length);
    }

    [SkippableFact]
    public void LastTokenLogitsOnly_IsTheLastRow()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        float[] all = rig.CudaRun(Prompt), last = rig.CudaRun(Prompt, lastOnly: true);
        Assert.Equal(rig.Vocab, last.Length);
        AssertBitIdentical(all[^rig.Vocab..], last, "last row");
    }

    [SkippableFact]
    public void ConvStateF16_StaysCloseToTheCpuOracle_AndDiffersFromBf16()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4, convStateF16: true);
        using var bf = Inkling2CudaRig.Build(chunk: 4);
        float[] cpu = CpuRun(rig.Cpu, Prompt), f16 = rig.CudaRun(Prompt), bf16 = bf.CudaRun(Prompt);
        _out.WriteLine($"F16 conv state vs F16-state CPU: {MaxDiff(cpu, f16):E3}; F16 vs BF16 state CUDA: {MaxDiff(f16, bf16):E3}");
        AssertClose(cpu, f16, AbsTol, RelTol, "F16 conv state");
    }

    // ───────────────────────────── interface surface and refusals ─────────────────────────────

    [SkippableFact]
    public void ForwardBatch_OneRequestRuns_TwoRequestsRefuseByName()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        float[] want = rig.CudaRun(Prompt, lastOnly: true);
        int[] pos = Enumerable.Range(0, Prompt.Length).ToArray();
        rig.Cuda.ResetSequenceState();
        var req = new SequenceForwardRequest { TokenIds = Prompt, Positions = pos, KvCache = rig.Cuda.CreateKvCacheHandle(64), LastTokenLogitsOnly = true };
        var outs = ((IModel)rig.Cuda).ForwardBatch([req], -1);
        try
        {
            Assert.Single(outs);
            Assert.Equal(1, outs[0].Shape[0]);
            float[] got = new ReadOnlySpan<float>((void*)outs[0].DataPointer, rig.Vocab).ToArray();
            AssertBitIdentical(want, got, "ForwardBatch last-row logits");
        }
        finally { foreach (var t in outs) t.Dispose(); }
        var ex = Assert.Throws<NotSupportedException>(() => ((IModel)rig.Cuda).ForwardBatch([req, req], -1));
        Assert.Contains("single sequence", ex.Message);
    }

    [SkippableFact]
    public void KvHandle_ReportsTheSequenceLength_AndRefusesRollback()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        var kv = rig.Cuda.CreateKvCacheHandle(64);
        Assert.Equal(0, kv.CurrentLength);
        rig.CudaRun(Prompt);
        Assert.Equal(Prompt.Length, kv.CurrentLength);
        var ex = Assert.Throws<NotSupportedException>(() => kv.Rollback(3));
        Assert.Contains("2177", ex.Message);
    }

    [SkippableFact]
    public void Images_AreRefusedByName_BeforeAnyCompute()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        var imageModel = (IImageInputModel)rig.Cuda;
        var ex = Assert.Throws<NotSupportedException>(() => imageModel.EnsureImagesSupported());
        Assert.Contains("CUDA", ex.Message); Assert.Contains("2176", ex.Message);
        var emb = new ImageEmbeddings(2, 1, Inkling2CudaFixture.Hidden, "fixture");
        try
        {
            var spans = new[] { new ImageSpan(1, emb) };
            Assert.Throws<NotSupportedException>(() => imageModel.ForwardWithImages(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, spans, null, false));
            Assert.Throws<NotSupportedException>(() => imageModel.ForwardWithImages(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, spans, null, false, null));
            Assert.Equal(0, rig.Cuda.Length);   // nothing advanced
        }
        finally { emb.Dispose(); }
    }

    [SkippableFact]
    public void DrafterAndMtp_AreRefusedByName_NeverIgnored()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        string dir = Path.Combine(Path.GetTempPath(), $"dotllm-ink2cuda-dspark-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            string model = Path.Combine(dir, "model.gguf"), drafter = Path.Combine(dir, "dspark-test.gguf");
            File.WriteAllBytes(model, [0]); File.WriteAllBytes(drafter, [0]);
            var ex = Assert.Throws<NotSupportedException>(() => Inkling2DSparkResolver.TryAttach(rig.Cuda, model, drafter));
            Assert.Contains("CUDA", ex.Message); Assert.Contains("2177", ex.Message);
            Assert.Null(Inkling2DSparkResolver.TryAttach(rig.Cuda, model));   // an auto-detected sibling is logged and ignored
            var mtp = Assert.Throws<NotSupportedException>(() => ((IModel)rig.Cuda).Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null, null, new StubMtpState(), false));
            Assert.Contains("2177", mtp.Message);
        }
        finally { try { Directory.Delete(dir, true); } catch (IOException) { } }
    }

    private sealed class StubMtpState : IMtpState
    {
        public int CurrentLength => 0;
        public void Rollback(int length) { }
        public ReadOnlySpan<float> CapturedHiddenRows => default;
        public int CapturedRowCount => 0;
        public int HiddenSize => 0;
        public void SeedFromCapturedRow(int rowIndex) { }
        public void Dispose() { }
    }

    [SkippableFact]
    public void Admission_RefusesWhatDoesNotFit_NamingTheComponents_BeforeAnyUpload()
    {
        CudaInkling2Rig_RequireGpu();
        using var fx = new Inkling2CudaFixture(Inkling2ExpertFormat.Q8_0);
        using var file = DotLLM.Models.Gguf.GgufFile.Open(fx.WriteCudaGguf());
        var cfg = DotLLM.Models.Gguf.GgufModelConfigExtractor.Extract(file.Metadata);
        try
        {
            CudaAdmission.FreeBytesOverride = () => 64 * 1024;   // 64 KiB "free"
            var ex = Assert.Throws<DotLLM.Core.Configuration.DeviceMemoryAdmissionException>(() => CudaInkling2TransformerModel.LoadFromGguf(file, cfg, 0, Ptx(), new CudaInkling2Options(MaxChunk: 4)));
            Assert.Contains("routed-expert banks", ex.Message);
            Assert.Contains("2178", ex.Message);
        }
        finally { CudaAdmission.FreeBytesOverride = null; }
    }

    private static void CudaInkling2Rig_RequireGpu() => RequireGpu();

    [SkippableFact]
    public void MemoryPlan_MatchesTheModelsOwnAccounting()
    {
        using var rig = Inkling2CudaRig.Build(Inkling2ExpertFormat.Nvfp4, chunk: 4);
        using var file = DotLLM.Models.Gguf.GgufFile.Open(rig.Fx.WriteCudaGguf());
        var plan = CudaInkling2TransformerModel.PlanComponents(file.TensorsByName, rig.Config, new CudaInkling2Options(MaxChunk: 4));
        long weights = plan.Where(p => !p.Component.StartsWith("activation", StringComparison.Ordinal) && !p.Component.Contains("KV", StringComparison.Ordinal)
                                       && !p.Component.StartsWith("short-conv", StringComparison.Ordinal) && !p.Component.StartsWith("logits", StringComparison.Ordinal)).Sum(p => p.Bytes);
        _out.WriteLine(string.Join("; ", plan.Select(p => $"{p.Component}: {p.Bytes}")));
        Assert.Equal(rig.Cuda.WeightBytes, weights);
        Assert.Equal(rig.Cuda.ConvStateBytes, plan.Single(p => p.Component.StartsWith("short-conv", StringComparison.Ordinal)).Bytes);
        Assert.True(rig.Cuda.LoopControllerBytes > 0 && rig.Cuda.LoopControllerBytes == plan.Single(p => p.Component.StartsWith("loop controllers", StringComparison.Ordinal)).Bytes);
    }

    // ───────────────────────────── mutants ─────────────────────────────
    // Each deliberate mistake must (1) leave the real implementation inside the parity band and (2) move the logits by more than MutantFloorBars x the measured floor (and AbsTol), so the parity tests above can fail. A surviving
    // mutant is a finding. Judged only on the GPU: the runner reports each as pass (killed) / fail (survived).

    [SkippableTheory]
    [InlineData("DropLastPass")]
    [InlineData("NoSink")]
    [InlineData("NoRelativeBias")]
    [InlineData("NoLogScale")]
    [InlineData("NoExpertScale")]
    [InlineData("NoControl")]
    public void Mutant_MovesTheLogits_SoTheParityTestsCanFail(string mutantName)
    {
        var mutant = Enum.Parse<CudaInkling2Mutant>(mutantName);
        // The log-scale factor tau = 1 + alpha ln((pos + 1) / floor) is 1.35 at the last position with the fixture's alpha 0.1: its absence moved the 3060 logits by only 6.9e-2 against a bar of 12 x floor = 2.2e-1.
        // The mutant is therefore judged on a fixture with alpha 0.5 (tau 2.7 at position 62), same GGUF on both sides; the bar and the control tolerances are unchanged.
        using var rig = Inkling2CudaRig.Build(chunk: 128, logAlpha: mutant == CudaInkling2Mutant.NoLogScale ? 0.5f : 0.1f);
        // The log-scale factor grows with the position (log(pos / floor)): a long context makes its absence observable.
        int[] tokens = mutant == CudaInkling2Mutant.NoLogScale ? Long.Concat(Long[..31]).ToArray() : Long;
        // Both CUDA arms replay the CPU's expert selections (#2181): a top-k near-tie flip at a late position (63 tokens run 6 flips in 126 rows on the 3060, then spread through attention) would otherwise
        // fail the CONTROL arm for a reason unrelated to the mutant. The mutants still move everything else; the router is covered by Routing_MatchesTheCpuOnMostRows.
        var (cpu, routes) = CpuRunRouted(rig.Cpu, tokens);
        float[] good = rig.CudaRunForced(tokens, routes);
        AssertClose(cpu, good, AbsTol, RelTol, "control (the real implementation)");
        rig.Cuda.Mutant = mutant;
        float[] bad = rig.CudaRunForced(tokens, routes);
        rig.Cuda.Mutant = CudaInkling2Mutant.None;
        float moved = MaxDiff(good, bad);
        float floor = MaxDiff(cpu, good), bar = MathF.Max(MutantFloorBars * floor, AbsTol);
        _out.WriteLine($"{mutant}: moves the logits by {moved:E3} (floor {floor:E3}, bar {bar:E3})");
        Assert.True(moved > bar, $"{mutant} survived: it moved the logits by only {moved:E3}");
    }

    /// <summary>
    /// The router kernel itself, now that several parity tests replay the CPU's selections (#2181): on the 63-token prompt and a decode, at least 90% of the (slot, token) expert sets must equal the CPU's.
    /// The 3060 measured 15 differing of 504 (97%): near-tie flips, scattered, never systematic. A real router defect (wrong bias, sign, top-k order) moves far more.
    /// </summary>
    [SkippableFact]
    public void Routing_MatchesTheCpuOnMostRows()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        int[] tokens = Long.Concat(Long[..31]).ToArray();
        var cpuSel = new SortedDictionary<int, List<int>>(); var cudaSel = new SortedDictionary<int, List<int>>();
        rig.Cpu.RouteTrace = (slot, sel, _) => { if (!cpuSel.TryGetValue(slot, out var l)) cpuSel[slot] = l = []; l.AddRange(sel); };
        rig.Cuda.RouteTrace = (slot, sel, _) => { if (!cudaSel.TryGetValue(slot, out var l)) cudaSel[slot] = l = []; l.AddRange(sel); };
        try { _ = CpuRun(rig.Cpu, tokens); _ = rig.CudaRun(tokens); }
        finally { rig.Cpu.RouteTrace = null; rig.Cuda.RouteTrace = null; }
        int total = 0, same = 0;
        foreach (var (slot, sel) in cpuSel)
        {
            Assert.True(cudaSel.TryGetValue(slot, out var us) && us.Count == sel.Count, $"slot {slot}: the CUDA host routed a different number of rows");
            int k = sel.Count / tokens.Length;
            for (int t = 0; t < tokens.Length; t++)
            {
                total++;
                if (sel.Skip(t * k).Take(k).OrderBy(x => x).SequenceEqual(us!.Skip(t * k).Take(k).OrderBy(x => x))) same++;
            }
        }
        _out.WriteLine($"routing: {same} of {total} (slot, token) expert sets equal the CPU's ({(double)same / total:P1})");
        Assert.True(total >= tokens.Length * 4, "too few routed rows were captured");
        Assert.True(same >= 0.9 * total, $"only {same} of {total} routed rows select the CPU's experts: a router defect, not near-tie flips");
    }

    /// <summary>Unrounded in-batch conv history (the pre-#2039 behaviour) is below the parity band by design; the row-invariance gate is what kills it: the batch and sequential rows then differ.</summary>
    [SkippableFact]
    public void Mutant_NoHistoryRounding_BreaksRowInvariance()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128, roundHistory: true);
        using var bad = Inkling2CudaRig.Build(chunk: 128, roundHistory: false);
        float[] ok = SequentialVsBatch(rig), broken = SequentialVsBatch(bad);
        _out.WriteLine($"batch-vs-sequential gap: real {ok[0]:E3}, mutant {broken[0]:E3}");
        Assert.True(ok[0] <= InvariantTol);
        Assert.True(broken[0] > 10 * InvariantTol, $"the unrounded-history mutant survived the row-invariance gate (gap {broken[0]:E3})");
    }

    private static float[] SequentialVsBatch(Inkling2CudaRig rig)
    {
        float[] batch = rig.CudaRun(Long);
        rig.Cuda.ResetSequenceState();
        var seq = new List<float>();
        for (int i = 0; i < Long.Length; i++)
        {
            using var r = ((IModel)rig.Cuda).Forward([Long[i]], [i], -1, null, null, null, false);
            seq.AddRange(new ReadOnlySpan<float>((void*)r.DataPointer, rig.Vocab).ToArray());
        }
        return [MaxDiff(batch, seq.ToArray())];
    }

    /// <summary>The finite-logit guard: poisoning the downloaded logits must fail loudly, never return NaN to the sampler.</summary>
    [SkippableFact]
    public void NonFiniteLogits_AreRefused()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        rig.Cuda.BeforeFiniteCheck = span => span[0] = float.NaN;
        var ex = Assert.Throws<InvalidOperationException>(() => rig.CudaRun(Prompt));
        Assert.Contains("non-finite", ex.Message);
    }

    /// <summary>
    /// A forward that fails after it advanced the conv windows must not leak into the next sequence (#2543). The first forward after load is refused at
    /// the finite check (<c>_length</c> still 0); a restart at position 0 must give the logits of a fresh model, and a continuation must be refused.
    /// <see cref="CudaInkling2Mutant.NoDirtyReset"/> is the old host: its restart convolves over the failed prompt's last inputs.
    /// NOT YET RUN: needs a CUDA device (RTX 3060).
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void FailedFirstForward_DoesNotPoisonTheNextSequence(bool mutant)
    {
        float[] fresh;
        using (var clean = Inkling2CudaRig.Build(chunk: 4)) fresh = Forward0(clean.Cuda, Prompt);

        using var rig = Inkling2CudaRig.Build(chunk: 4);
        if (mutant) rig.Cuda.Mutant = CudaInkling2Mutant.NoDirtyReset;
        rig.Cuda.BeforeFiniteCheck = span => span[0] = float.NaN;
        Assert.Throws<InvalidOperationException>(() => Forward0(rig.Cuda, Long));   // no ResetSequenceState anywhere: the host must recover by itself
        rig.Cuda.BeforeFiniteCheck = null;
        Assert.Equal(0, rig.Cuda.Length);
        if (!mutant)
        {
            // A continuation over the half-advanced state is refused (position Length == 0 is a restart, so ask for a later one via a non-zero start).
            var ex = Assert.Throws<InvalidOperationException>(() => { using var r = ((IModel)rig.Cuda).Forward([Prompt[0]], [1], -1, null, null, null, false); });
            Assert.Contains("previous forward failed", ex.Message);
        }
        float[] retry = Forward0(rig.Cuda, Prompt);
        if (mutant) Assert.NotEqual(fresh, retry);
        else Assert.Equal(fresh, retry);   // bit-identical: same kernels over a zero state
    }

    private static float[] Forward0(CudaInkling2TransformerModel m, int[] tokens)
    {
        using var r = ((IModel)m).Forward(tokens, Enumerable.Range(0, tokens.Length).ToArray(), -1, null, null, null, false);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }

    [SkippableFact]
    public void ModelGeometry_MatchesTheCpuAndVulkanContract()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        var c = rig.Config.Inkling2!;
        Assert.Equal(c.CacheSlots(rig.Config.NumLayers), rig.Cuda.LocalSlots + rig.Cuda.GlobalSlots);
        Assert.Equal(Inkling2CudaFixture.NumLayers + (Inkling2CudaFixture.Passes - 1) * (Inkling2CudaFixture.LoopEnd - Inkling2CudaFixture.LoopStart), rig.Cuda.LocalSlots + rig.Cuda.GlobalSlots);
        Assert.Equal(c.SlidingWindow + 4, rig.Cuda.RingPositions);
        Assert.True(rig.Cuda.KvBytes > 0);
        Assert.True(((IModel)rig.Cuda).SupportsRuntimeLora);
        Assert.True(((IModel)rig.Cuda).RequiresPerSequenceState);
    }
}
