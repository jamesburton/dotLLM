using System.Runtime.InteropServices;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Vision;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// CUDA half of <see cref="Bonsai25ImageLoraTests"/> (issue #2097): the real Bonsai 2.5 27B PQ2_0 checkpoint with the real rank-1 AtomicChat adapter on the
/// CUDA Qwen3.5 hybrid, an image prompt with fixed-seed synthetic embeddings, teacher-forced over the CPU base run's greedy tokens. It reuses that class's
/// CPU reference runs (<see cref="Bonsai25ImageLoraTests.Fixture"/>), so every CUDA stage is directly comparable to the CPU one.
/// </summary>
[Trait("Category", "GPU")]
[Trait("Category", "RealModel")]
[Collection(CudaCollection.Name)]
public sealed class CudaBonsai25ImageLoraTests : IClassFixture<Bonsai25ImageLoraTests.Fixture>, IClassFixture<CudaBonsai25ImageLoraTests.CudaFixture>
{
    private const double KlLimit = 3e-3;   // the Vulkan-vs-CPU image bound this port mirrors
    private readonly Bonsai25ImageLoraTests.Fixture _fx;
    private readonly CudaFixture _cu;
    private readonly ITestOutputHelper _out;

    public CudaBonsai25ImageLoraTests(Bonsai25ImageLoraTests.Fixture fx, CudaFixture cu, ITestOutputHelper output) { _fx = fx; _cu = cu; _out = output; }

    public sealed class CudaFixture : IDisposable
    {
        public CudaQwen3HybridDenseTransformerModel? Model;
        private GgufFile? _gguf;

        public CudaQwen3HybridDenseTransformerModel Get(string? path)
        {
            if (Model is not null) return Model;
            string lib = OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1";
            bool driver = NativeLibrary.TryLoad(lib, out nint h);
            if (driver) NativeLibrary.Free(h);
            Skip.IfNot(driver && CudaDevice.IsAvailable(), "No CUDA GPU available");
            Skip.If(path is null, "Bonsai 2.5 checkpoint not found");
            string ptxDir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "ptx"));
            Skip.IfNot(Directory.Exists(ptxDir), "PTX files not found");
            WaitForFreeVram(9800, TimeSpan.FromMinutes(45));   // the 3060 box is shared: wait (never evict) until the 27B model + KV fit
            _gguf = GgufFile.Open(path!);
            var config = GgufModelConfigExtractor.Extract(_gguf.Metadata);
            Model = CudaQwen3HybridDenseTransformerModel.LoadFromGguf(_gguf, config, deviceId: 0, ptxDir);
            return Model;
        }

        /// <summary>Polls <c>nvidia-smi</c> until at least <paramref name="needMiB"/> MiB are free, or skips the test after <paramref name="max"/>.</summary>
        private static void WaitForFreeVram(int needMiB, TimeSpan max)
        {
            var until = DateTime.UtcNow + max;
            while (true)
            {
                int free = FreeMiB();
                if (free < 0 || free >= needMiB) return;
                Skip.If(DateTime.UtcNow > until, $"the GPU stayed busy (another process holds it, {free} MiB free) for {max.TotalMinutes:F0} min");
                Thread.Sleep(15_000);
            }
        }

        private static int FreeMiB()
        {
            try
            {
                var psi = new System.Diagnostics.ProcessStartInfo("nvidia-smi", "--query-gpu=memory.total,memory.used --format=csv,noheader,nounits")
                { RedirectStandardOutput = true, UseShellExecute = false, CreateNoWindow = true };
                using var p = System.Diagnostics.Process.Start(psi)!;
                string o = p.StandardOutput.ReadToEnd().Trim(); p.WaitForExit();
                var parts = o.Split(',');
                return int.Parse(parts[0].Trim()) - int.Parse(parts[1].Trim());
            }
            catch { return -1; }
        }

        public void Dispose() { Model?.Dispose(); _gguf?.Dispose(); }
    }

    private CudaQwen3HybridDenseTransformerModel Model()
    {
        _fx.EnsureBuilt(_out, vulkan: false);   // CPU reference runs only
        return _cu.Get(_fx.Path);
    }

    private Bonsai25ImageLoraTests.Run DriveImage(CudaQwen3HybridDenseTransformerModel m, ILoraAdapter? adapter, bool viaAdapterOverload = false)
    {
        var spans = new[] { new ImageSpan(_fx.ImageStart, _fx.Image!) };
        using var kv = m.CreateKvCache(256);
        return _fx.Drive(m, kv, spans, adapter, _fx.Cpu["base"].Greedy, m.ResetSequenceState, viaAdapterOverload);
    }

    private Bonsai25ImageLoraTests.Run DriveText(CudaQwen3HybridDenseTransformerModel m, ILoraAdapter? adapter)
    {
        using var kv = m.CreateKvCache(256);
        return _fx.DriveText(m, kv, adapter, _fx.Cpu["text_lora"].Greedy, m.ResetSequenceState);
    }

    private static double MaxKl(Bonsai25ImageLoraTests.Run a, Bonsai25ImageLoraTests.Run b)
        => Enumerable.Range(0, a.Logits.Length).Max(s => Bonsai25ImageLoraTests.Kl(a.Logits[s], b.Logits[s]));

    private static bool BitIdentical(Bonsai25ImageLoraTests.Run a, Bonsai25ImageLoraTests.Run b)
        => Enumerable.Range(0, a.Logits.Length).All(s => a.Logits[s].AsSpan().SequenceEqual(b.Logits[s]));

    private static string PerStage(Bonsai25ImageLoraTests.Run a, Bonsai25ImageLoraTests.Run b)
        => string.Join(" ", Enumerable.Range(0, a.Logits.Length).Select(i => Bonsai25ImageLoraTests.Kl(a.Logits[i], b.Logits[i]).ToString("E1")));

    [SkippableFact]
    public void Cuda_NullAndZeroScaleAdapter_AreBitIdenticalToNoLora_ButTheRealAdapterIsNot()
    {
        var m = Model();
        var off = DriveImage(m, null);
        var nul = DriveImage(m, null, viaAdapterOverload: true);
        var zero = DriveImage(m, new Bonsai25ImageLoraTests.ScaledAdapter(_fx.Adapter!, 0f));
        var real = DriveImage(m, _fx.Adapter);
        _out.WriteLine($"CUDA max KL vs off: null {MaxKl(off, nul):E2}, zero-scale {MaxKl(off, zero):E2}, real {MaxKl(off, real):E2}");
        Assert.True(BitIdentical(off, nul), "null adapter through the adapter overload must be bit-identical on CUDA");
        Assert.True(BitIdentical(off, zero), "zero-scale adapter must be bit-identical on CUDA");
        for (int s = 0; s < off.Logits.Length; s++)
            Assert.False(off.Logits[s].AsSpan().SequenceEqual(real.Logits[s]), $"the real adapter left CUDA stage {s} unchanged (control)");
    }

    [SkippableFact]
    public void Cuda_ImagePlusLora_MatchesCpu_WithinBound_AndDroppedAdapterIsFarOutside()
    {
        var m = Model();
        var on = DriveImage(m, _fx.Adapter);
        var cpu = _fx.Cpu["lora"];
        var kls = Enumerable.Range(0, cpu.Logits.Length).Select(s => Bonsai25ImageLoraTests.Kl(cpu.Logits[s], on.Logits[s])).ToArray();
        _out.WriteLine($"CUDA-vs-CPU KL per stage (adapter on, image): {string.Join(" ", kls.Select(k => k.ToString("E2")))}");
        var off = DriveImage(m, null);
        double klOff = Enumerable.Range(0, cpu.Logits.Length).Max(s => Bonsai25ImageLoraTests.Kl(cpu.Logits[s], off.Logits[s]));
        _out.WriteLine($"no-adapter baseline: CUDA off vs CPU base per stage {PerStage(_fx.Cpu["base"], off)}");
        _out.WriteLine($"control: CUDA adapter OFF vs CPU adapter ON max KL {klOff:E2} (adapter ON {kls.Max():E2}); greedy cuda-on {string.Join(",", on.Greedy)} cpu-lora {string.Join(",", cpu.Greedy)}");
        Assert.All(kls, k => Assert.True(k < KlLimit, $"KL {k:E2} over the bound {KlLimit:E1}"));
        for (int s = 0; s < kls.Length; s++) Assert.Equal(Bonsai25ImageLoraTests.Argmax(cpu.Logits[s]), Bonsai25ImageLoraTests.Argmax(on.Logits[s]));
        Assert.True(klOff > 5 * kls.Max(), "the parity comparison could not tell an applied adapter from a dropped one");
    }

    [SkippableFact]
    public void Cuda_TextOnly_PlainForwardAdapter_MatchesCpu_AndActuallyActs()
    {
        var m = Model();
        var off = DriveText(m, null);
        var on = DriveText(m, _fx.Adapter);
        var cOff = _fx.Cpu["text_base"]; var cOn = _fx.Cpu["text_lora"];
        _out.WriteLine($"TEXT effect KL(off||on) CPU {PerStage(cOff, cOn)} | CUDA {PerStage(off, on)}; CUDA on vs CPU on {PerStage(cOn, on)}");
        var fails = new List<string>();
        for (int st = 0; st < cOff.Logits.Length; st++)
        {
            double ce = Bonsai25ImageLoraTests.Kl(cOff.Logits[st], cOn.Logits[st]), ve = Bonsai25ImageLoraTests.Kl(off.Logits[st], on.Logits[st]);
            double agree = Bonsai25ImageLoraTests.Kl(cOn.Logits[st], on.Logits[st]);
            if (ce > 1e-3 && ve < 0.1 * ce) fails.Add($"stage {st}: adapter effect CPU {ce:E1} but CUDA {ve:E1} (adapter dropped?)");
            if (agree >= KlLimit) fails.Add($"stage {st}: CUDA-vs-CPU with adapter KL {agree:E1}");
        }
        Assert.Empty(fails);
    }

    [SkippableTheory]
    [InlineData("twice")]
    [InlineData("skipAll")]
    public void Cuda_Mutants_ChangeTheOutput(string mutant)
    {
        var m = Model();
        var correct = DriveImage(m, _fx.Adapter);
        m.LoraMutCuda = mutant == "twice" ? CudaQwen3HybridDenseTransformerModel.LoraMutantCuda.ApplyTwice : CudaQwen3HybridDenseTransformerModel.LoraMutantCuda.SkipAll;
        Bonsai25ImageLoraTests.Run mut;
        try { mut = DriveImage(m, _fx.Adapter); }
        finally { m.LoraMutCuda = CudaQwen3HybridDenseTransformerModel.LoraMutantCuda.None; }
        double kl = MaxKl(correct, mut);
        _out.WriteLine($"CUDA {mutant}: max KL(correct||mutant) {kl:E3}");
        Assert.False(BitIdentical(correct, mut));
        Assert.True(kl > 1e-3, $"CUDA {mutant} mutant too close to the correct run (KL {kl:E2})");
    }

    [SkippableFact]
    public void Cuda_DecodeGraph_IsBypassedUnderAnAdapter_AndStillEngagesWithout()
    {
        var m = Model();
        bool? saved = CudaQwen3HybridDenseTransformerModel.DecodeGraphOverride;
        try
        {
            const int steps = 12;
            // The same token sequence in every arm: the CPU base greedy tokens first, then fixed filler ids.
            int[] toks = Enumerable.Range(0, steps).Select(i => i < _fx.Cpu["base"].Greedy.Length ? _fx.Cpu["base"].Greedy[i] : 1000 + i).ToArray();
            (List<float[]> Logits, (int Launches, int AheadHits, int Instantiations, int EagerFallbacks) Counts) Run(ILoraAdapter? adapter, bool graph, bool image)
            {
                CudaQwen3HybridDenseTransformerModel.DecodeGraphOverride = graph;
                int[] prompt = image ? _fx.Prompt : _fx.Text;
                var pos = Enumerable.Range(0, prompt.Length).ToArray();
                using var kv = m.CreateKvCache(256);
                m.ResetSequenceState();
                var before = m.DecodeGraphCounts;
                var rows = new List<float[]>();
                if (image)
                {
                    var spans = new[] { new ImageSpan(_fx.ImageStart, _fx.Image!) };
                    using var t = m.ForwardWithImages(prompt, pos, -1, spans, kv, true, adapter);
                    rows.Add(Row(t));
                }
                else
                {
                    using var t = m.Forward(prompt, pos, -1, kv, adapter, (IMtpState?)null, true);
                    rows.Add(Row(t));
                }
                for (int s = 0; s < steps; s++)
                {
                    using var step = m.Forward([toks[s]], [prompt.Length + s], -1, kv, adapter, (IMtpState?)null, true);
                    rows.Add(Row(step));
                }
                var after = m.DecodeGraphCounts;
                return (rows, (after.Launches - before.Launches, after.AheadHits - before.AheadHits, after.Instantiations - before.Instantiations, after.EagerFallbacks - before.EagerFallbacks));
            }

            foreach (bool image in new[] { false, true })
            {
                string kind = image ? "image prefill" : "text prefill";
                var eagerLora = Run(_fx.Adapter, graph: false, image);
                var graphLora = Run(_fx.Adapter, graph: true, image);
                var eagerBase = Run(null, graph: false, image);
                var graphBase = Run(null, graph: true, image);
                _out.WriteLine($"[{kind}] adapter, graph requested: launches {graphLora.Counts.Launches} instantiations {graphLora.Counts.Instantiations} fallbacks {graphLora.Counts.EagerFallbacks}");
                _out.WriteLine($"[{kind}] no adapter, graph requested: launches {graphBase.Counts.Launches} instantiations {graphBase.Counts.Instantiations} fallbacks {graphBase.Counts.EagerFallbacks}");
                Assert.Equal(0, graphLora.Counts.Launches);
                // After an image prefill the rope delta is non-zero and the step runs eagerly by design, so the engages-without control is only meaningful on text.
                if (!image) Assert.True(graphBase.Counts.Launches > 0, "without an adapter the decode graph must still engage (the control for the bypass assertion)");
                for (int s = 0; s < eagerLora.Logits.Count; s++)
                {
                    Assert.True(eagerLora.Logits[s].AsSpan().SequenceEqual(graphLora.Logits[s]), $"[{kind}] adapter: graph-requested decode differs from eager at step {s}");
                    Assert.True(eagerBase.Logits[s].AsSpan().SequenceEqual(graphBase.Logits[s]), $"[{kind}] no adapter: graphed decode differs from eager at step {s}");
                }
                Assert.False(eagerLora.Logits[^1].AsSpan().SequenceEqual(eagerBase.Logits[^1]), $"[{kind}] the adapter must change the decode logits (control)");
            }
        }
        finally { CudaQwen3HybridDenseTransformerModel.DecodeGraphOverride = saved; }
    }

    [SkippableFact]
    public void Cuda_Synthetic_AllTwelveSiteAdapter_MatchesCpu_ImageAndText()
    {
        var m = Model();
        var on = DriveImage(m, _fx.Synth);
        var onText = DriveText(m, _fx.Synth);
        _out.WriteLine($"synthetic effect KL(off||on) CPU image {PerStage(_fx.Cpu["base"], _fx.Cpu["synth_img"])}; text {PerStage(_fx.Cpu["text_base"], _fx.Cpu["synth_text"])}");
        _out.WriteLine($"synthetic CPU vs CUDA image {PerStage(_fx.Cpu["synth_img"], on)}; text {PerStage(_fx.Cpu["synth_text"], onText)}");
        var fails = new List<string>();
        foreach (var (tag, off, cpuOn, cu) in new[] { ("image", _fx.Cpu["base"], _fx.Cpu["synth_img"], on), ("text", _fx.Cpu["text_base"], _fx.Cpu["synth_text"], onText) })
        {
            Assert.True(MaxKl(off, cpuOn) > 1e-3, $"{tag}: the synthetic adapter must visibly act on CPU (control)");
            for (int st = 0; st < cpuOn.Logits.Length; st++)
            {
                double agree = Bonsai25ImageLoraTests.Kl(cpuOn.Logits[st], cu.Logits[st]);
                if (agree >= KlLimit) fails.Add($"{tag} stage {st}: KL {agree:E1}");
            }
        }
        Assert.Empty(fails);
    }

    [SkippableFact]
    public void Cuda_InputSideSitesOnly_CarryTheDelta_AndADroppedAdapterIsFarOutside()
    {
        var m = Model();
        double effImg = MaxKl(_fx.Cpu["base"], _fx.Cpu["sin_img"]), effText = MaxKl(_fx.Cpu["text_base"], _fx.Cpu["sin_text"]);
        _out.WriteLine($"input-sites-only adapter, CPU effect KL(off||on): image {effImg:E2}, text {effText:E2}");
        Assert.True(effImg > 3e-2 && effText > 3e-2, "the input-sites-only adapter must act far above the parity bound for the control to be detectable");
        var goodI = DriveImage(m, _fx.SynthInput);
        var goodT = DriveText(m, _fx.SynthInput);
        var offI = DriveImage(m, null);
        var offT = DriveText(m, null);
        double gi = MaxKl(_fx.Cpu["sin_img"], goodI), gt = MaxKl(_fx.Cpu["sin_text"], goodT), oi = MaxKl(_fx.Cpu["sin_img"], offI), ot = MaxKl(_fx.Cpu["sin_text"], offT);
        _out.WriteLine($"CUDA vs CPU, input-sites-only: with adapter image {gi:E2} text {gt:E2}; adapter dropped (substitution control) image {oi:E2} text {ot:E2}");
        Assert.True(gi < KlLimit && gt < KlLimit, "the input-side delta must match CPU within the bound");
        Assert.True(oi > KlLimit && ot > KlLimit, "dropping the adapter must fall outside the bound (the test can fail)");
    }

    [SkippableFact]
    public void Cuda_WeightedScaledAdapter_EqualsTheInnerAdapterAtTheSameEffectiveScale()
    {
        var m = Model();
        var w2 = DriveText(m, new ScaledLoraAdapter(_fx.Adapter!, 2f));
        var a2 = DriveText(m, new Bonsai25ImageLoraTests.ScaledAdapter(_fx.Adapter!, _fx.Adapter!.Alpha * 2f));
        var w1 = DriveText(m, _fx.Adapter);
        _out.WriteLine($"CUDA weighted(x2) vs alpha x2 max KL {MaxKl(a2, w2):E2}; CUDA weighted(x2) vs CPU weighted(x2) {PerStage(_fx.Cpu["text_w2"], w2)}");
        Assert.True(BitIdentical(a2, w2), "CUDA: the weighted view must equal the inner adapter at the same effective scale (every site staged)");
        Assert.False(BitIdentical(w1, w2), "control: weight 2 differs from weight 1");
        for (int st = 0; st < w2.Logits.Length; st++)
            Assert.True(Bonsai25ImageLoraTests.Kl(_fx.Cpu["text_w2"].Logits[st], w2.Logits[st]) < KlLimit, $"stage {st}: CUDA weighted x2 vs CPU weighted x2 over the bound");
    }

    [SkippableFact]
    public void Cuda_PlainAndMtpOverloads_BothApplyTheAdapter_AndAnMtpStateWithAnAdapterThrows()
    {
        var m = Model();
        Skip.IfNot(m.SupportsMtp, "checkpoint has no MTP head");
        int[] text = _fx.Text;
        var pos = Enumerable.Range(0, text.Length).ToArray();
        float[] Last(Func<DotLLM.Core.Tensors.ITensor> f) { using var t = f(); return Row(t); }
        using var kv0 = m.CreateKvCache(256); m.ResetSequenceState();
        float[] none = Last(() => m.Forward(text, pos, -1, kv0, (ILoraAdapter?)null, (IMtpState?)null, true));
        using var kv1 = m.CreateKvCache(256); m.ResetSequenceState();
        float[] plain = Last(() => m.Forward(text, pos, -1, kv1, _fx.Adapter, (IMtpState?)null, true));
        using var kv2 = m.CreateKvCache(256); m.ResetSequenceState();
        float[] viaPlainOverload = Last(() => m.Forward(text, pos, -1, kv2, _fx.Adapter));   // (adapter) overload, all rows; compare its last row
        _out.WriteLine($"KL(no adapter||(adapter,mtp:null)) {Bonsai25ImageLoraTests.Kl(none, plain):E2}; KL((adapter,mtp:null)||(adapter)) {Bonsai25ImageLoraTests.Kl(plain, viaPlainOverload):E2}");
        Assert.True(Bonsai25ImageLoraTests.Kl(none, plain) > 1e-4, "the (adapter, mtp) overload dropped the adapter");
        Assert.True(Bonsai25ImageLoraTests.Kl(none, viaPlainOverload) > 1e-4, "the plain (adapter) overload dropped the adapter");
        Assert.True(Bonsai25ImageLoraTests.Kl(plain, viaPlainOverload) < 1e-6, "the two adapter overloads disagree");
        using var mtp = m.CreateMtpState();
        using var kv3 = m.CreateKvCache(256); m.ResetSequenceState();
        Assert.Throws<NotSupportedException>(() => { using var _ = m.Forward(text, pos, -1, kv3, _fx.Adapter, mtp, true); });
    }

    [SkippableFact]
    public void Cuda_Vram_AdapterStagingCost_OnALongPrefill()
    {
        var m = Model();
        int[] ids = Enumerable.Range(0, 4096).Select(i => _fx.Text[i % _fx.Text.Length]).ToArray();
        var pos = Enumerable.Range(0, ids.Length).ToArray();
        static long Used() { CudaDriverApi.cuMemGetInfo_v2(out nuint free, out nuint total).ThrowOnError(); return (long)(total - free); }
        using (var kv = m.CreateKvCache(ids.Length + 8)) { m.ResetSequenceState(); using var _ = m.Forward(ids, pos, -1, kv, (ILoraAdapter?)null, (IMtpState?)null, true); }
        long baseline = Used();
        using (var kv = m.CreateKvCache(ids.Length + 8)) { m.ResetSequenceState(); using var _ = m.Forward(ids, pos, -1, kv, _fx.Adapter, (IMtpState?)null, true); }
        long withAdapter = Used();
        _out.WriteLine($"4096-token prefill: device used after no-adapter run {baseline / 1048576.0:F1} MiB, after the adapter run {withAdapter / 1048576.0:F1} MiB, delta {(withAdapter - baseline) / 1048576.0:F2} MiB");
        // Incremental growth only: the model is shared by the tests of this class, so an earlier test may already have staged the adapter and grown the
        // widen/temp scratch (then the delta is 0, as measured 2026-12-01). The staged size itself (F16 factors, 4.12 MiB for this adapter) is checked from the CLI
        // ledger in the PR comment. This asserts the long adapter prefill adds no large buffer (no per-row or per-token LoRA scratch).
        Assert.InRange(withAdapter - baseline, 0, 64L << 20);
    }

    private unsafe float[] Row(DotLLM.Core.Tensors.ITensor t)
    {
        int rows = t.Shape[0];
        var a = new float[_fx.Vocab];
        new ReadOnlySpan<float>((float*)t.DataPointer + (long)(rows - 1) * _fx.Vocab, _fx.Vocab).CopyTo(a);
        return a;
    }
}
