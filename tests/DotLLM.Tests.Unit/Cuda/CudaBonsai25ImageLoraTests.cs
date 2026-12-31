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

    /// <summary>
    /// CUDA-vs-CPU KL bound for stage 0 of the TEXT prompt with the real AtomicChat adapter (the final prefill row). The int8-activation (W2A8) PQ2_0 kernels of the CPU and CUDA digitise any perturbation
    /// to a noise floor (docs/PRECISION.md E22, #2126), and the adapter cancels a 0.5 component to 0.001 at 128 sites, so ANY valid re-roll of the LoRA stage-1 tmp lands somewhere in that floor: two valid
    /// F32 reductions on the CPU alone differ by KL 6.6e-5 .. 1.5e-3 (sequential, reverse, the CUDA kernel's warp-tree order at block 32/64/128/256 with and without FMA, exact double, the normal CPU
    /// kernel; <c>Bonsai25LoraTmpBf16CpuReferenceTests</c>), and the BF16 tmp (the default since 2026-12-03) is one more re-roll: CUDA BF16-vs-F32 text KL 2.1e-3, CPU emulation 3.4e-4. The bound stays 5e-3
    /// (2.4x the largest measured re-roll, 3x the largest CPU order spread; not loosened for BF16) and applies to this stage only; every other stage and the image prompt keep <see cref="KlLimit"/>.
    /// A dropped adapter sits at the adapter's own effect (CPU 3.6e-2), 7x above this bound, so the bound can still fail (asserted below).
    /// </summary>
    private const double Stage0TextBound = 5e-3;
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
        _out.WriteLine($"TEXT no-adapter baseline, CUDA off vs CPU base per stage: {PerStage(cOff, off)}");
        var fails = new List<string>();
        for (int st = 0; st < cOff.Logits.Length; st++)
        {
            double ce = Bonsai25ImageLoraTests.Kl(cOff.Logits[st], cOn.Logits[st]), ve = Bonsai25ImageLoraTests.Kl(off.Logits[st], on.Logits[st]);
            double agree = Bonsai25ImageLoraTests.Kl(cOn.Logits[st], on.Logits[st]);
            if (ce > 1e-3 && ve < 0.1 * ce) fails.Add($"stage {st}: adapter effect CPU {ce:E1} but CUDA {ve:E1} (adapter dropped?)");
            double limit = st == 0 ? Stage0TextBound : KlLimit;
            if (st == 0 && ce < 5 * Stage0TextBound) fails.Add($"stage 0: the adapter's own effect KL {ce:E1} is under 5x the stage-0 bound, so a dropped adapter would not be detected");
            if (agree >= limit) fails.Add($"stage {st}: CUDA-vs-CPU with adapter KL {agree:E1} (bound {limit:E1})");
        }
        Assert.Empty(fails);
    }

    [SkippableTheory]
    [InlineData("twice")]
    [InlineData("skipAll")]
    [InlineData("dropScale")]
    public void Cuda_Mutants_ChangeTheOutput(string mutant)
    {
        var m = Model();
        // dropScale replaces alpha/rank by 1, so it needs an adapter whose scale is not already 1: a quarter-scale view of the real one.
        ILoraAdapter adapter = mutant == "dropScale" ? new Bonsai25ImageLoraTests.ScaledAdapter(_fx.Adapter!, _fx.Adapter!.Rank * 0.25f) : _fx.Adapter!;
        var correct = DriveImage(m, adapter);
        m.LoraMutCuda = mutant switch
        {
            "twice" => CudaQwen3HybridDenseTransformerModel.LoraMutantCuda.ApplyTwice,
            "dropScale" => CudaQwen3HybridDenseTransformerModel.LoraMutantCuda.DropScale,
            _ => CudaQwen3HybridDenseTransformerModel.LoraMutantCuda.SkipAll,
        };
        Bonsai25ImageLoraTests.Run mut;
        try { mut = DriveImage(m, adapter); }
        finally { m.LoraMutCuda = CudaQwen3HybridDenseTransformerModel.LoraMutantCuda.None; }
        double kl = MaxKl(correct, mut);
        _out.WriteLine($"CUDA {mutant}: max KL(correct||mutant) {kl:E3}");
        Assert.False(BitIdentical(correct, mut));
        Assert.True(kl > 1e-3, $"CUDA {mutant} mutant too close to the correct run (KL {kl:E2})");
    }

    /// <summary>
    /// #2110: the decode graph stays engaged under an adapter, graph output equals eager output exactly (through adapter switches), and a graph captured ahead
    /// for one adapter is never replayed under another adapter or none. The <c>StaleGraphKey</c> mutant (the adapter identity dropped from the capture-ahead key)
    /// must be caught by the same sequence.
    /// </summary>
    [SkippableFact]
    public void Cuda_DecodeGraph_EngagesUnderAnAdapter_MatchesEager_AndNeverReplaysAStaleGraph()
    {
        var m = Model();
        bool? saved = CudaQwen3HybridDenseTransformerModel.DecodeGraphOverride;
        var twice = new Bonsai25ImageLoraTests.ScaledAdapter(_fx.Adapter!, _fx.Adapter!.Alpha * 2f);
        try
        {
            const int steps = 14;
            // Adapter per decode step: A x3, none x3, A x2, 2A x3, A x3. Every switch is a place where a stale ahead-capture could replay; none -> A (step 6) re-uses the
            // staged adapter with no re-staging and no epoch bump, so only the adapter-identity key stops a graph captured under none from replaying there.
            ILoraAdapter?[] plan = new ILoraAdapter?[steps];
            for (int i = 0; i < steps; i++) plan[i] = i < 3 ? _fx.Adapter : i < 6 ? null : i < 8 ? _fx.Adapter : i < 11 ? twice : _fx.Adapter;
            int[] toks = Enumerable.Range(0, steps).Select(i => i < _fx.Cpu["text_base"].Greedy.Length ? _fx.Cpu["text_base"].Greedy[i] : 1000 + i).ToArray();

            (List<float[]> Logits, (int Launches, int AheadHits, int Instantiations, int EagerFallbacks) Counts) Run(bool graph, ILoraAdapter?[] adapters, bool[]? tmpBf16 = null)
            {
                CudaQwen3HybridDenseTransformerModel.DecodeGraphOverride = graph;
                var prompt = _fx.Text;
                var pos = Enumerable.Range(0, prompt.Length).ToArray();
                using var kv = m.CreateKvCache(256);
                m.ResetSequenceState();
                var before = m.DecodeGraphCounts;
                var rows = new List<float[]>();
                using (var t = m.Forward(prompt, pos, -1, kv, _fx.Adapter, (IMtpState?)null, true)) rows.Add(Row(t));
                for (int s = 0; s < steps; s++)
                {
                    if (tmpBf16 is not null) m.LoraTmpBf16Override = tmpBf16[s];
                    using var step = m.Forward([toks[s]], [prompt.Length + s], -1, kv, adapters[s], (IMtpState?)null, true);
                    rows.Add(Row(step));
                }
                m.LoraTmpBf16Override = null;
                var after = m.DecodeGraphCounts;
                return (rows, (after.Launches - before.Launches, after.AheadHits - before.AheadHits, after.Instantiations - before.Instantiations, after.EagerFallbacks - before.EagerFallbacks));
            }

            var eager = Run(graph: false, plan);
            var graphed = Run(graph: true, plan);
            _out.WriteLine($"adapter switch plan, graph: launches {graphed.Counts.Launches} aheadHits {graphed.Counts.AheadHits} instantiations {graphed.Counts.Instantiations} fallbacks {graphed.Counts.EagerFallbacks}; eager launches {eager.Counts.Launches}");
            Assert.Equal(0, eager.Counts.Launches);
            Assert.True(graphed.Counts.Launches >= steps - 2, "the decode graph must engage under an adapter (launches " + graphed.Counts.Launches + ")");
            for (int s = 0; s < eager.Logits.Count; s++)
                Assert.True(eager.Logits[s].AsSpan().SequenceEqual(graphed.Logits[s]), $"graph decode differs from eager at step {s} (adapter switches at 3, 6, 8, 11)");

            // Controls: switching adapters really changes the decode logits, so a stale replay would be visible.
            var allA = new ILoraAdapter?[steps]; Array.Fill(allA, _fx.Adapter);
            var eagerAllA = Run(graph: false, allA);
            Assert.False(eager.Logits[1 + 4].AsSpan().SequenceEqual(eagerAllA.Logits[1 + 4]), "control: switching to no adapter must change the step-4 logits");
            Assert.False(eager.Logits[1 + 8].AsSpan().SequenceEqual(eagerAllA.Logits[1 + 8]), "control: switching to a 2x adapter must change the step-8 logits");

            // Mutant: drop the adapter identity from the capture-ahead key. The step after each switch then replays the previous adapter's graph.
            m.LoraMutCuda = CudaQwen3HybridDenseTransformerModel.LoraMutantCuda.StaleGraphKey;
            List<float[]> stale;
            try { stale = Run(graph: true, plan).Logits; }
            finally { m.LoraMutCuda = CudaQwen3HybridDenseTransformerModel.LoraMutantCuda.None; }
            int differing = Enumerable.Range(0, stale.Count).Count(s => !eager.Logits[s].AsSpan().SequenceEqual(stale[s]));
            _out.WriteLine($"StaleGraphKey mutant: {differing} of {stale.Count} steps differ from eager");
            Assert.True(differing > 0, "the stale-graph mutant was not detected: the test cannot see a graph replayed under the wrong adapter");

            // Same adapter throughout, the tmp storage flips F32 -> BF16 -> F32 (steps 0-3, 4-7, 8-): the graph captured ahead under the other mode must not replay.
            bool[] modes = Enumerable.Range(0, steps).Select(i => i is >= 4 and < 8).ToArray();
            var eagerFlip = Run(graph: false, allA, modes);
            var graphFlip = Run(graph: true, allA, modes);
            Assert.True(graphFlip.Counts.Launches >= steps - 2, "the graph must engage across tmp-mode flips");
            for (int s = 0; s < eagerFlip.Logits.Count; s++)
                Assert.True(eagerFlip.Logits[s].AsSpan().SequenceEqual(graphFlip.Logits[s]), $"tmp-mode flip: graph decode differs from eager at step {s}");
            Assert.False(Enumerable.Range(1, steps).All(s => eagerFlip.Logits[s].AsSpan().SequenceEqual(eagerAllA.Logits[s])), "control: F32 vs BF16 tmp must differ somewhere, or the flip test cannot see a stale mode");
            m.LoraMutCuda = CudaQwen3HybridDenseTransformerModel.LoraMutantCuda.StaleGraphKey;
            List<float[]> staleFlip;
            try { staleFlip = Run(graph: true, allA, modes).Logits; }
            finally { m.LoraMutCuda = CudaQwen3HybridDenseTransformerModel.LoraMutantCuda.None; }
            Assert.True(Enumerable.Range(0, staleFlip.Count).Any(s => !eagerFlip.Logits[s].AsSpan().SequenceEqual(staleFlip[s])), "the tmp-mode stale-graph mutant was not detected");

            // No adapter -> graph still engages and still equals eager (the plain path is untouched).
            var none = new ILoraAdapter?[steps];
            var eagerNone = Run(graph: false, none);
            var graphNone = Run(graph: true, none);
            Assert.True(graphNone.Counts.Launches > 0, "without an adapter the decode graph must still engage");
            for (int s = 2; s < eagerNone.Logits.Count; s++)   // row 0 is the prefill, row 1 the first decode step (both ran under the prefill adapter)
                Assert.True(eagerNone.Logits[s].AsSpan().SequenceEqual(graphNone.Logits[s]), $"no adapter: graphed decode differs from eager at step {s}");
        }
        finally { CudaQwen3HybridDenseTransformerModel.DecodeGraphOverride = saved; m.LoraMutCuda = CudaQwen3HybridDenseTransformerModel.LoraMutantCuda.None; }
    }

    /// <summary>
    /// #2110 evaluation (precision rule 1): the stage-1 tmp stored as BF16 instead of F32, same kernels otherwise, real adapter on the real checkpoint, image and
    /// text prompts, teacher-forced. Reports KL / max |dlogit| of BF16-tmp vs F32-tmp next to the F32 rerun noise and the adapter effect, and decode time per token
    /// for both. The only assertion is the existing 3e-3 KL bound; the numbers are the point.
    /// </summary>
    [SkippableFact]
    public void Cuda_Bf16Tmp_VsF32Tmp_KlLogitDeltaAndDecodeTime()
    {
        var m = Model();
        try
        {
            foreach (bool image in new[] { true, false })
            {
                Bonsai25ImageLoraTests.Run Go(bool bf16)
                {
                    m.LoraTmpBf16Override = bf16;
                    return image ? DriveImage(m, _fx.Adapter) : DriveText(m, _fx.Adapter);
                }
                var f32 = Go(false); var bf = Go(true); var f32b = Go(false);
                double kl = MaxKl(f32, bf), noise = MaxKl(f32, f32b);
                double abs = Enumerable.Range(0, f32.Logits.Length).Max(s => Enumerable.Range(0, f32.Logits[s].Length).Max(i => Math.Abs(f32.Logits[s][i] - bf.Logits[s][i])));
                _out.WriteLine($"CUDA {(image ? "image" : "text")}: BF16-tmp vs F32-tmp max KL {kl:E2}, max|dlogit| {abs:E2}, bit-identical {BitIdentical(f32, bf)}; F32 rerun KL {noise:E2}; PerStage {PerStage(f32, bf)}");
                Assert.True(kl < KlLimit);
            }
            // Decode time per token, alternated, graph engaged (adapter, text prompt).
            double Time(bool bf16)
            {
                m.LoraTmpBf16Override = bf16;
                var prompt = _fx.Text;
                using var kv = m.CreateKvCache(256);
                m.ResetSequenceState();
                using (var t = m.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, kv, _fx.Adapter, (IMtpState?)null, true)) { }
                for (int s = 0; s < 4; s++) { using var w = m.Forward([198], [prompt.Length + s], -1, kv, _fx.Adapter, (IMtpState?)null, true); }
                var sw = System.Diagnostics.Stopwatch.StartNew();
                const int n = 48;
                for (int s = 4; s < 4 + n; s++) { using var w = m.Forward([198], [prompt.Length + s], -1, kv, _fx.Adapter, (IMtpState?)null, true); }
                return sw.Elapsed.TotalMilliseconds / n;
            }
            var f = new List<double>(); var b = new List<double>();
            Time(false); Time(true);
            for (int rep = 0; rep < 4; rep++) { f.Add(Time(false)); b.Add(Time(true)); }
            _out.WriteLine($"CUDA decode ms/token with adapter: F32-tmp {string.Join(" ", f.Select(x => x.ToString("F1")))}; BF16-tmp {string.Join(" ", b.Select(x => x.ToString("F1")))}");
        }
        finally { m.LoraTmpBf16Override = null; }
    }

    /// <summary>
    /// A re-staging that fails (here an F32 factor outside the F16 range) must leave the previously staged adapter live and unchanged: the old factors are freed only
    /// after the new ones are staged. Dispose-first would leave <c>_loraWeights</c> pointing at freed memory with the old <c>Source</c> still set.
    /// </summary>
    [SkippableFact]
    public unsafe void Cuda_FailedRestaging_LeavesThePreviousAdapterLiveAndCorrect()
    {
        var m = Model();
        var good = _fx.Adapter!;
        var before = DriveText(m, good);
        var site = good.EnumerateWeights()!.First();
        var bad = new LoraAdapter("out-of-f16-range", 1, 1f, good.TargetModules);
        nint b = LoraAdapter.AllocAligned((long)site.Weights.InputDim), a = LoraAdapter.AllocAligned((long)site.Weights.OutputDim);
        for (int i = 0; i < site.Weights.InputDim; i++) ((float*)b)[i] = 1e6f;
        for (int i = 0; i < site.Weights.OutputDim; i++) ((float*)a)[i] = 1e-3f;
        bad.AddLayerWeights(site.Layer, site.Proj, new LoraLayerWeights(a, b, site.Weights.InputDim, site.Weights.OutputDim));
        // #2143 / #2152: the host types this staging failure as a refusal (LoraNotSupportedException, server 400), naming the adapter and the F16 range; the raw ArgumentException is the uploader's.
        var refusal = Assert.Throws<LoraNotSupportedException>(() => DriveText(m, bad));
        Assert.Contains("does not fit F16", refusal.Message);
        var state = m.LoraWeightsStateForTest;
        Assert.Same(good, state.Source);
        Assert.True(state.Live, "the previous adapter's factors were freed by the failed re-staging");
        var after = DriveText(m, good);
        Assert.True(BitIdentical(before, after), "decode with the previous adapter changed after a failed re-staging");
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
    public void Cuda_PlainAndMtpOverloads_BothApplyTheAdapter_AndAnMtpStateCapturesUnderTheAdapter()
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
        // #2143: the MTP-capturing forward applies the adapter (it used to throw): same last row as (adapter, mtp: null), and the state captured every row.
        float[] withMtp = Last(() => m.Forward(text, pos, -1, kv3, _fx.Adapter, mtp, true));
        Assert.True(Bonsai25ImageLoraTests.Kl(plain, withMtp) < 1e-6, "the MTP-capturing adapter forward disagrees with the (adapter, mtp: null) forward");
        Assert.Equal(text.Length, mtp!.CurrentLength);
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
