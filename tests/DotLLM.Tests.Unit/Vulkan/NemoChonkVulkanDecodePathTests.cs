using System.Runtime.InteropServices;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Model-level coverage of the host paths of #2517 that the kernel tests cannot reach: the one-lane-per-block MXFP4 expert dispatch (<c>MxDecodeKernels</c>, F16 arm) and the
/// mid-forward submit of the decode forward (<c>DecodeSplitLayers</c>). On the tiny PARITY file (MXFP4 experts, latent 32, expert width 64, top 2): the dec path is actually taken
/// (<c>MxDecDispatches</c> grows), its logits match the olala-body path within F16 reduction-order noise, <c>DecodeSplitLayers</c> 0 vs 1 is bit-identical, and every
/// deliberately wrong form (shader mutants through the host's spec-constant mapping, and a host-side swapped binding) moves the logits far past that noise.
/// </summary>
public sealed class NemoChonkVulkanDecodePathTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkVulkanDecodePathTests(ITestOutputHelper output) => _output = output;

    private sealed class Fx : IDisposable
    {
        public required GgufFile File; public required VulkanDevice Device; public required VulkanNemoChonkTransformerModel Vk; public required int[] Ids;
        public void Dispose() { Vk.Dispose(); Device.Dispose(); File.Dispose(); }
    }

    private static Fx Open(NemoChonkVkActivation arm = NemoChonkVkActivation.F16)
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        string path = NemoChonkVulkanTests.TinyPath;
        Skip.IfNot(System.IO.File.Exists(path), $"tiny nemochonk parity file not generated ({path})");
        var file = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var dev = VulkanDevice.Create();
        var vk = VulkanNemoChonkTransformerModel.BuildFromGguf(dev, file, cfg, NemoChonkVulkanTests.SpvDir(), new NemoChonkVulkanOptions(arm, 512, AllowF32Weights: true));
        var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
        int[] enc = tok.Encode(System.IO.File.ReadAllText(Path.Combine(Path.GetDirectoryName(path)!, "tiny-corpus.txt")));
        int skip = enc[0] == 1 ? 1 : 0;
        var ids = new int[40]; ids[0] = 1;
        for (int i = 1; i < ids.Length; i++) ids[i] = enc[skip + (i - 1) % (enc.Length - skip)];
        return new Fx { File = file, Device = dev, Vk = vk, Ids = ids };
    }

    /// <summary>Prefill of 12 tokens, then single-token decode forwards (the per-row expert path, one-row split submit) teacher-forced to the end; returns every decode row's logits.</summary>
    private static float[] Decode(Fx f, bool mxDec, int splitLayers, NemoChonkVkMutant mutant, out long dispatches)
    {
        int V = f.Vk.Config.VocabSize, P = 12;
        f.Vk.MxDecodeKernels = mxDec; f.Vk.Mutant = mutant;
        int saved = VulkanNemoChonkTransformerModel.DecodeSplitLayers;
        VulkanNemoChonkTransformerModel.DecodeSplitLayers = splitLayers;
        try
        {
            long before = f.Vk.MxDecDispatches;
            f.Vk.ResetSequenceState();
            using (f.Vk.Forward(f.Ids.AsSpan(0, P), Enumerable.Range(0, P).ToArray(), -1, null, lastTokenLogitsOnly: true)) { }
            var all = new float[(f.Ids.Length - P) * V];
            for (int t = P; t < f.Ids.Length; t++)
            {
                using var r = f.Vk.Forward([f.Ids[t]], [t], -1, null, lastTokenLogitsOnly: true);
                NemoChonkVulkanTests.Rows(r, 1, V).CopyTo(all, (t - P) * V);
            }
            dispatches = f.Vk.MxDecDispatches - before;
            return all;
        }
        finally { VulkanNemoChonkTransformerModel.DecodeSplitLayers = saved; f.Vk.Mutant = NemoChonkVkMutant.None; }
    }

    private static double MeanKl(float[] a, float[] b, int V)
    {
        int rows = a.Length / V; double s = 0;
        for (int r = 0; r < rows; r++) s += NemoChonkVulkanTests.Kl(a.AsSpan(r * V, V), b.AsSpan(r * V, V));
        return s / rows;
    }

    [SkippableFact]
    public void MxDecodeKernels_AreTaken_MatchOlalaBodies_SplitIsBitIdentical_AndHostMutantsFail()
    {
        using var f = Open();
        int V = f.Vk.Config.VocabSize;
        var off = Decode(f, false, 1, NemoChonkVkMutant.None, out long offDispatches);
        var on = Decode(f, true, 1, NemoChonkVkMutant.None, out long onDispatches);
        Assert.Equal(0, offDispatches);
        Assert.True(onDispatches > 0, "the one-lane-per-block expert kernels were never dispatched on the F16 arm");
        // 28 decode tokens + the 12-token prefill rows, each MoE layer: one up + one down dispatch (per-row path)
        _output.WriteLine($"MxDecDispatches: {onDispatches} (off: {offDispatches})");
        double clean = MeanKl(off, on, V);
        _output.WriteLine($"dec kernels vs olala bodies: mean KL {clean:E3}");
        Assert.True(clean < 1e-4, $"the dec kernels diverge from the olala bodies: mean KL {clean:E3}");

        var noSplit = Decode(f, true, 0, NemoChonkVkMutant.None, out _);
        var split2 = Decode(f, true, 2, NemoChonkVkMutant.None, out _);
        Assert.True(on.AsSpan().SequenceEqual(noSplit), "DecodeSplitLayers 1 vs 0 is not bit-identical");
        Assert.True(on.AsSpan().SequenceEqual(split2), "DecodeSplitLayers 1 vs 2 is not bit-identical");

        // Prove the test can fail: the shader mutants only change the output if the host forwards spec[7] into the dec kernels; the swapped-binding mutant is host-only.
        foreach (var m in new[] { NemoChonkVkMutant.Mxfp4DecDropLastBlock, NemoChonkVkMutant.Mxfp4DecIgnoreSlotWeight, NemoChonkVkMutant.Mxfp4DecNoFunnel, NemoChonkVkMutant.Mxfp4DecSwapSelBindings })
        {
            long d = 0; double kl;
            try { var bad = Decode(f, true, 1, m, out d); kl = MeanKl(off, bad, V); }
            catch (InvalidOperationException ex) when (ex.Message.Contains("non-finite logit", StringComparison.Ordinal)) { kl = double.PositiveInfinity; d = 1; }   // the F16 overflow guard fired: the mutant destroyed the output
            _output.WriteLine($"{m}: dispatches {d}, mean KL vs olala bodies {kl:E3}");
            Assert.True(d > 0);
            Assert.True(kl > Math.Max(10 * clean, 1e-3), $"{m} survived at model level: mean KL {kl:E3} (clean {clean:E3})");
        }
    }
    /// <summary>All-row logits of one 12-token prefill forward (the T &gt; 1 path).</summary>
    private static float[] Prefill(Fx f)
    {
        int V = f.Vk.Config.VocabSize, P = 12;
        f.Vk.ResetSequenceState();
        using var r = f.Vk.Forward(f.Ids.AsSpan(0, P), Enumerable.Range(0, P).ToArray(), -1, null, lastTokenLogitsOnly: false);
        return NemoChonkVulkanTests.Rows(r, P, V);
    }

    /// <summary>
    /// Router-before-mixer (#2517): each MoE layer's router and latent down are recorded before the mixer. The order is actually taken (<c>EarlyRouteLayers</c> grows), decode
    /// and prefill logits are BIT-identical to the old order, and the mutant that records them before the layer's MoE read (so the router sees the previous layer's read)
    /// moves the logits; the same mutant with the switch off changes nothing (it only exists on the new path).
    /// </summary>
    [SkippableFact]
    public void RouteBeforeMixer_IsTaken_IsBitIdenticalToTheLateOrder_AndTheBeforeReadMutantFails()
    {
        using var f = Open();
        int V = f.Vk.Config.VocabSize;
        try
        {
            f.Vk.RouteBeforeMixer = false;
            long e0 = f.Vk.EarlyRouteLayers;
            var late = Decode(f, true, 1, NemoChonkVkMutant.None, out _);
            var latePre = Prefill(f);
            Assert.Equal(e0, f.Vk.EarlyRouteLayers);
            var lateMut = Decode(f, true, 1, NemoChonkVkMutant.RouteBeforeMoeRead, out _);
            Assert.True(late.AsSpan().SequenceEqual(lateMut), "the RouteBeforeMoeRead mutant changed the late order: it must only exist on the router-before-mixer path");

            f.Vk.RouteBeforeMixer = true;
            long e1 = f.Vk.EarlyRouteLayers;
            var early = Decode(f, true, 1, NemoChonkVkMutant.None, out _);
            long taken = f.Vk.EarlyRouteLayers - e1;
            var earlyPre = Prefill(f);
            _output.WriteLine($"EarlyRouteLayers: {taken} over 1 prefill + {f.Ids.Length - 12} decode forwards");
            Assert.True(taken > 0, "the router was never recorded before the mixer");
            Assert.True(MemoryMarshal.AsBytes(late.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(early.AsSpan())), "router-before-mixer decode logits are not bit-identical to the late order");
            Assert.True(MemoryMarshal.AsBytes(latePre.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(earlyPre.AsSpan())), "router-before-mixer prefill logits are not bit-identical to the late order");

            double kl;
            try { var bad = Decode(f, true, 1, NemoChonkVkMutant.RouteBeforeMoeRead, out _); kl = MeanKl(late, bad, V); }
            catch (InvalidOperationException ex) when (ex.Message.Contains("non-finite logit", StringComparison.Ordinal)) { kl = double.PositiveInfinity; }
            _output.WriteLine($"RouteBeforeMoeRead: mean KL vs the late order {kl:E3}");
            Assert.True(kl > 1e-3, $"RouteBeforeMoeRead survived: mean KL {kl:E3}");
        }
        finally { f.Vk.RouteBeforeMixer = true; }
    }
    /// <summary>
    /// Split router, F16-logit measurement form (#2517): the router logits from a multi-workgroup GEMV, stored in the activation type (F16 here), then a selection dispatch. The path is taken
    /// (<c>SplitRouterDispatches</c> grows), the decode logits stay within F16 noise of the one-dispatch router (NOT bit-identical: the logits are rounded to F16 and summed
    /// in another order), and the selection mutant that reads the neighbour expert's logit moves them far past that noise.
    /// </summary>
    [SkippableFact]
    public void SplitRouter_IsTaken_StaysWithinF16NoiseOfTheOneDispatchRouter_AndTheNeighbourLogitMutantFails()
    {
        using var f = Open();
        int V = f.Vk.Config.VocabSize;
        int rows0 = f.Vk.SplitRouterRows; var logits0 = f.Vk.SplitRouterLogits;
        try
        {
            f.Vk.SplitRouterRows = 0; f.Vk.SplitRouterLogits = NemoChonkSplitLogits.Activation;
            long d0 = f.Vk.SplitRouterDispatches;
            var one = Decode(f, true, 1, NemoChonkVkMutant.None, out _);
            Assert.Equal(d0, f.Vk.SplitRouterDispatches);
            var oneMut = Decode(f, true, 1, NemoChonkVkMutant.SplitRouterNeighbourLogit, out _);
            Assert.True(one.AsSpan().SequenceEqual(oneMut), "the split-router mutant changed the one-dispatch router");

            f.Vk.SplitRouterRows = 8;
            var split = Decode(f, true, 1, NemoChonkVkMutant.None, out _);
            long taken = f.Vk.SplitRouterDispatches - d0;
            Assert.True(taken > 0, "the split router was never recorded");
            double clean = MeanKl(one, split, V);
            int flips = 0;
            for (int r = 0; r < one.Length / V; r++) if (NemoChonkVulkanTests.Argmax(one.AsSpan(r * V, V)) != NemoChonkVulkanTests.Argmax(split.AsSpan(r * V, V))) flips++;
            _output.WriteLine($"SplitRouterDispatches {taken}; split vs one-dispatch router: mean KL {clean:E3}, top-1 flips {flips}/{one.Length / V}");
            Assert.True(clean < 1e-4, $"the split router diverges from the one-dispatch router: mean KL {clean:E3}");

            double kl;
            try { var bad = Decode(f, true, 1, NemoChonkVkMutant.SplitRouterNeighbourLogit, out _); kl = MeanKl(one, bad, V); }
            catch (InvalidOperationException ex) when (ex.Message.Contains("non-finite logit", StringComparison.Ordinal)) { kl = double.PositiveInfinity; }
            _output.WriteLine($"SplitRouterNeighbourLogit: mean KL vs the one-dispatch router {kl:E3}");
            Assert.True(kl > Math.Max(10 * clean, 1e-3), $"SplitRouterNeighbourLogit survived: mean KL {kl:E3} (clean {clean:E3})");
        }
        finally { f.Vk.SplitRouterRows = rows0; f.Vk.SplitRouterLogits = logits0; }
    }

    /// <summary>
    /// Split router with F32 logits (#2517, the signed-off precision rule 1 exception): <c>nemochonk_route_logits</c> scans the router in the one-dispatch router's own
    /// accumulation order and stores F32, so the claim is BIT identity with the one-dispatch router, for decode and for prefill rows, on the production F16 arm and on the
    /// F32 activation arm (where the routing weights are stored F32, so one ULP of a logit reaches the output).
    /// Proof the test can fail: the same F32 store filled by the ordinary GEMV (another summation order) and the FMA-order mutant are numerically equivalent and must NOT be
    /// bit-identical on the F32 arm; the dropped-term, reversed-quad and neighbour-logit mutants must move the KL; every mutant is inert with the split off.
    /// </summary>
    [SkippableTheory]
    [InlineData(NemoChonkVkActivation.F16)]
    [InlineData(NemoChonkVkActivation.F32)]
    public void SplitRouterF32_IsTaken_IsBitIdenticalToTheOneDispatchRouter_AndWrongFormsAreNot(NemoChonkVkActivation arm)
    {
        using var f = Open(arm);
        Skip.IfNot(f.Device.SubgroupSize == 64, $"the F32 split-router scan kernel is only taken on wave64 devices (subgroup size {f.Device.SubgroupSize})");
        int V = f.Vk.Config.VocabSize;
        int rows0 = f.Vk.SplitRouterRows; var logits0 = f.Vk.SplitRouterLogits;
        // The shipped default (no switch set): decode and chunks of up to 8 rows take the split router with F32 logits; a 12-row prefill chunk does not.
        if (Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_ROUTE_SPLIT") is null && Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_ROUTE_LOGITS") is null)
        {
            Assert.Equal(NemoChonkSplitLogits.F32, logits0);
            Assert.True(f.Vk.SplitRouterTaken(1) && f.Vk.SplitRouterTaken(8) && !f.Vk.SplitRouterTaken(12), "the split router is not the decode default");
        }
        static bool Same(float[] a, float[] b) => MemoryMarshal.AsBytes(a.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(b.AsSpan()));
        NemoChonkVkMutant[] gross = [NemoChonkVkMutant.SplitRouterScanDropTerm, NemoChonkVkMutant.SplitRouterScanQuadReversed, NemoChonkVkMutant.SplitRouterNeighbourLogit];
        try
        {
            f.Vk.SplitRouterRows = 0; f.Vk.SplitRouterLogits = NemoChonkSplitLogits.F32;
            long d0 = f.Vk.SplitRouterDispatches;
            var one = Decode(f, true, 1, NemoChonkVkMutant.None, out _);
            var onePre = Prefill(f);
            foreach (var m in gross.Append(NemoChonkVkMutant.SplitRouterScanFmaReversed))
                Assert.True(Same(one, Decode(f, true, 1, m, out _)), $"{m} changed the one-dispatch router: it must only exist on the split path");
            Assert.Equal(d0, f.Vk.SplitRouterDispatches);

            f.Vk.SplitRouterRows = int.MaxValue;
            Assert.True(f.Vk.SplitRouterTaken(12));
            var split = Decode(f, true, 1, NemoChonkVkMutant.None, out _);
            long taken = f.Vk.SplitRouterDispatches - d0;
            var splitPre = Prefill(f);
            _output.WriteLine($"{arm}: SplitRouterDispatches {taken}; F32 split vs one-dispatch: decode mean KL {MeanKl(one, split, V):E3}, bit-identical {Same(one, split)}; prefill bit-identical {Same(onePre, splitPre)}");
            Assert.True(taken > 0, "the split router was never recorded");
            Assert.True(Same(one, split), "F32 split-router decode logits are not bit-identical to the one-dispatch router");
            Assert.True(Same(onePre, splitPre), "F32 split-router prefill logits are not bit-identical to the one-dispatch router");

            // Substitution: the same F32 store, filled in another summation order. Numerically equivalent, so only bit identity can tell it apart.
            f.Vk.SplitRouterLogits = NemoChonkSplitLogits.F32Gemv;
            var gemv = Decode(f, true, 1, NemoChonkVkMutant.None, out _);
            f.Vk.SplitRouterLogits = NemoChonkSplitLogits.Activation;
            var act = Decode(f, true, 1, NemoChonkVkMutant.None, out _);
            f.Vk.SplitRouterLogits = NemoChonkSplitLogits.F32;
            var fmaRev = Decode(f, true, 1, NemoChonkVkMutant.SplitRouterScanFmaReversed, out _);
            _output.WriteLine($"{arm}: F32-GEMV logits: bit-identical {Same(one, gemv)}, mean KL {MeanKl(one, gemv, V):E3}; activation-type logits: bit-identical {Same(one, act)}, mean KL {MeanKl(one, act, V):E3}; " +
                              $"SplitRouterScanFmaReversed: bit-identical {Same(one, fmaRev)}, mean KL {MeanKl(one, fmaRev, V):E3}");
            if (arm == NemoChonkVkActivation.F32)
            {
                Assert.False(Same(one, gemv), "the GEMV-ordered F32 logits are bit-identical to the one-dispatch router: this fixture cannot tell a summation order apart");
                Assert.False(Same(one, fmaRev), "SplitRouterScanFmaReversed survived: the fixture cannot see a rounding-order change in the scan");
            }
            // On the F16 arm the routing weights are rounded to F16 on store, and on this tiny file that rounding absorbs even F16 logits (measured: every form above
            // is bit-identical there). The F32 arm is the sensitive control; the real model sees the storage type on the F16 arm (NemoChonkVulkanRealModelTests).

            foreach (var m in gross)
            {
                double kl;
                try { var bad = Decode(f, true, 1, m, out _); kl = MeanKl(one, bad, V); }
                catch (InvalidOperationException ex) when (ex.Message.Contains("non-finite logit", StringComparison.Ordinal)) { kl = double.PositiveInfinity; }
                _output.WriteLine($"{arm}: {m}: mean KL vs the one-dispatch router {kl:E3}");
                Assert.True(kl > 1e-3, $"{m} survived: mean KL {kl:E3}");
            }
        }
        finally { f.Vk.SplitRouterRows = rows0; f.Vk.SplitRouterLogits = logits0; }
    }
}
