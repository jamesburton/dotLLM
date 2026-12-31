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

    private static Fx Open()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        string path = NemoChonkVulkanTests.TinyPath;
        Skip.IfNot(System.IO.File.Exists(path), $"tiny nemochonk parity file not generated ({path})");
        var file = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var dev = VulkanDevice.Create();
        var vk = VulkanNemoChonkTransformerModel.BuildFromGguf(dev, file, cfg, NemoChonkVulkanTests.SpvDir(), new NemoChonkVulkanOptions(NemoChonkVkActivation.F16, 512, AllowF32Weights: true));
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
    /// Split router (#2517, opt-in): the router logits from a multi-workgroup GEMV, stored in the activation type (F16 here), then a selection dispatch. The path is taken
    /// (<c>SplitRouterDispatches</c> grows), the decode logits stay within F16 noise of the one-dispatch router (NOT bit-identical: the logits are rounded to F16 and summed
    /// in another order), and the selection mutant that reads the neighbour expert's logit moves them far past that noise.
    /// </summary>
    [SkippableFact]
    public void SplitRouter_IsTaken_StaysWithinF16NoiseOfTheOneDispatchRouter_AndTheNeighbourLogitMutantFails()
    {
        using var f = Open();
        int V = f.Vk.Config.VocabSize;
        try
        {
            f.Vk.SplitRouterRows = 0;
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
        finally { f.Vk.SplitRouterRows = 0; }
    }
}
