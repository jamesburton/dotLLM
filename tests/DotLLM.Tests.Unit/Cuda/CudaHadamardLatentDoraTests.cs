using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Cpu.Threading;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Tests.Unit.Models.Lora;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// DoRA at the embedding / LM head of a HADAMARD-LATENT checkpoint (Bonsai, #2333): the stored tables are rotated, the adapter and peft's norms live in the ORIGINAL basis. The g of the
/// embedding is a norm over the VOCABULARY axis (rotating the hidden axis mixes columns), and the head's <c>||W + s dW||</c> is not rotation invariant because dW is not rotated.
/// Oracle: the SAME host on a fold model whose stored tables are <c>Forward(g (.) (W_orig + s dW))</c>, merged in double by <see cref="ModelSiteLoraKit"/> (independent of every kernel and of
/// ComputeG). The tables are column-shaped in the original basis (column amplitudes 0.25..3), so a g taken from the rotated rows (the mutant) is far from the right one.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaHadamardLatentDoraTests : IDisposable
{
    private const int V = ModelSiteLoraKit.Vocab, H = SyntheticQwen35HybridDenseMtpGguf.HiddenSize;
    private static readonly int[] Ids = [1, 300, 7, 299, 4];
    private readonly List<IDisposable> _owned = [];

    public void Dispose() { CudaModelSiteLora.TestOverride = CudaModelSiteLora.Mutant.None; for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); }

    private static string Ptx()
    {
        string lib = RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "nvcuda.dll" : "libcuda.so.1";
        bool ok = NativeLibrary.TryLoad(lib, out nint h);
        if (ok) NativeLibrary.Free(h);
        Skip.IfNot(ok && CudaDevice.IsAvailable(), "No CUDA GPU");
        foreach (var d in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            string full = Path.GetFullPath(d);
            if (Directory.Exists(full) && File.Exists(Path.Combine(full, "lora_embed_gather.ptx")) && File.Exists(Path.Combine(full, "hadamard_fwht.ptx"))) return full;
        }
        Skip.If(true, "lora_embed_gather.ptx / hadamard_fwht.ptx not found (rebuild native/ptx)");
        return "";
    }

    private static byte[] Gguf(float[] embStored, float[] headStored) => SyntheticQwen35HybridDenseMtpGguf.Build(withMtp: false, tiedOutput: false, vocabOverride: V,
        gdnKeyHeads: SyntheticHadamardFold.GdnKeyHeads, gdnValueHeads: SyntheticHadamardFold.GdnValueHeads, editTensor: (name, values) => name switch
        {
            "token_embd.weight" => embStored,
            "output.weight" => headStored,
            _ => values,
        });

    private (ModelConfig Folded, HadamardActivationRotator Rot) FoldSetup()
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-hadlora-cfg-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, Gguf(new float[V * H], new float[V * H]));
        _owned.Add(new TempFileDisposer(path));
        using var gguf = GgufFile.Open(path);
        var baseConfig = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var folded = baseConfig with { HadamardFold = SyntheticHadamardFold.For(baseConfig) };
        return (folded, new HadamardActivationRotator(folded.HadamardFold!, folded.GdnConfig));
    }

    /// <summary>Original-basis table with very different column scales: the vocabulary-axis norms differ a lot between columns, and the rotation (blocks of 8) averages them.</summary>
    private static float[] ColumnShaped(int seed)
    {
        float[] t = ModelSiteLoraKit.RandomTable(V, H, 0.1f, seed);
        for (int r = 0; r < V; r++)
            for (int c = 0; c < H; c++) t[r * H + c] *= 0.25f + 2.75f * ((c * 5) % H) / H;
        return t;
    }

    private static float[] Rows(HadamardActivationRotator rot, float[] t, bool forward)
    {
        float[] o = new float[t.Length];
        fixed (float* s = t, d = o)
        {
            if (forward) rot.RotateForward(s, d, V, H);
            else { Buffer.MemoryCopy(s, d, t.Length * 4L, t.Length * 4L); rot.RotateInverseInPlace(d, V, H); }
        }
        return o;
    }

    private object Build(ModelConfig folded, bool split, float[] embStored, float[] headStored, string ptx)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-hadlora-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, Gguf(embStored, headStored));
        _owned.Add(new TempFileDisposer(path));
        var gguf = GgufFile.Open(path);
        _owned.Add(gguf);
        if (split)
        {
            var s = HybridQwen3HybridDenseTransformerModel.LoadFromGguf(gguf, folded, numGpuLayers: 1, deviceId: 0, ThreadingConfig.SingleThreaded);
            _owned.Add(s);
            var head = (CudaQwen3HybridDenseTransformerModel)typeof(HybridQwen3HybridDenseTransformerModel).GetField("_headModel", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(s)!;
            head.LoraTmpBf16Override = false;
            return s;
        }
        var m = CudaQwen3HybridDenseTransformerModel.LoadFromGguf(gguf, folded, 0, ptx);
        _owned.Add(m);
        m.LoraTmpBf16Override = false;
        return m;
    }

    private static float[] Run(object model, ILoraAdapter? adapter)
    {
        if (model is HybridQwen3HybridDenseTransformerModel s)
        {
            s.ResetSequenceState();
            using var t = s.Forward(Ids, [0, 1, 2, 3, 4], -1, null, adapter);
            return new ReadOnlySpan<float>((void*)t.DataPointer, (int)(t.Shape[0] * t.Shape[1])).ToArray();
        }
        var m = (CudaQwen3HybridDenseTransformerModel)model;
        m.ResetSequenceState();
        using var kv = m.CreateKvCache(16);
        using var u = m.Forward(Ids, [0, 1, 2, 3, 4], -1, kv, adapter, null, false);
        return new ReadOnlySpan<float>((void*)u.DataPointer, (int)(u.Shape[0] * u.Shape[1])).ToArray();
    }


    private static float Tol(float[] e) => 6e-3f * Math.Max(1f, ModelSiteLoraKit.Peak(e));

    private ModelSiteLoraKit Kit(bool embed, bool head)
    {
        var kit = new ModelSiteLoraKit(V, H, embed, head, embRank: 5, embScale: 1.5f, headRank: 3, headScale: 0.75f, amp: 0.3f, seed: 11, dora: true);
        _owned.Add(kit);
        return kit;
    }

    [SkippableTheory]
    [InlineData(false, true, false)]
    [InlineData(false, false, true)]
    [InlineData(false, true, true)]
    [InlineData(true, true, false)]
    [InlineData(true, false, true)]
    [InlineData(true, true, true)]
    public void HadamardLatent_Dora_MatchesMergedOriginalBasisOracle(bool split, bool embed, bool head)
    {
        string ptx = Ptx();
        var (folded, rot) = FoldSetup();
        float[] embO = ColumnShaped(21), headO = ColumnShaped(22);
        float[] embS = Rows(rot, embO, true), headS = Rows(rot, headO, true);
        Assert.True(ModelSiteLoraKit.Worst(Rows(rot, embS, false), embO) < 1e-4f, "control: the inverse restores the original-basis table");
        using var kit = Kit(embed, head);
        float[] mergedEmb = embed ? kit.DoraMergeEmbedding(embO, V, H) : embO, mergedHead = head ? kit.DoraMergeHead(headO, V, H) : headO;
        float[] expected = Run(Build(folded, split, Rows(rot, mergedEmb, true), Rows(rot, mergedHead, true), ptx), null);
        object rt = Build(folded, split, embS, headS, ptx);
        float[] baseline = Run(rt, null), actual = Run(rt, kit.Adapter);
        float moved = ModelSiteLoraKit.Worst(expected, baseline), err = ModelSiteLoraKit.Worst(expected, actual);
        Console.WriteLine($"CudaHadamardLatentDoraTests split={split} embed={embed} head={head}: effect {moved:E3}, runtime-vs-merged {err:E3}, tolerance {Tol(expected):E2}");
        Assert.True(moved > 20 * Tol(expected), $"fixture too weak: {moved:E2}");
        Assert.True(err <= Tol(expected), $"runtime vs merged-in-original-basis DoRA {err:E3} > {Tol(expected):E2}");
    }

    /// <summary>g from the stored (rotated) rows instead of the original basis must be far from the oracle, at each site on its own, on both hosts.</summary>
    [SkippableTheory]
    [InlineData(false, true, false)]
    [InlineData(false, false, true)]
    [InlineData(true, true, false)]
    [InlineData(true, false, true)]
    public void HadamardLatent_RotatedBasisG_MutantDies(bool split, bool embed, bool head)
    {
        string ptx = Ptx();
        var (folded, rot) = FoldSetup();
        float[] embO = ColumnShaped(21), headO = ColumnShaped(22);
        using var kit = Kit(embed, head);
        float[] expected = Run(Build(folded, split, Rows(rot, embed ? kit.DoraMergeEmbedding(embO, V, H) : embO, true), Rows(rot, head ? kit.DoraMergeHead(headO, V, H) : headO, true), ptx), null);
        object rt = Build(folded, split, Rows(rot, embO, true), Rows(rot, headO, true), ptx);
        Assert.True(ModelSiteLoraKit.Worst(expected, Run(rt, kit.Adapter)) <= Tol(expected), "control arm: the unmutated run matches the oracle");
        using var kit2 = Kit(embed, head);   // a fresh adapter: g is built once per adapter, so the mutant must be armed before its admission
        CudaModelSiteLora.TestOverride = CudaModelSiteLora.Mutant.DoraRotatedBasisG;
        float e;
        try { e = ModelSiteLoraKit.Worst(expected, Run(rt, kit2.Adapter)); } finally { CudaModelSiteLora.TestOverride = CudaModelSiteLora.Mutant.None; }
        Console.WriteLine($"CudaHadamardLatentDoraTests mutant DoraRotatedBasisG split={split} embed={embed} head={head}: deviates {e:E3} (tolerance {Tol(expected):E2})");
        Assert.True(e > 20 * Tol(expected), $"rotated-basis g survived: deviates only {e:E2}");
    }
}
