using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.ChunkReuse;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// #2143: a tiny dense llama GGUF whose seven projections are IQ4_NL (the CUDA model routes an uncached forward of such a model to its high-precision
/// F32-activation path) and a deterministic LoRA on all seven sites of every layer. Shared by the CPU fixture check (<see cref="IqLoraFixtureTests"/>,
/// run in CI) and the CUDA parity test (<c>CudaHighPrecisionIqLoraTests</c>, RTX 3060).
/// </summary>
internal static class IqLoraFixture
{
    public const int Rank = 4;
    public const float Alpha = 8f;
    public static readonly int[] Tokens = [3, 1, 4, 1, 5, 9, 2, 6];
    public static readonly int[] Positions = [0, 1, 2, 3, 4, 5, 6, 7];
    public static readonly string[] Sites = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];

    /// <summary>Provisional CUDA-vs-CPU tolerance on any logit (the CUDA factors are F16, the CPU's F32; not yet measured on the 3060).</summary>
    public const float ParityTolerance = 2e-2f;

    /// <summary>Writes the GGUF to <paramref name="path"/> (once).</summary>
    public static string Write(string path)
    {
        if (!File.Exists(path))
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            File.WriteAllBytes(path, SyntheticDenseGguf.Build("llama", seed: 2143, projections: QuantizationType.IQ4_NL));
        }
        return path;
    }

    /// <summary>
    /// Writes the F32 twin of <see cref="Write"/>'s model to <paramref name="path"/> (once): the same IQ4_NL weights dequantized exactly. The CPU model on it is the
    /// oracle of the CUDA high-precision forward (F32 activations over dequantized IQ weights), free of the CPU IQ kernels' 8-bit activation quantization.
    /// </summary>
    public static string WriteF32Twin(string path)
    {
        if (!File.Exists(path))
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            File.WriteAllBytes(path, SyntheticDenseGguf.Build("llama", seed: 2143, projections: QuantizationType.IQ4_NL, dequantizeProjections: true));
        }
        return path;
    }

    /// <summary>(input, output) dims of <paramref name="site"/> in the synthetic model.</summary>
    public static (int In, int Out) Dims(string site) => site switch
    {
        "q_proj" => (SyntheticDenseGguf.Hidden, SyntheticDenseGguf.Heads * SyntheticDenseGguf.HeadDim),
        "k_proj" or "v_proj" => (SyntheticDenseGguf.Hidden, SyntheticDenseGguf.Kv * SyntheticDenseGguf.HeadDim),
        "o_proj" => (SyntheticDenseGguf.Heads * SyntheticDenseGguf.HeadDim, SyntheticDenseGguf.Hidden),
        "gate_proj" or "up_proj" => (SyntheticDenseGguf.Hidden, SyntheticDenseGguf.Ff),
        "down_proj" => (SyntheticDenseGguf.Ff, SyntheticDenseGguf.Hidden),
        _ => throw new ArgumentOutOfRangeException(nameof(site), site, null),
    };

    /// <summary>A deterministic F32 adapter on every site of every layer except <paramref name="skip"/>; <paramref name="alpha"/> sets the scale (alpha / rank).</summary>
    public static unsafe LoraAdapter Adapter(int seed, string? skip = null, float alpha = Alpha, string name = "iq-lora")
    {
        var adapter = new LoraAdapter(name, Rank, alpha, Sites);
        var rng = new Random(seed);
        for (int layer = 0; layer < SyntheticDenseGguf.Layers; layer++)
            foreach (string site in Sites)
            {
                var (inDim, outDim) = Dims(site);
                nint b = LoraAdapter.AllocAligned((long)Rank * inDim);
                nint a = LoraAdapter.AllocAligned((long)outDim * Rank);
                for (long i = 0; i < (long)Rank * inDim; i++) ((float*)b)[i] = (float)(rng.NextDouble() * 0.4 - 0.2);
                for (long i = 0; i < (long)outDim * Rank; i++) ((float*)a)[i] = (float)(rng.NextDouble() * 0.4 - 0.2);
                if (site == skip)
                {
                    System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)a);   // the same random numbers were consumed: the other sites are unchanged
                    System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)b);
                    continue;
                }
                adapter.AddLayerWeights(layer, site, new LoraLayerWeights(a, b, inDim, outDim));
            }
        return adapter;
    }

    /// <summary>Opens the GGUF and its config.</summary>
    public static (GgufFile Gguf, ModelConfig Config) Open(string path)
    {
        var gguf = GgufFile.Open(path);
        return (gguf, GgufModelConfigExtractor.Extract(gguf.Metadata));
    }

    /// <summary>The CPU reference logits [tokens x vocab] of an uncached forward with <paramref name="adapter"/> (null: base).</summary>
    public static unsafe float[] Cpu(TransformerModel model, ILoraAdapter? adapter)
    {
        using var t = model.Forward(Tokens, Positions, -1, null, adapter);
        return new ReadOnlySpan<float>((void*)t.DataPointer, checked((int)t.Shape.ElementCount)).ToArray();
    }

    public static float MaxDiff(float[] a, float[] b)
    {
        float m = 0;
        for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }
}
