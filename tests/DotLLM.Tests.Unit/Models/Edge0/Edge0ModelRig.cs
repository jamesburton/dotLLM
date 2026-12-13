using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Cpu.Kernels;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Edge0;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;

namespace DotLLM.Tests.Unit.Models.Edge0;

/// <summary>
/// A whole synthetic Edge0 model folder (#2183): <c>model-skeleton.gguf</c> (the random qwen4exp skeleton: BF16 router, Q8_0 shared expert, no routed banks, no n-gram table),
/// the strata pack (<see cref="SyntheticEdge0Pack"/>: Q3_K / IQ4_NL records, Q8_0 D / U, a non-trivial column scale, uneven labels) and an FP8 <c>ple-fp8.gguf</c>, all in one directory
/// the way a real snapshot is laid out. Geometry: hidden 64, 4 layers (one QSA, three GDN), 16 experts, top-4, expert FFN 64, latent 256, 3 D/U groups.
/// </summary>
internal sealed class Edge0ModelRig : IDisposable
{
    /// <summary>The skeleton geometry; its expert count, top-k, hidden and layer count are the synthetic pack's.</summary>
    public static Q4eGeometry Geometry { get; } = Qwen4ExpRandomGguf.Tiny with
    {
        Layers = 4, Experts = SyntheticEdge0Pack.Experts, TopK = SyntheticEdge0Pack.TopK, Hidden = SyntheticEdge0Pack.Hidden, MoeInter = SyntheticEdge0Pack.Ff, SharedInter = 32,
    };

    private const float PleScale = 0.01f;

    private readonly SyntheticEdge0Pack _pack;

    /// <summary>The model folder.</summary>
    public string Dir => _pack.Dir;

    /// <summary>The skeleton GGUF path.</summary>
    public string SkeletonPath { get; }

    /// <summary>The pack (labels, scales) for tests that need the ground truth.</summary>
    public SyntheticEdge0Pack Pack => _pack;

    /// <param name="seed">Pack and skeleton seed.</param>
    /// <param name="dScale">Scale of the quantization deltas of the pack (keeps the routed output O(1) next to the trunk).</param>
    public Edge0ModelRig(int seed = 5, float dScale = 0.25f)
    {
        _pack = new SyntheticEdge0Pack(seed: seed, withScales: true, layerCount: Geometry.Layers, dScale: dScale);
        SkeletonPath = Path.Combine(_pack.Dir, "model-skeleton.gguf");
        var quant = Q4eQuant.F32 with { Proj = QuantizationType.Q8_0 };
        File.WriteAllBytes(SkeletonPath, Qwen4ExpRandomGguf.Build(Geometry, quant, seed: (uint)(0xE0 + seed), edge0Skeleton: true));
        File.WriteAllBytes(Path.Combine(_pack.Dir, Edge0Model.PleFileName), BuildPle(seed));
    }

    private static byte[] BuildPle(int seed)
    {
        // E4M3FN codes nearest to N(0, 0.5) / scale, so the table is a plausible n-gram embedding (NaN codes excluded: they read as 0 and would hide a decode error).
        var codes = Enumerable.Range(0, 256).Where(c => c != 0x7F && c != 0xFF).Select(c => ((byte)c, PleRowCodec.E4M3FnToSingle((byte)c))).ToArray();
        var rng = new Random(seed * 7919 + 1);
        int rows = Geometry.TableRows, rowDim = Geometry.PleRowDim;
        var bytes = new byte[(long)rows * rowDim];
        for (int i = 0; i < bytes.Length; i++)
        {
            double u = 1 - rng.NextDouble(), v = rng.NextDouble();
            float want = (float)(0.5 * Math.Sqrt(-2 * Math.Log(u)) * Math.Cos(2 * Math.PI * v)) / PleScale;
            byte best = 0; float bestErr = float.MaxValue;
            foreach (var (code, val) in codes) { float e = MathF.Abs(val - want); if (e < bestErr) { bestErr = e; best = code; } }
            bytes[i] = best;
        }
        var w = new GgufWriter();
        w.AddString("general.architecture", Fp8PleTable.Architecture);
        w.AddString(Fp8PleTable.FormatKey, Fp8PleTable.FormatE4M3);
        w.AddFloat32(Fp8PleTable.ScaleKey, PleScale);
        w.AddUInt32("general.alignment", 32);
        w.AddTensor(Fp8PleTable.TensorName, [rowDim, rows], (uint)QuantizationType.I8, bytes);
        return w.Build();
    }

    /// <summary>The CPU model of this folder (the oracle): the standard loader finds the pack and the n-gram file beside the skeleton.</summary>
    public (IModel Model, GgufFile Gguf, ModelConfig Config) LoadCpu() => ModelLoader.LoadFromGguf(SkeletonPath);

    /// <inheritdoc/>
    public void Dispose() => _pack.Dispose();
}
