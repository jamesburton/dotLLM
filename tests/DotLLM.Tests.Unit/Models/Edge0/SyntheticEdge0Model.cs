using DotLLM.Core.Configuration;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;

namespace DotLLM.Tests.Unit.Models.Edge0;

/// <summary>
/// A whole, tiny Edge0 model on disk (#2162): <c>model-skeleton.gguf</c> (random qwen4exp without routed experts, BF16 routers, F32 projections (the Vulkan upload of Q8_0 shared experts needs DOTLLM_VK_MOE_SHARED_PACKED)),
/// <c>ple-fp8.gguf</c> (a random FP8 E4M3 n-gram table) and a <see cref="SyntheticEdge0Pack"/> with 8 D/U groups, one pack layer per block, latent 256,
/// expert FFN 64 and hidden 64 - the geometry the Vulkan Edge0 kernels accept (latent and hidden multiples of 64, 8 groups). The same directory loads on
/// the CPU (<c>ModelLoader.LoadFromGguf</c>) and on Vulkan (<c>VulkanQwen4ExpTransformerModel.BuildFromGguf</c>).
/// </summary>
internal sealed class SyntheticEdge0Model : IDisposable
{
    public const int Layers = 4, Groups = 8;

    /// <summary>The skeleton geometry: hidden / expert FFN / expert count equal the pack's (<see cref="SyntheticEdge0Pack.Hidden"/>, <see cref="SyntheticEdge0Pack.Ff"/>).</summary>
    public static Q4eGeometry Geometry => new()
    {
        Hidden = SyntheticEdge0Pack.Hidden, Layers = Layers, Experts = SyntheticEdge0Pack.Experts, TopK = SyntheticEdge0Pack.TopK,
        MoeInter = SyntheticEdge0Pack.Ff, SharedInter = 32, Vocab = 100,
    };

    public string Dir { get; }
    public string SkeletonPath => Path.Combine(Dir, "model-skeleton.gguf");
    public SyntheticEdge0Pack Pack { get; }

    public SyntheticEdge0Model(int seed = 3)
    {
        Dir = Path.Combine(Path.GetTempPath(), "dotllm-edge0-model-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(Dir);
        Pack = new SyntheticEdge0Pack(seed: seed, withScales: true, skewedLabels: false, layerCount: Layers, groups: Groups, dir: Dir);
        var g = Geometry;
        File.WriteAllBytes(SkeletonPath, Qwen4ExpRandomGguf.Build(g, Q4eQuant.F32, seed: (uint)(0xE0 + seed), edge0Skeleton: true));

        // ple-fp8.gguf: one I8 tensor [rowDim, rows] of valid FP8 E4M3 codes (the NaN codes 0x7F / 0xFF excluded), the table-wide scale in the metadata
        var rng = new Random(seed);
        var table = new byte[(long)g.PleRowDim * g.TableRows];
        for (int i = 0; i < table.Length; i++)
        {
            byte b;
            do b = (byte)rng.Next(0, 256); while ((b & 0x7F) == 0x7F);
            table[i] = b;
        }
        var w = new GgufWriter();
        w.AddString("general.architecture", Fp8PleTable.Architecture);
        w.AddString(Fp8PleTable.FormatKey, Fp8PleTable.FormatE4M3);
        w.AddFloat32(Fp8PleTable.ScaleKey, 0.02f);
        w.AddTensor(Fp8PleTable.TensorName, [g.PleRowDim, g.TableRows], (uint)QuantizationType.I8, table);
        File.WriteAllBytes(Path.Combine(Dir, "ple-fp8.gguf"), w.Build());
    }

    public void Dispose()
    {
        Pack.Dispose();
        try { Directory.Delete(Dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }
}
