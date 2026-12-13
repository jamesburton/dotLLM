using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using System.Reflection;
using System.Runtime.CompilerServices;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>
/// CPU-only guards for the assumptions the CUDA Qwen4-Exp host (#2168) makes about shared loaders, checkable on a machine without a GPU. The CUDA host loads each layer's MoE through
/// <c>TransformerWeights.LoadDeepSeekMoeLayer</c> (the Qwen3.5 hybrid's loader) while the CPU Qwen4-Exp model has its own <c>LoadMoe</c>; if the shared loader dropped the shared expert or
/// its sigmoid gate for a qwen4exp config, the CUDA model would run without them and no shape error would say so.
/// </summary>
public sealed class Qwen4ExpCudaLoaderContractTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-loadercontract-" + Guid.NewGuid().ToString("N"));
    public Qwen4ExpCudaLoaderContractTests() => Directory.CreateDirectory(_dir);
    public void Dispose() { try { Directory.Delete(_dir, true); } catch (IOException) { } }

    public static IEnumerable<object[]> Fixtures() =>
    [
        ["random-tiny", 0],
        ["random-8-layers", 1],
        ["synthetic", 2],
    ];

    private static byte[] Build(int which) => which switch
    {
        0 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Tiny, Q4eQuant.F32),
        1 => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Tiny with { Layers = 8 }, Q4eQuant.F32),
        _ => SyntheticQwen4ExpGguf.Build(),
    };

    [Theory]
    [MemberData(nameof(Fixtures))]
    public void SharedLoader_KeepsTheSharedExpertAndItsGate_ForEveryMoeLayer(string name, int which)
    {
        string path = Path.Combine(_dir, name + ".gguf");
        File.WriteAllBytes(path, Build(which));
        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        Assert.Equal(Architecture.Qwen4Exp, config.Architecture);
        Assert.Null(config.Clover);                                   // the hybrid's GDN loader only rewrites ssm_a for Clover: qwen4exp must keep it as stored
        var moe = config.Moe!;
        var owned = new List<nint>();
        var db = new GgufDataBase(gguf);
        for (int il = 0; il < config.NumLayers; il++)
        {
            var layer = TransformerWeights.LoadDeepSeekMoeLayer(il, db, gguf.TensorsByName, config, owned, skipRoutedF32Only: true);
            Assert.Equal(moe.NumExperts, layer.NumExperts);
            Assert.Equal(moe.NumExpertsPerTok, layer.NumExpertsPerTok);
            Assert.Equal(moe.NormTopKProb, layer.NormTopKProb);
            Assert.Equal(1, layer.NumSharedExperts);
            int expectedShared = moe.SharedExpertIntermediateSize ?? moe.MoeIntermediateSize;      // what the CPU model's LoadMoe uses
            Assert.Equal(expectedShared, layer.SharedIntermediateSize);
            Assert.NotNull(layer.SharedExpertGate);
            Assert.Equal(config.HiddenSize, layer.SharedExpertGate!.Length);
            Assert.Equal(moe.NumExperts * config.HiddenSize, layer.Gate.Length);
        }
    }

    /// <summary>
    /// The CUDA Qwen4Exp host has no MTP head (#2185): an explicit <c>--mtp-head</c>, or an <c>mtp-*.gguf</c> sibling the CLI would auto-attach, is refused by name
    /// (<see cref="NotSupportedException"/> that cites the issue) instead of being silently ignored; a directory without a head stays quiet. Needs no GPU: the host is
    /// built uninitialized and only its Qwen4Exp marker is set.
    /// </summary>
    [Fact]
    public void CudaQwen4ExpHost_WithStalePtx_RefusesAnMtpHeadByName_ButOnlyWhenOneWasGiven()
    {
        var host = (CudaQwen3MoeHybridTransformerModel)RuntimeHelpers.GetUninitializedObject(typeof(CudaQwen3MoeHybridTransformerModel));
        // Qwen3.5 mode (no _q4): the question does not arise, behaviour unchanged.
        Assert.Null(host.MtpHeadUnavailableReason);
        typeof(CudaQwen3MoeHybridTransformerModel).GetField("_q4", BindingFlags.Instance | BindingFlags.NonPublic)!
            .SetValue(host, RuntimeHelpers.GetUninitializedObject(typeof(CudaQwen3MoeHybridTransformerModel).Assembly.GetType("DotLLM.Cuda.Architectures.Qwen4ExpDevice")!));
        // #2185 shipped CUDA MTP: a qwen4exp trunk refuses a head only when its PTX lacks the MTP kernels (stale build). An uninitialized
        // kernel table has no function handles, i.e. exactly that stale-PTX state.
        typeof(CudaQwen3MoeHybridTransformerModel).GetField("_kernels", BindingFlags.Instance | BindingFlags.NonPublic)!
            .SetValue(host, RuntimeHelpers.GetUninitializedObject(typeof(CudaQwen3MoeHybridTransformerModel).Assembly.GetType("DotLLM.Cuda.CudaKernels")!));
        Assert.Contains("#2185", host.MtpHeadUnavailableReason!);

        string model = Path.Combine(_dir, "model.gguf");
        File.WriteAllBytes(model, [0]);
        // no head anywhere: nothing to refuse, plain decode
        Assert.Null(Qwen4ExpMtpHeadResolver.TryAttach(host, model, explicitPath: null));
        // an explicit path is refused by name
        var ex = Assert.Throws<NotSupportedException>(() => Qwen4ExpMtpHeadResolver.TryAttach(host, model, explicitPath: Path.Combine(_dir, "mtp-x.gguf")));
        Assert.Contains("#2185", ex.Message);
        // a sibling that would have been auto-attached is refused too
        File.WriteAllBytes(Path.Combine(_dir, "mtp-q8.gguf"), [0]);
        Assert.Throws<NotSupportedException>(() => Qwen4ExpMtpHeadResolver.TryAttach(host, model, explicitPath: null));
    }
}
