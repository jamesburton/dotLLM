using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Engine.KvCache;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using LoraAdapter = DotLLM.Core.Lora.LoraAdapter;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// CPU Qwen3.5 dense hybrid (#2143): an adapter it cannot apply is refused at admission (<see cref="IModel.RequireAdapterAcceptable"/>) and BEFORE any request of a
/// <c>ForwardBatch</c> runs, so earlier requests' KV and GDN state stay untouched.
/// </summary>
public sealed class Qwen3HybridDenseBatchRefusalTests : IDisposable
{
    private readonly string _scratch = Directory.CreateTempSubdirectory("dotllm-q35-refuse-").FullName;
    public void Dispose() { try { Directory.Delete(_scratch, true); } catch { /* best-effort */ } }

    [Fact]
    public unsafe void ARefusedBatch_LeavesEarlierRequestsStateUntouched_AndAdmissionRefusesIt()
    {
        using var gguf = GgufFile.Open(SyntheticQwen35HybridDenseMtpGguf.Write(Path.Combine(_scratch, "m.gguf"), withMtp: false));
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var model = (Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config);
        using var bad = new LoraAdapter("bad", 2, 1f, ["q_proj"]);
        bad.AddLayerWeights(config.NumLayers + 5, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(2 * 8), LoraAdapter.AllocAligned(2 * 8), 8, 8));   // a layer the model does not have

        Assert.Throws<LoraNotSupportedException>(() => ((IModel)model).RequireAdapterAcceptable(bad));
        Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(model, bad));

        using var kv0 = new SimpleKvCache(model.AttentionLayerCount, config.NumKvHeads, config.HeadDim, 16);
        using var kv1 = new SimpleKvCache(model.AttentionLayerCount, config.NumKvHeads, config.HeadDim, 16);
        using var g0 = model.CreateSequenceState()!; using var g1 = model.CreateSequenceState()!;
        int[] tok = [3, 1, 4, 2], pos = [0, 1, 2, 3];
        var reqs = new[]
        {
            new SequenceForwardRequest { TokenIds = tok, Positions = pos, KvCache = kv0, GdnState = (IGdnState)g0 },
            new SequenceForwardRequest { TokenIds = tok, Positions = pos, KvCache = kv1, GdnState = (IGdnState)g1, Adapter = bad },
        };
        Assert.ThrowsAny<Exception>(() => model.ForwardBatch(reqs, -1));
        Assert.Equal(0, kv0.CurrentLength);   // the base request ahead of the refused one never ran
    }
}
