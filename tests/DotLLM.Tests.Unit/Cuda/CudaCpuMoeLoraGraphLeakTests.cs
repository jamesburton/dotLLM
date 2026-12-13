using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Models.Architectures;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Flint;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// A LoRA adapter run on a <c>--cpu-moe</c> model must leave NO trace in later no-adapter requests (#2143 review). The CPU leg of a decode-graph-captured CPU-expert layer computes at REPLAY time
/// (<c>RunHostJob</c> -> <c>CudaMoeHostExperts.Compute</c>); when the adapter was kept as mutable state on the shared host-expert object, a base request replaying the captured graph after an adapter request
/// added that adapter's last-layer expert deltas. Scenario: request A (no adapter) prefills and decodes (the graph is captured), request B (adapter, eager, its own KV cache) runs, A decodes again through the
/// replayed graph. A's rows must be bit-identical to a model that never saw an adapter. <b>Written to fail against the pre-fix shared-property implementation; not run on the dev host (no NVIDIA GPU).</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaCpuMoeLoraGraphLeakTests : IDisposable
{
    private const int Prefill = 10;
    private static readonly int[] Ids = FlintSyntheticGoldenTests.Ids;
    private readonly ITestOutputHelper _out;
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"dotllm-cpumoe-lora-leak-{Guid.NewGuid():N}.gguf");

    public CudaCpuMoeLoraGraphLeakTests(ITestOutputHelper output)
    {
        _out = output;
        File.WriteAllBytes(_path, SyntheticFlintGguf.Build(FlintSyntheticGoldenTests.Quantized));
    }

    public void Dispose() { try { File.Delete(_path); } catch { /* best effort */ } }

    private static unsafe float[] Last(ITensor t) => new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[1]).ToArray();

    /// <summary>Adapter on every routed expert's down projection of the LAST MoE layer (the layer whose host job a stale adapter would still address), big enough to move the logits visibly.</summary>
    private static unsafe LoraAdapter BuildAdapter()
    {
        var a = new LoraAdapter("leak", 2, 4f, ["x"]);
        int layer = SyntheticFlintGguf.Layers - 1;
        for (int e = 0; e < SyntheticFlintGguf.Experts; e++)
        {
            var rng = new Random(1000 + e);
            int inD = SyntheticFlintGguf.MoeFf, outD = SyntheticFlintGguf.Hidden;
            nint b = LoraAdapter.AllocAligned(2L * inD), aa = LoraAdapter.AllocAligned((long)outD * 2);
            for (int i = 0; i < 2 * inD; i++) ((float*)b)[i] = ((float)rng.NextDouble() * 2f - 1f) * 0.8f;
            for (int i = 0; i < outD * 2; i++) ((float*)aa)[i] = ((float)rng.NextDouble() * 2f - 1f) * 0.8f;
            a.AddLayerWeights(layer, $"mlp.experts.{e}.down_proj", new LoraLayerWeights(aa, b, inD, outD));
        }
        return a;
    }

    private (CudaTransformerModel Model, Func<int, IKvCache> Kv) Load(GgufFile gguf, ModelConfig cfg)
    {
        var (model, kvFactory) = CudaModelLoader.CreateFromGguf(gguf, cfg, deviceId: 0, moeOffload: new MoeOffloadOptions { CpuMoeLayers = MoeOffloadOptions.AllLayers, CpuThreads = 2 });
        var cuda = Assert.IsType<CudaTransformerModel>(model);
        Assert.True(cuda.CpuMoeLayers > 0, "the model must run its MoE layers on the CPU leg");
        return (cuda, n => kvFactory(n));
    }

    /// <summary>Request A: prefill + decode steps <paramref name="from"/>..<paramref name="to"/> on <paramref name="kv"/>; returns each step's last row.</summary>
    private static List<float[]> Decode(CudaTransformerModel m, IKvCache kv, int from, int to)
    {
        var rows = new List<float[]>();
        int[] pos = Enumerable.Range(0, Ids.Length).ToArray();
        if (from == 0)
        {
            using ITensor p = m.Forward(Ids.AsSpan(0, Prefill), pos.AsSpan(0, Prefill), deviceId: -1, kv);
            rows.Add(Last(p));
            from = Prefill;
        }
        for (int i = from; i < to; i++)
        {
            using ITensor d = m.Forward(Ids.AsSpan(i, 1), pos.AsSpan(i, 1), deviceId: -1, kv);
            rows.Add(Last(d));
        }
        return rows;
    }

    [SkippableFact]
    public void AdapterRequestOnCpuMoe_DoesNotLeakIntoALaterBaseRequestThroughTheReplayedGraph()
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available.");
        using var gguf = GgufFile.Open(_path);
        ModelConfig cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        int last = Math.Min(Ids.Length, Prefill + 6);

        // Control: a model that never saw an adapter, same request A.
        List<float[]> control;
        var (ctl, ctlKv) = Load(gguf, cfg);
        using (ctl) using (var kv = ctlKv(64))
            control = Decode(ctl, kv, 0, last);

        // Leak run: A (base) -> B (adapter, own KV) -> A continues through the replayed graph.
        var (m, mkv) = Load(gguf, cfg);
        using (m)
        using (var kvA = mkv(64))
        using (var kvB = mkv(64))
        using (var adapter = BuildAdapter())
        {
            var rows = Decode(m, kvA, 0, Prefill + 3);          // prefill + 2 decodes: the CPU-expert decode graph is captured and replayed here
            int[] pos = Enumerable.Range(0, Ids.Length).ToArray();
            using (ITensor bp = m.Forward(Ids.AsSpan(0, Prefill), pos.AsSpan(0, Prefill), -1, kvB, adapter)) { /* request B: eager adapter prefill on its own KV cache */ }
            using (ITensor bd = m.Forward(Ids.AsSpan(Prefill, 1), pos.AsSpan(Prefill, 1), -1, kvB, adapter)) { }
            rows.AddRange(Decode(m, kvA, Prefill + 3, last));   // A again, no adapter, replaying the captured graph
            Assert.Equal(control.Count, rows.Count);
            for (int i = 0; i < control.Count; i++)
                Assert.True(control[i].AsSpan().SequenceEqual(rows[i]), $"row {i}: a no-adapter request after an adapter request differs from a never-adapted model (maxdiff {control[i].Zip(rows[i], (x, y) => MathF.Abs(x - y)).Max():E3}): the adapter leaked");
            _out.WriteLine($"{rows.Count} rows bit-identical to the never-adapted control; CPU-MoE layers {m.CpuMoeLayers}, experts computed on the CPU {m.CpuMoeExpertsComputed}");
        }
    }

    /// <summary>The adapter request itself must actually apply (else the leak test above could pass vacuously): its logits differ from the base on the same tokens.</summary>
    [SkippableFact]
    public void AdapterRequestOnCpuMoe_ChangesTheLogits()
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available.");
        using var gguf = GgufFile.Open(_path);
        ModelConfig cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var (m, mkv) = Load(gguf, cfg);
        using (m) using (var kv0 = mkv(64)) using (var kv1 = mkv(64)) using (var adapter = BuildAdapter())
        {
            int[] pos = Enumerable.Range(0, Ids.Length).ToArray();
            using ITensor b = m.Forward(Ids.AsSpan(0, Prefill), pos.AsSpan(0, Prefill), -1, kv0);
            using ITensor a = m.Forward(Ids.AsSpan(0, Prefill), pos.AsSpan(0, Prefill), -1, kv1, adapter);
            float diff = Last(a).Zip(Last(b), (x, y) => MathF.Abs(x - y)).Max();
            Assert.True(diff > 1e-3f, $"the adapter barely moves the CPU-expert logits ({diff:E3})");
        }
    }
}
