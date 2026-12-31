using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Models;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// The split host's device-memory and decode paths for Muse Glimmer (#2411), on the Q4_K fixture (hidden 256, FFN 6144, every projection and the
/// token table Q4_K): the host-side embedding-row gather that replaces the device table, and the dp4a MMQ decode GEMV on the GPU half. The
/// correctness reference is the CPU host on the same file; each fast path is also compared with the path it replaces, and each has a mutant
/// that must leave the band the unmutated path stays inside.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaMuseGlimmerHybridPathTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-muse-hybridpath-{Guid.NewGuid():N}");
    private readonly string _path;
    private readonly bool _deviceEmbed = HybridTransformerModel.DeviceEmbeddingTable, _legacy = HybridTransformerModel.LegacyDecodeGemv;

    // Bands on this fixture (logit scale 0.05, cap 30): the F16 GPU half against the F32 CPU host, and the separation a wrong path must exceed.
    private const double CpuBand = 2.5e-1, Separation = 1.0;

    public CudaMuseGlimmerHybridPathTests(ITestOutputHelper output)
    {
        _out = output; Directory.CreateDirectory(_scratch);
        _path = Path.Combine(_scratch, "muse-q4k.gguf");
        MuseGlimmerGgufTests.WriteQ4KLargeFfnQ4KEmbeddingGguf(_path);
    }

    public void Dispose()
    {
        Reset();
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
    }

    private void Reset()
    {
        HybridTransformerModel.DeviceEmbeddingTable = _deviceEmbed;
        HybridTransformerModel.LegacyDecodeGemv = _legacy;
        HybridTransformerModel.HostEmbedRowOffByOneMutant = false;
        HybridTransformerModel.MmqStalePreQuantMutant = false;
    }

    private static bool CudaPresent() { try { return CudaDevice.IsAvailable(); } catch { return false; } }

    private static unsafe float[] LastRow(ITensor logits)
    {
        int rows = logits.Shape[0], vocab = logits.Shape[1]; var row = new float[vocab];
        new ReadOnlySpan<float>((float*)logits.DataPointer + (long)(rows - 1) * vocab, vocab).CopyTo(row); return row;
    }

    private static double MaxAbsDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        double m = 0; for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs((double)a[i] - b[i])); return m;
    }

    private static double MaxAbs(float[] a) { double m = 0; foreach (float x in a) m = Math.Max(m, Math.Abs(x)); return m; }

    /// <summary>CPU host: the whole prompt in one cacheless forward; the last row (what a prefill-then-decode run must reproduce).</summary>
    private float[] Cpu()
    {
        var prompt = MuseGlimmerGgufTests.Prompt;
        var (model, gguf, _) = ModelLoader.LoadFromGguf(_path, ThreadingConfig.SingleThreaded);
        using (gguf) using (model)
        {
            using ITensor logits = model.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), deviceId: -1);
            return LastRow(logits);
        }
    }

    private static float[] Run(IModel m, IKvCache cache, int prefill)
    {
        var prompt = MuseGlimmerGgufTests.Prompt;
        float[] last;
        using (ITensor lg = m.Forward(prompt.AsSpan(0, prefill), Enumerable.Range(0, prefill).ToArray(), 0, cache)) last = LastRow(lg);
        for (int t = prefill; t < prompt.Length; t++)
        {
            using ITensor lg = m.Forward(prompt.AsSpan(t, 1), [t], 0, cache);
            last = LastRow(lg);
        }
        return last;
    }

    /// <summary>Split host with <paramref name="gpuLayers"/> on the GPU; returns the last row and the two path counters.</summary>
    private (float[] Logits, long HostEmbedForwards, long MmqProjections) Hybrid(int gpuLayers, int prefill)
    {
        var gguf = GgufFile.Open(_path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var (m, kv) = CudaModelLoader.CreateForGpuLayers(gguf, config, gpuLayers, 0, ThreadingConfig.Auto, null, null, null, null);
        var h = Assert.IsType<HybridTransformerModel>(m);
        using (gguf) using (h)
        {
            using var cache = kv!(MuseGlimmerGgufTests.Prompt.Length + 8);
            float[] logits = Run(h, cache, prefill);
            return (logits, h.HostEmbeddingForwards, h.MmqDecodeProjections);
        }
    }

    [SkippableFact]
    public void HostEmbeddingGather_IsTheDefault_MatchesTheCpuHostAndTheDeviceTable()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        int n = MuseGlimmerGgufTests.Prompt.Length;
        float[] cpu = Cpu();
        HybridTransformerModel.DeviceEmbeddingTable = false;
        var host = Hybrid(2, n);
        HybridTransformerModel.DeviceEmbeddingTable = true;
        var device = Hybrid(2, n);
        double dCpu = MaxAbsDiff(host.Logits, cpu), dAb = MaxAbsDiff(host.Logits, device.Logits);
        _out.WriteLine($"max|logit| = {MaxAbs(cpu):E3}; host gather vs CPU host = {dCpu:E3}; host gather vs device table = {dAb:E3}");
        Assert.Equal(1, host.HostEmbedForwards);      // the default gathers on the host ...
        Assert.Equal(0, device.HostEmbedForwards);    // ... and the switch really restores the device table
        Assert.True(dCpu < CpuBand, $"host gather vs CPU host: {dCpu:E3}");
        Assert.True(dAb < CpuBand / 10, $"host gather vs device table: {dAb:E3}");
    }

    [SkippableFact]
    public void Mutant_HostEmbeddingRowOffByOne_Dies()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        int n = MuseGlimmerGgufTests.Prompt.Length;
        float[] cpu = Cpu();
        HybridTransformerModel.DeviceEmbeddingTable = false;
        Assert.True(MaxAbsDiff(Hybrid(2, n).Logits, cpu) < CpuBand, "control: the unmutated gather must match first");
        HybridTransformerModel.HostEmbedRowOffByOneMutant = true;
        double d = MaxAbsDiff(Hybrid(2, n).Logits, cpu);
        _out.WriteLine($"mutated host gather vs CPU host = {d:E3}");
        Assert.True(d > Separation, $"mutant is not observable: {d:E3}");
    }

    [SkippableFact]
    public void DecodeMmqGemv_IsTheDefault_MatchesTheCpuHostAndTheLegacyGemv()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        float[] cpu = Cpu();
        HybridTransformerModel.LegacyDecodeGemv = false;
        var mmq = Hybrid(2, 8);
        HybridTransformerModel.LegacyDecodeGemv = true;
        var legacy = Hybrid(2, 8);
        double dCpu = MaxAbsDiff(mmq.Logits, cpu), dLegacyCpu = MaxAbsDiff(legacy.Logits, cpu), dAb = MaxAbsDiff(mmq.Logits, legacy.Logits);
        _out.WriteLine($"max|logit| = {MaxAbs(cpu):E3}; MMQ vs CPU host = {dCpu:E3}; legacy GEMV vs CPU host = {dLegacyCpu:E3}; MMQ vs legacy = {dAb:E3}; MMQ projections = {mmq.MmqProjections}");
        // 4 decode tokens x 2 GPU layers x 8 projections (q, k, v, attn_gate, o, gate, up, down), every one Q4_K.
        Assert.Equal(4 * 2 * 8, mmq.MmqProjections);
        Assert.Equal(0, legacy.MmqProjections);
        Assert.True(dCpu < CpuBand, $"MMQ decode vs CPU host: {dCpu:E3}");
        Assert.True(dLegacyCpu < CpuBand, $"legacy decode vs CPU host: {dLegacyCpu:E3}");
    }

    [SkippableFact]
    public void Mutant_MmqStalePreQuantizedActivations_Dies()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        float[] cpu = Cpu();
        HybridTransformerModel.LegacyDecodeGemv = false;
        Assert.True(MaxAbsDiff(Hybrid(2, 8).Logits, cpu) < CpuBand, "control: the unmutated MMQ decode must match first");
        HybridTransformerModel.MmqStalePreQuantMutant = true;
        double d = MaxAbsDiff(Hybrid(2, 8).Logits, cpu);
        _out.WriteLine($"mutated MMQ decode vs CPU host = {d:E3}");
        Assert.True(d > Separation, $"mutant is not observable: {d:E3}");
    }
}
