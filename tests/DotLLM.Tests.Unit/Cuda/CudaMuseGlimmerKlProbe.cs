using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// KL probe for the real Muse Glimmer GGUF on CUDA (#2411): scores every window of a llama.cpp <c>--kl-divergence-base</c> file's token stream with a
/// KV cache and writes the scored rows' F32 logits in the layout <c>scripts/kld_compare.py --scored-only</c> reads. The CUDA model returns one logit row
/// per forward unless the forward is at most <c>MaxAllRowLogitsLength</c> tokens (8), so the scored half of each window is fed in 8-token steps after one
/// prefill of the unscored half. Inert unless <c>DOTLLM_MUSE_KL_GGUF</c>, <c>DOTLLM_MUSE_KL_BASE</c> (kld.bin) and <c>DOTLLM_MUSE_KL_OUT</c> are set; it
/// needs the GPU lock and <c>DOTLLM_GPU_TESTS=1</c>. The optional <c>DOTLLM_MUSE_KL_WINDOWS</c> caps the windows scored.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaMuseGlimmerKlProbe
{
    [SkippableFact]
    public unsafe void DumpScoredLogits()
    {
        string? gguf = TestModelSizeCap.EnvPath("DOTLLM_MUSE_KL_GGUF"), kld = Environment.GetEnvironmentVariable("DOTLLM_MUSE_KL_BASE"),
            outPath = Environment.GetEnvironmentVariable("DOTLLM_MUSE_KL_OUT");
        Skip.If(gguf is null || kld is null || outPath is null, "DOTLLM_MUSE_KL_* not set");
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");

        int nCtx, nVocab, nChunk; int[] ids;
        using (var f = File.OpenRead(kld!))
        using (var br = new BinaryReader(f))
        {
            Assert.Equal("_logits_", System.Text.Encoding.ASCII.GetString(br.ReadBytes(8)));
            nCtx = br.ReadInt32(); nVocab = br.ReadInt32(); nChunk = br.ReadInt32();
            ids = new int[nChunk * nCtx];
            for (int i = 0; i < ids.Length; i++) ids[i] = br.ReadInt32();
        }
        int windows = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_MUSE_KL_WINDOWS"), out int w) ? Math.Min(w, nChunk) : nChunk;
        int first = nCtx / 2, last = nCtx - 2, bos = ids[0];

        var (model, g, _) = CudaModelLoader.LoadFromGguf(gguf!);
        using (g) using (model)
        {
            Assert.True(model.TrySetAllRowLogitsLimit(8));
            using var fs = File.Create(outPath!);
            var rowBytes = new byte[nVocab * sizeof(float)];
            for (int c = 0; c < windows; c++)
            {
                var toks = ids.AsSpan(c * nCtx, nCtx).ToArray();
                toks[0] = bos;   // llama.cpp evaluates every window with BOS at position 0; the file carries it at index 0 only
                using var cache = model.CreateKvCache(nCtx);
                using (model.Forward(toks.AsSpan(0, first), Enumerable.Range(0, first).ToArray(), 0, cache)) { }
                for (int p = first; p <= last; p += 8)
                {
                    int n = Math.Min(8, last - p + 1);
                    using ITensor lg = model.Forward(toks.AsSpan(p, n), Enumerable.Range(p, n).ToArray(), 0, cache);
                    Assert.Equal(n, lg.Shape[0]);
                    for (int r = 0; r < n; r++)
                    {
                        new ReadOnlySpan<byte>((byte*)lg.DataPointer + (long)r * rowBytes.Length, rowBytes.Length).CopyTo(rowBytes);
                        fs.Write(rowBytes);
                    }
                }
                fs.Flush();
            }
        }
    }

    /// <summary>
    /// The same probe over the hybrid CPU/CUDA split (#2424): <c>DOTLLM_MUSE_KL_GPU_LAYERS</c> leading layers on the GPU, the rest on the CPU.
    /// The split host returns one logit row per forward, so the scored half is fed one token at a time.
    /// <c>DOTLLM_MUSE_KL_ROW_START</c> / <c>DOTLLM_MUSE_KL_ROW_COUNT</c> (#2411) score only that slice of each window's scored rows (the rows before it
    /// are prefilled), so a long window can be covered by several short runs; compare with <c>kld_compare.py --scored-only --rows START COUNT</c>.
    /// </summary>
    [SkippableFact]
    public unsafe void DumpScoredLogitsHybrid()
    {
        string? gguf = TestModelSizeCap.EnvPath("DOTLLM_MUSE_KL_GGUF"), kld = Environment.GetEnvironmentVariable("DOTLLM_MUSE_KL_BASE"),
            outPath = Environment.GetEnvironmentVariable("DOTLLM_MUSE_KL_OUT");
        Skip.If(gguf is null || kld is null || outPath is null, "DOTLLM_MUSE_KL_* not set");
        Skip.IfNot(int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_MUSE_KL_GPU_LAYERS"), out int gpuLayers), "DOTLLM_MUSE_KL_GPU_LAYERS not set");
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");

        int nCtx, nVocab, nChunk; int[] ids;
        using (var f = File.OpenRead(kld!))
        using (var br = new BinaryReader(f))
        {
            Assert.Equal("_logits_", System.Text.Encoding.ASCII.GetString(br.ReadBytes(8)));
            nCtx = br.ReadInt32(); nVocab = br.ReadInt32(); nChunk = br.ReadInt32();
            ids = new int[nChunk * nCtx];
            for (int i = 0; i < ids.Length; i++) ids[i] = br.ReadInt32();
        }
        int windows = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_MUSE_KL_WINDOWS"), out int w) ? Math.Min(w, nChunk) : nChunk;
        int first = nCtx / 2, last = nCtx - 2, bos = ids[0];

        using var file = DotLLM.Models.Gguf.GgufFile.Open(gguf!);
        var config = DotLLM.Models.Gguf.GgufModelConfigExtractor.Extract(file.Metadata);
        var (model, kvFactory) = CudaModelLoader.CreateForGpuLayers(file, config, gpuLayers, 0, DotLLM.Core.Configuration.ThreadingConfig.Auto, null, null, null, null);
        Assert.IsType<HybridTransformerModel>(model);
        using ((IDisposable)model)
        {
            using var fs = File.Create(outPath!);
            var rowBytes = new byte[nVocab * sizeof(float)];
            for (int c = 0; c < windows; c++)
            {
                var toks = ids.AsSpan(c * nCtx, nCtx).ToArray();
                toks[0] = bos;
                using var cache = kvFactory!(nCtx);
                int rowStart = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_MUSE_KL_ROW_START"), out int rs) ? Math.Clamp(rs, 0, last - first) : 0;
                int rowCount = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_MUSE_KL_ROW_COUNT"), out int rc) ? Math.Max(1, rc) : int.MaxValue;
                int from = first + rowStart, to = (int)Math.Min(last, (long)from + rowCount - 1);
                for (int p0 = 0; p0 < from; p0 += 512)
                {
                    int n0 = Math.Min(512, from - p0);
                    using (model.Forward(toks.AsSpan(p0, n0), Enumerable.Range(p0, n0).ToArray(), 0, cache)) { }
                }
                for (int p = from; p <= to; p++)
                {
                    using ITensor lg = model.Forward(toks.AsSpan(p, 1), [p], 0, cache);
                    new ReadOnlySpan<byte>((byte*)lg.DataPointer, rowBytes.Length).CopyTo(rowBytes);
                    fs.Write(rowBytes);
                }
                fs.Flush();
            }
        }
    }
}
