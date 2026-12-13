using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Gguf;
using DotLLM.Core.Configuration;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2349: device bytes per row of a qwen4exp prefill chunk, counted from the live allocations (<see cref="CudaDriverApi.TestLedger"/>) at the widths of Qwen4-35B-A3B (hidden 2048,
/// 16 x 256 heads over 2 K/V heads, GDN 16 / 32 heads of 128, top-8 of 512-wide experts, low rank 256, one n-gram layer). A row costs the same there with 8 experts as with 256 except for
/// the router logits (4 bytes per expert), so the checkpoint stays small.
/// </summary>
[Collection(CudaCollection.Name)]
[Trait("Category", "GPU")]
public sealed unsafe class CudaQwen4ExpScratchBytesTests(ITestOutputHelper output) : IDisposable
{
    internal static readonly Q4eGeometry RealWidths = new()
    {
        Hidden = 2048, Layers = 4, Heads = 16, KvHeads = 2, HeadDim = 256, RopeDim = 64, Experts = 8, TopK = 8, MoeInter = 512, SharedInter = 512,
        Nk = 16, Nv = 32, DState = 128, HcLowRank = 256, IdxHeads = 4, IdxDim = 128, Budget = 2048, Vocab = 256, Context = 4096,
    };

    private readonly string _path = Path.Combine(Path.GetTempPath(), "dotllm-q4e-bytes-" + Guid.NewGuid().ToString("N") + ".gguf");

    public void Dispose()
    {
        CudaDriverApi.TestLedger = null;
        try { File.Delete(_path); } catch (IOException) { }
    }

    /// <summary>
    /// Most KiB a row may cost (#2349). Measured on this geometry: 565.2 before the stage arena, 389.0 with the routed experts over the token mixers, 351.7 with GDN over QSA,
    /// 237.2 with every stage shared, 157.2 with buffers of one stage shared by their steps. On the card add about 1 KiB of router logits (256 experts) and 4 KiB per streamed
    /// layout. A 2048-row chunk beside 27 CPU-expert layers on a 12 GB card has roughly 400 MiB, about 200 KiB per row.
    /// </summary>
    private const double MaxKiBPerRow = 175;

    [SkippableFact]
    public void Scratch_bytes_per_row_at_the_35B_widths()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        File.WriteAllBytes(_path, Qwen4ExpRandomGguf.Build(RealWidths, Q4eQuant.RealMixQ5KQ80));
        CudaDriverApi.TestLedger = new();
        using var m = Q4eCudaRig.LoadCuda(_path, ptx, CudaQwen4ExpPrecision.Compact, out GgufFile g);
        using var file = g;
        var kv = m.CreateKvCache(4096);
        using (m.Forward(VulkanQwen4ExpParityTests.Ids(40, m.Config.VocabSize, seed: 3), Enumerable.Range(0, 40).ToArray(), -1, kv, true)) { }

        long Bytes(int rows)
        {
            m.Q4Scratch.Yield();
            long idle = CudaDriverApi.TestLedger!.Values.Sum();
            Assert.Equal(rows, m.Q4Scratch.Prepare(rows, 1, rows));
            return CudaDriverApi.TestLedger.Values.Sum() - idle;
        }
        long at512 = Bytes(512), at1024 = Bytes(1024), at2048 = Bytes(2048);
        double perRow = (at2048 - at1024) / 1024.0 / 1024, check = (at1024 - at512) / 512.0 / 1024;
        output.WriteLine($"scratch: 512 rows {at512 / 1048576.0:F1} MiB, 1024 rows {at1024 / 1048576.0:F1} MiB, 2048 rows {at2048 / 1048576.0:F1} MiB; {perRow:F2} KiB per row, fixed {(2 * at1024 - at2048) / 1048576.0:F1} MiB");
        Assert.Equal(check, perRow, 1.0);
        Assert.InRange(perRow, 1, MaxKiBPerRow);
    }
}
