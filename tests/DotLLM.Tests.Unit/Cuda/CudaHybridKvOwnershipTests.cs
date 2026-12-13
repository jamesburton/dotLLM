using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Fixture = DotLLM.Tests.Unit.Cuda.CudaQwen3MoeHybridParityTests.CudaQwen3MoeHybridFixture;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2351: the CUDA hybrid hosts keep the K/V rows of ONE sequence in model-owned storage (the handle carries only a length). A second handle used to take that storage over
/// in the middle of the layer loop: it freed the first one's rows BEFORE asking admission (a refusal left no rows and a moved handle length), and nothing told the first
/// handle its rows were gone, so continuing it attended over replaced storage with no error. Now the second handle is admitted first (a refusal changes nothing), and a
/// handle whose rows are gone throws when it continues. The pattern is <c>CudaQwen4ExpScratchTests.A_refused_second_handle_...</c>, for the Qwen3.5-MoE host and the dense host.
/// </summary>
/// <remarks>
/// Mutants (each must fail): (1) no admission in <c>ClaimKvStorage</c> before the old owner is dropped, so the free-first <c>EnsureF16KvCache</c> frees the rows and then the
/// refusal leaves the first handle over empty storage; (2) <c>ClaimKvStorage</c> not called at all (the old behaviour); (3) the non-owner position check removed, so a handle
/// that lost its rows continues.
/// </remarks>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaHybridKvOwnershipTests : IDisposable
{
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-kv-own-{Guid.NewGuid():N}");

    public CudaHybridKvOwnershipTests() => Directory.CreateDirectory(_scratch);

    public void Dispose()
    {
        CudaAdmission.FreeBytesOverride = null;
        CudaQwen3HybridDenseTransformerModel.FreeVramOverride = null;
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
    }

    // ── the Qwen3.5-MoE host ─────────────────────────────────────────────────

    private static readonly int[] Prompt = [3, 1, 4];
    private static readonly int[] PromptPos = [0, 1, 2];

    private static float[] Last(ITensor t)
    {
        using (t)
        {
            int rows = t.Shape[0], cols = t.Shape[1];
            unsafe { return new ReadOnlySpan<float>((void*)t.DataPointer, rows * cols).Slice((rows - 1) * cols, cols).ToArray(); }
        }
    }

    /// <summary>A refused second handle (larger, so it needs new storage) changes nothing: not the first handle's rows, not the model's state, not its own length.</summary>
    [SkippableFact]
    public void Moe_refused_second_handle_leaves_the_first_handle_exactly_as_it_was()
    {
        string ptx = MoePtx();
        using var fixture = Fixture.Build(seed: 23);
        float[] want = MoeContinue(fixture, ptx, disturb: null);
        float[] got = MoeContinue(fixture, ptx, (m, a) =>
        {
            var second = m.CreateKvCache(8);
            CudaAdmission.FreeBytesOverride = () => 0;
            try { Assert.Throws<DeviceMemoryAdmissionException>(() => m.Forward([5, 0, 3], PromptPos, -1, second)); }
            finally { CudaAdmission.FreeBytesOverride = null; }
            Assert.Equal(0, second.CurrentLength);   // the refused forward did not move its handle
        });
        Assert.Equal(want, got);   // bit-identical: the same kernels over the same rows and state
    }

    [SkippableTheory]
    [InlineData(4)]   // the same size: the storage is shared, nothing is allocated
    [InlineData(8)]   // larger: the storage is replaced
    public void Moe_a_handle_whose_rows_were_taken_over_throws_when_it_continues(int secondLength)
    {
        string ptx = MoePtx();
        using var fixture = Fixture.Build(seed: 23);
        using var m = BuildMoe(fixture, ptx);
        var first = m.CreateKvCache(4);
        using (m.Forward(Prompt, PromptPos, -1, first)) { }
        var second = m.CreateKvCache(secondLength);
        using (m.Forward([5, 0, 3], PromptPos, -1, second)) { }
        var ex = Assert.Throws<InvalidOperationException>(() => m.Forward([2], [3], -1, first));
        Assert.Contains("not in the model's K/V storage", ex.Message);
        Assert.Equal(3, first.CurrentLength);   // and it did not move
        // It can start again from position 0, which takes the storage back.
        first.Rollback(0);
        using (m.Forward(Prompt, PromptPos, -1, first)) { }
        using (m.Forward([2], [3], -1, first)) { }
    }

    private static float[] MoeContinue(Fixture fixture, string ptx, Action<CudaQwen3MoeHybridTransformerModel, CudaHybridKvCacheHandle>? disturb)
    {
        using var m = BuildMoe(fixture, ptx);
        var first = m.CreateKvCache(4);
        using (m.Forward(Prompt, PromptPos, -1, first)) { }
        disturb?.Invoke(m, first);
        return Last(m.Forward([2], [3], -1, first));
    }

    private static CudaQwen3MoeHybridTransformerModel BuildMoe(Fixture f, string ptx) => CudaQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(
        f.Config, f.Layers, f.OutputNormWeight, f.TokenEmbedPtr, QuantizationType.F32, f.OutputWeightPtr, QuantizationType.F32, f.Config.VocabSize, f.Config.HiddenSize,
        deviceId: 0, ptxDir: ptx);

    private static string MoePtx()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        return Ptx() ?? throw new SkipException("PTX files not found");
    }

    // ── the dense host ───────────────────────────────────────────────────────

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Dense_refused_second_handle_leaves_the_first_handle_exactly_as_it_was(bool copying)
    {
        float[] want = DenseContinue(copying, disturb: null);
        float[] got = DenseContinue(copying, (m, a) =>
        {
            var second = m.CreateKvCache(16);
            CudaQwen3HybridDenseTransformerModel.FreeVramOverride = 0;
            try { Assert.Throws<DeviceMemoryAdmissionException>(() => m.Forward([5, 2, 6], PromptPos, -1, second, lastTokenLogitsOnly: true)); }
            finally { CudaQwen3HybridDenseTransformerModel.FreeVramOverride = null; }
            Assert.Equal(0, second.CurrentLength);
        });
        Assert.Equal(want, got);
    }

    [SkippableTheory]
    [InlineData(8, false)]
    [InlineData(16, false)]
    [InlineData(8, true)]
    [InlineData(16, true)]
    public void Dense_a_handle_whose_rows_were_taken_over_throws_when_it_continues(int secondLength, bool copying)
    {
        using var l = LoadDense();
        var m = l.Model;
        if (copying) m.UseCopyingKvGrowthForTest();
        var first = m.CreateKvCache(8);
        using (m.Forward(Prompt, PromptPos, -1, first, lastTokenLogitsOnly: true)) { }
        var second = m.CreateKvCache(secondLength);
        using (m.Forward([5, 2, 6], PromptPos, -1, second, lastTokenLogitsOnly: true)) { }
        var ex = Assert.Throws<InvalidOperationException>(() => m.Forward([2], [3], -1, first, lastTokenLogitsOnly: true));
        Assert.Contains("not in the model's K/V storage", ex.Message);
        Assert.Equal(3, first.CurrentLength);
        first.Rollback(0);
        using (m.Forward(Prompt, PromptPos, -1, first, lastTokenLogitsOnly: true)) { }
        using (m.Forward([2], [3], -1, first, lastTokenLogitsOnly: true)) { }
    }

    private float[] DenseContinue(bool copying, Action<CudaQwen3HybridDenseTransformerModel, CudaHybridKvCacheHandle>? disturb)
    {
        using var l = LoadDense();
        var m = l.Model;
        if (copying) m.UseCopyingKvGrowthForTest();
        var first = m.CreateKvCache(8);
        using (m.Forward(Prompt, PromptPos, -1, first, lastTokenLogitsOnly: true)) { }
        disturb?.Invoke(m, first);
        return Last(m.Forward([2], [3], -1, first, lastTokenLogitsOnly: true));
    }

    private Loaded LoadDense()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        string? ptx = Ptx();
        Skip.If(ptx is null, "PTX files not found");
        string path = SyntheticQwen35HybridDenseMtpGguf.Write(Path.Combine(_scratch, $"m-{Guid.NewGuid():N}.gguf"), withMtp: false, contextLength: 16);
        var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        return new Loaded(gguf, CudaQwen3HybridDenseTransformerModel.LoadFromGguf(gguf, config, deviceId: 0, ptx!));
    }

    private sealed record Loaded(GgufFile Gguf, CudaQwen3HybridDenseTransformerModel Model) : IDisposable
    {
        public void Dispose() { Model.Dispose(); Gguf.Dispose(); }
    }

    private static bool CudaPresent()
    {
        string lib = OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1";
        if (!NativeLibrary.TryLoad(lib, out nint h)) return false;
        NativeLibrary.Free(h);
        return Probe();
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static bool Probe() => CudaDevice.IsAvailable();

    private static string? Ptx()
    {
        foreach (var dir in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            var full = Path.GetFullPath(dir);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.ptx").Length > 0) return full;
        }
        return null;
    }
}
