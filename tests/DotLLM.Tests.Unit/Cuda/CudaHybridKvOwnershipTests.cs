using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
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

    private bool? _dp4a, _mmq;
    private bool _overridden;

    public void Dispose()
    {
        if (_overridden) { CudaSmallSGemvDispatch.Dp4aOverride = _dp4a; CudaSmallSGemvDispatch.MmqOverride = _mmq; }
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
            var second = m.CreateKvCache(LengthThatNeedsNewStorage(m));   // not a fixed 16: in place the first handle's pages already hold 16 tokens, and a growth that adds nothing asks no admission (and must not)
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

    // ── late scratch: grown inside the layer loop, after the storage was taken over (#2351) ──────────────────────────────────

    private static readonly int[] Twelve = [5, 2, 6, 1, 3, 0, 4, 2, 6, 5, 1, 3];
    private static readonly int[] TwelvePos = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

    /// <summary>
    /// A second handle of the SAME size needs no new K/V storage, so its admission asks nothing; but 12 rows is wider than the 8-column PQ2_0 GEMV, so its prefill widens a
    /// projection to F16 scratch (and grows the per-row state) INSIDE the layer loop. That growth used to be refused after the handle had taken the storage over, which left the first
    /// handle without rows although the second forward failed. Now the scratch is admitted first.
    /// </summary>
    [SkippableFact]
    public void Dense_scratch_refused_at_the_second_forward_leaves_the_first_handle_exactly_as_it_was()
    {
        float[] want;
        using (var l0 = LoadDense(pq2: true))
        {
            var f0 = l0.Model.CreateKvCache(16);
            using (l0.Model.Forward(Prompt, PromptPos, -1, f0, lastTokenLogitsOnly: true)) { }
            want = Last(l0.Model.Forward([2], [3], -1, f0, lastTokenLogitsOnly: true));
        }
        using var l = LoadDense(pq2: true);
        var m = l.Model;
        var first = m.CreateKvCache(16);
        using (m.Forward(Prompt, PromptPos, -1, first, lastTokenLogitsOnly: true)) { }
        Assert.Equal(0, m.DequantScratchF16WeightBytes);   // 3 rows read the packed blocks in place: nothing yet
        var second = m.CreateKvCache(16);
        CudaAdmission.FreeBytesOverride = () => 0;
        CudaQwen3HybridDenseTransformerModel.FreeVramOverride = 0;
        try { Assert.Throws<DeviceMemoryAdmissionException>(() => m.Forward(Twelve, TwelvePos, -1, second, lastTokenLogitsOnly: true)); }
        finally { CudaAdmission.FreeBytesOverride = null; CudaQwen3HybridDenseTransformerModel.FreeVramOverride = null; }
        Assert.Equal(0, second.CurrentLength);
        Assert.Equal(want, Last(m.Forward([2], [3], -1, first, lastTokenLogitsOnly: true)));   // the first handle continues, bit-identical to a run that never saw the second

        // The control: the same forward on a card with room does need the scratch (so the refusal above could not have been vacuous), and the pre-warm sized it exactly.
        first.Rollback(0);
        using (m.Forward(Twelve, TwelvePos, -1, second, lastTokenLogitsOnly: true)) { }
        Assert.True(m.DequantScratchF16WeightBytes > 0, "a 12-row prefill over PQ2_0 projections must widen one to F16 scratch");
    }

    /// <summary>
    /// The same refusal when only the F16 weight-dequant scratch is missing: the per-row state is already as wide as the second forward needs (a 12-row forward through the packed
    /// PQ2_0 MMQ, which reads the blocks in place), so the dequant widening is the one growth left for the layer loop.
    /// </summary>
    [SkippableFact]
    public void Dense_dequant_scratch_refused_at_the_second_forward_leaves_the_first_handle_exactly_as_it_was()
    {
        using var l = LoadDense(pq2: true);
        var m = l.Model;
        CudaSmallSGemvDispatch.MmqOverride = true;   // restored by LoadDense's bookkeeping
        var first = m.CreateKvCache(16);
        using (m.Forward(Twelve, TwelvePos, -1, first, lastTokenLogitsOnly: true)) { }   // widens the per-row state to 16 rows
        Skip.If(m.DequantScratchF16WeightBytes != 0, "the packed PQ2_0 prefill GEMM is not available here, so this forward already widened a projection");
        CudaSmallSGemvDispatch.MmqOverride = false;
        first.Rollback(3);
        float[] want;
        using (var l0 = LoadDense(pq2: true))
        {
            var f0 = l0.Model.CreateKvCache(16);
            CudaSmallSGemvDispatch.MmqOverride = true;
            using (l0.Model.Forward(Twelve, TwelvePos, -1, f0, lastTokenLogitsOnly: true)) { }
            CudaSmallSGemvDispatch.MmqOverride = false;
            f0.Rollback(3);
            want = Last(l0.Model.Forward([2], [3], -1, f0, lastTokenLogitsOnly: true));
        }
        var second = m.CreateKvCache(16);
        CudaAdmission.FreeBytesOverride = () => 0;
        CudaQwen3HybridDenseTransformerModel.FreeVramOverride = 0;
        try { Assert.Throws<DeviceMemoryAdmissionException>(() => m.Forward(Twelve, TwelvePos, -1, second, lastTokenLogitsOnly: true)); }
        finally { CudaAdmission.FreeBytesOverride = null; CudaQwen3HybridDenseTransformerModel.FreeVramOverride = null; }
        Assert.Equal(0, second.CurrentLength);
        Assert.Equal(want, Last(m.Forward([2], [3], -1, first, lastTokenLogitsOnly: true)));
    }

    /// <summary>The pre-warm is exactly what the forward needs: a wide forward right after a claim grows nothing further.</summary>
    [SkippableFact]
    public void Dense_prewarm_sizes_the_dequant_scratch_exactly()
    {
        using var l = LoadDense(pq2: true);
        var m = l.Model;
        var a = m.CreateKvCache(16);
        using (m.Forward(Prompt, PromptPos, -1, a, lastTokenLogitsOnly: true)) { }
        var b = m.CreateKvCache(16);
        CudaAdmission.FreeBytesOverride = () => 0;
        CudaQwen3HybridDenseTransformerModel.FreeVramOverride = 0;
        try { Assert.Throws<DeviceMemoryAdmissionException>(() => m.Forward(Twelve, TwelvePos, -1, b, lastTokenLogitsOnly: true)); }
        finally { CudaAdmission.FreeBytesOverride = null; CudaQwen3HybridDenseTransformerModel.FreeVramOverride = null; }
        using (m.Forward(Twelve, TwelvePos, -1, b, lastTokenLogitsOnly: true)) { }
        long afterFirstWide = m.DequantScratchF16WeightBytes;
        b.Rollback(0);
        using (m.Forward(Twelve, TwelvePos, -1, b, lastTokenLogitsOnly: true)) { }
        Assert.Equal(afterFirstWide, m.DequantScratchF16WeightBytes);
    }

    /// <summary>
    /// A prefix restore into a handle makes it the storage's owner. It used to do that unconditionally (zero the length, replace the storage, free first), so a refusal after the
    /// fact left the previous owner without rows; now it claims the storage like a forward at position 0 does.
    /// </summary>
    [SkippableFact]
    public void Dense_restore_into_a_second_handle_refused_leaves_the_first_handle_exactly_as_it_was()
    {
        float[] want;
        using (var l0 = LoadDense())
        {
            var src0 = l0.Model.CreateKvCache(8);
            using (l0.Model.Forward(Prompt, PromptPos, -1, src0, lastTokenLogitsOnly: true)) { }
            using var snap0 = l0.Model.CapturePrefixSnapshot(src0, 3, RecurrentPrefixSnapshotStorage.Device);
            var f0 = l0.Model.CreateKvCache(8);
            using (l0.Model.Forward(Prompt, PromptPos, -1, f0, lastTokenLogitsOnly: true)) { }
            want = Last(l0.Model.Forward([2], [3], -1, f0, lastTokenLogitsOnly: true));
        }
        using var l = LoadDense();
        var m = l.Model;
        var snapshotSource = m.CreateKvCache(8);
        using (m.Forward(Prompt, PromptPos, -1, snapshotSource, lastTokenLogitsOnly: true)) { }
        using var snapshot = m.CapturePrefixSnapshot(snapshotSource, 3, RecurrentPrefixSnapshotStorage.Device);
        var first = m.CreateKvCache(8);
        using (m.Forward(Prompt, PromptPos, -1, first, lastTokenLogitsOnly: true)) { }
        var second = m.CreateKvCache(LengthThatNeedsNewStorage(m));   // larger: its storage must be admitted
        CudaQwen3HybridDenseTransformerModel.FreeVramOverride = 0;
        try { Assert.Throws<DeviceMemoryAdmissionException>(() => m.RestorePrefixSnapshot(snapshot, second)); }
        finally { CudaQwen3HybridDenseTransformerModel.FreeVramOverride = null; }
        Assert.Equal(0, second.CurrentLength);
        Assert.Equal(want, Last(m.Forward([2], [3], -1, first, lastTokenLogitsOnly: true)));
    }

    /// <summary>A restore that succeeds takes the storage: the handle it displaced throws when it continues instead of attending over the restored rows.</summary>
    [SkippableFact]
    public void Dense_restore_tells_the_previous_owner_its_rows_are_gone()
    {
        using var l = LoadDense();
        var m = l.Model;
        var source = m.CreateKvCache(8);
        using (m.Forward(Prompt, PromptPos, -1, source, lastTokenLogitsOnly: true)) { }
        using var snapshot = m.CapturePrefixSnapshot(source, 3, RecurrentPrefixSnapshotStorage.Device);
        var first = m.CreateKvCache(8);
        using (m.Forward(Prompt, PromptPos, -1, first, lastTokenLogitsOnly: true)) { }
        var second = m.CreateKvCache(8);
        m.RestorePrefixSnapshot(snapshot, second);
        Assert.Equal(3, second.CurrentLength);
        var ex = Assert.Throws<InvalidOperationException>(() => m.Forward([2], [3], -1, first, lastTokenLogitsOnly: true));
        Assert.Contains("not in the model's K/V storage", ex.Message);
        using (m.Forward([2], [3], -1, second, lastTokenLogitsOnly: true)) { }   // and the restored handle continues
    }

    /// <summary>The Qwen3.5-MoE host: a second handle's wider forward grows the per-row state and the routed-MoE scratch, which asked no admission at all and ran inside the layer loop.</summary>
    [SkippableFact]
    public void Moe_scratch_refused_at_the_second_forward_leaves_the_first_handle_exactly_as_it_was()
    {
        string ptx = MoePtx();
        using var fixture = Fixture.Build(seed: 23);
        int[] wide = Enumerable.Range(0, 8).Select(i => i % 7).ToArray();
        int[] widePos = Enumerable.Range(0, 8).ToArray();
        float[] want = MoeContinue64(fixture, ptx, disturb: null);
        float[] got = MoeContinue64(fixture, ptx, (m, a) =>
        {
            var second = m.CreateKvCache(8);
            CudaAdmission.FreeBytesOverride = () => 0;
            try { Assert.Throws<DeviceMemoryAdmissionException>(() => m.Forward(wide, widePos, -1, second)); }
            finally { CudaAdmission.FreeBytesOverride = null; }
            Assert.Equal(0, second.CurrentLength);
        });
        Assert.Equal(want, got);
    }

    /// <summary>
    /// #2351 / #2292: once <c>PrewarmForwardScratch</c> has planned a forward (the activation staging, the weight dequant, the shared experts), the forward itself grows none of those scratches inside the
    /// layer loop. The F32 fixture of this suite plans no dequant or staging at all (every projection is cuBLAS F32), so this checks the counter and the wiring; the plan arithmetic that a quantized model
    /// exercises is pinned without a GPU in <c>CudaForwardScratchPlanTests</c>.
    /// </summary>
    [SkippableFact]
    public void Moe_a_forward_after_the_prewarm_grows_no_forward_scratch()
    {
        string ptx = MoePtx();
        using var fixture = Fixture.Build(seed: 23);
        using var m = BuildMoe(fixture, ptx);
        int[] wide = Enumerable.Range(0, 8).Select(i => i % 7).ToArray();
        int[] widePos = Enumerable.Range(0, 8).ToArray();
        m.PrewarmForwardScratchForTest(wide.Length);
        long before = m.ForwardScratchGrowths;
        var handle = m.CreateKvCache(8);
        using (m.Forward(wide, widePos, -1, handle)) { }
        Assert.Equal(before, m.ForwardScratchGrowths);
    }

    private static float[] MoeContinue64(Fixture fixture, string ptx, Action<CudaQwen3MoeHybridTransformerModel, CudaHybridKvCacheHandle>? disturb)
    {
        using var m = BuildMoe(fixture, ptx);
        var first = m.CreateKvCache(8);
        using (m.Forward(Prompt, PromptPos, -1, first)) { }
        disturb?.Invoke(m, first);
        return Last(m.Forward([2], [3], -1, first));
    }

    /// <summary>
    /// The smallest power-of-two handle length (from 16) whose K/V storage the dense host must newly allocate, measured on the model after its first handle has
    /// forwarded. The in-place (virtual memory) storage maps whole allocation granules (2 MiB per buffer on a real card), so a tiny fixture's first handle already
    /// covers 16 tokens: a "larger" handle of 16 then adds no pages, allocates nothing, and is correctly never refused. A refusal test needs a length that really grows.
    /// </summary>
    private static int LengthThatNeedsNewStorage(CudaQwen3HybridDenseTransformerModel m)
    {
        for (long len = 16; len <= 1 << 28; len *= 2)
            if (m.KvStorageGrowthBytes((int)len) > 0) return (int)len;
        throw new InvalidOperationException("no handle length needs new K/V storage");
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

    private Loaded LoadDense(bool pq2 = false)
    {
        if (pq2 && !_overridden) { _overridden = true; _dp4a = CudaSmallSGemvDispatch.Dp4aOverride; _mmq = CudaSmallSGemvDispatch.MmqOverride; CudaSmallSGemvDispatch.Dp4aOverride = false; CudaSmallSGemvDispatch.MmqOverride = false; }   // the packed prefill GEMMs off: wide PQ2_0 projections take the dequant + cuBLAS route under test
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        string? ptx = Ptx();
        Skip.If(ptx is null, "PTX files not found");
        string path = SyntheticQwen35HybridDenseMtpGguf.Write(Path.Combine(_scratch, $"m-{Guid.NewGuid():N}.gguf"), withMtp: false, contextLength: 16, pq2_0Projections: pq2);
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
