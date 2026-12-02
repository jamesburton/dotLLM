using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Cuda.Architectures;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2089 (#2082): the CUDA GDN-gate narrowing policy shared by the dense and MoE hybrid hosts. Device-free: runs on any machine. The device behaviour
/// (bit-identity of the narrowed route) is pinned by <c>CudaForward_GdnGateBf16Narrowing_IsBitIdenticalToF32Route</c> in the MoE hybrid parity tests.
/// </summary>
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaGdnGateNarrowingPolicyTests
{
    private const string Var = "DOTLLM_CUDA_GDN_GATE_BF16_NARROW";

    private sealed class Gate : IDisposable
    {
        public readonly nint Ptr;
        public readonly int Count;
        public Gate(int count, bool exactBf16, int inexactAt = -1)
        {
            Count = count;
            Ptr = (nint)NativeMemory.AlignedAlloc((nuint)(count * sizeof(uint)), 64);
            uint* w = (uint*)Ptr;
            for (int i = 0; i < count; i++) w[i] = BitConverter.SingleToUInt32Bits(0.03125f * (i + 1)) & 0xFFFF0000u;
            if (!exactBf16 && inexactAt >= 0) w[inexactAt] |= 0x0001u;
        }
        public GdnGateNarrowing.GateTensor Tensor(QuantizationType qt = QuantizationType.F32, int rowLength = 32)
            => new(qt, rowLength, Ptr, Count);
        public void Dispose() => NativeMemory.AlignedFree((void*)Ptr);
    }

    [Fact]
    public void BothExactF32EvenRows_Narrow()
    {
        using var a = new Gate(64, true); using var b = new Gate(64, true);
        Assert.True(GdnGateNarrowing.CanNarrowPair(true, a.Tensor(), b.Tensor()));
    }

    [Fact]
    public void Disabled_NeverNarrows_AndNeverScansTheTensor()
    {
        // A null host pointer would fault if the exactness scan ran: the switch must short-circuit first.
        var none = new GdnGateNarrowing.GateTensor(QuantizationType.F32, 32, 0, 64);
        Assert.False(GdnGateNarrowing.CanNarrowPair(false, none, none));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(31)]
    [InlineData(63)]
    public void OneInexactGate_KeepsBothF32(int inexactAt)
    {
        using var exact = new Gate(64, true); using var bad = new Gate(64, false, inexactAt);
        Assert.False(GdnGateNarrowing.CanNarrowPair(true, bad.Tensor(), exact.Tensor()));
        Assert.False(GdnGateNarrowing.CanNarrowPair(true, exact.Tensor(), bad.Tensor()));
    }

    [Theory]
    [InlineData(QuantizationType.BF16)]
    [InlineData(QuantizationType.F16)]
    [InlineData(QuantizationType.Q8_0)]
    public void NonF32Gate_KeepsBoth(QuantizationType qt)
    {
        using var a = new Gate(64, true); using var b = new Gate(64, true);
        Assert.False(GdnGateNarrowing.CanNarrowPair(true, a.Tensor(qt), b.Tensor()));
        Assert.False(GdnGateNarrowing.CanNarrowPair(true, a.Tensor(), b.Tensor(qt)));
    }

    [Fact]
    public void OddRowLength_KeepsBoth()
    {
        using var a = new Gate(64, true); using var b = new Gate(63, true);
        Assert.False(GdnGateNarrowing.CanNarrowPair(true, a.Tensor(), b.Tensor(rowLength: 63)));
        Assert.False(GdnGateNarrowing.CanNarrowPair(true, b.Tensor(rowLength: 63), a.Tensor()));
    }

    [Fact]
    public void BothHosts_ShareOneOptInSwitch_DefaultOff()
    {
        // Same variable, same default (off) on the dense and the MoE host.
        bool expected = GdnGateNarrowing.EnvEnabled(Var, defaultOn: false);
        Assert.Equal(expected, CudaQwen3MoeHybridTransformerModel.GdnGateBf16NarrowEnabled);
        Assert.Equal(expected, CudaQwen3HybridDenseTransformerModel.GdnGateBf16NarrowEnabled);
        if (Environment.GetEnvironmentVariable(Var) is null)
            Assert.False(CudaQwen3MoeHybridTransformerModel.GdnGateBf16NarrowEnabled);
    }

    // ── GGUF upload path (#2089 review): the descriptor -> policy / upload-argument construction both hosts share ──

    private static GgufTensorDescriptor Desc(int shape0, int shape1, QuantizationType qt = QuantizationType.F32)
        => new("blk.0.ssm_alpha.weight", new TensorShape(shape0, shape1), qt, 0);

    /// <summary>The row length the policy sees is the contraction dim Shape[0], never the output rows Shape[1]; the element count is the product.</summary>
    [Fact]
    public void GateOf_UsesShape0AsTheRowLength()
    {
        var g = GdnGateNarrowing.GateOf(Desc(64, 4), 0x1000);
        Assert.Equal(64, g.RowLength);
        Assert.Equal(256, g.ElementCount);
        Assert.Equal(QuantizationType.F32, g.Qt);
        Assert.Equal(0x1000, g.HostPtr);
    }

    /// <summary>Upload dimensions are (m = Shape[1], k = Shape[0]): swapped, an upload would size the device buffer from the wrong row length.</summary>
    [Fact]
    public void UploadDims_AreOutputRowsThenContractionDim()
    {
        Assert.Equal((4, 64), GdnGateNarrowing.UploadDims(Desc(64, 4)));
        Assert.Equal((64, 4), GdnGateNarrowing.UploadDims(Desc(4, 64)));
    }

    /// <summary>
    /// End to end through the construction the hosts use: an even contraction dim with an ODD output-row count narrows; the swapped shape (odd Shape[0]) must
    /// not. A host that read Shape[1] for the row length would decide the opposite on both.
    /// </summary>
    [Fact]
    public void RowLengthParity_IsDecidedFromShape0_NotShape1()
    {
        using var a = new Gate(64, true); using var b = new Gate(64, true);
        // Shape [32, 2]: even K = 32, rows 2 -> narrows. Shape [2, 32] is also even; use an odd count to separate the axes: [31, 2] (odd K) vs [2, 31] (even K).
        using var odd = new Gate(62, true); using var odd2 = new Gate(62, true);
        Assert.False(GdnGateNarrowing.CanNarrowPair(true, GdnGateNarrowing.GateOf(Desc(31, 2), odd.Ptr), GdnGateNarrowing.GateOf(Desc(31, 2), odd2.Ptr)));
        Assert.True(GdnGateNarrowing.CanNarrowPair(true, GdnGateNarrowing.GateOf(Desc(2, 31), odd.Ptr), GdnGateNarrowing.GateOf(Desc(2, 31), odd2.Ptr)));
        Assert.True(GdnGateNarrowing.CanNarrowPair(true, GdnGateNarrowing.GateOf(Desc(32, 2), a.Ptr), GdnGateNarrowing.GateOf(Desc(32, 2), b.Ptr)));
    }
}
