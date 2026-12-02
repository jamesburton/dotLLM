using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Architectures;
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
}
