using System.Runtime.InteropServices;
using DotLLM.Core.Models;

namespace DotLLM.Models.Architectures;

/// <summary>
/// Per-sequence state of <see cref="NemoChonkTransformerModel"/> (issue #2466), all in native memory:
/// <list type="bullet">
/// <item>per SSM layer: the conv carry <c>[k - 1][channels]</c> and the gated-delta-product state <c>[H][v][d]</c>, both F32 (the existing GDN/SSM
/// recurrent-state policy, tracked in #1144; 768 KiB + 198 KiB per SSM layer on the released model);</item>
/// <item>per attention layer: K and V <c>[n][head_dim]</c> and the indexer keys <c>[n][indexer_dim]</c>, all F16, grown geometrically
/// (1,280 bytes per token per layer on the released model: 512 K + 512 V + 256 indexer).</item>
/// </list>
/// </summary>
public sealed unsafe class NemoChonkSequenceState : IDisposable
{
    internal sealed class SsmSlot
    {
        public float* Conv;      // [(k-1) * channels]
        public float* State;     // [H * v * d]
        public long ConvFloats, StateFloats;
    }

    internal sealed class AttnSlot
    {
        public Half* K, V, IdxK;
        public int Capacity;
    }

    private readonly int _headDim, _idxDim;
    internal readonly SsmSlot[] Ssm;
    internal readonly AttnSlot[] Attn;
    private bool _disposed;

    /// <summary>Tokens consumed so far.</summary>
    public int Length { get; internal set; }

    /// <summary>The LoRA adapter (or the base model) that advanced this state (#2477): a state is never continued under a different adapter until it is reset.</summary>
    public DotLLM.Core.Lora.RecurrentAdapterBinding AdapterBinding { get; } = new();

    internal NemoChonkSequenceState(ModelConfig config)
    {
        var n = config.NemoChonk ?? throw new ArgumentException("not a nemochonk config", nameof(config));
        _headDim = config.HeadDim;
        _idxDim = n.IndexerHeadDim;
        int ssm = 0, attn = 0;
        for (int i = 0; i < n.TrunkLayers; i++) if (n.IsSsm(i)) ssm++; else attn++;
        Ssm = new SsmSlot[ssm];
        Attn = new AttnSlot[attn];
        long convFloats = (long)(n.SsmConvKernel - 1) * n.SsmConvChannels;
        long stateFloats = (long)n.SsmHeads * n.SsmValueHeadDim * n.SsmStateSize;
        for (int i = 0; i < ssm; i++)
        {
            Ssm[i] = new SsmSlot
            {
                Conv = (float*)NativeMemory.AlignedAlloc((nuint)(convFloats * sizeof(float)), 64),
                State = (float*)NativeMemory.AlignedAlloc((nuint)(stateFloats * sizeof(float)), 64),
                ConvFloats = convFloats, StateFloats = stateFloats,
            };
        }
        for (int i = 0; i < attn; i++) Attn[i] = new AttnSlot();
        Reset();
    }

    /// <summary>Resident bytes.</summary>
    public long Bytes
    {
        get
        {
            long b = 0;
            foreach (var s in Ssm) b += (s.ConvFloats + s.StateFloats) * sizeof(float);
            foreach (var a in Attn) b += (long)a.Capacity * (2 * _headDim + _idxDim) * sizeof(ushort);
            return b;
        }
    }

    /// <summary>Back to an empty sequence (KV capacity is kept).</summary>
    public void Reset()
    {
        foreach (var s in Ssm)
        {
            NativeMemory.Clear(s.Conv, (nuint)(s.ConvFloats * sizeof(float)));
            NativeMemory.Clear(s.State, (nuint)(s.StateFloats * sizeof(float)));
        }
        Length = 0;
        AdapterBinding.Reset();
    }

    /// <summary>Ensures every attention slot holds at least <paramref name="tokens"/> rows (geometric growth, contents kept).</summary>
    internal void EnsureCapacity(int tokens)
    {
        foreach (var a in Attn)
        {
            if (a.Capacity >= tokens) continue;
            int cap = Math.Max(tokens, Math.Max(256, a.Capacity * 2));
            a.K = Grow(a.K, a.Capacity, cap, _headDim, Length);
            a.V = Grow(a.V, a.Capacity, cap, _headDim, Length);
            a.IdxK = Grow(a.IdxK, a.Capacity, cap, _idxDim, Length);
            a.Capacity = cap;
        }
    }

    private static Half* Grow(Half* old, int oldCap, int newCap, int width, int used)
    {
        var p = (Half*)NativeMemory.AlignedAlloc((nuint)((long)newCap * width * sizeof(ushort)), 64);
        if (old is not null)
        {
            Buffer.MemoryCopy(old, p, (long)newCap * width * sizeof(ushort), (long)Math.Min(used, oldCap) * width * sizeof(ushort));
            NativeMemory.AlignedFree(old);
        }
        return p;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var s in Ssm) { NativeMemory.AlignedFree(s.Conv); NativeMemory.AlignedFree(s.State); }
        foreach (var a in Attn)
        {
            if (a.K is not null) NativeMemory.AlignedFree(a.K);
            if (a.V is not null) NativeMemory.AlignedFree(a.V);
            if (a.IdxK is not null) NativeMemory.AlignedFree(a.IdxK);
        }
        GC.SuppressFinalize(this);
    }
}
