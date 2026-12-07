using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// Storage precision of the Qwen4-Exp CUDA host's own persistent tensors (issue #2168; CLAUDE.md "Precision &amp; Expansion Rules").
/// <see cref="Compact"/> (default) stores the 4-stream residual as BF16 and the QSA indexer's pooled keys / tail / scores as F16, with F32
/// accumulation in registers; <see cref="Reference"/> stores both as F32 and exists as the parity arm (reference comparisons are the rule's
/// standing exception), also selectable for diagnosis with <c>DOTLLM_Q4E_CUDA_PRECISION=reference</c>.
/// </summary>
public enum CudaQwen4ExpPrecision
{
    /// <summary>BF16 residual streams, F16 indexer state.</summary>
    Compact = 0,

    /// <summary>F32 residual streams and indexer state (parity / diagnosis arm).</summary>
    Reference = 1,
}

/// <summary>Resolves the Qwen4-Exp CUDA storage precision (<c>DOTLLM_Q4E_CUDA_PRECISION</c> = <c>compact</c> | <c>reference</c>; default compact).</summary>
public static class CudaQwen4ExpPrecisionSetting
{
    /// <summary>The environment variable.</summary>
    public const string EnvVar = "DOTLLM_Q4E_CUDA_PRECISION";

    /// <summary>Parses <see cref="EnvVar"/>; an unknown value throws instead of silently defaulting.</summary>
    public static CudaQwen4ExpPrecision FromEnvironment() => Parse(Environment.GetEnvironmentVariable(EnvVar));

    /// <summary>Parses a value (null / empty = compact).</summary>
    public static CudaQwen4ExpPrecision Parse(string? value) => string.IsNullOrWhiteSpace(value) ? CudaQwen4ExpPrecision.Compact : value.Trim().ToLowerInvariant() switch
    {
        "compact" => CudaQwen4ExpPrecision.Compact,
        "reference" or "f32" => CudaQwen4ExpPrecision.Reference,
        _ => throw new ArgumentException($"{EnvVar}='{value}' is not one of compact, reference."),
    };
}

/// <summary>Device weights of one gated-residual module (<c>hc_*_{norm,down,up,inject}</c>, or the head's <c>output_hc_*</c>).</summary>
internal sealed class Q4GrWeights
{
    /// <summary>F32 <c>[streams * hidden]</c> gamma (HF <c>1 + weight</c> already folded by the converter).</summary>
    public nint Norm;
    /// <summary>Raw quantized <c>[streams*hidden -&gt; lowRank]</c> projection (Q8_0 on the released files), read in place.</summary>
    public nint Down; public QuantizationType DownQt; public int DownIn, DownOut;
    /// <summary>Raw quantized <c>[lowRank -&gt; streams*hidden]</c> projection.</summary>
    public nint Up; public QuantizationType UpQt; public int UpIn, UpOut;
    /// <summary>Raw <c>[streams*hidden -&gt; streams]</c> write-gain projection; 0 for the head mixer (it only reads).</summary>
    public nint Inject; public QuantizationType InjectQt; public int InjectIn, InjectOut;
}

/// <summary>Device weights and per-sequence state of one QSA layer's indexer.</summary>
internal sealed class Q4Indexer
{
    public nint QProj, KProj; public QuantizationType QQt, KQt; public int QIn, QOut, KIn, KOut;
    /// <summary>F32 <c>[indexerKeyLength]</c> gammas.</summary>
    public nint QNorm, KNorm;

    /// <summary>Pooled block keys, <c>[PooledCapacityBlocks, dim]</c> in the indexer element type; grown on demand.</summary>
    public nint Pooled;
    public int PooledCapacityBlocks;
    /// <summary>Raw keys of the current partial block, <c>[blockSize, dim]</c> in the indexer element type.</summary>
    public nint Tail;
    /// <summary>Tokens the indexer has absorbed (equals the next position of the sequence it serves).</summary>
    public int TokenCount;
}

/// <summary>
/// Device side of one n-gram (PLE) layer (#2239): the key / value projection weights (raw BF16, read in place by the GEMM), the hash constants, norms and conv taps,
/// the n-gram table as the kernels read it (a device-mapped, page-locked, READ-ONLY view of the GGUF mapping: never copied, never widened), the conv history
/// (ping-pong F16) and grow-only row scratch.
/// </summary>
internal sealed class Q4PleDevice
{
    public nint KeyW, ValW; public QuantizationType KeyQt, ValQt; public int KeyIn, KeyOut, ValIn, ValOut;
    /// <summary>int64 <c>[m0 m1 m2 | offsets x numHeads | vocabs x numHeads]</c>.</summary>
    public nint Par;
    /// <summary>F32 <c>[normKey | normQuery | normConv]</c>, each <c>[hc*hidden]</c>.</summary>
    public nint Gamma;
    /// <summary>F32 tap-major conv weights <c>[kernel, hc*hidden]</c>.</summary>
    public nint Tap;
    /// <summary>The 2-id hash window (device int32[2]) of the chunk being processed.</summary>
    public nint Win;
    /// <summary>Device pointer to the table's first byte (inside the registered mapping), its kind (0 F32, 1 F16, 2 BF16, 3 IQ4_NL) and row bytes.</summary>
    public nint Table; public int TableKind; public long RowBytes;
    /// <summary>The page-aligned host range registered for the table (to unregister), and its size.</summary>
    public nint RegStart; public long RegBytes;
    public int HistRows, Row, RowDim, NumHeads, HeadsPerNgram, Eos;
    /// <summary>Ping-pong F16 conv history <c>[HistRows, Row]</c>; <see cref="Cur"/> is the live one.</summary>
    public nint HistA, HistB; public int Cur;
    public nint Live => Cur == 0 ? HistA : HistB;
    public nint Other => Cur == 0 ? HistB : HistA;
    /// <summary>Grow-only per-row scratch: F16 embedding / key / value / conv input, F32 gates.</summary>
    public nint Emb, Key, Val, Normed, Gate;
    public long EmbBytes, KeyBytes, ValBytes, NormedBytes, GateBytes;
    /// <summary>Test seam (#2239 mutants): 0 none; 1 window off by one; 2 wrong hash multiplier (applied when built); 3 the host window never advances.</summary>
    public int Mutant;
    public long ForwardCount;

    public void Free()
    {
        if (RegStart != 0) { CudaDriverApi.cuMemHostUnregister(RegStart); RegStart = 0; }
        foreach (nint p in new[] { HistA, HistB, Emb, Key, Val, Normed, Gate }) if (p != 0) CudaDriverApi.cuMemFree_v2(p);
        HistA = HistB = Emb = Key = Val = Normed = Gate = 0;
    }
}

/// <summary>
/// Everything a <c>qwen4exp</c> trunk adds on top of the Qwen3.5 hybrid building blocks (<see cref="CudaQwen3MoeHybridTransformerModel"/>):
/// gated-residual weights, the QSA indexers, the host-side n-gram (PLE) branches, and grow-only scratch.
/// </summary>
internal sealed class Qwen4ExpDevice : IDisposable
{
    public required Qwen4ExpConfig Q4 { get; init; }
    public required CudaQwen4ExpPrecision Precision { get; init; }
    public required int Streams { get; init; }
    public required int LowRank { get; init; }
    public required int IndexerBlockSize { get; init; }
    public required int BudgetBlocks { get; init; }

    public required Q4GrWeights[] AttnGr { get; init; }
    public required Q4GrWeights[] FfnGr { get; init; }
    public required Q4GrWeights Head { get; init; }
    public required Q4Indexer?[] Indexers { get; init; }

    /// <summary>Host n-gram branch per layer (null elsewhere); runs on the host and round-trips the residual, as the Vulkan host does.</summary>
    public required Qwen4ExpPleBranch?[] Ple { get; init; }
    public required Qwen4ExpPleState?[] PleState { get; init; }

    /// <summary>Device n-gram branch per layer (#2239), null where the layer stays on the host (not built, the table could not be mapped, or the reference arm).</summary>
    public Q4PleDevice?[]? PleDev { get; set; }

    /// <summary>Device allocations to free on dispose (weights, indexer state).</summary>
    public required List<nint> Allocs { get; init; }

    /// <summary>True when the residual / indexer state are F32 (the reference arm).</summary>
    public bool Reference => Precision == CudaQwen4ExpPrecision.Reference;
    public int ResidualBytesPerElement => Reference ? sizeof(float) : sizeof(ushort);
    public int IndexerBytesPerElement => Reference ? sizeof(float) : sizeof(ushort);
    /// <summary>
    /// Element size of the per-chunk scratch exchanged with the projections (group-norm output, low-rank buffer, mix, write gains, indexer q / k rows):
    /// F16 by default, so the GEMMs read and write it in place (CLAUDE.md precision rule 1), F32 only in the reference arm.
    /// </summary>
    public int ScratchBytesPerElement => Reference ? sizeof(float) : sizeof(ushort);

    // Grow-only scratch (device), see Qwen4ExpDevice.Ensure.
    public nint Residual, Xn, Low, Mix, Gains, Iq, Ik, Scores, Sel, UncachedK, UncachedV, GqaPartial;
    public long ResidualBytes, XnBytes, LowBytes, MixBytes, GainsBytes, IqBytes, IkBytes, ScoresBytes, SelBytes, UncachedKBytes, UncachedVBytes, GqaPartialBytes;

    /// <summary>Host staging for the PLE layer's residual round trip.</summary>
    public float[]? PleHost;
    /// <summary>Compact arm: host copy of the BF16 residual rows for the n-gram layer's host round trip (no device F32 staging).</summary>
    public ushort[]? PleHostBf16;
    /// <summary>Host threads of the n-gram layer's projections (#2184: single-threaded they cost ~50 ms per token on Qwen4-35B-A3B), or null.</summary>
    public DotLLM.Cpu.Threading.ComputeThreadPool? PlePool;

    /// <summary>Live device bytes of the scratch buffers.</summary>
    public long ScratchBytes => ResidualBytes + XnBytes + LowBytes + MixBytes + GainsBytes + IqBytes + IkBytes + ScoresBytes + SelBytes + UncachedKBytes + UncachedVBytes + GqaPartialBytes;

    /// <summary>Bytes of indexer state (pooled keys + tails) currently allocated.</summary>
    public long IndexerStateBytes
    {
        get
        {
            long total = 0;
            foreach (var ix in Indexers)
            {
                if (ix is null) continue;
                total += (long)ix.PooledCapacityBlocks * Q4.IndexerKeyLength * IndexerBytesPerElement
                       + (long)IndexerBlockSize * Q4.IndexerKeyLength * IndexerBytesPerElement;
            }
            return total;
        }
    }

    /// <summary>Resets every per-sequence state: indexers and PLE histories (the recurrent GDN state is the host's).</summary>
    public void ResetSequence()
    {
        foreach (var ix in Indexers) if (ix is not null) ix.TokenCount = 0;
        foreach (var s in PleState) s?.Reset();
        if (PleDev is { } pds)
            foreach (var pd in pds)
                if (pd is not null && pd.HistA != 0)
                {
                    long bytes = (long)pd.HistRows * pd.Row * sizeof(ushort);
                    CudaDriverApi.cuMemsetD8_v2(pd.HistA, 0, (nuint)bytes).ThrowOnError();
                    CudaDriverApi.cuMemsetD8_v2(pd.HistB, 0, (nuint)bytes).ThrowOnError();
                    pd.Cur = 0;
                }
    }

    public void Dispose()
    {
        foreach (nint p in Allocs) if (p != 0) CudaDriverApi.cuMemFree_v2(p);
        Allocs.Clear();
        foreach (var ix in Indexers)
        {
            if (ix is null) continue;
            if (ix.Pooled != 0) CudaDriverApi.cuMemFree_v2(ix.Pooled);
            if (ix.Tail != 0) CudaDriverApi.cuMemFree_v2(ix.Tail);
            ix.Pooled = ix.Tail = 0;
        }
        nint[] scratch = [Residual, Xn, Low, Mix, Gains, Iq, Ik, Scores, Sel, UncachedK, UncachedV, GqaPartial];
        foreach (nint p in scratch) if (p != 0) CudaDriverApi.cuMemFree_v2(p);
        Residual = Xn = Low = Mix = Gains = Iq = Ik = Scores = Sel = UncachedK = UncachedV = GqaPartial = 0;
        foreach (var s in PleState) s?.Dispose();
        if (PleDev is { } pdisp) foreach (var pd in pdisp) pd?.Free();
        PlePool?.Dispose();
        PlePool = null;
    }
}
