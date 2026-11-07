using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Engine.KvCache;
using Xunit;

namespace DotLLM.Tests.Unit.Engine.KvCache;

/// <summary>
/// #1340 contract on the KV side (#1120, #1500 sibling): every Q8_0 K/V row the CPU quantized cache stores must be
/// bit-identical to the scalar reference quantizer (<c>d = amax/127</c> IEEE, <c>id = 1/d</c> IEEE, round-half-even,
/// clamp +-127) on the exact-tie corpus, because the int8 QK^T quantizes Q with that same quantizer and the two
/// sides must share one rounding rule. Covers the direct (window 0) store and the quantize-on-evict store.
/// </summary>
public sealed unsafe class KvQuantizerRoundingContractTests
{
    private const int Stride = 32; // one Q8_0 block per row: numKvHeads 1, headDim 32

    private static byte[] Reference(float[] corpus)
    {
        var expected = new byte[corpus.Length / 32 * 34];
        fixed (float* src = corpus)
        fixed (byte* dst = expected)
            MatMul.QuantizeF32ToQ8_0Scalar(src, dst, corpus.Length);
        return expected;
    }

    [Fact]
    public void QuantizedKvCache_Q8_0Rows_BitIdenticalToScalarReference_OnTieCorpus()
    {
        float[] corpus = ActivationQuantizerCorpus.BuildCorpus(out string[] labels);
        int rows = labels.Length;
        byte[] expected = Reference(corpus);

        using var cache = new QuantizedKvCache(numLayers: 1, numKvHeads: 1, headDim: Stride, maxSeqLen: rows,
            KvCacheDType.Q8_0, KvCacheDType.Q8_0, windowSize: 0);
        int[] positions = new int[rows];
        for (int i = 0; i < rows; i++) positions[i] = i;
        fixed (float* src = corpus)
        {
            var k = new TensorRef(rows, Stride, DType.Float32, -1, (nint)src);
            cache.Update(k, k, positions, 0);
        }

        var stored = new ReadOnlySpan<byte>((void*)cache.GetQuantizedKeysPtr(0), rows * 34);
        var storedV = new ReadOnlySpan<byte>((void*)cache.GetQuantizedValuesPtr(0), rows * 34);
        for (int r = 0; r < rows; r++)
        {
            Assert.True(stored.Slice(r * 34, 34).SequenceEqual(expected.AsSpan(r * 34, 34)), $"K row {r} '{labels[r]}' differs from the scalar reference");
            Assert.True(storedV.Slice(r * 34, 34).SequenceEqual(expected.AsSpan(r * 34, 34)), $"V row {r} '{labels[r]}' differs from the scalar reference");
        }
    }

    [Fact]
    public void QuantizedKvCache_Q8_0EvictedRows_BitIdenticalToScalarReference_OnTieCorpus()
    {
        float[] corpus = ActivationQuantizerCorpus.BuildCorpus(out string[] labels);
        int rows = labels.Length;
        byte[] expected = Reference(corpus);
        const int window = 8;

        // Write one row at a time so every row but the last `window` is quantized on eviction from the F32 ring.
        using var cache = new QuantizedKvCache(numLayers: 1, numKvHeads: 1, headDim: Stride, maxSeqLen: rows,
            KvCacheDType.Q8_0, KvCacheDType.Q8_0, windowSize: window);
        fixed (float* src = corpus)
        {
            for (int r = 0; r < rows; r++)
            {
                var k = new TensorRef(1, Stride, DType.Float32, -1, (nint)(src + r * Stride));
                cache.Update(k, k, [r], 0);
            }
        }
        Assert.Equal(rows - window, cache.QuantizedLength);

        var stored = new ReadOnlySpan<byte>((void*)cache.GetQuantizedKeysPtr(0), (rows - window) * 34);
        for (int r = 0; r < rows - window; r++)
            Assert.True(stored.Slice(r * 34, 34).SequenceEqual(expected.AsSpan(r * 34, 34)), $"evicted row {r} '{labels[r]}' differs from the scalar reference");
    }

    [Fact]
    public void TieCorpus_IsSensitive_ToTheWrongRoundingAndReciprocal()
    {
        // The corpus must catch the two plausible wrong contracts (#1340): round-half-away-from-zero, and the
        // 127/amax reciprocal with d stored as amax/127. Otherwise the identity above proves nothing.
        float[] corpus = ActivationQuantizerCorpus.BuildCorpus(out _);
        byte[] expected = Reference(corpus);
        int blocks = corpus.Length / 32;
        int awayDiffers = 0, recipDiffers = 0;
        for (int b = 0; b < blocks; b++)
        {
            float amax = 0f;
            for (int i = 0; i < 32; i++) amax = MathF.Max(amax, MathF.Abs(corpus[b * 32 + i]));
            float d = amax / 127f;
            float id = d == 0f ? 0f : 1f / d;
            float idRecip = amax == 0f ? 0f : 127f / amax;
            bool away = false, recip = false;
            for (int i = 0; i < 32; i++)
            {
                float x = corpus[b * 32 + i];
                int qAway = Math.Clamp((int)MathF.Round(x * id, MidpointRounding.AwayFromZero), -127, 127);
                int qRecip = Math.Clamp((int)MathF.Round(x * idRecip), -127, 127);
                sbyte stored = (sbyte)expected[b * 34 + 2 + i];
                if (qAway != stored) away = true;
                if (qRecip != stored) recip = true;
            }
            if (away) awayDiffers++;
            if (recip) recipDiffers++;
        }
        Assert.True(awayDiffers > blocks / 10, $"round-half-away mutant differs in only {awayDiffers}/{blocks} blocks");
        Assert.True(recipDiffers > 0, "127/amax reciprocal mutant never differs: corpus cannot see it");
    }
}
