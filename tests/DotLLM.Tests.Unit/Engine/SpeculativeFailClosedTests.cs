using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using Xunit;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// Issue #2315: a verify forward reads one logit row per forwarded token. A host that returns fewer rows than it forwarded
/// (the dense CUDA host before it learned to widen; NemotronH, whose LM head is last-row only) must fail closed:
/// <see cref="NotSupportedException"/> after the caches are put back, never an out-of-bounds read of the tensor.
/// The fake advances its KV cache and counts restores so a skipped rollback can be seen; the widening fake returns every row
/// only after <see cref="IModel.TrySetAllRowLogitsLimit"/>, so a decoder that does not opt in is seen too.
/// Backend-neutral: runs on CI, no GPU.
/// </summary>
public sealed class SpeculativeFailClosedTests
{
    private const int V = 8, Argmax = 3, K = 3;
    private const int Position = 6;   // prompt [1,2,3,4,1,2] + generated [3]: the tail (1,2,3) recurs, drafting [4,1,2]
    private static readonly int[] Prompt = [1, 2, 3, 4, 1, 2, 3];

    private enum Mode
    {
        /// <summary>Declares int.MaxValue rows, returns one: the case only the returned tensor can reveal.</summary>
        LiesAboutRows,
        /// <summary>Declares one row and keeps it however it is asked.</summary>
        CannotWiden,
        /// <summary>Declares one row until asked; returns every row once TrySetAllRowLogitsLimit has raised the limit.</summary>
        WidensOnRequest,
    }

    private sealed unsafe class Fake(Mode mode, bool recurrent = false) : IModel
    {
        private int _limit = mode == Mode.LiesAboutRows ? int.MaxValue : 1;
        public int ForwardCalls, Restores, Checkpoints, TryLimitCalls;
        public bool? LastHint;

        public ModelConfig Config => new()
        {
            VocabSize = V, NumLayers = 1, NumAttentionHeads = 1, NumKvHeads = 1, HiddenSize = 4,
            IntermediateSize = 16, HeadDim = 4, MaxSequenceLength = 64, Architecture = DotLLM.Core.Configuration.Architecture.Llama,
        };

        public long ComputeMemoryBytes => 0;
        public int MaxAllRowLogitsLength => _limit;
        public bool SupportsRecurrentStateCheckpoint => recurrent;
        public object? CheckpointRecurrentState() { Checkpoints++; return recurrent ? new object() : null; }
        public void RestoreRecurrentState(object? checkpoint) => Restores++;

        public bool TrySetAllRowLogitsLimit(int maxSeqLen)
        {
            TryLimitCalls++;
            if (mode == Mode.WidensOnRequest) _limit = Math.Max(_limit, maxSeqLen);
            return _limit >= maxSeqLen;
        }

        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => Forward(t, p, d, null);

        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv)
        {
            ForwardCalls++;
            kv?.Update(Tensor(t.Length), Tensor(t.Length), p, 0);   // the forward advances the cache, as a real one does
            bool all = mode == Mode.WidensOnRequest && t.Length <= _limit;
            int rows = all ? t.Length : 1;
            var logits = UnmanagedTensor.Allocate(new TensorShape(rows, V), DType.Float32, -1);
            new Span<byte>((void*)logits.DataPointer, rows * V * sizeof(float)).Clear();   // the buffer is exactly its shape: an over-read leaves it
            for (int r = 0; r < rows; r++) ((float*)logits.DataPointer)[r * V + Argmax] = 10f;
            return logits;
        }

        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, ILoraAdapter? adapter, IMtpState? mtp, bool lastTokenLogitsOnly)
        {
            LastHint = lastTokenLogitsOnly;
            return Forward(t, p, d, kv);
        }

        private static UnmanagedTensor Tensor(int rows)
        {
            var t = UnmanagedTensor.Allocate(new TensorShape(rows, 4), DType.Float32, -1);
            new Span<byte>((void*)t.DataPointer, (int)(rows * 4 * sizeof(float))).Clear();
            return t;
        }

        public void Dispose() { }
    }

    private static (SimpleKvCache Kv, PromptLookupDrafter Drafter) Setup(Fake model)
    {
        var kv = new SimpleKvCache(1, 1, 4, 64);
        // Position tokens already forwarded.
        int[] pos = Enumerable.Range(0, Position).ToArray();
        UnmanagedTensor Z() => UnmanagedTensor.Allocate(new TensorShape(Position, 4), DType.Float32, -1);
        using (var a = Z()) using (var b = Z()) kv.Update(a, b, pos, 0);
        Assert.Equal(Position, kv.CurrentLength);
        var drafter = new PromptLookupDrafter(new PromptLookupOptions(DraftTokens: 4, MaxNgram: 3, MinNgram: 1), Prompt.AsSpan(0, 6), Prompt.AsSpan(6), 64);
        return (kv, drafter);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LookupAndVerify_OnAHostThatReturnsOneRowItDeclaredMore_FailsClosedAndRestoresTheCaches(bool recurrent)
    {
        var model = new Fake(Mode.LiesAboutRows, recurrent);
        var (kv, drafter) = Setup(model);
        using (kv) using (drafter)
        {
            var decoder = new SpeculativeDecoder(greedy: true);
            var ex = Assert.Throws<NotSupportedException>(() =>
                decoder.LookupAndVerify(model, kv, drafter, Prompt[^1], null, Position, V, K, new int[K + 1]));

            Assert.Contains("row", ex.Message);
            Assert.Equal(1, model.ForwardCalls);          // the control: the forward really ran and advanced the cache
            Assert.Equal(Position, kv.CurrentLength);     // ... and the refusal put it back
            Assert.Equal(recurrent ? 1 : 0, model.Restores);
            Assert.Equal(recurrent ? 1 : 0, model.ForwardCalls - 1 + model.Restores);   // restored, never replayed: no second forward
        }
    }

    [Fact]
    public void LookupAndVerify_OnAHostThatCannotWiden_RefusesBeforeTheForward()
    {
        var model = new Fake(Mode.CannotWiden);
        var (kv, drafter) = Setup(model);
        using (kv) using (drafter)
        {
            var decoder = new SpeculativeDecoder(greedy: true);
            Assert.Throws<NotSupportedException>(() =>
                decoder.LookupAndVerify(model, kv, drafter, Prompt[^1], null, Position, V, K, new int[K + 1]));

            Assert.True(model.TryLimitCalls > 0, "the decoder did not ask the host to widen");
            Assert.Equal(0, model.ForwardCalls);
            Assert.Equal(Position, kv.CurrentLength);
        }
    }

    [Fact]
    public void LookupAndVerify_AsksTheHostToWidenAndForwardsWithoutTheLastRowHint()
    {
        var model = new Fake(Mode.WidensOnRequest);
        var (kv, drafter) = Setup(model);
        using (kv) using (drafter)
        {
            var decoder = new SpeculativeDecoder(greedy: true);
            var buf = new int[K + 1];
            var r = decoder.LookupAndVerify(model, kv, drafter, Prompt[^1], null, Position, V, K, buf);

            Assert.True(model.TryLimitCalls > 0);
            Assert.False(model.LastHint);                       // lastTokenLogitsOnly: false reached the host
            Assert.Equal(1, model.ForwardCalls);
            Assert.Equal(K, r.DraftedCount);
            Assert.Equal(1, r.AcceptedCount);                   // draft 4 != argmax 3: rejected at row 0, which only a real row 0 can say
            Assert.Equal(Argmax, buf[0]);
            Assert.Equal(Position + 1, kv.CurrentLength);       // rolled back to the accepted prefix
        }
    }
}
