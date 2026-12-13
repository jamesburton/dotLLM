using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Cpu;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using Fx = DotLLM.Tests.Unit.Models.Architectures.DenseMoeLoraFixture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Measures, on the CPU, how close the MoE top-k selection of a <see cref="DenseMoeLoraFixture"/> run is to a near-tie: the gap between the last selected and the first unselected router logit, over every
/// (layer, token) of the run. Two hosts whose logits differ by a base drift of ~1e-3 (CPU F32 vs CUDA F16 activations) resolve a gap below the drift differently, which flips an expert and moves the logits
/// by far more than any LoRA error; a fixture whose gaps all exceed a margin well above the drift cannot trigger that.
/// </summary>
internal static class DenseMoeMargin
{
    /// <summary>Tracks the smallest gap between the K-th and (K+1)-th largest router logit of every token it sees.</summary>
    public sealed class GapSink : MoeRoutingProbe.ILogitsSink
    {
        /// <summary>Smallest gap seen (+inf before any call).</summary>
        public float MinGap = float.PositiveInfinity;
        /// <summary>Number of (layer, token) selections measured.</summary>
        public int Count;

        /// <inheritdoc/>
        public void Record(int layer, int token, int topK, ReadOnlySpan<float> logits)
        {
            Span<float> sorted = stackalloc float[logits.Length];
            logits.CopyTo(sorted);
            sorted.Sort();   // ascending: the K-th largest is sorted[^topK], the (K+1)-th is sorted[^(topK + 1)]
            MinGap = MathF.Min(MinGap, sorted[^topK] - sorted[^(topK + 1)]);
            Count++;
        }
    }

    private static readonly int[] Tok = [3, 1, 4, 2, 6, 9], Pos = [0, 1, 2, 3, 4, 5];

    /// <summary>Runs the fixture on the CPU host (prefill, plus one KV decode step when <paramref name="decode"/>) and returns the smallest selection gap.</summary>
    public static (float MinGap, int Count) Measure(Fx fx, ILoraAdapter? adapter, bool decode, string scratch)
        => MeasureWithSelections(fx, adapter, decode, scratch, out _);

    private sealed class Sel : MoeRoutingProbe.ISink
    {
        public readonly List<int[]> Calls = [];
        public void Record(int layer, int seqLen, int topK, ReadOnlySpan<int> experts, ReadOnlySpan<float> weights) => Calls.Add(experts.ToArray());
    }

    /// <summary>The last row of the prefill logits and the selected experts per MoE layer call (token-major; call i of the prefill is layer i), on the CPU host.</summary>
    public static (float[] Logits, List<int[]> Selections) RunPrefill(Fx fx, ILoraAdapter? adapter, string scratch)
    {
        string path = Path.Combine(scratch, $"live-{Guid.NewGuid():N}.safetensors");
        fx.WriteTo(path);
        var sel = new Sel();
        MoeRoutingProbe.Sink = sel;
        try
        {
            using var sf = SafetensorsFile.Open(path);
            using var m = TransformerModel.LoadFromSafetensors(sf, fx.Config);
            using var kv = new SimpleKvCache(Fx.NumLayers, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen);
            using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
            int v = p.Shape[1];
            float[] last;
            unsafe { last = new ReadOnlySpan<float>((float*)p.DataPointer + (long)(p.Shape[0] - 1) * v, v).ToArray(); }
            return (last, sel.Calls);
        }
        finally { MoeRoutingProbe.Sink = null; }
    }

    /// <summary>As <see cref="Measure"/>, also returning the selected experts per MoE layer call (token-major).</summary>
    public static (float MinGap, int Count) MeasureWithSelections(Fx fx, ILoraAdapter? adapter, bool decode, string scratch, out List<int[]> selections)
    {
        var sel = new Sel();
        MoeRoutingProbe.Sink = sel;
        selections = sel.Calls;
        string path = Path.Combine(scratch, $"margin-{Guid.NewGuid():N}.safetensors");
        fx.WriteTo(path);
        var gap = new GapSink();
        MoeRoutingProbe.LogitsSink = gap;
        try
        {
            using var sf = SafetensorsFile.Open(path);
            using var m = TransformerModel.LoadFromSafetensors(sf, fx.Config);
            using var kv = new SimpleKvCache(Fx.NumLayers, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen);
            using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
            if (decode) { using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter); }
            return (gap.MinGap, gap.Count);
        }
        finally { MoeRoutingProbe.LogitsSink = null; MoeRoutingProbe.Sink = null; }
    }
}
