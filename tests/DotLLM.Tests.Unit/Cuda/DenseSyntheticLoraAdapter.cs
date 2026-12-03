using DotLLM.Core.Lora;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>A deterministic adapter over q/k/v/o and dense gate/up/down of every layer of the small dense GPU parity fixtures (#2143).</summary>
internal static class DenseSyntheticLoraAdapter
{
    public static unsafe LoraAdapter Build(string name, int seed, int layers, int hidden, int qOut, int kvOut, int inter, int rank = 2, float alpha = 8f, float amp = 0.2f)
    {
        var rng = new Random(seed);
        var adapter = new LoraAdapter(name, rank, alpha, ["q_proj"]);
        for (int l = 0; l < layers; l++)
        {
            foreach (var (proj, i, o) in new[]
            {
                ("q_proj", hidden, qOut), ("k_proj", hidden, kvOut), ("v_proj", hidden, kvOut), ("o_proj", qOut, hidden),
                ("gate_proj", hidden, inter), ("up_proj", hidden, inter), ("down_proj", inter, hidden),
            })
            {
                nint b = LoraAdapter.AllocAligned((long)i * rank), a = LoraAdapter.AllocAligned((long)rank * o);
                var bs = new Span<float>((void*)b, i * rank); var asp = new Span<float>((void*)a, rank * o);
                for (int k = 0; k < bs.Length; k++) bs[k] = (float)((rng.NextDouble() * 2 - 1) * amp);
                for (int k = 0; k < asp.Length; k++) asp[k] = (float)((rng.NextDouble() * 2 - 1) * amp);
                adapter.AddLayerWeights(l, proj, new LoraLayerWeights(a, b, i, o));
            }
        }
        return adapter;
    }

    public static float MaxAbsDiff(float[] x, float[] y)
    {
        float m = 0f;
        for (int i = 0; i < x.Length; i++) m = MathF.Max(m, MathF.Abs(x[i] - y[i]));
        return m;
    }
}
