using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Gguf;

namespace DotLLM.Tests.Integration.Cuda;

/// <summary>
/// Test support for the Olala LoRA tests (#1984): a synthetic adapter over every site of <see cref="OlalaLoraSites"/>, and a merged-weights oracle. The oracle rewrites a GGUF with
/// <c>W' = W + (alpha / rank) A B</c> (F32) at every adapted site, so the CPU Olala forward on the merged file is the reference for "the same adapter" without needing a CPU LoRA path.
/// </summary>
internal static unsafe class OlalaLoraTestSupport
{
    /// <summary>Every site name that exists on <paramref name="layer"/> (router, latent, shared; per-expert names only when <paramref name="expertStride"/> &gt; 0).</summary>
    public static IEnumerable<string> SitesOf(ModelConfig cfg, int layer, int expertStride = 1, bool expertUp = true, bool expertDown = true)
    {
        var o = cfg.Olala!;
        if (o.IsSsmLayer(layer)) { yield return OlalaLoraSites.SsmIn; yield return OlalaLoraSites.SsmInDyn; }
        else
        {
            yield return OlalaLoraSites.AttnQ; yield return OlalaLoraSites.AttnWaK; yield return OlalaLoraSites.AttnWaV;
            yield return OlalaLoraSites.AttnWbK; yield return OlalaLoraSites.AttnWbV; yield return OlalaLoraSites.AttnShiftK;
            yield return OlalaLoraSites.AttnShiftV; yield return OlalaLoraSites.AttnLambda; yield return OlalaLoraSites.AttnGate;
        }
        yield return OlalaLoraSites.AttnOutput; yield return OlalaLoraSites.Router; yield return OlalaLoraSites.LatentDown; yield return OlalaLoraSites.LatentUp;
        yield return OlalaLoraSites.SharedUp; yield return OlalaLoraSites.SharedDown;
        if (expertStride > 0)
            for (int e = 0; e < o.ExpertCount; e += expertStride)
            {
                if (expertUp) yield return OlalaLoraSites.ExpertUpPrefix + e;
                if (expertDown) yield return OlalaLoraSites.ExpertDownPrefix + e;
            }
    }

    /// <summary>Deterministic F32 adapter over the sites selected by <paramref name="include"/> (all sites when null). Factors are uniform in +-<paramref name="mag"/>.</summary>
    public static LoraAdapter Build(ModelConfig cfg, int rank, float alpha, int seed, Func<int, string, bool>? include = null, float mag = 0.25f, int expertStride = 1,
                                    bool expertUp = true, bool expertDown = true, string name = "olala-synthetic")
    {
        var adapter = new LoraAdapter(name, rank, alpha, ["olala"]);
        var rng = new Random(seed);
        for (int layer = 0; layer < cfg.NumLayers; layer++)
            foreach (string site in SitesOf(cfg, layer, expertStride, expertUp, expertDown))
            {
                if (include is not null && !include(layer, site)) continue;
                var (dIn, dOut) = OlalaLoraSites.SiteShape(cfg, layer, site)!.Value;
                nint bH = LoraAdapter.AllocAligned((long)rank * dIn), aH = LoraAdapter.AllocAligned((long)dOut * rank);
                Fill((float*)bH, (long)rank * dIn, rng, mag); Fill((float*)aH, (long)dOut * rank, rng, mag);
                adapter.AddLayerWeights(layer, site, new LoraLayerWeights(aH, bH, dIn, dOut));
            }
        return adapter;
    }

    // F16-exact values: the CUDA path narrows the factors to F16 at staging, and the merged-weights oracle folds the very same numbers, so both sides see identical factors.
    private static void Fill(float* p, long n, Random rng, float mag)
    {
        for (long i = 0; i < n; i++) p[i] = (float)(Half)(float)((rng.NextDouble() * 2 - 1) * mag);
    }

    private static readonly object SyntheticLock = new();
    private static string? s_synthetic;

    /// <summary>The synthetic tiny Olala GGUF (<see cref="SyntheticOlalaGguf"/>), written once per process under the temp directory.</summary>
    public static string SyntheticPath()
    {
        lock (SyntheticLock)
        {
            if (s_synthetic is not null && File.Exists(s_synthetic)) return s_synthetic;
            string path = Path.Combine(Path.GetTempPath(), $"olala-synthetic-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
            File.WriteAllBytes(path, SyntheticOlalaGguf.Build());
            return s_synthetic = path;
        }
    }

    /// <summary>Only the named site (every layer that has it; all experts for an expert prefix pattern ending in <c>*</c>).</summary>
    public static Func<int, string, bool> OnlySite(string pattern)
        => (_, site) => pattern.EndsWith('*') ? site.StartsWith(pattern.AsSpan(0, pattern.Length - 1), StringComparison.Ordinal) : site == pattern;

    /// <summary>GGUF tensor name (and expert index, -1 for none) of an adapter site.</summary>
    public static (string Tensor, int Expert) TensorOf(int layer, string site)
    {
        if (OlalaLoraSites.TryParseExpertSite(site, out int e, out bool up)) return ($"blk.{layer}.{(up ? "ffn_up_exps" : "ffn_down_exps")}.weight", e);
        return ($"blk.{layer}.{site}.weight", -1);
    }

    /// <summary>Writes a GGUF equal to <paramref name="src"/> except that every adapted site holds <c>W + (alpha / rank) A B</c> as F32. Returns the file path (the caller deletes it).</summary>
    public static string WriteMerged(GgufFile src, ModelConfig cfg, ILoraAdapter adapter)
    {
        float scale = adapter.Alpha / adapter.Rank;
        int rank = adapter.Rank;
        var merged = new Dictionary<string, float[]>();
        foreach (var (layer, site, _, w) in adapter.EnumerateWeights()!)
        {
            var (tensor, expert) = TensorOf(layer, site);
            var d = src.TensorsByName[tensor];
            long inDim = d.Shape[0], outDim = d.Shape[1], rows = outDim * (d.Shape.Rank > 2 ? d.Shape[2] : 1);
            if (!merged.TryGetValue(tensor, out var data))
            {
                data = new float[inDim * rows];
                Dequantize.ToFloat32(src.TensorDataPointer(d), inDim * rows, d.QuantizationType, data);
                // Dequantize.ToFloat32 takes the element count of the whole tensor; rows of a stacked bank are contiguous.
                merged[tensor] = data;
            }
            if (w.InputDim != inDim || w.OutputDim != outDim) throw new InvalidOperationException($"{tensor}: adapter shape {w.InputDim}x{w.OutputDim} vs {inDim}x{outDim}");
            long baseOff = Math.Max(expert, 0) * outDim * inDim;
            float* a = (float*)w.AHandle, b = (float*)w.BHandle;
            for (long o = 0; o < outDim; o++)
                for (long i = 0; i < inDim; i++)
                {
                    double acc = 0;
                    for (int r = 0; r < rank; r++) acc += (double)a[o * rank + r] * b[r * inDim + i];
                    data[baseOff + o * inDim + i] += (float)(scale * acc);
                }
        }

        var gw = new GgufWriter();
        foreach (string key in src.Metadata.Keys.OrderBy(k => k, StringComparer.Ordinal))
        {
            if (key == "general.alignment") continue;
            src.Metadata.TryGetValue(key, out var v);
            CopyMeta(gw, key, v);
        }
        foreach (var d in src.TensorsByName.Values)
        {
            var dims = new int[d.Shape.Rank];
            for (int i = 0; i < dims.Length; i++) dims[i] = (int)d.Shape[i];
            if (merged.TryGetValue(d.Name, out var data))
            {
                var bytes = new byte[Pad32(data.Length * sizeof(float))];
                Buffer.BlockCopy(data, 0, bytes, 0, data.Length * sizeof(float));
                gw.AddTensor(d.Name, dims, (uint)QuantizationType.F32, bytes);
            }
            else
            {
                long rows = 1;
                for (int i = 1; i < d.Shape.Rank; i++) rows *= d.Shape[i];
                long n = Dequantize.RowByteSize(d.Shape[0], d.QuantizationType) * rows;
                var bytes = new byte[Pad32(n)];   // 32-byte aligned tensor data, as llama.cpp writes it (GgufWriter does not pad per tensor)
                System.Runtime.InteropServices.Marshal.Copy(src.TensorDataPointer(d), bytes, 0, (int)n);
                gw.AddTensor(d.Name, dims, (uint)(int)d.QuantizationType, bytes);
            }
        }
        string path = Path.Combine(Path.GetTempPath(), $"olala-lora-merged-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, gw.Build());
        return path;
    }

    private static long Pad32(long n) => (n + 31) / 32 * 32;

    private static void CopyMeta(GgufWriter w, string key, GgufMetadataValue v)
    {
        switch (v.Value)
        {
            case string s: w.AddString(key, s); break;
            case uint u: w.AddUInt32(key, u); break;
            case int i: w.AddInt32(key, i); break;
            case ushort us: w.AddUInt16(key, us); break;
            case float f: w.AddFloat32(key, f); break;
            case bool b: w.AddBool(key, b); break;
            case ulong ul: w.AddMetadata(key, GgufValueType.UInt64, bw => bw.Write(ul)); break;
            case long l: w.AddMetadata(key, GgufValueType.Int64, bw => bw.Write(l)); break;
            case double d: w.AddMetadata(key, GgufValueType.Float64, bw => bw.Write(d)); break;
            case byte by: w.AddMetadata(key, GgufValueType.UInt8, bw => bw.Write(by)); break;
            case sbyte sb: w.AddMetadata(key, GgufValueType.Int8, bw => bw.Write(sb)); break;
            case short sh: w.AddMetadata(key, GgufValueType.Int16, bw => bw.Write(sh)); break;
            case string[] sa: w.AddStringArray(key, sa); break;
            case float[] fa: w.AddFloat32Array(key, fa); break;
            case int[] ia: w.AddInt32Array(key, ia); break;
            case bool[] ba: w.AddBoolArray(key, ba); break;
            case ulong[] ua: w.AddUInt64Array(key, ua); break;
            default: break;   // other array element types: not needed by the Olala config (tokenizer data is irrelevant to logits)
        }
    }

    /// <summary>True when two logit buffers are identical bit for bit.</summary>
    public static bool BitIdentical(float[] a, float[] b)
        => a.Length == b.Length && System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(a).SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(b));

    /// <summary>Worst per-row KL(reference || test) and max |dlogit| over <paramref name="rows"/> rows.</summary>
    public static (double Kl, double Abs) Worst(float[] reference, float[] test, int rows, int vocab)
    {
        double kl = 0, ab = 0;
        for (int t = 0; t < rows; t++)
        {
            kl = Math.Max(kl, OlalaOracleData.Kl(reference.AsSpan(t * vocab, vocab), test.AsSpan(t * vocab, vocab)));
            ab = Math.Max(ab, OlalaOracleData.MaxAbs(reference.AsSpan(t * vocab, vocab), test.AsSpan(t * vocab, vocab)));
        }
        return (kl, ab);
    }
}
