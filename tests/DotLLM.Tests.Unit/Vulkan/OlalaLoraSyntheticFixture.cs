using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Gguf;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Fixture of the Vulkan Olala runtime-LoRA suite (#2166). The CPU LoRA fixture (<c>OlalaLoraFixture</c>, hidden 14, all F32) does not pass the Vulkan shape gates (hidden % 4, K % 8, head_dim % 8)
/// nor the Vulkan weight contract (Q8_0 / Q6_K / BF16 weights, F32 router), so the Vulkan suite runs on <see cref="SyntheticOlalaGguf"/> (hidden 64, layers <c>MVMMV</c>, 8 experts / top 3, BF16 weights, F32 router).
/// <para>
/// The oracle is the adapter MERGED into the weights of an identical GGUF: <c>W' = W + (alpha / rank) A B</c> computed in double and stored as F32 (read in place on Vulkan by the TEST-ONLY
/// F32-weight shaders, <c>OlalaVulkanOptions.AllowF32Weights</c>). Storing the merge as BF16 is NOT an oracle on this model: measured on the CPU, a BF16 merge moves the all-sites logits by 1.06 against
/// an adapter effect of 1.5 (<c>OlalaLoraVulkanFixtureCpuTests.CpuHook_EqualsCpuF32Merge_AndTheBf16MergeFloorIsMeasured</c>). The BF16 writer is kept for the alpha-0 byte-identity control.
/// Factors are F16-exact and every scale <c>alpha / rank</c> used is a power of two, so folding the scale into <c>B</c> before the F16 narrowing is exact on the device.
/// </para>
/// </summary>
internal static unsafe class OlalaLoraSyntheticFixture
{
    public static readonly int[] Prompt = [5, 17, 3, 42, 8, 71, 20, 9, 33, 64, 12, 50];
    public static readonly int[] Decode = [7, 31, 4];
    public static int Rows => Prompt.Length + Decode.Length;
    public const int Vocab = SyntheticOlalaGguf.Vocab;

    private static readonly object Gate = new();
    private static string? s_base;

    /// <summary>The synthetic GGUF, written once per process.</summary>
    public static string BasePath()
    {
        lock (Gate)
        {
            if (s_base is not null && File.Exists(s_base)) return s_base;
            string p = Path.Combine(Path.GetTempPath(), $"dotllm-vkolala-lora-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
            File.WriteAllBytes(p, SyntheticOlalaGguf.Build());
            return s_base = p;
        }
    }

    public static ModelConfig Config(GgufFile f) => GgufModelConfigExtractor.Extract(f.Metadata);

    /// <summary>Every site of <paramref name="layer"/>: the mixer sites of its kind, the router, latent, shared and every routed expert.</summary>
    public static IEnumerable<string> SitesOf(ModelConfig cfg, int layer)
    {
        var o = cfg.Olala!;
        if (o.IsSsmLayer(layer)) { yield return OlalaLoraSites.SsmIn; yield return OlalaLoraSites.SsmInDyn; }
        else
            foreach (string s in new[] { OlalaLoraSites.AttnQ, OlalaLoraSites.AttnWaK, OlalaLoraSites.AttnWaV, OlalaLoraSites.AttnWbK, OlalaLoraSites.AttnWbV,
                                         OlalaLoraSites.AttnShiftK, OlalaLoraSites.AttnShiftV, OlalaLoraSites.AttnLambda, OlalaLoraSites.AttnGate })
                yield return s;
        yield return OlalaLoraSites.AttnOutput; yield return OlalaLoraSites.Router; yield return OlalaLoraSites.LatentDown; yield return OlalaLoraSites.LatentUp;
        yield return OlalaLoraSites.SharedUp; yield return OlalaLoraSites.SharedDown;
        for (int e = 0; e < o.ExpertCount; e++) { yield return OlalaLoraSites.ExpertUpPrefix + e; yield return OlalaLoraSites.ExpertDownPrefix + e; }
    }

    /// <summary>
    /// The site groups the per-site test runs alone (each spans every layer that has it). <c>ffn_up_exps.even</c> / <c>ffn_down_exps.even</c> adapt only the even experts, so unadapted
    /// experts are routed in the same forward (the up rows of an unadapted expert must still get their ReLU^2, the down rows must stay untouched).
    /// </summary>
    public static readonly string[] Groups =
    [
        "ssm_in", "ssm_in_dyn", "attn_output", "attn_q", "attn_wa_k", "attn_wa_v", "attn_wb_k", "attn_wb_v", "attn_shift_k", "attn_shift_v", "attn_lambda", "attn_gate",
        "ffn_gate_inp", "ffn_latent_down", "ffn_latent_up", "ffn_up_shexp", "ffn_down_shexp", "ffn_up_exps.*", "ffn_down_exps.*", "ffn_up_exps.even", "ffn_down_exps.even",
    ];

    /// <summary>Site filter of a group name (see <see cref="Groups"/>; <c>*</c> = every site).</summary>
    public static Func<int, string, bool> Group(string g) => g switch
    {
        "*" => (_, _) => true,
        "ffn_up_exps.even" => (_, s) => OlalaLoraSites.TryParseExpertSite(s, out int e, out bool up) && up && e % 2 == 0,
        "ffn_down_exps.even" => (_, s) => OlalaLoraSites.TryParseExpertSite(s, out int e, out bool up) && !up && e % 2 == 0,
        _ when g.EndsWith('*') => (_, s) => s.StartsWith(g[..^1], StringComparison.Ordinal),
        _ => (_, s) => s == g,
    };

    /// <summary>A deterministic adapter over the selected sites. Factors are uniform in +-<paramref name="mag"/>, rounded to F16-exact values.</summary>
    /// <param name="perSite">Per-site rank (at most <paramref name="rank"/>) and scale (#2207); powers of two keep the scale fold into <c>B</c> exact in F16. Null: every site at the adapter rank and <c>alpha / rank</c>.</param>
    public static LoraAdapter Build(ModelConfig cfg, Func<int, string, bool> include, int rank = 4, float alpha = 8f, int seed = 11, float mag = 0.25f, string name = "vk-olala",
                                    Func<int, string, (int Rank, float Scale)>? perSite = null)
    {
        var ad = new LoraAdapter(name, rank, alpha, ["olala"]);
        for (int layer = 0; layer < cfg.NumLayers; layer++)
            foreach (string site in SitesOf(cfg, layer))
            {
                if (!include(layer, site)) continue;
                var (dIn, dOut) = OlalaLoraSites.SiteShape(cfg, layer, site)!.Value;
                var rng = new Random(unchecked(seed * 1000003 + layer * 7919 + StableHash(site)) & 0x7FFFFFFF);   // deterministic across processes (no HashCode / string.GetHashCode)
                var (sr, ss) = perSite?.Invoke(layer, site) ?? (rank, float.NaN);
                if (sr > rank) throw new ArgumentException($"site rank {sr} exceeds the adapter rank {rank}");
                nint b = LoraAdapter.AllocAligned((long)sr * dIn), a = LoraAdapter.AllocAligned((long)dOut * sr);
                for (long i = 0; i < (long)sr * dIn; i++) ((float*)b)[i] = (float)(Half)(float)((rng.NextDouble() * 2 - 1) * mag);
                for (long i = 0; i < (long)dOut * sr; i++) ((float*)a)[i] = (float)(Half)(float)((rng.NextDouble() * 2 - 1) * mag);
                ad.AddLayerWeights(layer, site, perSite is null ? new LoraLayerWeights(a, b, dIn, dOut) : new LoraLayerWeights(a, b, dIn, dOut, SiteRank: sr, SiteScale: ss));
            }
        return ad;
    }

    /// <summary>
    /// A deterministic per-site rank in {1, 2, 3, 5, 8} (so stage 1 sees ranks below, off and at its tile of 8) and scale in {0.5, the adapter default, 2, 0.25}, all powers of two so the fold into <c>B</c> is
    /// exact in F16; <paramref name="zero"/> forces scale 0 on the sites it selects. Build with <c>rank: 8, alpha: 8</c> (default scale 1).
    /// </summary>
    public static Func<int, string, (int Rank, float Scale)> MixedRankAndScale(Func<int, string, bool>? zero = null)
        => (l, proj) =>
        {
            uint h = (uint)StableHash(proj + "#" + l);
            int[] ranks = [1, 2, 3, 5, 8]; float[] scales = [0.5f, float.NaN, 2f, 0.25f];
            return (ranks[h % 5], zero is not null && zero(l, proj) ? 0f : scales[(h / 5) % 4]);
        };

    private static int StableHash(string s)
    {
        uint h = 2166136261u;
        foreach (char c in s) h = (h ^ c) * 16777619u;
        return (int)(h & 0x7FFFFFFF);
    }

    /// <summary>GGUF tensor of an adapter site and the expert index (-1 for a dense site).</summary>
    public static (string Tensor, int Expert) TensorOf(int layer, string site)
        => layer == LoraAdapter.ModelLayerIndex ? (site == LoraAdapter.LmHeadSite ? "output.weight" : "token_embd.weight", -1)   // #2333: the model sites
        : OlalaLoraSites.TryParseExpertSite(site, out int e, out bool up)
            ? ($"blk.{layer}.{(up ? "ffn_up_exps" : "ffn_down_exps")}.weight", e)
            : ($"blk.{layer}.{site}.weight", -1);

    /// <summary>RNE F32 -> BF16 bits.</summary>
    public static ushort Bf16(float f)
    {
        uint u = BitConverter.SingleToUInt32Bits(f);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (ushort)((u >> 16) | 0x40u);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return (ushort)(u >> 16);
    }

    /// <summary>
    /// Writes a GGUF equal to <paramref name="src"/> except that every adapted site holds <c>W + (alpha / rank) A B</c>: in the tensor's own type (<paramref name="asF32"/> false: BF16 for the BF16
    /// tensors, the router stays F32), or as F32 everywhere (<paramref name="asF32"/> true: a CPU-only measurement of the BF16 merge floor). The caller deletes the file.
    /// </summary>
    public static string WriteMerged(GgufFile src, ILoraAdapter adapter, bool asF32 = false, bool embeddingAsBf16 = false)
    {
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
                merged[tensor] = data;
            }
            double scale = adapter.ScaleFor(in w);   // this site's own rank and scale (#2207)
            int rank = adapter.RankFor(in w);
            if (layer == LoraAdapter.ModelLayerIndex && site == LoraAdapter.EmbedTokensSite)
            {
                // PEFT embedding: A [hidden, rank] (out x rank), B [rank, vocab]; token t's row gains scale * A B[:, t]. The table is [vocab rows][hidden] (shape [hidden, vocab]).
                if (w.InputDim != outDim || w.OutputDim != inDim) throw new InvalidOperationException($"{tensor}: embedding adapter {w.InputDim}x{w.OutputDim} vs table {outDim}x{inDim}");
                float* ea = (float*)w.AHandle, eb = (float*)w.BHandle;
                for (long tok = 0; tok < outDim; tok++)
                    for (long h = 0; h < inDim; h++)
                    {
                        double acc = 0;
                        for (int r = 0; r < rank; r++) acc += (double)ea[h * rank + r] * eb[r * outDim + tok];
                        data[tok * inDim + h] = (float)(data[tok * inDim + h] + scale * acc);
                    }
                if (w.HasMagnitude)
                {
                    // peft DoraEmbeddingVariant (#2333 phase 2): row' = g (.) (W + s dW), g[h] = m[h] / ||(W + s dW)[:, h]|| over the vocab axis; g is stored F16 on the device (the oracle rounds it alike).
                    float* mag = (float*)w.MagnitudeHandle;
                    for (long h = 0; h < inDim; h++)
                    {
                        double n = 0; for (long tok = 0; tok < outDim; tok++) n += (double)data[tok * inDim + h] * data[tok * inDim + h];
                        float g = (float)(Half)(float)(mag[h] / Math.Sqrt(n));
                        for (long tok = 0; tok < outDim; tok++) data[tok * inDim + h] *= g;
                    }
                }
                continue;
            }
            if (w.InputDim != inDim || w.OutputDim != outDim) throw new InvalidOperationException($"{tensor}: adapter {w.InputDim}x{w.OutputDim} vs {inDim}x{outDim}");
            long baseOff = Math.Max(expert, 0) * outDim * inDim;
            float* a = (float*)w.AHandle, b = (float*)w.BHandle;
            for (long o = 0; o < outDim; o++)
                for (long i = 0; i < inDim; i++)
                {
                    double acc = 0;
                    for (int r = 0; r < rank; r++) acc += (double)a[o * rank + r] * b[r * inDim + i];
                    data[baseOff + o * inDim + i] = (float)(data[baseOff + o * inDim + i] + scale * acc);
                }
            if (w.HasMagnitude)
            {
                // peft DoraLinearLayer: row o scaled by g[o] = m[o] / ||(W + s dW)[o, :]||.
                float* mag = (float*)w.MagnitudeHandle;
                for (long o = 0; o < outDim; o++)
                {
                    double n = 0; for (long i = 0; i < inDim; i++) n += (double)data[baseOff + o * inDim + i] * data[baseOff + o * inDim + i];
                    float g = (float)(Half)(float)(mag[o] / Math.Sqrt(n));
                    for (long i = 0; i < inDim; i++) data[baseOff + o * inDim + i] *= g;
                }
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
            byte[] bytes;
            uint type;
            if (merged.TryGetValue(d.Name, out var data))
            {
                if ((asF32 && !(embeddingAsBf16 && d.Name == "token_embd.weight")) || d.QuantizationType == QuantizationType.F32)
                {
                    bytes = new byte[Pad32(data.Length * 4L)];
                    Buffer.BlockCopy(data, 0, bytes, 0, data.Length * 4);
                    type = (uint)QuantizationType.F32;
                }
                else if (d.QuantizationType == QuantizationType.BF16)
                {
                    bytes = new byte[Pad32(data.Length * 2L)];
                    for (int i = 0; i < data.Length; i++) BitConverter.TryWriteBytes(bytes.AsSpan(i * 2, 2), Bf16(data[i]));
                    type = (uint)QuantizationType.BF16;
                }
                else throw new NotSupportedException($"{d.Name}: the merged oracle writes BF16 or F32, the fixture tensor is {d.QuantizationType}.");
            }
            else
            {
                long rows = 1;
                for (int i = 1; i < d.Shape.Rank; i++) rows *= d.Shape[i];
                long n = Dequantize.RowByteSize(d.Shape[0], d.QuantizationType) * rows;
                bytes = new byte[Pad32(n)];
                System.Runtime.InteropServices.Marshal.Copy(src.TensorDataPointer(d), bytes, 0, (int)n);
                type = (uint)(int)d.QuantizationType;
            }
            gw.AddTensor(d.Name, dims, type, bytes);
        }
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-vkolala-merged-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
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
            case string[] sa: w.AddStringArray(key, sa); break;
            case float[] fa: w.AddFloat32Array(key, fa); break;
            case int[] ia: w.AddInt32Array(key, ia); break;
            case bool[] ba: w.AddBoolArray(key, ba); break;
            case ulong[] ua: w.AddUInt64Array(key, ua); break;
            case ulong ul: w.AddMetadata(key, GgufValueType.UInt64, bw => bw.Write(ul)); break;
            default: throw new NotSupportedException($"metadata {key}: {v.Value?.GetType().Name}");
        }
    }

    public static void TryDelete(string path) { try { File.Delete(path); } catch (IOException) { } catch (UnauthorizedAccessException) { } }

    /// <summary>Max |a - b| (infinity if any is non-finite).</summary>
    public static float MaxAbs(float[] a, float[] b)
    {
        if (a.Length != b.Length) throw new ArgumentException("length mismatch");
        float m = 0;
        for (int i = 0; i < a.Length; i++)
        {
            float d = MathF.Abs(a[i] - b[i]);
            if (!float.IsFinite(d)) return float.PositiveInfinity;
            m = MathF.Max(m, d);
        }
        return m;
    }

    /// <summary>Worst per-row KL(p || q) of two logit tables.</summary>
    public static double WorstKl(float[] p, float[] q, int vocab)
    {
        double worst = 0;
        for (int r = 0; r < p.Length / vocab; r++)
        {
            var a = p.AsSpan(r * vocab, vocab); var b = q.AsSpan(r * vocab, vocab);
            double ma = double.NegativeInfinity, mb = double.NegativeInfinity;
            for (int i = 0; i < vocab; i++) { ma = Math.Max(ma, a[i]); mb = Math.Max(mb, b[i]); }
            double za = 0, zb = 0;
            for (int i = 0; i < vocab; i++) { za += Math.Exp(a[i] - ma); zb += Math.Exp(b[i] - mb); }
            double kl = 0;
            for (int i = 0; i < vocab; i++)
            {
                double lp = a[i] - ma - Math.Log(za), lq = b[i] - mb - Math.Log(zb);
                kl += Math.Exp(lp) * (lp - lq);
            }
            worst = Math.Max(worst, kl);
        }
        return worst;
    }
}
