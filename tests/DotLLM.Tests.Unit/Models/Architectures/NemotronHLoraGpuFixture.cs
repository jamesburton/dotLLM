using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using Xunit;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// The Nemotron-H / Nemotron-H MoE fixture of the GPU runtime-LoRA suites (#2143: <c>VulkanNemotronHLoraTests</c>, <c>CudaNemotronHLoraTests</c>), validated on the CPU by
/// <see cref="NemotronHLoraGpuFixtureTests"/> so a runner round trip tests the hooks, not the fixture.
/// <list type="bullet">
/// <item>Eight layers, two of each kind (a wrong-layer bug cannot hide as a skip): Mamba2 (with per-tensor <c>ssm_in</c> / <c>ssm_out</c> scales 0.5 / 2, so a delta on the
/// wrong side of the scale is visible), attention, dense FFN, and two MoE layers (one LatentMoE). Every non-expert projection is F32, so an adapter merges into it exactly.</item>
/// <item>Routed-expert banks are Q8_0 (the Vulkan host has no F32 expert kernel) built on a <b>grid</b>: per 32-block an anchor <c>|k| = 127</c> at the block's first column and
/// <c>|k| &lt;= 50</c> elsewhere, all times <c>2^-e</c>, so the Q8_0 block scale is exactly <c>2^-e</c>. A <see cref="GridAdapter"/> delta is an integer multiple of the same
/// step of at most <c>Rank * GridGain</c> = 15 steps and never touches an anchor column, so the merged bank re-quantizes with zero rounding (<see cref="MergeInto"/> checks it
/// on every run and throws otherwise). The same-backend merged oracle therefore exists for expert sites too.</item>
/// <item>Routing is data dependent (no selection bias pins the top-k) and every expert is selected by some token in both MoE layers; the router gaps of the base run and
/// of every cross-check adapter exceed <see cref="MinRouterGap"/> on the CPU.</item>
/// </list>
/// The GPU models return one logit row per prompt token (<see cref="Run"/> asserts it): reading <c>Prompt.Length</c> rows from a one-row tensor was the 1e33 "base
/// floor" of the first Vulkan run.
/// </summary>
internal sealed unsafe class NemotronHLoraGpuFixture : IDisposable
{
    public const int Vocab = 16, Hidden = 64, Heads = 4, KvHeads = 2, HeadDim = 8, FfnInter = 96, Experts = 4, TopK = 2, MoeInter = 64, SharedInter = 48, Latent = 32;
    public const int DConv = 4, DInner = 64, DState = 8, NGroup = 2, NHead = 8;
    public const int InProj = 2 * DInner + 2 * NGroup * DState + NHead, QOut = Heads * HeadDim, KvOut = KvHeads * HeadDim;
    public const int Rank = 5;
    public const float Alpha = 7f, InScale = 0.5f, OutScale = 2f;
    public const int GridGain = 3;
    /// <summary>Exponent of the Q8_0 grid step <c>2^-e</c> of every expert bank.</summary>
    public const int BankExp = 8;
    /// <summary>Smallest allowed gap (sigmoid probability + selection bias) between the last selected and the first unselected expert of any token.</summary>
    /// <remarks>
    /// The cross-backend drift of a router probability is ~1e-4 (hidden-state drift of ~1e-3 from activation rounding, times the sigmoid slope &lt;= 0.25), so 0.005 is a
    /// 20x margin; the GPU suites also assert the GPU selections equal the CPU's before comparing, so a flip fails loudly. A seed scan (1..150) found no fixture with a
    /// 0.01 margin over all fifteen cross-check adapters (their effects reach 3-5 logits): seed 112 has 0.0098.
    /// </remarks>
    public const float MinRouterGap = 0.005f;
    /// <summary>A site whose own adapter moves the logits by less than this cannot be tested by an oracle (a dead site would pass any comparison).</summary>
    public const float MinEffect = 0.02f;
    /// <summary>Fixture seed (chosen by a CPU scan for router margins and expert coverage; asserted by <see cref="NemotronHLoraGpuFixtureTests"/>).</summary>
    public const int DefaultSeed = 112;

    public static readonly HybridLayerKind[] Kinds =
    [
        HybridLayerKind.Ssm, HybridLayerKind.Attention, HybridLayerKind.Ffn, HybridLayerKind.Ffn,
        HybridLayerKind.Ssm, HybridLayerKind.Attention, HybridLayerKind.Ffn, HybridLayerKind.Ffn,
    ];
    public static bool IsMoe(int l) => l == 3 || l == 7;
    public static bool HasLatent(int l) => l == 3;
    public static readonly int[] MoeLayers = [3, 7];
    public static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4];

    private readonly List<nint> _allocs = [];
    /// <summary>F32 weights of every non-expert site, by (layer, PEFT site name).</summary>
    public readonly Dictionary<(int Layer, string Name), nint> Mats = new();
    /// <summary>Q8_0 expert banks by (layer, "up_proj" / "down_proj"): pointer, bytes per expert, rows (output dim) and K (input dim) per expert.</summary>
    public readonly Dictionary<(int Layer, string Kind), (nint Ptr, long PerExpert, int Rows, int K)> Banks = new();
    public ModelConfig Config { get; }
    public NemotronHLayerWeights[] Layers { get; }
    public float[] OutNorm { get; }
    public nint Embed { get; }
    public nint Output { get; }
    public int Seed { get; }
    /// <summary>
    /// CPU-only instrument: the expert banks hold the SAME grid values as F32 (no Q8_0 storage), so the CPU expert GEMMs do not quantize their activations and a
    /// hook-vs-merged comparison isolates the merge itself. The GPU suites always use Q8_0 banks.
    /// </summary>
    public bool F32Banks { get; }
    private QuantizationType BankType => F32Banks ? QuantizationType.F32 : QuantizationType.Q8_0;

    /// <summary>How the Mamba2 <c>in_proj</c> / <c>out_proj</c> are stored and scaled.</summary>
    public enum SsmStorage
    {
        /// <summary>F32 with per-tensor scales 0.5 / 2 (CPU, CUDA). The Vulkan loader refuses it: only its NVFP4 matmul applies X.scale (#1038).</summary>
        F32Scaled,
        /// <summary>F32 with scale 1 (the Vulkan F32 arm).</summary>
        F32Unscaled,
        /// <summary>NVFP4 with scales 0.5 / 2 (the Vulkan scaled arm; real Nemotron-H checkpoints carry X.scale only on NVFP4 tensors).</summary>
        Nvfp4Scaled,
        /// <summary>CPU twin of <see cref="Nvfp4Scaled"/>: the same dequantized values stored F32 with the same scales (no activation rounding on the CPU).</summary>
        Nvfp4AsF32Scaled,
    }

    /// <summary>The SSM projection storage of this fixture.</summary>
    public SsmStorage Ssm { get; }

    /// <summary>The fixture whose CPU run is the F32-activation reference of this one on a GPU F32 arm (F32 banks; NVFP4 SSM projections as their F32 values).</summary>
    public SsmStorage CpuTwinSsm => Ssm == SsmStorage.Nvfp4Scaled ? SsmStorage.Nvfp4AsF32Scaled : Ssm;

    private readonly Dictionary<(int Layer, string Proj), (nint Ptr, QuantizationType Qt, float Scale, int In, int Out)> _ssmProj = new();
    private readonly Dictionary<int, float[]> _norms = new();

    /// <summary>
    /// Default seed per SSM storage, each chosen by a CPU scan (seeds 1..200) for expert coverage and router gaps &gt;= <see cref="MinRouterGap"/> on the fixture AND its
    /// F32-activation twin, for the base and every cross-check adapter: F32Scaled 112 (worst gap 0.0076), Nvfp4Scaled / its twin 27 (0.0080), F32Unscaled 62 (0.0093).
    /// The storage changes the model, so one seed does not serve all three.
    /// </summary>
    public static int DefaultSeedFor(SsmStorage ssm) => ssm switch
    {
        SsmStorage.Nvfp4Scaled or SsmStorage.Nvfp4AsF32Scaled => 27,
        SsmStorage.F32Unscaled => 62,
        _ => DefaultSeed,
    };

    public NemotronHLoraGpuFixture(int? seed = null, bool f32Banks = false, SsmStorage ssm = SsmStorage.F32Scaled)
    {
        Seed = seed ?? DefaultSeedFor(ssm);
        F32Banks = f32Banks;
        Ssm = ssm;
        Config = new ModelConfig
        {
            Architecture = Architecture.NemotronHMoe, VocabSize = Vocab, HiddenSize = Hidden, IntermediateSize = FfnInter, NumLayers = Kinds.Length,
            NumAttentionHeads = Heads, NumKvHeads = KvHeads, HeadDim = HeadDim, MaxSequenceLength = 32, AttentionType = AttentionType.GQA,
            PositionEncodingType = PositionEncodingType.None, ActivationFunction = ActivationFunction.ReluSquared, NormType = NormType.RMSNorm, NormEpsilon = 1e-5f,
            TiedEmbeddings = false,
            HybridLayout = new HybridLayerLayout
            {
                LayerKind = Kinds,
                HeadCountKv = Kinds.Select(k => k == HybridLayerKind.Attention ? KvHeads : 0).ToArray(),
                FeedForwardLength = Kinds.Select((k, l) => k == HybridLayerKind.Ffn ? (IsMoe(l) ? MoeInter : FfnInter) : 0).ToArray(),
            },
            SsmConfig = new MambaSsmConfig(DConv: DConv, DInner: DInner, DState: DState, NGroup: NGroup, NHead: NHead), ChatTemplate = null,
        };
        Embed = Native(Rnd("embed", -1, Vocab * Hidden, 0.5f, 0f));
        Output = Native(Rnd("output", -1, Vocab * Hidden, 0.4f, 0f));
        OutNorm = Rnd("outnorm", -1, Hidden, 0.05f, 1f);
        Layers = new NemotronHLayerWeights[Kinds.Length];
        for (int l = 0; l < Kinds.Length; l++)
        {
            float[] norm = Rnd("norm", l, Hidden, 0.05f, 1f);
            switch (Kinds[l])
            {
                case HybridLayerKind.Ssm:
                    _norms[l] = norm;
                    SsmProjection(l, "in_proj", Hidden, InProj, 0.2f, InScale, 5);
                    SsmProjection(l, "out_proj", DInner, Hidden, 0.05f, OutScale, 7);
                    Layers[l] = BuildSsmLayer(l);
                    break;
                case HybridLayerKind.Attention:
                    Layers[l] = new NemotronHLayerWeights
                    {
                        AttnNormWeight = norm,
                        Attention = new NemotronHAttentionWeights
                        {
                            // q / k large enough that attention is far from uniform: a q_proj / k_proj delta must move the mix of values.
                            QWeight = Mat(l, "q_proj", QOut * Hidden, 0.35f), QQuantType = QuantizationType.F32, QInputDim = Hidden, QOutputDim = QOut,
                            KWeight = Mat(l, "k_proj", KvOut * Hidden, 0.35f), KQuantType = QuantizationType.F32, KInputDim = Hidden, KOutputDim = KvOut,
                            VWeight = Mat(l, "v_proj", KvOut * Hidden, 0.12f), VQuantType = QuantizationType.F32, VInputDim = Hidden, VOutputDim = KvOut,
                            OWeight = Mat(l, "o_proj", Hidden * QOut, 0.12f), OQuantType = QuantizationType.F32, OInputDim = QOut, OOutputDim = Hidden,
                            NumKvHeads = KvHeads,
                        },
                    };
                    break;
                case HybridLayerKind.Ffn when !IsMoe(l):
                    Layers[l] = new NemotronHLayerWeights
                    {
                        AttnNormWeight = norm,
                        Ffn = new NemotronHFfnWeights
                        {
                            UpWeight = Mat(l, "up_proj", FfnInter * Hidden, 0.12f), UpQuantType = QuantizationType.F32, UpInputDim = Hidden, UpOutputDim = FfnInter,
                            DownWeight = Mat(l, "down_proj", Hidden * FfnInter, 0.1f), DownQuantType = QuantizationType.F32, DownInputDim = FfnInter, DownOutputDim = Hidden,
                            IntermediateSize = FfnInter,
                        },
                    };
                    break;
                default:
                    {
                        int ed = HasLatent(l) ? Latent : Hidden;
                        var up = GridBank(l, "up_proj", MoeInter, ed);
                        var down = GridBank(l, "down_proj", ed, MoeInter);
                        Layers[l] = new NemotronHLayerWeights
                        {
                            AttnNormWeight = norm,
                            Moe = new NemotronHMoeWeights
                            {
                                GateInpWeight = Mat(l, "mlp.gate", Experts * Hidden, 0.6f), GateInpQuantType = QuantizationType.F32,
                                // A mild bias (it must matter, it must not pin the top-k): the selection stays data dependent, every expert is used.
                                SelectionBias = Rnd("selbias", l, Experts, 0.1f, 0f),
                                UpExpsWeight = up.Ptr, UpExpsQuantType = BankType, UpPerExpertBytes = up.PerExpert,
                                DownExpsWeight = down.Ptr, DownExpsQuantType = BankType, DownPerExpertBytes = down.PerExpert,
                                UpShexpWeight = Mat(l, "mlp.shared_expert.up_proj", SharedInter * Hidden, 0.12f), UpShexpQuantType = QuantizationType.F32,
                                DownShexpWeight = Mat(l, "mlp.shared_expert.down_proj", Hidden * SharedInter, 0.12f), DownShexpQuantType = QuantizationType.F32,
                                NumExperts = Experts, NumExpertsPerTok = TopK, MoeIntermediateSize = MoeInter, SharedIntermediateSize = SharedInter, NormalizeWeights = true, WeightsScale = 2.5f,
                                LatentSize = HasLatent(l) ? Latent : 0,
                                LatentDownWeight = HasLatent(l) ? Mat(l, "mlp.latent_down", Latent * Hidden, 0.15f) : 0, LatentDownQuantType = QuantizationType.F32,
                                LatentUpWeight = HasLatent(l) ? Mat(l, "mlp.latent_up", Hidden * Latent, 0.15f) : 0, LatentUpQuantType = QuantizationType.F32,
                            },
                        };
                        break;
                    }
            }
        }
    }

    public void Dispose() { foreach (nint p in _allocs) NativeMemory.AlignedFree((void*)p); _allocs.Clear(); }

    // ───────────────────────────── construction ─────────────────────────────

    /// <summary>
    /// One Mamba2 projection in this fixture's <see cref="Ssm"/> storage. The NVFP4 form is the F32 matrix rounded to the nearest E2M1 code times a fixed
    /// sub-block scale <c>2^-dExp</c> (exact in UE4M3), so its dequantized values are known exactly and the <see cref="SsmStorage.Nvfp4AsF32Scaled"/> twin holds them.
    /// </summary>
    private void SsmProjection(int l, string proj, int inDim, int outDim, float amp, float scale, int dExp)
    {
        bool scaled = Ssm != SsmStorage.F32Unscaled;
        float s = scaled ? scale : 1f;
        if (Ssm is SsmStorage.F32Scaled or SsmStorage.F32Unscaled)
        {
            _ssmProj[(l, proj)] = (Mat(l, proj, inDim * outDim, amp), QuantizationType.F32, s, inDim, outDim);
            return;
        }
        byte[] q = Nvfp4Nearest(Rnd(proj, l, inDim * outDim, amp, 0f), dExp);
        var deq = new float[inDim * outDim];
        fixed (byte* p = q) Dequantize.ToFloat32((nint)p, deq.Length, QuantizationType.NVFP4, deq);
        if (Ssm == SsmStorage.Nvfp4AsF32Scaled)
        {
            nint f = Native(deq);
            Mats[(l, proj)] = f;
            _ssmProj[(l, proj)] = (f, QuantizationType.F32, s, inDim, outDim);
            return;
        }
        nint b = (nint)NativeMemory.AlignedAlloc((nuint)q.Length, 64);
        _allocs.Add(b);
        q.CopyTo(new Span<byte>((void*)b, q.Length));
        _ssmProj[(l, proj)] = (b, QuantizationType.NVFP4, s, inDim, outDim);
    }

    /// <summary>NVFP4 blocks (4 UE4M3 sub-block scales + 32 nibble bytes per 64) of <paramref name="w"/>: every sub-block scale is <c>2^-dExp</c>, each element the nearest code.</summary>
    private static byte[] Nvfp4Nearest(float[] w, int dExp)
    {
        byte sb = (byte)((8 - dExp) << 3);   // UE4M3 (exp 8 - dExp, mantissa 0) halved by the format = 2^-dExp
        var table = new float[16];
        var probe = new byte[36];
        var y = new float[64];
        for (int c = 0; c < 16; c++)
        {
            for (int k = 0; k < 4; k++) probe[k] = sb;
            for (int k = 4; k < 36; k++) probe[k] = (byte)(c | (c << 4));
            fixed (byte* p = probe) Dequantize.ToFloat32((nint)p, 64, QuantizationType.NVFP4, y);
            table[c] = y[0];
        }
        if (table.Max() <= 0 || table.Min() >= 0) throw new InvalidOperationException($"NVFP4 probe failed (scale byte 0x{sb:X2})");
        var q = new byte[w.Length / 64 * 36];
        for (int blk = 0; blk < w.Length / 64; blk++)
        {
            for (int k = 0; k < 4; k++) q[blk * 36 + k] = sb;
            for (int s = 0; s < 4; s++)
                for (int j = 0; j < 16; j++)
                {
                    float v = w[blk * 64 + 16 * s + j];
                    int best = 0;
                    for (int c = 1; c < 16; c++) if (MathF.Abs(table[c] - v) < MathF.Abs(table[best] - v)) best = c;
                    int at = blk * 36 + 4 + 8 * s + (j & 7);
                    q[at] |= (byte)(j < 8 ? best : best << 4);
                }
        }
        return q;
    }

    private NemotronHLayerWeights BuildSsmLayer(int l)
    {
        var a = new float[NHead];
        for (int i = 0; i < a.Length; i++) a[i] = -(0.05f + 0.1f * (float)new Random((int)StableSeed(Seed, "a", l * 10 + i)).NextDouble());
        var pin = _ssmProj[(l, "in_proj")];
        var pout = _ssmProj[(l, "out_proj")];
        return new NemotronHLayerWeights
        {
            AttnNormWeight = _norms[l],
            Ssm = new NemotronHSsmWeights
            {
                InWeight = pin.Ptr, InQuantType = pin.Qt, InInputDim = pin.In, InOutputDim = pin.Out, InScale = pin.Scale,
                Conv1dWeight = Rnd("conv", l, DConv * (DInner + 2 * NGroup * DState), 0.3f, 0f), Conv1dBias = Rnd("convb", l, DInner + 2 * NGroup * DState, 0.1f, 0f),
                A = a, D = Rnd("d", l, NHead, 0.1f, 0f), DtBias = Rnd("dtb", l, NHead, 0.1f, 0f), NormWeight = Rnd("ssmnorm", l, DInner, 0.05f, 1f),
                OutWeight = pout.Ptr, OutQuantType = pout.Qt, OutInputDim = pout.In, OutOutputDim = pout.Out, OutScale = pout.Scale,
            },
        };
    }

    /// <summary>FNV-1a over the name, the seed and a salt: nothing depends on <c>HashCode</c>.</summary>
    public static uint StableSeed(int seed, string name, int salt = 0)
    {
        uint h = 2166136261u;
        foreach (char c in name) h = (h ^ c) * 16777619u;
        h = (h ^ (uint)seed) * 16777619u;
        h = (h ^ (uint)salt) * 16777619u;
        return h & 0x7FFFFFFF;
    }

    private float[] Rnd(string name, int layer, int n, float amp, float off)
    {
        var rng = new Random((int)StableSeed(Seed, name, layer));
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = off + ((float)rng.NextDouble() * 2f - 1f) * amp;
        return a;
    }

    private nint Native(float[] data)
    {
        nint p = (nint)NativeMemory.AlignedAlloc((nuint)(data.Length * sizeof(float)), 64);
        _allocs.Add(p);
        data.CopyTo(new Span<float>((void*)p, data.Length));
        return p;
    }

    private nint Mat(int layer, string name, int count, float amp)
    {
        nint p = Native(Rnd(name, layer, count, amp, 0f));
        Mats[(layer, name)] = p;
        return p;
    }

    private static float Step => MathF.ScaleB(1f, -BankExp);

    /// <summary>A Q8_0 bank <c>[Experts, rows, k]</c> on the grid (anchor <c>+-127</c> at each block's first column, <c>|k| &lt;= 50</c> elsewhere), checked to round-trip exactly.</summary>
    private (nint Ptr, long PerExpert) GridBank(int layer, string kind, int rows, int k)
    {
        long per = F32Banks ? (long)rows * k * sizeof(float) : (long)rows * (k / 32) * 34;
        nint p = (nint)NativeMemory.AlignedAlloc((nuint)(per * Experts), 64);
        _allocs.Add(p);
        for (int e = 0; e < Experts; e++)
        {
            var rng = new Random((int)StableSeed(Seed, "bank_" + kind + e, layer));
            var w = new float[rows * k];
            for (int j = 0; j < w.Length; j++)
                w[j] = (j % k) % 32 == 0 ? (rng.Next(2) == 0 ? -127 : 127) * Step : rng.Next(-50, 51) * Step;
            StoreBank(w, (byte*)p + e * per, per, $"layer {layer} {kind} expert {e}");
        }
        Banks[(layer, kind)] = (p, per, rows, k);
        return (p, per);
    }

    private void StoreBank(float[] w, byte* dst, long bytes, string what)
    {
        if (F32Banks) w.CopyTo(new Span<float>(dst, w.Length));
        else StoreExactQ8(w, dst, bytes, what);
    }

    private void LoadBank(byte* src, float[] w)
    {
        if (F32Banks) new ReadOnlySpan<float>(src, w.Length).CopyTo(w);
        else Dequantize.ToFloat32((nint)src, w.Length, QuantizationType.Q8_0, w);
    }

    /// <summary>Quantizes <paramref name="w"/> to Q8_0 at <paramref name="dst"/> and throws unless it dequantizes back bit-exactly (the grid oracle would be noisy).</summary>
    private static void StoreExactQ8(float[] w, byte* dst, long bytes, string what)
    {
        byte[] q = Quantize.FromFloat32(w, w.Length, QuantizationType.Q8_0);
        if (q.Length != bytes) throw new InvalidOperationException($"{what}: Q8_0 size {q.Length} != {bytes}");
        var back = new float[w.Length];
        fixed (byte* s = q) Dequantize.ToFloat32((nint)s, w.Length, QuantizationType.Q8_0, back);
        for (int i = 0; i < w.Length; i++)
            if (back[i] != w[i]) throw new InvalidOperationException($"{what}[{i}] = {w[i]:G9} does not round-trip Q8_0 ({back[i]:G9}): the grid oracle would be noisy");
        q.CopyTo(new Span<byte>(dst, (int)bytes));
    }

    // ───────────────────────────── sites and adapters ─────────────────────────────

    public static IEnumerable<(string Proj, int In, int Out)> SitesOf(int l)
    {
        switch (Kinds[l])
        {
            case HybridLayerKind.Ssm: yield return ("in_proj", Hidden, InProj); yield return ("out_proj", DInner, Hidden); break;
            case HybridLayerKind.Attention:
                yield return ("q_proj", Hidden, QOut); yield return ("k_proj", Hidden, KvOut); yield return ("v_proj", Hidden, KvOut); yield return ("o_proj", QOut, Hidden); break;
            case HybridLayerKind.Ffn when !IsMoe(l): yield return ("up_proj", Hidden, FfnInter); yield return ("down_proj", FfnInter, Hidden); break;
            default:
                int ed = HasLatent(l) ? Latent : Hidden;
                yield return (NemotronHLora.Router, Hidden, Experts);
                for (int e = 0; e < Experts; e++) { yield return ($"mlp.experts.{e}.up_proj", ed, MoeInter); yield return ($"mlp.experts.{e}.down_proj", MoeInter, ed); }
                yield return (NemotronHLora.SharedUp, Hidden, SharedInter); yield return (NemotronHLora.SharedDown, SharedInter, Hidden);
                if (HasLatent(l)) { yield return (NemotronHLora.LatentDown, Hidden, Latent); yield return (NemotronHLora.LatentUp, Latent, Hidden); }
                break;
        }
    }

    public static IEnumerable<(int Layer, string Proj)> AllSites() { for (int l = 0; l < Kinds.Length; l++) foreach (var s in SitesOf(l)) yield return (l, s.Proj); }
    public static IEnumerable<(int Layer, string Proj)> NonExpertSites() => AllSites().Where(s => !IsExpertSite(s.Proj));
    public static IEnumerable<(int Layer, string Proj)> ExpertSites() => AllSites().Where(s => IsExpertSite(s.Proj));
    public static bool IsExpertSite(string proj) => NemotronHLora.TryParseExpertSite(proj, out _, out _);
    public static (int In, int Out) Dims(int l, string p) { foreach (var s in SitesOf(l)) if (s.Proj == p) return (s.In, s.Out); throw new ArgumentException($"{l} {p}"); }

    /// <summary>
    /// Random F32 factors (any site). Merges exactly only into the F32 sites; expert sites with these factors are for effect, mutant and cross-check tests.
    /// </summary>
    public static LoraAdapter RandomAdapter(string name, IEnumerable<(int Layer, string Proj)> sites, float alpha = Alpha, int seed = 11, float amp = 0.2f)
    {
        var ad = new LoraAdapter(name, Rank, alpha, ["fixture"]);
        foreach (var (l, proj) in sites)
        {
            var (i, o) = Dims(l, proj);
            var rng = new Random((int)StableSeed(seed, proj, l));
            nint b = LoraAdapter.AllocAligned((long)Rank * i), a = LoraAdapter.AllocAligned((long)o * Rank);
            for (long k = 0; k < (long)Rank * i; k++) ((float*)b)[k] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            for (long k = 0; k < (long)o * Rank; k++) ((float*)a)[k] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            ad.AddLayerWeights(l, proj, new LoraLayerWeights(a, b, i, o));
        }
        return ad;
    }

    /// <summary>
    /// A grid adapter for routed-expert sites: <c>alpha = Rank * 2^scaleExp</c> (so the runtime scale <c>2^scaleExp</c> is exercised and exact), A entries
    /// <c>+-{1..GridGain} * 2^-(pa + scaleExp)</c>, B entries <c>{-1, 0, 1} * 2^-pb</c> with zero anchor columns, <c>pa + pb = BankExp</c>: every merged element moves by an
    /// integer number of grid steps (at most <c>Rank * GridGain</c>), the factors are exact in F16 / BF16, and the merged bank stays on the grid.
    /// </summary>
    public static LoraAdapter GridAdapter(string name, IEnumerable<(int Layer, string Proj)> sites, int scaleExp = 0, int seed = 13)
    {
        var ad = new LoraAdapter(name, Rank, Rank * MathF.ScaleB(1f, scaleExp), ["fixture-grid"]);
        int pb = BankExp / 2, pa = BankExp - pb;
        float av = MathF.ScaleB(1f, -(pa + scaleExp)), bv = MathF.ScaleB(1f, -pb);
        foreach (var (l, proj) in sites)
        {
            if (!IsExpertSite(proj)) throw new ArgumentException($"grid adapters are for expert sites; '{proj}' is F32 and merges exactly with random factors.");
            var (i, o) = Dims(l, proj);
            var rng = new Random((int)StableSeed(seed, proj, l));
            nint b = LoraAdapter.AllocAligned((long)Rank * i), a = LoraAdapter.AllocAligned((long)o * Rank);
            for (int r = 0; r < Rank; r++)
                for (int c = 0; c < i; c++)
                    ((float*)b)[(long)r * i + c] = c % 32 == 0 ? 0f : (rng.Next(3) - 1) * bv;
            for (long k = 0; k < (long)o * Rank; k++)
                ((float*)a)[k] = (rng.Next(2) == 0 ? -1 : 1) * rng.Next(1, GridGain + 1) * av;
            ad.AddLayerWeights(l, proj, new LoraLayerWeights(a, b, i, o));
        }
        return ad;
    }

    /// <summary>
    /// Merges <paramref name="ad"/> into this fixture's weights (no hook code involved): F32 sites in F32 (ssm in / out divide the delta by the per-tensor scale the model
    /// multiplies the base product by), expert sites into the Q8_0 bank, which must re-quantize with zero rounding (throws otherwise: a random adapter on an expert site
    /// cannot be merged exactly and is a test bug).
    /// </summary>
    public void MergeInto(ILoraAdapter ad)
    {
        double s = ad.Alpha / (double)ad.Rank;
        foreach (var (l, proj, _, w) in ad.EnumerateWeights()!)
        {
            float* A = (float*)w.AHandle, B = (float*)w.BHandle;
            double Delta(int o, int i)
            {
                double d = 0;
                for (int r = 0; r < ad.Rank; r++) d += (double)A[o * ad.Rank + r] * B[r * w.InputDim + i];
                return s * d;
            }

            if (NemotronHLora.TryParseExpertSite(proj, out int e, out string kind))
            {
                var bank = Banks[(l, kind)];
                byte* q = (byte*)bank.Ptr + e * bank.PerExpert;
                var cur = new float[bank.Rows * bank.K];
                LoadBank(q, cur);
                for (int o = 0; o < bank.Rows; o++)
                    for (int i = 0; i < bank.K; i++)
                    {
                        double m = cur[o * bank.K + i] + Delta(o, i);
                        float f = (float)m;
                        if (f != m) throw new InvalidOperationException($"{proj} layer {l}: merged [{o},{i}] = {m:R} is not exact in F32 (not a grid adapter?)");
                        cur[o * bank.K + i] = f;
                    }
                StoreBank(cur, q, bank.PerExpert, $"merged layer {l} {proj}");
                continue;
            }

            if (proj is "in_proj" or "out_proj" && Ssm is SsmStorage.Nvfp4Scaled or SsmStorage.Nvfp4AsF32Scaled)
            {
                // A scaled NVFP4 projection cannot hold W + dW / scale: the merged model stores the effective matrix scale * deq(W) + dW in F32 with scale 1
                // (accepted by every loader). The CPU twin takes the same path, so the CPU validates this merge.
                var sp = _ssmProj[(l, proj)];
                var deq = new float[sp.In * sp.Out];
                if (sp.Qt == QuantizationType.F32) new ReadOnlySpan<float>((void*)sp.Ptr, deq.Length).CopyTo(deq);
                else Dequantize.ToFloat32(sp.Ptr, deq.Length, sp.Qt, deq);
                for (int o = 0; o < sp.Out; o++)
                    for (int i = 0; i < sp.In; i++)
                        deq[o * sp.In + i] = (float)(sp.Scale * (double)deq[o * sp.In + i] + Delta(o, i));
                nint f = Native(deq);
                Mats[(l, proj)] = f;
                _ssmProj[(l, proj)] = (f, QuantizationType.F32, 1f, sp.In, sp.Out);
                Layers[l] = BuildSsmLayer(l);
                continue;
            }
            float div = proj is "in_proj" or "out_proj" ? _ssmProj[(l, proj)].Scale : 1f;
            float* W = (float*)Mats[(l, proj)];
            for (int o = 0; o < w.OutputDim; o++)
                for (int i = 0; i < w.InputDim; i++)
                    W[(long)o * w.InputDim + i] += (float)(Delta(o, i) / div);
        }
    }

    // ───────────────────────────── running ─────────────────────────────

    /// <summary>All-row logits of the prompt (the model is reset first). Asserts one row per prompt token: a backend that returns the last row only must have been widened.</summary>
    public static float[] Run(IModel m, ILoraAdapter? ad)
    {
        m.ResetSequenceState();
        using var r = m.Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null, ad);
        Assert.True(r.Shape.Rank == 2 && r.Shape[0] == Prompt.Length && r.Shape[1] == Vocab,
            $"FIXTURE BROKEN, not a LoRA result: {m.GetType().Name} returned logits of shape [{string.Join(", ", Enumerable.Range(0, r.Shape.Rank).Select(i => r.Shape[i]))}] for {Prompt.Length} tokens; "
            + "the test needs one row per token (TrySetAllRowLogitsLimit on Vulkan).");
        return new ReadOnlySpan<float>((void*)r.DataPointer, checked((int)r.ElementCount)).ToArray();
    }

    /// <summary>Max |a - b|; both must be finite (a non-finite value fails with the index and the side).</summary>
    public static float MaxDiff(float[] a, float[] b, string what = "")
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++)
        {
            if (!float.IsFinite(a[i]) || !float.IsFinite(b[i])) Assert.Fail($"{what}: non-finite logit at {i} ({a[i]} vs {b[i]})");
            m = Math.Max(m, Math.Abs(a[i] - b[i]));
        }
        return m;
    }

    /// <summary>Element-wise <c>a - b</c> (an adapter's effect).</summary>
    public static float[] Sub(float[] a, float[] b) { var d = new float[a.Length]; for (int i = 0; i < a.Length; i++) d[i] = a[i] - b[i]; return d; }

    /// <summary>
    /// Base-sanity precondition of every GPU suite: the base logits are finite and of order one (max |logit| in (0.05, 30)). A failure means the FIXTURE or the
    /// readback is broken, not a hook.
    /// </summary>
    public static void AssertBaseSane(float[] logits, string backend)
    {
        float max = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            Assert.True(float.IsFinite(logits[i]), $"FIXTURE BROKEN, not a LoRA result: {backend} base logit {i} is {logits[i]}");
            max = Math.Max(max, Math.Abs(logits[i]));
        }
        Assert.True(max > 0.05f && max < 30f, $"FIXTURE BROKEN, not a LoRA result: {backend} base logits have max |x| = {max:G4}, expected order one");
    }

    /// <summary>The routing of one CPU run: per MoE layer the selected experts <c>[tokens * TopK]</c>, and the smallest selection gap seen.</summary>
    public sealed record Routing(Dictionary<int, int[]> Selected, float MinGap)
    {
        /// <summary>Experts never selected in <paramref name="layer"/>.</summary>
        public IEnumerable<int> Unused(int layer) => Enumerable.Range(0, Experts).Where(e => !Selected[layer].Contains(e));
    }

    /// <summary>Runs <paramref name="cpu"/> on the prompt with the routing tap and returns its selections and smallest router gap.</summary>
    public static Routing CpuRouting(NemotronHTransformerModel cpu, ILoraAdapter? ad)
    {
        var sel = MoeLayers.ToDictionary(l => l, _ => new int[Prompt.Length * TopK]);
        float minGap = float.PositiveInfinity;
        cpu.RoutingTap = (layer, token, probs, bias, selected) =>
        {
            Span<float> sc = stackalloc float[probs.Length];
            for (int e = 0; e < probs.Length; e++) sc[e] = probs[e] + bias[e];
            sc.Sort();
            minGap = MathF.Min(minGap, sc[^TopK] - sc[^(TopK + 1)]);
            selected.CopyTo(sel[layer].AsSpan(token * TopK, TopK));
        };
        try { Run(cpu, ad); }
        finally { cpu.RoutingTap = null; }
        return new Routing(sel, minGap);
    }

    /// <summary>The CPU model of this fixture (shares the fixture's weight memory; dispose before the fixture).</summary>
    public NemotronHTransformerModel BuildCpu()
        => NemotronHTransformerModel.BuildFromPrebuiltWeights(Config, Layers, OutNorm, Embed, QuantizationType.F32, Output, QuantizationType.F32, Vocab, Hidden);

    /// <summary>The adapters the GPU suites cross-check against the CPU: one per site group (random factors; grid factors on expert sites).</summary>
    public static IEnumerable<string> CrossCheckGroups() =>
        ["in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", NemotronHLora.Router,
         "experts:up_proj", "experts:down_proj", NemotronHLora.SharedUp, NemotronHLora.SharedDown, NemotronHLora.LatentDown, NemotronHLora.LatentUp];

    /// <summary>The sites of a <see cref="CrossCheckGroups"/> entry.</summary>
    public static IEnumerable<(int Layer, string Proj)> Group(string g) => AllSites().Where(s => g.StartsWith("experts:", StringComparison.Ordinal)
        ? IsExpertSite(s.Proj) && s.Proj.EndsWith(g["experts:".Length..], StringComparison.Ordinal) : s.Proj == g);

    /// <summary>The adapter of a cross-check group: grid factors for the expert groups (so it merges too), random factors otherwise.</summary>
    public static LoraAdapter GroupAdapter(string g) => g.StartsWith("experts:", StringComparison.Ordinal) ? GridAdapter(g, Group(g)) : RandomAdapter(g, Group(g));
}
