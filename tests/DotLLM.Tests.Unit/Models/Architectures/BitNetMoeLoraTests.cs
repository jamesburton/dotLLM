using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Cpu;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// LoRA on the BitNet I2_S (identity-MoTE) MoE layers of the CPU host (#2143): router delta before the router bias and top-k, routed-expert deltas after the ternary GEMM output
/// (which already carries the per-expert absmean scale), gate / up before relu²·GLU and the per-expert Sub-LN, down on the down output before the router weight — where llama.cpp
/// <c>build_lora_mm_id</c> adds them.
/// <para>
/// Oracle (kernel level): an independent composition of the dense I2_S GEMV (<see cref="MatMul.GemvI2_S"/>, the scale included) with the LoRA delta computed in double precision from the
/// factors, routed by <see cref="MoeSwiGluMlp.Route"/> over the router MERGED with the adapter (<c>W' = W + (alpha / rank) A B</c>, the merged-weights oracle for the one tensor that stays
/// F32). The ternary experts cannot be merged (the loader re-quantises them), so the expert oracle is that reference, not a re-quantised model. The expert selections of the hooked kernel and
/// the reference are asserted identical through <see cref="MoeRoutingProbe"/>. The mutants (wrong expert, skipped site, wrong layer, delta after the activation, router after top-k) are shown
/// to die as substitutions: the mutated reference differs from the hooked output well beyond the parity tolerance.
/// </para>
/// </summary>
[Collection("MoeRoutingProbe")]   // the probe is process-global
public sealed unsafe class BitNetMoeLoraTests : IDisposable
{
    private const float Eps = 1e-5f;
    private const int Hidden = 128, Inter = 256, NumExperts = 5, TopK = 2, SeqLen = 6, Rank = 4, LoraLayer = 2;
    private const float Alpha = 8f;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-bitnet-lora-{Guid.NewGuid():N}");

    public BitNetMoeLoraTests() => Directory.CreateDirectory(_scratch);

    public void Dispose()
    {
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
        foreach (var p in _owned) NativeMemory.Free((void*)p);
    }

    private readonly List<nint> _owned = [];

    private sealed class Capture : MoeRoutingProbe.ISink
    {
        public readonly List<int[]> Calls = [];
        public void Record(int layer, int seqLen, int topK, ReadOnlySpan<int> experts, ReadOnlySpan<float> weights) => Calls.Add(experts.ToArray());
    }

    public enum Mut { None, WrongExpert, SkipAll, DeltaAfterActivation, RouterAfterTopk, SkipDown, SkipRouter }

    private sealed class Layer
    {
        public float[] Gate = null!, GateBias = null!, X = null!;
        public byte* GateBank, UpBank, DownBank;
        public long GateUpRowBytes, DownRowBytes;
        public float[] GateScales = null!, UpScales = null!, DownScales = null!;
        public float[][] SubNorm = null!;
        public byte*[] DenseGate = null!, DenseUp = null!, DenseDown = null!;
    }

    private Layer BuildLayer(int seed)
    {
        var rng = new Random(seed);
        var l = new Layer
        {
            Gate = Vec(rng, NumExperts * Hidden, 0.3f), GateBias = Vec(rng, NumExperts, 0.2f), X = Vec(rng, SeqLen * Hidden, 0.5f),
            GateUpRowBytes = (long)Inter * Hidden / 4, DownRowBytes = (long)Hidden * Inter / 4,
            GateScales = new float[NumExperts], UpScales = new float[NumExperts], DownScales = new float[NumExperts],
            SubNorm = new float[NumExperts][], DenseGate = new byte*[NumExperts], DenseUp = new byte*[NumExperts], DenseDown = new byte*[NumExperts],
        };
        l.GateBank = Alloc(l.GateUpRowBytes * NumExperts); l.UpBank = Alloc(l.GateUpRowBytes * NumExperts); l.DownBank = Alloc(l.DownRowBytes * NumExperts);
        for (int e = 0; e < NumExperts; e++)
        {
            l.GateScales[e] = 0.02f + 0.01f * e; l.UpScales[e] = 0.03f + 0.01f * e; l.DownScales[e] = 0.04f + 0.01f * e;
            l.SubNorm[e] = Vec(rng, Inter, 0.2f); for (int i = 0; i < Inter; i++) l.SubNorm[e][i] += 1f;
            sbyte[] g = Tern(rng, Inter * Hidden), u = Tern(rng, Inter * Hidden), d = Tern(rng, Hidden * Inter);
            Pack(g, l.GateBank + e * l.GateUpRowBytes); Pack(u, l.UpBank + e * l.GateUpRowBytes); Pack(d, l.DownBank + e * l.DownRowBytes);
            l.DenseGate[e] = Dense(g, l.GateScales[e]); l.DenseUp[e] = Dense(u, l.UpScales[e]); l.DenseDown[e] = Dense(d, l.DownScales[e]);
        }
        return l;
    }

    private byte* Alloc(long n) { var p = (byte*)NativeMemory.AllocZeroed((nuint)n); _owned.Add((nint)p); return p; }
    private byte* Dense(sbyte[] t, float scale) { byte* b = Alloc(t.Length / 4 + 4); Pack(t, b); *(float*)(b + t.Length / 4) = scale; return b; }

    private static void Pack(sbyte[] ternary, byte* dest)
    {
        for (int e = 0; e < ternary.Length; e++)
        {
            int block = e / 128, j = e % 128, groupIdx = j / 32, groupPos = j % 32;
            dest[block * 32 + groupPos] |= (byte)((ternary[e] + 1) << (6 - 2 * groupIdx));
        }
    }

    private static sbyte[] Tern(Random rng, int n) { var v = new sbyte[n]; for (int i = 0; i < n; i++) v[i] = (sbyte)(rng.Next(3) - 1); return v; }
    internal static float[] Vec(Random rng, int n, float s) { var v = new float[n]; for (int i = 0; i < n; i++) v[i] = (float)((rng.NextDouble() * 2 - 1) * s); return v; }

    /// <summary>An adapter over (layer, site, in, out) with seeded random factors (stable FNV seed per layer/site, never string.GetHashCode).</summary>
    internal static LoraAdapter MakeAdapter(string name, IEnumerable<(int Layer, string Site, int In, int Out)> sites, float amp, float alpha = Alpha, float routerAmp = 0.9f, bool narrowToF16 = false)
    {
        var ad = new LoraAdapter(name, Rank, alpha, ["fixture"]);
        foreach (var (layer, site, inDim, outDim) in sites)
        {
            uint h = 2166136261u;
            foreach (char c in site) h = (h ^ c) * 16777619u;
            h = (h ^ (uint)layer) * 16777619u;
            var rng = new Random((int)(h & 0x7FFFFFFF));
            float siteAmp = site == "mlp.gate" ? routerAmp : amp;
            nint b = LoraAdapter.AllocAligned((long)Rank * inDim), a = LoraAdapter.AllocAligned((long)outDim * Rank);
            for (long i = 0; i < (long)Rank * inDim; i++) ((float*)b)[i] = Narrow(((float)rng.NextDouble() * 2f - 1f) * siteAmp, narrowToF16);
            for (long i = 0; i < (long)outDim * Rank; i++) ((float*)a)[i] = Narrow(((float)rng.NextDouble() * 2f - 1f) * siteAmp, narrowToF16);
            ad.AddLayerWeights(layer, site, new LoraLayerWeights(a, b, inDim, outDim));
        }
        return ad;
    }

    private static float Narrow(float v, bool f16) => f16 ? (float)(Half)v : v;

    /// <summary>Sparse, out-of-order routed-expert sites (slot != index; experts 1 and 3 carry gate/up/down on different projections) plus the router.</summary>
    private static List<(int, string, int, int)> Sites(int layer, bool router = true, bool experts = true)
    {
        var s = new List<(int, string, int, int)>();
        if (router) s.Add((layer, "mlp.gate", Hidden, NumExperts));
        if (experts)
        {
            s.Add((layer, "mlp.experts.3.gate_proj", Hidden, Inter)); s.Add((layer, "mlp.experts.1.up_proj", Hidden, Inter));
            s.Add((layer, "mlp.experts.4.down_proj", Inter, Hidden)); s.Add((layer, "mlp.experts.0.gate_proj", Hidden, Inter));
            s.Add((layer, "mlp.experts.2.up_proj", Hidden, Inter)); s.Add((layer, "mlp.experts.1.down_proj", Inter, Hidden));
            s.Add((layer, "mlp.experts.3.down_proj", Inter, Hidden));
        }
        return s;
    }

    private (float[] Out, List<int[]> Sel) RunKernel(Layer l, ILoraAdapter? ad, int loraLayer)
    {
        var cap = new Capture();
        MoeRoutingProbe.Sink = cap;
        float[] o = new float[SeqLen * Hidden];
        try
        {
            fixed (float* gp = l.Gate, bp = l.GateBias, xp = l.X, op = o, gs = l.GateScales, us = l.UpScales, ds = l.DownScales)
                MoeSwiGluMlp.ExecuteBitNetMoe(
                    new ReadOnlySpan<float>(xp, SeqLen * Hidden), new ReadOnlySpan<float>(gp, NumExperts * Hidden), new ReadOnlySpan<float>(bp, NumExperts),
                    l.GateBank, l.GateUpRowBytes, new ReadOnlySpan<float>(gs, NumExperts),
                    l.UpBank, l.GateUpRowBytes, new ReadOnlySpan<float>(us, NumExperts),
                    l.DownBank, l.DownRowBytes, new ReadOnlySpan<float>(ds, NumExperts),
                    l.SubNorm, new Span<float>(op, SeqLen * Hidden), NumExperts, TopK, Hidden, Inter, SeqLen,
                    normTopKProb: true, rmsEps: Eps, threadPool: null, useFloatTier: false, loraAdapter: ad, loraLayer: loraLayer);
        }
        finally { MoeRoutingProbe.Sink = null; }
        return (o, cap.Calls);
    }

    /// <summary>The router of the layer MERGED with the adapter: W'[e, i] = W[e, i] + (alpha / rank) sum_r A[e, r] B[r, i].</summary>
    private static float[] MergedRouter(float[] gate, ILoraAdapter? ad, int layer)
    {
        var r = (float[])gate.Clone();
        if (ad?.GetLayerWeights(layer, "mlp.gate") is not { } w) return r;
        float scale = ad.Alpha / ad.Rank;
        float* A = (float*)w.AHandle, B = (float*)w.BHandle;
        for (int e = 0; e < w.OutputDim; e++)
            for (int i = 0; i < w.InputDim; i++)
            {
                double d = 0; for (int k = 0; k < ad.Rank; k++) d += (double)A[e * ad.Rank + k] * B[k * w.InputDim + i];
                r[e * w.InputDim + i] += (float)(scale * d);
            }
        return r;
    }

    private static void AddDelta(ILoraAdapter? ad, int layer, string site, float* x, float* y, int inDim, int outDim)
    {
        if (ad?.GetLayerWeights(layer, site) is not { } w) return;
        float scale = ad.Alpha / ad.Rank;
        float* A = (float*)w.AHandle, B = (float*)w.BHandle;
        var tmp = new double[ad.Rank];
        for (int r = 0; r < ad.Rank; r++) { double s = 0; for (int i = 0; i < inDim; i++) s += (double)B[r * inDim + i] * x[i]; tmp[r] = s; }
        for (int o = 0; o < outDim; o++) { double s = 0; for (int r = 0; r < ad.Rank; r++) s += (double)A[o * ad.Rank + r] * tmp[r]; y[o] += (float)(scale * s); }
    }

    /// <summary>The independent oracle (see the class remarks); <paramref name="mut"/> deliberately breaks one placement.</summary>
    private float[] Reference(Layer l, ILoraAdapter? ad, int layer, Mut mut, out int[] assignExpert)
    {
        int n = SeqLen * TopK;
        assignExpert = new int[n];
        var assignWeight = new float[n];
        float[] gate = mut is Mut.RouterAfterTopk or Mut.SkipRouter ? l.Gate : MergedRouter(l.Gate, ad, layer);
        fixed (float* hp = l.X, gp = gate, bp = l.GateBias)
            MoeSwiGluMlp.Route(new ReadOnlySpan<float>(hp, SeqLen * Hidden), new ReadOnlySpan<float>(gp, NumExperts * Hidden), assignExpert, assignWeight,
                new int[NumExperts + 1], new int[n], new int[n], new int[n], NumExperts, TopK, Hidden, SeqLen, normTopKProb: true, new ReadOnlySpan<float>(bp, NumExperts));

        var output = new float[SeqLen * Hidden];
        var g = new float[Inter]; var u = new float[Inter]; var inter = new float[Inter]; var d = new float[Hidden];
        fixed (float* hp = l.X, gPtr = g, uPtr = u, iPtr = inter, dPtr = d)
            for (int t = 0; t < SeqLen; t++)
                for (int slot = 0; slot < TopK; slot++)
                {
                    int a = t * TopK + slot, e = assignExpert[a];
                    int de = mut == Mut.WrongExpert ? (e + 1) % NumExperts : e;   // WrongExpert: expert e takes the factors of expert e+1
                    float* x = hp + t * Hidden;
                    MatMul.GemvI2_S(l.DenseGate[e], x, gPtr, Inter, Hidden, threadPool: null);
                    MatMul.GemvI2_S(l.DenseUp[e], x, uPtr, Inter, Hidden, threadPool: null);
                    bool skip = mut == Mut.SkipAll;
                    if (!skip && mut != Mut.DeltaAfterActivation)
                    {
                        AddDelta(ad, layer, $"mlp.experts.{de}.gate_proj", x, gPtr, Hidden, Inter);
                        AddDelta(ad, layer, $"mlp.experts.{de}.up_proj", x, uPtr, Hidden, Inter);
                    }
                    FusedOps.ReLU2GLU(new ReadOnlySpan<float>(gPtr, Inter), new ReadOnlySpan<float>(uPtr, Inter), new Span<float>(iPtr, Inter));
                    if (!skip && mut == Mut.DeltaAfterActivation)   // mutant: the gate / up delta lands on the activation output instead of the projection outputs
                    {
                        AddDelta(ad, layer, $"mlp.experts.{de}.gate_proj", x, iPtr, Hidden, Inter);
                        AddDelta(ad, layer, $"mlp.experts.{de}.up_proj", x, iPtr, Hidden, Inter);
                    }
                    RmsNorm.Execute(new ReadOnlySpan<float>(iPtr, Inter), l.SubNorm[e], Eps, new Span<float>(iPtr, Inter));
                    MatMul.GemvI2_S(l.DenseDown[e], iPtr, dPtr, Hidden, Inter, threadPool: null);
                    if (!skip && mut != Mut.SkipDown) AddDelta(ad, layer, $"mlp.experts.{de}.down_proj", iPtr, dPtr, Inter, Hidden);
                    for (int j = 0; j < Hidden; j++) output[t * Hidden + j] += assignWeight[a] * dPtr[j];
                }
        return output;
    }

    private static float MaxDev(float[] a, float[] b, float[] scaleRef)
    {
        float worst = 0;
        for (int i = 0; i < a.Length; i++) worst = MathF.Max(worst, MathF.Abs(a[i] - b[i]) / (1e-3f + 1e-3f * MathF.Abs(scaleRef[i])));
        return worst;   // > 1 means outside the 1e-3 + 1e-3|x| tolerance of the base I2_S scaffold test
    }

    private static int SelectionDiffs(int[] referenceAssign, List<int[]> hooked)
    {
        Assert.Single(hooked);
        int diffs = 0;
        for (int t = 0; t < SeqLen; t++)
            if (!referenceAssign.AsSpan(t * TopK, TopK).ToArray().Order().SequenceEqual(hooked[0].AsSpan(t * TopK, TopK).ToArray().Order())) diffs++;
        return diffs;
    }

    /// <summary>Router + sparse out-of-order experts, hook == merged-router + double-precision delta reference, identical routing, and the adapter visibly moves both the routing and the output.</summary>
    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void Kernel_MatchesTheReference_WithIdenticalRouting(bool router, bool experts)
    {
        var l = BuildLayer(2026);
        using var ad = MakeAdapter("bn", Sites(LoraLayer, router, experts), amp: 0.35f);
        var baseRun = RunKernel(l, null, -1);
        var hooked = RunKernel(l, ad, LoraLayer);
        float[] expected = Reference(l, ad, LoraLayer, Mut.None, out int[] refAssign);

        Assert.Equal(0, SelectionDiffs(refAssign, hooked.Sel));
        Assert.True(MaxDev(expected, hooked.Out, expected) <= 1f, $"hook vs reference deviation {MaxDev(expected, hooked.Out, expected):F2}x tolerance");
        float effect = 0; for (int i = 0; i < expected.Length; i++) effect = MathF.Max(effect, MathF.Abs(expected[i] - baseRun.Out[i]));
        Assert.True(effect > 0.05f, $"the adapter barely moves the output ({effect:E2}): parity would be vacuous");
        if (router)
        {
            // the router adapter must flip selections vs the base, otherwise 'applied after top-k' could pass
            Assert.True(SelectionDiffs(refAssign, baseRun.Sel) >= 1, "the router adapter does not change any selection: the router placement is untested");
        }
    }

    /// <summary>The mutants die as substitutions: each wrong placement gives an output well outside the tolerance of the hooked kernel (so a hook with that bug would fail the parity above).</summary>
    [Theory]
    [InlineData(Mut.WrongExpert)]
    [InlineData(Mut.SkipAll)]
    [InlineData(Mut.DeltaAfterActivation)]
    [InlineData(Mut.RouterAfterTopk)]
    [InlineData(Mut.SkipDown)]
    [InlineData(Mut.SkipRouter)]
    public void Mutants_AreFarFromTheHookedKernel(Mut mut)
    {
        var l = BuildLayer(2026);
        using var ad = MakeAdapter("bn", Sites(LoraLayer), amp: 0.5f);
        var hooked = RunKernel(l, ad, LoraLayer);
        float[] mutated = Reference(l, ad, LoraLayer, mut, out _);
        float dev = MaxDev(mutated, hooked.Out, mutated);
        Assert.True(dev > 5f, $"mutant {mut} survives: only {dev:F2}x the parity tolerance away from the hooked kernel");
    }

    /// <summary>The wrong-layer mutant at the kernel boundary: an adapter addressed to another layer must change nothing (bit-identical to no adapter).</summary>
    [Fact]
    public void AnAdapterForAnotherLayer_ChangesNothing()
    {
        var l = BuildLayer(2026);
        using var ad = MakeAdapter("bn", Sites(LoraLayer), amp: 0.5f);
        var none = RunKernel(l, null, -1).Out;
        Assert.Equal(none.Select(BitConverter.SingleToInt32Bits), RunKernel(l, ad, LoraLayer + 1).Out.Select(BitConverter.SingleToInt32Bits));
        Assert.NotEqual(none.Select(BitConverter.SingleToInt32Bits), RunKernel(l, ad, LoraLayer).Out.Select(BitConverter.SingleToInt32Bits));
    }

    /// <summary>Zero scale is bit-identical to the base.</summary>
    [Fact]
    public void ZeroScale_IsBitIdentical()
    {
        var l = BuildLayer(2026);
        using var ad = MakeAdapter("bn", Sites(LoraLayer), amp: 0.5f, alpha: 0f);
        Assert.Equal(RunKernel(l, null, -1).Out.Select(BitConverter.SingleToInt32Bits), RunKernel(l, ad, LoraLayer).Out.Select(BitConverter.SingleToInt32Bits));
    }

    // ─────────────────────────── model level: BitNet MoE TransformerModel ───────────────────────────
    internal const int MVocab = 32, MHidden = 128, MInter = 256, MHeads = 4, MKv = 2, MHeadDim = 32, MExperts = 3, MTopK = 1;
    internal static readonly int[] Tok = [0, 1, 2, 3, 4, 5], Pos = [0, 1, 2, 3, 4, 5];

    /// <summary>Writes the BitNet MoE model file. <paramref name="seed"/> and <paramref name="routerScale"/> (router amplitude multiplier) default to the original fixture; the CUDA suite picks them by a CPU scan so no top-k near-tie exists.</summary>
    internal static string BuildModelFile(string dir, Func<float[], float[]>? routerTransform, int seed = 99, float routerScale = 1f)
    {
        var rng = new Random(seed);
        var b = new SafetensorsFixtureBuilder();
        b.AddFloat32("model.embed_tokens.weight", [MVocab, MHidden], Vec(rng, MVocab * MHidden, 0.3f));
        b.AddFloat32("model.norm.weight", [MHidden], Ones(MHidden));
        b.AddFloat32("lm_head.weight", [MVocab, MHidden], Vec(rng, MVocab * MHidden, 0.3f));
        int qDim = MHeads * MHeadDim, kvDim = MKv * MHeadDim;
        for (int i = 0; i < 2; i++)
        {
            string p = $"model.layers.{i}";
            b.AddFloat32($"{p}.input_layernorm.weight", [MHidden], Ones(MHidden));
            b.AddFloat32($"{p}.post_attention_layernorm.weight", [MHidden], Ones(MHidden));
            b.AddFloat32($"{p}.self_attn.q_proj.weight", [qDim, MHidden], Vec(rng, qDim * MHidden, 0.05f));
            b.AddFloat32($"{p}.self_attn.k_proj.weight", [kvDim, MHidden], Vec(rng, kvDim * MHidden, 0.05f));
            b.AddFloat32($"{p}.self_attn.v_proj.weight", [kvDim, MHidden], Vec(rng, kvDim * MHidden, 0.05f));
            b.AddFloat32($"{p}.self_attn.o_proj.weight", [MHidden, qDim], Vec(rng, MHidden * qDim, 0.05f));
            b.AddFloat32($"{p}.self_attn.attn_sub_norm.weight", [MHidden], Ones(MHidden));
            if (i == 1)
            {
                float[] gate = Vec(rng, MExperts * MHidden, 0.3f * routerScale);
                b.AddFloat32($"{p}.mlp.gate.weight", [MExperts, MHidden], routerTransform is null ? gate : routerTransform(gate));
                b.AddFloat32($"{p}.mlp.gate.bias", [MExperts], Vec(rng, MExperts, 0.1f));
                for (int e = 0; e < MExperts; e++)
                {
                    b.AddFloat32($"{p}.mlp.experts.{e}.gate_proj.weight", [MInter, MHidden], Vec(rng, MInter * MHidden, 0.05f));
                    b.AddFloat32($"{p}.mlp.experts.{e}.up_proj.weight", [MInter, MHidden], Vec(rng, MInter * MHidden, 0.05f));
                    b.AddFloat32($"{p}.mlp.experts.{e}.down_proj.weight", [MHidden, MInter], Vec(rng, MHidden * MInter, 0.05f));
                    b.AddFloat32($"{p}.mlp.experts.{e}.ffn_sub_norm.weight", [MInter], Ones(MInter));
                }
            }
            else
            {
                b.AddFloat32($"{p}.mlp.gate_proj.weight", [MInter, MHidden], Vec(rng, MInter * MHidden, 0.05f));
                b.AddFloat32($"{p}.mlp.up_proj.weight", [MInter, MHidden], Vec(rng, MInter * MHidden, 0.05f));
                b.AddFloat32($"{p}.mlp.down_proj.weight", [MHidden, MInter], Vec(rng, MHidden * MInter, 0.05f));
                b.AddFloat32($"{p}.mlp.ffn_sub_norm.weight", [MInter], Ones(MInter));
            }
        }
        string path = Path.Combine(dir, $"bn-{Guid.NewGuid():N}.safetensors");
        b.WriteTo(path);
        return path;
    }

    internal static float[] Ones(int n) { var v = new float[n]; Array.Fill(v, 1f); return v; }

    internal static ModelConfig ModelConfig() => new()
    {
        Architecture = Architecture.BitNet, ActivationFunction = ActivationFunction.ReluSquared,
        VocabSize = MVocab, HiddenSize = MHidden, IntermediateSize = MInter, NumLayers = 2, NumAttentionHeads = MHeads, NumKvHeads = MKv, HeadDim = MHeadDim,
        MaxSequenceLength = 128, NormEpsilon = Eps, TiedEmbeddings = false,
        RoPEConfig = new RoPEConfig(Theta: 10000.0f, DimensionCount: MHeadDim, Type: RoPEType.NeoX),
        Moe = new MoeConfig { NumExperts = MExperts, NumExpertsPerTok = MTopK, MoeIntermediateSize = MInter, NormTopKProb = true, DecoderSparseStep = 1, MlpOnlyLayers = [0] },
    };

    private (float[] Logits, List<int[]> Sel) RunModel(string path, ILoraAdapter? ad)
    {
        var cap = new Capture();
        MoeRoutingProbe.Sink = cap;
        try
        {
            using var sf = SafetensorsFile.Open(path);
            using var m = TransformerModel.LoadFromSafetensors(sf, ModelConfig());
            using ITensor t = m.Forward(Tok, Pos, -1, null, ad);
            var a = new float[t.Shape[0] * t.Shape[1]];
            new ReadOnlySpan<float>((void*)t.DataPointer, a.Length).CopyTo(a);
            return (a, cap.Calls);
        }
        finally { MoeRoutingProbe.Sink = null; }
    }

    internal static IEnumerable<(int, string, int, int)> ModelSites(bool router, bool experts)
    {
        if (router) yield return (1, "mlp.gate", MHidden, MExperts);
        if (experts)
        {
            yield return (1, "mlp.experts.2.gate_proj", MHidden, MInter); yield return (1, "mlp.experts.0.up_proj", MHidden, MInter);
            yield return (1, "mlp.experts.1.down_proj", MInter, MHidden); yield return (1, "mlp.experts.0.down_proj", MInter, MHidden);
        }
    }

    /// <summary>
    /// End to end on the BitNet MoE model: the router adapter equals the F32 router MERGED into a second safetensors file (the router is the one F32 tensor), with identical selections, and the
    /// adapter changes at least one selection; the expert adapter visibly changes the logits; zero scale is bit-identical.
    /// </summary>
    [Fact]
    public void Model_RouterAdapter_MatchesMergedRouter_WithTheSameSelections()
    {
        string basePath = BuildModelFile(_scratch, null);
        using var ad = MakeAdapter("router", ModelSites(true, false), amp: 0.9f);
        string mergedPath = BuildModelFile(_scratch, gate => MergedRouter(gate, ad, 1));   // the same file with the layer-1 router merged with the adapter
        var b = RunModel(basePath, null);
        var merged = RunModel(mergedPath, null);
        var hooked = RunModel(basePath, ad);
        Assert.Equal(merged.Sel.Count, hooked.Sel.Count);
        for (int c = 0; c < merged.Sel.Count; c++) Assert.Equal(merged.Sel[c], hooked.Sel[c]);
        Assert.NotEqual(b.Sel.SelectMany(x => x), hooked.Sel.SelectMany(x => x));   // the adapter really re-routes
        float effect = Max(b.Logits, merged.Logits), diff = Max(merged.Logits, hooked.Logits);
        Assert.True(effect > 1e-3f, $"router adapter barely moves the logits ({effect:E2})");
        Assert.True(diff < 2e-4f, $"hook differs from the merged router by {diff:E2} (effect {effect:E2})");
    }

    private static float Max(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }

    [Fact]
    public void Model_ExpertAdapter_IsApplied_AndZeroScaleIsBitIdentical()
    {
        string path = BuildModelFile(_scratch, null);
        var b = RunModel(path, null);
        using var ad = MakeAdapter("experts", ModelSites(false, true), amp: 0.5f);
        var hooked = RunModel(path, ad);
        Assert.True(Max(b.Logits, hooked.Logits) > 1e-4f, "expert adapter did not reach the BitNet MoE layer");
        using var zero = MakeAdapter("zero", ModelSites(true, true), amp: 0.5f, alpha: 0f);
        Assert.Equal(b.Logits.Select(BitConverter.SingleToInt32Bits), RunModel(path, zero).Logits.Select(BitConverter.SingleToInt32Bits));
        // the wrong layer (the dense layer 0 has no MoE part) is refused by name
        using var wrong = MakeAdapter("wrong", [(0, "mlp.gate", MHidden, MExperts)], amp: 0.5f);
        using var sf = SafetensorsFile.Open(path);
        using var m = TransformerModel.LoadFromSafetensors(sf, ModelConfig());
        var ex = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(wrong));
        Assert.Contains("mlp.gate", ex.Message);
        m.RequireAdapterAcceptable(ad);   // admitted on the BitNet MoE layer
        // a bare dense gate_proj on the BitNet MoE layer has no apply site: refused by name, not dropped
        using var dense = MakeAdapter("dense", [(1, "gate_proj", MHidden, MInter)], amp: 0.5f);
        Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(dense));
        // a BitNet layer has no shared expert: the shared sites are refused by name
        using var shared = MakeAdapter("shared", [(1, "mlp.shared_expert.up_proj", MHidden, 20)], amp: 0.5f);
        Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(shared));
    }
}
