using System.Buffers;
using System.Numerics.Tensors;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using DotLLM.Models.Gguf;

namespace DotLLM.Models.Architectures;

/// <summary>Receives <c>(name, data, rows, cols)</c> tensors from <see cref="NemoChonkTransformerModel"/>'s trace hook (tests / bisection).</summary>
internal delegate void NemoChonkTraceSink(string name, ReadOnlySpan<float> data, int rows, int cols);

/// <summary>
/// CPU forward for Mistral 5 Nano (<c>nemochonk</c>, NemoChonk-Nano-95B-A7B; issue #2466, epic #2464). Authoritative semantics: llama.cpp
/// <c>src/models/nemochonk.cpp</c> (master bbc3aab) and the converter <c>conversion/nemochonk.py</c>.
/// </summary>
/// <remarks>
/// <para><b>Residual.</b> Three hyper-connection streams, all initialised to the token embedding. A sublayer reads
/// <c>rmsnorm(sum_s read[s] * stream_s) * norm</c> and writes <c>stream_i = sum_k mix[i, k] * stream_k + write[i] * out</c> (the converter already applied the
/// sigmoids, so the GGUF weights are used as stored). The MoE routing input is a separate read (<c>hc_moe_read</c>, <c>ffn_pre_exp_norm</c>) taken from the
/// streams <b>before</b> the mixer writes; the shared expert reads after it. The head reads <c>hc_head_read</c> with <c>output_norm</c>.</para>
/// <para><b>Mixers.</b> SSM layers are a gated delta product (<see cref="NemoChonkOps.GatedDeltaProduct"/>): conv + SiLU over <c>[q | 3 k | 3 v]</c>, then the
/// output times <c>silu(attn_gate x)</c>, a per-head RMSNorm times <c>ssm_norm</c>, and <c>attn_output</c>. Attention layers are multi-query (16 q heads, 1 KV
/// head of 256, no RoPE, scale <c>1/sqrt(256)</c>) restricted by a lightning indexer to the top 2048 keys once more are visible.</para>
/// <para><b>FFN.</b> Latent MoE (sigmoid router, selection bias in score space, normalised weights times <c>expert_weights_scale</c>, experts in the latent
/// space, RMSNorm with <c>ffn_routed_norm</c> after the weighted sum, then <c>ffn_latent_up</c>) plus a shared expert; or a dense FFN; or none. Every relu^2
/// soft-clamps its input as <c>16 tanh(x / 16)</c>.</para>
/// <para><b>Precision and memory.</b> Weights are read in place from the mmap'd GGUF (Q8_0, MXFP4 and F32 kernels; nothing expanded). K/V and indexer keys
/// are stored F16; the recurrent state is F32 (the existing GDN/SSM policy, #1144). Activations are transient F32 scratch.</para>
/// <para>The nextn (MTP) block is present in the file and deliberately not loaded: MTP is phase 3 of the epic. The model owns its sequence state; positions
/// must continue it and a call at position 0 restarts it. An external <see cref="IKvCache"/> is ignored. Runtime LoRA / DoRA at every linear site: <c>NemoChonkTransformerModel.Lora.cs</c> (#2477).</para>
/// </remarks>
public sealed unsafe partial class NemoChonkTransformerModel : IModel
{
    private readonly record struct MatRef(nint Ptr, QuantizationType Qt, int In, int Out);

    private sealed class Block
    {
        public required int Index;
        public required bool IsSsm;
        public required int Ordinal;               // index among the layers of its kind (state slot)
        public required nint AttnNorm, AttnRead, AttnWrite, AttnMix;
        public required MatRef Q, K, V, Out;
        // SSM
        public MatRef Gate, Alpha, Beta;
        public nint Conv1d, SsmA, DtBias, SsmNorm;
        // attention
        public MatRef IdxQ, IdxK, IdxProj;
        public nint IdxQNormW, IdxQNormB, IdxKNormW, IdxKNormB;
        // FFN
        public bool HasFfn, IsMoe;
        public nint FfnNorm, FfnRead, FfnWrite, FfnMix;
        public MatRef Up, Down;                    // dense
        public nint MoeRead, PreExpNorm, ExpBias, RoutedNorm;
        public MatRef Router, LatentDown, LatentUp, SharedUp, SharedDown;
        public nint UpExps, DownExps;
        public QuantizationType UpQt, DownQt;
        public long UpExpertBytes, DownExpertBytes;
        public int ExpertFf;
    }

    private readonly GgufFile _gguf;
    private readonly Block[] _blocks;
    private readonly nint _tokenEmbed, _outputNorm, _headRead;
    private readonly QuantizationType _tokenEmbedQt;
    private readonly MatRef _output;
    private readonly NemoChonkConfig _n;
    private readonly NemoChonkOps.GdpGeometry _gdp;
    private readonly int _hidden, _vocab;
    private readonly float _rmsEps;
    private readonly ComputeThreadPool? _pool;
    private readonly NemoChonkSequenceState _defaultState;

    /// <inheritdoc/>
    public ModelConfig Config { get; }

    /// <inheritdoc/>
    public long ComputeMemoryBytes => _defaultState.Bytes;

    /// <inheritdoc/>
    public bool RequiresPerSequenceState => true;

    /// <summary>Test/diagnostic hook: receives named intermediates (null = off, zero cost).</summary>
    internal NemoChonkTraceSink? Trace { get; set; }

    /// <summary>Test seam (#2466): deliberately wrong model-level behaviour for the discriminating tests. Never set in production.</summary>
    internal NemoChonkModelMutant Mutant { get; set; }

    private NemoChonkTransformerModel(ModelConfig config, GgufFile gguf, Block[] blocks, nint tokenEmbed, QuantizationType tokenEmbedQt,
                                      MatRef output, nint outputNorm, nint headRead, ComputeThreadPool? pool)
    {
        Config = config; _gguf = gguf; _blocks = blocks; _tokenEmbed = tokenEmbed; _tokenEmbedQt = tokenEmbedQt;
        _output = output; _outputNorm = outputNorm; _headRead = headRead; _pool = pool;
        _n = config.NemoChonk!;
        _hidden = config.HiddenSize; _vocab = config.VocabSize; _rmsEps = config.NormEpsilon;
        _gdp = new NemoChonkOps.GdpGeometry(_n.SsmHeads, _n.SsmStateSize, _n.SsmValueHeadDim, NemoChonkConfig.HouseholderCount);
        _defaultState = new NemoChonkSequenceState(config);
    }

    /// <summary>Allocates a fresh sequence state (native memory; dispose when the sequence ends).</summary>
    public NemoChonkSequenceState CreateState() => new(Config);

    /// <inheritdoc/>
    public void ResetSequenceState() => _defaultState.Reset();

    // ───────────────────────────── loading ─────────────────────────────

    /// <summary>Loads a nemochonk model from an opened GGUF. The file must outlive the model.</summary>
    public static NemoChonkTransformerModel LoadFromGguf(GgufFile gguf, ModelConfig config, ThreadingConfig threading)
    {
        ArgumentNullException.ThrowIfNull(gguf);
        if (config.Architecture != Architecture.NemoChonk || config.NemoChonk is not { } n)
            throw new ArgumentException("NemoChonkTransformerModel requires an Architecture.NemoChonk configuration.", nameof(config));
        var tensors = gguf.TensorsByName;
        Nvfp4Support.RejectUnappliedScales(tensors, consumedScales: null, "The nemochonk loader"); // NVFP4 .scale tensors are not applied here: refuse
        var problems = new List<string>();

        GgufTensorDescriptor? Find(string name, params long[] shape)
        {
            if (!tensors.TryGetValue(name, out var d)) { problems.Add($"missing {name}"); return null; }
            bool ok = d.Shape.Rank == shape.Length;
            for (int i = 0; ok && i < shape.Length; i++) ok = d.Shape[i] == shape[i];
            if (!ok) { problems.Add($"{name} has shape [{string.Join(",", Enumerable.Range(0, d.Shape.Rank).Select(i => d.Shape[i]))}], expected [{string.Join(",", shape)}]"); return null; }
            return d;
        }
        MatRef Mat(string name, int inDim, int outDim)
        {
            var d = Find(name, inDim, outDim);
            return d is not { } t ? default : new MatRef(gguf.TensorDataPointer(t), t.QuantizationType, inDim, outDim);
        }
        nint F32(string name, params long[] shape)
        {
            if (Find(name, shape) is not { } d) return 0;
            if (d.QuantizationType != QuantizationType.F32) { problems.Add($"{name} is {d.QuantizationType}; nemochonk keeps it F32"); return 0; }
            return gguf.TensorDataPointer(d);
        }

        int H = config.HiddenSize, V = config.VocabSize, hd = config.HeadDim, nh = config.NumAttentionHeads, S = NemoChonkConfig.Streams;
        var emb = Find("token_embd.weight", H, V);
        var output = Mat("output.weight", H, V);
        nint outputNorm = F32("output_norm.weight", H), headRead = F32("hc_head_read.weight", S);

        int hs = n.SsmHeads, d = n.SsmStateSize, vv = n.SsmValueHeadDim, r = NemoChonkConfig.HouseholderCount;
        int ih = n.IndexerHeads, id = n.IndexerHeadDim, lat = n.MoeLatentSize, E = n.ExpertCount;
        var blocks = new Block[n.TrunkLayers];
        int ssmOrd = 0, attnOrd = 0;
        for (int il = 0; il < n.TrunkLayers; il++)
        {
            string B(string s) => $"blk.{il}.{s}";
            bool ssm = n.IsSsm(il);
            var blk = new Block
            {
                Index = il, IsSsm = ssm, Ordinal = ssm ? ssmOrd++ : attnOrd++,
                AttnNorm = F32(B("attn_norm.weight"), H),
                AttnRead = F32(B("hc_attn_read.weight"), S), AttnWrite = F32(B("hc_attn_write.weight"), S), AttnMix = F32(B("hc_attn_mix.weight"), S, S),
                Q = ssm ? Mat(B("attn_q.weight"), H, hs * d) : Mat(B("attn_q.weight"), H, nh * hd),
                K = ssm ? Mat(B("attn_k.weight"), H, r * hs * d) : Mat(B("attn_k.weight"), H, hd),
                V = ssm ? Mat(B("attn_v.weight"), H, r * hs * vv) : Mat(B("attn_v.weight"), H, hd),
                Out = ssm ? Mat(B("attn_output.weight"), hs * vv, H) : Mat(B("attn_output.weight"), nh * hd, H),
            };
            if (ssm)
            {
                blk.Gate = Mat(B("attn_gate.weight"), H, hs * vv);
                blk.Alpha = Mat(B("ssm_alpha.weight"), H, hs);
                blk.Beta = Mat(B("ssm_beta.weight"), H, r * hs);
                blk.Conv1d = F32(B("ssm_conv1d.weight"), n.SsmConvKernel, n.SsmConvChannels);
                blk.SsmA = F32(B("ssm_a.weight"), hs);
                blk.DtBias = F32(B("ssm_dt.bias"), hs);
                blk.SsmNorm = F32(B("ssm_norm.weight"), hs * vv);
            }
            else
            {
                blk.IdxQ = Mat(B("indexer.attn_q_b.weight"), H, ih * id);
                blk.IdxK = Mat(B("indexer.attn_k.weight"), H, id);
                blk.IdxProj = Mat(B("indexer.proj.weight"), H, ih);
                blk.IdxQNormW = F32(B("indexer.q_norm.weight"), H); blk.IdxQNormB = F32(B("indexer.q_norm.bias"), H);
                blk.IdxKNormW = F32(B("indexer.k_norm.weight"), id); blk.IdxKNormB = F32(B("indexer.k_norm.bias"), id);
            }
            int ff = n.FfnLength[il], ffe = n.ExpertFfLength[il];
            blk.HasFfn = ff > 0 || ffe > 0;
            blk.IsMoe = ffe > 0;
            if (blk.HasFfn)
            {
                blk.FfnNorm = F32(B("ffn_norm.weight"), H);
                blk.FfnRead = F32(B("hc_ffn_read.weight"), S); blk.FfnWrite = F32(B("hc_ffn_write.weight"), S); blk.FfnMix = F32(B("hc_ffn_mix.weight"), S, S);
            }
            if (ff > 0)
            {
                blk.Up = Mat(B("ffn_up.weight"), H, ff);
                blk.Down = Mat(B("ffn_down.weight"), ff, H);
            }
            else if (ffe > 0)
            {
                blk.ExpertFf = ffe;
                blk.MoeRead = F32(B("hc_moe_read.weight"), S);
                blk.PreExpNorm = F32(B("ffn_pre_exp_norm.weight"), H);
                blk.Router = Mat(B("ffn_gate_inp.weight"), H, E);
                blk.ExpBias = F32(B("exp_probs_b.bias"), E);
                blk.LatentDown = Mat(B("ffn_latent_down.weight"), H, lat);
                blk.LatentUp = Mat(B("ffn_latent_up.weight"), lat, H);
                blk.RoutedNorm = F32(B("ffn_routed_norm.weight"), lat);
                blk.SharedUp = Mat(B("ffn_up_shexp.weight"), H, ffe);
                blk.SharedDown = Mat(B("ffn_down_shexp.weight"), ffe, H);
                if (Find(B("ffn_up_exps.weight"), lat, ffe, E) is { } up && Find(B("ffn_down_exps.weight"), ffe, lat, E) is { } down)
                {
                    blk.UpExps = gguf.TensorDataPointer(up); blk.UpQt = up.QuantizationType;
                    blk.DownExps = gguf.TensorDataPointer(down); blk.DownQt = down.QuantizationType;
                    blk.UpExpertBytes = Dequantize.RowByteSize(lat, up.QuantizationType) * ffe;
                    blk.DownExpertBytes = Dequantize.RowByteSize(ffe, down.QuantizationType) * lat;
                }
            }
            blocks[il] = blk;
        }
        // The nextn block(s) (blk.{trunk}..) stay unloaded: MTP is phase 3 of epic #2464. Anything else unexpected is reported.
        foreach (var name in tensors.Keys)
        {
            if (!name.StartsWith("blk.", StringComparison.Ordinal)) continue;
            int dot = name.IndexOf('.', 4);
            if (dot > 4 && int.TryParse(name.AsSpan(4, dot - 4), out int li) && li >= n.TotalLayers)
                problems.Add($"unexpected tensor {name} past block_count {n.TotalLayers}");
        }
        if (problems.Count > 0)
            throw new InvalidDataException("nemochonk tensor table does not match the model contract: " + string.Join("; ", problems.Take(8))
                                           + (problems.Count > 8 ? $"; (+{problems.Count - 8} more)" : ""));

        // Say once, at load, which tensors (by name and type) will take the row-dequant fallback.
        var weightList = new List<(string, QuantizationType)>();
        foreach (var (name, desc) in tensors)
            if (name.StartsWith("blk.", StringComparison.Ordinal) ? int.TryParse(name.AsSpan(4, Math.Max(0, name.IndexOf('.', 4) - 4)), out int bi) && bi < n.TotalLayers : name == "output.weight")
                weightList.Add((name, desc.QuantizationType));
        if (FallbackNotice(weightList) is { } notice) Console.Error.WriteLine(notice);

        var pool = CreatePool(threading);
        return new NemoChonkTransformerModel(config, gguf, blocks, gguf.TensorDataPointer(emb!.Value), emb.Value.QuantizationType, output, outputNorm, headRead, pool);
    }

    private static ComputeThreadPool? CreatePool(ThreadingConfig threading)
    {
        if (!threading.IsParallel) return null;
        int n = threading.EffectiveThreadCount;
        if (threading.EnableNumaPinning || threading.EnablePCorePinning)
        {
            var topology = NumaTopology.Detect();
            if (threading.EnablePCorePinning && topology.IsHybrid) n = Math.Min(n, topology.PerformanceCoreIds.Count);
            return new ComputeThreadPool(n, topology, threading);
        }
        return new ComputeThreadPool(n, topology: null, threading);
    }

    // ───────────────────────────── GEMM ─────────────────────────────

    private void Gemm(MatRef w, ReadOnlySpan<float> x, Span<float> y, int n)
    {
        if (x.Length < (long)n * w.In) throw new ArgumentException("input too small.", nameof(x));
        if (y.Length < (long)n * w.Out) throw new ArgumentException("output too small.", nameof(y));
        fixed (float* xp = x)
        fixed (float* yp = y)
            Gemm(w.Ptr, w.Qt, xp, yp, w.Out, w.In, n, _pool);
    }

    /// <summary>
    /// True when <see cref="Gemm(nint, QuantizationType, float*, float*, int, int, int, ComputeThreadPool?)"/> reads <paramref name="qt"/> in place with its own
    /// kernel (every other type takes the slow, non-in-place row-dequant fallback; #2525).
    /// </summary>
    internal static bool ReadsInPlace(QuantizationType qt) => qt is QuantizationType.Q8_0 or QuantizationType.MXFP4 or QuantizationType.Q2_K
        or QuantizationType.Q3_K or QuantizationType.Q4_K or QuantizationType.Q5_K or QuantizationType.Q6_K or QuantizationType.IQ4_XS
        or QuantizationType.IQ1_S or QuantizationType.IQ1_M or QuantizationType.IQ2_XXS or QuantizationType.IQ2_XS or QuantizationType.IQ2_S
        or QuantizationType.IQ3_XXS or QuantizationType.IQ3_S or QuantizationType.F32 or QuantizationType.F16 or QuantizationType.BF16;

    /// <summary>
    /// The one-off notice for tensors that take the row-dequant fallback: names the first tensor of each such type (and how many there are).
    /// Null when every tensor is read in place.
    /// </summary>
    internal static string? FallbackNotice(IEnumerable<(string Name, QuantizationType Type)> weights)
    {
        var groups = weights.Where(w => !ReadsInPlace(w.Type)).GroupBy(w => w.Type).ToList();
        if (groups.Count == 0) return null;
        return "nemochonk: " + string.Join("; ", groups.Select(g => $"{g.Count()} tensor(s) of type {g.Key} (first: {g.First().Name})"))
               + " have no in-place CPU kernel and run through the row-dequant fallback (correct, but slow and not in place).";
    }

    /// <summary><c>c[t, i] = dot(W[i, :], b[t, :])</c>; every quantized type is read in place by its own kernel.</summary>
    internal static void Gemm(nint weights, QuantizationType qt, float* b, float* c, int m, int k, int n, ComputeThreadPool? pool)
    {
        switch (qt)
        {
            case QuantizationType.Q8_0: MatMul.GemmQ8_0((byte*)weights, b, c, m, k, n, pool, null); return;
            case QuantizationType.MXFP4: MatMul.GemmMxfp4((byte*)weights, b, c, m, k, n, pool); return;
            case QuantizationType.Q2_K: MatMul.GemmQ2_K((byte*)weights, b, c, m, k, n, pool, null); return;
            case QuantizationType.Q3_K: MatMul.GemmQ3_K((byte*)weights, b, c, m, k, n, pool, null); return;
            case QuantizationType.IQ4_XS: MatMul.GemmIQ4_XS((byte*)weights, b, c, m, k, n, pool, null); return;
            case QuantizationType.IQ1_S:
            case QuantizationType.IQ1_M:
            case QuantizationType.IQ2_XXS:
            case QuantizationType.IQ2_XS:
            case QuantizationType.IQ2_S:
            case QuantizationType.IQ3_XXS:
            case QuantizationType.IQ3_S: MatMul.GemmIQCodebook(qt, (byte*)weights, b, c, m, k, n, pool, null); return;
            case QuantizationType.Q4_K: MatMul.GemmQ4_K((byte*)weights, b, c, m, k, n, pool, null); return;
            case QuantizationType.Q5_K: MatMul.GemmQ5_K((byte*)weights, b, c, m, k, n, pool, null); return;
            case QuantizationType.Q6_K: MatMul.GemmQ6_K((byte*)weights, b, c, m, k, n, pool, null); return;
            case QuantizationType.F32: MatMul.GemmF32((float*)weights, b, c, m, k, n, pool); return;
            case QuantizationType.F16: MatMul.GemmF16(weights, b, c, m, k, n, pool); return;
            case QuantizationType.BF16: MatMul.GemmBf16(weights, b, c, m, k, n, pool); return;
            default: MatMul.GemmDequantRows((byte*)weights, qt, b, c, m, k, n, pool); return;
        }
    }

    private static ReadOnlySpan<float> F(nint p, int n) => new((void*)p, n);

    // ───────────────────────────── forward ─────────────────────────────

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => ForwardCore(tokenIds, positions, deviceId, _defaultState, lastTokenLogitsOnly: false);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
        => ForwardCore(tokenIds, positions, deviceId, _defaultState, lastTokenLogitsOnly: false);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, bool lastTokenLogitsOnly)
        => ForwardCore(tokenIds, positions, deviceId, _defaultState, lastTokenLogitsOnly);

    /// <summary>Forward on an explicit sequence state (tests, multi-sequence callers).</summary>
    public ITensor ForwardWithState(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, NemoChonkSequenceState state, bool lastTokenLogitsOnly = false)
        => ForwardCore(tokenIds, positions, deviceId, state, lastTokenLogitsOnly);

    private ITensor ForwardCore(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, NemoChonkSequenceState state, bool lastTokenLogitsOnly)
    {
        ArgumentNullException.ThrowIfNull(state);
        int T = tokenIds.Length;
        if (T == 0 || T != positions.Length) throw new ArgumentException("tokenIds and positions must have equal, non-zero length.");
        if (ReferenceEquals(state, _defaultState) && positions[0] == 0 && (state.Length != 0 || state.AdapterBinding.IsBound)) state.Reset();   // a bound state at length 0 is one a failed first forward left behind
        for (int i = 0; i < T; i++)
            if (positions[i] != state.Length + i)
                throw new ArgumentException($"nemochonk keeps its own sequence state: positions[{i}] = {positions[i]} but the state is at {state.Length + i}.");
        if ((long)state.Length + T > Config.MaxSequenceLength)
            throw new ArgumentOutOfRangeException(nameof(positions), $"Sequence would exceed the context length {Config.MaxSequenceLength}.");
        state.AdapterBinding.Bind(_lora, nameof(NemoChonkSequenceState));   // a state advanced under one adapter (or the base model) is never continued by another (#2477)
        if (T <= PrefillSliceTokens)
            return ForwardBody(tokenIds, deviceId, state, lastTokenLogitsOnly, dst: null)!;

        // Long prompts run in PrefillSliceTokens pieces: every scratch rent is T-proportional
        // (T*C for the SSM projection alone overflows int above ~127K tokens), and slicing is
        // exact because the conv/SSM state, K/V and indexer keys all carry across calls
        // (ChunkedPrefill_EqualsSingleShot).
        int rows = lastTokenLogitsOnly ? 1 : T;
        var result = UnmanagedTensor.Allocate(new TensorShape(rows, _vocab), DType.Float32, deviceId);
        try
        {
            float* outBase = (float*)result.DataPointer;
            for (int s = 0; s < T; s += PrefillSliceTokens)
            {
                int n = Math.Min(PrefillSliceTokens, T - s);
                bool last = s + n == T;
                if (lastTokenLogitsOnly)
                    ForwardBody(tokenIds.Slice(s, n), deviceId, state, lastOnly: true, dst: outBase, skipHead: !last);
                else
                    ForwardBody(tokenIds.Slice(s, n), deviceId, state, lastOnly: false, dst: outBase + (long)s * _vocab);
            }
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    /// <summary>Longest token run one <see cref="ForwardBody"/> call processes; longer prompts are sliced (tests shrink it).</summary>
    internal int PrefillSliceTokens { get; set; } = 512;

    /// <summary>
    /// One forward over <paramref name="tokenIds"/>. With <paramref name="dst"/> null, returns a new logits tensor;
    /// otherwise writes the logits rows into <paramref name="dst"/> and returns null. <paramref name="skipHead"/>
    /// advances the state without the output norm/head (a non-final prefill slice whose logits nobody reads).
    /// </summary>
    private ITensor? ForwardBody(ReadOnlySpan<int> tokenIds, int deviceId, NemoChonkSequenceState st, bool lastOnly, float* dst, bool skipHead = false)
    {
        int T = tokenIds.Length, H = _hidden;
        _pool?.SetDispatchMode(T == 1 ? DispatchMode.SpinWait : DispatchMode.EventBased);
        st.EnsureCapacity(st.Length + T);
        var pool = ArrayPool<float>.Shared;
        float[] s0 = pool.Rent(T * H), s1 = pool.Rent(T * H), s2 = pool.Rent(T * H);
        float[] cur = pool.Rent(T * H), sc = pool.Rent(T * H), outp = pool.Rent(T * H);
        try
        {
            long rowBytes = Dequantize.RowByteSize(H, _tokenEmbedQt);
            for (int t = 0; t < T; t++)
            {
                int id = tokenIds[t];
                if ((uint)id >= (uint)_vocab)
                    throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Token ID {id} at position {t} is out of range [0, {_vocab}).");
                Dequantize.ToFloat32(_tokenEmbed + (nint)(id * rowBytes), H, _tokenEmbedQt, s0.AsSpan(t * H, H));
                if (_lora is { } embAdapter) EmbeddingLora(embAdapter, id, s0.AsSpan(t * H, H));   // #2334: the delta joins the embedding row before the stream copy
            }
            s0.AsSpan(0, T * H).CopyTo(s1);
            s0.AsSpan(0, T * H).CopyTo(s2);
            Trace?.Invoke("embd", s0.AsSpan(0, T * H), T, H);

            foreach (var blk in _blocks)
            {
                int il = blk.Index;
                Read(blk.AttnRead, blk.AttnNorm, s0, s1, s2, cur, T);
                Trace?.Invoke($"attn_norm-{il}", cur.AsSpan(0, T * H), T, H);
                bool lateRoute = Mutant == NemoChonkModelMutant.MoeReadAfterMixer;
                if (blk.IsMoe && !lateRoute) Read(blk.MoeRead, blk.PreExpNorm, s0, s1, s2, sc, T);
                if (blk.IsSsm) ForwardSsm(blk, cur, outp, T, st);
                else ForwardAttention(blk, cur, outp, T, st);
                Trace?.Invoke($"mixer_out-{il}", outp.AsSpan(0, T * H), T, H);
                Write(blk.AttnMix, blk.AttnWrite, s0, s1, s2, outp, T);
                if (blk.HasFfn)
                {
                    if (blk.IsMoe && lateRoute) Read(blk.MoeRead, blk.PreExpNorm, s0, s1, s2, sc, T);
                    Read(blk.FfnRead, blk.FfnNorm, s0, s1, s2, cur, T);
                    if (blk.IsMoe) ForwardMoe(blk, cur, sc, outp, T);
                    else ForwardDense(blk, cur, outp, T);
                    Trace?.Invoke($"ffn_out-{il}", outp.AsSpan(0, T * H), T, H);
                    Write(blk.FfnMix, blk.FfnWrite, s0, s1, s2, outp, T);
                }
                Trace?.Invoke($"l_out-{il}", s0.AsSpan(0, T * H), T, H);
            }

            if (skipHead)
            {
                st.Length += T;
                return null;
            }
            int rows = lastOnly ? 1 : T, first = T - rows;
            Read(_headRead, _outputNorm, s0, s1, s2, cur, T);
            Trace?.Invoke("result_norm", cur.AsSpan(0, T * H), T, H);
            if (dst != null)
            {
                Gemm(_output, cur.AsSpan(first * H, rows * H), new Span<float>(dst, rows * _vocab), rows);
                HeadLora(cur, first, rows, dst);
                st.Length += T;
                return null;
            }
            var result = UnmanagedTensor.Allocate(new TensorShape(rows, _vocab), DType.Float32, deviceId);
            Gemm(_output, cur.AsSpan(first * H, rows * H), new Span<float>((void*)result.DataPointer, rows * _vocab), rows);
            HeadLora(cur, first, rows, (float*)result.DataPointer);
            st.Length += T;
            return result;
        }
        finally
        {
            pool.Return(s0); pool.Return(s1); pool.Return(s2); pool.Return(cur); pool.Return(sc); pool.Return(outp);
        }
    }

    /// <summary>Hyper-connection read: <c>dst[t] = rmsnorm(sum_s w[s] * stream_s[t]) * norm</c>.</summary>
    private void Read(nint w, nint norm, float[] s0, float[] s1, float[] s2, float[] dst, int T)
    {
        int H = _hidden;
        float w0 = ((float*)w)[0], w1 = ((float*)w)[1], w2 = ((float*)w)[2];
        var nw = F(norm, H);
        for (int t = 0; t < T; t++)
        {
            var o = dst.AsSpan(t * H, H);
            TensorPrimitives.Multiply(s0.AsSpan(t * H, H), w0, o);
            TensorPrimitives.MultiplyAdd(s1.AsSpan(t * H, H), w1, o, o);
            TensorPrimitives.MultiplyAdd(s2.AsSpan(t * H, H), w2, o, o);
            RmsNorm.Execute(o, nw, _rmsEps, o);
        }
    }

    /// <summary>Hyper-connection write: <c>stream_i = sum_k mix[i * 3 + k] * stream_k + w[i] * update</c> (GGUF <c>mix</c> is <c>[3, 3]</c> with <c>ne0 = k</c>).</summary>
    private void Write(nint mix, nint w, float[] s0, float[] s1, float[] s2, float[] upd, int T)
    {
        float* m = (float*)mix, wp = (float*)w;
        bool tr = Mutant == NemoChonkModelMutant.HcMixTransposed;
        float M(int i, int k) => tr ? m[k * 3 + i] : m[i * 3 + k];
        float m00 = M(0, 0), m01 = M(0, 1), m02 = M(0, 2), m10 = M(1, 0), m11 = M(1, 1), m12 = M(1, 2), m20 = M(2, 0), m21 = M(2, 1), m22 = M(2, 2);
        float w0 = wp[0], w1 = wp[1], w2 = wp[2];
        int n = T * _hidden;
        for (int e = 0; e < n; e++)
        {
            float a = s0[e], b = s1[e], c = s2[e], u = upd[e];
            s0[e] = m00 * a + m01 * b + m02 * c + w0 * u;
            s1[e] = m10 * a + m11 * b + m12 * c + w1 * u;
            s2[e] = m20 * a + m21 * b + m22 * c + w2 * u;
        }
    }

    // ───────────────────────────── SSM (gated delta product) ─────────────────────────────

    private void ForwardSsm(Block blk, float[] x, float[] y, int T, NemoChonkSequenceState st)
    {
        int H = _hidden, C = _gdp.Channels, hs = _gdp.Heads, v = _gdp.ValueDim, d = _gdp.KeyDim, r = _gdp.Steps;
        int qW = hs * d, kW = r * hs * d, vW = r * hs * v, inner = hs * v;
        var pool = ArrayPool<float>.Shared;
        float[] q = pool.Rent(T * qW), k = pool.Rent(T * kW), vv = pool.Rent(T * vW), qkv = pool.Rent(T * C), conv = pool.Rent(T * C);
        float[] beta = pool.Rent(T * r * hs), decay = pool.Rent(T * hs), o = pool.Rent(T * inner), gate = pool.Rent(T * inner);
        try
        {
            GemmSite(blk.Q, NemoChonkLoraSites.AttnQ, blk.Index, x.AsSpan(0, T * H), q, T);
            GemmSite(blk.K, NemoChonkLoraSites.AttnK, blk.Index, x.AsSpan(0, T * H), k, T);
            GemmSite(blk.V, NemoChonkLoraSites.AttnV, blk.Index, x.AsSpan(0, T * H), vv, T);
            for (int t = 0; t < T; t++)
            {
                q.AsSpan(t * qW, qW).CopyTo(qkv.AsSpan(t * C));
                k.AsSpan(t * kW, kW).CopyTo(qkv.AsSpan(t * C + qW));
                vv.AsSpan(t * vW, vW).CopyTo(qkv.AsSpan(t * C + qW + kW));
            }
            var slot = st.Ssm[blk.Ordinal];
            fixed (float* qp = qkv, cp = conv)
                NemoChonkOps.CausalConvSilu(slot.Conv, qp, (float*)blk.Conv1d, cp, T, C, _n.SsmConvKernel, _pool);

            GemmSite(blk.Beta, NemoChonkLoraSites.SsmBeta, blk.Index, x.AsSpan(0, T * H), beta, T);
            TensorPrimitives.Sigmoid(beta.AsSpan(0, T * r * hs), beta.AsSpan(0, T * r * hs));
            GemmSite(blk.Alpha, NemoChonkLoraSites.SsmAlpha, blk.Index, x.AsSpan(0, T * H), decay, T);
            var a = F(blk.SsmA, hs); var dt = F(blk.DtBias, hs);
            for (int t = 0; t < T; t++)
                for (int h = 0; h < hs; h++)
                {
                    float g = NemoChonkOps.Softplus(decay[t * hs + h] + dt[h]) * a[h];
                    if (_n.SsmDecayMin is { } lo) g = Math.Clamp(g, lo, 0f);
                    decay[t * hs + h] = g;
                }
            fixed (float* cp = conv, bp = beta, gp = decay, op = o)
                NemoChonkOps.GatedDeltaProduct(in _gdp, cp, bp, gp, slot.State, op, T, _pool);
            Trace?.Invoke($"gdp_out-{blk.Index}", o.AsSpan(0, T * inner), T, inner);

            // out * silu(attn_gate x), per-head RMSNorm, * ssm_norm, attn_output.
            GemmSite(blk.Gate, NemoChonkLoraSites.AttnGate, blk.Index, x.AsSpan(0, T * H), gate, T);
            var gs = gate.AsSpan(0, T * inner);
            var sig = gs; // silu(z) = z * sigmoid(z)
            float[] tmp = pool.Rent(T * inner);
            try
            {
                TensorPrimitives.Sigmoid(gs, tmp.AsSpan(0, T * inner));
                TensorPrimitives.Multiply(gs, tmp.AsSpan(0, T * inner), sig);
            }
            finally { pool.Return(tmp); }
            TensorPrimitives.Multiply(o.AsSpan(0, T * inner), gs, o.AsSpan(0, T * inner));
            var nw = F(blk.SsmNorm, inner);
            for (int t = 0; t < T; t++)
                for (int h = 0; h < hs; h++)
                    RmsNorm.Execute(o.AsSpan(t * inner + h * v, v), nw.Slice(h * v, v), _rmsEps, o.AsSpan(t * inner + h * v, v));
            GemmSite(blk.Out, NemoChonkLoraSites.AttnOutput, blk.Index, o.AsSpan(0, T * inner), y, T);
        }
        finally
        {
            pool.Return(q); pool.Return(k); pool.Return(vv); pool.Return(qkv); pool.Return(conv);
            pool.Return(beta); pool.Return(decay); pool.Return(o); pool.Return(gate);
        }
    }

    // ───────────────────────────── attention (MQA + lightning indexer) ─────────────────────────────

    private void ForwardAttention(Block blk, float[] x, float[] y, int T, NemoChonkSequenceState st)
    {
        int H = _hidden, hd = Config.HeadDim, nh = Config.NumAttentionHeads, ih = _n.IndexerHeads, id = _n.IndexerHeadDim, topK = _n.IndexerTopK;
        int start = st.Length;
        var pool = ArrayPool<float>.Shared;
        float[] q = pool.Rent(T * nh * hd), k = pool.Rent(T * hd), v = pool.Rent(T * hd), att = pool.Rent(T * nh * hd), ik = pool.Rent(T * id);
        int[] sel = ArrayPool<int>.Shared.Rent(Math.Max(1, T * topK)), counts = ArrayPool<int>.Shared.Rent(T);
        try
        {
            GemmSite(blk.Q, NemoChonkLoraSites.AttnQ, blk.Index, x.AsSpan(0, T * H), q, T);
            GemmSite(blk.K, NemoChonkLoraSites.AttnK, blk.Index, x.AsSpan(0, T * H), k, T);
            GemmSite(blk.V, NemoChonkLoraSites.AttnV, blk.Index, x.AsSpan(0, T * H), v, T);
            var slot = st.Attn[blk.Ordinal];
            TensorPrimitives.ConvertToHalf(k.AsSpan(0, T * hd), new Span<Half>(slot.K + (long)start * hd, T * hd));
            TensorPrimitives.ConvertToHalf(v.AsSpan(0, T * hd), new Span<Half>(slot.V + (long)start * hd, T * hd));

            // Indexer keys: LayerNorm(indexer_attn_k x) with weight and bias, cached for every token (llama.cpp cpy_k before the top-k).
            GemmSite(blk.IdxK, NemoChonkLoraSites.IndexerK, blk.Index, x.AsSpan(0, T * H), ik, T);
            bool noBias = Mutant == NemoChonkModelMutant.IndexerNormNoBias;
            var zeroB = noBias ? new float[Math.Max(H, id)] : null;
            for (int t = 0; t < T; t++)
                NemoChonkOps.LayerNorm(ik.AsSpan(t * id, id), F(blk.IdxKNormW, id), noBias ? zeroB.AsSpan(0, id) : F(blk.IdxKNormB, id), _n.LayerNormEpsilon, ik.AsSpan(t * id, id));
            TensorPrimitives.ConvertToHalf(ik.AsSpan(0, T * id), new Span<Half>(slot.IdxK + (long)start * id, T * id));

            bool anySparse = start + T > topK && Mutant != NemoChonkModelMutant.IndexerOff;
            if (anySparse)
            {
                float[] xn = pool.Rent(T * H), iq = pool.Rent(T * ih * id), iw = pool.Rent(T * ih);
                try
                {
                    for (int t = 0; t < T; t++)
                        NemoChonkOps.LayerNorm(x.AsSpan(t * H, H), F(blk.IdxQNormW, H), noBias ? zeroB.AsSpan(0, H) : F(blk.IdxQNormB, H), _n.LayerNormEpsilon, xn.AsSpan(t * H, H));
                    GemmSite(blk.IdxQ, NemoChonkLoraSites.IndexerQ, blk.Index, xn.AsSpan(0, T * H), iq, T);
                    GemmSite(blk.IdxProj, NemoChonkLoraSites.IndexerProj, blk.Index, x.AsSpan(0, T * H), iw, T);
                    TensorPrimitives.Multiply(iw.AsSpan(0, T * ih), 1f / MathF.Sqrt((float)ih * id), iw.AsSpan(0, T * ih));
                    fixed (float* qp = iq, wp = iw)
                    fixed (int* sp = sel, cp = counts)
                        NemoChonkOps.IndexerSelect(qp, wp, slot.IdxK, start, T, ih, id, topK, sp, cp, _pool);
                }
                finally { pool.Return(xn); pool.Return(iq); pool.Return(iw); }
            }
            fixed (float* qp = q, ap = att)
            fixed (int* sp = sel, cp = counts)
                NemoChonkOps.MqaAttention(qp, slot.K, slot.V, ap, start, T, nh, hd, 1f / MathF.Sqrt(hd),
                                          anySparse ? sp : null, anySparse ? cp : null, topK, _pool);
            GemmSite(blk.Out, NemoChonkLoraSites.AttnOutput, blk.Index, att.AsSpan(0, T * nh * hd), y, T);
        }
        finally
        {
            pool.Return(q); pool.Return(k); pool.Return(v); pool.Return(att); pool.Return(ik);
            ArrayPool<int>.Shared.Return(sel); ArrayPool<int>.Shared.Return(counts);
        }
    }

    // ───────────────────────────── FFN ─────────────────────────────

    private void ForwardDense(Block blk, float[] x, float[] y, int T)
    {
        int ff = blk.Up.Out;
        float[] h = ArrayPool<float>.Shared.Rent(T * ff);
        try
        {
            GemmSite(blk.Up, NemoChonkLoraSites.FfnUp, blk.Index, x.AsSpan(0, T * _hidden), h, T);
            NemoChonkOps.ReluClampSquared(h.AsSpan(0, T * ff), NemoChonkConfig.ReluClamp);
            GemmSite(blk.Down, NemoChonkLoraSites.FfnDown, blk.Index, h.AsSpan(0, T * ff), y, T);
        }
        finally { ArrayPool<float>.Shared.Return(h); }
    }

    /// <summary>Latent MoE: routing and the latent input from <paramref name="routed"/> (the pre-mixer read), the shared expert from <paramref name="x"/>.</summary>
    private void ForwardMoe(Block blk, float[] x, float[] routed, float[] y, int T)
    {
        int H = _hidden, E = _n.ExpertCount, K = _n.ExpertUsedCount, lat = _n.MoeLatentSize;
        var pool = ArrayPool<float>.Shared;
        float[] logits = pool.Rent(T * E), x0 = pool.Rent(T * lat), latOut = pool.Rent(T * lat), up = pool.Rent(T * H);
        int[] selExpert = ArrayPool<int>.Shared.Rent(T * K);
        float[] selWeight = pool.Rent(T * K);
        try
        {
            float[]? lateRouterDelta = null;   // test-only mutant: the router delta joins the probabilities after the sigmoid
            if (LoraMutant == NemoChonkLoraMutant.RouterDeltaAfterSigmoid && _lora is not null)
            {
                Gemm(blk.Router, routed.AsSpan(0, T * H), logits, T);
                lateRouterDelta = new float[T * E];
                fixed (float* xp = routed) fixed (float* dp = lateRouterDelta) LayerLora(blk.Index, NemoChonkLoraSites.Router, xp, dp, T, H, E);
            }
            else GemmSite(blk.Router, NemoChonkLoraSites.Router, blk.Index, routed.AsSpan(0, T * H), logits, T);
            var bias = F(blk.ExpBias, E);
            Span<float> prob = stackalloc float[E], score = stackalloc float[E];
            for (int t = 0; t < T; t++)
            {
                var lg = logits.AsSpan(t * E, E);
                TensorPrimitives.Sigmoid(lg, prob);
                if (lateRouterDelta is not null) TensorPrimitives.Add(prob, lateRouterDelta.AsSpan(t * E, E), prob);
                if (_n.RouterBiasOnLogits) TensorPrimitives.Add(lg, bias, score);
                else TensorPrimitives.Add(prob, bias, score);
                var idx = selExpert.AsSpan(t * K, K);
                SelectTopK(score, K, idx);
                float sum = 0f;
                for (int i = 0; i < K; i++) sum += prob[idx[i]];
                float div = _n.ExpertWeightsNorm ? MathF.Max(sum, NemoChonkConfig.WeightSumFloor) : 1f;
                for (int i = 0; i < K; i++) selWeight[t * K + i] = prob[idx[i]] / div * _n.ExpertWeightsScale;
            }

            GemmSite(blk.LatentDown, NemoChonkLoraSites.LatentDown, blk.Index, routed.AsSpan(0, T * H), x0, T);
            Array.Clear(latOut, 0, T * lat);
            ExecuteExperts(blk, x0, latOut, selExpert, selWeight, T, K, E, lat, blk.ExpertFf);
            if (Mutant != NemoChonkModelMutant.NoRoutedNorm)
            {
                var rn = F(blk.RoutedNorm, lat);
                for (int t = 0; t < T; t++) RmsNorm.Execute(latOut.AsSpan(t * lat, lat), rn, _rmsEps, latOut.AsSpan(t * lat, lat));
            }
            GemmSite(blk.LatentUp, NemoChonkLoraSites.LatentUp, blk.Index, latOut.AsSpan(0, T * lat), up, T);

            int sff = blk.SharedUp.Out;
            float[] sh = pool.Rent(T * sff);
            try
            {
                GemmSite(blk.SharedUp, NemoChonkLoraSites.SharedUp, blk.Index, x.AsSpan(0, T * H), sh, T);
                NemoChonkOps.ReluClampSquared(sh.AsSpan(0, T * sff), NemoChonkConfig.ReluClamp);
                GemmSite(blk.SharedDown, NemoChonkLoraSites.SharedDown, blk.Index, sh.AsSpan(0, T * sff), y, T);
            }
            finally { pool.Return(sh); }
            TensorPrimitives.Add(y.AsSpan(0, T * H), up.AsSpan(0, T * H), y.AsSpan(0, T * H));
        }
        finally
        {
            pool.Return(logits); pool.Return(x0); pool.Return(latOut); pool.Return(up);
            ArrayPool<int>.Shared.Return(selExpert); pool.Return(selWeight);
        }
    }

    private void ExecuteExperts(Block blk, float[] x0, float[] outLat, int[] selExpert, float[] selWeight, int T, int K, int E, int lat, int ff)
    {
        // Bucket (token, slot) assignments by expert so each expert runs one batched GEMM over its tokens.
        int[] count = ArrayPool<int>.Shared.Rent(E + 1), cursor = ArrayPool<int>.Shared.Rent(E + 1);
        int[] tokenOf = ArrayPool<int>.Shared.Rent(T * K); float[] weightOf = ArrayPool<float>.Shared.Rent(T * K);
        try
        {
            Array.Clear(count, 0, E + 1);
            for (int i = 0; i < T * K; i++) count[selExpert[i] + 1]++;
            for (int e = 0; e < E; e++) count[e + 1] += count[e];
            Array.Copy(count, cursor, E + 1);
            for (int t = 0; t < T; t++)
                for (int i = 0; i < K; i++)
                {
                    int e = selExpert[t * K + i], at = cursor[e]++;
                    tokenOf[at] = t; weightOf[at] = selWeight[t * K + i];
                }
            for (int e = 0; e < E; e++)
            {
                int n = count[e + 1] - count[e], start = count[e];
                if (n == 0) continue;
                float[] xin = ArrayPool<float>.Shared.Rent(n * lat), h = ArrayPool<float>.Shared.Rent(n * ff), yo = ArrayPool<float>.Shared.Rent(n * lat);
                try
                {
                    for (int i = 0; i < n; i++) x0.AsSpan(tokenOf[start + i] * lat, lat).CopyTo(xin.AsSpan(i * lat, lat));
                    float[]? unweighted = null;
                    fixed (float* xp = xin, hp = h, yp = yo)
                    {
                        Gemm(blk.UpExps + (nint)(e * blk.UpExpertBytes), blk.UpQt, xp, hp, ff, lat, n, _pool);
                        if (LoraMutant != NemoChonkLoraMutant.UpDeltaAfterActivation) ExpertLora(blk.Index, e, up: true, xp, hp, n, lat, ff);
                        NemoChonkOps.ReluClampSquared(h.AsSpan(0, n * ff), NemoChonkConfig.ReluClamp);
                        if (LoraMutant == NemoChonkLoraMutant.UpDeltaAfterActivation) ExpertLora(blk.Index, e, up: true, xp, hp, n, lat, ff);
                        Gemm(blk.DownExps + (nint)(e * blk.DownExpertBytes), blk.DownQt, hp, yp, lat, ff, n, _pool);
                        if (LoraMutant == NemoChonkLoraMutant.ExpertDeltaUnweighted && _lora is not null)
                        {
                            unweighted = new float[n * lat];
                            fixed (float* dp = unweighted) ExpertLora(blk.Index, e, up: false, hp, dp, n, ff, lat);
                        }
                        else ExpertLora(blk.Index, e, up: false, hp, yp, n, ff, lat);
                    }
                    for (int i = 0; i < n; i++)
                    {
                        TensorPrimitives.MultiplyAdd(yo.AsSpan(i * lat, lat), weightOf[start + i], outLat.AsSpan(tokenOf[start + i] * lat, lat), outLat.AsSpan(tokenOf[start + i] * lat, lat));
                        if (unweighted is not null)   // test-only mutant: the down delta joins without the routing weight
                            TensorPrimitives.Add(unweighted.AsSpan(i * lat, lat), outLat.AsSpan(tokenOf[start + i] * lat, lat), outLat.AsSpan(tokenOf[start + i] * lat, lat));
                    }
                }
                finally { ArrayPool<float>.Shared.Return(xin); ArrayPool<float>.Shared.Return(h); ArrayPool<float>.Shared.Return(yo); }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(count); ArrayPool<int>.Shared.Return(cursor);
            ArrayPool<int>.Shared.Return(tokenOf); ArrayPool<float>.Shared.Return(weightOf);
        }
    }

    /// <summary>Indices of the <paramref name="k"/> largest values, descending; ties resolve to the lower index.</summary>
    private static void SelectTopK(ReadOnlySpan<float> v, int k, Span<int> idx)
    {
        Span<float> best = stackalloc float[k];
        int filled = 0;
        for (int e = 0; e < v.Length; e++)
        {
            float s = v[e];
            if (filled == k && s <= best[k - 1]) continue;
            int pos = filled < k ? filled++ : k - 1;
            while (pos > 0 && best[pos - 1] < s) { best[pos] = best[pos - 1]; idx[pos] = idx[pos - 1]; pos--; }
            best[pos] = s; idx[pos] = e;
        }
    }

    // ───────────────────────────── lifetime ─────────────────────────────

    /// <inheritdoc/>
    public void Dispose()
    {
        CpuKernelScratch.Trim(null);
        _doraCache?.Dispose();
        _pool?.Dispose();
        _defaultState.Dispose();
        GC.SuppressFinalize(this);
    }
}

/// <summary>Deliberately wrong model-level behaviour for the #2466 discriminating tests (see <see cref="NemoChonkTransformerModel.Mutant"/>).</summary>
internal enum NemoChonkModelMutant
{
    /// <summary>Correct behaviour.</summary>
    None,
    /// <summary>The hyper-connection mix applied transposed (<c>mix[k * 3 + i]</c>). Inert on the released weights: the converter writes a diagonal mix.</summary>
    HcMixTransposed,
    /// <summary>The MoE routing read taken after the mixer writes instead of before.</summary>
    MoeReadAfterMixer,
    /// <summary>No RMSNorm (<c>ffn_routed_norm</c>) on the weighted expert sum.</summary>
    NoRoutedNorm,
    /// <summary>The indexer LayerNorms without their bias.</summary>
    IndexerNormNoBias,

    /// <summary>Dense attention everywhere: the indexer's top-k selection is skipped.</summary>
    IndexerOff,
}
