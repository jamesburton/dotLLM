using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using NativeMemory = System.Runtime.InteropServices.NativeMemory;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using DotLLM.Models.Gguf;

namespace DotLLM.Models.Architectures;

/// <summary>
/// BERT-class bidirectional encoder (<c>bert</c>, <c>nomic-bert</c>) on the CPU backend (issue #739).
/// </summary>
/// <remarks>
/// <para>Graph follows llama.cpp <c>src/models/bert.cpp</c> step for step (that file is the oracle):</para>
/// <list type="number">
///   <item><description>Embedding: token row + <c>token_types</c> row 0 (type ids are hard-wired to zero)
///     + (<c>bert</c> only) <c>position_embd[pos]</c>, then LayerNorm with weight and bias.</description></item>
///   <item><description>Per layer (post-LN): Q/K/V projection (fused <c>attn_qkv</c> or separate, optional
///     biases), RoPE NeoX on Q/K for <c>nomic-bert</c>, bidirectional SDPA at <c>1/sqrt(head_dim)</c>,
///     output projection (+bias), residual add, <c>attn_output_norm</c>; FFN (<c>bert</c>: up+bias, GELU,
///     down+bias; <c>nomic-bert</c>: <c>down(silu(gate(x)) * up(x))</c>), residual add,
///     <c>layer_output_norm</c>.</description></item>
///   <item><description>No final norm: the last layer's output is the hidden state pooled by
///     <c>EmbeddingPooler</c> (<c>result_embd</c> in llama.cpp).</description></item>
/// </list>
/// <para>This is an <b>embedding-only</b> model: <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int)"/>
/// throws, there is no LM head, no KV cache and no sampler.</para>
/// </remarks>
public sealed unsafe class BertEncoderModel : IModel, IEmbeddingModel
{
    private readonly GgufFile _gguf;
    private readonly Layer[] _layers;
    private readonly nint _tokenEmbd;
    private readonly QuantizationType _tokenEmbdQt;
    private readonly nint _typeEmbd;           // row 0 only; 0 when absent
    private readonly QuantizationType _typeEmbdQt;
    private readonly nint _posEmbd;            // bert only
    private readonly QuantizationType _posEmbdQt;
    private readonly int _posRows;
    private readonly float[] _embNormW;
    private readonly float[] _embNormB;
    private readonly float _eps;
    private readonly bool _nomic;     // RoPE instead of absolute positions (nomic-bert, nomic-bert-moe)
    private readonly bool _swiglu;    // nomic-bert only: down(silu(gate(x)) * up(x))
    private readonly ComputeThreadPool? _pool;
    private readonly float[]? _ropeCos;
    private readonly float[]? _ropeSin;
    private readonly int _ropeRows;
    private bool _disposed;

    /// <summary>True on a batch worker thread running one whole sequence single-threaded (#1405): any use of the compute pool
    /// from such a thread would be a nested Dispatch on a pool that is already dispatching.</summary>
    [ThreadStatic] private static bool t_serial;

    /// <summary>The pool a batch worker uses for its own sequence (<c>null</c> = single-threaded). Only meaningful while <see cref="t_serial"/>.</summary>
    [ThreadStatic] private static ComputeThreadPool? t_ownPool;

    /// <summary>The pool kernels may dispatch on: the batch worker's private pool (or none) on a batch worker, else the model pool.</summary>
    private ComputeThreadPool? ActivePool => t_serial ? t_ownPool : _pool;

    // Sub-pools for batches smaller than the thread count: G concurrent sequences of T threads each. Keyed by T.
    private readonly Dictionary<int, ComputeThreadPool[]> _subPools = new();

    /// <summary>Minimum batch size for one-sequence-per-core execution; below it a batch runs sequentially on the pooled kernels.
    /// Env <c>DOTLLM_EMBED_PAR_MIN</c> overrides (benchmarking).</summary>
    internal static int ParallelBatchMin { get; set; } = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_EMBED_PAR_MIN"), out int v) ? v : 2;

    /// <summary>Optional per-stage wall-clock accumulator (#1369). Null (the default) costs one null check per stage.</summary>
    internal static EncoderStageProfile? StageProfile { get; set; }

    /// <summary>Test seam: erf-exact GELU instead of llama.cpp's tanh approximation.</summary>
    internal static bool UseErfGelu { get; set; }

    /// <summary>Test/bench seam (#1403): run the old serial scalar <c>MathF.Tanh</c> GELU instead of the vectorised kernel.</summary>
    internal static bool UseLegacyGelu { get; set; }
    /// <summary>Test/bench seam (#1402): run the old single-threaded attention call instead of the parallel kernel.</summary>
    internal static bool UseLegacyAttention { get; set; }

    /// <summary>Test seam: skip Q8 activation quantisation for quantized weights (dequantize-and-dot with F32 activations).</summary>
    internal static bool ForceF32Activations { get; set; }

    private sealed class Proj
    {
        public nint Weight;
        public QuantizationType Qt;
        public int M;   // output dim
        public int K;   // input dim
        public float[]? Bias;
    }

    private sealed class MoeFfn
    {
        public required Proj Router;        // [n_embd -> n_expert], F32
        public required nint UpBank;        // n_expert x [n_embd -> n_ff]
        public required nint DownBank;      // n_expert x [n_ff -> n_embd]
        public required QuantizationType UpQt, DownQt;
        public required int NumExperts, TopK, Ff;
        public float[]? Bias;               // HF NomicExperts.bias (absent from llama.cpp's GGUFs, see docs/EMBEDDINGS.md)
    }

    private sealed class Layer
    {
        public Proj? Qkv, Q, K, V, O, Up, Gate, Down;
        /// <summary>Sparse GELU MoE FFN (nomic-bert-moe odd layers); replaces Up/Down.</summary>
        public MoeFfn? Moe;
        public required float[] AttnNormW, AttnNormB, OutNormW, OutNormB;
    }

    /// <inheritdoc/>
    public ModelConfig Config { get; }

    /// <inheritdoc/>
    public long ComputeMemoryBytes => 0;

    /// <inheritdoc/>
    public PoolingType? DeclaredPoolingType => Config.PoolingType;

    /// <inheritdoc/>
    public bool AppendsEosForLastPooling => false;

    private BertEncoderModel(
        GgufFile gguf, ModelConfig config, Layer[] layers,
        nint tokenEmbd, QuantizationType tokenEmbdQt,
        nint typeEmbd, QuantizationType typeEmbdQt,
        nint posEmbd, QuantizationType posEmbdQt, int posRows,
        float[] embNormW, float[] embNormB, ComputeThreadPool? pool,
        float[]? ropeCos, float[]? ropeSin, int ropeRows)
    {
        _gguf = gguf;
        Config = config;
        _layers = layers;
        _tokenEmbd = tokenEmbd; _tokenEmbdQt = tokenEmbdQt;
        _typeEmbd = typeEmbd; _typeEmbdQt = typeEmbdQt;
        _posEmbd = posEmbd; _posEmbdQt = posEmbdQt; _posRows = posRows;
        _embNormW = embNormW; _embNormB = embNormB;
        _eps = config.NormEpsilon;
        _nomic = config.Architecture is Architecture.NomicBert or Architecture.NomicBertMoe;
        _swiglu = config.Architecture == Architecture.NomicBert;
        _pool = pool;
        _ropeCos = ropeCos; _ropeSin = ropeSin; _ropeRows = ropeRows;
    }

    /// <summary>Loads a <c>bert</c> / <c>nomic-bert</c> GGUF onto the CPU backend.</summary>
    public static BertEncoderModel LoadFromGguf(GgufFile gguf, ModelConfig config, ThreadingConfig? threading = null)
    {
        ArgumentNullException.ThrowIfNull(gguf);
        if (config.Architecture is not (Architecture.Bert or Architecture.NomicBert or Architecture.NomicBertMoe))
            throw new ArgumentException($"BertEncoderModel requires Architecture.Bert/NomicBert/NomicBertMoe, got {config.Architecture}.", nameof(config));

        var dataBase = new GgufDataBase(gguf);
        var t = gguf.TensorsByName;
        Nvfp4Support.RejectUnappliedScales(t, consumedScales: null, "The BERT encoder loader"); // #1038
        int h = config.HiddenSize;
        bool nomic = config.Architecture is Architecture.NomicBert or Architecture.NomicBertMoe;
        bool swiglu = config.Architecture == Architecture.NomicBert;

        GgufTensorDescriptor Req(string name)
            => t.TryGetValue(name, out var d) ? d
               : throw new InvalidDataException($"BERT GGUF is missing required tensor '{name}'.");

        float[] Vec(string name, int n)
        {
            var d = Req(name);
            var r = new float[n];
            Dequantize.ToFloat32(dataBase.Of(d), n, d.QuantizationType, r);
            return r;
        }

        float[]? OptVec(string name, int n) => t.ContainsKey(name) ? Vec(name, n) : null;

        Proj? OptProj(string weight, string? bias)
        {
            if (!t.TryGetValue(weight, out var d)) return null;
            int k = d.Shape[0], m = d.Shape[1];
            return new Proj
            {
                Weight = dataBase.Of(d),
                Qt = d.QuantizationType,
                K = k,
                M = m,
                Bias = bias is not null ? OptVec(bias, m) : null,
            };
        }

        Proj ReqProj(string weight, string? bias)
            => OptProj(weight, bias) ?? throw new InvalidDataException($"BERT GGUF is missing required tensor '{weight}'.");

        var tokDesc = Req("token_embd.weight");
        if (tokDesc.Shape[0] != h)
            throw new InvalidDataException($"token_embd.weight row width {tokDesc.Shape[0]} != hidden size {h}.");

        nint typePtr = 0; var typeQt = QuantizationType.F32;
        if (t.TryGetValue("token_types.weight", out var typeDesc))
        {
            typePtr = dataBase.Of(typeDesc);
            typeQt = typeDesc.QuantizationType;
        }

        nint posPtr = 0; var posQt = QuantizationType.F32; int posRows = 0;
        if (!nomic)
        {
            var posDesc = Req("position_embd.weight");
            posPtr = dataBase.Of(posDesc);
            posQt = posDesc.QuantizationType;
            posRows = posDesc.Shape[1];
        }

        var layers = new Layer[config.NumLayers];
        for (int i = 0; i < layers.Length; i++)
        {
            string p = $"blk.{i}.";
            var l = new Layer
            {
                AttnNormW = Vec(p + "attn_output_norm.weight", h),
                AttnNormB = Vec(p + "attn_output_norm.bias", h),
                OutNormW = Vec(p + "layer_output_norm.weight", h),
                OutNormB = Vec(p + "layer_output_norm.bias", h),
                O = ReqProj(p + "attn_output.weight", p + "attn_output.bias"),
                Gate = OptProj(p + "ffn_gate.weight", null),
            };
            if (t.TryGetValue(p + "ffn_up_exps.weight", out var upExps))
            {
                // nomic-bert-moe sparse layer: 3-D expert banks [K, M, E] + F32 router [n_embd, E].
                var downExps = Req(p + "ffn_down_exps.weight");
                int experts = upExps.Shape[2];
                if (config.Moe is not { } moe || experts != moe.NumExperts || downExps.Shape[2] != experts)
                    throw new InvalidDataException($"nomic-bert-moe layer {i}: expert bank has {experts} experts, config says {config.Moe?.NumExperts}.");
                l.Moe = new MoeFfn
                {
                    Router = ReqProj(p + "ffn_gate_inp.weight", null),
                    UpBank = dataBase.Of(upExps), UpQt = upExps.QuantizationType,
                    DownBank = dataBase.Of(downExps), DownQt = downExps.QuantizationType,
                    NumExperts = experts, TopK = moe.NumExpertsPerTok, Ff = upExps.Shape[1],
                    Bias = OptVec(p + "ffn_down_exps.bias", h),
                };
            }
            else
            {
                l.Up = ReqProj(p + "ffn_up.weight", p + "ffn_up.bias");
                l.Down = ReqProj(p + "ffn_down.weight", p + "ffn_down.bias");
            }
            l.Qkv = OptProj(p + "attn_qkv.weight", p + "attn_qkv.bias");
            if (l.Qkv is null)
            {
                l.Q = ReqProj(p + "attn_q.weight", p + "attn_q.bias");
                l.K = ReqProj(p + "attn_k.weight", p + "attn_k.bias");
                l.V = ReqProj(p + "attn_v.weight", p + "attn_v.bias");
            }
            if (swiglu && l.Gate is null)
                throw new InvalidDataException($"nomic-bert layer {i} is missing ffn_gate.weight (SwiGLU).");
            layers[i] = l;
        }

        float[]? cos = null, sin = null; int ropeRows = 0;
        if (nomic)
        {
            var rope = config.RoPEConfig ?? throw new InvalidDataException("nomic-bert config has no RoPE configuration.");
            ropeRows = config.MaxSequenceLength;
            int half = config.HeadDim / 2;
            cos = new float[ropeRows * half];
            sin = new float[ropeRows * half];
            RoPE.PrecomputeFrequencyTable(ropeRows, config.HeadDim, rope.Theta, cos, sin);
        }

        ComputeThreadPool? pool = null;
        if (threading is { IsParallel: true } th)
            pool = new ComputeThreadPool(th.EffectiveThreadCount, topology: null, th);

        return new BertEncoderModel(
            gguf, config, layers,
            dataBase.Of(tokDesc), tokDesc.QuantizationType,
            typePtr, typeQt, posPtr, posQt, posRows,
            Vec("token_embd_norm.weight", h), Vec("token_embd_norm.bias", h), pool,
            cos, sin, ropeRows);
    }

    // ───────────────────────────── IModel: embedding-only ─────────────────────────────

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => throw NoLmHead();

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
        => throw NoLmHead();

    /// <inheritdoc/>
    /// <remarks>An encoder has no LM head: the adapter-aware logits forward throws like every other overload. The adapter is applied by the embedding forwards (<see cref="ForwardHidden(ReadOnlySpan{int}, ReadOnlySpan{int}, int, ILoraAdapter?)"/>).</remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => throw NoLmHead();

    /// <inheritdoc/>
    /// <remarks>Applies a runtime adapter (never merged) at the attention q/k/v/o linears and the dense FFN up/down (and gate) linears (#2163).</remarks>
    public bool SupportsRuntimeLora => true;

    private ILoraAdapter? _sitesValidated;

    /// <inheritdoc/>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        DotLLM.Core.Lora.LoraDora.RequireNone(adapter, GetType().Name);   // #2171: the encoder delta kernels have no per-output magnitude scale
        if (ReferenceEquals(adapter, _sitesValidated)) return;
        int h = Config.HiddenSize, ff = Config.IntermediateSize;
        EncoderLoraAdmission.RequireAcceptable(adapter, nameof(BertEncoderModel), _layers.Length, (layer, proj) =>
        {
            var l = _layers[layer];
            return proj switch
            {
                "q_proj" or "k_proj" or "v_proj" or "o_proj" => (h, h),
                "up_proj" when l.Moe is null => (h, ff),
                "down_proj" when l.Moe is null => (ff, h),
                "gate_proj" when l.Moe is null && _swiglu => (h, ff),
                _ => null,
            };
        }, ModelSiteSupport.EmbeddingOnly, Config.VocabSize, h);   // the word-embedding site (#2334); an encoder has no LM head
        _sitesValidated = adapter;
    }

    private static void Prewarm(ILoraAdapter adapter) => LoraStage2.PrewarmAdapter(LoraAdapter.AsConcrete(adapter));

    /// <summary>Test seam (#2163): a deliberate defect applied to the adapter hooks; every one must make the adapter tests fail.</summary>
    internal enum LoraMutant
    {
        /// <summary>The real behaviour.</summary>
        None,
        /// <summary>Drops the q / k / v deltas.</summary>
        SkipQkv,
        /// <summary>Drops the attention output projection delta.</summary>
        SkipOutProj,
        /// <summary>Drops every FFN delta.</summary>
        SkipFfn,
        /// <summary>Applies the neighbouring layer's delta (<c>layer ^ 1</c>).</summary>
        WrongLayer,
        /// <summary>Applies the k factors where q is called for (and vice versa).</summary>
        SwapQk,
    }

    /// <summary>Test seam: the active mutant (default none). Per instance, so parallel tests do not collide.</summary>
    internal LoraMutant Mut { get; set; }

    /// <summary><c>y += (alpha / rank) (x B) A</c> when <paramref name="adapter"/> targets (<paramref name="layer"/>, <paramref name="proj"/>).</summary>
    private void Delta(ILoraAdapter? adapter, int layer, string proj, float* x, float* y, int n, int inDim, int outDim)
    {
        if (adapter is null) return;
        switch (Mut)
        {
            case LoraMutant.SkipQkv when proj is "q_proj" or "k_proj" or "v_proj": return;
            case LoraMutant.SkipOutProj when proj == "o_proj": return;
            case LoraMutant.SkipFfn when proj is "gate_proj" or "up_proj" or "down_proj": return;
            case LoraMutant.WrongLayer: layer ^= 1; break;
            case LoraMutant.SwapQk when proj == "q_proj": proj = "k_proj"; break;
            case LoraMutant.SwapQk when proj == "k_proj": proj = "q_proj"; break;
        }
        LoraProjection.Apply(adapter, layer, proj, x, y, n, inDim, outDim, ActivePool);
    }

    private NotSupportedException NoLmHead() => new(
        $"{Config.Architecture} is an embedding-only encoder: it has no LM head, KV cache or sampler. "
        + "Use POST /v1/embeddings or `dotllm embed`.");

    // ───────────────────────────── forward ─────────────────────────────

    /// <inheritdoc/>
    public ITensor ForwardHidden(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => ForwardHiddenCore(tokenIds, positions, deviceId, null);

    /// <inheritdoc/>
    public ITensor ForwardHidden(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, ILoraAdapter? adapter)
    {
        if (adapter is not null) { RequireAdapterAcceptable(adapter); Prewarm(adapter); }
        return ForwardHiddenCore(tokenIds, positions, deviceId, adapter);
    }

    private ITensor ForwardHiddenCore(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, ILoraAdapter? adapter)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int n = tokenIds.Length;
        if (n == 0) throw new ArgumentException("Empty token sequence.", nameof(tokenIds));
        if (positions.Length != n) throw new ArgumentException("positions and tokenIds must have equal length.", nameof(positions));
        if (n > Config.MaxSequenceLength)
            throw new ArgumentException($"Sequence of {n} tokens exceeds the model's context length {Config.MaxSequenceLength}.", nameof(tokenIds));

        int h = Config.HiddenSize, ff = Config.IntermediateSize;
        int nh = Config.NumAttentionHeads, hd = Config.HeadDim;

        float* x = Alloc((long)n * h);
        float* qkv = Alloc((long)n * 3 * h);
        float* q = Alloc((long)n * h);
        float* k = Alloc((long)n * h);
        float* v = Alloc((long)n * h);
        float* attn = Alloc((long)n * h);
        float* tmp = Alloc((long)n * h);
        float* up = Alloc((long)n * ff);
        float* gate = _swiglu ? Alloc((long)n * ff) : null;
        try
        {
            var prof = t_serial ? null : StageProfile;
            prof?.Begin();
            Embed(tokenIds, positions, x, h, adapter);
            prof?.Mark(EncoderStage.Embed);

            var posSpan = positions;
            for (int li = 0; li < _layers.Length; li++)
            {
                var l = _layers[li];

                // ── attention ──
                if (l.Qkv is not null)
                {
                    Gemm(l.Qkv, x, qkv, n);
                    AddBias(l.Qkv.Bias, qkv, n, l.Qkv.M);
                    for (int t = 0; t < n; t++)
                    {
                        float* row = qkv + (long)t * 3 * h;
                        new ReadOnlySpan<float>(row, h).CopyTo(new Span<float>(q + (long)t * h, h));
                        new ReadOnlySpan<float>(row + h, h).CopyTo(new Span<float>(k + (long)t * h, h));
                        new ReadOnlySpan<float>(row + 2 * h, h).CopyTo(new Span<float>(v + (long)t * h, h));
                    }
                    // The adapter is stored per q / k / v (a fused Wqkv adapter is split at load), added to the split buffers.
                    Delta(adapter, li, "q_proj", x, q, n, h, h);
                    Delta(adapter, li, "k_proj", x, k, n, h, h);
                    Delta(adapter, li, "v_proj", x, v, n, h, h);
                }
                else
                {
                    Gemm(l.Q!, x, q, n); AddBias(l.Q!.Bias, q, n, h); Delta(adapter, li, "q_proj", x, q, n, h, h);
                    Gemm(l.K!, x, k, n); AddBias(l.K!.Bias, k, n, h); Delta(adapter, li, "k_proj", x, k, n, h, h);
                    Gemm(l.V!, x, v, n); AddBias(l.V!.Bias, v, n, h); Delta(adapter, li, "v_proj", x, v, n, h, h);
                }

                prof?.Mark(EncoderStage.QkvProj);
                if (_nomic)
                {
                    for (int t = 0; t < n; t++)
                        if ((uint)posSpan[t] >= (uint)_ropeRows)
                            throw new ArgumentOutOfRangeException(nameof(positions), $"Position {posSpan[t]} exceeds the RoPE table ({_ropeRows}).");
                    RoPE.Execute(new Span<float>(q, n * h), new Span<float>(k, n * h), posSpan,
                        nh, nh, hd, Config.RoPEConfig!.Value.DimensionCount, _ropeCos, _ropeSin, RoPEType.NeoX);
                }

                prof?.Mark(EncoderStage.Rope);
                if (UseLegacyAttention)
                    Attention.Execute(
                        new ReadOnlySpan<float>(q, n * h), new ReadOnlySpan<float>(k, n * h), new ReadOnlySpan<float>(v, n * h),
                        new Span<float>(attn, n * h),
                        n, n, nh, nh, hd, 0, 1.0f / MathF.Sqrt(hd), default, null, 0f,
                        AttentionMaskMode.Bidirectional, 0, default);
                else
                    Attention.ExecuteBidirectional(q, k, v, attn, n, nh, hd, 1.0f / MathF.Sqrt(hd), ActivePool);

                prof?.Mark(EncoderStage.Attention);
                Gemm(l.O!, attn, tmp, n);
                AddBias(l.O!.Bias, tmp, n, h);
                Delta(adapter, li, "o_proj", attn, tmp, n, h, h);
                // residual + post-attention LayerNorm
                TensorPrimitives.Add(new ReadOnlySpan<float>(tmp, n * h), new ReadOnlySpan<float>(x, n * h), new Span<float>(tmp, n * h));
                prof?.Mark(EncoderStage.OutProj);
                LayerNorm(tmp, l.AttnNormW, l.AttnNormB, x, n, h);   // x := LN(attn_out + x_in)... see below

                // x now holds ffn_inp; keep a copy in tmp for the FFN residual.
                new ReadOnlySpan<float>(x, n * h).CopyTo(new Span<float>(tmp, n * h));

                prof?.Mark(EncoderStage.Ln1);
                // ── FFN ──
                if (l.Moe is not null)
                {
                    MoeForward(l.Moe, x, attn, n, h);
                    prof?.Mark(EncoderStage.FfnDown);
                    TensorPrimitives.Add(new ReadOnlySpan<float>(attn, n * h), new ReadOnlySpan<float>(tmp, n * h), new Span<float>(attn, n * h));
                    LayerNorm(attn, l.OutNormW, l.OutNormB, x, n, h);
                    prof?.Mark(EncoderStage.Ln2);
                    continue;
                }
                if (_swiglu)
                {
                    Gemm(l.Gate!, x, gate, n);
                    Delta(adapter, li, "gate_proj", x, gate, n, h, ff);
                    Gemm(l.Up!, x, up, n);
                    Delta(adapter, li, "up_proj", x, up, n, h, ff);
                    prof?.Mark(EncoderStage.FfnUp);
                    SiLu.Execute(new ReadOnlySpan<float>(gate, n * ff), new Span<float>(gate, n * ff));
                    TensorPrimitives.Multiply(new ReadOnlySpan<float>(gate, n * ff), new ReadOnlySpan<float>(up, n * ff), new Span<float>(up, n * ff));
                }
                else
                {
                    Gemm(l.Up!, x, up, n);
                    AddBias(l.Up!.Bias, up, n, ff);
                    Delta(adapter, li, "up_proj", x, up, n, h, ff);
                    prof?.Mark(EncoderStage.FfnUp);
                    Gelu(up, n * ff);
                }
                prof?.Mark(EncoderStage.Act);

                Gemm(l.Down!, up, attn, n);          // reuse attn as the FFN output buffer
                AddBias(l.Down!.Bias, attn, n, h);
                Delta(adapter, li, "down_proj", up, attn, n, ff, h);
                TensorPrimitives.Add(new ReadOnlySpan<float>(attn, n * h), new ReadOnlySpan<float>(tmp, n * h), new Span<float>(attn, n * h));
                prof?.Mark(EncoderStage.FfnDown);
                LayerNorm(attn, l.OutNormW, l.OutNormB, x, n, h);
                prof?.Mark(EncoderStage.Ln2);
            }

            var result = UnmanagedTensor.Allocate(new TensorShape(n, h), DType.Float32, deviceId);
            new ReadOnlySpan<float>(x, n * h).CopyTo(new Span<float>((void*)result.DataPointer, n * h));
            return result;
        }
        finally
        {
            Free(x); Free(qkv); Free(q); Free(k); Free(v); Free(attn); Free(tmp); Free(up); Free(gate);
        }
    }

    /// <inheritdoc/>
    public void ForwardHiddenBatch(IReadOnlyList<int[]> sequences, IEmbeddingModel.HiddenStateConsumer consume, int deviceId)
        => ForwardHiddenBatch(sequences, consume, deviceId, null);

    /// <inheritdoc/>
    public void ForwardHiddenBatch(IReadOnlyList<int[]> sequences, IEmbeddingModel.HiddenStateConsumer consume, int deviceId, ILoraAdapter? adapter)
    {
        ArgumentNullException.ThrowIfNull(sequences);
        if (adapter is not null) { RequireAdapterAcceptable(adapter); Prewarm(adapter); }   // the lazy transposed-A cache is built once here, not raced by the batch workers
        ArgumentNullException.ThrowIfNull(consume);
        ObjectDisposedException.ThrowIf(_disposed, this);
        int count = sequences.Count;
        var pool = _pool;
        if (pool is null || count < ParallelBatchMin)
        {
            for (int i = 0; i < count; i++)
            {
                int[] tokens = sequences[i];
                var positions = new int[tokens.Length];
                for (int p = 0; p < positions.Length; p++) positions[p] = p;
                using var hidden = ForwardHiddenCore(tokens, positions, deviceId, adapter);
                consume(i, new ReadOnlySpan<float>((void*)hidden.DataPointer, tokens.Length * Config.HiddenSize));
            }
            return;
        }

        // Longest first: the shortest sequences fill the tail, so no worker idles behind one long document.
        var order = new int[count];
        for (int i = 0; i < count; i++) order[i] = i;
        Array.Sort(order, (a, b) => sequences[b].Length.CompareTo(sequences[a].Length));

        // Threads per sequence: all cores for a lone sequence, one for a large batch, an even split in between.
        int total = pool.ThreadCount;
        int perSeq = Math.Max(1, total / count);
        int groups = Math.Min(count, total / perSeq);
        var subPools = perSeq > 1 ? GetSubPools(perSeq, groups) : null;

        var state = new BatchState(this, sequences, consume, order, deviceId) { Adapter = adapter, SubPools = subPools, Groups = groups };
        var handle = System.Runtime.InteropServices.GCHandle.Alloc(state);
        try
        {
            var ctx = new BatchCtx { State = System.Runtime.InteropServices.GCHandle.ToIntPtr(handle) };
            pool.Dispatch((nint)(&ctx), &BatchWorker);
        }
        finally { handle.Free(); }
        state.Error?.Throw();
    }

    private sealed class BatchState(BertEncoderModel model, IReadOnlyList<int[]> seqs, IEmbeddingModel.HiddenStateConsumer consume, int[] order, int deviceId)
    {
        public readonly BertEncoderModel Model = model;
        public readonly IReadOnlyList<int[]> Seqs = seqs;
        public readonly IEmbeddingModel.HiddenStateConsumer Consume = consume;
        public readonly int[] Order = order;
        public readonly int DeviceId = deviceId;
        public ComputeThreadPool[]? SubPools;
        public int Groups;
        public ILoraAdapter? Adapter;
        public int Next = -1;
        public System.Runtime.ExceptionServices.ExceptionDispatchInfo? Error;
    }

    private struct BatchCtx { public nint State; }

    private static void BatchWorker(nint ctxPtr, int threadIdx, int threadCount)
    {
        var st = (BatchState)System.Runtime.InteropServices.GCHandle.FromIntPtr(((BatchCtx*)ctxPtr)->State).Target!;
        if (threadIdx >= st.Groups) return;
        t_serial = true;
        t_ownPool = st.SubPools?[threadIdx];
        try
        {
            while (Volatile.Read(ref st.Error) is null)
            {
                int slot = Interlocked.Increment(ref st.Next);
                if (slot >= st.Order.Length) break;
                int idx = st.Order[slot];
                var tokens = st.Seqs[idx];
                try
                {
                    var positions = new int[tokens.Length];
                    for (int p = 0; p < positions.Length; p++) positions[p] = p;
                    using var hidden = st.Model.ForwardHiddenCore(tokens, positions, st.DeviceId, st.Adapter);
                    st.Consume(idx, new ReadOnlySpan<float>((void*)hidden.DataPointer, tokens.Length * st.Model.Config.HiddenSize));
                }
                catch (Exception ex)
                {
                    Interlocked.CompareExchange(ref st.Error, System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(ex), null);
                }
            }
        }
        finally { t_serial = false; t_ownPool = null; }
    }

    private ComputeThreadPool[] GetSubPools(int threadsPerSeq, int groups)
    {
        lock (_subPools)
        {
            if (_subPools.TryGetValue(threadsPerSeq, out var existing) && existing.Length >= groups) return existing;
            var made = new ComputeThreadPool[groups];
            int have = existing?.Length ?? 0;
            for (int i = 0; i < have && i < groups; i++) made[i] = existing![i];
            for (int i = have; i < groups; i++) made[i] = new ComputeThreadPool(threadsPerSeq);
            _subPools[threadsPerSeq] = made;
            return made;
        }
    }

    /// <summary>
    /// Sparse MoE FFN of <c>nomic-bert-moe</c> (llama.cpp <c>build_moe_ffn</c> with softmax gating, <c>norm_w = false</c>,
    /// no gate projection, GELU): <c>out[t] = sum over top-k experts e of p_t[e] * down_e(gelu(up_e(x_t)))</c>, where p_t is the
    /// softmax over ALL experts (the selected weights are not renormalised), plus the optional HF <c>experts.bias</c>.
    /// Tokens are grouped per expert so each expert runs one GEMM over its tokens.
    /// </summary>
    private void MoeForward(MoeFfn m, float* x, float* output, int n, int h)
    {
        int e = m.NumExperts, ff = m.Ff;
        float* logits = Alloc((long)n * e);
        var selExpert = new int[n * m.TopK];
        var selWeight = new float[n * m.TopK];
        try
        {
            Gemm(m.Router, x, logits, n);
            Span<float> p = stackalloc float[e];
            Span<int> idx = stackalloc int[e];
            for (int t = 0; t < n; t++)
            {
                var row = new ReadOnlySpan<float>(logits + (long)t * e, e);
                float max = float.NegativeInfinity;
                foreach (float v in row) max = MathF.Max(max, v);
                double sum = 0;
                for (int i = 0; i < e; i++) { p[i] = MathF.Exp(row[i] - max); sum += p[i]; idx[i] = i; }
                for (int i = 0; i < e; i++) p[i] = (float)(p[i] / sum);
                for (int k = 0; k < m.TopK; k++)   // partial selection sort, ties go to the lower expert id
                {
                    int best = k;
                    for (int i = k + 1; i < e; i++)
                        if (p[idx[i]] > p[idx[best]]) best = i;
                    (idx[k], idx[best]) = (idx[best], idx[k]);
                    selExpert[t * m.TopK + k] = idx[k];
                    selWeight[t * m.TopK + k] = p[idx[k]];
                }
            }
        }
        finally { Free(logits); }

        new Span<float>(output, n * h).Clear();
        long upExpertBytes = (long)ff * Dequantize.RowByteSize(h, m.UpQt);
        long downExpertBytes = (long)h * Dequantize.RowByteSize(ff, m.DownQt);
        var tokens = new List<int>(n);
        var slots = new List<int>(n);
        for (int ex = 0; ex < e; ex++)
        {
            tokens.Clear(); slots.Clear();
            for (int t = 0; t < n; t++)
                for (int k = 0; k < m.TopK; k++)
                    if (selExpert[t * m.TopK + k] == ex) { tokens.Add(t); slots.Add(t * m.TopK + k); }
            int cnt = tokens.Count;
            if (cnt == 0) continue;

            float* xin = Alloc((long)cnt * h);
            float* mid = Alloc((long)cnt * ff);
            float* eout = Alloc((long)cnt * h);
            try
            {
                for (int r = 0; r < cnt; r++)
                    new ReadOnlySpan<float>(x + (long)tokens[r] * h, h).CopyTo(new Span<float>(xin + (long)r * h, h));
                var up = new Proj { Weight = m.UpBank + (nint)(ex * upExpertBytes), Qt = m.UpQt, K = h, M = ff };
                var down = new Proj { Weight = m.DownBank + (nint)(ex * downExpertBytes), Qt = m.DownQt, K = ff, M = h };
                Gemm(up, xin, mid, cnt);
                Gelu(mid, cnt * ff);
                Gemm(down, mid, eout, cnt);
                for (int r = 0; r < cnt; r++)
                {
                    float w = selWeight[slots[r]];
                    var dst = new Span<float>(output + (long)tokens[r] * h, h);
                    TensorPrimitives.MultiplyAdd(new ReadOnlySpan<float>(eout + (long)r * h, h), w, dst, dst);
                }
            }
            finally { Free(xin); Free(mid); Free(eout); }
        }

        if (m.Bias is { } bias)
            for (int t = 0; t < n; t++)
                TensorPrimitives.Add(new ReadOnlySpan<float>(output + (long)t * h, h), bias, new Span<float>(output + (long)t * h, h));
    }

    private void Embed(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, float* x, int h, ILoraAdapter? adapter = null)
    {
        var typeRow = h <= 4096 ? stackalloc float[h] : new float[h];
        if (_typeEmbd != 0)
            Dequantize.ToFloat32(_typeEmbd, h, _typeEmbdQt, typeRow);
        else
            typeRow.Clear();

        var posRow = h <= 4096 ? stackalloc float[h] : new float[h];

        for (int t = 0; t < tokenIds.Length; t++)
        {
            int id = tokenIds[t];
            if ((uint)id >= (uint)Config.VocabSize)
                throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Token ID {id} at index {t} is out of range [0, {Config.VocabSize}).");

            var dst = new Span<float>(x + (long)t * h, h);
            long rowBytes = Dequantize.RowByteSize(h, _tokenEmbdQt);
            Dequantize.ToFloat32(_tokenEmbd + (nint)((long)id * rowBytes), h, _tokenEmbdQt, dst);
            // Embedding LoRA (#2334): peft wraps the word_embeddings module only, so the delta joins the WORD row before the token-type and position rows are added and the embedding LayerNorm runs.
            if (adapter is not null && LoraModelSites.Embedding(adapter) is { } ew) ModelSiteLora.AddEmbeddingRow(adapter, in ew, id, dst);
            TensorPrimitives.Add(dst, typeRow, dst);

            if (!_nomic)
            {
                int pos = positions[t];
                if ((uint)pos >= (uint)_posRows)
                    throw new ArgumentOutOfRangeException(nameof(positions), $"Position {pos} exceeds the position-embedding table ({_posRows} rows).");
                long pRowBytes = Dequantize.RowByteSize(h, _posEmbdQt);
                Dequantize.ToFloat32(_posEmbd + (nint)((long)pos * pRowBytes), h, _posEmbdQt, posRow);
                TensorPrimitives.Add(dst, posRow, dst);
            }
        }

        LayerNorm(x, _embNormW, _embNormB, x, tokenIds.Length, h);
    }

    // ───────────────────────────── ops ─────────────────────────────

    private static void AddBias(float[]? bias, float* data, int rows, int width)
    {
        if (bias is null) return;
        for (int t = 0; t < rows; t++)
        {
            var row = new Span<float>(data + (long)t * width, width);
            TensorPrimitives.Add(row, bias, row);
        }
    }

    /// <summary>
    /// <c>ggml_norm</c> + weight/bias: biased variance, <c>y = (x - mean) / sqrt(var + eps) * w + b</c>,
    /// sums accumulated in double. Safe when <paramref name="src"/> and <paramref name="dst"/> alias.
    /// </summary>
    private void LayerNorm(float* src, float[] w, float[] b, float* dst, int rows, int width)
    {
        for (int t = 0; t < rows; t++)
        {
            float* s = src + (long)t * width;
            float* d = dst + (long)t * width;
            double sum = 0;
            for (int i = 0; i < width; i++) sum += s[i];
            float mean = (float)(sum / width);
            double sq = 0;
            for (int i = 0; i < width; i++)
            {
                float c = s[i] - mean;
                sq += (double)c * c;
            }
            float scale = 1.0f / MathF.Sqrt((float)(sq / width) + _eps);
            for (int i = 0; i < width; i++)
                d[i] = (s[i] - mean) * scale * w[i] + b[i];
        }
    }

    private void Gelu(float* data, int count)
    {
        if (UseErfGelu)
        {
            for (int i = 0; i < count; i++)
                data[i] = 0.5f * data[i] * (1.0f + (float)Erf(data[i] * 0.70710678118654752440));
            return;
        }

        // ggml_gelu: tanh approximation (GELU_COEF_A = 0.044715, SQRT_2_OVER_PI). #1403: vectorised, split over ActivePool.
        if (!UseLegacyGelu)
        {
            DotLLM.Cpu.Kernels.Gelu.ExecuteTanh(data, count, ActivePool);
            return;
        }

        for (int i = 0; i < count; i++)
        {
            float x = data[i];
            data[i] = 0.5f * x * (1.0f + MathF.Tanh(0.79788456080286535588f * x * (1.0f + 0.044715f * x * x)));
        }
    }

    /// <summary>erf to ~1e-15 (W. J. Cody-style series / continued fraction split), used by the test seam only.</summary>
    private static double Erf(double x)
    {
        double ax = Math.Abs(x);
        if (ax < 2.5)
        {
            // Maclaurin series: erf(x) = 2/sqrt(pi) * sum (-1)^n x^(2n+1) / (n! (2n+1)).
            double term = ax, sum = ax, x2 = ax * ax;
            for (int n = 1; n < 200; n++)
            {
                term *= -x2 / n;
                double add = term / (2 * n + 1);
                sum += add;
                if (Math.Abs(add) < 1e-17) break;
            }
            double r = 1.1283791670955126 * sum;
            return x < 0 ? -r : r;
        }
        // Continued fraction for erfc.
        double f = 0;
        for (int k = 60; k >= 1; k--) f = k / 2.0 / (ax + f);
        double erfc = Math.Exp(-ax * ax) / (1.7724538509055159 * (ax + f));
        return x < 0 ? erfc - 1.0 : 1.0 - erfc;
    }

    private void Gemm(Proj p, float* input, float* output, int n)
    {
        var pool = ActivePool;
        nint weights = p.Weight;
        var qt = p.Qt;
        int m = p.M, k = p.K;
        if (ForceF32Activations && qt is not (QuantizationType.F32 or QuantizationType.F16))
        {
            MatMul.GemmDequantRows((byte*)weights, qt, input, output, m, k, n, pool: pool);
            return;
        }

        switch (qt)
        {
            case QuantizationType.F32: MatMul.GemmF32((float*)weights, input, output, m, k, n, pool); return;
            case QuantizationType.F16: MatMul.GemmF16(weights, input, output, m, k, n, pool); return;
            case QuantizationType.Q8_0: MatMul.GemmQ8_0((byte*)weights, input, output, m, k, n, pool, null); return;
            case QuantizationType.Q5_0: MatMul.GemmQ5_0((byte*)weights, input, output, m, k, n, pool, null); return;
            case QuantizationType.Q2_K: MatMul.GemmQ2_K((byte*)weights, input, output, m, k, n, pool, null); return;
            case QuantizationType.Q3_K: MatMul.GemmQ3_K((byte*)weights, input, output, m, k, n, pool, null); return;
            case QuantizationType.Q4_K: MatMul.GemmQ4_K((byte*)weights, input, output, m, k, n, pool, null); return;
            case QuantizationType.Q5_K: MatMul.GemmQ5_K((byte*)weights, input, output, m, k, n, pool, null); return;
            case QuantizationType.Q6_K: MatMul.GemmQ6_K((byte*)weights, input, output, m, k, n, pool, null); return;
            case QuantizationType.Q4_0:
            case QuantizationType.Q4_1:
            case QuantizationType.Q5_1:
            case QuantizationType.IQ4_NL:
                MatMul.GemmLegacyQuantOrDequant((byte*)weights, qt, input, output, m, k, n, pool, null); return;
            default:
                MatMul.GemmDequantRows((byte*)weights, qt, input, output, m, k, n, pool: pool); return;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float* Alloc(long floats) => (float*)NativeMemory.AlignedAlloc((nuint)(floats * sizeof(float)), 64);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Free(float* p)
    {
        if (p != null) NativeMemory.AlignedFree(p);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var set in _subPools.Values) foreach (var sp in set) sp.Dispose();
        _pool?.Dispose();
    }
}

/// <summary>Stages of one <see cref="BertEncoderModel"/> layer, for <see cref="EncoderStageProfile"/> (#1369).</summary>
internal enum EncoderStage { Embed, QkvProj, Rope, Attention, OutProj, Ln1, FfnUp, Act, FfnDown, Ln2, Count }

/// <summary>Accumulates wall-clock ticks per <see cref="EncoderStage"/>. Single-threaded caller; the encoder's own pool is joined before each Mark.</summary>
internal sealed class EncoderStageProfile
{
    /// <summary>Ticks (Stopwatch frequency) per stage.</summary>
    public readonly long[] Ticks = new long[(int)EncoderStage.Count];
    private long _last;

    /// <summary>Starts a forward pass.</summary>
    public void Begin() => _last = System.Diagnostics.Stopwatch.GetTimestamp();

    /// <summary>Attributes the time since the previous mark to <paramref name="stage"/>.</summary>
    public void Mark(EncoderStage stage)
    {
        long now = System.Diagnostics.Stopwatch.GetTimestamp();
        Ticks[(int)stage] += now - _last;
        _last = now;
    }
}
