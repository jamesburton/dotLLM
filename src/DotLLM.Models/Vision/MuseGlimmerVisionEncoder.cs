using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Vision;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;

namespace DotLLM.Models.Vision;

/// <summary>Deliberately wrong implementations used to prove the Muse Glimmer vision gates can fail (CLAUDE.md "Prove the Test Can Fail"). Test-only.</summary>
public enum MuseGlimmerVisionMutant
{
    /// <summary>The correct implementation.</summary>
    None,
    /// <summary>Window layers attend over the whole image (no block-diagonal windows).</summary>
    NoWindows,
    /// <summary>The global-layer pattern is shifted by one (layers 4, 8, ..., 48 and 49 instead of 3, 7, ..., 47 and 49).</summary>
    GlobalPatternOffByOne,
    /// <summary>The width and height RoPE positions drive the opposite halves of the head.</summary>
    RopeAxesSwapped,
    /// <summary>The position-embedding grid is read transposed.</summary>
    PosembTransposed,
    /// <summary>The pixel shuffle concatenates the four patches (spatial-outer) instead of interleaving channel-outer.</summary>
    ShuffleConcat,
    /// <summary>Only the first temporal patch kernel is applied.</summary>
    PatchW0Only,
    /// <summary>The second projector GELU is skipped.</summary>
    MissingSecondGelu,
    /// <summary><c>post_ln</c> is skipped.</summary>
    NoPostLn,
    /// <summary>RoPE rotates (i, i + n/2) pairs instead of adjacent pairs.</summary>
    RopeNeox,
    /// <summary>Tanh-approximate GELU instead of erf GELU.</summary>
    GeluTanh,
}

/// <summary>
/// CPU vision tower + projector of Muse Glimmer 1.5 (<c>mmproj-Muse-Glimmer-1.5-30B-INT4.gguf</c>, <c>general.architecture = clip</c>, projector <c>muse-glimmer-1.5</c>;
/// llama.cpp 79513e8 <c>tools/mtmd/models/muse-glimmer.cpp</c>; issue #2439, architecture notes in docs/MUSE_GLIMMER_VISION.md).
/// </summary>
/// <remarks>
/// <para>Graph: two temporal patch kernels (14x14x3, F32) summed + bilinear-resampled 32x32 position embeddings, window permutation, LayerNorm, 50 x (LN, QKV+bias, 2D RoPE on Q/K
/// (head 96: 48 dims by column, 48 by row), attention inside 32x32-patch windows (global on layers 3, 7, ..., 47, 49), o-proj+bias, residual, LN, up+bias, erf-GELU, down+bias, residual),
/// un-permute, post-LN, 2x2 channel-outer pixel shuffle, mm.0, erf-GELU, mm.1, erf-GELU, mm.2 (BF16, no biases).</para>
/// <para>Q4_1 and Q8_0 matrices are read in place (packed GEMMs, activations quantised to Q8_1 / Q8_0 like ggml's CPU backend); BF16 projector matrices through the BF16 GEMM;
/// activations are per-call F32 transients in native scratch; the stored output is F16 (<see cref="ImageEmbeddings"/>) and is the <b>pre-norm</b> projector output: the text model
/// applies its embedding RMS norm to image rows exactly as to token rows.</para>
/// </remarks>
public sealed unsafe class MuseGlimmerVisionEncoder : IImageEncoder
{
    private enum Wt { Q4_1, Q8_0, Bf16 }
    private readonly record struct Mat(nint Ptr, Wt Type, int In, int Out);

    private sealed class Block
    {
        public required nint Ln1W, Ln1B, Ln2W, Ln2B, QB, KB, VB, OB, UpB, DownB;
        public required Mat Q, K, V, O, Up, Down;
    }

    private const int P = MuseGlimmerImagePreprocessor.PatchSize;
    private const int Window = 32;          // patches per window side (pos_emb_height)
    private const int SparseFactor = 4;

    private readonly GgufFile _gguf;
    private readonly bool _ownsGguf;
    private readonly ComputeThreadPool? _pool;
    private readonly Block[] _blocks;
    private readonly nint _patch0, _patch1, _posemb, _preLnW, _preLnB, _postLnW, _postLnB;
    private readonly Mat _mm0, _mm1, _mm2;
    private readonly int _nLayer, _hidden, _heads, _headDim, _ff, _outDim, _gridPos;
    private readonly float _eps;
    private readonly Inkling2Arena _arena = new();
    private readonly object _lock = new();
    private readonly int _maxTokens;

    /// <summary>Native scratch kept resident after a call (default 128 MB); a bigger working set is released when the call ends.</summary>
    internal long ScratchKeepBytes { get; set; } = 128L << 20;

    /// <summary>Native scratch bytes the last call needed at its peak.</summary>
    internal long LastPeakScratchBytes { get; private set; }

    /// <summary>Test seam: deliberately wrong behaviour.</summary>
    internal MuseGlimmerVisionMutant Mutant { get; set; }

    /// <summary>Position-table resampling at the borders: true (default) = zero padding (HF <c>F.grid_sample(padding_mode="zeros")</c>, how the model was trained); false = clamp (llama.cpp / ggml upscale, env DOTLLM_GLIMMER_POSEMB=clamp). See docs/MUSE_GLIMMER_VISION.md.</summary>
    internal bool PosembZeroPadding { get; set; } = !string.Equals(Environment.GetEnvironmentVariable(PosembEnvVar), "clamp", StringComparison.OrdinalIgnoreCase);

    /// <summary><c>DOTLLM_GLIMMER_POSEMB=clamp</c> selects llama.cpp's clamped border resampling; the default is HF's zero padding (the training convention).</summary>
    internal const string PosembEnvVar = "DOTLLM_GLIMMER_POSEMB";

    /// <summary>Test seam: preprocessing with bicubic instead of Lanczos.</summary>
    internal bool BicubicResizeMutant { get; set; }

    /// <summary>Test seam: when it returns an array for block <c>il</c>, that hidden state (permuted order, n x hidden) REPLACES the block's input, so each block can be run on llama.cpp's own input (per-block error attribution, #2439).</summary>
    internal Func<int, float[]?>? BlockInputOverride { get; set; }

    /// <summary>Test seam: receives named intermediate tensors using llama.cpp's checkpoint names.</summary>
    internal Inkling2TraceSink? Trace { get; set; }

    /// <summary>The patch GEMM input is rounded to F16 first, as llama.cpp does (its im2col emits F16): measured layer-0 relL2 1.7e-4 vs 8.5e-4 without (#2439). Off only as an A/B arm.</summary>
    internal bool Im2colF16Rounding { get; set; } = true;

    /// <summary>
    /// Test seam: GEMMs on the unquantised activations (the same weights, decoded to F32 one matrix at a time). The shipping path quantises every GEMM input to 8 bits, as ggml's CPU backend does;
    /// this arm has no such noise, so it is the reference for a device tower that does not quantise activations (#2447).
    /// </summary>
    internal bool ExactActivations { get; set; }

    /// <summary>The merged-token cap in force.</summary>
    public int MaxTokens => _maxTokens;

    /// <inheritdoc/>
    public int EmbeddingDimension => _outDim;

    /// <summary>Opens <paramref name="mmprojPath"/> and loads the encoder.</summary>
    public static MuseGlimmerVisionEncoder Load(string mmprojPath, ThreadingConfig threading, int? maxTokens = null)
        => Load(GgufFile.Open(mmprojPath), threading, ownsGguf: true, maxTokens);

    /// <summary>Loads from an opened mmproj GGUF.</summary>
    public static MuseGlimmerVisionEncoder Load(GgufFile gguf, ThreadingConfig threading, bool ownsGguf = false, int? maxTokens = null)
    {
        var md = gguf.Metadata;
        string projector = md.GetStringOrDefault("clip.vision.projector_type");
        if (md.GetStringOrDefault("general.architecture") != "clip" || projector != "muse-glimmer-1.5")
            throw new NotSupportedException($"not a muse-glimmer-1.5 mmproj (general.architecture clip, clip.vision.projector_type muse-glimmer-1.5; got '{projector}')");
        if (md.GetUInt32("clip.vision.patch_size") != P || md.GetUInt32("clip.vision.spatial_merge_size") != MuseGlimmerImagePreprocessor.Merge)
            throw new NotSupportedException("muse-glimmer mmproj with a patch size / merge other than 14 / 2 is not supported");
        return new MuseGlimmerVisionEncoder(gguf, ownsGguf, threading, maxTokens ?? MuseGlimmerImagePreprocessor.MaxTokensFromEnvironment());
    }

    private MuseGlimmerVisionEncoder(GgufFile gguf, bool ownsGguf, ThreadingConfig threading, int maxTokens)
    {
        _gguf = gguf; _ownsGguf = ownsGguf; _maxTokens = maxTokens;
        var md = gguf.Metadata;
        _nLayer = (int)md.GetUInt32("clip.vision.block_count");
        _hidden = (int)md.GetUInt32("clip.vision.embedding_length");
        _heads = (int)md.GetUInt32("clip.vision.attention.head_count");
        _ff = (int)md.GetUInt32("clip.vision.feed_forward_length");
        _outDim = (int)md.GetUInt32("clip.vision.projection_dim");
        _eps = md.GetFloat32("clip.vision.attention.layer_norm_epsilon");
        _headDim = _hidden / _heads;
        if (_headDim != 96 || _hidden != 1536 || _nLayer != 50) throw new NotSupportedException("unexpected muse-glimmer vision geometry");
        var t = gguf.TensorsByName;

        nint F32(string n)
        {
            if (!t.TryGetValue(n, out var d)) throw new InvalidDataException($"mmproj tensor {n} missing");
            if (d.QuantizationType != QuantizationType.F32) throw new InvalidDataException($"{n} is {d.QuantizationType}; the vision contract keeps it F32");
            return gguf.TensorDataPointer(d);
        }
        Mat M(string n)
        {
            if (!t.TryGetValue(n, out var d)) throw new InvalidDataException($"mmproj tensor {n} missing");
            var wt = d.QuantizationType switch
            {
                QuantizationType.Q4_1 => Wt.Q4_1,
                QuantizationType.Q8_0 => Wt.Q8_0,
                QuantizationType.BF16 => Wt.Bf16,
                _ => throw new NotSupportedException($"{n} is {d.QuantizationType}; only Q4_1 / Q8_0 / BF16 vision matrices are implemented"),
            };
            return new Mat(gguf.TensorDataPointer(d), wt, (int)d.Shape[0], (int)d.Shape[1]);
        }

        _patch0 = F32("v.patch_embd.weight"); _patch1 = F32("v.patch_embd.weight.1");
        _posemb = F32("v.position_embd.weight");
        _gridPos = (int)Math.Sqrt(t["v.position_embd.weight"].Shape[1]);
        if (_gridPos != Window) throw new NotSupportedException("unexpected position-embedding grid");
        _preLnW = F32("v.pre_ln.weight"); _preLnB = F32("v.pre_ln.bias");
        _postLnW = F32("v.post_ln.weight"); _postLnB = F32("v.post_ln.bias");
        _blocks = new Block[_nLayer];
        for (int il = 0; il < _nLayer; il++)
        {
            string B(string s) => $"v.blk.{il}.{s}";
            _blocks[il] = new Block
            {
                Ln1W = F32(B("ln1.weight")), Ln1B = F32(B("ln1.bias")), Ln2W = F32(B("ln2.weight")), Ln2B = F32(B("ln2.bias")),
                QB = F32(B("attn_q.bias")), KB = F32(B("attn_k.bias")), VB = F32(B("attn_v.bias")), OB = F32(B("attn_out.bias")),
                UpB = F32(B("ffn_up.bias")), DownB = F32(B("ffn_down.bias")),
                Q = M(B("attn_q.weight")), K = M(B("attn_k.weight")), V = M(B("attn_v.weight")), O = M(B("attn_out.weight")),
                Up = M(B("ffn_up.weight")), Down = M(B("ffn_down.weight")),
            };
        }
        _mm0 = M("mm.0.weight"); _mm1 = M("mm.1.weight"); _mm2 = M("mm.2.weight");
        if (_mm0.In != 4 * _hidden || _mm2.Out != _outDim) throw new InvalidDataException("unexpected muse-glimmer projector geometry");
        _pool = threading.IsParallel ? new ComputeThreadPool(threading.EffectiveThreadCount) : null;
    }

    /// <inheritdoc/>
    public int CountTokens(int width, int height) => MuseGlimmerImagePreprocessor.CountTokens(width, height, _maxTokens);

    /// <inheritdoc/>
    public ImageEmbeddings Encode(DecodedImage image, CancellationToken cancellationToken = default) => Encode(image, null, cancellationToken);

    /// <inheritdoc/>
    public bool SupportsVisionLora => true;

    private VisionLoraApplier? _lora;

    /// <summary>Test seam: deliberately wrong vision-LoRA application.</summary>
    internal VisionLoraMutant LoraMutant { get; set; }

    /// <summary>Test seam: receives the tensor name of every site a vision delta was applied at.</summary>
    internal Action<string>? LoraTap { get; set; }

    /// <summary>Refuses, naming the site, any factor pair this tower has no matching linear for.</summary>
    internal void ValidateAdapter(ILoraAdapter adapter)
        => VisionLoraApplier.Validate(adapter, "Muse Glimmer 1.5 (muse-glimmer-1.5)", _nLayer, (index, site) => site switch
        {
            VisionLoraSites.PatchEmbd or VisionLoraSites.PatchEmbd1 => (3 * P * P, _hidden),
            VisionLoraSites.AttnQ or VisionLoraSites.AttnK or VisionLoraSites.AttnV or VisionLoraSites.AttnOut => (_hidden, _hidden),
            VisionLoraSites.FfnUp => (_hidden, _ff),
            VisionLoraSites.FfnDown => (_ff, _hidden),
            VisionLoraSites.Mm0 => (_mm0.In, _mm0.Out),
            VisionLoraSites.Mm1 => (_mm1.In, _mm1.Out),
            VisionLoraSites.Mm2 => (_mm2.In, _mm2.Out),
            _ => null,
        });

    /// <inheritdoc/>
    public ImageEmbeddings Encode(DecodedImage image, ILoraAdapter? adapter, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        bool lora = VisionLoraSites.HasVision(adapter);
        if (lora) ValidateAdapter(adapter!);
        lock (_lock)
        {
            if (lora) _lora = new VisionLoraApplier(adapter!, _nLayer, LoraMutant) { Tap = LoraTap };
            try
            {
                _arena.Reset();
                var (w, h) = MuseGlimmerImagePreprocessor.GridSize(image.Width, image.Height, _maxTokens);
                var hwc = _arena.Alloc<float>(w * h * 3);
                MuseGlimmerImagePreprocessor.Normalize(image, _maxTokens, hwc, bicubicMutant: BicubicResizeMutant);
                var result = RunLocked(hwc, w, h, image.ContentHash, cancellationToken);
                if (lora) result.VisionAdapterIdentity = VisionLoraSites.IdentityOf(adapter);
                return result;
            }
            finally { _lora = null; LastPeakScratchBytes = _arena.Capacity; _arena.Trim(ScratchKeepBytes); }
        }
    }

    /// <summary>Encodes an already-normalised interleaved-RGB float image whose sides are multiples of 28 (what the oracle feeds).</summary>
    internal ImageEmbeddings EncodeNormalized(ReadOnlySpan<float> hwc, int width, int height, string contentHash = "")
    {
        lock (_lock)
        {
            try
            {
                _arena.Reset();
                var copy = _arena.Alloc<float>(hwc.Length);
                hwc.CopyTo(copy);
                return RunLocked(copy, width, height, contentHash, default);
            }
            finally { LastPeakScratchBytes = _arena.Capacity; _arena.Trim(ScratchKeepBytes); }
        }
    }

    // ───────────────────────────── the tower ─────────────────────────────

    private ImageEmbeddings RunLocked(Span<float> hwc, int W, int H, string hash, CancellationToken ct)
    {
        const int Cell = MuseGlimmerImagePreprocessor.Cell;
        if (W % Cell != 0 || H % Cell != 0) throw new ArgumentException("image sides must be multiples of 28");
        int gw = W / P, gh = H / P, n = gw * gh, E = _hidden;
        if ((long)n * _ff > int.MaxValue) throw new InvalidOperationException("image too large");

        // window permutation (sp_perm) and its inverse, RoPE positions in permuted order (1-indexed), window segments
        var spPerm = new int[n]; var invPerm = new int[n];
        var segments = new List<(int Start, int Len)>();
        BuildWindows(gw, gh, spPerm, invPerm, segments);

        // 1. patch embedding: two temporal taps over the same pixels, summed
        var patches = _arena.Alloc<float>(n * 3 * P * P);
        fixed (float* hp = hwc) fixed (float* pp = patches)
        {
            var job = new Job { A = hp, C = pp, I0 = W, I1 = H, I2 = gw, I3 = gh, I4 = Im2colF16Rounding ? 0 : 1 };
            Run(n, &Im2colWorker, &job);
        }
        var patchEmb = _arena.Alloc<float>(n * E);
        fixed (float* a = patches) fixed (float* c = patchEmb)
        {
            MatMul.GemmF32((float*)_patch0, a, c, E, 3 * P * P, n, _pool);
            ApplySite(0, VisionLoraSites.PatchEmbd, a, c, n, 3 * P * P, E);
            if (Mutant != MuseGlimmerVisionMutant.PatchW0Only)
            {
                var second = _arena.Alloc<float>(n * E);
                fixed (float* c2 = second)
                {
                    MatMul.GemmF32((float*)_patch1, a, c2, E, 3 * P * P, n, _pool);
                    ApplySite(0, VisionLoraSites.PatchEmbd1, a, c2, n, 3 * P * P, E);
                }
                TensorPrimitives.Add(patchEmb.Slice(0, n * E), second.Slice(0, n * E), patchEmb.Slice(0, n * E));
            }
        }
        Trace?.Invoke("patch_embd", patchEmb, n, E);

        // 2. position embeddings (bilinear to the patch grid; ggml half-pixel centres, clamped), added in raster order, then permuted into window order
        var x = _arena.Alloc<float>(n * E);
        AddPositionEmbeddings(patchEmb, x, gw, gh);
        Trace?.Invoke("after_posemb", x, n, E);
        var xs = _arena.Alloc<float>(n * E);
        for (int i = 0; i < n; i++) x.Slice(spPerm[i] * E, E).CopyTo(xs.Slice(i * E, E));
        xs.CopyTo(x);
        Trace?.Invoke("after_sp_perm", x, n, E);

        var xn = _arena.Alloc<float>(n * E);
        LayerNorm(x, xn, (float*)_preLnW, (float*)_preLnB, n);
        xn.CopyTo(x);
        Trace?.Invoke("pre_ln", x, n, E);

        var q = _arena.Alloc<float>(n * E);
        var k = _arena.Alloc<float>(n * E);
        var v = _arena.Alloc<float>(n * E);
        var att = _arena.Alloc<float>(n * E);
        var proj = _arena.Alloc<float>(n * E);
        var hid = _arena.Alloc<float>(n * _ff);
        const int HalfPairs = 24;   // 48 dims per axis, adjacent pairs
        var cosw = _arena.Alloc<float>(n * HalfPairs); var sinw = _arena.Alloc<float>(n * HalfPairs);
        var cosh = _arena.Alloc<float>(n * HalfPairs); var sinh = _arena.Alloc<float>(n * HalfPairs);
        BuildRopeTables(cosw, sinw, cosh, sinh, gw, spPerm);
        var all = new List<(int Start, int Len)> { (0, n) };

        for (int il = 0; il < _nLayer; il++)
        {
            ct.ThrowIfCancellationRequested();
            var b = _blocks[il];
            if (BlockInputOverride?.Invoke(il) is { } injected) injected.AsSpan(0, n * E).CopyTo(x);
            bool global = Mutant == MuseGlimmerVisionMutant.GlobalPatternOffByOne
                ? (il == _nLayer - 1) || (il % SparseFactor == 0 && il > 0)
                : (il == _nLayer - 1) || ((il + 1) % SparseFactor == 0);
            if (Mutant == MuseGlimmerVisionMutant.NoWindows) global = true;
            LayerNorm(x, xn, (float*)b.Ln1W, (float*)b.Ln1B, n);
            Linear(b.Q, (float*)b.QB, xn, q, n, il, VisionLoraSites.AttnQ);
            Linear(b.K, (float*)b.KB, xn, k, n, il, VisionLoraSites.AttnK);
            Linear(b.V, (float*)b.VB, xn, v, n, il, VisionLoraSites.AttnV);
            Rope(q, cosw, sinw, cosh, sinh, n);
            Rope(k, cosw, sinw, cosh, sinh, n);
            if (Trace is not null && il is 0 or 3 or 49) { Trace("Qcur_pos-" + il, q, n, E); Trace("Kcur_pos-" + il, k, n, E); }
            Attention(q, k, v, att, n, global ? all : segments);
            Linear(b.O, (float*)b.OB, att, proj, n, il, VisionLoraSites.AttnOut);
            Trace?.Invoke($"attn_out-{il}", proj, n, E);
            TensorPrimitives.Add(proj.Slice(0, n * E), x.Slice(0, n * E), x.Slice(0, n * E));
            LayerNorm(x, xn, (float*)b.Ln2W, (float*)b.Ln2B, n);
            Linear(b.Up, (float*)b.UpB, xn, hid, n, il, VisionLoraSites.FfnUp);
            Gelu(hid, n * _ff);
            Linear(b.Down, (float*)b.DownB, hid, proj, n, il, VisionLoraSites.FfnDown);
            Trace?.Invoke($"ffn_out-{il}", proj, n, E);
            TensorPrimitives.Add(x.Slice(0, n * E), proj.Slice(0, n * E), x.Slice(0, n * E));
            Trace?.Invoke($"layer_out-{il}", x, n, E);
        }

        // 3. post-LN (token-wise, so it commutes with the un-permutation), back to raster order
        if (Mutant != MuseGlimmerVisionMutant.NoPostLn) LayerNorm(x, xn, (float*)_postLnW, (float*)_postLnB, n);
        else x.CopyTo(xn);
        var ras = _arena.Alloc<float>(n * E);
        for (int i = 0; i < n; i++) xn.Slice(i * E, E).CopyTo(ras.Slice(spPerm[i] * E, E));
        Trace?.Invoke("after_inv_perm", ras, n, E);

        // 4. 2x2 pixel shuffle: merged token (oy, ox) = patches (2oy+ry, 2ox+rx), s = ry*2 + rx; out[c*4 + s] (channel-outer)
        int mw = gw / 2, mh = gh / 2, nm = mw * mh;
        var merged = _arena.Alloc<float>(nm * 4 * E);
        bool concat = Mutant == MuseGlimmerVisionMutant.ShuffleConcat;
        for (int oy = 0; oy < mh; oy++)
            for (int ox = 0; ox < mw; ox++)
            {
                var dst = merged.Slice((oy * mw + ox) * 4 * E, 4 * E);
                for (int s = 0; s < 4; s++)
                {
                    var src = ras.Slice(((2 * oy + (s >> 1)) * gw + 2 * ox + (s & 1)) * E, E);
                    if (concat) src.CopyTo(dst.Slice(s * E, E));
                    else for (int c = 0; c < E; c++) dst[c * 4 + s] = src[c];
                }
            }
        Trace?.Invoke("encoder_out", merged, nm, 4 * E);

        // 5. projector: mm.0 -> erf GELU -> mm.1 -> erf GELU -> mm.2 (no biases)
        var m0 = _arena.Alloc<float>(nm * _mm0.Out);
        GemmMat(_mm0, merged, m0, nm);
        fixed (float* a = merged) fixed (float* c = m0) ApplySite(0, VisionLoraSites.Mm0, a, c, nm, _mm0.In, _mm0.Out);
        Gelu(m0, nm * _mm0.Out);
        var m1 = _arena.Alloc<float>(nm * _mm1.Out);
        GemmMat(_mm1, m0, m1, nm);
        fixed (float* a = m0) fixed (float* c = m1) ApplySite(0, VisionLoraSites.Mm1, a, c, nm, _mm1.In, _mm1.Out);
        if (Mutant != MuseGlimmerVisionMutant.MissingSecondGelu) Gelu(m1, nm * _mm1.Out);
        var outF = _arena.Alloc<float>(nm * _outDim);
        GemmMat(_mm2, m1, outF, nm);
        fixed (float* a = m1) fixed (float* c = outF) ApplySite(0, VisionLoraSites.Mm2, a, c, nm, _mm2.In, _mm2.Out);
        Trace?.Invoke("projected", outF, nm, _outDim);

        var result = new ImageEmbeddings(mw, mh, _outDim, hash);
        var rows = result.Rows;
        float maxAbs = 0;
        for (int i = 0; i < nm * _outDim; i++)
        {
            float f = outF[i];
            if (MathF.Abs(f) > maxAbs) maxAbs = MathF.Abs(f);
            rows[i] = (Half)f;
        }
        LastMaxAbsProjected = maxAbs;
        if (maxAbs > 60000f) { result.Dispose(); throw new InvalidOperationException($"projected image embeddings reach {maxAbs}, beyond the F16 range"); }
        return result;
    }

    /// <summary>Largest |value| of the last projected output (F16 head-room check).</summary>
    internal float LastMaxAbsProjected { get; private set; }

    /// <summary>
    /// Window grouping of <c>mtmd-subcontext.cpp</c>: 32x32-patch windows row-major, raster order inside, partial edge windows short.
    /// <paramref name="spPerm"/>[i] = raster index of the token at permuted position i.
    /// </summary>
    internal static void BuildWindows(int gw, int gh, int[] spPerm, int[] invPerm, List<(int Start, int Len)> segments)
    {
        int nwh = (gh + Window - 1) / Window, nww = (gw + Window - 1) / Window, at = 0;
        for (int wy = 0; wy < nwh; wy++)
            for (int wx = 0; wx < nww; wx++)
            {
                int start = at;
                for (int hh = 0; hh < Window; hh++)
                    for (int ww = 0; ww < Window; ww++)
                    {
                        int gy = wy * Window + hh, gx = wx * Window + ww;
                        if (gy < gh && gx < gw) spPerm[at++] = gy * gw + gx;
                    }
                if (at > start) segments.Add((start, at - start));
            }
        for (int i = 0; i < spPerm.Length; i++) invPerm[spPerm[i]] = i;
    }

    // ───────────────────────────── ops ─────────────────────────────

    private void GemmMat(Mat w, Span<float> input, Span<float> output, int n)
    {
        fixed (float* a = input) fixed (float* c = output)
        {
            if (ExactActivations)
            {
                long count = (long)w.In * w.Out;
                float* dense = (float*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)count * 4, 64);
                try
                {
                    Dequantize.ToFloat32(w.Ptr, count, w.Type switch { Wt.Q4_1 => QuantizationType.Q4_1, Wt.Q8_0 => QuantizationType.Q8_0, _ => QuantizationType.BF16 }, new Span<float>(dense, checked((int)count)));
                    MatMul.GemmF32(dense, a, c, w.Out, w.In, n, _pool);
                }
                finally { System.Runtime.InteropServices.NativeMemory.AlignedFree(dense); }
                return;
            }
            switch (w.Type)
            {
                case Wt.Q4_1: MatMul.GemmLegacyQuant((byte*)w.Ptr, QuantizationType.Q4_1, a, c, w.Out, w.In, n, _pool); break;
                case Wt.Q8_0: MatMul.GemmQ8_0((byte*)w.Ptr, a, c, w.Out, w.In, n, _pool, null); break;
                default: MatMul.GemmBf16(w.Ptr, a, c, w.Out, w.In, n, _pool); break;
            }
        }
    }

    /// <summary>Test seam: dense scaled delta (<c>scale * B * A</c>, row-major [out][in]) per (block, site), added as if merged into the base weight. Used with NO adapter to prove the factored LoRA path equals merged weights.</summary>
    internal Func<int, string, float[]?>? MergedDelta { get; set; }

    private void ApplySite(int index, string site, float* x, float* y, int rows, int inDim, int outDim)
    {
        _lora?.Apply(index, site, x, y, rows, inDim, outDim);
        if (MergedDelta?.Invoke(index, site) is not { } d) return;
        if (d.Length != (long)inDim * outDim) throw new InvalidOperationException($"merged delta of {site} has {d.Length} elements, expected {(long)inDim * outDim}");
        for (int r = 0; r < rows; r++)
            for (int o = 0; o < outDim; o++)
            {
                double acc = 0;
                for (int i = 0; i < inDim; i++) acc += (double)x[(long)r * inDim + i] * d[(long)o * inDim + i];
                y[(long)r * outDim + o] += (float)acc;
            }
    }

    private void Linear(Mat w, float* bias, Span<float> input, Span<float> output, int n, int index, string site)
    {
        GemmMat(w, input, output, n);
        fixed (float* a = input) fixed (float* c = output) ApplySite(index, site, a, c, n, w.In, w.Out);
        var job = new Job { A = bias, C = (float*)Unsafe.AsPointer(ref output[0]), I0 = w.Out, I1 = n };
        Run(n, &BiasWorker, &job);
    }

    private static void BiasWorker(nint ctx, int ti, int tn)
    {
        ref var j = ref Unsafe.AsRef<Job>((void*)ctx);
        Part(j.I1, ti, tn, out int s, out int e);
        for (int r = s; r < e; r++)
            TensorPrimitives.Add(new Span<float>(j.C + (long)r * j.I0, j.I0), new ReadOnlySpan<float>(j.A, j.I0), new Span<float>(j.C + (long)r * j.I0, j.I0));
    }

    /// <summary><c>ggml_norm</c> + gain + bias: double-precision mean and variance per row, like the reference.</summary>
    private void LayerNorm(Span<float> input, Span<float> output, float* w, float* b, int rows)
    {
        var job = new Job { A = (float*)Unsafe.AsPointer(ref input[0]), B = w, D = b, C = (float*)Unsafe.AsPointer(ref output[0]), I0 = _hidden, I1 = rows, F0 = _eps };
        Run(rows, &LayerNormWorker, &job);
    }

    private static void LayerNormWorker(nint ctx, int ti, int tn)
    {
        ref var j = ref Unsafe.AsRef<Job>((void*)ctx);
        Part(j.I1, ti, tn, out int s, out int e);
        int n = j.I0;
        for (int r = s; r < e; r++)
        {
            var x = new ReadOnlySpan<float>(j.A + (long)r * n, n);
            var y = new Span<float>(j.C + (long)r * n, n);
            double sum = 0;
            for (int i = 0; i < n; i++) sum += x[i];
            float mean = (float)(sum / n);
            double sq = 0;
            for (int i = 0; i < n; i++) { float d = x[i] - mean; sq += d * d; }
            float scale = 1.0f / MathF.Sqrt((float)(sq / n) + j.F0);
            for (int i = 0; i < n; i++) y[i] = (x[i] - mean) * scale * j.B[i] + j.D[i];
        }
    }

    private void Gelu(Span<float> data, int count)
    {
        bool tanh = Mutant == MuseGlimmerVisionMutant.GeluTanh;
        var job = new Job { C = (float*)Unsafe.AsPointer(ref data[0]), I0 = count, I1 = tanh ? 1 : 0 };
        Run((count + 4095) / 4096, &GeluWorker, &job);
    }

    private static void GeluWorker(nint ctx, int ti, int tn)
    {
        ref var j = ref Unsafe.AsRef<Job>((void*)ctx);
        int chunks = (j.I0 + 4095) / 4096;
        Part(chunks, ti, tn, out int s, out int e);
        for (int c = s; c < e; c++)
        {
            int a = c * 4096, z = Math.Min(j.I0, a + 4096);
            if (j.I1 == 1)
                for (int i = a; i < z; i++) { float x = j.C[i]; j.C[i] = 0.5f * x * (1.0f + MathF.Tanh(0.79788456080286535588f * x * (1.0f + 0.044715f * x * x))); }
            else
                for (int i = a; i < z; i++) { float x = j.C[i]; j.C[i] = 0.5f * x * (1.0f + Erf(x * 0.70710678118654752440f)); }
        }
    }

    /// <summary>Exact (erf) GELU of one value, as the layers and the projector apply it (test seam for the op-level gate).</summary>
    internal static float GeluErfScalar(float x) => 0.5f * x * (1.0f + Erf(x * 0.70710678118654752440f));

    /// <summary>erf, Abramowitz &amp; Stegun 7.1.26: |error| below 1.5e-7.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Erf(float x)
    {
        float ax = MathF.Abs(x);
        float t = 1.0f / (1.0f + 0.3275911f * ax);
        float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * MathF.Exp(-ax * ax);
        return x < 0 ? -y : y;
    }

    /// <summary>Adds the bilinearly resampled position embeddings (ggml upscale: half-pixel centres, clamped, no antialias) to the patch embeddings (raster order).</summary>
    private void AddPositionEmbeddings(Span<float> patchEmb, Span<float> dst, int gw, int gh)
    {
        int ns = _gridPos, E = _hidden;
        bool transposed = Mutant == MuseGlimmerVisionMutant.PosembTransposed;
        float sf0 = (float)gw / ns, sf1 = (float)gh / ns;
        float* tab = (float*)_posemb;
        for (int y = 0; y < gh; y++)
        {
            float fy = (y + 0.5f) / sf1 - 0.5f;
            int y0 = (int)MathF.Floor(fy), y1 = y0 + 1;
            float dy = Math.Clamp(fy - y0, 0f, 1f);
            float wy0 = 1 - dy, wy1 = dy;
            if (PosembZeroPadding) { if (y0 < 0) wy0 = 0; if (y1 > ns - 1) wy1 = 0; }   // HF grid_sample(padding_mode="zeros"): out-of-range taps contribute nothing
            y0 = Math.Clamp(y0, 0, ns - 1); y1 = Math.Clamp(y1, 0, ns - 1);
            for (int xx = 0; xx < gw; xx++)
            {
                float fx = (xx + 0.5f) / sf0 - 0.5f;
                int x0 = (int)MathF.Floor(fx), x1 = x0 + 1;
                float dx = Math.Clamp(fx - x0, 0f, 1f);
                float wx0 = 1 - dx, wx1 = dx;
                if (PosembZeroPadding) { if (x0 < 0) wx0 = 0; if (x1 > ns - 1) wx1 = 0; }
                x0 = Math.Clamp(x0, 0, ns - 1); x1 = Math.Clamp(x1, 0, ns - 1);
                int Row(int px, int py) => transposed ? px * ns + py : py * ns + px;
                float* ra = tab + (long)Row(x0, y0) * E, rb = tab + (long)Row(x1, y0) * E, rc = tab + (long)Row(x0, y1) * E, rd = tab + (long)Row(x1, y1) * E;
                float wa = wx0 * wy0, wb = wx1 * wy0, wc = wx0 * wy1, wd = wx1 * wy1;
                int p = y * gw + xx;
                var o = dst.Slice(p * E, E); var pe = patchEmb.Slice(p * E, E);
                for (int c = 0; c < E; c++) o[c] = pe[c] + (ra[c] * wa + rb[c] * wb + rc[c] * wc + rd[c] * wd);
            }
        }
    }

    /// <summary>cos/sin of <c>pos * theta_scale^i</c> (float, repeated multiplication as <c>ggml_rope_cache_init</c>), i in [0,24), for the width and height positions of each permuted token.</summary>
    private static void BuildRopeTables(Span<float> cw, Span<float> sw, Span<float> ch, Span<float> sh, int gw, int[] spPerm)
    {
        float thetaScale = MathF.Pow(10000.0f, -2.0f / 48);
        for (int t = 0; t < spPerm.Length; t++)
        {
            int orig = spPerm[t];
            float tw = orig % gw + 1, th = orig / gw + 1;
            for (int i = 0; i < 24; i++)
            {
                cw[t * 24 + i] = MathF.Cos(tw); sw[t * 24 + i] = MathF.Sin(tw);
                ch[t * 24 + i] = MathF.Cos(th); sh[t * 24 + i] = MathF.Sin(th);
                tw *= thetaScale; th *= thetaScale;
            }
        }
    }

    private void Rope(Span<float> data, Span<float> cw, Span<float> sw, Span<float> ch, Span<float> sh, int n)
    {
        bool swap = Mutant == MuseGlimmerVisionMutant.RopeAxesSwapped, neox = Mutant == MuseGlimmerVisionMutant.RopeNeox;
        var job = new Job
        {
            C = (float*)Unsafe.AsPointer(ref data[0]), A = (float*)Unsafe.AsPointer(ref (swap ? ref ch[0] : ref cw[0])), B = (float*)Unsafe.AsPointer(ref (swap ? ref sh[0] : ref sw[0])),
            D = (float*)Unsafe.AsPointer(ref (swap ? ref cw[0] : ref ch[0])), E = (float*)Unsafe.AsPointer(ref (swap ? ref sw[0] : ref sh[0])),
            I0 = _heads, I1 = n, I2 = neox ? 1 : 0,
        };
        Run(n, &RopeWorker, &job);
    }

    private static void RopeWorker(nint ctx, int ti, int tn)
    {
        ref var j = ref Unsafe.AsRef<Job>((void*)ctx);
        Part(j.I1, ti, tn, out int s, out int e);
        int heads = j.I0;
        for (int t = s; t < e; t++)
            for (int h = 0; h < heads; h++)
            {
                float* v = j.C + ((long)t * heads + h) * 96;
                for (int half = 0; half < 2; half++)
                {
                    float* hv = v + half * 48;
                    float* c = (half == 0 ? j.A : j.D) + t * 24;
                    float* sn = (half == 0 ? j.B : j.E) + t * 24;
                    if (j.I2 == 0)
                        for (int i = 0; i < 24; i++)
                        {
                            float x0 = hv[2 * i], x1 = hv[2 * i + 1];
                            hv[2 * i] = x0 * c[i] - x1 * sn[i];
                            hv[2 * i + 1] = x0 * sn[i] + x1 * c[i];
                        }
                    else
                        for (int i = 0; i < 24; i++)
                        {
                            float x0 = hv[i], x1 = hv[i + 24];
                            hv[i] = x0 * c[i] - x1 * sn[i];
                            hv[i + 24] = x0 * sn[i] + x1 * c[i];
                        }
                }
            }
    }

    /// <summary>Non-causal attention inside each (start, length) segment, scale 1/sqrt(96); work item = (head, segment 16-query block), native per-worker score scratch.</summary>
    private void Attention(Span<float> q, Span<float> k, Span<float> v, Span<float> o, int n, List<(int Start, int Len)> segs)
    {
        const int QB = 16;
        int maxLen = 0, items = 0;
        foreach (var (_, len) in segs) { maxLen = Math.Max(maxLen, len); items += (len + QB - 1) / QB; }
        var itemSeg = _arena.Alloc<int>(items * 3);   // (segStart, segLen, q0) per item (heads handled by the item index)
        int w = 0;
        foreach (var (start, len) in segs)
            for (int q0 = 0; q0 < len; q0 += QB) { itemSeg[w++] = start; itemSeg[w++] = len; itemSeg[w++] = q0; }
        int workers = _pool?.ThreadCount ?? 1;
        var scratch = _arena.Alloc<float>(workers * QB * maxLen);
        var job = new Job
        {
            A = (float*)Unsafe.AsPointer(ref q[0]), B = (float*)Unsafe.AsPointer(ref k[0]), D = (float*)Unsafe.AsPointer(ref v[0]), C = (float*)Unsafe.AsPointer(ref o[0]),
            I0 = _heads, I1 = items, I2 = maxLen, E = (float*)Unsafe.AsPointer(ref scratch[0]), P0 = (int*)Unsafe.AsPointer(ref itemSeg[0]),
        };
        Run(_heads * items, &AttentionWorker, &job);
    }

    private static void AttentionWorker(nint ctx, int ti, int tn)
    {
        ref var j = ref Unsafe.AsRef<Job>((void*)ctx);
        int heads = j.I0, items = j.I1, maxLen = j.I2;
        Part(heads * items, ti, tn, out int s, out int e);
        const int QB = 16, D = 96;
        float* scores = j.E + (long)ti * QB * maxLen;
        int E = heads * D;
        for (int item = s; item < e; item++)
        {
            int h = item / items, it = item % items;
            int segStart = j.P0[it * 3], segLen = j.P0[it * 3 + 1], q0 = j.P0[it * 3 + 2];
            int q1 = Math.Min(segLen, q0 + QB);
            for (int qi = q0; qi < q1; qi++)
            {
                var qv = new ReadOnlySpan<float>(j.A + (long)(segStart + qi) * E + h * D, D);
                float* sc = scores + (qi - q0) * segLen;
                float max = float.NegativeInfinity;
                for (int ki = 0; ki < segLen; ki++)
                {
                    float d = TensorPrimitives.Dot(qv, new ReadOnlySpan<float>(j.B + (long)(segStart + ki) * E + h * D, D)) * 0.10206207261596575f;   // 1/sqrt(96)
                    sc[ki] = d;
                    if (d > max) max = d;
                }
                float sum = 0;
                for (int ki = 0; ki < segLen; ki++) { float p = MathF.Exp(sc[ki] - max); sc[ki] = p; sum += p; }
                float inv = 1.0f / sum;
                var acc = new Span<float>(j.C + (long)(segStart + qi) * E + h * D, D);
                acc.Clear();
                for (int ki = 0; ki < segLen; ki++)
                    TensorPrimitives.MultiplyAdd(new ReadOnlySpan<float>(j.D + (long)(segStart + ki) * E + h * D, D), sc[ki] * inv, acc, acc);
            }
        }
    }

    private static void Im2colWorker(nint ctx, int ti, int tn)
    {
        ref var j = ref Unsafe.AsRef<Job>((void*)ctx);
        int W = j.I0, gw = j.I2, gh = j.I3;
        bool exact = j.I4 == 1;
        Part(gw * gh, ti, tn, out int s, out int e);
        for (int p = s; p < e; p++)
        {
            int px = p % gw, py = p / gw;
            float* dst = j.C + (long)p * 3 * P * P;
            for (int c = 0; c < 3; c++)
                for (int ky = 0; ky < P; ky++)
                    for (int kx = 0; kx < P; kx++)
                    {
                        float v = j.A[((long)(py * P + ky) * W + px * P + kx) * 3 + c];
                        dst[(c * P + ky) * P + kx] = exact ? v : (float)(Half)v;
                    }
        }
    }

    // ───────────────────────────── dispatch ─────────────────────────────

    private struct Job
    {
        public float* A, B, C, D, E;
        public int* P0;
        public int I0, I1, I2, I3, I4;
        public float F0;
    }

    private void Run(int items, delegate*<nint, int, int, void> fn, Job* job)
    {
        if (_pool is null || items < 2) fn((nint)job, 0, 1);
        else _pool.Dispatch((nint)job, fn);
    }

    private static void Part(int total, int ti, int tn, out int start, out int end)
    {
        int b = total / tn, r = total % tn;
        start = ti * b + Math.Min(ti, r);
        end = start + b + (ti < r ? 1 : 0);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _pool?.Dispose();
        _arena.Dispose();
        if (_ownsGguf) _gguf.Dispose();
    }
}
