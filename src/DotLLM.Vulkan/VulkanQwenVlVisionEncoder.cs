using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Vision;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Gguf;
using DotLLM.Models.Vision;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Vulkan vision tower + projector of the Qwen3-VL family as shipped for Bonsai 2.5 27B (<c>Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf</c>, projector <c>qwen3vl_merger</c>; issue #2073).
/// Same graph and token order as the CPU <see cref="QwenVlVisionEncoder"/> (read its remarks): patch conv through F16-rounded pixels (the two temporal kernels folded), tokens in 2x2
/// merge-block order, bilinear (align_corners) 48x48 position embeddings, 27 x (LN, fused QKV + bias, vision RoPE pairs (i, i + 36), full attention scale 1/sqrt(72), out-proj, residual,
/// LN, up, tanh-GELU, down, residual), post-LN, four consecutive tokens merged to 4608, mm.0, tanh-GELU, mm.2.
/// </summary>
/// <remarks>
/// <para>Precision (the Inkling 2 Vulkan ViT's rulings, #2075): F16 activations by default (<see cref="ActFormat"/>, env <c>DOTLLM_VISION_ACT=bf16|f16|f32</c>; F32 only as a measurement arm),
/// F32 accumulation in registers / shared memory (GEMM, LayerNorm statistics, the flash-attention softmax), one rounding per store. A non-finite F16 result re-encodes that image in BF16
/// (<see cref="Bf16Fallbacks"/>). Q8_0 matrices are read in place (zero-copy import / the Inkling upload path, decoded inside the GEMM tile load); <c>ffn_down</c> is F16 in the file
/// (K = 4304 is not a multiple of 32) and is read in place by the same GEMM's F16 path (K tail masked), never expanded. <c>patch_embd</c> (the two kernels folded once on the host) and
/// <c>position_embd</c> follow <see cref="VisionEmbedPrecision"/> exactly as the CPU encoder (default BF16); biases and LayerNorm gains stay F32 as in the file; the RoPE cos/sin table is F16.</para>
/// <para>Host work per image: bicubic resize + normalisation (<see cref="QwenVlImagePreprocessor"/>), the F16 pixel upload and the RoPE table (n x 72 halves). The im2col in token order and the
/// position interpolation run in the patch-embedding kernel.</para>
/// </remarks>
public sealed unsafe class VulkanQwenVlVisionEncoder : IImageEncoder
{
    private sealed class Mat { public required VulkanDevice.Buffer Buf; public required int In, Out; public required uint Wt; }

    private sealed class Block
    {
        public required VulkanDevice.Buffer Ln1W, Ln1B, Ln2W, Ln2B, QkvB, OB, UpB, DownB;
        public required Mat Qkv, O, Up, Down;
    }

    private const int E = 1152, Heads = 16, HeadDim = 72, P = QwenVlImagePreprocessor.PatchSize, GridPos = 48;

    private readonly VulkanDevice _device;
    private readonly string _spvDir;
    private readonly GgufFile _gguf;
    private readonly bool _ownsGguf;
    private readonly Block[] _blocks;
    private readonly VulkanDevice.Buffer _patchW, _posW, _patchB, _postLnW, _postLnB, _mm0B, _mm1B, _dummy;
    private readonly Mat _mm0, _mm1;
    private readonly int _nLayer, _outDim, _ff;
    private readonly float _eps;
    private readonly ImageOverLimit _overLimit;
    private readonly VisionEmbedPrecision _embedPrecision;
    private readonly List<VulkanDevice.Buffer> _owned = new();
    private readonly Dictionary<string, OlalaKernel> _kernels = new();
    private readonly VulkanDevice.SubmitContext _submit;
    private readonly object _lock = new();
    private nint _cmd;
    private bool _recorded;

    private readonly List<VulkanDevice.Buffer> _scratch = new();
    private VulkanDevice.Buffer _pix = null!, _rope = null!, _x = null!, _xn = null!, _qkv = null!, _att = null!, _hid = null!, _out = null!;
    private long _npos, _pixCap, _outCap;

    private Inkling2ActFormat _act = Inkling2ActFormat.F16;

    // Vision-tower / projector LoRA (#2170): factors and kernels live in _lora; _adapter is set for the duration of one adapted Encode.
    private VulkanVisionLora? _lora;
    private ILoraAdapter? _adapter;
    private bool _loraOn;

    /// <summary>Test seam: deliberately wrong vision-LoRA application (the CPU encoders' <see cref="VisionLoraMutant"/>).</summary>
    internal VisionLoraMutant LoraMutant { get; set; }

    /// <summary>Test seam: receives the tensor name of every site a delta was recorded for.</summary>
    internal Action<string>? LoraTap { get; set; }

    /// <summary>Test seam: forwarded to <c>VulkanVisionLora.UploadFault</c> (a throw simulates an upload failure part-way).</summary>
    internal Action<int>? LoraUploadFault { get; set; }

    /// <summary>Device bytes held by the resident adapter's factors and scratch (0 without one).</summary>
    public long LoraDeviceBytes => _lora?.DeviceBytes ?? 0;

    /// <inheritdoc/>
    public bool SupportsVisionLora => true;

    /// <summary>Test seam: deliberately wrong behaviour (CLAUDE.md "Prove the Test Can Fail"). The correct implementation is <see cref="QwenVlVisionMutant.None"/>.</summary>
    internal QwenVlVisionMutant Mutant { get; set; }

    /// <summary>
    /// Storage format of the tower's activations. Default <see cref="Inkling2ActFormat.F16"/> (as the Inkling 2 Vulkan ViT since #2075); env <c>DOTLLM_VISION_ACT=bf16|f16|f32</c> (F32 = measurement arm).
    /// Accumulation stays F32 in every arm. Set before encoding; changing it drops the scratch.
    /// </summary>
    public Inkling2ActFormat ActFormat
    {
        get => _act;
        set { if (value == _act) return; lock (_lock) { ReleaseScratch(); _act = value; } }
    }

    /// <summary>Number of encodes whose F16 result was non-finite and was recomputed in BF16 (the runtime guard).</summary>
    public int Bf16Fallbacks { get; private set; }

    /// <summary>Largest absolute value of the residual stream seen at the end of the last traced encode (only filled while <see cref="Trace"/> is set).</summary>
    internal float TracePeakAbs { get; private set; }

    /// <summary>Test seam: runs on the downloaded embeddings just before the finite check (poisons them to prove the guard's BF16 fallback).</summary>
    internal Action<Span<Half>>? AfterDownload { get; set; }

    /// <summary>Test seam: receives named intermediate activations widened to float (names as the CPU encoder's trace: patch_embd-less <c>inp_pos_emb</c>, <c>layer_out-i</c>, <c>post_ln</c>). Forces a submit per checkpoint.</summary>
    internal Action<string, float[], int, int>? Trace { get; set; }

    /// <summary>Scratch kept resident after a call (default 128 MB); a larger working set is released when the call ends.</summary>
    public long ScratchKeepBytes { get; set; } = 128L << 20;

    /// <summary>Device scratch bytes the last call needed at its peak.</summary>
    public long LastPeakScratchBytes { get; private set; }

    /// <summary>Resident weight bytes on the device (Q8_0 / F16 matrices count their imported size; the converted embeddings their converted size).</summary>
    public long WeightBytes { get; private set; }

    /// <summary>
    /// Bytes of this encoder's weights that reached the device through the model weight route (<see cref="VulkanWeightImportPolicy"/>: DirectStorage or zero-copy import).
    /// With <see cref="StagedBytes"/> it accounts for <see cref="WeightBytes"/> (CLAUDE.md rule 3, issue #2073).
    /// </summary>
    public long DirectOrImportedBytes { get; private set; }

    /// <summary>Bytes of this encoder's weights copied through the host staging ring: the converted tensors and the tensors the weight route declines.</summary>
    public long StagedBytes { get; private set; }

    /// <summary>Every tensor that was staged, with its device bytes and why (a format conversion, or the weight route's own refusal reason).</summary>
    public IReadOnlyList<(string Name, long Bytes, string Reason)> StagedTensors => _staged;

    private readonly List<(string Name, long Bytes, string Reason)> _staged = [];

    /// <summary>Storage format of the patch and position embeddings in force.</summary>
    public VisionEmbedPrecision EmbedPrecision => _embedPrecision;

    /// <summary>Wall time of the last call's GPU part (upload, all dispatches, download), seconds.</summary>
    public double LastGpuSeconds { get; private set; }

    /// <summary>Wall time of the last call's host part (resize + normalise + F16 pixels + rope table), seconds.</summary>
    public double LastHostSeconds { get; private set; }

    /// <inheritdoc/>
    public int EmbeddingDimension => _outDim;

    /// <summary>Opens <paramref name="mmprojPath"/> and loads the encoder onto <paramref name="device"/>.</summary>
    public static VulkanQwenVlVisionEncoder Load(VulkanDevice device, string mmprojPath, string spvDir, ImageOverLimit overLimit = ImageOverLimit.Refuse, VisionEmbedPrecision? embedPrecision = null)
    {
        var gguf = GgufFile.Open(mmprojPath);
        try { return Load(device, gguf, spvDir, ownsGguf: true, overLimit, embedPrecision); }
        catch { gguf.Dispose(); throw; }   // a declined mmproj / device must not leak the mapping (the caller falls back to the CPU encoder)
    }

    /// <summary>Loads from an opened mmproj GGUF (which must outlive the encoder: matrices are imported in place).</summary>
    public static VulkanQwenVlVisionEncoder Load(VulkanDevice device, GgufFile gguf, string spvDir, bool ownsGguf = false, ImageOverLimit overLimit = ImageOverLimit.Refuse, VisionEmbedPrecision? embedPrecision = null)
    {
        ArgumentNullException.ThrowIfNull(device); ArgumentNullException.ThrowIfNull(gguf);
        var md = gguf.Metadata;
        if (md.GetStringOrDefault("general.architecture") != "clip" || md.GetStringOrDefault("clip.projector_type") != "qwen3vl_merger")
            throw new NotSupportedException("not a qwen3vl_merger mmproj (general.architecture clip, clip.projector_type qwen3vl_merger)");
        if (md.GetUInt32("clip.vision.patch_size") != P || md.GetUInt32("clip.vision.spatial_merge_size") != QwenVlImagePreprocessor.Merge)
            throw new NotSupportedException("qwen3vl_merger mmproj with a patch size / merge other than 16 / 2 is not supported");
        if (md.GetBoolArray("clip.vision.is_deepstack_layers").Any(b => b))
            throw new NotSupportedException("a qwen3vl_merger mmproj with deepstack layers is not supported");
        if (!device.HasSubgroupArithmetic) throw new NotSupportedException("The Qwen3-VL Vulkan vision kernels need subgroup arithmetic (VK_KHR_shader_subgroup_arithmetic).");
        if (device.SubgroupSize != 0 && device.SubgroupSize < 16) throw new NotSupportedException($"The Qwen3-VL Vulkan vision kernels need a subgroup of at least 16 lanes; this device reports {device.SubgroupSize}.");
        if (!device.NumericFeatures.StorageBuffer16BitAccess) throw new NotSupportedException("The Qwen3-VL Vulkan vision kernels need storageBuffer16BitAccess.");
        return new VulkanQwenVlVisionEncoder(device, gguf, spvDir, ownsGguf, overLimit, embedPrecision ?? Inkling2VisionEncoder.EmbedPrecisionFromEnvironment());
    }

    private VulkanQwenVlVisionEncoder(VulkanDevice device, GgufFile gguf, string spvDir, bool ownsGguf, ImageOverLimit overLimit, VisionEmbedPrecision embedPrecision)
    {
        _device = device; _gguf = gguf; _spvDir = spvDir; _ownsGguf = ownsGguf; _overLimit = overLimit; _embedPrecision = embedPrecision;
        string? actEnv = Environment.GetEnvironmentVariable("DOTLLM_VISION_ACT");
        if (!string.IsNullOrEmpty(actEnv))
            _act = actEnv.ToLowerInvariant() switch { "bf16" => Inkling2ActFormat.Bf16, "f16" => Inkling2ActFormat.F16, "f32" => Inkling2ActFormat.F32, _ => throw new ArgumentException($"DOTLLM_VISION_ACT='{actEnv}': expected bf16, f16 or f32.") };
        var md = gguf.Metadata;
        _nLayer = (int)md.GetUInt32("clip.vision.block_count");
        int hidden = (int)md.GetUInt32("clip.vision.embedding_length"), heads = (int)md.GetUInt32("clip.vision.attention.head_count");
        _ff = (int)md.GetUInt32("clip.vision.feed_forward_length");
        _outDim = (int)md.GetUInt32("clip.vision.projection_dim");
        _eps = md.GetFloat32("clip.vision.attention.layer_norm_epsilon");
        if (hidden != E || heads != Heads || hidden / heads != HeadDim) throw new NotSupportedException("unexpected qwen3vl_merger vision geometry (1152 = 16 x 72 expected)");
        if (_ff % 8 != 0) throw new NotSupportedException($"feed_forward_length {_ff} is not a multiple of 8");
        var t = gguf.TensorsByName;
        if (t.ContainsKey("v.class_embd") || t.ContainsKey("v.pre_ln.weight")) throw new NotSupportedException("a CLS token / pre-LayerNorm is not part of the qwen3vl_merger graph");
        if (t["v.position_embd.weight"].Shape[1] != GridPos * GridPos) throw new NotSupportedException("position table is not 48x48");

        _dummy = Own(device.AllocateDeviceLocal(256));
        _submit = device.CreateSubmitContext();
        try
        {
            using var staging = VulkanStagingBuffer.Create(device, 64L * 1024 * 1024);

            // One place for every tensor whose device bytes are its file bytes: the weight route first (DirectStorage, then zero-copy import), staging only when it declines;
            // the ledger records which happened and why, so nothing is copied silently (rule 3).
            VulkanDevice.Buffer Up(string n, nint ptr, QuantizationType qt, int outDim, int inDim)
            {
                // The same decision as UploadRawQuantMatrix (route first, ring only when it declines), written out so that the route / staged attribution comes from this call's
                // own return value and not from the policy's process-wide counters, which concurrent loads (another model, another encoder) would also move.
                long up = Dequantize.RowByteSize(inDim, qt) * outDim;
                WeightBytes += up;
                if (VulkanWeightImportPolicy.TryImport(device, ptr, up, out var routed)) { DirectOrImportedBytes += up; return routed!; }
                string reason = VulkanWeightImportPolicy.LastFallbackReason;   // text only: informational, may belong to a concurrent load
                var b = device.AllocateDeviceLocal(up);
                staging.UploadBytes(ptr, up, b);
                VulkanWeightImportPolicy.NoteStaged(ptr, up);
                StagedBytes += up; _staged.Add((n, up, reason));
                return b;
            }

            VulkanDevice.Buffer F32(string n)
            {
                if (!t.TryGetValue(n, out var d)) throw new InvalidDataException($"mmproj tensor {n} missing");
                if (d.QuantizationType != QuantizationType.F32) throw new InvalidDataException($"{n} is {d.QuantizationType}; the vision contract keeps it F32");
                long cnt = 1; for (int i = 0; i < d.Shape.Rank; i++) cnt *= d.Shape[i];
                return Own(Up(n, gguf.TensorDataPointer(d), QuantizationType.F32, 1, checked((int)cnt)));
            }
            Mat M(string n)
            {
                if (!t.TryGetValue(n, out var d)) throw new InvalidDataException($"mmproj tensor {n} missing");
                int inDim = (int)d.Shape[0], outDim = (int)d.Shape[1];
                uint wt;
                if (d.QuantizationType == QuantizationType.Q8_0)
                {
                    if (inDim % 32 != 0) throw new NotSupportedException($"{n}: Q8_0 with K = {inDim} (not a multiple of 32)");
                    wt = 0;
                }
                else if (d.QuantizationType == QuantizationType.F16) wt = 1;   // read in place by the GEMM's F16 path (ffn_down: K = 4304)
                else throw new NotSupportedException($"{n} is {d.QuantizationType}; the Vulkan vision tower reads Q8_0 / F16 matrices in place and refuses to widen anything else (CLAUDE.md precision rule 2).");
                if (inDim % 8 != 0) throw new NotSupportedException($"{n}: K = {inDim} is not a multiple of 8");
                return new Mat { Buf = Own(Up(n, gguf.TensorDataPointer(d), d.QuantizationType, outDim, inDim)), In = inDim, Out = outDim, Wt = wt };
            }
            // Converts (and for the patch kernel folds) an F32 table to the embed precision through one transient native buffer (the only host copy; F32 position table is read in place).
            VulkanDevice.Buffer Embed(string name, ReadOnlySpan<float> src, bool inPlaceF32Ptr, nint ptr)
            {
                long cnt = src.Length;
                if (embedPrecision == VisionEmbedPrecision.F32)
                {
                    if (inPlaceF32Ptr) return Own(Up(name, ptr, QuantizationType.F32, 1, checked((int)cnt)));
                    long up = cnt * 4;
                    var b = Own(device.AllocateDeviceLocal(up));   // registered before the upload: a failed upload must not leak it
                    fixed (float* s = src) staging.UploadBytes((nint)s, up, b);
                    WeightBytes += up; StagedBytes += up; _staged.Add((name, up, "folded on the host (W0 + W1): not the source bytes"));
                    return b;
                }
                long nb = cnt * 2;
                nint tmp = (nint)NativeMemory.AlignedAlloc((nuint)nb, 64);
                try
                {
                    var dst = new Span<ushort>((void*)tmp, checked((int)cnt));
                    if (embedPrecision == VisionEmbedPrecision.F16) for (int i = 0; i < dst.Length; i++) dst[i] = BitConverter.HalfToUInt16Bits((Half)src[i]);
                    else for (int i = 0; i < dst.Length; i++) dst[i] = Bf16(src[i]);
                    var buf = Own(device.AllocateDeviceLocal(nb));   // registered before the upload: a failed upload must not leak it
                    staging.UploadBytes(tmp, nb, buf);
                    WeightBytes += nb; StagedBytes += nb; _staged.Add((name, nb, $"converted F32 -> {embedPrecision}: not the source bytes"));
                    return buf;
                }
                finally { NativeMemory.AlignedFree((void*)tmp); }
            }

            // patch kernels: the two temporal kernels folded (W = W0 + W1) in F32 on the host, then stored per the embed precision
            long kCount = (long)E * 3 * P * P;
            var d0 = t["v.patch_embd.weight"]; var d1 = t["v.patch_embd.weight.1"];
            if (d0.QuantizationType != QuantizationType.F32 || d1.QuantizationType != QuantizationType.F32) throw new InvalidDataException("patch_embd kernels are expected F32");
            var foldPtr = (float*)NativeMemory.AlignedAlloc((nuint)(kCount * sizeof(float)), 64);   // native, not a managed array (CLAUDE.md memory rules)
            try
            {
                var w0 = new ReadOnlySpan<float>((void*)gguf.TensorDataPointer(d0), (int)kCount);
                var w1 = new ReadOnlySpan<float>((void*)gguf.TensorDataPointer(d1), (int)kCount);
                for (long i = 0; i < kCount; i++) foldPtr[i] = w0[(int)i] + w1[(int)i];
                _patchW = Embed("v.patch_embd.weight+.1 (folded)", new ReadOnlySpan<float>(foldPtr, (int)kCount), false, 0);
            }
            finally { NativeMemory.AlignedFree(foldPtr); }
            var dp = t["v.position_embd.weight"];
            if (dp.QuantizationType != QuantizationType.F32) throw new InvalidDataException("position_embd is expected F32");
            int posCount = GridPos * GridPos * E;
            _posW = Embed("v.position_embd.weight", new ReadOnlySpan<float>((void*)gguf.TensorDataPointer(dp), posCount), true, gguf.TensorDataPointer(dp));
            _patchB = F32("v.patch_embd.bias");
            _postLnW = F32("v.post_ln.weight"); _postLnB = F32("v.post_ln.bias");
            _blocks = new Block[_nLayer];
            for (int il = 0; il < _nLayer; il++)
            {
                string B(string s) => $"v.blk.{il}.{s}";
                _blocks[il] = new Block
                {
                    Ln1W = F32(B("ln1.weight")), Ln1B = F32(B("ln1.bias")), Ln2W = F32(B("ln2.weight")), Ln2B = F32(B("ln2.bias")),
                    QkvB = F32(B("attn_qkv.bias")), OB = F32(B("attn_out.bias")), UpB = F32(B("ffn_up.bias")), DownB = F32(B("ffn_down.bias")),
                    Qkv = M(B("attn_qkv.weight")), O = M(B("attn_out.weight")), Up = M(B("ffn_up.weight")), Down = M(B("ffn_down.weight")),
                };
                var b0 = _blocks[il];
                if (b0.Qkv.In != E || b0.Qkv.Out != 3 * E || b0.O.In != E || b0.O.Out != E || b0.Up.In != E || b0.Up.Out != _ff || b0.Down.In != _ff || b0.Down.Out != E)
                    throw new NotSupportedException("unexpected qwen3vl_merger block geometry");
            }
            _mm0 = M("mm.0.weight"); _mm1 = M("mm.2.weight"); _mm0B = F32("mm.0.bias"); _mm1B = F32("mm.2.bias");
            if (_mm0.In != 4 * E || _mm0.Out != 4 * E || _mm1.In != 4 * E || _mm1.Out != _outDim) throw new NotSupportedException("unexpected qwen3vl_merger projector geometry");
        }
        catch
        {
            _submit.Dispose();
            foreach (var b in _owned) b.Dispose();
            _owned.Clear();
            throw;
        }
    }

    private VulkanDevice.Buffer Own(VulkanDevice.Buffer b) { _owned.Add(b); return b; }

    /// <summary>Round-to-nearest-even float to bfloat16 bits.</summary>
    private static ushort Bf16(float f)
    {
        uint bits = BitConverter.SingleToUInt32Bits(f);
        if (float.IsNaN(f)) return (ushort)((bits >> 16) | 0x0040);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return (ushort)(bits >> 16);
    }

    /// <inheritdoc/>
    public int CountTokens(int width, int height) => QwenVlImagePreprocessor.CountTokens(width, height, _overLimit);

    // ───────────────────────────── scratch ─────────────────────────────

    private int ActBytes => _act == Inkling2ActFormat.F32 ? 4 : 2;

    private VulkanDevice.Buffer Scratch(long bytes) { var b = _device.AllocateDeviceLocal(Math.Max(256, bytes)); _scratch.Add(b); return b; }

    private void ReleaseScratch()
    {
        foreach (var b in _scratch) b.Dispose();
        _scratch.Clear();
        _pix = _rope = _x = _xn = _qkv = _att = _hid = _out = null!;
        _npos = 0; _pixCap = 0; _outCap = 0;
    }

    private long ScratchBytes() => _scratch.Sum(b => b.Size);

    private void EnsureScratch(long n, long pixBytes, long outBytes)
    {
        if (_npos >= n && _pixCap >= pixBytes && _outCap >= outBytes && _x is not null) return;
        ReleaseScratch();
        long rowsB = n * E * ActBytes;
        _x = Scratch(rowsB); _xn = Scratch(rowsB); _att = Scratch(rowsB);
        _qkv = Scratch(n * 3 * E * ActBytes);
        _hid = Scratch(n * _ff * ActBytes);            // up-projection output; reused as the projector's mm.0 output (n/4 rows x 4608) at the end
        _rope = Scratch(n * 72 * 2);
        _pix = Scratch(pixBytes);
        _out = Scratch(outBytes);
        _npos = n; _pixCap = pixBytes; _outCap = outBytes;
        foreach (var k in _kernels.Values) k.InvalidateDescriptorCache();
    }

    // ───────────────────────────── kernels & recording ─────────────────────────────

    private OlalaKernel Kernel(string name, int buffers, int pushWords, params uint[] spec)
    {
        string suffix = _act == Inkling2ActFormat.F16 ? "_f16act" : _act == Inkling2ActFormat.F32 ? "_f32act" : "";
        name += suffix;
        string key = name + "|" + string.Join(",", spec);
        if (!_kernels.TryGetValue(key, out var k)) _kernels[key] = k = new OlalaKernel(_device, _spvDir, name, buffers, pushWords, spec);
        return k;
    }

    private void Run(OlalaKernel k, ReadOnlySpan<uint> push, uint gx, uint gy, uint gz, params VulkanDevice.Buffer[] bufs)
    {
        if (_recorded) KernelSupport.ComputeToComputeBarrier(_cmd);
        _recorded = true;
        k.Record(_cmd, bufs, push, gx, gy, gz);
    }

    private void Begin()
    {
        _submit.Begin();
        _cmd = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(_cmd);
        _recorded = false;
    }

    private void Flush() { _submit.SubmitAndWait(); Begin(); }

    private static uint F(float f) => BitConverter.SingleToUInt32Bits(f);

    /// <summary><c>Y = epi(W X + bias)</c>: <paramref name="x"/> [T][W.In] -> <paramref name="y"/> [T][W.Out] (EPI 5: the F16 embeddings into <paramref name="y"/>).</summary>
    private void Gemm(Mat w, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int T, uint epi, VulkanDevice.Buffer bias)
    {
        var k = Kernel("qvl_gemm", 5, 3, epi, w.Wt);
        uint gx = (uint)((w.Out + 63) / 64), gy = (uint)((T + 63) / 64);
        Run(k, [(uint)w.Out, (uint)w.In, (uint)T], gx, gy, 1, w.Buf, x, epi == 5 ? _dummy : y, bias, epi == 5 ? y : _dummy);
    }

    private OlalaKernel RawKernel(string name, int buffers, int pushWords, params uint[] spec)
    {
        string key = name + "|" + string.Join(",", spec);
        if (!_kernels.TryGetValue(key, out var k)) _kernels[key] = k = new OlalaKernel(_device, _spvDir, name, buffers, pushWords, spec);
        return k;
    }

    /// <summary>
    /// <see cref="Gemm"/> for a site that may carry vision LoRA (#2170). An adapted site is split: the GEMM runs with the bias-only epilogue (or the residual add), then the delta
    /// joins and the epilogue the fused kernel would have run is finished by <c>vit_lora_apply</c>; an unadapted site keeps the fused kernel. <paramref name="tempAct"/> holds the
    /// pre-store rows of the F16-output GEMM (epilogue 5).
    /// </summary>
    private void GemmA(int index, string site, Mat w, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int T, uint epi, VulkanDevice.Buffer bias, VulkanDevice.Buffer? tempAct = null)
    {
        if (!_loraOn || !_lora!.Has(index, site)) { Gemm(w, x, y, T, epi, bias); return; }
        if (epi == 5)
        {
            Gemm(w, x, tempAct!, T, 0, bias);
            _lora.Apply(index, site, 0, x, null, w.In, T, w.In, 0, 0, 0, tempAct!, w.Out, 4, yh: y);
        }
        else if (epi == 2)
        {
            Gemm(w, x, y, T, 2, bias);
            _lora.Apply(index, site, 0, x, null, w.In, T, w.In, 0, 0, 0, y, w.Out, 0);
        }
        else
        {
            Gemm(w, x, y, T, 0, bias);
            _lora.Apply(index, site, 0, x, null, w.In, T, w.In, 0, 0, 0, y, w.Out, epi == 0 ? 0u : 1u);
        }
    }

    private uint GeluEpi => Mutant == QwenVlVisionMutant.GeluErf ? 6u : 1u;

    private void LayerNorm(VulkanDevice.Buffer x, VulkanDevice.Buffer gamma, VulkanDevice.Buffer beta, VulkanDevice.Buffer y, int rows)
        => Run(Kernel("qvl_layernorm", 4, 2), [(uint)rows, F(_eps)], (uint)rows, 1, 1, x, gamma, beta, y);

    private float[] DownloadAct(VulkanDevice.Buffer b, int rows, int cols)
    {
        long count = (long)rows * cols;
        var res = new float[count];
        if (_act == Inkling2ActFormat.F32) { _device.Download(b, res); return res; }
        var raw = new float[(count + 1) / 2];
        _device.Download(b, raw);
        var u = MemoryMarshal.Cast<float, ushort>(raw.AsSpan());
        if (_act == Inkling2ActFormat.F16) for (long i = 0; i < count; i++) res[i] = (float)BitConverter.UInt16BitsToHalf(u[(int)i]);
        else for (long i = 0; i < count; i++) res[i] = BitConverter.UInt32BitsToSingle((uint)u[(int)i] << 16);
        return res;
    }

    private void TraceBuf(string name, VulkanDevice.Buffer b, int rows, int cols)
    {
        if (Trace is null) return;
        Flush();
        var data = DownloadAct(b, rows, cols);
        if (name.StartsWith("layer_out-") || name == "inp_pos_emb") { float m = 0; foreach (float v in data) m = Math.Max(m, Math.Abs(v)); if (name == "inp_pos_emb") TracePeakAbs = 0; TracePeakAbs = Math.Max(TracePeakAbs, m); }
        Trace(name, data, rows, cols);
    }

    // ───────────────────────────── encode ─────────────────────────────

    /// <inheritdoc/>
    public ImageEmbeddings Encode(DecodedImage image, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        lock (_lock)
        {
            var hostSw = System.Diagnostics.Stopwatch.StartNew();
            var (w, h) = QwenVlImagePreprocessor.PlanSize(image.Width, image.Height, _overLimit);
            long px = (long)w * h * 3;
            nint f32 = (nint)NativeMemory.AlignedAlloc((nuint)(px * 4), 64);
            nint f16 = (nint)NativeMemory.AlignedAlloc((nuint)(px * 2), 64);
            try
            {
                QwenVlImagePreprocessor.Normalize(image, new Span<float>((void*)f32, checked((int)px)), swapRgb: false, _overLimit);
                var src = new ReadOnlySpan<float>((void*)f32, checked((int)px));
                var dst = new Span<Half>((void*)f16, checked((int)px));
                for (int i = 0; i < src.Length; i++) dst[i] = (Half)src[i];   // the reference's F16 im2col rounds the pixels the same way
                return EncodeHalfPixels(new ReadOnlySpan<byte>((void*)f16, checked((int)(px * 2))), w, h, image.ContentHash, hostSw, cancellationToken);
            }
            finally { NativeMemory.AlignedFree((void*)f32); NativeMemory.AlignedFree((void*)f16); }
        }
    }

    /// <summary>Refuses, naming the site, any factor pair this tower has no matching linear for (same table as the CPU encoder).</summary>
    internal void ValidateAdapter(ILoraAdapter adapter)
        => VulkanVisionLora.Validate(adapter, "Qwen3-VL (qwen3vl_merger)", _nLayer, (index, site) => site switch
        {
            VisionLoraSites.PatchEmbd or VisionLoraSites.PatchEmbd1 => (3 * P * P, E),
            VisionLoraSites.AttnQkv => (E, 3 * E),
            VisionLoraSites.AttnOut => (E, E),
            VisionLoraSites.FfnUp => (E, _ff),
            VisionLoraSites.FfnDown => (_ff, E),
            VisionLoraSites.Mm0 => (_mm0.In, _mm0.Out),
            VisionLoraSites.Mm2 => (_mm1.In, _mm1.Out),
            _ => null,
        });

    /// <inheritdoc/>
    public ImageEmbeddings Encode(DecodedImage image, ILoraAdapter? adapter, CancellationToken cancellationToken = default)
    {
        if (!VisionLoraSites.HasVision(adapter)) return Encode(image, cancellationToken);
        ArgumentNullException.ThrowIfNull(image);
        ValidateAdapter(adapter!);
        lock (_lock)
        {
            _adapter = adapter;
            try
            {
                var result = Encode(image, cancellationToken);
                result.VisionAdapterIdentity = VisionLoraSites.IdentityOf(adapter);
                return result;
            }
            finally { _adapter = null; _loraOn = false; _lora?.End(); }
        }
    }

    /// <summary>Encodes an already-normalised, F16-rounded HWC image whose sides are multiples of 32 (what the CPU encoder's <c>EncodeNormalized</c> takes, rounded).</summary>
    internal ImageEmbeddings EncodeHalfPixels(ReadOnlySpan<byte> halfPixels, int W, int H, string hash, System.Diagnostics.Stopwatch? hostSw = null, CancellationToken ct = default)
    {
        lock (_lock)
        {
            if (W % (P * 2) != 0 || H % (P * 2) != 0) throw new ArgumentException("image sides must be multiples of 32");
            int gw = W / P, gh = H / P, n = gw * gh;
            int mw = gw / 2, mh = gh / 2, nm = mw * mh;
            var sw = System.Diagnostics.Stopwatch.StartNew();
            try
            {
                EnsureScratch(n, (long)W * H * 3 * 2, (long)nm * _outDim * 2);
                LastPeakScratchBytes = ScratchBytes();
                var rope = BuildRopeTable(gw, gh);
                var result = new ImageEmbeddings(mw, mh, _outDim, hash);
                try
                {
                    _device.Upload(halfPixels, _pix);
                    _device.Upload(MemoryMarshal.AsBytes(rope.AsSpan()), _rope);
                    LastHostSeconds = hostSw?.Elapsed.TotalSeconds ?? 0;
                    sw.Restart();
                    Begin();
                    RecordTower(W, gw, gh, n, nm, ct);
                    _submit.SubmitAndWait();
                    _device.Download(_out, MemoryMarshal.Cast<Half, float>(result.Rows));
                    AfterDownload?.Invoke(result.Rows);
                    if (_act == Inkling2ActFormat.F16 && !AllFinite(result.Rows))
                    {
                        // Runtime guard (as the Inkling 2 Vulkan ViT): the tower is stateless, so a non-finite F16 result is recomputed in BF16 (full F32 exponent range).
                        Bf16Fallbacks++;
                        _act = Inkling2ActFormat.Bf16;
                        try
                        {
                            Begin();
                            RecordTower(W, gw, gh, n, nm, ct);
                            _submit.SubmitAndWait();
                            _device.Download(_out, MemoryMarshal.Cast<Half, float>(result.Rows));
                        }
                        finally { _act = Inkling2ActFormat.F16; }
                        if (!AllFinite(result.Rows))
                            throw new InvalidOperationException("qwen3vl Vulkan vision tower: the embeddings are non-finite in F16 and again in the BF16 fallback; the image or the mmproj is not usable.");
                    }
                    return result;
                }
                catch { result.Dispose(); throw; }
            }
            finally
            {
                LastGpuSeconds = sw.Elapsed.TotalSeconds;
                if (ScratchBytes() > ScratchKeepBytes) ReleaseScratch();
            }
        }
    }

    internal static bool AllFinite(ReadOnlySpan<Half> rows)
    {
        foreach (var h in rows) if (!Half.IsFinite(h)) return false;
        return true;
    }

    private void RecordTower(int W, int gw, int gh, int n, int nm, CancellationToken ct)
    {
        _loraOn = _adapter is not null;
        if (_loraOn)
        {
            _lora ??= new VulkanVisionLora(_device, _nLayer, _dummy, (name, b, pw, spec) => Kernel(name, b, pw, spec),
                (k, push, gx, gy, gz, bufs) => Run(k, push, gx, gy, gz, bufs), () => { foreach (var kk in _kernels.Values) kk.InvalidateDescriptorCache(); });
            _lora.Tap = LoraTap; _lora.UploadFault = LoraUploadFault;
            _lora.Begin(_adapter!, n, LoraMutant);
        }
        // 1. patch embedding + bias + position embedding, tokens in 2x2 merge-block order -> x
        uint wt = _embedPrecision switch { VisionEmbedPrecision.F32 => 0u, VisionEmbedPrecision.F16 => 1u, _ => 2u };
        uint raster = Mutant == QwenVlVisionMutant.RasterOrder ? 1u : 0u, half = Mutant == QwenVlVisionMutant.PosembHalfPixel ? 1u : 0u;
        Run(Kernel("qvl_patch_embd", 5, 5, wt, raster, half), [(uint)gw, (uint)gh, (uint)W, (uint)GridPos, (uint)n], (uint)(E / 64), (uint)((n + 63) / 64), 1, _pix, _patchW, _posW, _x, _patchB);
        if (_loraOn && (_lora!.Has(0, VisionLoraSites.PatchEmbd) || _lora.Has(0, VisionLoraSites.PatchEmbd1)))
        {
            // The delta is a linear over the im2col rows: gather them once, add each adapted kernel's delta to the embedding (both temporal kernels see the same frame).
            var rows = _lora.Rows((long)n * 768 * 2);
            Run(RawKernel("vit_im2col", 2, 3, 16u, raster), [(uint)gw, (uint)W, (uint)n], (uint)(((long)n * 768 + 255) / 256), 1, 1, _pix, rows);
            foreach (string site in new[] { VisionLoraSites.PatchEmbd, VisionLoraSites.PatchEmbd1 })
                _lora.Apply(0, site, 1, _dummy, rows, 768, n, 768, 0, 0, 0, _x, E, 0);
        }
        TraceBuf("inp_pos_emb", _x, n, E);

        var x = _x; var xn = _xn;
        bool bigSeq = n > 2048;
        float scale = Mutant == QwenVlVisionMutant.WrongAttnScale ? 0.125f : 1.0f / MathF.Sqrt(HeadDim);
        for (int il = 0; il < _nLayer; il++)
        {
            ct.ThrowIfCancellationRequested();
            var b = _blocks[il];
            LayerNorm(x, b.Ln1W, b.Ln1B, xn, n);
            GemmA(il, VisionLoraSites.AttnQkv, b.Qkv, xn, _qkv, n, 0, b.QkvB);
            Run(Kernel("qvl_rope", 2, 1, Mutant == QwenVlVisionMutant.RopeAdjacentPairs ? 1u : 0u), [(uint)n], (uint)n, 1, 1, _qkv, _rope);
            int qChunk = bigSeq ? 2048 : ((n + 15) / 16) * 16;
            var attn = Kernel("qvl_attn", 2, 3);
            for (int q0 = 0; q0 < n; q0 += qChunk)
            {
                int blocks = (Math.Min(qChunk, n - q0) + 15) / 16;
                Run(attn, [(uint)n, (uint)q0, F(scale)], (uint)blocks, Heads, 1, _qkv, _att);
                if (bigSeq) Flush();
            }
            GemmA(il, VisionLoraSites.AttnOut, b.O, _att, x, n, 2, b.OB);
            LayerNorm(x, b.Ln2W, b.Ln2B, xn, n);
            GemmA(il, VisionLoraSites.FfnUp, b.Up, xn, _hid, n, GeluEpi, b.UpB);
            // FfnDownZero: ffn_down read as zeros (the FFN branch adds nothing); FfnDownFirstBlockOnly: only block 0 applies it (GPU-only mutants, the CPU encoder ignores them)
            if (Mutant == QwenVlVisionMutant.FfnDownZero || (Mutant == QwenVlVisionMutant.FfnDownFirstBlockOnly && il > 0)) { }
            else GemmA(il, VisionLoraSites.FfnDown, b.Down, _hid, x, n, 2, b.DownB);
            if (Trace is not null) TraceBuf($"layer_out-{il}", x, n, E);
            else if (bigSeq) Flush();
        }

        // 2. post-LayerNorm, 2x2 merge (four consecutive rows = the [nm][4608] view of x), mm.0 + tanh-GELU, mm.2 -> F16 embeddings
        var proj = x;
        if (Mutant != QwenVlVisionMutant.NoPostLn) { LayerNorm(x, _postLnW, _postLnB, xn, n); proj = xn; }
        TraceBuf("post_ln", proj, n, E);
        GemmA(0, VisionLoraSites.Mm0, _mm0, proj, _hid, nm, GeluEpi, _mm0B);
        GemmA(0, VisionLoraSites.Mm2, _mm1, _hid, _out, nm, 5, _mm1B, tempAct: _qkv);
    }

    /// <summary>
    /// RoPE table (F16, per token 72 halves: cosY[18] sinY[18] cosX[18] sinX[18]) in token order: the CPU's float angles (<c>pos * theta_scale^i</c> by repeated multiplication as
    /// <c>ggml_rope_cache_init</c>, theta_scale = 10000^(-2/36)), rounded to F16.
    /// </summary>
    internal ushort[] BuildRopeTable(int gw, int gh)
    {
        int n = gw * gh, mw = gw / 2;
        bool raster = Mutant == QwenVlVisionMutant.RasterOrder, swap = Mutant == QwenVlVisionMutant.RopeAxesSwapped;
        var tab = new ushort[(long)n * 72];
        float thetaScale = MathF.Pow(10000.0f, -2.0f / 36);
        for (int t = 0; t < n; t++)
        {
            int px, py;
            if (raster) { px = t % gw; py = t / gw; }
            else { int blk = t / 4, inner = t % 4; px = (blk % mw) * 2 + (inner & 1); py = (blk / mw) * 2 + (inner >> 1); }
            float ty = swap ? px : py, tx = swap ? py : px;
            for (int i = 0; i < 18; i++)
            {
                tab[t * 72 + i] = BitConverter.HalfToUInt16Bits((Half)MathF.Cos(ty)); tab[t * 72 + 18 + i] = BitConverter.HalfToUInt16Bits((Half)MathF.Sin(ty));
                tab[t * 72 + 36 + i] = BitConverter.HalfToUInt16Bits((Half)MathF.Cos(tx)); tab[t * 72 + 54 + i] = BitConverter.HalfToUInt16Bits((Half)MathF.Sin(tx));
                ty *= thetaScale; tx *= thetaScale;
            }
        }
        return tab;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (var k in _kernels.Values) k.Dispose();
        _kernels.Clear();
        _submit.Dispose();
        _lora?.Dispose();
        ReleaseScratch();
        foreach (var b in _owned) b.Dispose();
        _owned.Clear();
        if (_ownsGguf) _gguf.Dispose();
    }
}
