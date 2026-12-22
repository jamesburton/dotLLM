using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Vision;
using DotLLM.Models.Gguf;
using DotLLM.Models.Vision;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Vulkan vision tower + projector of Muse Glimmer 1.5 (<c>mmproj-Muse-Glimmer-1.5-30B-INT4.gguf</c>, projector <c>muse-glimmer-1.5</c>; issue #2447). Same graph and parity details as the CPU
/// <see cref="MuseGlimmerVisionEncoder"/> (docs/MUSE_GLIMMER_VISION.md).
/// </summary>
/// <remarks>
/// <para>Storage: activations are F16 (<see cref="ActFormat"/>; a non-finite F16 result re-encodes that image in BF16, <see cref="Bf16Fallbacks"/>); F32 exists only in registers and shared
/// memory. Q4_1, Q8_0 and BF16 matrices are read in place and decoded in the GEMM tile load. The patch and position tables (F32 in the file) are converted once to F16, biases and norm gains
/// stay F32 as in the file, the RoPE table is F16. No score or mask matrix is stored: attention runs per (start, length) window segment.</para>
/// <para>Fusions: patch GEMM + position resampling + window permutation; RoPE, GELU and the residual adds in the GEMM epilogues; post-LN + un-permutation + 2x2 pixel shuffle in one store.</para>
/// </remarks>
public sealed unsafe class VulkanMuseGlimmerVisionEncoder : IImageEncoder
{
    private sealed class Mat { public required VulkanDevice.Buffer Buf; public required int In, Out; public required uint Wt; }

    private sealed class Block
    {
        public required VulkanDevice.Buffer Ln1W, Ln1B, Ln2W, Ln2B, QB, KB, VB, OB, UpB, DownB;
        public required Mat Q, K, V, O, Up, Down;
    }

    private const int E = 1536, Heads = 16, P = MuseGlimmerImagePreprocessor.PatchSize, PatchIn = 3 * P * P, GridPos = 32, SparseFactor = 4;
    private const uint EpiBias = 0, EpiGelu = 1, EpiResidual = 2, EpiRope = 3, EpiGeluNoBias = 4, EpiF16 = 5;
    private const float MaxOutputAbs = 60000f;
    /// <summary>Storage scale of the residual stream: it reaches about 2e5 in the late blocks on every real image (|x| 195,584 on shapes640x480; q, k, v, the attention output and the FFN
    /// hidden state stay below 7,600), past the F16 maximum. A power of two is exact, so F16 keeps its 11-bit precision with 5x headroom.</summary>
    internal const float ResScale = 1f / 16;   // the CPU encoder's bound: beyond it the F16 rows are not usable

    private readonly VulkanDevice _device;
    private readonly string _spvDir;
    private readonly string? _spvOverride;
    private readonly GgufFile _gguf;
    private readonly bool _coopmat;
    private readonly Block[] _blocks;
    private readonly VulkanDevice.Buffer _patchW, _posW, _preLnW, _preLnB, _postLnW, _postLnB, _dummy;
    private VulkanDevice.Buffer? _patchW0;   // PatchW0Only mutant only
    private readonly Mat _mm0, _mm1, _mm2;
    private readonly int _nLayer, _outDim, _ff, _maxTokens;
    private readonly float _eps;
    private readonly VisionEmbedPrecision _embedPrecision;
    private readonly VisionEmbedPrecision _vecPrecision;
    private uint VecSpec => _vecPrecision switch { VisionEmbedPrecision.F32 => 0u, VisionEmbedPrecision.F16 => 1u, _ => 2u };

    /// <summary>Storage of biases and LayerNorm gains / shifts on the device.</summary>
    public VisionEmbedPrecision VectorPrecision => _vecPrecision;

    /// <summary>Host time of the one-time F32 to F16 conversion of the patch and position tables at load (the host bounce of #2447's PR), seconds.</summary>
    public double TableConvertSeconds { get; private set; }
    private readonly List<VulkanDevice.Buffer> _owned = new();
    private readonly Dictionary<string, OlalaKernel> _kernels = new();
    private readonly VulkanDevice.SubmitContext _submit;
    private readonly object _lock = new();
    private nint _cmd;
    private bool _recorded;

    private readonly List<VulkanDevice.Buffer> _scratch = new();
    private VulkanDevice.Buffer _pix = null!, _perm = null!, _rope = null!, _x = null!, _xn = null!, _q = null!, _k = null!, _v = null!, _att = null!, _hid = null!, _out = null!;
    private long _rowCap, _pixCap, _outCap;

    private Inkling2ActFormat _act;
    private VulkanVisionLora? _lora;
    private ILoraAdapter? _adapter;
    private bool _loraOn;

    /// <summary>Test seam: deliberately wrong behaviour. <see cref="MuseGlimmerVisionMutant.GeluTanh"/> is refused here: it lives in the shader and is judged by the kernel tests.</summary>
    internal MuseGlimmerVisionMutant Mutant { get; set; }

    /// <summary>Test seam: deliberately wrong vision-LoRA application.</summary>
    internal VisionLoraMutant LoraMutant { get; set; }

    /// <summary>Test seam: receives the tensor name of every site a delta was recorded for.</summary>
    internal Action<string>? LoraTap { get; set; }

    /// <summary>Test seam: as <c>MuseGlimmerVisionEncoder.BlockInputOverride</c>: a returned hidden state (window order, n x 1536) replaces block <c>il</c>'s input, rounded to the activation format.</summary>
    internal Func<int, float[]?>? BlockInputOverride { get; set; }

    /// <summary>Test seam: named intermediate activations widened to float, under the CPU encoder's checkpoint names (<c>after_sp_perm</c>, <c>pre_ln</c>, <c>layer_out-N</c>, <c>encoder_out</c>,
    /// <c>projected</c>). Forces a submit per checkpoint.</summary>
    internal Action<string, float[], int, int>? Trace { get; set; }

    /// <summary>Profiling seam: stages left out of the tower (the result is meaningless); the time difference is that stage's cost.</summary>
    [Flags] internal enum Stages { None = 0, Attention = 1, Qkv = 2, AttnOut = 4, FfnUp = 8, FfnDown = 16, Projector = 32 }

    /// <summary>Profiling seam: see <see cref="Stages"/>.</summary>
    internal Stages SkipStages { get; set; }

    /// <summary>Test seam: with <see cref="Trace"/>, also the per-block q, k, v, attention output and FFN hidden state (range measurements).</summary>
    internal bool TraceInternals { get; set; }

    /// <summary>Test seam: runs on the downloaded embeddings before the finite check (poisons them to prove the BF16 fallback).</summary>
    internal Action<Span<Half>>? AfterDownload { get; set; }

    /// <summary>Position-table resampling at the borders: true (default) = HF zero padding, false = clamp (llama.cpp, env <c>DOTLLM_GLIMMER_POSEMB=clamp</c>). As the CPU encoder.</summary>
    internal bool PosembZeroPadding { get; set; } = !string.Equals(Environment.GetEnvironmentVariable(MuseGlimmerVisionEncoder.PosembEnvVar), "clamp", StringComparison.OrdinalIgnoreCase);

    /// <summary>True when the cooperative-matrix GEMM runs (a 64-lane device with F16 cooperative matrices); otherwise the scalar GEMM.</summary>
    public bool UsesCooperativeMatrix => _coopmat;

    /// <summary>Activation storage format: F16 (default) or BF16 (env <c>DOTLLM_VISION_ACT</c>). Accumulation is F32 in both.</summary>
    public Inkling2ActFormat ActFormat => _act;

    /// <summary>Encodes whose F16 result was non-finite and was recomputed in BF16.</summary>
    public int Bf16Fallbacks { get; private set; }

    /// <summary>Scratch kept resident after a call (default 128 MB); a larger working set is released when the call ends.</summary>
    public long ScratchKeepBytes { get; set; } = 128L << 20;

    /// <summary>Device scratch bytes the last call needed.</summary>
    public long LastPeakScratchBytes { get; private set; }

    /// <summary>Weight bytes on the device (imported matrices count their size in the file).</summary>
    public long WeightBytes { get; private set; }

    /// <summary>Weight bytes that reached the device without a host copy (host-page import or DirectStorage, <see cref="VulkanWeightImportPolicy"/>), and bytes it staged through host memory.</summary>
    public long ImportedWeightBytes { get; private set; }

    /// <inheritdoc cref="ImportedWeightBytes"/>
    public long StagedWeightBytes { get; private set; }

    /// <summary>Device bytes held by the resident adapter's factors and scratch (0 without one).</summary>
    public long LoraDeviceBytes => _lora?.DeviceBytes ?? 0;

    /// <summary>Wall time of the last call's GPU part (upload, all dispatches, download), seconds.</summary>
    public double LastGpuSeconds { get; private set; }

    /// <inheritdoc/>
    public int EmbeddingDimension => _outDim;

    /// <inheritdoc/>
    public bool SupportsVisionLora => true;

    /// <summary>Opens <paramref name="mmprojPath"/> and loads the encoder onto <paramref name="device"/>.</summary>
    /// <param name="device">The device the tower runs on.</param>
    /// <param name="mmprojPath">The <c>mmproj-*.gguf</c> file.</param>
    /// <param name="spvDir">Directory of the compiled shaders.</param>
    /// <param name="maxTokens">Merged-token cap per image; default from the environment.</param>
    /// <param name="embedPrecision">Storage of the patch and position tables (default F16).</param>
    /// <param name="allowCoopmat">False forces the scalar GEMM tile.</param>
    /// <param name="vectorPrecision">Storage of biases and LayerNorm gains / shifts (F32 in the file): by default BF16 when that is lossless (every value already a BF16 value), else F16 (BF16 when a value is outside the F16 range); F32 is the measurement arm.</param>
    public static VulkanMuseGlimmerVisionEncoder Load(VulkanDevice device, string mmprojPath, string spvDir, int? maxTokens = null, VisionEmbedPrecision? embedPrecision = null, bool allowCoopmat = true,
        VisionEmbedPrecision? vectorPrecision = null)
    {
        ArgumentNullException.ThrowIfNull(device);
        var gguf = GgufFile.Open(mmprojPath);
        try { return new VulkanMuseGlimmerVisionEncoder(device, gguf, spvDir, maxTokens ?? MuseGlimmerImagePreprocessor.MaxTokensFromEnvironment(), embedPrecision, allowCoopmat, vectorPrecision); }
        catch { gguf.Dispose(); throw; }   // a declined mmproj / device must not leak the mapping: the caller falls back to the CPU encoder
    }

    private VulkanMuseGlimmerVisionEncoder(VulkanDevice device, GgufFile gguf, string spvDir, int maxTokens, VisionEmbedPrecision? embedPrecision, bool allowCoopmat, VisionEmbedPrecision? vectorPrecision)
    {
        var md = gguf.Metadata;
        string projector = md.GetStringOrDefault("clip.vision.projector_type");
        if (md.GetStringOrDefault("general.architecture") != "clip" || projector != "muse-glimmer-1.5")
            throw new NotSupportedException($"not a muse-glimmer-1.5 mmproj (general.architecture clip, clip.vision.projector_type muse-glimmer-1.5; got '{projector}')");
        if (md.GetUInt32("clip.vision.patch_size") != P || md.GetUInt32("clip.vision.spatial_merge_size") != MuseGlimmerImagePreprocessor.Merge)
            throw new NotSupportedException("muse-glimmer mmproj with a patch size / merge other than 14 / 2 is not supported");
        if (!device.HasSubgroupArithmetic) throw new NotSupportedException("the Muse Glimmer Vulkan vision kernels need subgroup arithmetic");
        if (!device.HasClusteredSubgroupOps) throw new NotSupportedException("the Muse Glimmer Vulkan attention kernel needs clustered subgroup operations");
        if (!device.NumericFeatures.StorageBuffer16BitAccess) throw new NotSupportedException("the Muse Glimmer Vulkan vision kernels need storageBuffer16BitAccess");

        _device = device; _gguf = gguf; _spvDir = spvDir; _maxTokens = maxTokens;
        // DOTLLM_GLIMMER_SPV_OVERRIDE: test seam, a directory whose gvit_*.spv replace the shipped ones (mutated shader copies; the tracked files are never edited).
        _spvOverride = Environment.GetEnvironmentVariable("DOTLLM_GLIMMER_SPV_OVERRIDE");
        // DOTLLM_VISION_ACT=f16|bf16: activation storage (default f16). The F32 measurement arm of the other towers does not exist here.
        _act = Environment.GetEnvironmentVariable("DOTLLM_VISION_ACT")?.ToLowerInvariant() switch
        {
            null or "" or "f16" => Inkling2ActFormat.F16,
            "bf16" => Inkling2ActFormat.Bf16,
            var other => throw new ArgumentException($"DOTLLM_VISION_ACT='{other}': the Muse Glimmer Vulkan tower takes f16 or bf16."),
        };
        // The patch and position tables default to F16, not the other towers' BF16: this tower amplifies small input differences strongly (Report_OneLsbSensitivity).
        _embedPrecision = embedPrecision
            ?? (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(Inkling2VisionEncoder.EmbedPrecisionEnvVar)) ? VisionEmbedPrecision.F16 : Inkling2VisionEncoder.EmbedPrecisionFromEnvironment());
        _coopmat = allowCoopmat && F16GemmCoopmatVariant.Blocked128x128x4.IsSupportedOn(device, spvDir);

        _nLayer = (int)md.GetUInt32("clip.vision.block_count");
        int hidden = (int)md.GetUInt32("clip.vision.embedding_length"), heads = (int)md.GetUInt32("clip.vision.attention.head_count");
        _ff = (int)md.GetUInt32("clip.vision.feed_forward_length");
        _outDim = (int)md.GetUInt32("clip.vision.projection_dim");
        _eps = md.GetFloat32("clip.vision.attention.layer_norm_epsilon");
        if (hidden != E || heads != Heads) throw new NotSupportedException("unexpected muse-glimmer vision geometry");
        var t = gguf.TensorsByName;

        _submit = device.CreateSubmitContext();
        long imported0 = VulkanWeightImportPolicy.ImportedBytes + VulkanWeightImportPolicy.DirectBytes, staged0 = VulkanWeightImportPolicy.StagedBytes;
        try
        {
            _dummy = Own(device.AllocateDeviceLocal(256));
            using var staging = VulkanStagingBuffer.Create(device, 64L * 1024 * 1024);

            nint F32Ptr(string n, out int count)
            {
                if (!t.TryGetValue(n, out var d)) throw new InvalidDataException($"mmproj tensor {n} missing");
                if (d.QuantizationType != QuantizationType.F32) throw new InvalidDataException($"{n} is {d.QuantizationType}; the vision contract keeps it F32");
                long c = 1;
                for (int i = 0; i < d.Shape.Rank; i++) c *= d.Shape[i];
                count = checked((int)c);
                return gguf.TensorDataPointer(d);
            }
            // Biases and LayerNorm gains / shifts, 2 bytes each: BF16 when every value is exactly a BF16 value (lossless; true of this file, whose F32 tensors come from a BF16
            // checkpoint), else F16 unless a value is outside its range (then BF16). F32 only as the measurement arm.
            if (vectorPrecision is { } vp) _vecPrecision = vp;
            else
            {
                bool bf16Exact = true, inF16 = true;
                foreach (var (name, d) in t)
                    if (name.StartsWith("v.", StringComparison.Ordinal) && (name.EndsWith(".bias", StringComparison.Ordinal) || name.Contains("ln", StringComparison.Ordinal) && name.EndsWith(".weight", StringComparison.Ordinal))
                        && d.QuantizationType == QuantizationType.F32 && d.Shape.Rank == 1)
                    {
                        var span = new ReadOnlySpan<float>((void*)gguf.TensorDataPointer(d), (int)d.Shape[0]);
                        if (System.Numerics.Tensors.TensorPrimitives.MaxMagnitude(span) > 65504f) inF16 = false;
                        if (bf16Exact) foreach (float f in span) if ((BitConverter.SingleToUInt32Bits(f) & 0xFFFFu) != 0) { bf16Exact = false; break; }
                    }
                _vecPrecision = bf16Exact || !inF16 ? VisionEmbedPrecision.BF16 : VisionEmbedPrecision.F16;
            }
            VulkanDevice.Buffer F32(string n)
            {
                nint p = F32Ptr(n, out int count);
                if (_vecPrecision != VisionEmbedPrecision.F32)
                {
                    var tb = Table(staging, p, 0, count, _vecPrecision);
                    WeightBytes += tb.Size;
                    return Own(tb);
                }
                var b = VulkanQwen3MoeHybridWeights.UploadRawQuantMatrix(device, staging, p, QuantizationType.F32, 1, count, out long up);
                WeightBytes += up;
                return Own(b);
            }
            Mat M(string n)
            {
                if (!t.TryGetValue(n, out var d)) throw new InvalidDataException($"mmproj tensor {n} missing");
                uint wt = d.QuantizationType switch
                {
                    QuantizationType.Q8_0 => 0u,
                    QuantizationType.Q4_1 => 1u,
                    QuantizationType.BF16 => 2u,
                    _ => throw new NotSupportedException($"{n} is {d.QuantizationType}; the Muse Glimmer Vulkan tower reads Q4_1, Q8_0 and BF16 matrices in place and widens nothing else"),
                };
                int inDim = (int)d.Shape[0], outDim = (int)d.Shape[1];
                if (inDim % 32 != 0 || outDim % 2 != 0) throw new NotSupportedException($"{n}: {inDim} x {outDim} does not fit the GEMM (K a multiple of 32, M even)");
                var b = VulkanQwen3MoeHybridWeights.UploadRawQuantMatrix(device, staging, gguf.TensorDataPointer(d), d.QuantizationType, outDim, inDim, out long up);
                WeightBytes += up;
                return new Mat { Buf = Own(b), In = inDim, Out = outDim, Wt = wt };
            }

            // The two temporal kernels see the same still frame, so their sum is one kernel.
            nint w0 = F32Ptr("v.patch_embd.weight", out int n0), w1 = F32Ptr("v.patch_embd.weight.1", out int n1), pos = F32Ptr("v.position_embd.weight", out int np);
            if (n0 != E * PatchIn || n1 != n0) throw new InvalidDataException("unexpected patch-embedding shape");
            if (np != GridPos * GridPos * E) throw new NotSupportedException("unexpected position-embedding grid");
            var tableClock = System.Diagnostics.Stopwatch.StartNew();
            _patchW = Own(Table(staging, w0, w1, n0));
            _posW = Own(Table(staging, pos, 0, np));
            TableConvertSeconds = tableClock.Elapsed.TotalSeconds;
            WeightBytes += _patchW.Size + _posW.Size;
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
            ImportedWeightBytes = VulkanWeightImportPolicy.ImportedBytes + VulkanWeightImportPolicy.DirectBytes - imported0 - _tableImportBytes;   // the tables' imports are transient
            StagedWeightBytes = VulkanWeightImportPolicy.StagedBytes - staged0;
            if (_mm0.In != 4 * E || _mm1.In != _mm0.Out || _mm1.Out > 4 * E || _mm2.In != _mm1.Out || _mm2.Out != _outDim || _outDim > 4 * _ff)
                throw new InvalidDataException("unexpected muse-glimmer projector geometry");
        }
        catch
        {
            _submit.Dispose();
            foreach (var b in _owned) b.Dispose();
            _owned.Clear();
            throw;
        }
    }

    /// <summary>An F32 table (plus <paramref name="add"/> when non-zero) in the embedding storage format, converted once through a transient native buffer.</summary>
    private VulkanDevice.Buffer Table(VulkanStagingBuffer staging, nint src, nint add, int count) => Table(staging, src, add, count, _embedPrecision);

    private VulkanDevice.Buffer Table(VulkanStagingBuffer staging, nint src, nint add, int count, VisionEmbedPrecision precision)
    {
        bool f32 = precision == VisionEmbedPrecision.F32;
        long bytes = (long)count * (f32 ? 4 : 2);
        if (!f32 && TryTableOnDevice(src, add, count, precision, bytes) is { } direct) return direct;
        nint tmp = (nint)NativeMemory.AlignedAlloc((nuint)bytes, 64);
        try
        {
            float* a = (float*)src, b = (float*)add;
            for (int i = 0; i < count; i++)
            {
                float v = b is null ? a[i] : a[i] + b[i];
                if (f32) ((float*)tmp)[i] = v;
                else ((ushort*)tmp)[i] = precision == VisionEmbedPrecision.F16 ? BitConverter.HalfToUInt16Bits((Half)v) : Bf16(v);
            }
            var buf = _device.AllocateDeviceLocal(bytes);
            try { staging.UploadBytes(tmp, bytes, buf); }
            catch { buf.Dispose(); throw; }
            return buf;
        }
        finally { NativeMemory.AlignedFree((void*)tmp); }
    }

    /// <summary>
    /// The direct route (CLAUDE.md rule 3): the F32 table's file pages are imported in place (UMA) and narrowed on the device; the imports are released afterwards. Null when the import is
    /// declined (a discrete GPU, a sub-page tensor): the caller converts on the host instead.
    /// </summary>
    private VulkanDevice.Buffer? TryTableOnDevice(nint src, nint add, int count, VisionEmbedPrecision precision, long bytes)
    {
        long srcBytes = (long)count * 4;
        // DirectStorage's persistent load only ENQUEUES the read (it lands at the model's seal), so a kernel run straight after would read unfilled memory:
        // the transient batch waits for the read. Otherwise the file pages are imported in place (UMA), which needs no wait.
        var items = add != 0 ? new[] { (src, srcBytes), (add, srcBytes) } : new[] { (src, srcBytes) };
        List<VulkanDevice.Buffer>? direct = null;
        VulkanDevice.Buffer? ia = null, ib = null;
        if (VulkanWeightImportPolicy.TryDirectTransientBatch(_device, items, out var got)) { direct = got; ia = got[0]; ib = add != 0 ? got[1] : null; }
        try
        {
            if (direct is null)
            {
                if (!VulkanWeightImportPolicy.TryImport(_device, src, srcBytes, out ia, allowDirect: false)) return null;
                if (add != 0 && !VulkanWeightImportPolicy.TryImport(_device, add, srcBytes, out ib, allowDirect: false)) return null;
            }
            var buf = _device.AllocateDeviceLocal(bytes);
            try
            {
                var k = RawKernel("gvit_table", 3, 2, precision == VisionEmbedPrecision.BF16 ? 1u : 0u);
                _submit.Begin();
                KernelSupport.HostToComputeBarrier(_submit.CommandBuffer);
                k.Record(_submit.CommandBuffer, [ia!, ib ?? ia!, buf], [(uint)count, add != 0 ? 1u : 0u], (uint)((count + 255) / 256), 1, 1);
                _submit.SubmitAndWait();
            }
            catch { buf.Dispose(); throw; }
            DeviceConvertedTableBytes += bytes;
            _tableImportBytes += direct is null ? srcBytes * (add != 0 ? 2 : 1) : 0;
            return buf;
        }
        finally
        {
            if (direct is not null) VulkanWeightImportPolicy.ReleaseDirectTransientBatch(_device, direct);
            else { ia?.Dispose(); ib?.Dispose(); }
        }
    }

    /// <summary>Bytes of F16 / BF16 tables (patch, position, and the bias / norm vectors) produced on the device from imported F32 pages, without a host bounce.</summary>
    public long DeviceConvertedTableBytes { get; private set; }
    private long _tableImportBytes;

    private VulkanDevice.Buffer Own(VulkanDevice.Buffer b) { _owned.Add(b); return b; }

    /// <summary>Round-to-nearest-even float to bfloat16 bits.</summary>
    private static ushort Bf16(float f)
    {
        uint bits = BitConverter.SingleToUInt32Bits(f);
        if (float.IsNaN(f)) return (ushort)((bits >> 16) | 0x0040);
        return (ushort)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
    }

    private ushort ToAct(float f) => _act == Inkling2ActFormat.F16 ? BitConverter.HalfToUInt16Bits((Half)f) : Bf16(f);

    /// <inheritdoc/>
    public int CountTokens(int width, int height) => MuseGlimmerImagePreprocessor.CountTokens(width, height, _maxTokens);

    // ───────────────────────────── scratch ─────────────────────────────

    private VulkanDevice.Buffer Scratch(long bytes) { var b = _device.AllocateDeviceLocal(Math.Max(256, bytes)); _scratch.Add(b); return b; }

    private void ReleaseScratch()
    {
        foreach (var b in _scratch) b.Dispose();
        _scratch.Clear();
        _rowCap = _pixCap = _outCap = 0;
    }

    private long ScratchBytes() => _scratch.Sum(b => b.Size);

    private void EnsureScratch(long n, long pixBytes, long outBytes)
    {
        if (_rowCap >= n && _pixCap >= pixBytes && _outCap >= outBytes) return;
        ReleaseScratch();
        long rows = n * E * 2;
        _x = Scratch(rows); _xn = Scratch(rows); _q = Scratch(rows); _k = Scratch(rows); _v = Scratch(rows); _att = Scratch(rows);
        _hid = Scratch(n * _ff * 2);
        _rope = Scratch(n * 96 * 2); _perm = Scratch(n * 4);
        _pix = Scratch(pixBytes); _out = Scratch(outBytes);
        _rowCap = n; _pixCap = pixBytes; _outCap = outBytes;
        foreach (var k in _kernels.Values) k.InvalidateDescriptorCache();
    }

    // ───────────────────────────── kernels & recording ─────────────────────────────

    private OlalaKernel Kernel(string name, int buffers, int pushWords, params uint[] spec) => RawKernel(name + (_act == Inkling2ActFormat.F16 ? "_f16act" : ""), buffers, pushWords, spec);

    private OlalaKernel RawKernel(string name, int buffers, int pushWords, params uint[] spec)
    {
        string key = name + "|" + string.Join(",", spec);
        if (_kernels.TryGetValue(key, out var k)) return k;
        bool ovr = !string.IsNullOrEmpty(_spvOverride) && File.Exists(Path.Combine(_spvOverride, name + ".spv"));
        return _kernels[key] = new OlalaKernel(_device, ovr ? _spvOverride! : _spvDir, name, buffers, pushWords, spec);
    }

    private void Run(OlalaKernel k, ReadOnlySpan<uint> push, uint gx, uint gy, uint gz, bool barrier, params VulkanDevice.Buffer[] bufs)
    {
        if (_recorded && barrier) KernelSupport.ComputeToComputeBarrier(_cmd);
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

    private void Gemm(Mat w, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int rows, uint epi, VulkanDevice.Buffer? bias, bool barrier = true)
    {
        bool cm = _coopmat && _act == Inkling2ActFormat.F16;   // the cooperative-matrix tile stages its inputs in F16: the BF16 arm exists for its range, so it takes the F32-staged scalar tile
        int tile = cm ? 128 : 64;
        Run(Kernel(cm ? "gvit_gemm_cm" : "gvit_gemm", 5, 4, epi, w.Wt, VecSpec), [(uint)w.Out, (uint)w.In, (uint)rows, F(ResScale)], (uint)((w.Out + tile - 1) / tile), (uint)((rows + tile - 1) / tile), 1, barrier,
            w.Buf, x, y, bias ?? _dummy, epi == EpiRope ? _rope : _dummy);
    }

    /// <summary>
    /// <see cref="Gemm"/> at a site that may carry vision LoRA. An adapted site runs the GEMM without its epilogue, adds the delta, then finishes (GELU, RoPE, F16 store); any other site keeps the
    /// fused kernel. <paramref name="barrier"/> false lets an unadapted GEMM overlap its siblings.
    /// </summary>
    private void Site(int index, string site, Mat w, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int rows, uint epi, VulkanDevice.Buffer? bias = null, VulkanDevice.Buffer? temp = null, bool barrier = true)
    {
        if (!_loraOn || !_lora!.Has(index, site)) { Gemm(w, x, y, rows, epi, bias, barrier); return; }
        bool gelu = epi is EpiGelu or EpiGeluNoBias, f16 = epi == EpiF16;
        var target = f16 ? temp! : y;
        Gemm(w, x, target, rows, epi == EpiResidual ? EpiResidual : EpiBias, bias ?? _lora.ZeroBias(w.Out));
        _lora.Apply(index, site, 0, x, null, w.In, rows, w.In, 0, 0, 0, target, w.Out, gelu ? 5u : f16 ? 4u : 0u, yh: f16 ? y : null, scaleMul: epi == EpiResidual ? ResScale : 1f);   // vit_lora_apply: 0 add, 4 add + F16 store, 5 add + erf GELU
        if (epi == EpiRope) Rope(y, rows, neox: false);
    }

    private void Rope(VulkanDevice.Buffer y, int rows, bool neox) => Run(Kernel("gvit_rope", 2, 1, neox ? 1u : 0u), [(uint)rows], 3, (uint)rows, 1, true, y, _rope);

    /// <summary>LayerNorm; <paramref name="scaledInput"/>: x is the residual stream (stored times <see cref="ResScale"/>), <paramref name="outScale"/> multiplies the output.</summary>
    private void LayerNorm(VulkanDevice.Buffer x, VulkanDevice.Buffer gamma, VulkanDevice.Buffer beta, VulkanDevice.Buffer y, int rows, bool scaledInput, float outScale = 1f, uint mode = 0, int gw = 0)
        => Run(Kernel("gvit_layernorm", 5, 4, mode, VecSpec), [(uint)rows, F(scaledInput ? _eps * ResScale * ResScale : _eps), (uint)gw, F(outScale)], (uint)rows, 1, 1, true, x, gamma, beta, y, mode == 0 ? _dummy : _perm);

    private void TraceBuf(string name, VulkanDevice.Buffer b, int rows, int cols, bool half = false, float scale = 1f)
    {
        if (Trace is null) return;
        Flush();
        int count = checked(rows * cols);
        var raw = new float[(count + 1) / 2];
        _device.Download(b, raw);
        var u = MemoryMarshal.Cast<float, ushort>(raw.AsSpan());
        var res = new float[count];
        half |= _act == Inkling2ActFormat.F16;
        for (int i = 0; i < count; i++) res[i] = (half ? (float)BitConverter.UInt16BitsToHalf(u[i]) : BitConverter.UInt32BitsToSingle((uint)u[i] << 16)) / scale;
        Trace(name, res, rows, cols);
    }

    // ───────────────────────────── encode ─────────────────────────────

    /// <summary>Refuses, naming the site, any factor pair this tower has no matching linear for (same table as the CPU encoder).</summary>
    internal void ValidateAdapter(ILoraAdapter adapter)
        => VulkanVisionLora.Validate(adapter, "Muse Glimmer 1.5 (muse-glimmer-1.5)", _nLayer, (index, site) => site switch
        {
            VisionLoraSites.PatchEmbd or VisionLoraSites.PatchEmbd1 => (PatchIn, E),
            VisionLoraSites.AttnQ or VisionLoraSites.AttnK or VisionLoraSites.AttnV or VisionLoraSites.AttnOut => (E, E),
            VisionLoraSites.FfnUp => (E, _ff),
            VisionLoraSites.FfnDown => (_ff, E),
            VisionLoraSites.Mm0 => (_mm0.In, _mm0.Out),
            VisionLoraSites.Mm1 => (_mm1.In, _mm1.Out),
            VisionLoraSites.Mm2 => (_mm2.In, _mm2.Out),
            _ => null,
        });

    /// <inheritdoc/>
    public ImageEmbeddings Encode(DecodedImage image, CancellationToken cancellationToken = default) => Encode(image, null, cancellationToken);

    /// <inheritdoc/>
    public ImageEmbeddings Encode(DecodedImage image, ILoraAdapter? adapter, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        bool lora = VisionLoraSites.HasVision(adapter);
        if (lora) ValidateAdapter(adapter!);
        lock (_lock)
        {
            var (w, h) = MuseGlimmerImagePreprocessor.GridSize(image.Width, image.Height, _maxTokens);
            int px = checked(w * h * 3), halves = (px + 1) & ~1;
            nint f32 = (nint)NativeMemory.AlignedAlloc((nuint)px * 4, 64), f16 = (nint)NativeMemory.AlignedAlloc((nuint)halves * 2, 64);
            _adapter = lora ? adapter : null;
            try
            {
                MuseGlimmerImagePreprocessor.Normalize(image, _maxTokens, new Span<float>((void*)f32, px));
                var dst = new Span<Half>((void*)f16, halves);
                dst[^1] = Half.Zero;
                System.Numerics.Tensors.TensorPrimitives.ConvertToHalf(new ReadOnlySpan<float>((void*)f32, px), dst);
                var result = EncodeLocked(MemoryMarshal.AsBytes(dst), w, h, image.ContentHash, cancellationToken);
                if (lora) result.VisionAdapterIdentity = VisionLoraSites.IdentityOf(adapter);
                return result;
            }
            finally
            {
                _adapter = null; _loraOn = false; _lora?.End();
                NativeMemory.AlignedFree((void*)f32); NativeMemory.AlignedFree((void*)f16);
            }
        }
    }

    private ImageEmbeddings EncodeLocked(ReadOnlySpan<byte> halfPixels, int W, int H, string hash, CancellationToken ct)
    {
        int gw = W / P, gh = H / P, n = gw * gh, mw = gw / 2, mh = gh / 2, nm = mw * mh;
        var perm = new int[n]; var inv = new int[n];
        var segments = new List<(int Start, int Len)>();
        MuseGlimmerVisionEncoder.BuildWindows(gw, gh, perm, inv, segments);
        var rope = BuildRopeTable(gw, gh, perm, swapAxes: Mutant == MuseGlimmerVisionMutant.RopeAxesSwapped);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        try
        {
            EnsureScratch(n, halfPixels.Length, (long)nm * _outDim * 2);
            LastPeakScratchBytes = ScratchBytes();
            _device.Upload(halfPixels, _pix);
            _device.Upload(MemoryMarshal.AsBytes(perm.AsSpan()), _perm);
            _device.Upload(MemoryMarshal.AsBytes(rope.AsSpan()), _rope);
            var result = new ImageEmbeddings(mw, mh, _outDim, hash);
            try
            {
                Forward(result.Rows);
                AfterDownload?.Invoke(result.Rows);
                if (_act == Inkling2ActFormat.F16 && !float.IsFinite(MaxAbs(result.Rows)))
                {
                    // The tower is stateless: an F16 overflow anywhere is recomputed in BF16 (the full F32 exponent range) instead of returning NaN rows.
                    Bf16Fallbacks++;
                    _act = Inkling2ActFormat.Bf16;
                    try { Forward(result.Rows); }
                    finally { _act = Inkling2ActFormat.F16; }
                }
                float max = MaxAbs(result.Rows);
                if (!(max <= MaxOutputAbs)) throw new InvalidOperationException($"projected image embeddings reach {max}, beyond the F16 range");
                return result;
            }
            catch { result.Dispose(); throw; }
        }
        finally
        {
            LastGpuSeconds = sw.Elapsed.TotalSeconds;
            if (ScratchBytes() > ScratchKeepBytes) ReleaseScratch();
        }

        void Forward(Span<Half> rows)
        {
            Begin();
            RecordTower(W, gw, gh, n, nm, segments, ct);
            _submit.SubmitAndWait();
            _device.Download(_out, MemoryMarshal.Cast<Half, float>(rows));
        }
    }

    /// <summary>Largest |value|, or +infinity when any element is not finite.</summary>
    internal static float MaxAbs(ReadOnlySpan<Half> rows)
    {
        int max = 0;
        foreach (ushort u in MemoryMarshal.Cast<Half, ushort>(rows)) max = Math.Max(max, u & 0x7FFF);   // half magnitudes order as integers
        return max >= 0x7C00 ? float.PositiveInfinity : (float)BitConverter.UInt16BitsToHalf((ushort)max);
    }

    private void RecordTower(int W, int gw, int gh, int n, int nm, List<(int Start, int Len)> segments, CancellationToken ct)
    {
        if (Mutant == MuseGlimmerVisionMutant.GeluTanh) throw new NotSupportedException("GeluTanh is judged by the kernel tests, not through the encoder");
        _loraOn = _adapter is not null;
        if (_loraOn)
        {
            _lora ??= new VulkanVisionLora(_device, _nLayer, _dummy, (name, b, pw, spec) => Kernel(name, b, pw, spec),
                (k, push, gx, gy, gz, bufs) => Run(k, push, gx, gy, gz, true, bufs), () => { foreach (var kk in _kernels.Values) kk.InvalidateDescriptorCache(); });
            _lora.Tap = LoraTap;
            _lora.Begin(_adapter!, n, LoraMutant);
        }

        // 1. patch + position embedding in window order, pre-LN
        var patchW = _patchW;
        if (Mutant == MuseGlimmerVisionMutant.PatchW0Only)
        {
            if (_patchW0 is null)
            {
                using var staging = VulkanStagingBuffer.Create(_device, 16L * 1024 * 1024);
                _patchW0 = Own(Table(staging, _gguf.TensorDataPointer(_gguf.TensorsByName["v.patch_embd.weight"]), 0, E * PatchIn));
            }
            patchW = _patchW0;
        }
        uint wt = _embedPrecision switch { VisionEmbedPrecision.F32 => 0u, VisionEmbedPrecision.F16 => 1u, _ => 2u };
        uint flags = (PosembZeroPadding ? 1u : 0u) | (Mutant == MuseGlimmerVisionMutant.PosembTransposed ? 2u : 0u);
        Run(Kernel("gvit_patch_embd", 5, 5, wt), [(uint)gw, (uint)gh, (uint)W, (uint)n, flags], E / 64, (uint)((n + 63) / 64), 1, true, _pix, patchW, _posW, _x, _perm);
        if (_loraOn && (_lora!.Has(0, VisionLoraSites.PatchEmbd) || _lora.Has(0, VisionLoraSites.PatchEmbd1)))
        {
            var rows = _lora.Rows((long)n * PatchIn * 2);
            Run(RawKernel("gvit_im2col", 3, 3), [(uint)gw, (uint)W, (uint)n], (PatchIn + 255) / 256, (uint)n, 1, true, _pix, rows, _perm);
            _lora.Apply(0, VisionLoraSites.PatchEmbd, 1, _dummy, rows, PatchIn, n, PatchIn, 0, 0, 0, _x, E, 0);
            _lora.Apply(0, VisionLoraSites.PatchEmbd1, 1, _dummy, rows, PatchIn, n, PatchIn, 0, 0, 0, _x, E, 0);
        }
        TraceBuf("after_sp_perm", _x, n, E);
        var x = _x; var xn = _xn;
        LayerNorm(x, _preLnW, _preLnB, xn, n, scaledInput: false, outScale: ResScale);   // from here on x holds the residual stream times ResScale
        (x, xn) = (xn, x);
        TraceBuf("pre_ln", x, n, E, scale: ResScale);

        // 2. blocks. Submits are cut at about 8,192 rows of block work, and a long attention into 2,048-query chunks, so no submit outlives the GPU watchdog.
        bool neox = Mutant == MuseGlimmerVisionMutant.RopeNeox;
        uint qkEpi = neox ? EpiBias : EpiRope;
        var all = new List<(int Start, int Len)> { (0, n) };
        var attn = Kernel("gvit_attn", 4, 3);
        int pending = 0;
        for (int il = 0; il < _nLayer; il++)
        {
            ct.ThrowIfCancellationRequested();
            var b = _blocks[il];
            if (BlockInputOverride?.Invoke(il) is { } injected)
            {
                var bits = new ushort[n * E];
                for (int i = 0; i < bits.Length; i++) bits[i] = ToAct(injected[i] * ResScale);
                _submit.SubmitAndWait();
                _device.Upload(MemoryMarshal.AsBytes(bits.AsSpan()), x);
                Begin();
            }
            bool global = Mutant == MuseGlimmerVisionMutant.GlobalPatternOffByOne
                ? il == _nLayer - 1 || (il % SparseFactor == 0 && il > 0)
                : il == _nLayer - 1 || (il + 1) % SparseFactor == 0;
            if (Mutant == MuseGlimmerVisionMutant.NoWindows) global = true;

            LayerNorm(x, b.Ln1W, b.Ln1B, xn, n, scaledInput: true);
            if ((SkipStages & Stages.Qkv) == 0)
            {
                Site(il, VisionLoraSites.AttnQ, b.Q, xn, _q, n, qkEpi, b.QB);
                Site(il, VisionLoraSites.AttnK, b.K, xn, _k, n, qkEpi, b.KB, barrier: false);   // reads xn, writes its own buffer: no hazard with its siblings
                Site(il, VisionLoraSites.AttnV, b.V, xn, _v, n, EpiBias, b.VB, barrier: false);
            }
            if (neox) { Rope(_q, n, true); Rope(_k, n, true); }
            bool barrier = true;
            foreach (var (start, len) in (SkipStages & Stages.Attention) != 0 ? [] : global ? all : segments)
                for (int q0 = 0; q0 < len; q0 += 2048)
                {
                    Run(attn, [(uint)start, (uint)len, (uint)q0], (uint)((Math.Min(2048, len - q0) + 63) / 64), Heads, 1, barrier, _q, _k, _v, _att);
                    barrier = false;                                                         // segments and query chunks write disjoint rows
                    if (len > 4096) { Flush(); barrier = true; }
                }
            if ((SkipStages & Stages.AttnOut) == 0) Site(il, VisionLoraSites.AttnOut, b.O, _att, x, n, EpiResidual, b.OB);
            LayerNorm(x, b.Ln2W, b.Ln2B, xn, n, scaledInput: true);
            if ((SkipStages & Stages.FfnUp) == 0) Site(il, VisionLoraSites.FfnUp, b.Up, xn, _hid, n, EpiGelu, b.UpB);
            if ((SkipStages & Stages.FfnDown) == 0) Site(il, VisionLoraSites.FfnDown, b.Down, _hid, x, n, EpiResidual, b.DownB);
            if (Trace is not null && TraceInternals)
            {
                TraceBuf($"q-{il}", _q, n, E); TraceBuf($"k-{il}", _k, n, E); TraceBuf($"v-{il}", _v, n, E); TraceBuf($"att-{il}", _att, n, E); TraceBuf($"ffn_hid-{il}", _hid, n, _ff);
            }
            if (Trace is not null) TraceBuf($"layer_out-{il}", x, n, E, scale: ResScale);
            else if ((pending += n) >= 8192) { Flush(); pending = 0; }
        }

        // 3. post-LN + un-permute + pixel shuffle -> merged rows [nm][6144] (the bytes of n rows), then the projector
        uint shuffle = Mutant switch { MuseGlimmerVisionMutant.ShuffleConcat => 2u, MuseGlimmerVisionMutant.NoPostLn => 3u, _ => 1u };
        LayerNorm(x, _postLnW, _postLnB, _q, n, scaledInput: true, mode: shuffle, gw: gw);
        TraceBuf("encoder_out", _q, nm, 4 * E);
        if ((SkipStages & Stages.Projector) != 0) return;
        Site(0, VisionLoraSites.Mm0, _mm0, _q, _hid, nm, EpiGeluNoBias);
        Site(0, VisionLoraSites.Mm1, _mm1, _hid, _k, nm, Mutant == MuseGlimmerVisionMutant.MissingSecondGelu ? EpiF16 : EpiGeluNoBias, temp: _v);
        Site(0, VisionLoraSites.Mm2, _mm2, _k, _out, nm, EpiF16, temp: _hid);
        TraceBuf("projected", _out, nm, _outDim, half: true);
    }

    /// <summary>The F16 RoPE table [n][96], window order: cos_w[24] sin_w[24] cos_h[24] sin_h[24]; float angles by repeated multiplication as the CPU encoder (<c>ggml_rope_cache_init</c>).</summary>
    internal static ushort[] BuildRopeTable(int gw, int gh, int[] perm, bool swapAxes = false)
    {
        static ushort[] Axis(int count)   // [count][48]: cos[24] sin[24] of the 1-indexed position
        {
            float scale = MathF.Pow(10000.0f, -2.0f / 48);
            var tab = new ushort[count * 48];
            for (int p = 0; p < count; p++)
            {
                float a = p + 1;
                for (int i = 0; i < 24; i++, a *= scale)
                {
                    tab[p * 48 + i] = BitConverter.HalfToUInt16Bits((Half)MathF.Cos(a));
                    tab[p * 48 + 24 + i] = BitConverter.HalfToUInt16Bits((Half)MathF.Sin(a));
                }
            }
            return tab;
        }
        ushort[] wt = Axis(gw), ht = Axis(gh);
        var res = new ushort[perm.Length * 96];
        for (int t = 0; t < perm.Length; t++)
        {
            var wr = wt.AsSpan(perm[t] % gw * 48, 48);
            var hr = ht.AsSpan(perm[t] / gw * 48, 48);
            (swapAxes ? hr : wr).CopyTo(res.AsSpan(t * 96));
            (swapAxes ? wr : hr).CopyTo(res.AsSpan(t * 96 + 48));
        }
        return res;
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
        _gguf.Dispose();
    }
}
