using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;
using DotLLM.Models.Neutrino2;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// Neutrino-2 on the CUDA Inkling 2 host (#2510, epic #2494): Fermion Research's compressed Inkling-2-Mini decoded in place on the GPU, built from its two containers alone (no GGUF).
/// Attention projections are nf 4/5-bit with the r51 rotation on the activation and EoRA, the routed experts are trellis, the embedding and LM head are the tiered vocabulary
/// (nf4 / nf3 / trellis / plain rows), and the router and loop message gates are q8_g64. Every kernel (<c>native/kernels/neutrino2.cu</c>) reads the container bytes as stored and decodes in
/// registers: nothing is widened or kept as a second copy (CLAUDE.md precision rule 2), and every stored activation is F16 (rule 1). The CPU reference is <c>Inkling2TransformerModel.LoadNeutrino2</c>;
/// the structure mirrors the Vulkan host (<c>VulkanInkling2TransformerModel.Neutrino2.cs</c>).
/// </summary>
/// <remarks>
/// <para><b>Load route.</b> mmap'd container -> <c>cuMemcpyHtoD</c> per entry (the existing CUDA loader route: a driver-staged host bounce of the stored bytes; the DirectStorage-to-CUDA route of rule 3 does
/// not exist in this tree). The only bytes that are not a verbatim copy of a container range are small: the BF16 loop message queries, the re-laid-out relative-bias tables and global static conv taps
/// (F32 vectors, as the CPU and Vulkan hosts do), the per-expert (offset, rate) tables, and the 128 KB state-to-code table.</para>
/// <para><b>LoRA.</b> Layer-site LoRA and DoRA run through the host's existing kernels (the deltas read unrotated inputs; g comes from the CPU Neutrino-2 host's norm pass). The embedding LoRA joins the
/// raw decoded row before the token norm; the LM-head LoRA joins the raw logits. A model-site DoRA magnitude is refused by name (no host-readable base table). Image input and the DSpark drafter are refused as on the GGUF path.</para>
/// </remarks>
public sealed unsafe partial class CudaInkling2TransformerModel
{
    /// <summary>An r51 space on the device: sign vector (length n) and the k x k Q (F32, from the Mac container).</summary>
    private sealed class N2Rot
    {
        public required nint Sg, Q;
        public required int N, K;
    }

    /// <summary>An nf projection: the payload is <see cref="Mat.Ptr"/>; scales, EoRA factors and the rotation space belong to it.</summary>
    private sealed class N2Nf
    {
        public required int Bits, Rank;
        public required nint Scales, EoraA, EoraB;
        public required N2Rot Rot;
    }

    /// <summary>One layer's routed experts: the (alpha + payload) range of each bank, the per-expert (offset, rate) tables and the rotation spaces.</summary>
    private sealed class N2Experts
    {
        public required nint GuReg, DnReg, GuEt, DnEt;
        public required N2Rot Gu, Dn;
    }

    private sealed class N2Model
    {
        public required Neutrino2Weights Mac, Srv;
        public bool OwnsContainers;
        public required nint Tab, ExpLut, VocabLut;
        public nint ExpCwt;   // composite state -> codeword table of the expert LUT (0 = two-table path)
        public required float ExpCb, VocabCb;
        public CudaNeutrino2Kernels.EmbedPtrs Emb;
        public CudaNeutrino2Kernels.HeadPtrs Head;
        public N2Rot EmbRot = null!, HeadRot = null!;
        public IReadOnlyList<(string Component, long Bytes)> Plan = [];
    }

    private N2Model? _nu2;
    private CudaNeutrino2Kernels? _n2k;
    private nint _r0, _r1, _r2, _attnRot, _mnRot, _hRot, _hdRot, _bx;

    /// <summary>True when this model runs a Neutrino-2 checkpoint (#2510).</summary>
    public bool IsNeutrino2 => _nu2 is not null;

    /// <summary>Load route of the weights (#2542): bytes uploaded by host-to-device copies from the mmap'd containers, the number of copies, and seconds spent in <c>cuMemAlloc</c> and in <c>cuMemcpyHtoD</c>.</summary>
    public (long Bytes, int Calls, double AllocSeconds, double CopySeconds) Neutrino2Upload { get; private set; }

    /// <summary>Device bytes per component of the Neutrino-2 load (weights as stored, scratch, KV, conv state): the input of the admission check. Empty for a GGUF model.</summary>
    public IReadOnlyList<(string Component, long Bytes)> Neutrino2Plan => _nu2?.Plan ?? [];

    /// <summary>Test seam: the deliberate kernel defect(s) of the Neutrino-2 decoders (default none).</summary>
    internal N2KernelMutant Neutrino2Mutant
    {
        get => _n2k?.Mutant ?? N2KernelMutant.None;
        set { if (_n2k is not null) _n2k.Mutant = value; else if (value != N2KernelMutant.None) throw new InvalidOperationException("not a Neutrino-2 model"); }
    }

    private const int N2EoraRank = 32;

    /// <summary>F16 elements of the extra activation scratch a Neutrino-2 model needs for a chunk of <paramref name="chunk"/> tokens (the r51-rotated copies and the EoRA B x stage).</summary>
    private static long N2ScratchElements(ModelConfig config, int chunk)
    {
        var c = config.Inkling2!;
        long T = chunk, H = config.HiddenSize, qW = (long)config.NumAttentionHeads * config.HeadDim;
        return 3 * T * H + T * qW + T * H + T * c.ExpertUsedCount * c.ExpertFfLength + T * H + T * N2EoraRank;
    }

    private void AllocateN2Scratch()
    {
        int T = _chunk, H = _H;
        _r0 = Act((long)T * H); _r1 = Act((long)T * H); _r2 = Act((long)T * H);
        _attnRot = Act((long)T * _qW); _mnRot = Act((long)T * H); _hRot = Act((long)T * _topk * _ff); _hdRot = Act((long)T * H); _bx = Act((long)T * N2EoraRank);
    }

    // ───────────────────────────── loading ─────────────────────────────

    /// <summary>The Neutrino-2 host's decode switches from the environment (#2542): the batched loop-controller launches (<c>DOTLLM_N2_CUDA_FUSE</c>) and the single-row decode graph (<c>DOTLLM_N2_CUDA_GRAPH</c>). Both default ON; only the value <c>0</c> turns one off.</summary>
    internal static (bool Fuse, bool Graph) ReadDecodeSwitches()
        => (Environment.GetEnvironmentVariable("DOTLLM_N2_CUDA_FUSE") is not "0", Environment.GetEnvironmentVariable("DOTLLM_N2_CUDA_GRAPH") is not "0");

    /// <summary>
    /// Loads Neutrino-2 from its two containers onto CUDA device <paramref name="deviceId"/> with the options of <see cref="CudaInkling2Options.FromEnvironment"/>. The model owns both containers and
    /// disposes them with itself (on a failed load the caller keeps them).
    /// </summary>
    /// <param name="mac">The Mac container (rotations, embedding, side vectors).</param>
    /// <param name="srv">The server container (attention, experts, LM head, q8_g64 side tensors).</param>
    /// <param name="config">The config from <see cref="Neutrino2ConfigExtractor"/>.</param>
    /// <param name="deviceId">CUDA device ordinal.</param>
    /// <param name="ptxDir">PTX directory, or null to auto-detect.</param>
    /// <returns>The model.</returns>
    public static CudaInkling2TransformerModel LoadNeutrino2(Neutrino2Weights mac, Neutrino2Weights srv, ModelConfig config, int deviceId = 0, string? ptxDir = null)
        => LoadNeutrino2(mac, srv, config, deviceId, ptxDir, CudaInkling2Options.FromEnvironment());

    /// <summary>Loads Neutrino-2 with explicit options.</summary>
    /// <param name="mac">The Mac container.</param>
    /// <param name="srv">The server container.</param>
    /// <param name="config">The model configuration.</param>
    /// <param name="deviceId">CUDA device ordinal.</param>
    /// <param name="ptxDir">PTX directory, or null to auto-detect.</param>
    /// <param name="opt">Host options.</param>
    /// <param name="ownsContainers">True (default) when the model disposes the containers with itself.</param>
    /// <returns>The model.</returns>
    public static CudaInkling2TransformerModel LoadNeutrino2(Neutrino2Weights mac, Neutrino2Weights srv, ModelConfig config, int deviceId, string? ptxDir, CudaInkling2Options opt, bool ownsContainers = true)
    {
        ArgumentNullException.ThrowIfNull(mac); ArgumentNullException.ThrowIfNull(srv); ArgumentNullException.ThrowIfNull(config); ArgumentNullException.ThrowIfNull(opt);
        if (mac.Flavor != Neutrino2Flavor.Mac || srv.Flavor != Neutrino2Flavor.Server) throw new ArgumentException("Need the Mac and the server containers.");
        if (config.Architecture != Architecture.Inkling2 || config.Inkling2 is not { } c)
            throw new ArgumentException("CudaInkling2TransformerModel requires an Architecture.Inkling2 configuration.", nameof(config));
        if (config.HeadDim != 128 || config.NumAttentionHeads != 3 * config.NumKvHeads || c.RelativeLength != 16 || c.ConvKernel != 4 || config.HiddenSize > 4096
            || config.HiddenSize % 64 != 0 || c.ExpertUsedCount > 16 || c.ExpertCount > 1024 || config.HiddenSize % 576 != 0 || c.ExpertFfLength % 576 != 0)
            throw new NotSupportedException($"The CUDA Neutrino-2 kernels are written for head_dim 128, 3 query heads per kv head, relative length 16, 4 conv taps, hidden <= 4096 (multiple of 64 and of 576), an expert width that is a " +
                                            $"multiple of 576, at most 1024 experts and top-k <= 16; got head_dim {config.HeadDim}, {config.NumAttentionHeads} q / {config.NumKvHeads} kv heads, relative length {c.RelativeLength}, " +
                                            $"{c.ConvKernel} taps, hidden {config.HiddenSize}, expert width {c.ExpertFfLength}, {c.ExpertCount} experts, top-{c.ExpertUsedCount}.");
        if (opt.MaxChunk < 1 || opt.MaxChunk > 4096) throw new ArgumentOutOfRangeException(nameof(opt), "MaxChunk must be in [1, 4096].");
        _ = new Neutrino2Vocab(mac, srv);   // validates the vocabulary metadata against the entries' byte counts (tier rows, permutation, blob layout) before any pointer is formed from it

        ptxDir = CudaKernels.ResolveAndValidatePtxDirectory(ptxDir);
        if (!File.Exists(Path.Combine(ptxDir, "inkling2.ptx"))) throw new FileNotFoundException("CUDA Inkling 2 requires native/ptx/inkling2.ptx.", Path.Combine(ptxDir, "inkling2.ptx"));
        if (!File.Exists(Path.Combine(ptxDir, CudaNeutrino2Kernels.PtxName))) throw new FileNotFoundException("CUDA Neutrino-2 requires native/ptx/neutrino2.ptx.", Path.Combine(ptxDir, CudaNeutrino2Kernels.PtxName));

        CudaContext? context = null; CudaStream? stream = null; CudaInkling2Kernels? kernels = null; CudaNeutrino2Kernels? n2k = null;
        var allocs = new List<nint>();
        CudaInkling2TransformerModel? model = null;
        try
        {
            context = CudaContext.Create(deviceId); stream = CudaStream.Create();

            // Pass 1 (dry): walk the containers exactly as the upload will and sum the bytes per component. ONE admission check on the whole load, before the first upload: components named, never spilled.
            var dry = new N2Builder(mac, srv, config, c, null);
            dry.Build();
            var plan = new List<(string Component, long Bytes)>(dry.Components.Select(kv => (kv.Key, kv.Value)));
            plan.AddRange(RuntimeComponents(config, opt, N2ScratchElements(config, opt.MaxChunk)));
            long total = plan.Sum(p => p.Bytes);
            CudaAdmission.EnsureFits($"Neutrino-2 model ({total / 1048576.0:F0} MiB: " + string.Join(", ", plan.Select(p => $"{p.Component} {p.Bytes / 1048576.0:F0} MiB")) + ")", total,
                remedies: "Use a smaller prefill chunk (DOTLLM_INKLING2_CUDA_CHUNK), free VRAM held by other processes, or the CPU / Vulkan backend.");

            kernels = new CudaInkling2Kernels(ptxDir);
            n2k = new CudaNeutrino2Kernels(ptxDir);
            var b = new N2Builder(mac, srv, config, c, allocs);
            var (layers, embed, output, tokNorm, outNorm, outRes) = b.Build();
            model = new CudaInkling2TransformerModel(config, context, stream, kernels, null, opt, layers, embed, output, tokNorm, outNorm, outRes, allocs, b.Bytes, b.ControllerBytes);
            model._ptxDir = ptxDir;
            model._nu2 = b.Model; model._n2k = n2k;
            model.Neutrino2Upload = (b.Bytes, b.UploadCalls, b.AllocTicks / (double)System.Diagnostics.Stopwatch.Frequency, b.CopyTicks / (double)System.Diagnostics.Stopwatch.Frequency);
            b.Model.Plan = plan;
            model.AllocateScratch();
            model.AllocateN2Scratch();
            model.AllocateSlots();
            stream.Synchronize();
            b.Model.OwnsContainers = ownsContainers;
            (model.FuseDecode, model.UseDecodeGraph) = ReadDecodeSwitches();
            model.SingleRowTrellis = CudaNeutrino2Kernels.SingleRowDefault;
            if (Environment.GetEnvironmentVariable("DOTLLM_N2_CUDA_PROFILE") is "1") model.EnableStageProfile();
            else if (Environment.GetEnvironmentVariable("DOTLLM_N2_CUDA_PROFILE") is "split") model.EnableStageProfile(split: true);
            return model;
        }
        catch
        {
            if (model is not null) model.Dispose();   // OwnsContainers is still false: the caller keeps the containers
            else
            {
                foreach (nint p in allocs) CudaDriverApi.cuMemFree_v2(p);
                n2k?.Dispose(); kernels?.Dispose(); stream?.Dispose(); context?.Dispose();
            }
            throw;
        }
    }

    /// <summary>The components every Inkling 2 load has besides its weights: activation scratch, KV, conv state, logits.</summary>
    private static IEnumerable<(string Component, long Bytes)> RuntimeComponents(ModelConfig config, CudaInkling2Options opt, long extraScratchElements, int initialContext = 1024)
    {
        var c = config.Inkling2!;
        int slots = c.CacheSlots(config.NumLayers), core = c.CoreLayers;
        int local = 0, global = 0;
        for (int s = 0; s < slots; s++)
        {
            int ip = s < config.NumLayers ? s : c.LoopStart + (s - config.NumLayers) % core;
            if (c.IsLocalLayer[ip]) local++; else global++;
        }
        int kvW = config.NumKvHeads * config.HeadDim;
        int ctx0 = Math.Min(config.MaxSequenceLength, initialContext);
        yield return ($"activation scratch (F16, chunk {opt.MaxChunk})", (ScratchElements(config, opt.MaxChunk) + extraScratchElements) * sizeof(ushort) + (long)opt.MaxChunk * c.ExpertUsedCount * sizeof(int) + (long)opt.MaxChunk * sizeof(int));
        yield return ($"local KV rings ({local} slots x {c.SlidingWindow + opt.MaxChunk} positions)", 2L * (c.SlidingWindow + Math.Max(1, opt.MaxChunk)) * kvW * sizeof(ushort) * local);
        yield return ($"global KV ({global} slots x {ctx0} positions, grows)", 2L * ctx0 * kvW * sizeof(ushort) * global);
        yield return ("short-conv state", (long)slots * (2L * kvW + 2L * config.HiddenSize) * (c.ConvKernel - 1) * sizeof(ushort));
        yield return ("logits (1 row, F32)", (long)config.VocabSize * sizeof(float));
    }

    /// <summary>Global K/V bytes (F16) a context of <paramref name="positions"/> tokens needs on top of the load (the global slots grow by doubling; the local rings are fixed).</summary>
    public long GlobalKvBytesAt(int positions) => 2L * positions * _nkv * _hd * sizeof(ushort) * GlobalSlots;

    /// <summary>
    /// Walks the containers and uploads every tensor the forward reads. With <c>allocs == null</c> it is a dry run: nothing is allocated, pointers are 0, and only <see cref="Components"/> is filled
    /// (the admission plan). Both passes run the same code, so the plan cannot drift from the upload.
    /// </summary>
    private sealed class N2Builder
    {
        private const int Pad = 16;   // the trellis and bit-stream readers may touch a few bytes past a payload's last byte (never used); every buffer is padded
        private readonly Neutrino2Weights _mac, _srv;
        private readonly ModelConfig _cfg;
        private readonly Inkling2Config _c;
        private readonly List<nint>? _allocs;
        private readonly Dictionary<string, N2Rot> _rots = new();
        public Dictionary<string, long> Components { get; } = new();
        public long Bytes { get; private set; }
        public long ControllerBytes { get; private set; }
        public int UploadCalls; public long AllocTicks, CopyTicks;
        public N2Model Model { get; private set; } = null!;
        private bool Dry => _allocs is null;

        public const string CatExperts = "routed-expert banks (trellis, alpha + payloads)", CatAttn = "attention projections (nf4 / nf5, scales, EoRA)", CatVocab = "embedding + LM head (tiered vocabulary)",
            CatSide = "side tensors (q8_g64 router and loop gates, bf16 projections, F32 vectors, r51 spaces)", CatTables = "trellis state table + LUTs + expert tables";

        public N2Builder(Neutrino2Weights mac, Neutrino2Weights srv, ModelConfig cfg, Inkling2Config c, List<nint>? allocs)
        {
            _mac = mac; _srv = srv; _cfg = cfg; _c = c; _allocs = allocs;
        }

        private nint Upload(nint src, long n, string cat)
        {
            Components[cat] = Components.GetValueOrDefault(cat) + n;
            Bytes += n;
            if (Dry) return 0;
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            CudaDriverApi.cuMemAlloc_v2(out nint dev, (nuint)(Math.Max(16, n) + Pad)).ThrowOnError();
            _allocs!.Add(dev);
            long t1 = System.Diagnostics.Stopwatch.GetTimestamp();
            // the load route (#2542): the source is a pageable, file-backed mmap page range, so this synchronous copy is the host bounce (page cache -> driver staging -> VRAM)
            if (n > 0) CudaDriverApi.cuMemcpyHtoD_v2(dev, src, (nuint)n).ThrowOnError();
            long t2 = System.Diagnostics.Stopwatch.GetTimestamp();
            UploadCalls++; AllocTicks += t1 - t0; CopyTicks += t2 - t1;
            return dev;
        }

        private nint Small<T>(ReadOnlySpan<T> data, string cat) where T : unmanaged
        {
            fixed (T* p = data) return Upload((nint)p, (long)data.Length * sizeof(T), cat);
        }

        private nint Entry(Neutrino2Weights w, string key, string cat, long expectBytes = -1)
        {
            var e = w[key];
            if (expectBytes >= 0 && e.Bytes != expectBytes) throw new InvalidDataException($"Neutrino-2 entry '{key}' is {e.Bytes} B, expected {expectBytes}.");
            return Upload((nint)w.Pointer(e), e.Bytes, cat);
        }

        private N2Rot Rot(string prefix, string space) => RotNamed($"{prefix}.sg.{space}", $"{prefix}.Q.{space}");

        private N2Rot RotNamed(string sgName, string qName)
        {
            if (_rots.TryGetValue(sgName, out var r)) return r;
            var sg = _mac[sgName]; var q = _mac[qName];
            if (sg.DType != "<f4" || q.DType != "<f4") throw new InvalidDataException($"Neutrino-2 rotation '{sgName}' is not f32.");
            int k = (int)Math.Round(Math.Sqrt(q.Bytes / 4.0));
            int n = checked((int)(sg.Bytes / 4));
            if (k <= 0 || (long)k * k * 4 != q.Bytes || n > 4096 || n % k != 0 || ((n / k) & (n / k - 1)) != 0 || (n + 255) / 256 > 16)
                throw new InvalidDataException($"Neutrino-2 rotation '{sgName}': n = {n}, Q is {q.Bytes} B; the r51 kernel handles n <= 4096 with n / k a power of two.");
            r = new N2Rot { Sg = Upload((nint)_mac.Pointer(sg), sg.Bytes, CatSide), Q = Upload((nint)_mac.Pointer(q), q.Bytes, CatSide), N = n, K = k };
            _rots[sgName] = r;
            return r;
        }

        /// <summary>An attention projection from the server container (row-major nf, optional EoRA); the activation is rotated by <paramref name="space"/> first.</summary>
        private Mat Nf(int il, string srvSite, int outDim, int inDim, string space)
        {
            string g = srvSite == "o_proj.gate_proj" ? $"L{il}.self_attn.o_proj.gate_proj" : $"L{il}.self_attn.{srvSite}.linear";
            int bits = _srv[g + "/bits"].Value!.Value.GetInt32(), gsize = _srv[g + "/gsize"].Value!.Value.GetInt32();
            if (bits != 4 && bits != 5) throw new NotSupportedException($"{g}: {bits}-bit nf attention is not supported (4 and 5 are).");
            if (gsize != (bits == 4 ? 128 : 64)) throw new InvalidDataException($"{g}: group size {gsize} for {bits}-bit.");
            if (inDim % gsize != 0 || inDim % 8 != 0) throw new InvalidDataException($"{g}: K {inDim} is not a multiple of the scale group {gsize}.");
            long cells = (long)outDim * inDim;
            nint pay = Entry(_srv, g + "/q", CatAttn, cells * bits / 8);
            nint sc = Entry(_srv, g + "/sc", CatAttn, cells / gsize * 2);
            int rank = 0; nint ea = 0, eb = 0;
            if (_srv.TryGet(g + "/eora_A", out var a) && _srv.TryGet(g + "/eora_B", out var b))
            {
                rank = Neutrino2Validate.EoraRank(g, a.Bytes, b.Bytes, outDim, inDim);
                if (rank != N2EoraRank) throw new NotSupportedException($"{g}: EoRA rank {rank} (the host is sized for {N2EoraRank}).");
                ea = Upload((nint)_srv.Pointer(a), a.Bytes, CatAttn);
                eb = Upload((nint)_srv.Pointer(b), b.Bytes, CatAttn);
            }
            var rot = Rot($"L{il:00}", space);
            if (rot.N != inDim) throw new InvalidDataException($"{g}: rotation dim {rot.N} != input {inDim}.");
            return new Mat { Ptr = pay, Qt = QuantizationType.F16, In = inDim, Out = outDim, Nf = new N2Nf { Bits = bits, Rank = rank, Scales = sc, EoraA = ea, EoraB = eb, Rot = rot } };
        }

        private static string SrvKey(string macStyleName) => "side/" + macStyleName["side.".Length..];

        /// <summary>A server side tensor stored natively as bf16 (sink, dynamic conv projections), read in place by the BF16 GEMM.</summary>
        private Mat SideBf16(string macStyleName, int inDim, int outDim)
        {
            var e = _srv[SrvKey(macStyleName)];
            string? dt = e.Value is { } v && v.ValueKind == System.Text.Json.JsonValueKind.Object && v.TryGetProperty("dtype", out var d) ? d.GetString() : null;
            if (dt is null || !dt.Contains("bfloat16")) throw new NotSupportedException($"{e.Key}: {dt} (expected bfloat16).");
            if (inDim % 8 != 0) throw new InvalidDataException($"{e.Key}: K {inDim} is not a multiple of 8.");
            return new Mat { Ptr = Entry(_srv, e.Key, CatSide, (long)inDim * outDim * 2), Qt = QuantizationType.BF16, In = inDim, Out = outDim };
        }

        /// <summary>A server q8_g64 side matrix (row-major [out, in] codes, then f16 scales per 64), read in place.</summary>
        private Mat SideQ8(string macStyleName, int inDim, int outDim)
        {
            var e = _srv[SrvKey(macStyleName)];
            string? mode = e.Value is { } v && v.ValueKind == System.Text.Json.JsonValueKind.Object && v.TryGetProperty("mode", out var m) ? m.GetString() : null;
            if (mode != "q8_g64") throw new NotSupportedException($"{e.Key} is not q8_g64.");
            if (inDim % 64 != 0) throw new NotSupportedException($"{e.Key}: K {inDim} is not a multiple of 64.");
            long cells = (long)inDim * outDim;
            return new Mat { Ptr = Entry(_srv, e.Key, CatSide, cells + cells / 64 * 2), Qt = QuantizationType.F16, In = inDim, Out = outDim, Q8G64 = true };
        }

        private ReadOnlySpan<float> MacF32Span(string name)
        {
            var e = _mac[name];
            if (e.DType != "<f4") throw new InvalidDataException($"{name} is {e.DType}, expected <f4.");
            return MemoryMarshal.Cast<byte, float>(_mac.Bytes(e));
        }

        /// <summary>F32 vector of the Mac container (norm gains, queries, clips, conv taps), optionally a slice of a larger entry; uploaded verbatim.</summary>
        private nint MacF32(string name, int expect, long offsetFloats = 0, int? count = null)
        {
            var e = _mac[name];
            if (e.DType != "<f4") throw new InvalidDataException($"{name} is {e.DType}, expected <f4.");
            int n = Neutrino2Validate.F32Range(name, e.Bytes, offsetFloats, count);
            if (n < expect) throw new InvalidDataException($"Neutrino-2 '{name}' holds {n} floats; the kernels read {expect}.");
            return Upload((nint)(_mac.Pointer(e) + offsetFloats * 4), (long)n * 4, CatSide);
        }

        private nint Owned(float[] data, int expect)
        {
            if (data.Length < expect) throw new InvalidDataException($"a re-laid-out Neutrino-2 side tensor holds {data.Length} floats; the kernels read {expect}.");
            return Small<float>(data, CatSide);
        }

        /// <summary>The loop message query of core layer <paramref name="li"/> (<c>[4][H]</c>), narrowed once to BF16 like the GGUF's controller matrices.</summary>
        private nint MsgQuery(int li, int h)
        {
            var all = MacF32Span("side.message_input.query");
            if ((long)(li + 1) * 4 * h > all.Length) throw new InvalidDataException("side.message_input.query is too short.");
            var src = all.Slice(li * 4 * h, 4 * h);
            var bf = new ushort[src.Length];
            for (int i = 0; i < bf.Length; i++) bf[i] = Inkling2ConvState.ToBf16(src[i]);
            ControllerBytes += (long)bf.Length * 2;
            return Small<ushort>(bf, CatSide);
        }

        private (nint Reg, nint Et) Bank(int il, string kind, int rows, int cols)
        {
            string g = $"L{il:00}/{kind}::";
            var rates = _srv.Bytes(_srv[g + "rates"]);
            if (rates.Length != _c.ExpertCount) throw new InvalidDataException($"{g}rates holds {rates.Length} experts, the model has {_c.ExpertCount}.");
            var alpha = _srv[g + "alpha"];
            if (alpha.Bytes != (long)rates.Length * rows * 2) throw new InvalidDataException($"{g}alpha is {alpha.Bytes} B for {rates.Length} experts x {rows} rows.");
            long lo = alpha.Offset, end = alpha.Offset + alpha.Bytes;
            var payload = new Dictionary<int, Neutrino2Entry>();
            for (int r = 4; r <= 8; r++)
                if (_srv.TryGet(g + $"p_r{r}", out var pe) && pe.Bytes > 0)
                {
                    if (pe.Offset < lo) throw new InvalidDataException($"{g}alpha does not start the bank range.");
                    end = Math.Max(end, pe.Offset + pe.Bytes);
                    payload[r] = pe;
                }
            long span = end - lo;
            if (span > uint.MaxValue) throw new InvalidDataException($"{g}: the bank range is {span} B; the per-expert table holds 32-bit offsets.");
            int bpr = cols / 576;
            var et = new uint[rates.Length * 2];
            var rank = new int[9];
            for (int e = 0; e < rates.Length; e++)
            {
                int rate = (sbyte)rates[e];
                if (rate < 4 || rate > 8 || !payload.TryGetValue(rate, out var pe)) throw new InvalidDataException($"{g}: expert {e} has rate {rate} with no payload entry.");
                long eb = (long)rows * bpr * 18 * rate;
                if (rank[rate] * eb + eb > pe.Bytes) throw new InvalidDataException($"{g}p_r{rate} is too short for expert {e}.");
                et[e * 2] = checked((uint)(pe.Offset - lo + rank[rate] * eb)); et[e * 2 + 1] = (uint)rate;
                rank[rate]++;
            }
            nint reg = Upload((nint)_srv.Pointer(alpha), span, CatExperts);
            return (reg, Small<uint>(et, CatTables));
        }

        private N2Experts Experts(int il)
        {
            int H = _cfg.HiddenSize, ff = _c.ExpertFfLength;
            var (gu, guEt) = Bank(il, "gu", 2 * ff, H);
            var (dn, dnEt) = Bank(il, "dn", H, ff);
            var guRot = Rot($"L{il:00}", "gu"); var dnRot = Rot($"L{il:00}", "dn");
            if (guRot.N != H) throw new InvalidDataException($"L{il:00}: gate/up rotation width {guRot.N} != hidden {H}.");
            if (dnRot.N != ff) throw new InvalidDataException($"L{il:00}: down rotation width {dnRot.N} != expert ff {ff}.");
            return new N2Experts { GuReg = gu, DnReg = dn, GuEt = guEt, DnEt = dnEt, Gu = guRot, Dn = dnRot };
        }

        private void BuildVocab(N2Model m)
        {
            int vocab = _cfg.VocabSize, H = _cfg.HiddenSize;
            var hd = _srv["head/vocab_v51"].Value!.Value;
            int nv = hd.GetProperty("NV").GetInt32(), c = hd.GetProperty("C").GetInt32(), vb = hd.GetProperty("vb_start").GetInt32();
            int n1 = hd.GetProperty("n_q4").GetInt32(), n2 = hd.GetProperty("n_q3").GetInt32(), n3 = hd.GetProperty("n_tail").GetInt32();
            if (nv != vocab || c != H) throw new InvalidDataException($"Neutrino-2 vocabulary {nv}x{c} != model {vocab}x{H}.");
            if (hd.GetProperty("tail_r").GetInt32() != 8) throw new InvalidDataException("head tail rate != 8");
            if ((long)n1 + n2 + n3 != vb || c % 576 != 0 || c % 128 != 0) throw new InvalidDataException("head tier sizes are inconsistent.");
            // head blob layout (same sums as Neutrino2Vocab)
            long t1q = (vb * 2L + 7) / 8, t1s = t1q + (long)n1 * c / 2, t2q = t1s + (long)n1 * (c / 128) * 2, t2s = t2q + (long)n2 * c * 3 / 8,
                 t3 = t2s + (long)n2 * (c / 128) * 2, t3al = t3 + (long)n3 * (c / 576) * 144, t0 = t3al + (long)n3 * 2;
            var hb = _srv["head/vocab_v51"];
            if (t0 + (long)(nv - vb) * c * 2 != hb.Bytes) throw new InvalidDataException($"head blob layout {t0 + (long)(nv - vb) * c * 2} != {hb.Bytes}");
            if ((t1q & 3) != 0 || (t1s & 1) != 0 || (t2s & 1) != 0 || (t3al & 1) != 0)
                throw new InvalidDataException("the head blob's tier offsets are not aligned for the kernel's 32-bit code and 16-bit scale loads.");
            nint blob = Upload((nint)_srv.Pointer(hb), hb.Bytes, CatVocab);
            nint headT0 = Entry(_mac, "head.t0_w", CatVocab, (long)(nv - vb) * c * 2);   // the Mac copy: the server blob's trailing rows are a different tensor (docs/NEUTRINO2_FORMAT.md)
            nint invPerm = Entry(_mac, "head.inv_perm", CatVocab, (long)nv * 4);
            m.Head = new CudaNeutrino2Kernels.HeadPtrs
            {
                T1q = blob + (nint)t1q, T1s = blob + (nint)t1s, T2q = blob + (nint)t2q, T2s = blob + (nint)t2s, T3 = blob + (nint)t3, T3al = Entry(_mac, "head.t3_al", CatVocab, (long)n3 * 2),   // alpha from the Mac container, as the CPU reference reads it
               
                T0 = headT0, InvPerm = invPerm, N1 = n1, N2 = n2, N3 = n3, Vb = vb,
            };
            m.HeadRot = RotNamed("head.sg", "head.Q");
            if (m.HeadRot.N != c) throw new InvalidDataException("head rotation dim.");
            m.Emb = new CudaNeutrino2Kernels.EmbedPtrs
            {
                Tier = Entry(_mac, "embed.tier_of_tok", CatVocab), RowOf = Entry(_mac, "embed.row_of_tok", CatVocab, (long)nv * 4),
                Q4 = Entry(_mac, "embed.q4_q", CatVocab), S4 = Entry(_mac, "embed.q4_sc", CatVocab), Q3 = Entry(_mac, "embed.q3_q", CatVocab), S3 = Entry(_mac, "embed.q3_sc", CatVocab),
                Tail = Entry(_mac, "embed.tail_p", CatVocab), TailAl = Entry(_mac, "embed.tail_al", CatVocab), T0 = Entry(_mac, "embed.t0_w", CatVocab),
            };
            if (_mac["embed.tier_of_tok"].Bytes < nv) throw new InvalidDataException("embed.tier_of_tok is shorter than the vocabulary.");
            m.EmbRot = RotNamed("embed.sg", "embed.Q");
            if (m.EmbRot.N != c) throw new InvalidDataException("embed rotation dim.");
        }

        public (Layer[] Layers, Mat Embed, Mat Output, nint TokNorm, nint OutNorm, nint OutRes) Build()
        {
            var config = _cfg; var c = _c;
            int H = config.HiddenSize, nh = config.NumAttentionHeads, nkv = config.NumKvHeads, hd = config.HeadDim, qW = nh * hd, kvW = nkv * hd, ff = c.ExpertFfLength, E = c.ExpertCount;
            var expLut = MemoryMarshal.Cast<byte, sbyte>(_srv.Bytes(_srv["lut/exp_lut_i8"]));
            var vocabLut = MemoryMarshal.Cast<byte, sbyte>(_mac.Bytes(_mac["vocab_lut_i8"]));
            if (expLut.Length != 4096 || vocabLut.Length != 4096) throw new InvalidDataException("Neutrino-2 trellis LUTs must be 1024 x 4 int8.");
            if (Neutrino2TrellisHash.Map.Length != 65536) throw new InvalidDataException("the trellis state table must hold 65,536 codes.");
            float expScale = float.TryParse(Environment.GetEnvironmentVariable("DOTLLM_N2_EXPERT_SCALE"), System.Globalization.CultureInfo.InvariantCulture, out float es) ? es : 1f;
            var m = new N2Model
            {
                Mac = _mac, Srv = _srv,
                Tab = Small(Neutrino2TrellisHash.Map, CatTables), ExpLut = Small(expLut, CatTables), VocabLut = Small(vocabLut, CatTables),
                ExpCb = Neutrino2Codecs.TrellisCodebookNorm(expLut) * expScale, VocabCb = Neutrino2Codecs.TrellisCodebookNorm(vocabLut),
            };
            Model = m;
            // Opt-in (DOTLLM_N2_CUDA_COMPOSITE=1): one gather per trellis step instead of two, through the composite (state -> final codeword) table of the expert LUT, 256 KB.
            // OFF by default: on the RTX 3060 it measured slower (pp512 about 33 vs 40-41 tok/s, tg128 about 14 vs 15.5), in runs another process overlapped, so the A/B is not clean (#2510).
            if (Environment.GetEnvironmentVariable("DOTLLM_N2_CUDA_COMPOSITE") == "1" && CudaNeutrino2Kernels.CompositeCodewords(expLut, Neutrino2TrellisHash.Map) is { } cw)
                m.ExpCwt = Small<uint>(cw, CatTables);
            BuildVocab(m);
            var embed = new Mat { Ptr = 0, Qt = QuantizationType.F16, In = H, Out = config.VocabSize };
            var output = new Mat { Ptr = 0, Qt = QuantizationType.F16, In = H, Out = config.VocabSize };

            var layers = new Layer[config.NumLayers];
            for (int il = 0; il < config.NumLayers; il++)
            {
                bool local = c.IsLocalLayer[il];
                string S = $"side.layers.{il}.";
                var layer = new Layer
                {
                    Local = local, Extent = local ? c.SlidingWindow : c.RelativeExtent,
                    Wq = Nf(il, "q_proj", qW, H, "attn_in"), Wk = Nf(il, "k_proj", kvW, H, "attn_in"), Wv = Nf(il, "v_proj", kvW, H, "attn_in"),
                    Wo = Nf(il, "o_proj", H, qW, "o_in"), Gate = Nf(il, "o_proj.gate_proj", qW, H, "attn_in"), Rel = Nf(il, "relative_position_bias", c.RelativeLength * nh, H, "attn_in"),
                    Sink = SideBf16(S + "self_attn.sink_proj.weight", H, nh),
                    QClip = MacF32(S + "self_attn.q_proj.norm.scale", nh * hd),
                    RelClip = MacF32(S + "self_attn.relative_position_bias.norm.scale", nh * c.RelativeLength),
                    RelBias = Owned(Neutrino2SideLayout.RelBiasToGguf(MacF32Span(S + "self_attn.relative_position_bias.proj"), c.RelativeLength), 1),
                    KConv = local ? MacF32(S + "self_attn.k_proj.sconv.conv1d.weight", kvW * c.ConvKernel) : Owned(Neutrino2SideLayout.StaticConvToGguf(MacF32Span(S + "self_attn.k_proj.sconv.static_weight"), c.ConvKernel), kvW * c.ConvKernel),
                    VConv = local ? MacF32(S + "self_attn.v_proj.sconv.conv1d.weight", kvW * c.ConvKernel) : Owned(Neutrino2SideLayout.StaticConvToGguf(MacF32Span(S + "self_attn.v_proj.sconv.static_weight"), c.ConvKernel), kvW * c.ConvKernel),
                    PostConv = MacF32(S + "post_attention_convolution.conv1d.weight", H * c.ConvKernel),
                    FfnPostConv = MacF32(S + "post_mlp_convolution.conv1d.weight", H * c.ConvKernel),
                    FfnResQuery = MacF32(S + "mlp_input.query", H),
                    FfnNorm = MacF32(S + "post_attention_layernorm.weight", H),
                    ExpBias = MacF32("router_bias", E, (long)il * E, E),
                    Router = Entry(_srv, SrvKey(S + "mlp.gate.weight"), CatSide, (long)H * E + (long)H * E / 64 * 2),
                    RouterQ8 = true,
                    GateUp = 0, Down = 0, GateUpQt = QuantizationType.F16, DownQt = QuantizationType.F16,
                    N2Exp = Experts(il),
                };
                {
                    var re = _srv[SrvKey(S + "mlp.gate.weight")];
                    string? mode = re.Value is { } rv && rv.ValueKind == System.Text.Json.JsonValueKind.Object && rv.TryGetProperty("mode", out var rm) ? rm.GetString() : null;
                    if (mode != "q8_g64") throw new NotSupportedException($"{re.Key} is not q8_g64.");
                }
                layer.RotAttn = Rot($"L{il:00}", "attn_in"); layer.RotO = Rot($"L{il:00}", "o_in");
                if (layer.RotO.N != qW) throw new InvalidDataException($"L{il:00}: o_in rotation width {layer.RotO.N} != {qW}.");
                if (local) layer.AttnNorm = MacF32(S + "input_layernorm.weight", H);
                else
                {
                    layer.QInpNorm = MacF32(S + "q_input_layernorm.weight", H); layer.KInpNorm = MacF32(S + "k_input_layernorm.weight", H); layer.VInpNorm = MacF32(S + "v_input_layernorm.weight", H);
                    layer.KConvProj = SideBf16(S + "self_attn.k_proj.sconv.weight_proj.weight", H, c.ConvKernel * nkv);
                    layer.VConvProj = SideBf16(S + "self_attn.v_proj.sconv.weight_proj.weight", H, c.ConvKernel * nkv);
                }
                if (il > 0) layer.AttnResQuery = MacF32(S + "attention_input.query", (local ? 1 : 3) * H);
                if (c.LoopPasses > 1 && il >= c.LoopStart && il < c.LoopEnd)
                {
                    var down = new Mat[4]; var gain = new Mat[4]; var forget = new Mat[4];
                    string[] hf = ["q", "k", "v", "mlp"];
                    for (int k = 0; k < 4; k++)
                    {
                        string g = $"{S}{hf[k]}_message_gate.";
                        down[k] = SideQ8(g + "down_proj.weight", 2 * H, c.LoopGateRank);
                        gain[k] = SideQ8(g + "message_gate_proj.weight", c.LoopGateRank, H);
                        forget[k] = SideQ8(g + "forget_gate_proj.weight", c.LoopGateRank, H);
                    }
                    layer.Loop = new LoopW { MsgQuery = MsgQuery(il - c.LoopStart, H), Down = down, Gain = gain, Forget = forget };
                }
                layers[il] = layer;
            }
            nint tokNorm = MacF32("side.embed_tokens.embed_norm.weight", H), outNorm = MacF32("side.norm.weight", H), outRes = MacF32("side.final_input.query", H);
            return (layers, embed, output, tokNorm, outNorm, outRes);
        }
    }

    // ───────────────────────────── recording ─────────────────────────────

    /// <summary>r51 rotation of <paramref name="rows"/> activation rows: forward (T x) or, with <paramref name="inverse"/>, T^T x.</summary>
    private void N2Rotate(N2Rot rot, nint x, nint y, int rows, bool inverse = false) => _n2k!.R51(x, rot.Sg, rot.Q, y, rot.N, rot.K, inverse, rows, _stream.Handle);

    /// <summary>nf projection: <c>y = W' (T x) + A (B x)</c> with <paramref name="xRot"/> = T x and <paramref name="x"/> the unrotated input (only the EoRA B step reads it).</summary>
    private void N2NfGemm(Mat w, nint x, nint xRot, nint y, int T)
    {
        var nf = w.Nf!;
        if (nf.Rank > 0) _n2k!.Gemm(false, nf.EoraB, x, _bx, nf.Rank, w.In, T, _stream.Handle);
        _n2k!.NfGemm(nf.Bits, w.Ptr, nf.Scales, nf.Rank > 0 ? nf.EoraA : 0, nf.Rank > 0 ? _bx : 0, xRot, y, w.Out, w.In, nf.Rank, T, _stream.Handle);
    }

    /// <summary>The routed-expert block of a Neutrino-2 layer: rotate, trellis gate/up + SITU, rotate, trellis down with the routing-weighted sum (LoRA deltas as on the GGUF path).</summary>
    private void RecordN2Moe(int slotIx, int ip, Layer lw, int T)
    {
        var nx = lw.N2Exp!; var n2 = _nu2!;
        nint s = _stream.Handle;
        int H = _H, P = T * _topk;
        N2Rotate(nx.Gu, _mn, _mnRot, T);
        Prof("r51");
        nint guDelta = 0, dDelta = 0;
        int guMut = 0, dnMut = 0;
        if (_lora is not null)
        {
            bool lg = LoraExpertGroup(slotIx, ip, "gate_proj", out nint gA, out nint gB, out int gR, out float gS), lu = LoraExpertGroup(slotIx, ip, "up_proj", out nint uA, out nint uB, out int uR, out float uS);
            if (lg || lu)
            {
                // The per-(token, slot) gate / up deltas [P, 2 * ff] (gate columns first) from the UNROTATED MoE input: an unadapted half is written as zero.
                guDelta = LoraGuScratch();
                bool swap = Mutant == CudaInkling2Mutant.LoraSwapGateUp;
                LoraExpert(lg ? gB : _nullTab, lg ? gA : _nullTab, lg ? gR : 1, lg ? gS : 0f, _mn, guDelta, P, H, _ff, _topk, 2 * _ff, swap ? _ff : 0);
                LoraExpert(lu ? uB : _nullTab, lu ? uA : _nullTab, lu ? uR : 1, lu ? uS : 0f, _mn, guDelta, P, H, _ff, _topk, 2 * _ff, swap ? 0 : _ff);
                if (Mutant == CudaInkling2Mutant.LoraBeforeExpertScale) guMut = 1;   // Neutrino-2 has no per-expert scale: this mutant doubles the delta instead
            }
        }
        nint guG = _lora is not null ? DoraExpertG(DoraExpertTab(slotIx, ip, "gate_proj"), DoraExpertTab(slotIx, ip, "up_proj"), P, _ff, down: false) : 0;
        _n2k!.MoeGateUp(nx.GuReg, nx.GuEt, n2.ExpLut, n2.Tab, _mnRot, _sel, guDelta, guG, _h, _ff, H, _topk, _c.SituBeta, _c.SituLinearBeta, n2.ExpCb, guMut, P, s, n2.ExpCwt);
        Prof("trellis gate/up");
        if (_lora is not null && LoraExpertGroup(slotIx, ip, "down_proj", out nint dA, out nint dB, out int dR, out float dS))
        {
            dDelta = LoraDownScratch();
            LoraExpert(dB, dA, dR, dS, _h, dDelta, P, _ff, H, 1, H, 0);   // x = the SITU output (unrotated)
            if (Mutant == CudaInkling2Mutant.LoraDownAfterRouteWeight) dnMut = 1;
        }
        nint dnG = _lora is not null ? DoraExpertG(0, DoraExpertTab(slotIx, ip, "down_proj"), P, H, down: true) : 0;
        N2Rotate(nx.Dn, _h, _hRot, P);
        Prof("r51");
        _n2k.MoeDown(nx.DnReg, nx.DnEt, n2.ExpLut, n2.Tab, _hRot, _sel, _selW, dDelta, dnG, _moe, H, _ff, _topk, n2.ExpCb, dnMut, T, s, n2.ExpCwt);
        Prof("trellis down");
    }

    /// <summary>Token embedding from the tiered vocabulary; with <paramref name="norm"/> false the raw rows are written (the embedding-LoRA delta joins before the norm).</summary>
    private void RecordN2Embed(int Tc, bool norm)
    {
        var n2 = _nu2!;
        _n2k!.Embed(in n2.Emb, _ids, _tokEmbNorm, _x0, n2.EmbRot.Sg, n2.EmbRot.Q, n2.VocabLut, n2.Tab, _H, _vocab, _eps, n2.EmbRot.K, n2.VocabCb, norm, Tc, _stream.Handle);
    }

    /// <summary>LM head over the tiered vocabulary: rotate the final normed rows, then the in-place tier decoders (F32 logits).</summary>
    private void RecordN2Head(nint x, int rows)
    {
        var n2 = _nu2!;
        N2Rotate(n2.HeadRot, x, _hdRot, rows);
        _n2k!.Head(in n2.Head, n2.VocabLut, n2.Tab, _hdRot, x, _logits, _vocab, _H, n2.VocabCb, rows, _stream.Handle);
        Prof("head");
    }

    // ───────────────────────────── stage profile (diagnostic) ─────────────────────────────

    private Dictionary<string, double>? _prof;
    private Dictionary<string, long>? _profLaunches;
    private long _profT, _profL, _profForwards;
    private bool _profSplit;
    private double _splitEnqueueMs, _splitWaitMs;
    private long _splitLaunches;

    /// <summary>
    /// Diagnostic: turns the per-stage timing on (also <c>DOTLLM_N2_CUDA_PROFILE=1</c> at load). Each stage boundary then synchronises the stream, so the totals attribute time but the forward is slower
    /// than unprofiled. Off (null) in production: one null check per boundary. <paramref name="split"/> (<c>DOTLLM_N2_CUDA_PROFILE=split</c>) instead leaves the forward unsynchronised and only times the host
    /// enqueue against the final stream wait (enqueue close to the total means host-launch-bound).
    /// </summary>
    internal void EnableStageProfile(bool split = false)
    {
        _profSplit = split;
        _prof = split ? null : new(); _profLaunches = new();
        _profT = System.Diagnostics.Stopwatch.GetTimestamp(); _profL = CudaInkling2Kernels.LaunchCount; _profForwards = 0; _splitEnqueueMs = _splitWaitMs = 0; _splitLaunches = 0;
    }

    /// <summary>Forward entry: restarts the stage clock so time between forwards (caller loop, result allocation) is not charged to "embed".</summary>
    private void ProfBegin()
    {
        if (_profLaunches is null) return;
        _profForwards++;
        _profT = System.Diagnostics.Stopwatch.GetTimestamp(); _profL = CudaInkling2Kernels.LaunchCount;
    }

    private void Prof(string stage)
    {
        if (_prof is null) return;
        _stream.Synchronize();
        long now = System.Diagnostics.Stopwatch.GetTimestamp();
        _prof[stage] = _prof.GetValueOrDefault(stage) + (now - _profT) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        long l = CudaInkling2Kernels.LaunchCount;
        _profLaunches![stage] = _profLaunches.GetValueOrDefault(stage) + (l - _profL);
        _profT = now; _profL = l;
    }

    /// <summary>The split mode's timestamps: <paramref name="enqueued"/> at the end of the host enqueue (before the final sync), <paramref name="done"/> after it.</summary>
    private void ProfSplit(long enqueued, long done)
    {
        _splitLaunches += CudaInkling2Kernels.LaunchCount - _profL;
        _splitEnqueueMs += (enqueued - _profT) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        _splitWaitMs += (done - enqueued) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
    }

    /// <summary>Diagnostic: the accumulated per-stage milliseconds, launches and ms per launch since the last call (cleared), largest first, with the per-forward averages; empty when the profile is off.</summary>
    internal string StageProfileReport()
    {
        if (_profLaunches is null) return "";
        long fw = Math.Max(1, _profForwards);
        string r;
        if (_profSplit)
        {
            r = $"split over {fw} forwards: enqueue {_splitEnqueueMs / fw:F2} ms/forward, wait {_splitWaitMs / fw:F2} ms/forward, launches {_splitLaunches / fw}/forward";
        }
        else
        {
            if (_prof is null || _prof.Count == 0) return "";
            double total = _prof.Values.Sum();
            r = $"{fw} forwards, total {total:F0} ms ({total / fw:F2} ms/forward), {_profLaunches.Values.Sum() / fw} launches/forward: "
              + string.Join("; ", _prof.OrderByDescending(kv => kv.Value).Select(kv =>
                  { long n = _profLaunches.GetValueOrDefault(kv.Key); return $"{kv.Key} {kv.Value / fw:F2} ms/fwd ({kv.Value / total:P0}), {n / (double)fw:F0} launches/fwd, {(n > 0 ? kv.Value / n * 1000 : 0):F0} us/launch"; }));
            _prof.Clear();
        }
        _profLaunches.Clear(); _profForwards = 0; _splitEnqueueMs = _splitWaitMs = 0; _splitLaunches = 0;
        _profT = System.Diagnostics.Stopwatch.GetTimestamp(); _profL = CudaInkling2Kernels.LaunchCount;
        return r;
    }

    private void DisposeN2()
    {
        _n2k?.Dispose(); _n2k = null;
        if (_nu2 is { OwnsContainers: true } n2)
        {
            n2.OwnsContainers = false;
            n2.Srv.Dispose(); n2.Mac.Dispose();
        }
    }
}
