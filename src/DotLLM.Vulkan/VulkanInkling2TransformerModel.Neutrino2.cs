using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Cpu.Kernels;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Models.Neutrino2;

namespace DotLLM.Vulkan;

/// <summary>
/// Neutrino-2 on the Vulkan Inkling 2 host (#2509, epic #2494): Fermion Research's compressed Inkling-2-Mini decoded in place on the GPU.
/// Attention projections are nf 4/5-bit with the r51 rotation on the activation and EoRA, the routed experts are trellis, the embedding and LM head are the
/// tiered vocabulary (nf4 / nf3 / trellis / plain rows), and the router and loop message gates are q8_g64. Every kernel reads the container bytes where they
/// are (DirectStorage into device memory, else a zero-copy import of the mapping) and decodes in registers or shared memory: nothing is widened or staged as
/// a second copy (CLAUDE.md precision rule 2, direct-load rule 3). The decoders are tested against the CPU reference in <c>Neutrino2Codecs</c>.
/// </summary>
public sealed unsafe partial class VulkanInkling2TransformerModel
{
    /// <summary>Neutrino-2 groups this model runs (<see cref="Neutrino2Groups.None"/> for a plain GGUF model).</summary>
    public Neutrino2Groups NeutrinoGroups => _n2m?.Groups ?? Neutrino2Groups.None;

    /// <summary>
    /// Builds the Vulkan Inkling 2 model on a Neutrino-2 checkpoint (#2509): the groups selected by <paramref name="groups"/> come from the containers, the rest from the
    /// GGUF host. Both containers must outlive the model. Model-site DoRA on the Neutrino-2 vocabulary and DSpark speculation are not supported on this path.
    /// </summary>
    public static VulkanInkling2TransformerModel BuildNeutrino2(VulkanDevice device, GgufFile gguf, ModelConfig config, string spvDir, Inkling2VulkanOptions opt,
                                                                 Neutrino2Weights mac, Neutrino2Weights srv, Neutrino2Groups groups = Neutrino2Groups.All)
    {
        ArgumentNullException.ThrowIfNull(mac); ArgumentNullException.ThrowIfNull(srv);
        if (mac.Flavor != Neutrino2Flavor.Mac || srv.Flavor != Neutrino2Flavor.Server) throw new ArgumentException("Need the Mac and the server containers.");
        return BuildCore(device, gguf, config, spvDir, opt, new N2Source(mac, srv, groups));
    }

    /// <summary>
    /// Builds the model from the two containers alone (#2511): no GGUF skeleton. The config comes from <see cref="Neutrino2ConfigExtractor"/>; every group is read in
    /// place from the containers. The model owns both containers and disposes them with itself (on a failed build the caller keeps them).
    /// </summary>
    public static VulkanInkling2TransformerModel BuildNeutrino2FromContainers(VulkanDevice device, ModelConfig config, string spvDir, Inkling2VulkanOptions opt,
                                                                               Neutrino2Weights mac, Neutrino2Weights srv)
    {
        ArgumentNullException.ThrowIfNull(mac); ArgumentNullException.ThrowIfNull(srv);
        if (mac.Flavor != Neutrino2Flavor.Mac || srv.Flavor != Neutrino2Flavor.Server) throw new ArgumentException("Need the Mac and the server containers.");
        var m = BuildCore(device, null, config, spvDir, opt, new N2Source(mac, srv, Neutrino2Groups.All));
        m._ownedContainers = new ContainerPair(mac, srv);
        return m;
    }

    private sealed class ContainerPair(Neutrino2Weights mac, Neutrino2Weights srv) : IDisposable
    {
        public void Dispose() { srv.Dispose(); mac.Dispose(); }
    }

    private sealed record N2Source(Neutrino2Weights Mac, Neutrino2Weights Srv, Neutrino2Groups Groups);

    /// <summary>An r51 space on the device: sign vector (length n) and the k x k Q (F32, from the Mac container).</summary>
    private sealed class N2Rot
    {
        public required VulkanDevice.Buffer Sg, Q;
        public required int N, K;
    }

    /// <summary>An nf projection: the payload is <see cref="Mat.Buf"/>; scales, EoRA factors and the rotation space belong to it.</summary>
    private sealed class N2Nf
    {
        public required int Bits, Rank;
        public required VulkanDevice.Buffer Scales;
        public VulkanDevice.Buffer? EoraA;
        public Mat? EoraB;
        public required N2Rot Rot;
    }

    /// <summary>One layer's routed experts: the (alpha + payload) range of each bank, the per-expert (offset, rate) tables and the rotation spaces.</summary>
    private sealed class N2Experts
    {
        public required VulkanDevice.Buffer GuReg, DnReg, GuEt, DnEt;
        public required N2Rot Gu, Dn;
    }

    private sealed class N2Model
    {
        public required Neutrino2Groups Groups;
        public required N2Source Src;
        public Neutrino2Vocab? HostVocab;   // built lazily: streams single rows for the model-site DoRA norm pass
        public required VulkanDevice.Buffer Tab, ExpLut, VocabLut;
        public required float ExpCb, VocabCb;
        public readonly List<VulkanDevice.Buffer> Extra = new();
        // vocabulary (Neutrino2Groups.Vocab)
        public bool HasVocab;
        public VulkanDevice.Buffer? EmbReg, HeadReg, InvPerm, HeadT0;
        public N2Rot? EmbRot, HeadRot;
        public uint[] EmbOff = [];    // tier, row, q4, s4, q3, s3, tail, tailAl, t0 (byte offsets inside EmbReg)
        public uint[] HeadOff = [];   // t1q, t1s, t2q, t2s, t3, t3al, t0 (byte offsets inside HeadReg)
        public uint N1, N2, N3, Vb;
    }

    private const int N2R51Max = 3072;   // = N2_R51_MAX in n2_common.glsl

    private sealed class N2Builder
    {
        private readonly VulkanDevice _device;
        private readonly VulkanStagingBuffer _staging;
        private readonly N2Source _src;
        private readonly Inkling2Config _c;
        private readonly ModelConfig _cfg;
        private readonly Dictionary<string, N2Rot> _rots = new();
        public long Bytes { get; private set; }
        public N2Model Model { get; }
        /// <summary>Every device buffer this builder made, so a failed build can release them (the model that would own them never exists).</summary>
        public List<VulkanDevice.Buffer> All { get; }
        private VulkanDevice.Buffer Track(VulkanDevice.Buffer b) { All.Add(b); return b; }

        public N2Builder(VulkanDevice device, VulkanStagingBuffer staging, N2Source src, ModelConfig cfg, Inkling2Config c, List<VulkanDevice.Buffer> made)
        {
            All = made;
            _device = device; _staging = staging; _src = src; _cfg = cfg; _c = c;
            var expLut = MemoryMarshal.Cast<byte, sbyte>(src.Srv.Bytes(src.Srv["lut/exp_lut_i8"]));
            var vocabLut = MemoryMarshal.Cast<byte, sbyte>(src.Mac.Bytes(src.Mac["vocab_lut_i8"]));
            Model = new N2Model
            {
                Groups = src.Groups,
                Src = src,
                Tab = Small(MemoryMarshal.AsBytes(Neutrino2TrellisHash.Map)),
                ExpLut = Small(MemoryMarshal.AsBytes(expLut)),
                VocabLut = Small(MemoryMarshal.AsBytes(vocabLut)),
                ExpCb = Neutrino2Codecs.TrellisCodebookNorm(expLut),
                VocabCb = Neutrino2Codecs.TrellisCodebookNorm(vocabLut),
            };
            Model.Extra.Add(Model.Tab); Model.Extra.Add(Model.ExpLut); Model.Extra.Add(Model.VocabLut);
        }

        private VulkanDevice.Buffer Small(ReadOnlySpan<byte> data)
        {
            var buf = Track(_device.AllocateDeviceLocal(Math.Max(16, data.Length)));
            fixed (byte* p = data) _staging.UploadBytes((nint)p, data.Length, buf);
            Bytes += data.Length;
            return buf;
        }

        /// <summary>A range of a mapped container on the device: DirectStorage / zero-copy import when the range is big enough, else a (small) staged copy.</summary>
        private VulkanDevice.Buffer Range(nint ptr, long bytes)
        {
            if (VulkanWeightImportPolicy.TryImport(_device, ptr, bytes, out var imp)) { Bytes += bytes; return Track(imp!); }
            var buf = Track(_device.AllocateDeviceLocal(Math.Max(16, bytes)));
            _staging.UploadBytes(ptr, bytes, buf);
            VulkanWeightImportPolicy.NoteStaged(ptr, bytes);
            Bytes += bytes;
            return buf;
        }

        /// <summary>The kernels read these payloads as <c>uint[]</c> words: a payload that does not start on a 4-byte boundary would be read shifted, silently.</summary>
        private static void RequireWord(Neutrino2Weights w, Neutrino2Entry e, string what)
        {
            if ((e.Offset & 3) != 0 || ((nint)w.Pointer(e) & 3) != 0)
                throw new InvalidDataException($"Neutrino-2 {what} '{e.Key}' is not 4-byte aligned (offset {e.Offset}); the kernel reads it as 32-bit words.");
        }

        private VulkanDevice.Buffer Entry(Neutrino2Weights w, string key, long expectBytes = -1, bool word = false)
        {
            var e = w[key];
            if (word) RequireWord(w, e, "payload");
            if (expectBytes >= 0 && e.Bytes != expectBytes) throw new InvalidDataException($"Neutrino-2 entry '{key}' is {e.Bytes} B, expected {expectBytes}.");
            return Range((nint)w.Pointer(e), e.Bytes);
        }

        /// <summary>A contiguous range spanning several entries of one container (their gaps included): returns the buffer and the entries' byte offsets inside it.</summary>
        private VulkanDevice.Buffer RangeOf(Neutrino2Weights w, IReadOnlyList<Neutrino2Entry> entries, out long start)
        {
            long lo = entries.Min(e => e.Offset);
            long end = entries.Max(e => e.Offset + e.Bytes);
            start = lo;
            return Range((nint)w.Pointer(entries.First(e => e.Offset == lo)), end - lo);
        }

        public N2Rot Rot(string prefix, string space) => RotNamed($"{prefix}.sg.{space}", $"{prefix}.Q.{space}");

        public N2Rot RotNamed(string sgName, string qName)
        {
            if (_rots.TryGetValue(sgName, out var r)) return r;
            var sg = _src.Mac[sgName]; var q = _src.Mac[qName];
            int k = (int)Math.Round(Math.Sqrt(q.Bytes / 4.0));
            int n = checked((int)(sg.Bytes / 4));
            // n2_codec.glsl: `shared float r51s[N2_R51_MAX]` and `float tmp[12]` (n / 256 <= 12) bound the rotated row; N2_R51_MAX is 3072 (n2_common.glsl).
            if (n > N2R51Max || (n + 255) / 256 > 12) throw new InvalidDataException($"Neutrino-2 rotation '{sgName}' is {n} wide; the r51 kernels handle at most {N2R51Max} (shared array and the 12-slot register tile).");
            r = new N2Rot { Sg = Range((nint)_src.Mac.Pointer(sg), sg.Bytes), Q = Range((nint)_src.Mac.Pointer(q), q.Bytes), N = n, K = k };
            Model.Extra.Add(r.Sg); Model.Extra.Add(r.Q);
            _rots[sgName] = r;
            return r;
        }

        /// <summary>An attention projection from the server container (row-major nf, optional EoRA); the activation is rotated by <paramref name="space"/> first.</summary>
        public Mat Nf(int il, string srvSite, string tag, int outDim, int inDim, string space)
        {
            _ = tag;
            string g = srvSite == "o_proj.gate_proj" ? $"L{il}.self_attn.o_proj.gate_proj" : $"L{il}.self_attn.{srvSite}.linear";
            var srv = _src.Srv;
            int bits = srv[g + "/bits"].Value!.Value.GetInt32(), gsize = srv[g + "/gsize"].Value!.Value.GetInt32();
            if (bits != 4 && bits != 5) throw new NotSupportedException($"{g}: {bits}-bit nf attention is not supported (4 and 5 are).");
            if (gsize != (bits == 4 ? 128 : 64)) throw new InvalidDataException($"{g}: group size {gsize} for {bits}-bit.");
            long cells = (long)outDim * inDim;
            var pay = Entry(srv, g + "/q", cells * bits / 8, word: true);
            var sc = Entry(srv, g + "/sc", cells / gsize * 2, word: true);
            int rank = 0; VulkanDevice.Buffer? ea = null; Mat? eb = null;
            if (srv.TryGet(g + "/eora_A", out var a) && srv.TryGet(g + "/eora_B", out var b))
            {
                rank = Neutrino2Validate.EoraRank(g, a.Bytes, b.Bytes, outDim, inDim);
                if (rank != 32) throw new NotSupportedException($"{g}: EoRA rank {rank} (the kernel is specialised for 32).");
                RequireWord(srv, a, "EoRA A");
                ea = Range((nint)srv.Pointer(a), a.Bytes);
                eb = new Mat { Buf = Range((nint)srv.Pointer(b), b.Bytes), Qt = QuantizationType.F16, In = inDim, Out = rank };
            }
            var nf = new N2Nf { Bits = bits, Rank = rank, Scales = sc, EoraA = ea, EoraB = eb, Rot = Rot($"L{il:00}", space) };
            if (nf.Rot.N != inDim) throw new InvalidDataException($"{g}: rotation dim {nf.Rot.N} != input {inDim}.");
            Model.Extra.Add(sc); if (ea is not null) Model.Extra.Add(ea); if (eb is not null) Model.Extra.Add(eb.Buf);
            return new Mat { Buf = pay, Qt = QuantizationType.F16, In = inDim, Out = outDim, Nf = nf };
        }

        private static string SrvKey(string macStyleName) => "side/" + macStyleName["side.".Length..];

        /// <summary>A server side tensor stored natively as bf16 (sink, dynamic conv projections), read in place by the BF16 GEMV.</summary>
        public Mat SideBf16(string macStyleName, int inDim, int outDim)
        {
            var e = _src.Srv[SrvKey(macStyleName)];
            string? dt = e.Value?.GetProperty("dtype").GetString();
            if (dt is null || !dt.Contains("bfloat16")) throw new NotSupportedException($"{e.Key}: {dt} (expected bfloat16).");
            return new Mat { Buf = Entry(_src.Srv, e.Key, (long)inDim * outDim * 2), Qt = QuantizationType.BF16, In = inDim, Out = outDim };
        }

        /// <summary>A server q8_g64 side matrix (row-major [out, in] codes, then f16 scales per 64), read in place by <c>olala_gemv_q8g64</c>.</summary>
        public Mat SideQ8Mat(string macStyleName, int inDim, int outDim)
        {
            var e = _src.Srv[SrvKey(macStyleName)];
            if (e.Value?.GetProperty("mode").GetString() != "q8_g64") throw new NotSupportedException($"{e.Key} is not q8_g64.");
            if (inDim % 64 != 0) throw new NotSupportedException($"{e.Key}: K {inDim} is not a multiple of 64.");
            long cells = (long)inDim * outDim;
            return new Mat { Buf = Entry(_src.Srv, e.Key, cells + cells / 64 * 2), Qt = QuantizationType.F32, In = inDim, Out = outDim, Fmt = "q8g64" };
        }

        /// <summary>The router blob (q8_g64 [E, H]), bound whole to the route kernel.</summary>
        public VulkanDevice.Buffer SideQ8Blob(string macStyleName)
        {
            var e = _src.Srv[SrvKey(macStyleName)];
            long cells = (long)_cfg.HiddenSize * _c.ExpertCount;
            return Entry(_src.Srv, e.Key, cells + cells / 64 * 2, word: true);
        }

        public ReadOnlySpan<float> MacF32Span(string name)
        {
            var e = _src.Mac[name];
            if (e.DType != "<f4") throw new InvalidDataException($"{name} is {e.DType}, expected <f4.");
            return MemoryMarshal.Cast<byte, float>(_src.Mac.Bytes(e));
        }

        /// <summary>F32 vector of the Mac container (norm gains, queries, clips, conv taps: tiny), optionally a slice of a larger entry.</summary>
        public VulkanDevice.Buffer MacF32(string name, long offsetFloats = 0, int? count = null)
        {
            var e = _src.Mac[name];
            if (e.DType != "<f4") throw new InvalidDataException($"{name} is {e.DType}, expected <f4.");
            int n = Neutrino2Validate.F32Range(name, e.Bytes, offsetFloats, count);
            return Range((nint)(_src.Mac.Pointer(e) + offsetFloats * 4), (long)n * 4);
        }

        public VulkanDevice.Buffer Owned(float[] data)
        {
            Bytes += (long)data.Length * 4;
            return Track(VulkanQwen3MoeHybridWeights.UploadFloatArray(_device, _staging, data));
        }

        /// <summary>The loop message query of core layer <paramref name="li"/> (<c>[4][H]</c>), narrowed once to BF16 like the GGUF's controller matrices.</summary>
        public VulkanDevice.Buffer MsgQuery(int li, int h)
        {
            var all = MacF32Span("side.message_input.query");
            var src = all.Slice(li * 4 * h, 4 * h);
            var bf = new ushort[src.Length];
            for (int i = 0; i < bf.Length; i++) bf[i] = Inkling2ConvState.ToBf16(src[i]);
            return Small(MemoryMarshal.AsBytes(bf.AsSpan()));
        }

        /// <summary>One layer's routed experts: both banks as single ranges (alpha first, then the p_r4..p_r8 payloads) plus the per-expert (payload offset, rate) tables.</summary>
        public N2Experts Experts(int il)
        {
            var srv = _src.Srv;
            var (gu, guEt) = Bank(srv, il, "gu", 2 * _c.ExpertFfLength, _cfg.HiddenSize);
            var (dn, dnEt) = Bank(srv, il, "dn", _cfg.HiddenSize, _c.ExpertFfLength);
            Model.Extra.Add(gu); Model.Extra.Add(dn); Model.Extra.Add(guEt); Model.Extra.Add(dnEt);
            var guRot = Rot($"L{il:00}", "gu"); var dnRot = Rot($"L{il:00}", "dn");
            if (guRot.N != _cfg.HiddenSize) throw new InvalidDataException($"L{il:00}: gate/up rotation width {guRot.N} != hidden {_cfg.HiddenSize}.");
            if (dnRot.N != _c.ExpertFfLength) throw new InvalidDataException($"L{il:00}: down rotation width {dnRot.N} != expert ff {_c.ExpertFfLength}.");
            return new N2Experts { GuReg = gu, DnReg = dn, GuEt = guEt, DnEt = dnEt, Gu = guRot, Dn = dnRot };
        }

        private (VulkanDevice.Buffer Reg, VulkanDevice.Buffer Et) Bank(Neutrino2Weights srv, int il, string kind, int rows, int cols)
        {
            string g = $"L{il:00}/{kind}::";
            var rates = srv.Bytes(srv[g + "rates"]);
            var alpha = srv[g + "alpha"];
            if (alpha.Bytes != (long)rates.Length * rows * 2) throw new InvalidDataException($"{g}alpha is {alpha.Bytes} B for {rates.Length} experts x {rows} rows.");
            var entries = new List<Neutrino2Entry> { alpha };
            var payload = new Dictionary<int, Neutrino2Entry>();
            for (int r = 4; r <= 8; r++)
                if (srv.TryGet(g + $"p_r{r}", out var pe) && pe.Bytes > 0) { entries.Add(pe); payload[r] = pe; }
            RequireWord(srv, alpha, "alpha");
            var reg = RangeOf(srv, entries, out long start);
            if (alpha.Offset != start) throw new InvalidDataException($"{g}alpha does not start the bank range.");
            int bpr = cols / 576;
            var et = new uint[rates.Length * 2];
            var rank = new int[9];
            for (int e = 0; e < rates.Length; e++)
            {
                int rate = (sbyte)rates[e];
                if (!payload.TryGetValue(rate, out var pe)) throw new InvalidDataException($"{g}: expert {e} has rate {rate} with no payload entry.");
                long eb = (long)rows * bpr * 18 * rate;
                long off = pe.Offset - start + rank[rate] * eb;
                if (rank[rate] * eb + eb > pe.Bytes) throw new InvalidDataException($"{g}p_r{rate} is too short for expert {e}.");
                et[e * 2] = checked((uint)off); et[e * 2 + 1] = (uint)rate;
                rank[rate]++;
            }
            return (reg, Small(MemoryMarshal.AsBytes(et.AsSpan())));
        }

        /// <summary>The tiered vocabulary: embedding rows from the Mac container (one range), LM head from the server blob, the head permutation and both r51 spaces.</summary>
        public void BuildVocab(int vocab)
        {
            var mac = _src.Mac; var srv = _src.Srv;
            var m = Model;
            int H = _cfg.HiddenSize;
            var hd = srv["head/vocab_v51"].Value!.Value;
            int nv = hd.GetProperty("NV").GetInt32(), c = hd.GetProperty("C").GetInt32(), vb = hd.GetProperty("vb_start").GetInt32();
            int n1 = hd.GetProperty("n_q4").GetInt32(), n2 = hd.GetProperty("n_q3").GetInt32(), n3 = hd.GetProperty("n_tail").GetInt32();
            if (nv != vocab || c != H) throw new InvalidDataException($"Neutrino-2 vocabulary {nv}x{c} != model {vocab}x{H}.");
            if (hd.GetProperty("tail_r").GetInt32() != 8) throw new InvalidDataException("head tail rate != 8");
            if ((long)n1 + n2 + n3 != vb || c % 576 != 0 || c % 128 != 0) throw new InvalidDataException("head tier sizes are inconsistent.");
            // head blob layout (same sums as Neutrino2Vocab)
            long t1q = (vb * 2L + 7) / 8, t1s = t1q + (long)n1 * c / 2, t2q = t1s + (long)n1 * (c / 128) * 2, t2s = t2q + (long)n2 * c * 3 / 8,
                 t3 = t2s + (long)n2 * (c / 128) * 2, t3al = t3 + (long)n3 * (c / 576) * 144, t0 = t3al + (long)n3 * 2;
            var hb = srv["head/vocab_v51"];
            if (t0 + (long)(nv - vb) * c * 2 != hb.Bytes) throw new InvalidDataException($"head blob layout {t0 + (long)(nv - vb) * c * 2} != {hb.Bytes}");
            RequireWord(srv, hb, "head blob");
            if ((t1q & 3) != 0) throw new InvalidDataException($"head tier-1 payload offset {t1q} is not 4-byte aligned (the kernel reads it as words).");
            m.HeadReg = Range((nint)srv.Pointer(hb), hb.Bytes);
            m.HeadOff = [(uint)t1q, (uint)t1s, (uint)t2q, (uint)t2s, (uint)t3, (uint)t3al, 0u];
            m.N1 = (uint)n1; m.N2 = (uint)n2; m.N3 = (uint)n3; m.Vb = (uint)vb;
            m.HeadT0 = Entry(mac, "head.t0_w", (long)(nv - vb) * c * 2);
            Model.Extra.Add(m.HeadT0);
            m.InvPerm = Entry(mac, "head.inv_perm", (long)nv * 4);
            Model.Extra.Add(m.InvPerm);
            m.HeadRot = RotNamed("head.sg", "head.Q");
            if (m.HeadRot.N != c) throw new InvalidDataException("head rotation dim.");
            // embedding: one range over the nine entries
            string[] names = ["embed.tier_of_tok", "embed.row_of_tok", "embed.q4_q", "embed.q4_sc", "embed.q3_q", "embed.q3_sc", "embed.tail_p", "embed.tail_al", "embed.t0_w"];
            var es = names.Select(n => mac[n]).ToList();
            m.EmbReg = RangeOf(mac, es, out long embStart);
            long embBase = embStart;
            m.EmbOff = es.Select(e => checked((uint)(e.Offset - embBase))).ToArray();
            foreach (var o in m.EmbOff) if ((o & 3) != 0) throw new InvalidDataException("embed entries are not word aligned.");
            m.EmbRot = RotNamed("embed.sg", "embed.Q");
            if (m.EmbRot.N != c) throw new InvalidDataException("embed rotation dim.");
            m.HasVocab = true;
        }
    }

    // ───────────────────────────── recording ─────────────────────────────

    /// <summary>r51 rotation of <paramref name="rows"/> activation rows: forward (T x) or, with <paramref name="inverse"/>, T^T x.</summary>
    private void N2Rotate(N2Rot rot, VulkanDevice.Buffer x, long xOff, VulkanDevice.Buffer y, long yOff, int rows, bool inverse = false)
    {
        var k = Kernel($"n2r51|{(inverse ? 1 : 0)}", "n2_r51", 4, 4, true, inverse ? 1u : 0u);
        Run(k, 1u << 3, [(uint)rot.N, (uint)rot.K, (uint)xOff, (uint)yOff], (uint)rows, 1, 1, x, rot.Sg, rot.Q, y);
    }

    /// <summary>nf projection: <c>y = W' (T x) + A (B x)</c> with <paramref name="xRot"/> = T x and <paramref name="x"/> the unrotated input (only the EoRA B step reads it).</summary>
    private void N2NfGemv(Mat w, VulkanDevice.Buffer x, VulkanDevice.Buffer xRot, VulkanDevice.Buffer y, int T, long xOff)
    {
        var nf = w.Nf!;
        if (nf.Rank > 0) Gemv(nf.EoraB!, x, _bx, T, xOff);
        int nc = T == 1 ? 1 : 8;
        var k = Kernel($"n2nf|{nc}|{nf.Bits}|{nf.Rank}", "n2_nf_gemv", 6, 4, true, (uint)nc, (uint)nf.Bits, (uint)nf.Rank);
        uint M = (uint)w.Out;
        uint gx = Math.Min(M, 32768u), gy = (M + 32767u) / 32768u, gz = (uint)((T + nc - 1) / nc);
        Run(k, 1u << 2, [M, (uint)w.In, (uint)T, 0u], gx, gy, gz, w.Buf, xRot, y, nf.Scales, nf.EoraA ?? _dummy, nf.Rank > 0 ? _bx : _dummy);
    }

    /// <summary>The routed-expert block of a Neutrino-2 layer: rotate, trellis gate/up + SITU, rotate, trellis down with the routing-weighted sum (LoRA deltas as on the GGUF path).</summary>
    private void RecordN2Moe(int slotIx, int ip, Layer lw, int T)
    {
        var nx = lw.N2Exp!; var n2 = _n2m!;
        int H = _H, P = T * _topk;
        float cb = n2.ExpCb;
        N2Rotate(nx.Gu, _mn, 0, _mnRot, 0, T);
        bool lg = LoraExpertGroup(slotIx, ip, "gate_proj", out var gSlab, out int gTab), lu = LoraExpertGroup(slotIx, ip, "up_proj", out var uSlab, out int uTab);
        if (lg || lu)
        {
            var (_, guDelta, _) = LoraDeltaScratch();
            bool swap = LoraMut == LoraMutantVk.SwapGateUp;
            LoraExpert(lg ? gSlab : null, gTab, _mn, guDelta, P, H, _ff, _topk, 2 * _ff, swap ? _ff : 0);
            LoraExpert(lu ? uSlab : null, uTab, _mn, guDelta, P, H, _ff, _topk, 2 * _ff, swap ? 0 : _ff);
            uint guMut = LoraMut == LoraMutantVk.DeltaBeforeExpertScale ? 1u : 0u;
            var guG = DoraExpertG(lg ? gSlab : null, gTab, lu ? uSlab : null, uTab, P, _ff);
            var upL = Kernel($"n2up|lora|m{guMut}|d{(guG is null ? 0 : 1)}", "n2_moe_gate_up_lora", 9, 6, true, 0u, guMut, guG is null ? 0u : 1u);
            Run(upL, 1u << 2, [(uint)_ff, (uint)H, (uint)_topk, F(_c.SituBeta), F(_c.SituLinearBeta), F(cb)], (uint)_ff, (uint)P, 1,
                nx.GuReg, _mnRot, _h, _sel, nx.GuEt, n2.ExpLut, n2.Tab, guDelta, guG ?? _dummy);
        }
        else
        {
            var up = Kernel("n2up", "n2_moe_gate_up", 7, 6, true, 0u);
            Run(up, 1u << 2, [(uint)_ff, (uint)H, (uint)_topk, F(_c.SituBeta), F(_c.SituLinearBeta), F(cb)], (uint)_ff, (uint)P, 1,
                nx.GuReg, _mnRot, _h, _sel, nx.GuEt, n2.ExpLut, n2.Tab);
        }
        Sim("moein", _h, (long)T * _topk * _ff);
        bool ld = LoraExpertGroup(slotIx, ip, "down_proj", out var dSlab, out int dTab);
        VulkanDevice.Buffer? dDelta = null, dnG = null;
        if (ld)
        {
            var (_, _, dd) = LoraDeltaScratch();
            dDelta = dd;
            LoraExpert(dSlab, dTab, _h, dDelta, P, _ff, H, 1, H, 0);   // x = the SITU output (unrotated)
            dnG = DoraExpertG(null, 0, dSlab, dTab, P, H, down: true);
        }
        N2Rotate(nx.Dn, _h, 0, _hRot, 0, P);
        if (ld)
        {
            uint dnMut = LoraMut switch { LoraMutantVk.DeltaBeforeExpertScale => 1u, LoraMutantVk.DownDeltaAfterRoutingWeight => 2u, _ => 0u };
            var downL = Kernel($"n2down|lora|m{dnMut}|d{(dnG is null ? 0 : 1)}", "n2_moe_down_lora", 10, 4, true, 0u, dnMut, dnG is null ? 0u : 1u);
            Run(downL, 1u << 2, [(uint)H, (uint)_ff, (uint)_topk, F(cb)], (uint)H, (uint)T, 1, nx.DnReg, _hRot, _moe, _sel, _selW, nx.DnEt, n2.ExpLut, n2.Tab, dDelta!, dnG ?? _dummy);
        }
        else
        {
            var down = Kernel("n2down", "n2_moe_down", 8, 4, true, 0u);
            Run(down, 1u << 2, [(uint)H, (uint)_ff, (uint)_topk, F(cb)], (uint)H, (uint)T, 1, nx.DnReg, _hRot, _moe, _sel, _selW, nx.DnEt, n2.ExpLut, n2.Tab);
        }
    }

    /// <summary>Token embedding from the tiered Neutrino-2 vocabulary, optionally with the embed_tokens LoRA delta (joined before the norm, like the GGUF path).</summary>
    private void RecordN2Embed(int Tc, VulkanDevice.Buffer? loraA, VulkanDevice.Buffer? loraB, VulkanDevice.Buffer? dids, VulkanDevice.Buffer? g, uint rank, uint fmt, uint vstride, float dscale, uint gMode,
        VulkanDevice.Buffer? idsBuf = null, VulkanDevice.Buffer? normBuf = null, VulkanDevice.Buffer? outBuf = null, float? eps = null)
    {
        var n2 = _n2m!; var o = n2.EmbOff;
        idsBuf ??= _ids; normBuf ??= _tokEmbNorm; outBuf ??= _x0;
        var pc = new List<uint> { (uint)_H, (uint)_vocab, F(eps ?? _eps), (uint)n2.EmbRot!.K, o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7], o[8], F(n2.VocabCb) };
        if (loraA is null)
        {
            var k = Kernel("n2emb", "n2_embed", 8, pc.Count);
            Run(k, 1u << 3, pc.ToArray(), (uint)Tc, 1, 1, _embedMat.Buf, idsBuf, normBuf, outBuf, n2.EmbRot.Sg, n2.EmbRot.Q, n2.VocabLut, n2.Tab);
        }
        else
        {
            pc.Add(rank); pc.Add(fmt); pc.Add(vstride); pc.Add(F(dscale)); pc.Add(gMode);
            var k = Kernel("n2embl", "n2_embed_lora", 12, pc.Count);
            Run(k, 1u << 3, pc.ToArray(), (uint)Tc, 1, 1, _embedMat.Buf, idsBuf, normBuf, outBuf, n2.EmbRot.Sg, n2.EmbRot.Q, n2.VocabLut, n2.Tab, loraA, loraB!, dids!, g ?? _dummy);
        }
    }

    /// <summary>LM head over the tiered vocabulary: rotate the final normed rows, then the in-place tier decoders (F32 logits).</summary>
    private void RecordN2Head(VulkanDevice.Buffer logits, int rows, long xOff, VulkanDevice.Buffer? xBuf = null)
    {
        var n2 = _n2m!; var o = n2.HeadOff;
        xBuf ??= _n0;
        N2Rotate(n2.HeadRot!, xBuf, xOff, _hdRot, 0, rows);
        int nc = rows == 1 ? 1 : 4;
        var k = Kernel($"n2head|{nc}", "n2_head", 8, 16, true, (uint)nc);
        uint NV = (uint)_vocab;
        uint gx = Math.Min(NV, 32768u), gy = (NV + 32767u) / 32768u, gz = (uint)((rows + nc - 1) / nc);
        Run(k, 1u << 3, [NV, (uint)_H, (uint)rows, (uint)xOff, n2.N1, n2.N2, n2.N3, n2.Vb, o[0], o[1], o[2], o[3], o[4], o[5], o[6], F(n2.VocabCb)], gx, gy, gz,
            _output.Buf, _hdRot, xBuf, logits, n2.InvPerm!, n2.Tab, n2.VocabLut, n2.HeadT0!);
    }

    private void DisposeN2()
    {
        if (_n2m is null) return;
        foreach (var b in _n2m.Extra) b.Dispose();
    }
}
