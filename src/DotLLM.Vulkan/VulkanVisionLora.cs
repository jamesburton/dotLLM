using DotLLM.Core.Lora;
using DotLLM.Models.Vision;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Device-side vision-tower / projector LoRA of the two Vulkan ViT encoders (issue #2170): the adapter's factors resident as F16 (rank-sized, any rank, no F32 copy), a stage-1 scratch
/// <c>tmp[T, rank]</c> stored as BF16 by default (<c>DOTLLM_LORA_TMP=f32</c> is the measurement arm; any other value is an error), and the two kernels <c>vit_lora_a</c> (stage 1) and
/// <c>vit_lora_apply</c> (stage 2 + the epilogue the fused GEMM would have run). Only an ADAPTED site is split from the fused GEMM step; every other site keeps the fused kernel.
/// The encoder owns kernel creation and dispatch ordering (<c>kernel</c> / <c>run</c> callbacks), this class owns the factors, the scratch and the dispatch arguments.
/// </summary>
internal sealed unsafe class VulkanVisionLora : IDisposable
{
    internal const string TmpEnvVar = "DOTLLM_LORA_TMP";

    private sealed record Site(VulkanDevice.Buffer A, VulkanDevice.Buffer B, int In, int Out, int Rank, float Scale);

    private readonly VulkanDevice _device;
    private readonly Func<string, int, int, uint[], OlalaKernel> _kernel;
    private readonly Action<OlalaKernel, uint[], uint, uint, uint, VulkanDevice.Buffer[]> _run;
    private readonly Action _invalidate;
    private readonly VulkanDevice.Buffer _dummy;
    private readonly int _blocks;
    private readonly Dictionary<(int Index, string Site), Site> _sites = new();
    private ILoraAdapter? _adapter;
    private VulkanDevice.Buffer? _tmp, _rows, _zeros;
    private long _tmpCap, _rowsCap, _zerosCap;
    private VisionLoraMutant _mutant;

    // im2col rows are 3 * P * P elements per token (P 16 / 20: at most 1200); the zero bias covers the widest projector output (4096 / 4608 floats).
    private const long MaxIm2colRowElems = 1200, ZeroBiasBytes = 8192 * 4;

    /// <summary>True when the stage-1 scratch is F32 (<c>DOTLLM_LORA_TMP=f32</c>, a measurement arm); false = BF16 (default).</summary>
    internal bool Tmp32 { get; }

    /// <summary>Largest rank among the active adapter's resident sites (each site carries its own, #2172).</summary>
    internal int Rank => _sites.Count == 0 ? 0 : _sites.Values.Max(s => s.Rank);

    /// <summary>Test seam: called with the count of sites already uploaded before each site's upload; a throw simulates an upload failure part-way (#2187 review).</summary>
    internal Action<int>? UploadFault { get; set; }

    /// <summary>Receives the tensor name of every site a delta was recorded for (test seam).</summary>
    internal Action<string>? Tap { get; set; }

    /// <summary>Device bytes held by the factors, the stage-1 scratch and the im2col rows.</summary>
    internal long DeviceBytes => _sites.Values.Sum(s => s.A.Size + s.B.Size) + (_tmp?.Size ?? 0) + (_rows?.Size ?? 0) + (_zeros?.Size ?? 0);

    internal VulkanVisionLora(VulkanDevice device, int blocks, VulkanDevice.Buffer dummy, Func<string, int, int, uint[], OlalaKernel> kernel,
        Action<OlalaKernel, uint[], uint, uint, uint, VulkanDevice.Buffer[]> run, Action invalidate)
    {
        _device = device; _blocks = blocks; _dummy = dummy; _kernel = kernel; _run = run; _invalidate = invalidate;
        Tmp32 = ParseTmp(Environment.GetEnvironmentVariable(TmpEnvVar));
    }

    internal static bool ParseTmp(string? v)
    {
        if (string.IsNullOrWhiteSpace(v)) return false;
        return v.Trim().ToLowerInvariant() switch
        {
            "bf16" => false,
            "f32" => true,
            _ => throw new ArgumentException($"{TmpEnvVar}='{v}' is not one of f32, bf16."),
        };
    }

    /// <summary>Makes <paramref name="adapter"/> current: uploads its factors when it is not the resident adapter, and sizes the stage-1 scratch for <paramref name="maxRows"/> rows.</summary>
    internal void Begin(ILoraAdapter adapter, long maxRows, VisionLoraMutant mutant)
    {
        _mutant = mutant;
        if (!ReferenceEquals(adapter, _adapter))
        {
            ReleaseSites();
            // Upload into a local table and mark the adapter resident only once EVERY site is on the device: a throw part-way (allocation failure, a factor above 65504) must not leave
            // _adapter set over a partial table, or the next request with the same adapter passes the ReferenceEquals check and silently runs with the sites uploaded so far (#2187 review).
            var uploaded = new Dictionary<(int Index, string Site), Site>();
            try
            {
                // A site at scale 0 is not uploaded: Resolve then reports it absent, so its linear keeps the fused base kernel (bit-identical to no adapter at that site).
                foreach (var (index, site, w) in adapter.EnumerateVisionWeights())
                    if (adapter.ScaleFor(in w) != 0f) { UploadFault?.Invoke(uploaded.Count); uploaded[(index, site)] = Upload(adapter, index, site, w); }
            }
            catch
            {
                foreach (var u in uploaded.Values) { u.A.Dispose(); u.B.Dispose(); }
                throw;
            }
            foreach (var kv in uploaded) _sites[kv.Key] = kv.Value;
            _adapter = adapter;
            _invalidate();
        }
        // Every device buffer this request can bind is sized HERE, before any dispatch is recorded: re-allocating one mid-recording would reset the descriptor caches under
        // dispatches already recorded into the open command buffer.
        long need = Math.Max(256, maxRows * Rank * (Tmp32 ? 4 : 2));
        bool grew = false;
        if (_tmp is null || _tmpCap < need) { _tmp?.Dispose(); _tmp = _device.AllocateDeviceLocal(need); _tmpCap = need; grew = true; }
        long rowsNeed = Math.Max(256, maxRows * MaxIm2colRowElems * 2);
        if (_rows is null || _rowsCap < rowsNeed) { _rows?.Dispose(); _rows = _device.AllocateDeviceLocal(rowsNeed); _rowsCap = rowsNeed; grew = true; }
        if (_zeros is null || _zerosCap < ZeroBiasBytes)
        {
            _zeros?.Dispose();
            _zeros = _device.AllocateDeviceLocal(ZeroBiasBytes);
            _device.Upload(new byte[ZeroBiasBytes], _zeros);
            _zerosCap = ZeroBiasBytes;
            grew = true;
        }
        if (grew) _invalidate();
    }

    /// <summary>Forgets the active adapter's device factors (call when the encoder is done with a request; the next <see cref="Begin"/> with the same adapter re-uses them).</summary>
    internal void End() => _mutant = VisionLoraMutant.None;

    private VulkanDevice.Buffer Pack(nint src, LoraWeightDType dt, long count, string what)
    {
        var halves = new Half[(count + 1) & ~1L];
        for (long i = 0; i < count; i++)
        {
            float v = dt switch
            {
                LoraWeightDType.F16 => (float)((Half*)src)[i],
                LoraWeightDType.BF16 => BitConverter.UInt32BitsToSingle((uint)((ushort*)src)[i] << 16),
                LoraWeightDType.F32 => ((float*)src)[i],
                _ => throw new NotSupportedException($"vision LoRA factor type {dt} is not supported (F32, F16 or BF16)."),
            };
            if (Math.Abs(v) > 65504f) throw new InvalidDataException($"vision LoRA {what}: factor value {v} is outside the F16 range.");
            halves[i] = (Half)v;
        }
        var buf = _device.AllocateDeviceLocal(Math.Max(256, halves.Length * 2L));
        try { _device.Upload(System.Runtime.InteropServices.MemoryMarshal.AsBytes(halves.AsSpan()), buf); }
        catch { buf.Dispose(); throw; }
        return buf;
    }

    private Site Upload(ILoraAdapter adapter, int index, string site, LoraLayerWeights w)
    {
        string name = VisionLoraSites.TensorName(index, site);
        int r = adapter.RankFor(in w);
        var b = Pack(w.BHandle, w.WeightDType, (long)r * w.InputDim, name + " lora_a");
        VulkanDevice.Buffer a;
        try { a = Pack(w.AHandle, w.ResolvedAWeightDType, (long)w.OutputDim * r, name + " lora_b"); }
        catch { b.Dispose(); throw; }   // A's pack or upload failed: do not leak B
        return new Site(a, b, w.InputDim, w.OutputDim, r, adapter.ScaleFor(in w));
    }

    private void ReleaseSites()
    {
        foreach (var s in _sites.Values) { s.A.Dispose(); s.B.Dispose(); }
        _sites.Clear();
        _adapter = null;
    }

    /// <summary>True when the active adapter adapts (<paramref name="index"/>, <paramref name="site"/>) and no mutant skips it.</summary>
    internal bool Has(int index, string site) => Resolve(index, site, out _);

    private bool Resolve(int index, string site, out Site s)
    {
        s = null!;
        if (_adapter is null) return false;
        bool block = VisionLoraSites.IsBlockSite(site);
        bool projector = site is VisionLoraSites.Mm0 or VisionLoraSites.Mm1 or VisionLoraSites.Mm2;
        if (_mutant == VisionLoraMutant.SkipTowerBlocks && block) return false;
        if (_mutant == VisionLoraMutant.SkipProjector && projector) return false;
        if (_mutant == VisionLoraMutant.SkipPatchEmbedding && site is VisionLoraSites.PatchEmbd or VisionLoraSites.PatchEmbd1) return false;
        int at = _mutant == VisionLoraMutant.WrongLayer && block ? (index + 1) % _blocks : index;
        return _sites.TryGetValue((at, site), out s!);
    }

    private static uint F(float f) => BitConverter.SingleToUInt32Bits(f);

    /// <summary>Zeros (F32) for the bias input of a GEMM that has no bias but runs the bias-only epilogue in front of an adapted site (sized in <see cref="Begin"/>).</summary>
    internal VulkanDevice.Buffer ZeroBias(int floats)
        => floats * 4L <= _zerosCap ? _zeros! : throw new InvalidOperationException($"zero-bias scratch of {_zerosCap} bytes cannot cover {floats} outputs");

    /// <summary>The im2col rows scratch (F16, sized in <see cref="Begin"/> for every token of the request).</summary>
    internal VulkanDevice.Buffer Rows(long bytes)
        => bytes <= _rowsCap ? _rows! : throw new InvalidOperationException($"im2col scratch of {_rowsCap} bytes cannot hold {bytes}");

    /// <summary>
    /// Records stage 1 and stage 2 of one adapted site. <paramref name="xk"/>: 0 activation rows (<paramref name="x"/>, row stride <paramref name="xStride"/>), 1 F16 rows (<paramref name="xh"/>), 2 the Inkling 2 patch merge.
    /// <paramref name="mode"/> is the <c>vit_lora_apply</c> MODE; <paramref name="y"/> is finished in place (mode 4 writes the F16 <paramref name="yh"/>). Returns false when the adapter has no such site.
    /// </summary>
    internal bool Apply(int index, string site, int xk, VulkanDevice.Buffer x, VulkanDevice.Buffer? xh, int K, int T, int xStride, int mw, int gw, int posOff,
        VulkanDevice.Buffer y, int M, uint mode, int yOff = 0, VulkanDevice.Buffer? ls = null, VulkanDevice.Buffer? rope = null, VulkanDevice.Buffer? yh = null, float scaleMul = 1f)
    {
        if (!Resolve(index, site, out var s)) return false;
        if (s.In != K || s.Out != M) throw new ArgumentException($"vision LoRA {VisionLoraSites.TensorName(index, site)} is {s.In}x{s.Out}; the base linear is {K}x{M}.");
        Tap?.Invoke(VisionLoraSites.TensorName(index, site));
        int rank = s.Rank;
        string tmpSuffix = Tmp32 ? "_tmp32" : "";
        var k1 = _kernel("vit_lora_a" + tmpSuffix, 4, 7, [(uint)xk]);
        _run(k1, [(uint)K, (uint)rank, (uint)T, (uint)xStride, (uint)mw, (uint)gw, (uint)posOff], (uint)rank, (uint)T, 1, [x, xh ?? _dummy, s.B, _tmp!]);
        var k2 = _kernel("vit_lora_apply" + tmpSuffix, 6, 5, [mode]);
        _run(k2, [(uint)M, (uint)rank, (uint)T, (uint)yOff, F(s.Scale * scaleMul)], (uint)(((M / 2) + 255) / 256), (uint)T, 1,
            [s.A, _tmp!, y, ls ?? _dummy, rope ?? _dummy, yh ?? _dummy]);
        return true;
    }

    /// <summary>Shapes the adapter must have for a tower: refuses (naming the site) what the tower has no linear for. Same checks as the CPU encoders.</summary>
    internal static void Validate(ILoraAdapter adapter, string tower, int blocks, Func<int, string, (int In, int Out)?> dims)
        => VisionLoraApplier.Validate(adapter, tower, blocks, dims);

    /// <inheritdoc/>
    public void Dispose()
    {
        ReleaseSites();
        _tmp?.Dispose(); _rows?.Dispose(); _zeros?.Dispose();
        _tmp = _rows = _zeros = null;
    }
}
