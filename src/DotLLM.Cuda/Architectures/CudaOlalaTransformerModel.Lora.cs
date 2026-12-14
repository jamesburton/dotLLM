using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda.Architectures;

/// <summary>Deliberately wrong LoRA implementations of <see cref="CudaOlalaTransformerModel"/> that prove the tests can fail (CLAUDE.md "Prove the Test Can Fail"). Test-only.</summary>
internal enum CudaOlalaLoraMutant
{
    /// <summary>The real implementation.</summary>
    None,
    /// <summary>The adapter is admitted and then ignored.</summary>
    SkipAll,
    /// <summary>Every delta is applied twice.</summary>
    ApplyTwice,
    /// <summary>The <c>alpha / rank</c> scale is replaced by 1.</summary>
    DropScale,
    /// <summary>Stage 2 reads rank - 1 columns of A.</summary>
    RankOffByOne,
    /// <summary>The site named by <see cref="CudaOlalaTransformerModel.LoraMutantSite"/> is skipped (a trailing <c>*</c> matches a prefix).</summary>
    SkipSite,
    /// <summary>The adapter factors of layer <c>(layer + 1) % layers</c> are applied.</summary>
    WrongLayer,
    /// <summary>The shared-expert up delta joins after the ReLU^2 instead of before it.</summary>
    SharedUpReluBeforeDelta,
    /// <summary>The sequence-state ownership binding is not checked (the guard-removed control of the cross-adapter refusal test).</summary>
    NoOwnershipGuard,
    /// <summary>The embedding delta is not applied (#2332).</summary>
    SkipEmbedding,
    /// <summary>The LM-head delta is not applied (#2332).</summary>
    SkipHead,
    /// <summary>The embedding gathers the column of token + 1 (#2332).</summary>
    EmbeddingWrongToken,
    /// <summary>The embedding reads its down factor row-major (#2332).</summary>
    EmbeddingRowMajor,
    /// <summary>DoRA: the g scale of both model sites is not applied (#2333).</summary>
    DropDoraScale,
    /// <summary>DoRA: g is read shifted by one feature (#2333).</summary>
    DoraShiftedG,
    /// <summary>DoRA: g is read in reverse feature order (#2333).</summary>
    DoraReversedG,
}

/// <summary>
/// Runtime LoRA on the CUDA Olala forward (#1984, epic #2143). Site contract: <see cref="OlalaLoraSites"/> (every linear projection incl. the F32 router, the shared expert and the routed experts).
/// Factors are resident as F16 (<see cref="CudaLoraWeightsF16"/>) and read directly by the fused two-stage kernels of <c>olala.cu</c> (<c>olala_lora_*</c>): widened in registers, F32 accumulate. The model's
/// activations are BF16 (never widened), so the delta kernels read and write the stored activation in place (one extra rounding of the site output, like its own store); the stage-1 intermediate
/// <c>tmp[rows, rank]</c> is BF16 by default (<c>DOTLLM_LORA_TMP=f32</c> opts into F32). The delta joins the projection output before whatever consumes it: the router delta joins the F32 logit before the sigmoid and
/// the top-k, the shared and routed up deltas join before the ReLU^2 (the base GEMV then runs without its fused activation and the delta kernel applies it), the routed down delta is weighted by the routing weight.
/// Unlike the CPU and Vulkan hosts, routed-expert groups of mixed rank or scale within one (layer, up|down) are refused by name (RequireUniform; #2340). A scale of 0 skips every launch, so the logits are bit-identical to the unadapted forward. The adapter is applied to the model-owned sequence state, so one adapter (or none) must serve a whole sequence:
/// the recurrent state and the K/V history computed under one adapter are not valid under another.
/// Verified on an RTX 3060 (CudaOlalaLoraTests 57/57, CudaOlalaParityTests 11/11 at 40d2531db); the sequence state is bound to its adapter (<see cref="RecurrentAdapterBinding"/>).
/// </summary>
public sealed unsafe partial class CudaOlalaTransformerModel
{
    private sealed class ExpertTables
    {
        public int UpRank, DownRank;            // the experts' own rank (#2172): one per (layer, up|down) group; mixed within a group is refused by name
        public float UpScale, DownScale;
        public nint UpA, UpB, DownA, DownB;     // device arrays of E F16-factor pointers (0 entry = expert not adapted); 0 = no site of that kind in this layer
    }

    private ILoraAdapter? _lora;
    private CudaLoraWeightsF16? _loraWeights;
    private Dictionary<int, ExpertTables>? _loraExperts;

    /// <summary>Holds the DoRA g vectors of the model sites (#2333); this host applies the deltas with its own kernels, so the applier part of the class is unused.</summary>
    private CudaModelSiteLora? _doraG;

    private static DotLLM.Core.Configuration.QuantizationType QtOf(OlalaWeightKind k) => k switch
    {
        OlalaWeightKind.Q8_0 => DotLLM.Core.Configuration.QuantizationType.Q8_0,
        OlalaWeightKind.Q6_K => DotLLM.Core.Configuration.QuantizationType.Q6_K,
        OlalaWeightKind.BF16 => DotLLM.Core.Configuration.QuantizationType.BF16,
        _ => DotLLM.Core.Configuration.QuantizationType.F32,
    };

    private int DoraMutantCode => LoraMutant == CudaOlalaLoraMutant.DoraShiftedG ? 1 : LoraMutant == CudaOlalaLoraMutant.DoraReversedG ? 2 : 0;

    /// <summary>The DoRA g of the active adapter's <paramref name="site"/> (null for plain LoRA).</summary>
    private CudaModelSiteLora.DoraG? DoraOfSite(string site) => LoraActive ? _doraG?.DoraOf(_loraWeights!.Source, site) : null;
    private ILoraAdapter? _loraValidated;

    /// <summary>Pins the model-owned recurrent and K/V state to the adapter (or the base model) that advanced it, as on the CPU and Vulkan hosts (#2143).</summary>
    private readonly RecurrentAdapterBinding _binding = new();

    /// <summary>Test seam (mutants), default none.</summary>
    internal CudaOlalaLoraMutant LoraMutant { get; set; }

    /// <summary>Site name (or prefix ending in <c>*</c>) skipped by <see cref="CudaOlalaLoraMutant.SkipSite"/>.</summary>
    internal string? LoraMutantSite { get; set; }

    /// <summary>
    /// Stage-1 tmp mode override for tests: 0 F32, 1 BF16 round-to-nearest-even, 2 BF16 truncation (a deliberately wrong mode). Null follows <c>DOTLLM_LORA_TMP</c> (default BF16).
    /// </summary>
    internal int? LoraTmpModeOverride { get; set; }

    private static int? s_loraTmpEnv;

    /// <summary>Unset or <c>bf16</c> is BF16 (the default, 1), <c>f32</c> is F32 (0); anything else is an error rather than a silent default.</summary>
    internal static int ParseLoraTmpEnv(string? v) => string.IsNullOrWhiteSpace(v) || v.Equals("bf16", StringComparison.OrdinalIgnoreCase) ? 1
        : v.Equals("f32", StringComparison.OrdinalIgnoreCase) ? 0
        : throw new ArgumentException($"DOTLLM_LORA_TMP='{v}' is not one of f32, bf16.");

    private int LoraTmpMode => LoraTmpModeOverride ?? (s_loraTmpEnv ??= ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP")));

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <summary>Test hook: the staged adapter and whether its device factors are still live.</summary>
    internal (ILoraAdapter? Source, bool Live) LoraWeightsStateForTest => (_loraWeights?.Source, _loraWeights is { IsDisposed: false });

    /// <summary>Resident device bytes of the staged adapter: the F16 factors plus the per-layer expert pointer tables.</summary>
    internal long LoraDeviceBytes => (_loraWeights?.DeviceBytes ?? 0) + (_loraExperts?.Count ?? 0) * 4L * _o.ExpertCount * sizeof(ulong);

    /// <inheritdoc/>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        if (ReferenceEquals(adapter, _loraValidated)) return;
        // #2332: the embedding / LM-head sites are admitted once by LoraModelSites.Require and applied below; the per-layer contract sees the layer sites only.
        LoraDora.RequireNoLayerSiteDora(adapter, nameof(CudaOlalaTransformerModel), DotLLM.Core.Lora.ModelSiteSupport.BothWithDora);   // a layer-level magnitude stays refused by name (#2375); embed_tokens + lm_head apply DoRA (#2333)
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(CudaOlalaTransformerModel), Config.VocabSize, Config.HiddenSize, ModelSiteSupport.BothWithDora);
        OlalaLoraSites.Validate(new CudaDoraFreeLayerView(new LayerWindowLoraAdapter(adapter, 0, Config.NumLayers)), nameof(CudaOlalaTransformerModel), Config);
        _loraValidated = adapter;
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => ForwardWithAdapter(tokenIds, positions, adapter, lastTokenLogitsOnly: false);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState)
        => ForwardWithAdapter(tokenIds, positions, adapter, lastTokenLogitsOnly: false);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState,
                           bool lastTokenLogitsOnly)
        => ForwardWithAdapter(tokenIds, positions, adapter, lastTokenLogitsOnly);

    private ITensor ForwardWithAdapter(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, ILoraAdapter? adapter, bool lastTokenLogitsOnly)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (adapter is null) return ForwardCore(tokenIds, positions, lastTokenLogitsOnly);
        RequireAdapterAcceptable(adapter);
        if (positions.Length > 0 && positions[0] != 0 && LoraMutant != CudaOlalaLoraMutant.NoOwnershipGuard)
            _binding.RequireCanBind(adapter, "The olala CUDA sequence state");   // a foreign-bound state is refused before any staging
        _context.MakeCurrent();
        StageAdapter(adapter);
        _lora = adapter;
        try { return ForwardCore(tokenIds, positions, lastTokenLogitsOnly); }
        finally { _lora = null; }
    }

    /// <summary>Uploads <paramref name="adapter"/> (F16 factors plus the routed-expert pointer tables) unless it is already staged; the previous adapter stays live if staging throws.</summary>
    private void StageAdapter(ILoraAdapter adapter)
    {
        if (ReferenceEquals(_loraWeights?.Source, adapter) && _loraWeights is { IsDisposed: false }) return;
        // Admission (CLAUDE.md rule 2 spirit): the F16 factors must fit free VRAM next to the resident weights; refuse rather than fail mid-copy or spill. The previous adapter,
        // still resident while the new one stages, counts against the free memory (it is freed only after the new one is up).
        long need = 0;
        foreach (var (_, _, _, w) in adapter.EnumerateWeights()!) need += ((long)w.InputDim + w.OutputDim) * adapter.RankFor(in w) * sizeof(ushort);
        CudaDriverApi.cuMemGetInfo_v2(out nuint free, out nuint total).ThrowOnError();
        long reserve = 256L << 20;   // scratch growth for the tmp buffer and the pointer tables
        if (need + reserve > (long)free)
            throw new InvalidOperationException($"CUDA olala: LoRA adapter '{adapter.Name}' needs {need / (1 << 20)} MiB of F16 factors (rank {adapter.Rank}) but only {(long)free / (1 << 20)} MiB of {(long)total / (1 << 20)} MiB are free "
                                                + "after the resident weights and state. The factors are never widened or spilled; use a lower rank, adapt fewer experts, or free GPU memory.");
        CudaLoraWeightsF16? staged = null;
        Dictionary<int, ExpertTables>? tables = null;
        try
        {
            staged = CudaLoraWeightsF16.Stage(adapter);
            tables = BuildExpertTables(adapter, staged);
        }
        catch
        {
            if (tables is not null) FreeExpertTables(tables);
            staged?.Dispose();
            throw;
        }
        _doraG ??= new CudaModelSiteLora(null!) { DoraTables = site => site == LoraAdapter.EmbedTokensSite ? new CudaModelSiteLora.DoraTable(_embed, QtOf(_embedKind), OnDevice: true) : new CudaModelSiteLora.DoraTable(_output.Ptr, QtOf(_output.Kind), OnDevice: true) };
        _doraG.EnsureDora(adapter);   // #2333: g from the device tables, before anything is enqueued (a refusal leaves the previous adapter staged)
        var oldW = _loraWeights; var oldT = _loraExperts;
        _loraWeights = staged; _loraExperts = tables;
        oldW?.Dispose();
        if (oldT is not null) FreeExpertTables(oldT);
    }

    private Dictionary<int, ExpertTables> BuildExpertTables(ILoraAdapter adapter, CudaLoraWeightsF16 staged)
    {
        var result = new Dictionary<int, ExpertTables>();
        int e = _o.ExpertCount;
        var layers = new HashSet<int>();
        foreach (var (layer, proj, _, _) in adapter.EnumerateWeights()!)
            if (OlalaLoraSites.TryParseExpertSite(proj, out _, out _)) layers.Add(layer);
        var (upNames, downNames) = OlalaLoraSites.ExpertSiteNames(e);
        try
        {
            foreach (int layer in layers)
            {
                var up = new ulong[2][]; var down = new ulong[2][];
                for (int i = 0; i < 2; i++) { up[i] = new ulong[e]; down[i] = new ulong[e]; }
                bool anyUp = false, anyDown = false;
                int upRank = 0, downRank = 0; float upScale = 0f, downScale = 0f;
                for (int j = 0; j < e; j++)
                {
                    if (staged.TryGet(layer, upNames[j], out nint ua, out nint ub, out _, out _, out int ur, out float us)) { RequireUniform(adapter, layer, "up", anyUp, upRank, upScale, ur, us); up[0][j] = (ulong)ua; up[1][j] = (ulong)ub; anyUp = true; upRank = ur; upScale = us; }
                    if (staged.TryGet(layer, downNames[j], out nint da, out nint db, out _, out _, out int dr, out float ds)) { RequireUniform(adapter, layer, "down", anyDown, downRank, downScale, dr, ds); down[0][j] = (ulong)da; down[1][j] = (ulong)db; anyDown = true; downRank = dr; downScale = ds; }
                }
                var t = new ExpertTables { UpRank = upRank, UpScale = upScale, DownRank = downRank, DownScale = downScale };
                result[layer] = t;
                if (anyUp) { t.UpA = UploadTable(up[0]); t.UpB = UploadTable(up[1]); }
                if (anyDown) { t.DownA = UploadTable(down[0]); t.DownB = UploadTable(down[1]); }
            }
        }
        catch { FreeExpertTables(result); throw; }
        return result;
    }

    /// <summary>The routed-expert kernels take one rank and scale per (layer, up|down) group: experts of one group at different ranks or scales are refused by name (never run at the wrong scale).</summary>
    private static void RequireUniform(ILoraAdapter adapter, int layer, string group, bool seen, int rank, float scale, int r, float s)
    {
        if (seen && (rank != r || scale != s))
            throw new DotLLM.Core.Lora.LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}': the routed-expert {group} sites of layer {layer} mix rank/scale ({rank}, {scale}) and ({r}, {s}); the Olala CUDA expert kernels take one rank and scale per layer group, so the adapter is refused rather than applied at the wrong scale. Tracked: LoRA-everywhere (#2143).");
    }

    private static nint UploadTable(ulong[] table)
    {
        CudaDriverApi.cuMemAlloc_v2(out nint p, (nuint)(table.Length * sizeof(ulong))).ThrowOnError();
        fixed (ulong* src = table) CudaDriverApi.cuMemcpyHtoD_v2(p, (nint)src, (nuint)(table.Length * sizeof(ulong))).ThrowOnError();
        return p;
    }

    private static void FreeExpertTables(Dictionary<int, ExpertTables> tables)
    {
        foreach (var t in tables.Values)
            foreach (nint p in new[] { t.UpA, t.UpB, t.DownA, t.DownB })
                if (p != 0) CudaDriverApi.cuMemFree_v2(p);
        tables.Clear();
    }

    private void DisposeLora()
    {
        _loraWeights?.Dispose(); _loraWeights = null;
        _doraG?.Dispose(); _doraG = null;
        if (_loraExperts is not null) FreeExpertTables(_loraExperts);
        _loraExperts = null;
    }

    // ───────────────────────────── per-site application ─────────────────────────────

    private bool LoraActive => _lora is not null && _loraWeights is not null && LoraMutant != CudaOlalaLoraMutant.SkipAll;

    /// <summary>A site's delta scale under the active mutant (the DropScale mutant runs every site at scale 1).</summary>
    private float SiteScale(float scale) => LoraMutant == CudaOlalaLoraMutant.DropScale ? 1f : scale;

    private int LoraRankA(int rank) => LoraMutant == CudaOlalaLoraMutant.RankOffByOne && rank > 1 ? rank - 1 : rank;

    private int LoraLayerKey(int layer) => LoraMutant == CudaOlalaLoraMutant.WrongLayer ? (layer + 1) % _blocks.Length : layer;

    private static bool SiteMatches(string site, string? pattern)
        => pattern is not null && (pattern.EndsWith('*') ? site.StartsWith(pattern.AsSpan(0, pattern.Length - 1), StringComparison.Ordinal) : site == pattern);

    /// <summary>The device factors of (<paramref name="layer"/>, <paramref name="site"/>) when the active adapter targets it with a non-zero scale.</summary>
    private bool TryLoraSite(int layer, string site, int inDim, int outDim, out nint a, out nint b, out int rank, out float scale)
    {
        a = b = 0; rank = 0; scale = 0f;
        if (!LoraActive) return false;
        if (LoraMutant == CudaOlalaLoraMutant.SkipSite && SiteMatches(site, LoraMutantSite)) return false;
        if (!_loraWeights!.TryGet(LoraLayerKey(layer), site, out a, out b, out int wIn, out int wOut, out rank, out scale)) return false;
        scale = SiteScale(scale);
        if (scale == 0f) { a = b = 0; return false; }   // scale 0: every launch is skipped, the logits stay bit-identical
        // The WrongLayer mutant may point at a layer whose site has other dimensions (attn_output differs between M and V layers): skip it rather than read past the factor buffers.
        if (wIn != inDim || wOut != outDim) { a = b = 0; return false; }
        return true;
    }

    private nint LoraTmpBuffer(long rows, int rank)
    {
        long bytes = rows * rank * (LoraTmpMode == 0 ? 4 : 2);
        return Scratch("lora_tmp", bytes);
    }

    /// <summary><c>y = epi(y + scale (x B^T) A^T)</c> when the active adapter targets (layer, site); false when it does not (the caller then keeps the fused base epilogue).</summary>
    private bool LoraDelta(int layer, string site, int inDim, int outDim, nint x, nint y, int rows, bool relu2 = false)
    {
        if (!TryLoraSite(layer, site, inDim, outDim, out nint a, out nint b, out int rank, out float scale)) return false;
        int mode = LoraTmpMode;
        nint tmp = LoraTmpBuffer(rows, rank);
        int passes = LoraMutant == CudaOlalaLoraMutant.ApplyTwice ? 2 : 1;
        for (int p = 0; p < passes; p++)
            _k.LoraDelta(x, b, a, tmp, y, rows, inDim, outDim, rank, scale, mode, relu2, _stream.Handle, LoraRankA(rank));
        return true;
    }

    private bool EmbeddingLoraActive()
        => LoraActive && _loraWeights!.TryGet(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite, out _, out _, out _, out _, out _, out float scale) && (SiteScale(scale) != 0f || DoraOfSite(LoraAdapter.EmbedTokensSite) is not null);

    /// <summary>
    /// The embedding LoRA on the stored activations (#2332): the F32 column gather of the down factor, then stage 2 on the BF16 (or F32 control) rows, before anything else touches them.
    /// A no-op without the site or at scale 0.
    /// </summary>
    private void ApplyModelEmbedding(nint idDev, nint res, int rows)
    {
        if (!LoraActive || LoraMutant == CudaOlalaLoraMutant.SkipEmbedding) return;
        if (!_loraWeights!.TryGet(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite, out nint a, out nint b, out int vocab, out int hidden, out int rank, out float scale)) return;
        scale = SiteScale(scale);
        var dora = DoraOfSite(LoraAdapter.EmbedTokensSite);   // DoRA: g (.) (row + delta) on the raw row, before the L2 normalisation; at scale 0 the delta is zero but g still applies
        if (scale == 0f) { if (dora is not null && LoraMutant != CudaOlalaLoraMutant.DropDoraScale) _k.LoraScaleCols(res, dora.Device, rows, hidden, f32y: false, _stream.Handle, DoraMutantCode); return; }
        nint tmp = Scratch("lora_model_tmp", Math.Max(4L, (long)rows * rank * sizeof(float)));
        int gm = LoraMutant == CudaOlalaLoraMutant.EmbeddingWrongToken ? 1 : LoraMutant == CudaOlalaLoraMutant.EmbeddingRowMajor ? 2 : 0;
        int passes = LoraMutant == CudaOlalaLoraMutant.ApplyTwice ? 2 : 1;
        for (int p = 0; p < passes; p++)
        {
            _k.LoraEmbedGather(idDev, b, tmp, vocab, rank, rows, _stream.Handle, gm);
            _k.LoraApplyStage2(tmp, a, res, rows, hidden, rank, scale, tmpMode: 0, _stream.Handle);
        }
        if (dora is not null && LoraMutant != CudaOlalaLoraMutant.DropDoraScale) _k.LoraScaleCols(res, dora.Device, rows, hidden, f32y: false, _stream.Handle, DoraMutantCode);
    }

    /// <summary>The LM-head LoRA on the raw logits (#2332): stage 1 over the stored final-normed rows, stage 2 into the F32 logits. A no-op without the site or at scale 0.</summary>
    private void ApplyModelHead(nint headIn, nint logits, int rows)
    {
        if (!LoraActive || LoraMutant == CudaOlalaLoraMutant.SkipHead) return;
        if (!_loraWeights!.TryGet(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite, out nint a, out nint b, out int hidden, out int vocab, out int rank, out float scale)) return;
        scale = SiteScale(scale);
        var dora = DoraOfSite(LoraAdapter.LmHeadSite);   // DoRA: g (.) (W h + delta) on the raw logits; at scale 0 the delta is zero but g still applies
        if (scale == 0f) { if (dora is not null && LoraMutant != CudaOlalaLoraMutant.DropDoraScale) _k.LoraScaleCols(logits, dora.Device, rows, vocab, f32y: true, _stream.Handle, DoraMutantCode); return; }
        nint tmp = Scratch("lora_model_tmp", Math.Max(4L, (long)rows * rank * sizeof(float)));
        int passes = LoraMutant == CudaOlalaLoraMutant.ApplyTwice ? 2 : 1;
        for (int p = 0; p < passes; p++)
        {
            _k.LoraStage1(headIn, b, tmp, rows, hidden, rank, tmpMode: 0, _stream.Handle);
            _k.LoraApplyStage2F32(tmp, a, logits, rows, vocab, LoraRankA(rank), scale, tmpMode: 0, _stream.Handle);
        }
        if (dora is not null && LoraMutant != CudaOlalaLoraMutant.DropDoraScale) _k.LoraScaleCols(logits, dora.Device, rows, vocab, f32y: true, _stream.Handle, DoraMutantCode);
    }

    private ExpertTables? LoraExpertTables(int layer)
        => LoraActive && _loraExperts is not null && _loraExperts.TryGetValue(LoraLayerKey(layer), out var t) ? t : null;
}
