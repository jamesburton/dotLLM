using System.Globalization;

namespace DotLLM.Vulkan;

/// <summary>
/// Pure decisions that keep PTQ1_0 prefill submissions short (#2096), kept free of device state so they can be unit-tested on the CPU.
/// The tiled 128x128 coopmat GEMM runs ~10 TFLOP/s; the untiled one-workgroup-per-(row, token) fallback runs ~0.5 TFLOP/s and
/// a single-layer submission over 1024 rows takes ~1.5-2 s, past the iGPU's device-loss threshold.
/// </summary>
internal static class Ptq1PrefillPolicy
{
    /// <summary>Rows per engine forward the untiled GEMM is capped at (~0.26 s per layer submission on Strix, Bonsai 2.5 27B).</summary>
    internal const int UntiledChunkTokens = 128;

    /// <summary>LM-head rows per submission on the untiled arm (~6 ms per row on a 248k vocabulary; 64 rows is ~0.4 s).</summary>
    internal const int UntiledHeadRows = 64;

    /// <summary>
    /// Token rows of one untiled PTQ1_0 FFN GEMM per submission (#2109). The untiled GEMM costs ~0.5 ms per row per projection on Strix (Bonsai 2.5 27B), so
    /// 256 rows is ~0.13 s and a 1024-row direct forward (perplexity) no longer puts a layer's three FFN GEMMs, ~1.5 s together, in one submission.
    /// </summary>
    internal const int UntiledGemmSliceRows = 256;

    /// <summary>Per-submission budget for a PTQ1_0 model, seconds (the generic default is 1.0).</summary>
    internal const double BudgetSeconds = 0.6;

    /// <summary>Dense prior, seconds per GFLOP, when the tiled GEMM is in use (0.2 TFLOP/s: ~50x slower than measured).</summary>
    internal const double TiledPriorSecondsPerGflop = 5e-3;

    /// <summary>Dense prior, seconds per GFLOP, on the untiled arm (0.1 TFLOP/s: ~5x slower than measured).</summary>
    internal const double UntiledPriorSecondsPerGflop = 1e-2;

    /// <summary>
    /// Engine prefill chunk for a model. On the untiled PTQ1_0 arm a chunk above <see cref="UntiledChunkTokens"/> (or 0 = unchunked) is
    /// lowered to it; an explicit <c>DOTLLM_VULKAN_PREFILL_CHUNK</c> is honoured.
    /// </summary>
    /// <param name="hasPtq1">The model keeps PTQ1_0 projections packed on the device.</param>
    /// <param name="tiled">The tiled GEMM is supported on this device.</param>
    /// <param name="chunkEnvSet">The user set <c>DOTLLM_VULKAN_PREFILL_CHUNK</c>.</param>
    /// <param name="chunk">The chunk otherwise in force (0 = no tiling).</param>
    /// <returns>Chunk tokens.</returns>
    internal static int ChunkTokens(bool hasPtq1, bool tiled, bool chunkEnvSet, int chunk)
        => hasPtq1 && !tiled && !chunkEnvSet && (chunk == 0 || chunk > UntiledChunkTokens) ? UntiledChunkTokens : chunk;

    /// <summary>
    /// Budget and dense prior for a PTQ1_0 model, or null for any other model (the generic budget applies).
    /// <paramref name="budgetEnvMs"/> is the raw <c>DOTLLM_VK_SUBMIT_BUDGET_MS</c>; a positive value overrides <see cref="BudgetSeconds"/>.
    /// </summary>
    /// <param name="hasPtq1">The model keeps PTQ1_0 projections packed on the device.</param>
    /// <param name="tiled">The tiled GEMM is supported on this device.</param>
    /// <param name="budgetEnvMs">Raw value of <c>DOTLLM_VK_SUBMIT_BUDGET_MS</c>, or null.</param>
    /// <returns>The pair, or null.</returns>
    internal static (double BudgetSeconds, double PriorSecondsPerGflop)? SubmitBudget(bool hasPtq1, bool tiled, string? budgetEnvMs)
    {
        if (!hasPtq1) return null;
        double budget = double.TryParse(budgetEnvMs, NumberStyles.Float, CultureInfo.InvariantCulture, out double ms) && ms > 0
            ? ms / 1000 : BudgetSeconds;
        return (budget, tiled ? TiledPriorSecondsPerGflop : UntiledPriorSecondsPerGflop);
    }

    /// <summary>LM-head rows per submission: the untiled arm halves a larger default unless the user chose a size.</summary>
    /// <param name="rows">Configured rows (0 = never split).</param>
    /// <param name="tiled">The tiled GEMM is supported on this device.</param>
    /// <param name="headRowsEnvSet">The user set <c>DOTLLM_VK_PTQ1_HEAD_ROWS</c>.</param>
    /// <returns>Rows per submission.</returns>
    internal static int HeadRows(int rows, bool tiled, bool headRowsEnvSet)
        => rows > UntiledHeadRows && !tiled && !headRowsEnvSet ? UntiledHeadRows : rows;

    /// <summary>
    /// Whether a forward of <paramref name="rows"/> rows may put every layer in one submission. Not on the untiled PTQ1_0 arm: 9-32 rows
    /// over 64 layers there is 1.2-4 s, past the device-loss threshold.
    /// </summary>
    /// <param name="rows">Rows in the forward.</param>
    /// <param name="fuseMaxRows">Largest forward fused into one submission.</param>
    /// <param name="hasPtq1">The model keeps PTQ1_0 projections packed on the device.</param>
    /// <param name="tiled">The tiled GEMM is supported on this device.</param>
    /// <returns>True when the whole forward is one submission.</returns>
    internal static bool FuseAllLayers(int rows, int fuseMaxRows, bool hasPtq1, bool tiled)
        => rows <= fuseMaxRows && !(hasPtq1 && !tiled);

    /// <summary>
    /// Which GEMM arm a problem takes: tiled when it is available and the WHOLE problem has at least <paramref name="minTokens"/> rows.
    /// Chosen from the total, never from a slice, so a split LM head runs one arm for every slice (bit-identical to the unsplit head).
    /// </summary>
    /// <param name="tiledAvailable">The tiled pipeline can run on this device.</param>
    /// <param name="forceUntiled">The caller forces the untiled kernel.</param>
    /// <param name="totalRows">Rows (tokens) in the whole problem.</param>
    /// <param name="minTokens">Smallest problem sent to the tiled arm.</param>
    /// <returns>True for the tiled arm.</returns>
    internal static bool UseTiled(bool tiledAvailable, bool forceUntiled, int totalRows, int minTokens)
        => tiledAvailable && !forceUntiled && totalRows >= minTokens;

    /// <summary>
    /// Rows per submission for one PTQ1_0 GEMM over <paramref name="rows"/> rows, or 0 when it stays one dispatch (#2109). Only the untiled arm splits:
    /// the tiled arm is ~20x faster per row. The arm is decided from the WHOLE problem (<see cref="UseTiled"/>), never from a slice, so every slice runs the
    /// same kernel and the result is bit-identical to the unsplit GEMM.
    /// </summary>
    /// <param name="configured">Rows per submission wanted (0 = never split).</param>
    /// <param name="tiledAvailable">The tiled pipeline can run on this device.</param>
    /// <param name="rows">Rows (tokens) in the whole problem.</param>
    /// <param name="tiledMinTokens">Smallest problem sent to the tiled arm.</param>
    /// <returns>Rows per submission, or 0 for no split.</returns>
    internal static int GemmSliceRows(int configured, bool tiledAvailable, int rows, int tiledMinTokens)
        => configured > 0 && rows > configured && !UseTiled(tiledAvailable, forceUntiled: false, rows, tiledMinTokens) ? configured : 0;

    /// <summary>Submissions a problem of <paramref name="rows"/> rows needs at <paramref name="sliceRows"/> rows each (1 when <paramref name="sliceRows"/> is 0).</summary>
    /// <param name="rows">Rows in the whole problem.</param>
    /// <param name="sliceRows">Rows per submission from <see cref="GemmSliceRows"/>.</param>
    /// <returns>Slice count.</returns>
    internal static int GemmSliceCount(int rows, int sliceRows) => sliceRows <= 0 ? 1 : (rows + sliceRows - 1) / sliceRows;

    /// <summary>
    /// Whether every layer of a forward over <paramref name="rows"/> rows must be its own submission because its FFN (every forward) or token-mixer (main forward) projections are sliced across submissions:
    /// the budget's layer packing and its rate fit assume a layer is one submission, which a mid-layer submit breaks.
    /// </summary>
    /// <param name="hasPtq1Ffn">This forward slices at least one packed PTQ1_0 FFN or mixer projection; a PTQ1_0 LM head alone does not slice layers.</param>
    /// <param name="configured">Rows per submission wanted (0 = never split).</param>
    /// <param name="tiledAvailable">The tiled pipeline can run on this device.</param>
    /// <param name="rows">Rows in the forward.</param>
    /// <param name="tiledMinTokens">Smallest problem sent to the tiled arm.</param>
    /// <returns>True when each layer submits alone.</returns>
    internal static bool LayerPerSubmission(bool hasPtq1Ffn, int configured, bool tiledAvailable, int rows, int tiledMinTokens)
        => hasPtq1Ffn && GemmSliceRows(configured, tiledAvailable, rows, tiledMinTokens) > 0;

    /// <summary>
    /// Forward rows above which the still-unsliced GDN scan and attention warn (#2123). The mixer projections are sliced like the FFN GEMMs; the scan and
    /// attention are not (the kernels take whole buffers, no row offset). Each was timed in its own submission on Strix, Bonsai 2.5 27B untiled (a layer
    /// submission's max is set by the 256-row GEMM slices, so it bounds nothing): the scan is 3 / 4 / 7 ms mean at 1024 / 2048 / 3072 rows (linear), attention
    /// 5 / 15 / 37 ms mean, 47 ms max at 3072 (about n^2.2). Extrapolated attention is ~0.17 s at 6144 rows and reaches the 0.6 s budget near 11000, so 6144 keeps
    /// a 3x margin; the fit past 3072 rows is not measured. The LM head slices (64 rows each, #2081) are the longer submission: 0.38 / 0.40 / 0.47 s at those rows.
    /// </summary>
    internal const int MixerWarnRows = 6144;

    /// <summary>Whether a sliced forward of <paramref name="rows"/> rows should warn that its scan and attention are not sliced.</summary>
    /// <param name="rows">Rows in the forward.</param>
    /// <returns>True above <see cref="MixerWarnRows"/>.</returns>
    internal static bool WarnsUnslicedMixer(int rows) => rows > MixerWarnRows;

    /// <summary>The token slices of a problem of <paramref name="rows"/> rows at <paramref name="per"/> rows each (one slice when <paramref name="per"/> is 0). The production loop iterates this.</summary>
    /// <param name="rows">Rows in the whole problem.</param>
    /// <param name="per">Rows per slice from <see cref="GemmSliceRows"/>.</param>
    /// <returns>(start, length) pairs that tile [0, rows) in order.</returns>
    internal static IEnumerable<(int Start, int Length)> GemmSlices(int rows, int per)
    {
        if (per <= 0) { yield return (0, rows); yield break; }
        for (int r0 = 0; r0 < rows; r0 += per) yield return (r0, Math.Min(per, rows - r0));
    }
}
