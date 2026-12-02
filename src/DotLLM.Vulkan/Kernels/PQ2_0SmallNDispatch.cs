using System.Globalization;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Issue #446 / #470 — the PQ2_0 matmul small-<c>n</c> dispatch policy, shared by every Vulkan
/// model that carries PQ2_0 weights so the three call sites cannot drift apart.
/// </summary>
/// <remarks>
/// <para>
/// <b>Three kernels, chosen by token count.</b> <c>n = 1</c> is the decode GEMV.
/// <c>2 &lt;= n &lt;= </c><see cref="MultiColumnMaxN"/> (default 16 since #1365, 8 before) is the multi-column GEMV
/// (#470), which decodes each weight byte once for all <c>n</c> columns. Above that is the
/// 128x128 coopmat GEMM. The 9..16-column kernels are 4-rows-per-workgroup #474 variants; with the cap at 8 an
/// 9-row verify jumped from ~105 ms to ~320 ms on Bonsai-2 27B (Strix), a 3x cliff the 9..16 kernels remove (~107 ms). The per-token GEMV loop from #446 is now only a fallback, used when the
/// multi-column path is switched off.
/// </para>
/// <para>
/// <b>Why the GEMM loses at small n.</b> Its N-tile is 128 wide and does a full tile's PQ2_0
/// unpack per K-step however few columns are live (#440's RGP capture: VALU-bound on the unpack,
/// matrix pipe 99.5% idle), so it costs about 4-6 single-column GEMVs even at <c>n = 2</c>.
/// </para>
/// <para>
/// <b>Measured on gfx1151</b> (<c>Bench_PQ2_0MultiColumnGemv</c>, Bonsai 27B shapes, cost relative
/// to ONE single-column GEMV, 3 arms rotated each pass, medians):
/// </para>
/// <code>
///                        n=2    n=3    n=4    n=6    n=8
/// lm_head   multi-col  1.14x  1.34x  1.86x  2.68x  3.51x    loop 8.19x, GEMM 4.38x at n=8
///           GEMM       4.28x  4.35x  4.33x  4.32x  4.38x
/// ffn_down  multi-col  1.21x  1.60x  2.16x  3.32x  4.52x    loop 7.83x, GEMM 6.20x at n=8
/// attn_out  multi-col  1.18x  1.32x  1.58x  2.62x  5.08x    loop 6.76x, GEMM 5.45x at n=8
/// </code>
/// <para>
/// The multi-column kernel is below the GEMM at every <c>n &lt;= 8</c> on every shape measured,
/// and below the loop everywhere from <c>n = 2</c>. Its closest margin is <c>attn_output</c> at
/// <c>n = 8</c> (5.08x vs 5.45x). Past 8 the GEMM is flat while two multi-column passes would cost
/// more than 7x, so 8 is also where the GEMM should take over.
/// </para>
/// <para>
/// <b>#474 multi-row kernels.</b> Both GEMV paths now default to 4 output rows per 64-lane
/// workgroup, so each activation load feeds 4 weight rows (see
/// <see cref="MatMulPQ2_0GemvF32Kernel"/>; <c>DOTLLM_VK_PQ2_0_MULTIROW=0</c> restores the #470
/// kernels). The table above is the #470 baseline. Measured against it
/// (<c>Bench_PQ2_0MultiRowGemv</c>, same session, new cost / #470 cost):
/// </para>
/// <code>
///                  n=1    n=2    n=3    n=4    n=5    n=6    n=7    n=8
/// attn_q          0.57   0.80   0.83   0.81   0.75   0.62   0.51   0.44
/// attn_output     0.57   0.83   0.80   0.76   0.70   0.57   0.45   0.39
/// ffn_gate/up     0.54   0.83   0.81   0.79   0.71   0.61   0.54   0.46
/// ffn_down        0.56   0.85   0.76   0.62   0.50   0.48   0.44   0.42
/// lm_head         0.59   0.69   0.68   0.62   0.57   0.55   0.53   0.51   (S=1: 3.11 -> 1.84 ms)
/// </code>
/// <para>
/// At n = 2 the uint-per-lane variant measured 0.59-0.70 here but lost in situ (below), so the
/// byte-per-lane one ships. End to end on Bonsai 2 27B the forward
/// costs 0.78 / 0.84 / 0.85 / 0.79 / 0.63 / 0.66 of #470 at S = 1 / 2 / 3 / 4 / 6 / 8, and plain
/// decode goes from 13.25 to 16.69 tok/s. The multi-column path is now further below the GEMM at
/// n = 8 than before, so the GEMM crossover has likely moved above 8; not yet measured.
/// </para>
/// <para>
/// <b>Escape hatches</b>, read once on first use because this sits on the record path:
/// <c>DOTLLM_VK_PQ2_0_MULTICOL_MAX_N</c> caps the multi-column range (<c>0</c> disables it);
/// <c>DOTLLM_VK_PQ2_0_GEMV_LOOP_MAX_N</c> is the #446 loop threshold that applies beyond it
/// (default 4, <c>0</c> disables the loop). Both at <c>0</c> restores the pre-#446
/// <c>n == 1 ? GEMV : GEMM</c> dispatch.
/// </para>
/// <para>
/// <b>Why the loop needs no barriers.</b> Token <c>t</c> reads <c>x[t·K ..]</c> and writes
/// <c>y[t·M ..]</c>; the ranges are disjoint across tokens and the weight buffer is read-only, so
/// there is no hazard between successive dispatches and they are free to overlap.
/// </para>
/// </remarks>
public static class PQ2_0SmallNDispatch
{
    /// <summary>
    /// Largest <c>n</c> for which the per-token GEMV loop is preferred to the batched GEMM, when
    /// the multi-column kernel does not cover <c>n</c>.
    /// </summary>
    public const int DefaultGemvLoopMaxN = 4;

    /// <summary>Environment variable overriding <see cref="DefaultGemvLoopMaxN"/>; <c>0</c> disables the loop.</summary>
    public const string ThresholdEnvVar = "DOTLLM_VK_PQ2_0_GEMV_LOOP_MAX_N";

    /// <summary>Largest <c>n</c> sent to the multi-column GEMV by default.</summary>
    public const int DefaultMultiColumnMaxN = MatMulPQ2_0GemvF32Kernel.WideMaxColumns;   // #1365: 16 (was 8, the cliff)

    /// <summary>Cap for hosts whose 9..16-row PQ2_0 path is unmeasured (MoE host, <c>VulkanTransformerModel</c>; #1374): they stay on the 8-column range.</summary>
    public const int UnvalidatedHostMaxColumns = MatMulPQ2_0GemvF32Kernel.MaxColumns;

    /// <summary>Environment variable overriding <see cref="DefaultMultiColumnMaxN"/>; <c>0</c> disables the multi-column path.</summary>
    public const string MultiColumnEnvVar = "DOTLLM_VK_PQ2_0_MULTICOL_MAX_N";

    private static readonly int Threshold = ReadEnv(ThresholdEnvVar, DefaultGemvLoopMaxN, int.MaxValue);
    private static readonly int MultiColumnFromEnv =
        ReadEnv(MultiColumnEnvVar, DefaultMultiColumnMaxN, MatMulPQ2_0GemvF32Kernel.WideMaxColumns);

    /// <summary>
    /// The effective loop threshold: the GEMV loop is recorded for <c>n &lt;= </c> this when the
    /// multi-column kernel does not take <c>n</c>. <c>0</c> disables the loop.
    /// </summary>
    public static int GemvLoopMaxN => Threshold;

    /// <summary>
    /// The effective multi-column range: <c>2 &lt;= n &lt;= </c> this goes to
    /// <see cref="MatMulPQ2_0GemvF32Kernel.RecordColumns"/>. <c>0</c> or <c>1</c> disables it.
    /// </summary>
    public static int MultiColumnMaxN => MultiColumnMaxNOverride ?? MultiColumnFromEnv;

    /// <summary>
    /// In-process override of <see cref="MultiColumnMaxN"/>, so a benchmark can A/B the
    /// multi-column path against the pre-#470 dispatch in one session. Not for production use:
    /// it is read at record time, so changing it mid-forward mixes the two paths.
    /// </summary>
    internal static int? MultiColumnMaxNOverride { get; set; }

    private static int ReadEnv(string name, int fallback, int max)
        => int.TryParse(Environment.GetEnvironmentVariable(name),
               NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) && v >= 0
           ? Math.Min(v, max)
           : fallback;

    /// <summary>Which kernel family <see cref="Select"/> picks.</summary>
    public enum Route
    {
        /// <summary>Single-column decode GEMV (n = 1).</summary>
        Gemv,
        /// <summary>Multi-column GEMV (2..cap rows, weights read once).</summary>
        MultiColumn,
        /// <summary>One single-column GEMV per token (#446).</summary>
        GemvLoop,
        /// <summary>The 128x128 coopmat / scalar GEMM.</summary>
        Gemm,
    }

    /// <summary>
    /// The pure routing decision behind <see cref="Record"/>, kept free of device state so it can be unit-tested.
    /// </summary>
    /// <param name="n">Token count.</param>
    /// <param name="multiColumnMaxN">Effective multi-column cap (<see cref="MultiColumnMaxN"/>).</param>
    /// <param name="hostMaxColumns">The calling host's cap on top of that.</param>
    /// <param name="columnsAvailable">Columns the loaded GEMV kernels support.</param>
    /// <param name="loopMaxN">The GEMV-loop threshold (<see cref="GemvLoopMaxN"/>).</param>
    /// <param name="smallRowGemv">False forces the GEMM for every n &gt; 1 (#2090).</param>
    /// <returns>The route.</returns>
    public static Route Select(int n, int multiColumnMaxN, int hostMaxColumns, int columnsAvailable, int loopMaxN, bool smallRowGemv)
    {
        if (n == 1) return Route.Gemv;
        if (!smallRowGemv) return Route.Gemm;
        if (n <= Math.Min(multiColumnMaxN, hostMaxColumns) && n <= columnsAvailable) return Route.MultiColumn;
        return n <= loopMaxN ? Route.GemvLoop : Route.Gemm;
    }

    /// <summary>
    /// Records <c>C[n, m] = B[n, k] @ W_pq2_0[m, k]^T</c> through whichever kernel is fastest at
    /// this <paramref name="n"/>.
    /// </summary>
    /// <param name="cmdBuf">Command buffer to record into.</param>
    /// <param name="gemv">Decode-path PQ2_0 GEMV, including its multi-column variants.</param>
    /// <param name="gemm">Prefill-path PQ2_0 GEMM.</param>
    /// <param name="weights">Packed PQ2_0 weights.</param>
    /// <param name="input">Activations, <c>[n, k]</c> row-major.</param>
    /// <param name="output">Output, <c>[n, m]</c> row-major.</param>
    /// <param name="m">Output rows per token.</param>
    /// <param name="k">Inner dimension.</param>
    /// <param name="n">Token count.</param>
    /// <param name="hostMaxColumns">
    /// Cap the calling host applies on top of <see cref="MultiColumnMaxN"/>. The dense qwen35 host (measured, #1365) passes the default;
    /// the MoE host and <c>VulkanTransformerModel</c> pass <see cref="UnvalidatedHostMaxColumns"/> (8) because no PQ2_0 model runs on them
    /// to measure 9..16 rows (#1374).
    /// </param>
    /// <param name="smallRowGemv">
    /// False restores the single GEMM route for every <c>n &gt; 1</c> (the host's <c>SmallRowGemvEnabled</c> switch, #2090): neither the multi-column GEMV nor the
    /// per-token loop is taken, so a short prefill and a stacked one run the same kernel.
    /// </param>
    public static void Record(
        nint cmdBuf,
        MatMulPQ2_0GemvF32Kernel gemv, MatMulPQ2_0GemmF32Kernel gemm,
        VulkanDevice.Buffer weights, VulkanDevice.Buffer input, VulkanDevice.Buffer output,
        int m, int k, int n, int hostMaxColumns = int.MaxValue, bool smallRowGemv = true)
    {
        ArgumentNullException.ThrowIfNull(gemv);
        ArgumentNullException.ThrowIfNull(gemm);
        if (n <= 0) throw new ArgumentOutOfRangeException(nameof(n));

        switch (Select(n, MultiColumnMaxN, hostMaxColumns, gemv.MaxColumnsAvailable, Threshold, smallRowGemv))
        {
            case Route.Gemv:
                gemv.Record(cmdBuf, weights, input, output, m, k);
                return;
            case Route.MultiColumn:
                gemv.RecordColumns(cmdBuf, weights, input, output, m, k, n);
                return;
            case Route.GemvLoop:
                for (int t = 0; t < n; t++)
                    gemv.Record(cmdBuf, weights, input, output, m, k,
                        xOffsetElements: t * k, yOffsetElements: t * m);
                return;
        }

        gemm.Record(cmdBuf, weights, input, output, m, k, n);
    }
}
