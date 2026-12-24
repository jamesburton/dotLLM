using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Interop;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Loads any grouped K-quant MMQ SPIR-V with the <see cref="MoeGroupedMatmulKQuantMmqKernel"/> ABI (5 buffers, 7 push constants,
/// x = 64-row weight tile, indirect tile list or legacy grid) so a shader form can be tested and timed by name (#2486).
/// </summary>
internal sealed class GroupedMmqSpv : IDisposable
{
    private const int PushConstantBytes = 7 * sizeof(uint);
    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly nint _pool;
    private readonly DescriptorSetCache _cache;

    public ComputePipeline Pipeline { get; }
    public string Name { get; }
    public int TileN { get; }
    public int BlockBytes { get; }

    private GroupedMmqSpv(VulkanDevice device, VulkanModule module, ComputePipeline pipeline, string name, int tileN, int blockBytes)
    {
        _device = device;
        _module = module;
        Pipeline = pipeline;
        Name = name;
        TileN = tileN;
        BlockBytes = blockBytes;
        _pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: 5);
        _cache = new DescriptorSetCache(device, _pool, pipeline, buffersPerSet: 5);
    }

    public static GroupedMmqSpv? TryLoad(VulkanDevice device, string spvDir, string name, int tileN, int blockBytes)
    {
        string path = Path.Combine(spvDir, name + ".spv");
        if (!File.Exists(path)) return null;
        var module = VulkanModule.LoadFromFile(device, path);
        Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[5];
        for (int i = 0; i < bindings.Length; i++) bindings[i] = new VkDescriptorBinding((uint)i);
        var pipeline = module.CreateComputePipeline("main", bindings, PushConstantBytes, requiredSubgroupSize: 0);
        return new GroupedMmqSpv(device, module, pipeline, name, tileN, blockBytes);
    }

    public unsafe void RecordIndirect(nint cmd, VulkanDevice.Buffer bank, VulkanDevice.Buffer xq, VulkanDevice.Buffer xds, VulkanDevice.Buffer offsets,
        VulkanDevice.Buffer y, VulkanDevice.Buffer args, int argsOffset, int m, int k, int rows, int numExperts, int tileListBase = -1)
    {
        Bind(cmd, bank, xq, xds, offsets, y, m, k, rows, numExperts, (uint)(tileListBase >= 0 ? tileListBase : numExperts + 1));
        VulkanApi.vkCmdDispatchIndirect(cmd, args.Handle, (ulong)argsOffset);
    }

    public void Record(nint cmd, VulkanDevice.Buffer bank, VulkanDevice.Buffer xq, VulkanDevice.Buffer xds, VulkanDevice.Buffer offsets,
        VulkanDevice.Buffer y, int m, int k, int rows, int numExperts, int maxRowsPerExpert)
    {
        Bind(cmd, bank, xq, xds, offsets, y, m, k, rows, numExperts, 0u);
        VulkanApi.vkCmdDispatch(cmd, (uint)((m + 63) / 64), (uint)((maxRowsPerExpert + TileN - 1) / TileN), (uint)numExperts);
    }

    private unsafe void Bind(nint cmd, VulkanDevice.Buffer bank, VulkanDevice.Buffer xq, VulkanDevice.Buffer xds, VulkanDevice.Buffer offsets,
        VulkanDevice.Buffer y, int m, int k, int rows, int numExperts, uint tileList)
    {
        Span<nint> buffers = stackalloc nint[5] { bank.Handle, xq.Handle, xds.Handle, offsets.Handle, y.Handle };
        nint set = _cache.GetOrCreate(buffers);
        VulkanApi.vkCmdBindPipeline(cmd, VkPipelineBindPoint.Compute, Pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmd, VkPipelineBindPoint.Compute, Pipeline.Layout, 0, 1, set, 0, 0);
        int blocksPerRow = k / 256;
        long rowBytes = (long)blocksPerRow * BlockBytes;
        Span<uint> pc = stackalloc uint[7] { (uint)m, (uint)k, (uint)rows, (uint)numExperts, (uint)blocksPerRow, (uint)(rowBytes / 4), tileList };
        fixed (uint* p = pc)
            VulkanApi.vkCmdPushConstants(cmd, Pipeline.Layout, VkShaderStageFlags.Compute, 0, PushConstantBytes, (nint)p);
    }

    public void Dispose()
    {
        if (_pool != 0) VulkanApi.vkDestroyDescriptorPool(_device.Handle, _pool, 0);
        Pipeline.Dispose();
        _module.Dispose();
    }
}

/// <summary>
/// #2486: the grouped MMQ shaders in the llama.cpp mul_mmq layout (<c>moe_grouped_matmul_{q4_k,q5_k,q6_k}_mmq_l128_n{16,32}</c>, the grouped
/// port of #2480's <c>matmul_q4_k_mmq_l128</c>) and the shipped grouped forms, each against the CPU GEMM over the same packed bytes with
/// UNQUANTIZED activations. Fixtures: uniform weights, the heterogeneous sub-block weights of #2480's review (scales over 0..63 with varying
/// high bits, mins decoupled from scales; <see cref="Q4KFixtureStrengthTests"/>), and small activations (amax 1e-3 / 1e-5; every form
/// keeps the activation pair f32). Expert row counts straddle the 16- and 32-row tile edges, and M is not a multiple of 64.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanMoeGroupedL128Tests
{
    private readonly ITestOutputHelper _out;
    public VulkanMoeGroupedL128Tests(ITestOutputHelper output) => _out = output;

    internal static readonly string[] Q4KShaders =
    [
        "moe_grouped_matmul_q4_k_mmq_n16", "moe_grouped_matmul_q4_k_mmq_n32",
        "moe_grouped_matmul_q4_k_mmq_l128_n16", "moe_grouped_matmul_q4_k_mmq_l128_n32",
    ];

    internal static readonly string[] Q5KShaders =
    [
        "moe_grouped_matmul_q5_k_mmq_n16", "moe_grouped_matmul_q5_k_mmq_n32",
        "moe_grouped_matmul_q5_k_mmq_l128_n16", "moe_grouped_matmul_q5_k_mmq_l128_n32",
    ];

    internal static readonly string[] Q6KShaders =
    [
        "moe_grouped_matmul_q6_k_mmq_n32",   // the shipped Q6_K form (#2467) has no 16-row twin
        "moe_grouped_matmul_q6_k_mmq_l128_n16", "moe_grouped_matmul_q6_k_mmq_l128_n32",
    ];

    internal static IEnumerable<string> AllShaders => Q4KShaders.Concat(Q5KShaders).Concat(Q6KShaders);

    internal static int TileOf(string shader) => shader.EndsWith("_n16", StringComparison.Ordinal) ? 16 : 32;
    internal static string QuantOf(string shader) =>
        shader.Contains("_q5_k_", StringComparison.Ordinal) ? "q5_k" : shader.Contains("_q6_k_", StringComparison.Ordinal) ? "q6_k" : "q4_k";
    internal static int BlockBytes(string quant) => quant switch { "q5_k" => 176, "q6_k" => 210, _ => 144 };
    internal static byte[] Quantize(string quant, float[] w, int m, int k) => quant switch
    {
        "q5_k" => Q5KFixture.QuantizeRows(w, m, k),
        "q6_k" => Q6KFixture.QuantizeRows(w, m, k),
        _ => Q4KFixture.QuantizeRows(w, m, k),
    };
    internal static float[] CpuGemm(string quant, byte[] w, float[] x, int m, int k, int n) => quant switch
    {
        "q5_k" => Q5KFixture.CpuGemmQ5K(w, x, m, k, n),
        "q6_k" => Q6KFixture.CpuGemmQ6K(w, x, m, k, n),
        _ => Q4KFixture.CpuGemmQ4K(w, x, m, k, n),
    };

    public static IEnumerable<object[]> ParityCases()
    {
        (int m, int k, string counts)[] shapes =
        [
            (130, 512, "3,0,17,40,1,16,15,31,32,33"),
            (64, 2048, "16,15,17,1,0,33"),          // Qwen4 gate/up K, 8 super-blocks (four #545 flushes)
            (200, 256, "5,7,1,0,20,64"),
        ];
        foreach (string s in AllShaders)
            foreach (var (m, k, counts) in shapes)
                foreach (string fixture in new[] { "uniform", "hetero" })
                    yield return [s, m, k, counts, fixture, true];
        foreach (string s in AllShaders)
            yield return [s, 130, 512, "3,0,17,40,1,16,15,31,32,33", "hetero", false];   // legacy 3-D grid
    }

    public static IEnumerable<object[]> SmallActivationCases()
    {
        foreach (string s in AllShaders)
        {
            yield return [s, 1e-3f];
            yield return [s, 1e-5f];
        }
    }

    [SkippableTheory]
    [MemberData(nameof(ParityCases))]
    public void MatchesCpuReference(string shader, int m, int k, string counts, string fixture, bool indirect)
        => RunCase(shader, m, k, counts, fixture, actRange: 1f, indirect, seed: 0x2486);

    [SkippableTheory]
    [MemberData(nameof(SmallActivationCases))]
    public void SmallActivations_MatchCpuReference(string shader, float amax)
        => RunCase(shader, 130, 512, "3,0,17,40,1,16,15,31,32,33", "hetero", amax, indirect: true, seed: 0x2487);

    private void RunCase(string shader, int m, int k, string counts, string fixture, float actRange, bool indirect, int seed)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(device.HasIntegerDotProduct, "integer dot product unavailable.");
        string quant = QuantOf(shader);
        int tileN = TileOf(shader);
        using var kernel = GroupedMmqSpv.TryLoad(device, spvDir, shader, tileN, BlockBytes(quant))
            ?? throw new Xunit.Sdk.XunitException($"{shader}.spv missing.");
        using var quantRows = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("quantize_q8_1_rows.spv missing.");

        int[] expertRows = Array.ConvertAll(counts.Split(','), int.Parse);
        int numExperts = expertRows.Length;
        uint[] offsets = new uint[numExperts + 1];
        int rows = 0;
        for (int e = 0; e < numExperts; e++) { offsets[e] = (uint)rows; rows += expertRows[e]; }
        offsets[numExperts] = (uint)rows;

        var rng = new Random(seed + m * 31 + k + rows);
        var expertBytes = new byte[numExperts][];
        for (int e = 0; e < numExperts; e++)
        {
            float[] w = fixture == "hetero" ? Q4KFixture.HeterogeneousWeights(rng, m, k, 0.5f) : Q4KFixture.RandomFloats(rng, m * k, 0.5f);
            expertBytes[e] = Quantize(quant, w, m, k);
        }
        byte[] bank = expertBytes.SelectMany(b => b).ToArray();
        float[] x = Q4KFixture.RandomFloats(rng, rows * k, actRange);

        float[] expected = new float[(long)rows * m];
        for (int e = 0; e < numExperts; e++)
        {
            int n = expertRows[e];
            if (n == 0) continue;
            float[] xe = x.AsSpan((int)offsets[e] * k, n * k).ToArray();
            float[] ye = CpuGemm(quant, expertBytes[e], xe, m, k, n);
            ye.CopyTo(expected, (long)offsets[e] * m);
        }

        float[] actual = Run(device, spvDir, quantRows, kernel, bank, x, offsets, m, k, rows, numExperts, indirect, expertRows.Max());
        double num = 0, den = 0;
        for (int i = 0; i < actual.Length; i++) { double d = actual[i] - expected[i]; num += d * d; den += (double)expected[i] * expected[i]; }
        Assert.True(den > 0, "degenerate reference");
        double rel = Math.Sqrt(num / den);
        _out.WriteLine($"{shader} m={m} k={k} {fixture} amax={actRange:G2} indirect={indirect}: relL2 {rel:E3}");
        Assert.True(rel < 0.02, $"{shader} m={m} k={k} counts={counts} {fixture} amax={actRange:G2} indirect={indirect}: relL2 {rel:E3}");
    }

    internal static float[] Run(VulkanDevice device, string spvDir, QuantizeQ8_1RowsKernel quantRows, GroupedMmqSpv kernel, byte[] bank, float[] x,
        uint[] offsets, int m, int k, int rows, int numExperts, bool indirect, int maxRows)
    {
        using var bufW = device.Allocate(((long)bank.Length + 3) & ~3L);
        using var bufX = device.Allocate((long)rows * k * sizeof(float));
        using var bufXq = device.Allocate(QuantizeQ8_1RowsKernel.PackedBytes(rows, k));
        using var bufXds = device.Allocate(QuantizeQ8_1RowsKernel.ScaleBytes(rows, k));
        using var bufOff = device.Allocate(Math.Max(offsets.Length, MoeBuildTileListKernel.OffsetsBufferUints(numExperts, rows)) * sizeof(uint));
        using var bufArgs = device.Allocate(64);
        using var bufY = device.Allocate((long)rows * m * sizeof(float));
        device.Upload(new ReadOnlySpan<byte>(bank), bufW);
        device.Upload(x, bufX);
        device.Upload(MemoryMarshal.AsBytes<uint>(offsets), bufOff);
        // The tile-list pipeline must outlive the submit (a `using` inside the branch below would destroy it before execution).
        using var build = indirect ? MoeBuildTileListKernel.Create(device, spvDir) : null;
        using (var ctx = device.CreateSubmitContext())
        {
            ctx.Begin();
            quantRows.Record(ctx.CommandBuffer, bufX, bufXq, bufXds, rows, k);
            KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer);
            if (build is not null)
            {
                int mTiles = (m + 63) / 64;
                build.Record(ctx.CommandBuffer, bufOff, bufArgs, numExperts, mTiles, mTiles, tileRows: kernel.TileN);
                KernelSupport.ComputeToIndirectAndComputeBarrier(ctx.CommandBuffer);
                kernel.RecordIndirect(ctx.CommandBuffer, bufW, bufXq, bufXds, bufOff, bufY, bufArgs, 0, m, k, rows, numExperts);
            }
            else
            {
                kernel.Record(ctx.CommandBuffer, bufW, bufXq, bufXds, bufOff, bufY, m, k, rows, numExperts, maxRows);
            }
            ctx.SubmitAndWait();
        }
        float[] actual = new float[(long)rows * m];
        device.Download(bufY, actual);
        return actual;
    }

    /// <summary>
    /// Opt-in timing (<c>DOTLLM_2486_BENCH=1</c>) at Qwen4-35B-A3B's expert shapes: gate/up (M 512, K 2048) and down (M 2048, K 512), 256 experts,
    /// <c>DOTLLM_2486_TOKENS</c> (default 512) tokens routed top-8 at random. Arms: each shipped and l128 form on its own tile list, and the production
    /// split (experts with at most 16 rows on the 16-row kernel, the rest on the 32-row kernel) for both families. Per-arm driver statistics
    /// (<see cref="VulkanModule.CapturePipelineStatisticsEnvVar"/>) and the max |difference| against the shipped split are printed.
    /// <c>DOTLLM_2486_QUANT</c> = comma list of q4_k (default), q5_k, q6_k, or "all"; <c>DOTLLM_2486_PASSES</c> (default 7).
    /// </summary>
    [SkippableFact]
    public void Bench_Qwen4ExpertShapes()
    {
        Skip.IfNot(string.Equals(Environment.GetEnvironmentVariable("DOTLLM_2486_BENCH"), "1", StringComparison.Ordinal), "DOTLLM_2486_BENCH=1 to enable.");
        string? saved = Environment.GetEnvironmentVariable(VulkanModule.CapturePipelineStatisticsEnvVar);
        Environment.SetEnvironmentVariable(VulkanModule.CapturePipelineStatisticsEnvVar, "1");
        try { BenchCore(); }
        finally { Environment.SetEnvironmentVariable(VulkanModule.CapturePipelineStatisticsEnvVar, saved); }
    }

    private void BenchCore()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(device.HasIntegerDotProduct, "integer dot product unavailable.");
        _out.WriteLine($"Device: {device.DeviceName} (VendorId 0x{device.VendorId:X4})");
        int tokens = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_2486_TOKENS"), NumberStyles.Integer, CultureInfo.InvariantCulture, out int t) && t > 0 ? t : 512;
        int passes = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_2486_PASSES"), NumberStyles.Integer, CultureInfo.InvariantCulture, out int p) && p > 0 ? p : 7;
        string quantSel = Environment.GetEnvironmentVariable("DOTLLM_2486_QUANT") ?? "q4_k";
        using var quantRows = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("quantize_q8_1_rows.spv missing.");
        using var split = MoeBuildTileListSplitKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("split build missing.");
        using var build = MoeBuildTileListKernel.Create(device, spvDir);

        const int numExperts = 256, topK = 8;
        var rng = new Random(0x2486);
        int[] counts = new int[numExperts];
        for (int tok = 0; tok < tokens; tok++)
        {
            var chosen = new HashSet<int>();
            while (chosen.Count < topK) chosen.Add(rng.Next(numExperts));
            foreach (int e in chosen) counts[e]++;
        }
        int rows = tokens * topK;
        uint[] offsets = new uint[numExperts + 1];
        for (int e = 0, acc = 0; e <= numExperts; e++) { offsets[e] = (uint)acc; if (e < numExperts) acc += counts[e]; }
        _out.WriteLine($"tokens {tokens}, rows {rows}, experts with <=16 rows: {counts.Count(c => c <= 16)}, max rows {counts.Max()}, passes {passes}");

        string[] quants = quantSel is "all" or "both" ? new[] { "q4_k", "q5_k", "q6_k" } : quantSel.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        foreach (string q in quants)
        {
            int blockBytes = BlockBytes(q);
            string[] names = q switch { "q5_k" => Q5KShaders, "q6_k" => Q6KShaders, _ => Q4KShaders };
            var arms = names.Select(n => GroupedMmqSpv.TryLoad(device, spvDir, n, TileOf(n), blockBytes) ?? throw new Xunit.Sdk.XunitException($"{n}.spv missing")).ToArray();
            try
            {
                foreach (var a in arms) _out.WriteLine($"  {a.Name}: {Describe(device, a.Pipeline.Pipeline)}");
                foreach (var (m, k, label) in new[] { (512, 2048, "gate/up"), (2048, 512, "down") })
                    TimeShape(device, quantRows, build, split, arms, offsets, counts, rows, numExperts, m, k, blockBytes, passes, $"{q} {label} M={m} K={k}");
            }
            finally { foreach (var a in arms) a.Dispose(); }
        }
    }

    private void TimeShape(VulkanDevice device, QuantizeQ8_1RowsKernel quantRows, MoeBuildTileListKernel build, MoeBuildTileListSplitKernel split,
        GroupedMmqSpv[] arms, uint[] offsets, int[] counts, int rows, int numExperts, int m, int k, int blockBytes, int passes, string title)
    {
        var rng = new Random(m + k);
        byte[] bank = new byte[(long)numExperts * m * (k / 256) * blockBytes];
        rng.NextBytes(bank);
        for (long off = 0; off + blockBytes <= bank.Length; off += blockBytes)
        {
            if (blockBytes == 210)   // Q6_K: fp16 d at byte 208
                BitConverter.TryWriteBytes(bank.AsSpan((int)off + 208, 2), (Half)(0.0005f + (float)rng.NextDouble() * 0.002f));
            else
            {
                BitConverter.TryWriteBytes(bank.AsSpan((int)off, 2), (Half)(0.001f + (float)rng.NextDouble() * 0.01f));
                BitConverter.TryWriteBytes(bank.AsSpan((int)off + 2, 2), (Half)(0.001f + (float)rng.NextDouble() * 0.01f));
            }
        }
        float[] x = Q4KFixture.RandomFloats(rng, rows * k, 1f);
        int mTiles = (m + 63) / 64;
        long offUints = MoeBuildTileListKernel.OffsetsBufferUints(numExperts, rows);

        using var bufW = device.Allocate(((long)bank.Length + 3) & ~3L);
        using var bufX = device.Allocate((long)rows * k * 4);
        using var bufXq = device.Allocate(QuantizeQ8_1RowsKernel.PackedBytes(rows, k));
        using var bufXds = device.Allocate(QuantizeQ8_1RowsKernel.ScaleBytes(rows, k));
        using var off16 = device.Allocate(offUints * 4);
        using var off32 = device.Allocate(offUints * 4);
        using var offSp = device.Allocate(offUints * 4);
        using var args16 = device.Allocate(64);
        using var args32 = device.Allocate(64);
        using var argsSp = device.Allocate(MoeBuildTileListSplitKernel.ArgsBytes);
        using var bufY = device.Allocate((long)rows * m * 4);
        device.Upload(new ReadOnlySpan<byte>(bank), bufW);
        device.Upload(x, bufX);
        foreach (var b in new[] { off16, off32, offSp }) device.Upload(MemoryMarshal.AsBytes<uint>(offsets), b);
        using (var ctx = device.CreateSubmitContext())
        {
            ctx.Begin();
            quantRows.Record(ctx.CommandBuffer, bufX, bufXq, bufXds, rows, k);
            build.Record(ctx.CommandBuffer, off16, args16, numExperts, mTiles, mTiles, tileRows: 16);
            build.Record(ctx.CommandBuffer, off32, args32, numExperts, mTiles, mTiles, tileRows: 32);
            split.Record(ctx.CommandBuffer, offSp, argsSp, numExperts, mTiles, mTiles);
            ctx.SubmitAndWait();
        }
        int baseB = MoeBuildTileListSplitKernel.ListBBase(numExperts);
        const int argB = 2 * MoeBuildTileListKernel.ArgsStrideBytes;

        // arms: each loaded form on its own tile list, plus the production split per family (the shipped Q6_K form is 32-row only, so its
        // "split" is the single 32-row list)
        var labels = new List<string>();
        var recorders = new List<Action<nint>>();
        foreach (var a in arms)
        {
            var arm = a;
            labels.Add(arm.Name.Replace("moe_grouped_matmul_", "", StringComparison.Ordinal));
            recorders.Add(cmd => arm.RecordIndirect(cmd, bufW, bufXq, bufXds, arm.TileN == 16 ? off16 : off32, bufY, arm.TileN == 16 ? args16 : args32, 0, m, k, rows, numExperts));
        }
        GroupedMmqSpv? Find(bool l128, int tile) => arms.FirstOrDefault(a => a.TileN == tile && a.Name.Contains("_l128_", StringComparison.Ordinal) == l128);
        foreach (bool l128 in new[] { false, true })
        {
            var lo = Find(l128, 16);
            var hi = Find(l128, 32)!;
            labels.Add(l128 ? "split l128 (n16+n32)" : lo is null ? "shipped n32 (no split)" : "split shipped (n16+n32)");
            if (lo is null)
                recorders.Add(cmd => hi.RecordIndirect(cmd, bufW, bufXq, bufXds, off32, bufY, args32, 0, m, k, rows, numExperts));
            else
                recorders.Add(cmd =>
                {
                    lo.RecordIndirect(cmd, bufW, bufXq, bufXds, offSp, bufY, argsSp, 0, m, k, rows, numExperts);
                    hi.RecordIndirect(cmd, bufW, bufXq, bufXds, offSp, bufY, argsSp, argB, m, k, rows, numExperts, tileListBase: baseB);
                });
        }

        float[] RunOnce(int i)
        {
            using var ctx = device.CreateSubmitContext();
            ctx.Begin();
            recorders[i](ctx.CommandBuffer);
            ctx.SubmitAndWait();
            var o = new float[(long)rows * m];
            device.Download(bufY, o);
            return o;
        }
        float[] reference = RunOnce(labels.Count - 2);   // shipped split = production today
        var maxDiff = new double[labels.Count];
        double refRms = Math.Sqrt(reference.Select(v => (double)v * v).Average());
        for (int i = 0; i < labels.Count; i++)
        {
            float[] o = RunOnce(i);
            double md = 0;
            for (int j = 0; j < o.Length; j++) md = Math.Max(md, Math.Abs(o[j] - reference[j]));
            maxDiff[i] = md;
        }

        var times = labels.Select(_ => new List<double>()).ToArray();
        for (int pass = 0; pass < passes; pass++)
        {
            var order = Enumerable.Range(0, labels.Count).ToArray();
            int rot = pass % order.Length;
            order = order.Skip(rot).Concat(order.Take(rot)).ToArray();
            if ((pass & 1) == 1) Array.Reverse(order);
            foreach (int i in order)
            {
                using var ctx = device.CreateSubmitContext();
                ctx.Begin();
                recorders[i](ctx.CommandBuffer);
                recorders[i](ctx.CommandBuffer);
                recorders[i](ctx.CommandBuffer);
                var sw = Stopwatch.StartNew();
                ctx.SubmitAndWait();
                times[i].Add(sw.Elapsed.TotalMilliseconds / 3.0);
            }
        }
        double shippedSplit = Median(times[labels.Count - 2]);
        _out.WriteLine($" {title} ({passes} passes; ms per op = submit of 3 / 3; ratio = shipped split / arm; ref rms {refRms:E3})");
        for (int i = 0; i < labels.Count; i++)
        {
            double med = Median(times[i]);
            _out.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"  | {labels[i],-26} | {med,8:F3} ({times[i].Min(),7:F3}-{times[i].Max(),7:F3}) | {shippedSplit / med,6:F3} | max|d| {maxDiff[i]:E2} |"));
        }
    }

    private static double Median(List<double> xs)
    {
        var s = xs.OrderBy(v => v).ToArray();
        return s.Length % 2 == 1 ? s[s.Length / 2] : (s[s.Length / 2 - 1] + s[s.Length / 2]) / 2;
    }

    private static string Describe(VulkanDevice device, nint pipeline)
    {
        if (!device.HasPipelineExecutableProperties) return "(no executable properties)";
        try
        {
            var execs = device.GetPipelineSubgroupSizes(pipeline);
            var parts = new List<string>();
            for (int i = 0; i < execs.Count; i++)
            {
                var stats = device.GetPipelineExecutableStatistics(pipeline, (uint)i);
                parts.Add($"[subgroupSize={execs[i].SubgroupSize}; " + string.Join("; ", stats.Select(s => $"{s.Name}={s.Value}")) + "]");
            }
            return string.Join(" ", parts);
        }
        catch (Exception ex) { return $"(query failed: {ex.Message})"; }
    }
}
