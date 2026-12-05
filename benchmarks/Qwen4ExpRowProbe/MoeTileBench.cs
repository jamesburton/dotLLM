using System.Diagnostics;
using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;

/// <summary>
/// Kernel-only microbench of the class-B grouped MoE dp4a MMQ (Qwen4-35B-A3B layers 8-31: Q4_K gate/up m=512 k=2048, Q5_K down m=2048 k=512, 256 experts)
/// over one routing histogram, per row-tile policy (#2239 prefill-B). Random banks (timing only). No model load.
/// moetile [tokens=512] [sigma=0.6] [countsFile]   (countsFile: whitespace-separated per-expert row counts, e.g. dumped from a real forward)
/// </summary>
internal static class MoeTileBench
{
    public static void Run(string[] args)
    {
        int tokens = args.Length > 1 ? int.Parse(args[1]) : 512;
        double sigma = args.Length > 2 ? double.Parse(args[2], System.Globalization.CultureInfo.InvariantCulture) : 0.6;
        const int E = 256, TopK = 8, Hidden = 2048, Interm = 512, Reps = 20;
        string spv = Path.Combine(AppContext.BaseDirectory, "spv");
        using var device = VulkanDevice.Create();
        var rnd = new Random(11);

        int[] counts = new int[E];
        if (args.Length > 3)
        {
            var c = File.ReadAllText(args[3]).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).ToArray();
            Array.Copy(c, counts, Math.Min(E, c.Length));
        }
        else
        {
            var w = new double[E];
            for (int e = 0; e < E; e++) { double u1 = 1 - rnd.NextDouble(), u2 = rnd.NextDouble(); w[e] = Math.Exp(sigma * Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2)); }
            for (int t = 0; t < tokens; t++)
            {
                var picked = new HashSet<int>();
                while (picked.Count < TopK)
                {
                    double tot = 0; for (int e = 0; e < E; e++) if (!picked.Contains(e)) tot += w[e];
                    double r = rnd.NextDouble() * tot; int pick = E - 1;
                    for (int e = 0; e < E; e++) { if (picked.Contains(e)) continue; r -= w[e]; if (r <= 0) { pick = e; break; } }
                    picked.Add(pick);
                }
                foreach (int e in picked) counts[e]++;
            }
        }
        int rows = counts.Sum();
        var offs = new uint[E + 1]; for (int e = 0; e < E; e++) offs[e + 1] = offs[e] + (uint)counts[e];
        var hist = counts.GroupBy(c => c <= 0 ? "0" : c <= 8 ? "1-8" : c <= 16 ? "9-16" : c <= 32 ? "17-32" : c <= 64 ? "33-64" : ">64").ToDictionary(g => g.Key, g => g.Count());
        Console.WriteLine($"[moetile] rows={rows} experts={E} max={counts.Max()} hist: {string.Join(" ", new[] { "0", "1-8", "9-16", "17-32", "33-64", ">64" }.Select(k => $"{k}:{hist.GetValueOrDefault(k)}"))}");

        VulkanDevice.Buffer Bank(int m, int k, int sb)
        {
            long rowBytes = (long)k / 256 * sb, bytes = E * m * rowBytes;
            var h = new byte[bytes]; rnd.NextBytes(h);
            for (long b = 0; b < bytes; b += sb) { BitConverter.TryWriteBytes(h.AsSpan((int)b, 2), (Half)0.001f); BitConverter.TryWriteBytes(h.AsSpan((int)b + 2, 2), (Half)0.0005f); }
            var buf = device.AllocateDeviceLocal(bytes); device.Upload(h, buf); return buf;
        }
        using var gate = Bank(Interm, Hidden, 144);
        using var up = Bank(Interm, Hidden, 144);
        using var down = Bank(Hidden, Interm, 176);
        using var xq = device.AllocateDeviceLocal(QuantizeQ8_1RowsKernel.PackedBytes(rows, Hidden));
        using var xds = device.AllocateDeviceLocal(QuantizeQ8_1RowsKernel.ScaleBytes(rows, Hidden));
        using var xq2 = device.AllocateDeviceLocal(QuantizeQ8_1RowsKernel.PackedBytes(rows, Interm));
        using var xds2 = device.AllocateDeviceLocal(QuantizeQ8_1RowsKernel.ScaleBytes(rows, Interm));
        { var b = new byte[xq.Size]; rnd.NextBytes(b); device.Upload(b, xq); var b2 = new byte[xq2.Size]; rnd.NextBytes(b2); device.Upload(b2, xq2); }
        { var f = Enumerable.Repeat(0.01f, (int)(xds.Size / 4)).ToArray(); device.Upload(f, xds); var f2 = Enumerable.Repeat(0.01f, (int)(xds2.Size / 4)).ToArray(); device.Upload(f2, xds2); }
        using var yG = device.AllocateDeviceLocal((long)rows * Interm * 4);
        using var yU = device.AllocateDeviceLocal((long)rows * Interm * 4);
        using var yD = device.AllocateDeviceLocal((long)rows * Hidden * 4);

        using var q4 = MoeGroupedMatmulKQuantMmqKernel.Create(device, spv, MoeGroupedKQuant.Q4_K);
        using var q5 = MoeGroupedMatmulKQuantMmqKernel.Create(device, spv, MoeGroupedKQuant.Q5_K);
        bool has16 = q4.EnsureSixteenRow(spv) & q5.EnsureSixteenRow(spv);
        bool gu32 = q4.EnsureGateUp(spv, 32), gu16 = q4.EnsureGateUp(spv, 16);

        var lists = new List<VulkanDevice.Buffer>();
        (VulkanDevice.Buffer Tiles, VulkanDevice.Buffer Args, int Count) List(int tileRows, Func<int, bool> take)
        {
            var data = new List<uint>(offs);
            int count = 0;
            for (int e = 0; e < E; e++)
            {
                if (counts[e] == 0 || !take(counts[e])) continue;
                for (int r = 0; r < counts[e]; r += tileRows) { data.Add((uint)e); data.Add((uint)r); count++; }
            }
            while (data.Count < MoeBuildTileListKernel.OffsetsBufferUints(E, rows)) data.Add(0);
            var tb = device.AllocateDeviceLocal(data.Count * 4L); device.Upload(MemoryMarshal.AsBytes(data.ToArray().AsSpan()).ToArray(), tb);
            var ab = device.AllocateDeviceLocal(6 * 4L);
            device.Upload(MemoryMarshal.AsBytes(new uint[] { (uint)q4.MTiles(Interm), (uint)count, 1, (uint)q5.MTiles(Hidden), (uint)count, 1 }.AsSpan()).ToArray(), ab);
            lists.Add(tb); lists.Add(ab);
            return (tb, ab, count);
        }

        void GateUp(nint c, (VulkanDevice.Buffer T, VulkanDevice.Buffer A, int N) l, int tn)
        {
            if (l.N == 0) return;
            q4.RecordIndirect(c, gate, xq, xds, l.T, yG, l.A, 0, Interm, Hidden, rows, E, tn);
            q4.RecordIndirect(c, up, xq, xds, l.T, yU, l.A, 0, Interm, Hidden, rows, E, tn);
        }
        void GateUpFused(nint c, (VulkanDevice.Buffer T, VulkanDevice.Buffer A, int N) l, int tn)
        {
            if (l.N == 0) return;
            q4.RecordGateUpIndirect(c, gate, up, xq, xds, l.T, yG, yU, l.A, 0, Interm, Hidden, rows, E, tn);
        }
        void Down(nint c, (VulkanDevice.Buffer T, VulkanDevice.Buffer A, int N) l, int tn)
        {
            if (l.N == 0) return;
            q5.RecordIndirect(c, down, xq2, xds2, l.T, yD, l.A, MoeBuildTileListKernel.ArgsStrideBytes, Hidden, Interm, rows, E, tn);
        }

        var l32 = List(32, _ => true); var l64 = List(64, _ => true);
        var arms = new List<(string, Action<nint>)>
        {
            ($"gate+up n32 ({l32.Count} tiles)", c => GateUp(c, l32, 32)),
            ($"gate+up n64 ({l64.Count} tiles)", c => GateUp(c, l64, 64)),
            ($"down n32", c => Down(c, l32, 32)),
            ($"down n64", c => Down(c, l64, 64)),
        };
        if (has16)
        {
            var l16 = List(16, _ => true); var s16 = List(16, c => c <= 16); var s32 = List(32, c => c > 16);
            arms.Add(($"gate+up n16 ({l16.Count} tiles)", c => GateUp(c, l16, 16)));
            arms.Add(($"gate+up split <=16:n16 ({s16.Count}) + n32 ({s32.Count})", c => { GateUp(c, s16, 16); GateUp(c, s32, 32); }));
            if (gu32) arms.Add(($"gate+up FUSED n32", c => GateUpFused(c, l32, 32)));
            if (gu16) arms.Add(($"gate+up FUSED n16", c => GateUpFused(c, l16, 16)));
            if (gu16 && gu32) arms.Add(($"gate+up FUSED split", c => { GateUpFused(c, s16, 16); GateUpFused(c, s32, 32); }));
            arms.Add(($"down n16", c => Down(c, l16, 16)));
            arms.Add(($"down split", c => { Down(c, s16, 16); Down(c, s32, 32); }));
        }
        long gateUpBytes = 2L * E * Interm * (Hidden / 256) * 144, downBytes = (long)E * Hidden * (Interm / 256) * 176;
        Console.WriteLine($"[moetile] weight bytes: gate+up {gateUpBytes / 1048576.0:F0} MiB, down {downBytes / 1048576.0:F0} MiB");
        foreach (var (name, rec) in arms)
        {
            double best = double.MaxValue;
            for (int round = 0; round < 5; round++)
            {
                using var ctx = device.CreateSubmitContext();
                ctx.Begin();
                KernelSupport.HostToComputeBarrier(ctx.CommandBuffer);
                for (int i = 0; i < Reps; i++) { rec(ctx.CommandBuffer); KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer); }
                KernelSupport.ComputeToHostBarrier(ctx.CommandBuffer);
                var t0 = Stopwatch.GetTimestamp();
                ctx.SubmitAndWait();
                double ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds / Reps;
                if (round > 0) best = Math.Min(best, ms);
            }
            long bytes = name.StartsWith("down") ? downBytes : gateUpBytes;
            Console.WriteLine($"[moetile] {name,-46} best {best:F3} ms/layer (x24: {best * 24:F1} ms)  {bytes / best / 1e6:F0} GB/s of weights");
        }
        foreach (var b in lists) b.Dispose();
    }
}
