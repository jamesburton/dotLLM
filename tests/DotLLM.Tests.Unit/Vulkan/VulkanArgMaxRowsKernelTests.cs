using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239 V3b: the device greedy argmax must give exactly <see cref="TensorPrimitives.IndexOfMax{T}(ReadOnlySpan{T})"/> of every row: the first index of
/// the maximum on exact ties (rows quantised to a coarse grid so many entries tie), +0 above -0, the first NaN, index 0 for an all -inf row.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanArgMaxRowsKernelTests
{
    [SkippableTheory]
    [InlineData(248_320, 5, 0f)]
    [InlineData(248_320, 3, 0.5f)]     // coarse grid: dozens of exact ties at the maximum
    [InlineData(3_000, 32, 1.0f)]
    [InlineData(700, 9, 0f)]
    public void EveryRow_EqualsIndexOfMax(int vocab, int rows, float quantStep)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        Skip.IfNot(ArgMaxRowsF32Kernel.IsAvailable(spvDir), "argmax shader not compiled");
        using var device = VulkanDevice.Create();
        using var kernel = ArgMaxRowsF32Kernel.TryCreate(device, spvDir)!;
        int stride = vocab + 17;   // a row stride larger than the row, as in a padded logits buffer
        using var logits = device.AllocateHostReadback((long)rows * stride * sizeof(float));
        using var ids = device.AllocateHostReadback((rows + 3) * sizeof(uint));
        var rng = new Random(2239);
        var host = new float[(long)rows * stride];
        for (int launch = 0; launch < 6; launch++)
        {
            for (int r = 0; r < rows; r++)
            {
                var row = host.AsSpan(r * stride, vocab);
                for (int i = 0; i < vocab; i++)
                {
                    float v = (float)(rng.NextDouble() * 8 - 4);
                    row[i] = quantStep > 0 ? MathF.Round(v / quantStep) * quantStep : v;
                }
                switch ((r + launch) % 6)
                {
                    case 1: row[rng.Next(vocab)] = float.NaN; row[rng.Next(vocab)] = float.NaN; break;   // first NaN wins
                    case 2: row.Fill(-0f); row[vocab - 1] = 0f; row[3] = -0f; break;                     // +0 above -0, even at a higher index
                    case 3: row.Fill(float.NegativeInfinity); break;                                     // all -inf: index 0
                    case 4: { float m = 9f; row[vocab - 2] = m; row[vocab / 3] = m; row[vocab / 2] = m; break; }   // an exact tie at the max
                }
            }
            device.Upload(host, logits);
            using (var ctx = device.CreateSubmitContext())
            {
                ctx.Begin();
                KernelSupport.HostToComputeBarrier(ctx.CommandBuffer);
                kernel.Record(ctx.CommandBuffer, logits, ids, rows, vocab, stride, idOffset: 2);
                KernelSupport.ComputeToHostBarrier(ctx.CommandBuffer);
                ctx.SubmitAndWait();
            }
            var got = new int[rows + 2];
            device.Download(ids, MemoryMarshal.Cast<int, float>(got.AsSpan()));
            for (int r = 0; r < rows; r++)
            {
                int cpu = TensorPrimitives.IndexOfMax((ReadOnlySpan<float>)host.AsSpan(r * stride, vocab));
                Assert.True(cpu == got[r + 2], $"launch {launch} row {r} (case {(r + launch) % 6}): IndexOfMax {cpu}, device {got[r + 2]}");
            }
        }
    }

    /// <summary>
    /// #2239 M2: <c>confOffset</c> makes the shader also write each row's top-1 softmax probability: compared with a double-precision host softmax on random rows
    /// (a vocabulary that is not a multiple of the 512-thread workgroup, one that is smaller than it, a full-size one, a padded row stride), and the argmax ids
    /// must be bit-identical with the confidence output on and off.
    /// </summary>
    [SkippableTheory]
    [InlineData(248_320, 3)]
    [InlineData(1_000, 5)]     // not a multiple of 512
    [InlineData(300, 4)]       // fewer elements than threads
    [InlineData(513, 2)]
    [InlineData(1, 2)]
    public void Confidence_MatchesDoubleSoftmax_AndIdsUnchanged(int vocab, int rows)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        Skip.IfNot(ArgMaxRowsF32Kernel.IsAvailable(spvDir), "argmax shader not compiled");
        using var device = VulkanDevice.Create();
        using var kernel = ArgMaxRowsF32Kernel.TryCreate(device, spvDir)!;
        int stride = vocab + 5;
        using var logits = device.AllocateHostReadback((long)rows * stride * sizeof(float));
        using var ids = device.AllocateHostReadback((16 + rows) * sizeof(uint));
        var rng = new Random(22390 + vocab);
        var host = new float[(long)rows * stride];
        for (int r = 0; r < rows; r++)
        {
            double scale = 0.5 + 3.0 * r;   // peaked (small scale: flat row, ~uniform) through sharply peaked rows
            for (int i = 0; i < vocab; i++) host[r * stride + i] = (float)((rng.NextDouble() * 2 - 1) * scale);
            host[r * stride + rng.Next(vocab)] += 4f;   // a clear top-1 with a probability strictly between 0 and 1
        }
        device.Upload(host, logits);

        int[] Run(int confOffset)
        {
            using var ctx = device.CreateSubmitContext();
            ctx.Begin();
            KernelSupport.HostToComputeBarrier(ctx.CommandBuffer);
            kernel.Record(ctx.CommandBuffer, logits, ids, rows, vocab, stride, idOffset: 0, confOffset: confOffset);
            KernelSupport.ComputeToHostBarrier(ctx.CommandBuffer);
            ctx.SubmitAndWait();
            var got = new int[16 + rows];
            device.Download(ids, MemoryMarshal.Cast<int, float>(got.AsSpan()));
            return got;
        }

        var off = Run(-1);
        var on = Run(16);
        for (int r = 0; r < rows; r++)
        {
            var row = host.AsSpan(r * stride, vocab);
            int cpu = TensorPrimitives.IndexOfMax((ReadOnlySpan<float>)row);
            Assert.Equal(cpu, off[r]);
            Assert.Equal(off[r], on[r]);
            double max = row[cpu], sum = 0;
            foreach (float v in row) sum += Math.Exp(v - max);
            double expected = 1.0 / sum;
            float got = BitConverter.Int32BitsToSingle(on[16 + r]);
            Assert.True(Math.Abs(got - expected) <= 1e-4 * expected + 1e-30, $"vocab {vocab} row {r}: device {got:R}, double softmax {expected:R}");
        }
    }
}
