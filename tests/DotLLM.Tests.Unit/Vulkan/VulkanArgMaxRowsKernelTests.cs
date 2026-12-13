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
}
