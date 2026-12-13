using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

// #2239 round 2, B1 diagnostic (not for merge): why do per-layer dense Q8_0 tensors stream at 185-194 GB/s where the one-dispatch LM head reaches 222?
// Arms on the 1-row LM head, all through matmul_q8_0_mmvq_rows.comp (the plain MMVQ with an id table) so the chunked arm differs only in dispatch count:
//   1 = one rows dispatch over the identity table (248,320 rows; must equal the default kernel's time),
//   2 = B1Chunks rows dispatches over 12,416-row slices of the identity table, a barrier between each (per-dispatch ramp test).
public sealed unsafe partial class VulkanQwen4ExpTransformerModel
{
    /// <summary>0 = off (default kernel), 1 = rows kernel one dispatch, 2 = rows kernel chunked with barriers.</summary>
    internal static int B1LmHeadArm { get; set; }

    /// <summary>Chunk count of arm 2.</summary>
    internal static int B1Chunks { get; set; } = 20;

    /// <summary>#2239 r2 L1 diagnostic: receives the LM head's input row (head-mixer output, F32 [hidden]) after every 1-row forward.</summary>
    internal static Action<float[]>? L1HeadCapture { get; set; }

    private VulkanDevice.Buffer[]? _b1Ids;
    private VulkanDevice.Buffer? _b1IdsAll;
    private int _b1ChunksBuilt;

    /// <summary>Builds the id tables and the rows kernel OUTSIDE a recording (call before switching an arm on).</summary>
    internal bool B1Prepare()
    {
        var w0 = _core.Q4Weights;
        if (w0.OutputDeviceQuantType != DotLLM.Core.Configuration.QuantizationType.Q8_0 || _spvDir is null || !_core.Q4AttachDraftRows(_spvDir)) return false;
        int m = w0.OutputOutputDim;
        int chunks = Math.Max(1, B1Chunks);
        if (!_core.Q4AttachK1Probe(_spvDir)) return false;
        {
            using var staging = VulkanStagingBuffer.Create(_device, 4L << 20);
            static float[] Ids(int start, int count) { var f = new float[count]; for (int i = 0; i < count; i++) f[i] = BitConverter.Int32BitsToSingle(start + i); return f; }
            _b1IdsAll?.Dispose();
            if (_b1Ids is not null) foreach (var b in _b1Ids) b.Dispose();
            _b1IdsAll = VulkanQwen3MoeHybridWeights.UploadFloatArray(_device, staging, Ids(0, m));
            int per = (m + chunks - 1) / chunks;
            _b1Ids = new VulkanDevice.Buffer[chunks];
            for (int c = 0; c < chunks; c++)
            {
                int s0 = c * per, n = Math.Min(per, m - s0);
                _b1Ids[c] = VulkanQwen3MoeHybridWeights.UploadFloatArray(_device, staging, Ids(s0, Math.Max(n, 1)));
            }
            _b1ChunksBuilt = chunks;
        }
        return true;
    }

    private bool RecordLmHeadProbe(nint cmd, VulkanQwen3MoeHybridWeights w0, VulkanDevice.Buffer input, VulkanDevice.Buffer logits)
    {
        int m = w0.OutputOutputDim, k = w0.OutputInputDim;
        int chunks = Math.Max(1, B1Chunks);
        if (_b1IdsAll is null || _b1ChunksBuilt != chunks) return false;
        if (!_core.Q4QuantiseRow(cmd, input, k)) return false;
        if (B1LmHeadArm == 1)
        {
            _core.Q4RecordMatmulRowsXqReady(cmd, w0.OutputWeight, logits, _b1IdsAll!, m, k, m);
            return true;
        }
        int per2 = (m + chunks - 1) / chunks;
        for (int c = 0; c < chunks; c++)
        {
            int n = Math.Min(per2, m - c * per2);
            if (n <= 0) break;
            if (c > 0) KernelSupport.ComputeToComputeBarrier(cmd);
            // timing only: every chunk writes the front of the logits buffer (compact output); the logits are garbage in this arm
            _core.Q4RecordMatmulRowsXqReady(cmd, w0.OutputWeight, logits, _b1Ids![c], n, k, m);
        }
        return true;
    }
}
