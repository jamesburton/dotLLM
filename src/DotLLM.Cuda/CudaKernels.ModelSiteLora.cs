using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

public sealed unsafe partial class CudaKernels
{
    /// <summary>True when the embedding-LoRA column-gather kernel (<c>lora_embed_gather.ptx</c>, #2332) and the stage-2 apply kernel it feeds are loaded.</summary>
    public bool HasLoraEmbedGather => _loraEmbedGatherFunc != 0 && _loraAApplyF16Func != 0;

    /// <summary>
    /// Stage 1 of the embedding LoRA (#2332): <c>tmp[t, r] = B[r, token_t]</c>, an exact copy of the F16 down factor <paramref name="bF16"/> <c>[rank, vocab]</c> column of each token into the
    /// F32 <paramref name="tmpF32"/> <c>[rows, rank]</c>. Stream-ordered, no allocation, no host sync. <paramref name="mutant"/> is a test seam (1 = token + 1, 2 = row-major read).
    /// </summary>
    public void LaunchLoraEmbedGather(nint tokenIds, nint bF16, nint tmpF32, int vocab, int rank, int rows, nint stream, int mutant = 0)
    {
        if (_loraEmbedGatherFunc == 0)
            throw new NotSupportedException("lora_embed_gather.ptx is missing from the PTX directory (stale build); rebuild native/ptx.");
        nint tArg = tokenIds, bArg = bF16, tmpArg = tmpF32;
        int vArg = vocab, rArg = rank, rowsArg = rows, mArg = mutant;
        void** args = stackalloc void*[] { &tArg, &bArg, &tmpArg, &vArg, &rArg, &rowsArg, &mArg };
        uint gx = (uint)Math.Min(65535, (rank + 127) / 128);
        CudaDriverApi.cuLaunchKernel(_loraEmbedGatherFunc, gx, (uint)rows, 1, 128, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Stage 2 alone of <see cref="LaunchLoraDeltaF16"/> over an F32 stream: <c>y[t, m] += scale * sum_r A[m, r] * tmp[t, r]</c> with F32 <paramref name="tmpF32"/> <c>[rows, rank]</c>
    /// (the embedding LoRA's gathered columns) and F16 <paramref name="aF16"/> <c>[outDim, rank]</c>.
    /// </summary>
    public void LaunchLoraAApplyF16(nint tmpF32, nint aF16, nint y, int rows, int outDim, int rank, float scale, nint stream)
    {
        uint rowTiles = (uint)((rows + LoraRowsPerBlock - 1) / LoraRowsPerBlock);
        nint t2 = tmpF32, aArg = aF16, yArg = y;
        int outArg = outDim, rankArg = rank, rowsArg = rows, bf = 0; float scaleArg = scale;
        void** a2 = stackalloc void*[] { &t2, &aArg, &yArg, &outArg, &rankArg, &rowsArg, &scaleArg, &bf };
        CudaDriverApi.cuLaunchKernel(_loraAApplyF16Func, (uint)((outDim + 127) / 128), rowTiles, 1, 128, 1, 1, 0, stream, (nint)a2, 0).ThrowOnError();
    }

    /// <summary>True when the DoRA per-feature scale kernels (<c>lora_scale_cols_*</c>, #2333) are loaded.</summary>
    public bool HasLoraScaleCols => _loraScaleColsF32Func != 0 && _loraScaleColsF16Func != 0;

    /// <summary>
    /// DoRA at a model-level site (#2333): <c>x[row, c] *= g[c]</c> over <paramref name="rows"/> x <paramref name="cols"/> with the F16 per-feature vector <paramref name="gF16"/>.
    /// Embedding rows pass <c>cols = hidden</c>, head logits <c>cols = vocab</c>. <paramref name="mutant"/> is a test seam (1 = shifted g, 2 = reversed g).
    /// </summary>
    public void LaunchLoraScaleCols(nint x, nint gF16, int rows, int cols, bool xIsF16, nint stream, int mutant = 0)
    {
        nint func = xIsF16 ? _loraScaleColsF16Func : _loraScaleColsF32Func;
        if (func == 0) throw new NotSupportedException("lora_embed_gather.ptx has no lora_scale_cols kernels (stale build); rebuild native/ptx.");
        nint xArg = x, gArg = gF16; int rowsArg = rows, colsArg = cols, mArg = mutant;
        void** args = stackalloc void*[] { &xArg, &gArg, &rowsArg, &colsArg, &mArg };
        long n = (long)rows * cols;
        uint gx = (uint)Math.Min(65535L, (n + 255) / 256);
        CudaDriverApi.cuLaunchKernel(func, gx, 1, 1, 256, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }
}
