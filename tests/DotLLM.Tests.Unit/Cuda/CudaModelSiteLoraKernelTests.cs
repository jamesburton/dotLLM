using System.Runtime.InteropServices;
using DotLLM.Core.Lora;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>Deterministic embedding / LM-head adapters of the CUDA model-site LoRA tests (#2332 / #2344); factors are F16-representable so the device (F16 factors) and the CPU reference (<see cref="ModelSiteLora"/>) read the same numbers.</summary>
internal static unsafe class ModelSiteLoraFixture
{
    public static float[] Rnd(Random rng, int n, float amp)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)(Half)(float)((rng.NextDouble() * 2 - 1) * amp);   // exactly F16-representable
        return a;
    }

    /// <summary>An adapter with an embedding site (rank <paramref name="embRank"/>, scale <paramref name="embScale"/>) and / or an LM-head site (rank <paramref name="headRank"/>, scale <paramref name="headScale"/>) and nothing else. Alpha / Rank is a third value so a site that ignores its own rank / scale is visible.</summary>
    public static LoraAdapter Build(string name, int vocab, int hidden, bool embed, bool head, int embRank = 5, int headRank = 3, float embScale = 1.5f, float headScale = 0.75f, int seed = 9, float amp = 0.4f)
    {
        var rng = new Random(seed);
        var targets = new List<string>(); if (embed) targets.Add("embed_tokens"); if (head) targets.Add("lm_head");
        var adapter = new LoraAdapter(name, Math.Max(embRank, headRank), alpha: 3f * Math.Max(embRank, headRank), targets);   // adapter-level scale 3.0: matches neither site
        void Add(string site, int inDim, int outDim, int rank, float scale)
        {
            float[] b = Rnd(rng, rank * inDim, amp), a = Rnd(rng, outDim * rank, amp);
            nint bH = LoraAdapter.AllocAligned(b.Length), aH = LoraAdapter.AllocAligned(a.Length);
            b.CopyTo(new Span<float>((void*)bH, b.Length)); a.CopyTo(new Span<float>((void*)aH, a.Length));
            adapter.AddLayerWeights(LoraAdapter.ModelLayerIndex, site, new LoraLayerWeights(aH, bH, inDim, outDim, SiteRank: rank, SiteScale: scale));
        }
        if (embed) Add("embed_tokens", vocab, hidden, embRank, embScale);
        if (head) Add("lm_head", hidden, vocab, headRank, headScale);
        return adapter;
    }
}

/// <summary>
/// Kernel-level tests of the CUDA embedding / LM-head LoRA (<see cref="CudaModelSiteLora"/>, <c>lora_embed_gather.cu</c>, #2332 / #2344) against the CPU reference
/// <see cref="ModelSiteLora"/>: vocab 300 (not a multiple of any tile, past one 128-wide block), hidden 40, embedding rank 5 and head rank 3 (different from each other and from the
/// adapter's), per-site scales. These need no cuBLAS, so they run under ZLUDA on the dev box as well as on an RTX 3060.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaModelSiteLoraKernelTests
{
    private const int Vocab = 300, Hidden = 40;
    private readonly ITestOutputHelper _out;
    public CudaModelSiteLoraKernelTests(ITestOutputHelper output) => _out = output;

    private static bool IsCudaDriverPresent()
    {
        string lib = RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "nvcuda.dll" : "libcuda.so.1";
        if (!NativeLibrary.TryLoad(lib, out nint h)) return false;
        NativeLibrary.Free(h);
        return CudaDevice.IsAvailable();
    }

    private static string? FindPtxDir()
    {
        foreach (var dir in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            var full = Path.GetFullPath(dir);
            if (Directory.Exists(full) && File.Exists(Path.Combine(full, "lora_embed_gather.ptx"))) return full;
        }
        return null;
    }

    private static nint Up<T>(T[] d) where T : unmanaged
    {
        CudaDriverApi.cuMemAlloc_v2(out nint p, (nuint)Math.Max(4L, (long)d.Length * sizeof(T))).ThrowOnError();
        fixed (T* s = d) CudaDriverApi.cuMemcpyHtoD_v2(p, (nint)s, (nuint)((long)d.Length * sizeof(T))).ThrowOnError();
        return p;
    }

    private static T[] Down<T>(nint p, int n) where T : unmanaged
    {
        var r = new T[n];
        fixed (T* d = r) CudaDriverApi.cuMemcpyDtoH_v2((nint)d, p, (nuint)((long)n * sizeof(T))).ThrowOnError();
        return r;
    }

    private sealed class Rig : IDisposable
    {
        public readonly CudaContext Ctx; public readonly CudaStream Stream; public readonly CudaKernels K; public readonly CudaModelSiteLora Lora;
        public Rig(string ptx) { Ctx = CudaContext.Create(0); Stream = CudaStream.Create(); K = new CudaKernels(ptx); Lora = new CudaModelSiteLora(K); }
        public void Dispose() { Lora.Dispose(); K.Dispose(); Stream.Dispose(); Ctx.Dispose(); }
    }

    private static Rig? NewRig()
    {
        if (!IsCudaDriverPresent()) return null;
        string? ptx = FindPtxDir();
        if (ptx is null) return null;
        var rig = new Rig(ptx);
        if (!rig.K.HasLoraEmbedGather || !rig.K.HasLoraDeltaF16 || !rig.K.HasLoraDeltaF16Act) { rig.Dispose(); return null; }
        return rig;
    }

    // tokens cross a 128 boundary, repeat, and hit the last vocab row
    private static readonly int[] Tokens = [0, 7, 129, 7, 255, 299, 128, 42, 299];

    private static float Worst(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }

    /// <summary>Embedding delta, F32 hidden stream: the device equals the CPU reference (same factors, F32 accumulate), per-site rank 5 / scale 1.5.</summary>
    [SkippableFact]
    public void Embedding_F32Stream_MatchesTheCpuReference()
    {
        using var rig = NewRig(); Skip.If(rig is null, "No CUDA GPU / lora_embed_gather.ptx");
        using var adapter = ModelSiteLoraFixture.Build("e", Vocab, Hidden, embed: true, head: false);
        float[] baseRows = ModelSiteLoraFixture.Rnd(new Random(1), Tokens.Length * Hidden, 0.3f);
        float[] cpu = (float[])baseRows.Clone();
        fixed (float* p = cpu) ModelSiteLora.AddEmbeddingRows(adapter, Tokens, p, Hidden);
        float moved = Worst(cpu, baseRows);
        Assert.True(moved > 0.2f, $"fixture: the delta must be visible ({moved})");

        var w = CudaModelSiteLora.StageSites(adapter)!;
        rig!.Lora.EnsureScratch(adapter, Tokens.Length);
        nint dTok = Up(Tokens), dH = Up(baseRows);
        rig.Lora.ApplyEmbedding(w, dTok, dH, hiddenIsF16: false, Tokens.Length, rig.Stream.Handle);
        rig.Stream.Synchronize();
        float[] gpu = Down<float>(dH, baseRows.Length);
        float err = Worst(cpu, gpu);
        _out.WriteLine($"embedding F32: |gpu-cpu| {err:E3}, delta size {moved:E3}");
        Assert.True(err <= 1e-5f, $"embedding delta differs from the CPU reference by {err}");
        w.Dispose(); CudaDriverApi.cuMemFree_v2(dTok); CudaDriverApi.cuMemFree_v2(dH);
    }

    /// <summary>Embedding delta on an F16 hidden stream (the cached dense forward): within one F16 ulp of the CPU reference rounded to F16.</summary>
    [SkippableFact]
    public void Embedding_F16Stream_MatchesTheCpuReferenceWithinOneUlp()
    {
        using var rig = NewRig(); Skip.If(rig is null, "No CUDA GPU / lora_embed_gather.ptx");
        using var adapter = ModelSiteLoraFixture.Build("e", Vocab, Hidden, embed: true, head: false);
        Half[] baseH = ModelSiteLoraFixture.Rnd(new Random(2), Tokens.Length * Hidden, 0.3f).Select(v => (Half)v).ToArray();
        float[] cpu = baseH.Select(h => (float)h).ToArray();
        fixed (float* p = cpu) ModelSiteLora.AddEmbeddingRows(adapter, Tokens, p, Hidden);

        var w = CudaModelSiteLora.StageSites(adapter)!;
        rig!.Lora.EnsureScratch(adapter, Tokens.Length);
        nint dTok = Up(Tokens), dH = Up(baseH);
        rig.Lora.ApplyEmbedding(w, dTok, dH, hiddenIsF16: true, Tokens.Length, rig.Stream.Handle);
        rig.Stream.Synchronize();
        Half[] gpu = Down<Half>(dH, baseH.Length);
        for (int i = 0; i < gpu.Length; i++)
        {
            float want = (float)(Half)cpu[i], got = (float)gpu[i];
            float ulp = MathF.Max(MathF.Abs(want) * 0.001f, 1e-7f);   // one F16 ulp is at most 2^-10 relative
            Assert.True(MathF.Abs(want - got) <= ulp, $"element {i}: cpu {want} gpu {got}");
        }
        w.Dispose(); CudaDriverApi.cuMemFree_v2(dTok); CudaDriverApi.cuMemFree_v2(dH);
    }

    private static (float[] x, float[] baseLogits) HeadInputs(int rows, bool f16Round)
    {
        float[] x = ModelSiteLoraFixture.Rnd(new Random(3), rows * Hidden, 1f), y = ModelSiteLoraFixture.Rnd(new Random(4), rows * Vocab, 2f);
        return (x, y);
    }

    /// <summary>Head delta (vocab 300, rank 3, scale 0.75), F32 activations and F32 logits, 1 and 6 rows (6 crosses the 4-row tile): equals the CPU reference.</summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(6)]
    public void Head_F32_MatchesTheCpuReference(int rows)
    {
        using var rig = NewRig(); Skip.If(rig is null, "No CUDA GPU / lora_embed_gather.ptx");
        using var adapter = ModelSiteLoraFixture.Build("h", Vocab, Hidden, embed: false, head: true);
        var (x, y0) = HeadInputs(rows, false);
        float[] cpu = (float[])y0.Clone();
        fixed (float* px = x) fixed (float* py = cpu) ModelSiteLora.ApplyHead(adapter, px, py, rows, Hidden, Vocab, null);
        Assert.True(Worst(cpu, y0) > 0.1f, "fixture: the head delta must be visible");

        var w = CudaModelSiteLora.StageSites(adapter)!;
        rig!.Lora.EnsureScratch(adapter, rows);
        nint dx = Up(x), dy = Up(y0);
        rig.Lora.ApplyHead(w, dx, dy, f16: false, rows, rig.Stream.Handle);
        rig.Stream.Synchronize();
        float err = Worst(cpu, Down<float>(dy, y0.Length));
        _out.WriteLine($"head F32 rows {rows}: |gpu-cpu| {err:E3}");
        Assert.True(err <= 2e-5f, $"head delta differs from the CPU reference by {err}");
        w.Dispose(); CudaDriverApi.cuMemFree_v2(dx); CudaDriverApi.cuMemFree_v2(dy);
    }

    /// <summary>Head delta on F16 activations and F16 logits (the cached dense forward): within one F16 ulp of the CPU reference.</summary>
    [SkippableFact]
    public void Head_F16_MatchesTheCpuReferenceWithinOneUlp()
    {
        using var rig = NewRig(); Skip.If(rig is null, "No CUDA GPU / lora_embed_gather.ptx");
        using var adapter = ModelSiteLoraFixture.Build("h", Vocab, Hidden, embed: false, head: true);
        const int rows = 5;
        var (x, y0) = HeadInputs(rows, true);
        Half[] xh = x.Select(v => (Half)v).ToArray(), yh = y0.Select(v => (Half)v).ToArray();
        float[] xf = xh.Select(h => (float)h).ToArray(), cpu = yh.Select(h => (float)h).ToArray();
        fixed (float* px = xf) fixed (float* py = cpu) ModelSiteLora.ApplyHead(adapter, px, py, rows, Hidden, Vocab, null);

        var w = CudaModelSiteLora.StageSites(adapter)!;
        rig!.Lora.EnsureScratch(adapter, rows);
        nint dx = Up(xh), dy = Up(yh);
        rig.Lora.ApplyHead(w, dx, dy, f16: true, rows, rig.Stream.Handle);
        rig.Stream.Synchronize();
        Half[] gpu = Down<Half>(dy, yh.Length);
        for (int i = 0; i < gpu.Length; i++)
        {
            float want = (float)(Half)cpu[i], got = (float)gpu[i];
            Assert.True(MathF.Abs(want - got) <= MathF.Max(MathF.Abs(want) * 0.001f, 1e-6f), $"element {i}: cpu {want} gpu {got}");
        }
        w.Dispose(); CudaDriverApi.cuMemFree_v2(dx); CudaDriverApi.cuMemFree_v2(dy);
    }

    /// <summary>An embedding-only adapter launches no head kernel (and vice versa); a site at scale 0 launches nothing and leaves the buffer bit-identical; an out-of-range token adds nothing.</summary>
    [SkippableFact]
    public void AbsentSites_ZeroScale_AndOutOfRangeTokens_AddNothing()
    {
        using var rig = NewRig(); Skip.If(rig is null, "No CUDA GPU / lora_embed_gather.ptx");
        using var embOnly = ModelSiteLoraFixture.Build("e", Vocab, Hidden, embed: true, head: false);
        using var zero = ModelSiteLoraFixture.Build("z", Vocab, Hidden, embed: true, head: true, embScale: 0f, headScale: 0f);
        var we = CudaModelSiteLora.StageSites(embOnly)!; var wz = CudaModelSiteLora.StageSites(zero)!;
        rig!.Lora.EnsureScratch(zero, 4); rig.Lora.EnsureScratch(embOnly, 4);
        float[] h0 = ModelSiteLoraFixture.Rnd(new Random(5), 4 * Hidden, 1f), y0 = ModelSiteLoraFixture.Rnd(new Random(6), 4 * Vocab, 1f);
        nint dh = Up(h0), dy = Up(y0), dTok = Up(new[] { 1, 2, 3, 4 });
        long before = rig.Lora.Launches;
        rig.Lora.ApplyHead(we, dh, dy, false, 4, rig.Stream.Handle);              // no head site
        rig.Lora.ApplyEmbedding(wz, dTok, dh, false, 4, rig.Stream.Handle);       // scale 0
        rig.Lora.ApplyHead(wz, dh, dy, false, 4, rig.Stream.Handle);              // scale 0
        rig.Stream.Synchronize();
        Assert.Equal(before, rig.Lora.Launches);
        Assert.True(h0.AsSpan().SequenceEqual(Down<float>(dh, h0.Length)) && y0.AsSpan().SequenceEqual(Down<float>(dy, y0.Length)), "no delta may touch the buffers");
        // out-of-range ids (negative, == vocab, huge) add zeros
        nint dBad = Up(new[] { -1, Vocab, int.MaxValue, 5000 });
        rig.Lora.ApplyEmbedding(we, dBad, dh, false, 4, rig.Stream.Handle);
        rig.Stream.Synchronize();
        Assert.True(h0.AsSpan().SequenceEqual(Down<float>(dh, h0.Length)), "an out-of-range token must add nothing");
        foreach (nint p in new[] { dh, dy, dTok, dBad }) CudaDriverApi.cuMemFree_v2(p);
        we.Dispose(); wz.Dispose();
    }

    /// <summary>Every mutant of the applier must move the result away from the CPU reference (the controls that prove the parity tests above can fail).</summary>
    [SkippableTheory]
    [InlineData(CudaModelSiteLora.Mutant.DropEmbedding, true)]
    [InlineData(CudaModelSiteLora.Mutant.EmbeddingWrongToken, true)]
    [InlineData(CudaModelSiteLora.Mutant.EmbeddingRowMajor, true)]
    [InlineData(CudaModelSiteLora.Mutant.ScaleIgnored, true)]
    [InlineData(CudaModelSiteLora.Mutant.ApplyTwice, true)]
    [InlineData(CudaModelSiteLora.Mutant.DropHead, false)]
    [InlineData(CudaModelSiteLora.Mutant.HeadWrongARank, false)]
    [InlineData(CudaModelSiteLora.Mutant.ScaleIgnored, false)]
    [InlineData(CudaModelSiteLora.Mutant.ApplyTwice, false)]
    public void Mutants_AreCaught(CudaModelSiteLora.Mutant mutant, bool embedding)
    {
        using var rig = NewRig(); Skip.If(rig is null, "No CUDA GPU / lora_embed_gather.ptx");
        using var adapter = ModelSiteLoraFixture.Build("m", Vocab, Hidden, embed: true, head: true);
        var w = CudaModelSiteLora.StageSites(adapter)!;
        rig!.Lora.EnsureScratch(adapter, 9);
        rig.Lora.Mutation = mutant;
        float worst;
        if (embedding)
        {
            float[] b = ModelSiteLoraFixture.Rnd(new Random(1), Tokens.Length * Hidden, 0.3f), cpu = (float[])b.Clone();
            fixed (float* p = cpu) ModelSiteLora.AddEmbeddingRows(adapter, Tokens, p, Hidden);
            nint dTok = Up(Tokens), dH = Up(b);
            rig.Lora.ApplyEmbedding(w, dTok, dH, false, Tokens.Length, rig.Stream.Handle);
            rig.Stream.Synchronize();
            worst = Worst(cpu, Down<float>(dH, b.Length));
            CudaDriverApi.cuMemFree_v2(dTok); CudaDriverApi.cuMemFree_v2(dH);
        }
        else
        {
            var (x, y0) = HeadInputs(6, false);
            float[] cpu = (float[])y0.Clone();
            fixed (float* px = x) fixed (float* py = cpu) ModelSiteLora.ApplyHead(adapter, px, py, 6, Hidden, Vocab, null);
            nint dx = Up(x), dy = Up(y0);
            rig.Lora.ApplyHead(w, dx, dy, false, 6, rig.Stream.Handle);
            rig.Stream.Synchronize();
            worst = Worst(cpu, Down<float>(dy, y0.Length));
            CudaDriverApi.cuMemFree_v2(dx); CudaDriverApi.cuMemFree_v2(dy);
        }
        _out.WriteLine($"mutant {mutant} ({(embedding ? "embedding" : "head")}): |gpu-cpu| {worst:E3}");
        Assert.True(worst > 1e-2f, $"mutant {mutant} survived: {worst}");
        w.Dispose();
    }
}
