using DotLLM.Core.Configuration;
using DotLLM.Models.Gguf;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Gguf;

/// <summary>
/// llama.cpp master stores <c>hc_*_down_inject</c> (down | inject), <c>attn_qkv_gate</c> (qkv | gate) and <c>ssm_beta_alpha</c> (beta | alpha) as one
/// tensor each, the first half's rows first (#2229). A file with the merged tensors must expose the SAME bytes under the separate names as a file that
/// stores them separately. One merged tensor is Q8_0 so the row-byte arithmetic is exercised (a Q8_0 row of 64 elements is 68 bytes, not 256).
/// </summary>
public sealed class Qwen4ExpMergedTensorTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-merged-" + Guid.NewGuid().ToString("N"));
    public Qwen4ExpMergedTensorTests() => Directory.CreateDirectory(_dir);
    public void Dispose() { try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } }

    private const int NIn = 64, Hc = 4, DownRows = 6, Inner = 8, QkvRows = 10, TimeStepRank = 3;

    private static byte[] Bytes(int seed, int count)
    {
        var rng = new Random(seed); var b = new byte[count]; rng.NextBytes(b); return b;
    }

    private static void Meta(GgufWriter w)
    {
        w.AddString("general.architecture", "qwen4exp");
        w.AddUInt32("qwen4exp.hyper_connection.count", Hc);
        w.AddUInt32("qwen4exp.ssm.inner_size", Inner);
        w.AddUInt32("qwen4exp.ssm.time_step_rank", TimeStepRank);
    }

    // rows: (name, rows, type, bytes per row)
    private static readonly (string Merged, string A, string B, int RowsA, int RowsB, QuantizationType Qt, int RowBytes)[] Cases =
    [
        ("blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_down.weight", "blk.0.hc_attn_inject.weight", DownRows, Hc, QuantizationType.Q8_0, 68),
        ("blk.0.attn_qkv_gate.weight", "blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", QkvRows, Inner, QuantizationType.F32, NIn * 4),
        ("blk.0.ssm_beta_alpha.weight", "blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight", TimeStepRank, TimeStepRank, QuantizationType.F32, NIn * 4),
    ];

    private string WriteMerged()
    {
        var w = new GgufWriter(); Meta(w);
        int seed = 1;
        foreach (var c in Cases)
            w.AddTensor(c.Merged, [NIn, c.RowsA + c.RowsB], (uint)c.Qt, Bytes(seed++, (c.RowsA + c.RowsB) * c.RowBytes));
        string p = Path.Combine(_dir, "merged.gguf"); File.WriteAllBytes(p, w.Build()); return p;
    }

    private string WriteSeparate()
    {
        var w = new GgufWriter(); Meta(w);
        int seed = 1;
        foreach (var c in Cases)
        {
            var all = Bytes(seed++, (c.RowsA + c.RowsB) * c.RowBytes);
            w.AddTensor(c.A, [NIn, c.RowsA], (uint)c.Qt, all[..(c.RowsA * c.RowBytes)]);
            w.AddTensor(c.B, [NIn, c.RowsB], (uint)c.Qt, all[(c.RowsA * c.RowBytes)..]);
        }
        string p = Path.Combine(_dir, "separate.gguf"); File.WriteAllBytes(p, w.Build()); return p;
    }

    private static unsafe byte[] Read(GgufFile f, string name)
    {
        var d = f.TensorsByName[name];
        long rowBytes = DotLLM.Cpu.Kernels.Dequantize.RowByteSize(d.Shape[0], d.QuantizationType);
        return new ReadOnlySpan<byte>((void*)f.TensorDataPointer(name), (int)(rowBytes * d.Shape[1])).ToArray();
    }

    [Fact]
    public void MergedTensors_ExposeTheSameBytesUnderTheSeparateNames_AsASeparateFile()
    {
        using var merged = GgufFile.Open(WriteMerged());
        using var separate = GgufFile.Open(WriteSeparate());
        foreach (var c in Cases)
            foreach (string name in new[] { c.A, c.B })
            {
                Assert.Equal(separate.TensorsByName[name].Shape.Dimensions, merged.TensorsByName[name].Shape.Dimensions);
                Assert.Equal(separate.TensorsByName[name].QuantizationType, merged.TensorsByName[name].QuantizationType);
                Assert.Equal(Read(separate, name), Read(merged, name));
            }
        // aliases never enter the tensor list: no byte is counted (or uploaded) twice
        Assert.Equal(Cases.Length, merged.Tensors.Count);
        Assert.All(Cases, c => { Assert.DoesNotContain(merged.Tensors, t => t.Name == c.A); Assert.DoesNotContain(merged.Tensors, t => t.Name == c.B); });
    }

    [Fact]
    public void BetaAlphaSplit_IsHalfTheRows_AndEqualsTimeStepRank()
    {
        using var merged = GgufFile.Open(WriteMerged());
        Assert.Equal(TimeStepRank, merged.TensorsByName["blk.0.ssm_beta.weight"].Shape[1]);
        Assert.Equal(TimeStepRank, merged.TensorsByName["blk.0.ssm_alpha.weight"].Shape[1]);
        Assert.Equal(Hc, merged.TensorsByName["blk.0.hc_attn_inject.weight"].Shape[1]);
        Assert.Equal(Inner, merged.TensorsByName["blk.0.attn_gate.weight"].Shape[1]);
    }

    [Fact]
    public void BetaAlpha_WithRowsThatAreNotTwiceTheTimeStepRank_IsNotSplit()
    {
        // 7 rows with ssm.time_step_rank 3: the old rows/2 code would have invented beta 3 / alpha 4 rows; the rank guard refuses the split.
        var w = new GgufWriter(); Meta(w);
        w.AddTensor("blk.0.ssm_beta_alpha.weight", [NIn, 7], (uint)QuantizationType.F32, Bytes(9, 7 * NIn * 4));
        string p = Path.Combine(_dir, "odd.gguf"); File.WriteAllBytes(p, w.Build());
        using var f = GgufFile.Open(p);
        Assert.False(f.TensorsByName.ContainsKey("blk.0.ssm_beta.weight"));
        Assert.False(f.TensorsByName.ContainsKey("blk.0.ssm_alpha.weight"));
    }
}
