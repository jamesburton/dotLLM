using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Zero-norm rows (#2375): real quantized checkpoints contain rows that are exactly zero (Cascade-3 layer 0 <c>in_proj</c>: 9). The rule is shared (<see cref="DoraGRule"/>):
/// (1) effective row zero and m = 0: g = 1, accepted; (2) m at most 1% of the tensor's median nonzero row norm: g = 1, accepted and reported; (3) larger m: refused by name;
/// (4) a ZERO BASE row with a nonzero B*A row has a nonzero effective norm and takes the ordinary m / n path. Oracle: the same model with <c>g (.) (W0 + s B A)</c> merged (g = 1 on a zero row).
/// Each case is run against the wrong rule it must fail under (<see cref="DoraGRule.ZeroRowMutant"/>) and, for (4), against the delta-less norm.
/// </summary>
public sealed unsafe partial class NemotronHLoraTests
{
    private const int ZeroRow = 3;

    private sealed record ZeroRig(Fx Fx, Fx OFx, LoraAdapter Ad, int Layer, double Median);

    /// <summary>Zeroes <c>in_proj</c> row <see cref="ZeroRow"/> of the first SSM layer in the model and the oracle; <paramref name="zeroDelta"/> also zeroes that row of A (effective row zero) and sets m to <paramref name="mag"/> x median.</summary>
    private static ZeroRig MakeZeroRig(bool zeroDelta, double mag)
    {
        var fx = new Fx(); var ofx = new Fx();
        int l = Group("in_proj").First().Item1;
        var (inDim, outDim) = Dims(l, "in_proj");
        foreach (var f in new[] { fx, ofx }) { float* w = (float*)f.Mats[(l, "in_proj")].Ptr; for (int c = 0; c < inDim; c++) w[ZeroRow * inDim + c] = 0f; }
        var ad = DoraAdapter(fx, "zr", Group("in_proj"), amp: 0.2f);
        var site = ad.GetLayerWeights(l, "in_proj")!.Value;
        int rank = ((ILoraAdapter)ad).RankFor(in site); float s = ((ILoraAdapter)ad).ScaleFor(in site);
        float* A = (float*)site.AHandle, B = (float*)site.BHandle, M = (float*)site.MagnitudeHandle;
        float* W = (float*)fx.Mats[(l, "in_proj")].Ptr;
        double Norm(int r) { double ss = 0; for (int c = 0; c < inDim; c++) { double d = 0; for (int k = 0; k < rank; k++) d += (double)A[r * rank + k] * B[k * inDim + c]; double e = InScale * W[r * inDim + c] + s * d; ss += e * e; } return Math.Sqrt(ss); }
        if (zeroDelta) for (int k = 0; k < rank; k++) A[ZeroRow * rank + k] = 0f;
        var others = Enumerable.Range(0, outDim).Where(r => r != ZeroRow).Select(Norm).OrderBy(x => x).ToArray();
        double median = others[others.Length / 2];
        if (zeroDelta) M[ZeroRow] = (float)(mag * median);
        return new ZeroRig(fx, ofx, ad, l, median);
    }

    private (float EffectErr, float Effect) RunRig(ZeroRig rig)
    {
        var model = Model(rig.Fx); MergeDora(rig.OFx, rig.Ad); var oracle = Model(rig.OFx);
        float[] b = Run(model, null, true), a = Run(model, rig.Ad, true), o = Run(oracle, null, true);
        return (MaxDiff(a, o), MaxDiff(a, b));
    }

    [Theory]
    [InlineData(0.0)]      // case 1: m = 0
    [InlineData(0.005)]    // case 2: m = 0.5 % of the median row norm
    [InlineData(0.009)]    // just under the 1 % threshold
    public void ZeroRow_SmallOrZeroMagnitude_IsAccepted_WithGOne_AndMatchesTheMergedOracle(double frac)
    {
        var rig = MakeZeroRig(zeroDelta: true, mag: frac);
        var (err, effect) = RunRig(rig);
        _output.WriteLine($"zero row, m = {frac:P1} of median {rig.Median:G4}: dora-vs-merged {err:G3}, effect {effect:G4}");
        Assert.True(effect > MinEffect);
        Assert.True(err < DoraTol, $"a zero-norm row must not disturb the other rows or the logits: {err}");
        var model = Model(rig.Fx);
        _ = Run(model, rig.Ad, true);
        Assert.Contains("1 zero-norm rows accepted with g = 1", model.DoraStore.LastZeroRowReport ?? "(no report)");
        Assert.Contains(frac == 0 ? "0 of them carry a nonzero magnitude" : "1 of them carry a nonzero magnitude", model.DoraStore.LastZeroRowReport!);
        // the pre-fix behaviour (any zero-norm row refused) fails this very case
        DoraGRule.Mutant = DoraGRule.ZeroRowMutant.RefuseAllZeroRows;
        try { var m2 = Model(MakeZeroRig(true, frac).Fx); var ad2 = MakeZeroRig(true, frac).Ad; Assert.Throws<LoraNotSupportedException>(() => Run(m2, ad2, true)); }
        finally { DoraGRule.Mutant = DoraGRule.ZeroRowMutant.None; }
    }

    [Theory]
    [InlineData(0.011)]    // just over the 1 % threshold: refused (0.9 % above is accepted, so the threshold itself is pinned)
    [InlineData(0.5)]
    public void ZeroRow_LargeMagnitude_IsRefusedByName_AtAdmission_AndAcceptAnythingWouldNotBe(double frac)
    {
        var rig = MakeZeroRig(zeroDelta: true, mag: frac);
        var model = Model(rig.Fx);
        // admission level (what the server calls before a request): a client error type, naming the tensor and row
        var ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(rig.Ad));
        _output.WriteLine(ex.Message);
        Assert.Contains("in_proj", ex.Message); Assert.Contains($"layer {rig.Layer}", ex.Message); Assert.Contains($"row {ZeroRow}", ex.Message); Assert.Contains("does not belong to this model", ex.Message);
        // no state changed: nothing published, nothing reported, the site still has no g (it would run as plain LoRA if it were ever applied)
        Assert.Null(model.DoraStore.Snapshot(rig.Ad, rig.Layer, "in_proj", InProj));
        Assert.Null(model.DoraStore.LastZeroRowReport);
        Assert.Throws<InvalidOperationException>(() => model.DoraStore.Get(rig.Ad, rig.Layer, "in_proj"));
        DoraGRule.Mutant = DoraGRule.ZeroRowMutant.AcceptAnyMagnitude;   // the too-permissive wrong rule: no refusal, so the assertion above is what catches it
        try { var rig2 = MakeZeroRig(true, frac); var m2 = Model(rig2.Fx); _ = Run(m2, rig2.Ad, true); }   // does not throw
        finally { DoraGRule.Mutant = DoraGRule.ZeroRowMutant.None; }
    }

    [Fact]
    public void ZeroBaseRow_WithANonzeroDelta_UsesTheOrdinaryNorm_AndTheDeltaLessNormIsCaught()
    {
        var rig = MakeZeroRig(zeroDelta: false, mag: 0);   // base row zero, B*A row nonzero: ||s B A|| > 0, m = k x that norm
        var (err, effect) = RunRig(rig);
        _output.WriteLine($"zero base row + delta: dora-vs-merged {err:G3}, effect {effect:G4}");
        Assert.True(effect > MinEffect); Assert.True(err < DoraTol, $"m must be applied as m / ||s B A|| on that row: {err}");
        // the norm WITHOUT the delta is 0 for this row with a big m: refused, so this path is not a special case that could be skipped
        var rig2 = MakeZeroRig(false, 0); var model = Model(rig2.Fx);
        model.DoraStore.Mutant = DoraScaleCache.DoraMutant.DeltaOnlyNorm;
        Assert.Throws<LoraNotSupportedException>(() => Run(model, rig2.Ad, true));
    }

    [Theory]
    [InlineData(1.0f)]
    [InlineData(0.3f)]
    [InlineData(2.5f)]
    public void Epilogue_OnAZeroRow_KeepsTheBiasUnscaled_ForAnyG(float g)
    {
        // a zero row's pre-bias output is 0, so y == b; y' = g*y + (1-g)*b must be b whatever g is
        float[] b = [0.7f, -1.3f, 2.0f, 0.25f]; float[] y = (float[])b.Clone();
        var gh = (Half*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc(4 * 2, 64);
        try { for (int i = 0; i < 4; i++) gh[i] = (Half)g; fixed (float* yp = y) DoraScaleCache.Epilogue((nint)gh, b, yp, 1, 4); }
        finally { System.Runtime.InteropServices.NativeMemory.AlignedFree(gh); }
        for (int i = 0; i < 4; i++) Assert.Equal(b[i], y[i], 5);
    }
}
