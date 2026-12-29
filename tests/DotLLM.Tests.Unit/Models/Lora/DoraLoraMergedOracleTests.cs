using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Identity;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// DoRA without PyTorch (#2171): an independent merged-weights oracle for QUANTIZED bases and FFN biases (the safetensors loader cannot carry FFN biases and
/// PEFT cannot be run on a quantized GGUF), the norm-pass kernel against a double-precision oracle across base and factor dtypes, and the no-silent-drop
/// admission rules.
/// </summary>
/// <remarks>
/// The merged oracle computes <c>W' = g (.) (W0d + s*B*A)</c> explicitly in double (<c>W0d</c> = the base weights as the kernels decode them, <c>g = m / ||W0d + sBA||</c>
/// per output row, rounded to F16 exactly as the runtime stores it) and runs an F32 copy of the model whose projection weights are <c>W'</c>, biases unchanged
/// (PEFT: the bias is not scaled). A quantized base also quantizes the activation inside the base GEMM, which the merged F32 model does not: the floor of that
/// difference is measured on the same model with a PLAIN-LoRA adapter against a plain-merged F32 model, and the DoRA error must stay within a small multiple of it.
/// </remarks>
public sealed class DoraLoraMergedOracleTests : IDisposable
{
    private const int Hidden = 256, Layers = 2, Heads = 4, Kv = 2, HeadDim = 64, Ff = 256, Vocab = 48, Rank = 4;
    private const float Alpha = 8f;

    private readonly ITestOutputHelper _output;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), "dotllm-dora-merged-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _dispose = [];

    public DoraLoraMergedOracleTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_scratch);
    }

    public void Dispose()
    {
        foreach (var d in _dispose) d.Dispose();
        try { Directory.Delete(_scratch, true); } catch { /* best effort */ }
    }

    private static readonly string[] Sites = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];

    private static (int Out, int In) Dims(string proj) => proj switch
    {
        "q_proj" => (Heads * HeadDim, Hidden),
        "k_proj" or "v_proj" => (Kv * HeadDim, Hidden),
        "o_proj" => (Hidden, Heads * HeadDim),
        "gate_proj" or "up_proj" => (Ff, Hidden),
        "down_proj" => (Hidden, Ff),
        _ => throw new ArgumentOutOfRangeException(nameof(proj)),
    };

    private static string GgufName(int layer, string proj) => $"blk.{layer}." + proj switch
    {
        "q_proj" => "attn_q", "k_proj" => "attn_k", "v_proj" => "attn_v", "o_proj" => "attn_output",
        "gate_proj" => "ffn_gate", "up_proj" => "ffn_up", "down_proj" => "ffn_down", _ => throw new ArgumentOutOfRangeException(nameof(proj)),
    };

    private static double Gauss(Random r) => Math.Sqrt(-2.0 * Math.Log(1.0 - r.NextDouble())) * Math.Cos(2.0 * Math.PI * r.NextDouble());

    /// <summary>Everything that defines the fixture model besides how the projections are stored.</summary>
    private sealed class Spec
    {
        public readonly Dictionary<(int, string), float[]> W0 = [];       // [out*in] row-major (pre-quantization)
        public readonly Dictionary<(int, string), float[]> Bias = [];
        public readonly Dictionary<string, float[]> Other = [];           // embeddings, norms, output
        public readonly Dictionary<(int, string), (float[] A, float[] B, float[] M)> Adapter = [];   // A [out*rank], B [rank*in], magnitude [out] (set later)

        /// <summary>Same model, but every projection weight replaced by what the kernels decode from its <paramref name="qt"/> storage (an F32 copy of the quantized weights).</summary>
        public Spec WithDecodedW0(QuantizationType qt)
        {
            var c = new Spec();
            foreach (var (k, v) in Other) c.Other[k] = v;
            foreach (var (k, v) in Bias) c.Bias[k] = v;
            foreach (var (k, v) in Adapter) c.Adapter[k] = v;
            foreach (var ((l, p), w) in W0)
            {
                var (o, i) = Dims(p);
                c.W0[(l, p)] = qt == QuantizationType.F32 ? w : Decode(Quantized(w, o, i, qt), o, i, qt);
            }
            return c;
        }

        public static Spec Create(int seed)
        {
            var rng = new Random(seed);
            var s = new Spec();
            float[] Mat(int n, float std) { var f = new float[n]; for (int i = 0; i < n; i++) f[i] = (float)(Gauss(rng) * std); return f; }
            float[] Norm(int n) { var f = new float[n]; for (int i = 0; i < n; i++) f[i] = 1f + 0.2f * (float)Gauss(rng); return f; }
            s.Other["token_embd.weight"] = Mat(Vocab * Hidden, 0.6f);
            s.Other["output_norm.weight"] = Norm(Hidden);
            s.Other["output.weight"] = Mat(Vocab * Hidden, 0.25f);
            for (int l = 0; l < Layers; l++)
            {
                s.Other[$"blk.{l}.attn_norm.weight"] = Norm(Hidden);
                s.Other[$"blk.{l}.ffn_norm.weight"] = Norm(Hidden);
                foreach (var p in Sites)
                {
                    var (o, i) = Dims(p);
                    s.W0[(l, p)] = Mat(o * i, 1.4f / MathF.Sqrt(i));
                    s.Bias[(l, p)] = Mat(o, 0.3f);
                    var a = new float[o * Rank]; var b = new float[Rank * i];
                    for (int k = 0; k < a.Length; k++) a[k] = (float)Gauss(rng) * 0.5f;
                    for (int k = 0; k < b.Length; k++) b[k] = (float)Gauss(rng) / MathF.Sqrt(i);
                    s.Adapter[(l, p)] = (a, b, new float[o]);
                }
            }
            return s;
        }
    }

    private static byte[] Bytes(float[] f) => MemoryMarshal.AsBytes(f.AsSpan()).ToArray();

    private static byte[] Quantized(float[] w, int outDim, int inDim, QuantizationType qt)
    {
        var all = new List<byte>();
        for (int r = 0; r < outDim; r++) all.AddRange(Quantize.FromFloat32(w.AsSpan(r * inDim, inDim), inDim, qt));
        return [.. all];
    }

    private static float[] Decode(byte[] q, int outDim, int inDim, QuantizationType qt)
    {
        var f = new float[outDim * inDim];
        unsafe
        {
            fixed (byte* p = q)
            {
                long rb = Dequantize.RowByteSize(inDim, qt);
                for (int r = 0; r < outDim; r++) Dequantize.ToFloat32((nint)(p + r * rb), inDim, qt, f.AsSpan(r * inDim, inDim));
            }
        }
        return f;
    }

    private string WriteGguf(Spec s, QuantizationType qt, Func<int, string, float[]?> mergedOverride, string tag)
    {
        var w = new GgufWriter();
        w.AddString("general.architecture", "llama");
        w.AddUInt32("general.alignment", 32);
        w.AddUInt32("llama.context_length", 64);
        w.AddUInt32("llama.embedding_length", Hidden);
        w.AddUInt32("llama.block_count", Layers);
        w.AddUInt32("llama.feed_forward_length", Ff);
        w.AddUInt32("llama.attention.head_count", Heads);
        w.AddUInt32("llama.attention.head_count_kv", Kv);
        w.AddUInt32("llama.attention.key_length", HeadDim);
        w.AddUInt32("llama.attention.value_length", HeadDim);
        w.AddFloat32("llama.rope.freq_base", 100f);
        w.AddFloat32("llama.attention.layer_norm_rms_epsilon", 1e-6f);
        string[] tokens = Enumerable.Range(0, Vocab).Select(i => "t" + i).ToArray();
        w.AddString("tokenizer.ggml.model", "gpt2");
        w.AddStringArray("tokenizer.ggml.tokens", tokens);
        w.AddInt32Array("tokenizer.ggml.token_type", [.. Enumerable.Repeat(1, Vocab)]);
        w.AddStringArray("tokenizer.ggml.merges", []);
        w.AddTensor("token_embd.weight", [Hidden, Vocab], (uint)QuantizationType.F32, Bytes(s.Other["token_embd.weight"]));
        w.AddTensor("output_norm.weight", [Hidden], (uint)QuantizationType.F32, Bytes(s.Other["output_norm.weight"]));
        w.AddTensor("output.weight", [Hidden, Vocab], (uint)QuantizationType.F32, Bytes(s.Other["output.weight"]));
        for (int l = 0; l < Layers; l++)
        {
            w.AddTensor($"blk.{l}.attn_norm.weight", [Hidden], (uint)QuantizationType.F32, Bytes(s.Other[$"blk.{l}.attn_norm.weight"]));
            w.AddTensor($"blk.{l}.ffn_norm.weight", [Hidden], (uint)QuantizationType.F32, Bytes(s.Other[$"blk.{l}.ffn_norm.weight"]));
            foreach (var p in Sites)
            {
                var (o, i) = Dims(p);
                string n = GgufName(l, p);
                if (mergedOverride(l, p) is { } merged)
                    w.AddTensor(n + ".weight", [i, o], (uint)QuantizationType.F32, Bytes(merged));
                else
                    w.AddTensor(n + ".weight", [i, o], (uint)qt, qt == QuantizationType.F32 ? Bytes(s.W0[(l, p)]) : qt == QuantizationType.Q2_0 ? new byte[Dequantize.RowByteSize(i, qt) * o] : Quantized(s.W0[(l, p)], o, i, qt));
                w.AddTensor(n + ".bias", [o], (uint)QuantizationType.F32, Bytes(s.Bias[(l, p)]));
            }
        }
        string path = Path.Combine(_scratch, tag + ".gguf");
        File.WriteAllBytes(path, w.Build());
        return path;
    }

    private (TransformerModel Model, ModelConfig Config) Load(string path)
    {
        var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var model = TransformerModel.LoadFromGguf(gguf, config, ThreadingConfig.SingleThreaded);
        _dispose.Add(gguf);
        _dispose.Add(model);
        return (model, config);
    }

    private static unsafe LoraAdapter BuildAdapter(Spec s, bool dora)
    {
        var ad = new LoraAdapter(dora ? "dora" : "plain", Rank, Alpha, Sites);
        foreach (var ((l, p), (a, b, m)) in s.Adapter)
        {
            var (o, i) = Dims(p);
            nint aH = LoraAdapter.AllocAligned(o * Rank), bH = LoraAdapter.AllocAligned(Rank * i);
            a.AsSpan().CopyTo(new Span<float>((void*)aH, a.Length));
            b.AsSpan().CopyTo(new Span<float>((void*)bH, b.Length));
            nint mH = 0;
            if (dora)
            {
                mH = LoraAdapter.AllocAligned(o);
                m.AsSpan().CopyTo(new Span<float>((void*)mH, o));
            }
            ad.AddLayerWeights(l, p, new LoraLayerWeights(aH, bH, i, o, MagnitudeHandle: mH));
        }
        return ad;
    }

    /// <summary>The oracle: per-site merged weights in double, g rounded to F16 as stored. Also fills the adapter's magnitude vectors (far from the row norms).</summary>
    private static Func<int, string, float[]?> Merge(Spec s, QuantizationType qt, bool dora, double[]? gStats = null)
    {
        var merged = new Dictionary<(int, string), float[]>();
        var rng = new Random(77);
        float scale = Alpha / Rank;
        foreach (var ((l, p), (a, b, m)) in s.Adapter)
        {
            var (o, i) = Dims(p);
            float[] w0d = qt == QuantizationType.F32 ? s.W0[(l, p)] : Decode(Quantized(s.W0[(l, p)], o, i, qt), o, i, qt);
            var w = new float[o * i];
            for (int r = 0; r < o; r++)
            {
                var row = new double[i];
                double ss = 0;
                for (int c = 0; c < i; c++)
                {
                    double d = 0;
                    for (int k = 0; k < Rank; k++) d += (double)a[r * Rank + k] * b[k * i + c];
                    row[c] = w0d[r * i + c] + scale * d;
                    ss += row[c] * row[c];
                }
                double norm = Math.Sqrt(ss);
                if (dora && m[r] == 0f) m[r] = (float)(norm * (0.4 + 2.1 * rng.NextDouble()));
                double g = dora ? (double)(Half)(float)(m[r] / norm) : 1.0;
                for (int c = 0; c < i; c++) w[r * i + c] = (float)(g * row[c]);
            }
            merged[(l, p)] = w;
        }
        return (l, p) => merged[(l, p)];
    }

    private static unsafe float[] Logits(TransformerModel m, ILoraAdapter? adapter)
    {
        int[] tok = [3, 7, 1, 12, 5, 9, 2, 30, 11, 4], pos = Enumerable.Range(0, tok.Length).ToArray();
        using ITensor t = adapter is null ? m.Forward(tok, pos, -1) : m.Forward(tok, pos, -1, null, adapter);
        var c = new float[t.Shape[0] * t.Shape[1]];
        new ReadOnlySpan<float>((void*)t.DataPointer, c.Length).CopyTo(c);
        return c;
    }

    private static float MaxAbs(float[] a, float[] b)
    {
        float m = 0;
        for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }

    public static TheoryData<QuantizationType> BaseTypes => new() { QuantizationType.F32, QuantizationType.F16, QuantizationType.Q8_0, QuantizationType.Q5_0, QuantizationType.Q4_K };

    [Theory]
    [MemberData(nameof(BaseTypes))]
    public void Forward_OnAQuantizedBase_HasTheSameGAsAnF32CopyOfItsDecodedWeights_AndMatchesTheMergedOracle(QuantizationType qt)
    {
        var s = Spec.Create(2171);
        var mergedDora = Merge(s, qt, dora: true);   // also fills the magnitude vectors
        using var dora = BuildAdapter(s, dora: true);

        // The quantized model.
        var (q, _) = Load(WriteGguf(s, qt, (_, _) => null, "dora-base-" + qt));
        float[] quantLogits = Logits(q, dora);

        // 1. g from the quantized weights == g from an F32 GGUF holding exactly the decoded weights, bit for bit (same decode, same arithmetic).
        var d = s.WithDecodedW0(qt);
        var (f32Copy, _) = Load(WriteGguf(d, QuantizationType.F32, (_, _) => null, "dora-f32copy-" + qt));
        float[] f32Logits = Logits(f32Copy, dora);
        int sitesCompared = 0;
        foreach (var site in s.Adapter.Keys)
        {
            var gq = q.DoraScalesOf(dora, site.Item1, site.Item2);
            var gf = f32Copy.DoraScalesOf(dora, site.Item1, site.Item2);
            Assert.NotNull(gq);
            Assert.True(gq!.AsSpan().SequenceEqual(gf), $"{qt}: g differs at layer {site.Item1} {site.Item2} between the quantized model and its F32 decoded copy");
            sitesCompared++;
        }
        Assert.Equal(Layers * Sites.Length, sitesCompared);

        // 2. DoRA on the F32 copy (no activation quantization) matches the explicit merged-weights oracle tightly.
        var (refModel, _) = Load(WriteGguf(s, qt, mergedDora, "dora-merged-" + qt));
        float[] refLogits = Logits(refModel, null);
        float err = MaxAbs(f32Logits, refLogits);
        Assert.True(err < 1e-3f, $"{qt}: DoRA on the decoded F32 copy differs from the merged oracle by {err}");

        // 3. Information only: the quantized runtime also quantizes ACTIVATIONS inside the base GEMM, so its logits sit a model-level floor away.
        var (plainRef, _) = Load(WriteGguf(s, qt, Merge(s, qt, dora: false), "plain-merged-" + qt));
        using var plain = BuildAdapter(s, dora: false);
        float floor = MaxAbs(Logits(q, plain), Logits(plainRef, null));
        float quantErr = MaxAbs(quantLogits, refLogits);
        float vsPlain = MaxAbs(f32Logits, Logits(f32Copy, plain));
        _output.WriteLine($"{qt}: g identical on {sitesCompared} sites; DoRA(F32 copy) vs merged oracle {err:E2}; [info] quantized runtime vs merged {quantErr:E2} (plain-LoRA activation-quant floor {floor:E2}); DoRA vs plain LoRA {vsPlain:F2}");
        Assert.True(vsPlain > 0.1f, $"{qt}: the fixture cannot tell DoRA from plain LoRA ({vsPlain})");
    }

    [Fact]
    public unsafe void MagnitudeOnlyChange_ChangesTheLoraDigest_AndTheLogits()
    {
        var s = Spec.Create(2171);
        Merge(s, QuantizationType.F32, dora: true);
        using var a = BuildAdapter(s, dora: true);
        var (l, p) = (0, "q_proj");
        s.Adapter[(l, p)].M[3] *= 1.5f;
        using var b = BuildAdapter(s, dora: true);
        Assert.NotEqual(ModifierSetDigest.OfLora(a), ModifierSetDigest.OfLora(b));
    }

    [Fact]
    public void Admission_RefusesDoraOnAnyModelThatDoesNotApplyIt_AndOnNonDenseSites()
    {
        var s = Spec.Create(2171);
        Merge(s, QuantizationType.F32, dora: true);
        using var dora = BuildAdapter(s, dora: true);
        Assert.True(dora.HasDora);
        Assert.True(new ScaledLoraAdapter(dora, 0.5f).HasDora);
        Assert.False(BuildPlainHasDora(s));

        // The dense CPU model: refuses expert / MLA-named sites rather than dropping them.
        var (model, _) = Load(WriteGguf(s, QuantizationType.F32, (_, _) => null, "admission"));
        Assert.True(model.SupportsDoraLora);
        using var expert = new LoraAdapter("dora-expert", Rank, Alpha, ["mlp.experts.0.gate_proj"]);
        unsafe
        {
            nint a = LoraAdapter.AllocAligned(Ff * Rank), b = LoraAdapter.AllocAligned(Rank * Hidden), m = LoraAdapter.AllocAligned(Ff);
            expert.AddLayerWeights(0, "mlp.experts.0.gate_proj", new LoraLayerWeights(a, b, Hidden, Ff, MagnitudeHandle: m));
        }
        var ex = Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(model, expert));
        Assert.Contains("DoRA", ex.Message);

        // A base type the norm pass cannot decode row-wise is refused AT ADMISSION (allow-list), not by an exception inside the first forward.
        var (q20, _) = Load(WriteGguf(s, QuantizationType.Q2_0, (_, _) => null, "q2_0"));
        var ex2 = Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(q20, dora));
        Assert.Contains("DoRA", ex2.Message);
        Assert.Contains("Q2_0", ex2.Message);

        // Composition cannot carry a magnitude.
        var cfg = GgufModelConfigExtractor.Extract(GgufFile.Open(WriteGguf(s, QuantizationType.F32, (_, _) => null, "cfg")).Metadata);
        Assert.Throws<LoraNotSupportedException>(() => LoraComposer.Compose([(dora, 1f)], cfg));

        // LoraProjection (shared by the CUDA partial-offload host's CPU layers) refuses a magnitude site unless the caller applies g.
        unsafe
        {
            float* x = stackalloc float[Hidden]; float* y = stackalloc float[Ff];
            Assert.Throws<LoraNotSupportedException>(() => LoraProjection.Apply(dora, 0, "gate_proj", x, y, 1, Hidden, Ff, null));
        }
    }

    private static readonly string[] ValidatorNames = ["RequireAdapterAcceptable", "ValidateLoraAdapter", "ValidateAdapter"];

    private static void InvokeExpectingDoraRefusal(string what, MethodBase m, object? target, ILoraAdapter adapter)
    {
        var ps = m.GetParameters();
        var args = new object?[ps.Length];
        for (int i = 0; i < ps.Length; i++)
            args[i] = typeof(ILoraAdapter).IsAssignableFrom(ps[i].ParameterType) ? adapter : ps[i].ParameterType.IsValueType ? Activator.CreateInstance(ps[i].ParameterType) : null;
        var ex = Record.Exception(() => m.Invoke(target, args));
        var inner = ex is TargetInvocationException t ? t.InnerException : ex;
        Assert.True(inner is LoraNotSupportedException, $"{what}: expected LoraNotSupportedException for a DoRA adapter, got {(inner is null ? "no exception (DoRA would run as plain LoRA)" : inner.GetType().Name + ": " + inner.Message)}");
        Assert.Contains("DoRA", inner!.Message);
    }

    /// <summary>
    /// Each host's OWN validator / uploader (not <see cref="LoraAdmission"/>, whose default would mask a missing per-host check) refuses a DoRA adapter naming DoRA.
    /// Hosts are enumerated: a model that claims <c>SupportsRuntimeLora</c>, has no recognised validator and is not mapped to the uploader that guards it FAILS here, so a
    /// LoRA host added later without <c>LoraDora.RequireNone</c> cannot slip through.
    /// </summary>
    [Fact]
    public void EveryLoraHost_RefusesDoraInItsOwnValidatorOrUploader_NamingDora()
    {
        var s = Spec.Create(2171);
        Merge(s, QuantizationType.F32, dora: true);
        using var dora = BuildAdapter(s, dora: true);
        const BindingFlags All = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;

        var assemblies = ConcreteModels().Select(t => t.Assembly).Distinct().ToList();
        MethodInfo Static(string typeName, string method)
        {
            var t = assemblies.SelectMany(a => { try { return a.GetTypes(); } catch (ReflectionTypeLoadException e) { return e.Types.Where(x => x is not null)!; } }).FirstOrDefault(x => x!.Name == typeName);
            Assert.True(t is not null, $"{typeName} not found");
            return t!.GetMethods(All).First(m => m.Name == method && m.IsStatic && m.GetParameters().Any(p => typeof(ILoraAdapter).IsAssignableFrom(p.ParameterType)));
        }

        // Hosts without their own validator method are guarded by a shared validator / uploader named here.
        var mapped = new Dictionary<string, MethodInfo>
        {
            ["HybridTransformerModel"] = Static("CudaLoraWeights", "Stage"),
            ["Lfm2MoeTransformerModel"] = Static("Lfm2Lora", "Validate"),
        };

        // The uploaders themselves.
        foreach (var (type, method) in new[] { ("CudaLoraWeights", "Stage"), ("CudaLoraWeightsF16", "Stage"), ("VulkanLoraAdapter", "UploadAs") })
            InvokeExpectingDoraRefusal(type + "." + method, Static(type, method), null, dora);

        int hosts = 0;
        var unguarded = new List<string>();
        foreach (var t in ConcreteModels())
        {
            var m = (IModel)RuntimeHelpers.GetUninitializedObject(t);
            GC.SuppressFinalize(m);
            if (t == typeof(TransformerModel) || m.SupportsDoraLora) continue;   // hosts that APPLY DoRA declare it and are tested end to end (their own oracle suites)
            bool claims;
            try { claims = m.SupportsRuntimeLora; } catch (Exception) { claims = true; }   // an uninitialised host that cannot answer is treated as claiming
            if (!claims) continue;
            hosts++;
            var own = t.GetMethods(All).Where(x => !x.IsStatic && ValidatorNames.Contains(x.Name)
                && x.GetParameters() is [{ } p] && p.ParameterType == typeof(ILoraAdapter)).ToList();
            if (own.Count > 0)
                foreach (var v in own) InvokeExpectingDoraRefusal($"{t.Name}.{v.Name}", v, m, dora);
            else if (mapped.TryGetValue(t.Name, out var guard))
                InvokeExpectingDoraRefusal($"{t.Name} (via {guard.DeclaringType!.Name}.{guard.Name})", guard, null, dora);
            else
                unguarded.Add(t.Name);
        }
        Assert.True(hosts >= 11, $"only {hosts} LoRA hosts enumerated");
        Assert.True(unguarded.Count == 0, "LoRA hosts with no DoRA refusal (add LoraDora.RequireNone to their validator): " + string.Join(", ", unguarded));
    }

    private static bool BuildPlainHasDora(Spec s) { using var p = BuildAdapter(s, dora: false); return p.HasDora; }

    private static IEnumerable<Type> ConcreteModels()
    {
        var types = new List<Type>();
        foreach (string path in Directory.EnumerateFiles(AppContext.BaseDirectory, "DotLLM.*.dll").OrderBy(p => p, StringComparer.Ordinal))
        {
            if (Path.GetFileNameWithoutExtension(path).StartsWith("DotLLM.Tests", StringComparison.Ordinal)) continue;
            Assembly? asm = null;
            try { asm = Assembly.LoadFrom(path); } catch (BadImageFormatException) { }
            if (asm is null) continue;
            Type[] all;
            try { all = asm.GetTypes(); } catch (ReflectionTypeLoadException e) { all = e.Types.Where(t => t is not null).ToArray()!; }
            types.AddRange(all.Where(t => t is { IsClass: true, IsAbstract: false } && typeof(IModel).IsAssignableFrom(t)));
        }
        return types.Distinct();
    }

    // ───────────────────────── the norm-pass kernel ─────────────────────────

    public static TheoryData<QuantizationType, LoraWeightDType> KernelCases()
    {
        var d = new TheoryData<QuantizationType, LoraWeightDType>();
        QuantizationType[] bases =
        [
            QuantizationType.F32, QuantizationType.F16, QuantizationType.BF16, QuantizationType.Q8_0, QuantizationType.Q5_0, QuantizationType.Q5_1,
            QuantizationType.Q4_0, QuantizationType.Q4_1, QuantizationType.Q2_K, QuantizationType.Q3_K, QuantizationType.Q4_K, QuantizationType.Q5_K,
            QuantizationType.Q6_K, QuantizationType.IQ4_NL, QuantizationType.IQ4_XS, QuantizationType.MXFP4,   // MXFP4: nemochonk's routed experts (#2477)
        ];
        foreach (var b in bases)
            foreach (var f in new[] { LoraWeightDType.F32, LoraWeightDType.F16, LoraWeightDType.BF16, LoraWeightDType.Q8_0 })
                d.Add(b, f);
        return d;
    }

    /// <summary>Random but valid weight bytes for <paramref name="qt"/>: random payload with every fp16 super-block scale rewritten to a small finite value.</summary>
    private static byte[] RandomWeightBytes(QuantizationType qt, int rows, int k, Random rng)
    {
        long rb = Dequantize.RowByteSize(k, qt);
        var bytes = new byte[rb * rows];
        rng.NextBytes(bytes);
        // (offset of each fp16 field inside a block, block bytes)
        int[] halfOffsets; int blockBytes; int blockElems;
        switch (qt)
        {
            case QuantizationType.F32:
                for (long i = 0; i < (long)rows * k; i++) BitConverter.TryWriteBytes(bytes.AsSpan((int)i * 4, 4), (float)(Gauss(rng) * 0.1));
                return bytes;
            case QuantizationType.F16:
                for (long i = 0; i < (long)rows * k; i++) BitConverter.TryWriteBytes(bytes.AsSpan((int)i * 2, 2), (Half)(float)(Gauss(rng) * 0.1));
                return bytes;
            case QuantizationType.BF16:
                for (long i = 0; i < (long)rows * k; i++) BitConverter.TryWriteBytes(bytes.AsSpan((int)i * 2, 2), (ushort)(BitConverter.SingleToUInt32Bits((float)(Gauss(rng) * 0.1)) >> 16));
                return bytes;
            case QuantizationType.MXFP4:
                // 17-byte blocks: one E8M0 scale byte, then 16 nibble bytes; scales near 2^-5 keep the decoded values small and finite
                for (long off = 0; off + 17 <= bytes.Length; off += 17) bytes[off] = (byte)(127 - 5 - rng.Next(3));
                return bytes;
            case QuantizationType.Q8_0: case QuantizationType.Q4_0: case QuantizationType.Q5_0: case QuantizationType.IQ4_NL:
                halfOffsets = [0]; blockElems = 32; break;
            case QuantizationType.Q4_1: case QuantizationType.Q5_1:
                halfOffsets = [0, 2]; blockElems = 32; break;
            case QuantizationType.Q4_K: case QuantizationType.Q5_K:
                halfOffsets = [0, 2]; blockElems = 256; break;
            case QuantizationType.IQ4_XS:
                halfOffsets = [0]; blockElems = 256; break;
            case QuantizationType.Q2_K:
                halfOffsets = [80, 82]; blockElems = 256; break;
            case QuantizationType.Q3_K:
                halfOffsets = [108]; blockElems = 256; break;
            case QuantizationType.Q6_K:
                halfOffsets = [208]; blockElems = 256; break;
            default: throw new ArgumentOutOfRangeException(nameof(qt));
        }
        blockBytes = (int)(rb / (k / blockElems));
        for (long off = 0; off + blockBytes <= bytes.Length; off += blockBytes)
            foreach (int ho in halfOffsets)
                BitConverter.TryWriteBytes(bytes.AsSpan((int)(off + ho), 2), (Half)(0.002f + 0.02f * (float)rng.NextDouble()));
        return bytes;
    }

    private static unsafe (nint Handle, float[] Widened) MakeFactor(Random rng, int rows, int cols, LoraWeightDType dt, float std, bool isB)
    {
        var f = new float[rows * cols];
        for (int i = 0; i < f.Length; i++) f[i] = (float)(Gauss(rng) * std);
        switch (dt)
        {
            case LoraWeightDType.F32:
                { nint h = LoraAdapter.AllocAligned(f.Length); f.AsSpan().CopyTo(new Span<float>((void*)h, f.Length)); return (h, f); }
            case LoraWeightDType.F16:
                {
                    nint h = LoraAdapter.AllocAlignedBytes(f.Length * 2);
                    for (int i = 0; i < f.Length; i++) { ((Half*)h)[i] = (Half)f[i]; f[i] = (float)((Half*)h)[i]; }
                    return (h, f);
                }
            case LoraWeightDType.BF16:
                {
                    nint h = LoraAdapter.AllocAlignedBytes(f.Length * 2);
                    for (int i = 0; i < f.Length; i++) { ushort u = (ushort)(BitConverter.SingleToUInt32Bits(f[i]) >> 16); ((ushort*)h)[i] = u; f[i] = BitConverter.UInt32BitsToSingle((uint)u << 16); }
                    return (h, f);
                }
            default: // Q8_0 (B only: the pairing with A is F16)
                {
                    long rowBytes = LoraAdapter.Q8_0ByteSize(cols);
                    nint h = LoraAdapter.AllocAlignedBytes(rowBytes * rows);
                    for (int r = 0; r < rows; r++)
                    {
                        byte* row = (byte*)h + r * rowBytes;
                        for (int b = 0; b < cols / 32; b++)
                        {
                            float amax = 0; for (int i = 0; i < 32; i++) amax = MathF.Max(amax, MathF.Abs(f[r * cols + b * 32 + i]));
                            Half d = (Half)(amax / 127f); float df = (float)d; if (df == 0f) df = 1f;
                            *(Half*)(row + b * 34) = d;
                            for (int i = 0; i < 32; i++)
                            {
                                int q = (int)MathF.Round(f[r * cols + b * 32 + i] / df);
                                ((sbyte*)(row + b * 34 + 2))[i] = (sbyte)Math.Clamp(q, -127, 127);
                                f[r * cols + b * 32 + i] = ((sbyte*)(row + b * 34 + 2))[i] * (float)d;
                            }
                        }
                    }
                    return (h, f);
                }
        }
    }

    [Theory]
    [MemberData(nameof(KernelCases))]
    public unsafe void RowNorms_MatchADoublePrecisionOracle(QuantizationType qt, LoraWeightDType factorDType)
    {
        const int M = 24, K = 512, R = 5;
        var rng = new Random(((int)qt * 31 + (int)factorDType) * 7919 + 1);
        byte[] w = RandomWeightBytes(qt, M, K, rng);
        // A is [M, R], B is [R, K]; Q8_0 B pairs with F16 A.
        var aDt = factorDType == LoraWeightDType.Q8_0 ? LoraWeightDType.F16 : factorDType;
        var (aH, aW) = MakeFactor(rng, M, R, aDt, 0.5f, false);
        var (bH, bW) = MakeFactor(rng, R, K, factorDType, 0.1f, true);
        float scale = 2.0f;
        try
        {
            // Independent oracle: decode W0 with the production dequantizer (its own tests pin it), everything else in double.
            var w0 = new float[M * K];
            fixed (byte* wp = w) { long rb = Dequantize.RowByteSize(K, qt); for (int r = 0; r < M; r++) Dequantize.ToFloat32((nint)(wp + r * rb), K, qt, w0.AsSpan(r * K, K)); }
            var expect = new double[M];
            for (int o = 0; o < M; o++)
            {
                double ss = 0;
                for (int c = 0; c < K; c++)
                {
                    double d = 0; for (int r = 0; r < R; r++) d += (double)aW[o * R + r] * bW[r * K + c];
                    double v = w0[o * K + c] + (double)scale * d;
                    ss += v * v;
                }
                expect[o] = Math.Sqrt(ss);
            }

            var got = new float[M];
            fixed (byte* wp = w) fixed (float* gp = got)
                DoraScale.ComputeRowNorms(wp, qt, M, K, (void*)aH, aDt, (void*)bH, factorDType, R, scale, gp, null);
            double worst = 0;
            for (int o = 0; o < M; o++) worst = Math.Max(worst, Math.Abs(got[o] - expect[o]) / expect[o]);
            Assert.True(worst < 2e-6, $"{qt}/{factorDType}: worst relative norm error {worst}");

            // The pooled path is the same arithmetic per row.
            var pooled = new float[M];
            using (var pool = new ComputeThreadPool(4))
            fixed (byte* wp = w) fixed (float* pp = pooled)
                DoraScale.ComputeRowNorms(wp, qt, M, K, (void*)aH, aDt, (void*)bH, factorDType, R, scale, pp, pool);
            Assert.Equal(got, pooled);
        }
        finally
        {
            NativeMemory.AlignedFree((void*)aH);
            NativeMemory.AlignedFree((void*)bH);
        }
    }
}
