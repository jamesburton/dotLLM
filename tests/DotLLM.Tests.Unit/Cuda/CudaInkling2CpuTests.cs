using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Architectures;
using DotLLM.Models.Architectures.DSpark;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// The parts of the CUDA Inkling 2 port (#2165) that need no GPU: option and environment refusals, the <c>DOTLLM_LORA_TMP</c> default, the by-name refusals of image input and the DSpark drafter, the dispatch refusal of the generic
/// transformer, and the VRAM plan (per-component bytes of the real Inkling-2-Mini geometry, which does not fit a 12 GB card). Runs on every host (no GPU trait).
/// </summary>
public sealed class CudaInkling2CpuTests
{
    private readonly ITestOutputHelper _out;
    public CudaInkling2CpuTests(ITestOutputHelper output) => _out = output;

    // ───────────────────────────── DOTLLM_LORA_TMP ─────────────────────────────

    /// <summary>The default of <c>DOTLLM_LORA_TMP</c> is BF16 (an unset or empty variable); <c>f32</c> opts out; anything else is an error.</summary>
    [Theory]
    [InlineData(null, true)]
    [InlineData("", true)]
    [InlineData("  ", true)]
    [InlineData("bf16", true)]
    [InlineData("BF16", true)]
    [InlineData("f32", false)]
    [InlineData("F32", false)]
    public void LoraTmpEnv_DefaultsToBf16(string? value, bool expectBf16)
        => Assert.Equal(expectBf16, CudaInkling2TransformerModel.ParseLoraTmpEnv(value));

    [Theory]
    [InlineData("f16")]
    [InlineData("fp32")]
    [InlineData("1")]
    public void LoraTmpEnv_RejectsAnythingElse(string value)
        => Assert.Throws<ArgumentException>(() => CudaInkling2TransformerModel.ParseLoraTmpEnv(value));

    // ───────────────────────────── options ─────────────────────────────

    [Fact]
    public void Options_Defaults_AreTheShippedConfiguration()
    {
        var o = CudaInkling2Options.FromValues(null, null, null, null, null);
        Assert.Equal(128, o.MaxChunk);
        Assert.False(o.ConvStateF16);
        Assert.True(o.RoundConvHistory);
        var set = CudaInkling2Options.FromValues("64", "f16", "f16", "bf16", "f16");
        Assert.Equal(64, set.MaxChunk);
        Assert.True(set.ConvStateF16);
    }

    [Theory]
    [InlineData("q8_0", null, null, null, "DOTLLM_INKLING2_KV")]
    [InlineData(null, "bf16", null, null, "DOTLLM_INKLING2_ACT")]
    [InlineData(null, "f32", null, null, "DOTLLM_INKLING2_ACT")]
    [InlineData(null, null, "f32", null, "DOTLLM_INKLING2_LOOP_CONTROLLER")]
    [InlineData(null, null, "q8_0", null, "DOTLLM_INKLING2_LOOP_CONTROLLER")]
    [InlineData(null, null, null, "f32", "DOTLLM_INKLING2_CONV_STATE")]
    public void Options_ArmsOfOtherBackends_AreRefusedByName_NotIgnored(string? kv, string? act, string? loop, string? conv, string name)
    {
        var ex = Assert.Throws<NotSupportedException>(() => CudaInkling2Options.FromValues(null, kv, act, loop, conv));
        Assert.Contains(name, ex.Message);
    }

    [Fact]
    public void Options_BadConvState_IsAnError() => Assert.Throws<ArgumentException>(() => CudaInkling2Options.FromValues(null, null, null, null, "int8"));

    // ───────────────────────────── refusals by name ─────────────────────────────

    [Fact]
    public void Refusals_NameCudaAndTheFollowUpIssue()
    {
        Assert.Contains("CUDA", CudaInkling2TransformerModel.ImageRefusal); Assert.Contains("issues/2176", CudaInkling2TransformerModel.ImageRefusal);
        Assert.Contains("CUDA", CudaInkling2TransformerModel.DrafterRefusal); Assert.Contains("issues/2177", CudaInkling2TransformerModel.DrafterRefusal);
    }

    private sealed class RefusingModel : IModel, IInkling2DrafterRefusal
    {
        public ModelConfig Config => throw new NotSupportedException();
        public long ComputeMemoryBytes => 0;
        public string DrafterRefusalMessage => CudaInkling2TransformerModel.DrafterRefusal;
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId) => throw new NotSupportedException();
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, DotLLM.Core.Attention.IKvCache? kvCache) => throw new NotSupportedException();
        public void Dispose() { }
    }

    private static string TempDirWithDrafter(out string model, out string drafter)
    {
        string dir = Path.Combine(Path.GetTempPath(), $"dotllm-ink2cuda-cpu-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        model = Path.Combine(dir, "model.gguf"); drafter = Path.Combine(dir, "dspark-test.gguf");
        File.WriteAllBytes(model, [0]); File.WriteAllBytes(drafter, [0]);
        return dir;
    }

    /// <summary>An explicit <c>--dspark</c> on a target that cannot host the drafter (the CUDA text model) is a fatal refusal that names CUDA and the follow-up issue: never a silent no-op.</summary>
    [Fact]
    public void DSparkResolver_ExplicitPathOnACudaTarget_IsAFatalNamedRefusal()
    {
        string dir = TempDirWithDrafter(out string model, out string drafter);
        try
        {
            var ex = Assert.Throws<NotSupportedException>(() => Inkling2DSparkResolver.TryAttach(new RefusingModel(), model, drafter));
            Assert.Contains("CUDA", ex.Message); Assert.Contains("2177", ex.Message); Assert.Contains("--dspark", ex.Message);
        }
        finally { Directory.Delete(dir, true); }
    }

    /// <summary>An auto-detected sibling drafter is logged with the same message and ignored (the target keeps decoding without speculation).</summary>
    [Fact]
    public void DSparkResolver_AutoDetectedSiblingOnACudaTarget_IsLoggedAndIgnored()
    {
        string dir = TempDirWithDrafter(out string model, out _);
        var previous = Console.Error;
        var captured = new StringWriter();
        try
        {
            Console.SetError(captured);
            Assert.Null(Inkling2DSparkResolver.TryAttach(new RefusingModel(), model));
        }
        finally { Console.SetError(previous); Directory.Delete(dir, true); }
        string log = captured.ToString();
        Assert.Contains("dspark-test.gguf", log); Assert.Contains("CUDA", log); Assert.Contains("2177", log);
    }

    [Fact]
    public void GenericCudaTransformer_StillRefusesInkling2_PointingAtTheDedicatedHost()
    {
        var config = new Inkling2CudaFixture(Inkling2ExpertFormat.Q8_0);
        using (config)
        {
            using var file = GgufFile.Open(config.WriteCudaGguf());
            var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
            Assert.Equal(DotLLM.Core.Configuration.Architecture.Inkling2, cfg.Architecture);
            var ex = Assert.Throws<NotSupportedException>(() => DotLLM.Cuda.CudaTransformerModel.RejectUnsupportedArchitecture(cfg));
            Assert.Contains("CudaInkling2TransformerModel", ex.Message);
        }
    }

    // ───────────────────────────── VRAM plan ─────────────────────────────

    /// <summary>The plan on the synthetic NVFP4 file, against independent arithmetic from the fixture's geometry.</summary>
    [Fact]
    public void Plan_OnTheSyntheticNvfp4File_MatchesIndependentArithmetic()
    {
        using var fx = new Inkling2CudaFixture(Inkling2ExpertFormat.Nvfp4);
        using var file = GgufFile.Open(fx.WriteCudaGguf());
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var opt = new CudaInkling2Options(MaxChunk: 4);
        var plan = CudaInkling2TransformerModel.PlanComponents(file.TensorsByName, cfg, opt).ToDictionary(p => p.Component, p => p.Bytes);
        // 6 layers x (gate-up bank 4 x 256 rows x 64 + down bank 4 x 64 rows x 128, NVFP4 36 bytes per 64 elements)
        long banks = 6 * (4L * 256 * 64 / 64 * 36 + 4L * 64 * 128 / 64 * 36);
        Assert.Equal(banks, plan["routed-expert banks"]);
        // loop_msg_query [64, 4] + 4 x (down 128 x 8 + gain 8 x 64 + forget 8 x 64) at BF16, on the two core layers
        long ctrl = 2 * (64L * 4 + 4 * (128L * 8 + 8 * 64 + 8 * 64)) * 2;
        Assert.Equal(ctrl, plan["loop controllers (BF16)"]);
        // 6 + 2 slots, each 4 conv states of 3 BF16 rows: two of 128 channels and two of 64
        long conv = 8L * (2 * 128 + 2 * 64) * 3 * 2;
        Assert.Equal(conv, plan["short-conv state"]);
        Assert.True(plan.Values.All(b => b > 0));
    }

    private static GgufTensorDescriptor D(string name, QuantizationType qt, params int[] dims) => new(name, new TensorShape(dims), qt, 0);

    /// <summary>
    /// The REAL Inkling-2-Mini geometry (hidden 2304, 24 layers, 128 experts of width 1152, layers 0-19 NVFP4 banks with per-expert scales, 20-23 Q8_0, vocabulary 201,024 padded) as a virtual tensor table
    /// (validated against <see cref="Inkling2Tensors.FindProblems"/> so it is the contract the loader enforces): the per-component device bytes of the PR, and the fact that it does not fit a 12 GB card.
    /// </summary>
    [Fact]
    public void Plan_OnTheRealInkling2MiniGeometry_ListsTheComponents_AndDoesNotFitA12GbCard()
    {
        const int H = 2304, L = 24, E = 128, Ff = 1152, Vp = 201024, Nh = 24, Nkv = 8, Hd = 128, Rel = 16, K = 4, Rank = 64, Win = 1024, Ext = 1024;
        bool[] local = [true, true, true, true, true, false, true, true, true, true, true, false, true, true, true, true, true, false, true, true, true, true, true, false];
        var w = new GgufWriter();
        const string a = "inkling2_loop";
        w.AddString("general.architecture", a);
        w.AddUInt32($"{a}.block_count", L); w.AddUInt32($"{a}.embedding_length", H);
        w.AddInt32Array($"{a}.attention.head_count", Enumerable.Repeat(Nh, L).ToArray());
        w.AddInt32Array($"{a}.attention.head_count_kv", Enumerable.Repeat(Nkv, L).ToArray());
        w.AddUInt32($"{a}.attention.key_length", Hd); w.AddUInt32($"{a}.attention.value_length", Hd);
        w.AddFloat32($"{a}.attention.layer_norm_rms_epsilon", 1e-6f);
        w.AddUInt32($"{a}.vocab_size", Vp); w.AddUInt32($"{a}.vocab_size_unpadded", 200058);
        w.AddUInt32($"{a}.expert_count", E); w.AddUInt32($"{a}.expert_used_count", 8); w.AddUInt32($"{a}.expert_feed_forward_length", Ff);
        w.AddUInt32($"{a}.attention.sliding_window", Win); w.AddBoolArray($"{a}.attention.sliding_window_pattern", local);
        w.AddUInt32($"{a}.shortconv.l_cache", K); w.AddFloat32($"{a}.expert_weights_scale", 8f);
        w.AddFloat32($"{a}.activation.situ_beta", 4f); w.AddFloat32($"{a}.activation.situ_linear_beta", 25f);
        w.AddUInt32($"{a}.attn_res.block_size", 6); w.AddFloat32($"{a}.final_logit_softcapping", 30f);
        w.AddUInt32($"{a}.attention.relative_length", Rel); w.AddUInt32($"{a}.attention.relative_extent", Ext);
        w.AddFloat32($"{a}.attention.qk_clip", 22.627417f); w.AddFloat32($"{a}.attention.relative_clip", 8f);
        w.AddUInt32($"{a}.attention.log_scale_floor", 8192); w.AddFloat32($"{a}.attention.log_scale_alpha", 0.1f);
        w.AddUInt32($"{a}.context_length", 1048576);
        w.AddUInt32($"{a}.loop.start", 6); w.AddUInt32($"{a}.loop.end", 18); w.AddUInt32($"{a}.loop.count", 3); w.AddUInt32($"{a}.loop.gate_rank", Rank);
        w.AddBool($"{a}.loop.varying", false);
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-ink2cuda-real-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, w.Build());
        try
        {
            using var meta = GgufFile.Open(path);
            var cfg = GgufModelConfigExtractor.Extract(meta.Metadata);
            var t = new Dictionary<string, GgufTensorDescriptor>();
            void Add(string n, QuantizationType qt, params int[] dims) => t[n] = D(n, qt, dims);
            const QuantizationType Q8 = QuantizationType.Q8_0, F32 = QuantizationType.F32, N4 = QuantizationType.NVFP4;
            Add("token_embd.weight", Q8, H, Vp); Add("output.weight", Q8, H, Vp);
            Add("token_embd_norm.weight", F32, H); Add("output_norm.weight", F32, H); Add("output_res_query.weight", F32, H);
            for (int il = 0; il < L; il++)
            {
                string B(string s) => $"blk.{il}.{s}";
                bool loc = local[il];
                Add(B("attn_q.weight"), Q8, H, Nh * Hd); Add(B("attn_k.weight"), Q8, H, Nkv * Hd); Add(B("attn_v.weight"), Q8, H, Nkv * Hd);
                Add(B("attn_output.weight"), Q8, Nh * Hd, H); Add(B("attn_gate.weight"), Q8, H, Nh * Hd);
                Add(B("attn_sink_proj.weight"), Q8, H, Nh); Add(B("attn_rel.weight"), Q8, H, Rel * Nh);
                Add(B("attn_q_clip.weight"), F32, Hd, Nh); Add(B("attn_rel_bias.weight"), F32, Rel, loc ? Win : Ext); Add(B("attn_rel_clip.weight"), F32, Rel, Nh);
                Add(B("attn_k_conv.weight"), F32, K, Nkv * Hd); Add(B("attn_v_conv.weight"), F32, K, Nkv * Hd);
                Add(B("attn_post_conv.weight"), F32, K, H); Add(B("ffn_post_conv.weight"), F32, K, H);
                Add(B("ffn_res_query.weight"), F32, H); Add(B("ffn_norm.weight"), F32, H);
                Add(B("ffn_gate_inp.weight"), F32, H, E); Add(B("exp_probs_b.bias"), F32, E);
                var bank = il < 20 ? N4 : Q8;
                Add(B("ffn_gate_up_exps.weight"), bank, H, 2 * Ff, E); Add(B("ffn_down_exps.weight"), bank, Ff, H, E);
                if (bank == N4) { Add(B("ffn_gate_up_exps.scale"), F32, E); Add(B("ffn_down_exps.scale"), F32, E); }
                if (loc) Add(B("attn_norm.weight"), F32, H);
                else
                {
                    Add(B("attn_q_inp_norm.weight"), F32, H); Add(B("attn_k_inp_norm.weight"), F32, H); Add(B("attn_v_inp_norm.weight"), F32, H);
                    Add(B("attn_k_conv_proj.weight"), Q8, H, K * Nkv); Add(B("attn_v_conv_proj.weight"), Q8, H, K * Nkv);
                }
                if (il > 0) { if (loc) Add(B("attn_res_query.weight"), F32, H); else Add(B("attn_res_query.weight"), F32, H, 3); }
                if (il >= 6 && il < 18)
                {
                    Add(B("loop_msg_query.weight"), F32, H, 4);
                    foreach (string kind in new[] { "q", "k", "v", "ffn" })
                    {
                        Add(B($"loop_{kind}_ctrl_down.weight"), F32, 2 * H, Rank); Add(B($"loop_{kind}_ctrl_gain.weight"), F32, Rank, H); Add(B($"loop_{kind}_ctrl_forget.weight"), F32, Rank, H);
                    }
                }
            }
            var problems = Inkling2Tensors.FindProblems(t, cfg, out _);
            Assert.True(problems.Count == 0, "the virtual table does not match the loader's contract: " + string.Join("; ", problems.Take(5)));

            var plan = CudaInkling2TransformerModel.PlanComponents(t, cfg, new CudaInkling2Options());
            long total = 0;
            foreach (var (name, bytes) in plan) { _out.WriteLine($"{bytes / 1048576.0,10:F1} MiB  {name}"); total += bytes; }
            long experts = plan.Single(p => p.Component == "routed-expert banks").Bytes;
            long resident = total - experts;
            _out.WriteLine($"{total / 1048576.0,10:F1} MiB  TOTAL ({total / 1e9:F2} GB); without the routed experts: {resident / 1048576.0:F1} MiB");
            Assert.InRange(total / 1e9, 17.0, 18.5);                // the 17.6 GB GGUF plus KV, scratch and conv state
            Assert.InRange(experts / 1e9, 15.0, 16.5);              // ~11.5 GB NVFP4 (20 layers) + ~4.3 GB Q8_0 (4 layers)
            Assert.True(total > 12L * 1024 * 1024 * 1024, "the full model must not fit a 12 GiB card (expert offload is issue #2178)");
            Assert.True(resident < 3L * 1024 * 1024 * 1024, "without the routed experts the model is small enough to leave room on a 12 GB card");
            Assert.Equal(113.7, plan.Single(p => p.Component == "loop controllers (BF16)").Bytes * 2 / 1e6, 0);   // BF16 is half of the GGUF's 113.7 MB F32
        }
        finally { File.Delete(path); }
    }
}
