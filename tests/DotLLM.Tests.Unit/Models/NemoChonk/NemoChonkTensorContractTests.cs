using DotLLM.Core.Configuration;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using Xunit;
using Xunit.Abstractions;
using F = DotLLM.Tests.Unit.Models.NemoChonk.NemoChonkLoraFixture;

namespace DotLLM.Tests.Unit.Models.NemoChonk;

/// <summary>
/// The shared nemochonk consumed-tensor contract (#2476; D1 / D2 of the #2464 review) through the production CPU loader, on the hermetic six-layer fixture
/// (layers 0, 3 SSM + dense FFN; 1, 4 attention + MoE; 2, 5 SSM + MoE). One test per refusal class - each names the tensor and the reason - and one per
/// accepted class (nextn block, k_scale / v_scale allow-list), so that neither a missing check nor an over-eager one survives. The mutants each test kills
/// are listed in the PR. The Vulkan loader calls the same <see cref="NemoChonkTensorContract.Enforce"/> before any upload; its test is
/// <c>NemoChonkVulkanTests.MisShapedOrUnconsumedTensor_IsRefusedBeforeUpload</c> (needs a device).
/// </summary>
public sealed class NemoChonkTensorContractTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-nemochonk-contract-" + Guid.NewGuid().ToString("N"));

    public NemoChonkTensorContractTests(ITestOutputHelper output)
    {
        _out = output;
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private static (int[] Dims, QuantizationType Type)? T(QuantizationType qt, params int[] dims) => (dims, qt);
    private static (int[] Dims, QuantizationType Type)? T(params int[] dims) => (dims, QuantizationType.F32);

    /// <summary>Writes the fixture with the edits and runs the production CPU loader over it.</summary>
    private void Load(Dictionary<string, (int[] Dims, QuantizationType Type)?>? edits = null, int nextn = 0)
    {
        string path = Path.Combine(_dir, Guid.NewGuid().ToString("N") + ".gguf");
        F.WriteGguf(path, edits: edits, nextn: nextn);
        using var file = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        Assert.Equal(F.Layers, cfg.NemoChonk!.TrunkLayers);
        Assert.Equal(nextn, cfg.NemoChonk.NextnLayers);
        using var model = NemoChonkTransformerModel.LoadFromGguf(file, cfg, ThreadingConfig.SingleThreaded);
    }

    private string Refused(string name, (int[] Dims, QuantizationType Type)? edit, int nextn = 0)
    {
        var ex = Assert.Throws<InvalidDataException>(() => Load(new() { [name] = edit }, nextn));
        _out.WriteLine(ex.Message);
        Assert.Contains("does not match the model contract", ex.Message, StringComparison.Ordinal);
        Assert.Contains(name, ex.Message, StringComparison.Ordinal);
        return ex.Message;
    }

    [Fact]
    public void UneditedFixture_Loads_AndTheContractListsEveryTensorOnce()
    {
        Load();
        string path = Path.Combine(_dir, "clean.gguf");
        F.WriteGguf(path);
        var (meta, tensors) = GgufHeaderOnly.Read(path);
        var cfg = GgufModelConfigExtractor.Extract(meta);
        Assert.Empty(NemoChonkTensorContract.Problems(tensors, cfg));
        // The fixture holds exactly the consumed set: the contract's list and the file's table are the same names.
        var expected = NemoChonkTensorContract.Expected(cfg).Select(s => s.Name).ToArray();
        Assert.Equal(expected.Length, expected.Distinct().Count());
        Assert.Equal(tensors.Select(t => t.Name).Order(StringComparer.Ordinal), expected.Order(StringComparer.Ordinal));
    }

    // ── D1: shape, type and presence of a consumed tensor ──

    /// <summary>The review's D1 case: <c>attn_k</c> of an attention layer written <c>[H, hd + 32]</c>. Kernels run with the configuration's <c>hd</c>.</summary>
    [Fact]
    public void MisShapedConsumedTensor_IsRefused_NamingTheShapes()
    {
        string msg = Refused("blk.1.attn_k.weight", T(F.Hidden, F.HeadDim + 32));
        Assert.Contains($"has shape [{F.Hidden},{F.HeadDim + 32}], expected [{F.Hidden},{F.HeadDim}]", msg, StringComparison.Ordinal);
    }

    /// <summary>A norm vector shorter than the hidden width (same rank, one dim off).</summary>
    [Fact]
    public void ShortNormVector_IsRefused()
        => Assert.Contains($"has shape [{F.Hidden - 8}], expected [{F.Hidden}]", Refused("blk.0.attn_norm.weight", T(F.Hidden - 8)), StringComparison.Ordinal);

    [Fact]
    public void F32OnlyTensorStoredF16_IsRefused()
        => Assert.Contains("is F16; nemochonk keeps it F32", Refused("blk.2.hc_attn_mix.weight", T(QuantizationType.F16, 3, 3)), StringComparison.Ordinal);

    [Fact]
    public void MissingConsumedTensor_IsRefused()
        => Assert.Contains("missing blk.4.indexer.proj.weight", Refused("blk.4.indexer.proj.weight", null), StringComparison.Ordinal);

    // ── D2: tensors that are present but not consumed ──

    /// <summary>A bias inside a trunk block: the forward would silently run without it.</summary>
    [Theory]
    [InlineData("blk.0.attn_q.bias")]
    [InlineData("blk.1.ffn_gate_inp.bias")]
    [InlineData("blk.1.attn_k.q_scale")]    // near the allow-list, not on it
    public void UnconsumedTrunkTensor_IsRefused(string name)
        => Assert.Contains($"unexpected tensor {name}: the nemochonk forward does not consume it", Refused(name, T(F.Hidden)), StringComparison.Ordinal);

    /// <summary>A tensor that belongs to the other layer kind: a misread per-layer array shows up exactly here.</summary>
    [Theory]
    [InlineData("blk.0.indexer.proj.weight", "an indexer (attention-layer) tensor on layer 0, which the configuration declares an SSM layer")]
    [InlineData("blk.1.ssm_a.weight", "an SSM-layer tensor on layer 1, which the configuration declares an attention layer")]
    [InlineData("blk.4.attn_gate.weight", "an SSM-layer tensor on layer 4, which the configuration declares an attention layer")]
    [InlineData("blk.0.ffn_up_exps.weight", "a MoE tensor on layer 0, which the configuration declares dense-FFN")]
    [InlineData("blk.3.ffn_gate_inp.weight", "a MoE tensor on layer 3, which the configuration declares dense-FFN")]
    [InlineData("blk.2.ffn_up.weight", "a dense-FFN tensor on layer 2, which the configuration declares MoE")]
    public void WrongLayerKindTensor_IsRefused_WithTheKind(string name, string reason)
        => Assert.Contains($"unexpected tensor {name}: {reason}", Refused(name, T(F.Hidden, 4)), StringComparison.Ordinal);

    [Theory]
    [InlineData("rope_freqs.weight")]
    [InlineData("output.bias")]
    [InlineData("token_embd_norm.weight")]
    public void ExtraTopLevelTensor_IsRefused(string name)
        => Assert.Contains($"unexpected tensor {name}: not a nemochonk top-level tensor", Refused(name, T(F.Hidden)), StringComparison.Ordinal);

    /// <summary>A block index the metadata does not declare (here the would-be nextn block, with no nextn declared).</summary>
    [Fact]
    public void BlockPastBlockCount_IsRefused()
        => Assert.Contains($"past block_count {F.Layers}", Refused($"blk.{F.Layers}.attn_norm.weight", T(F.Hidden)), StringComparison.Ordinal);

    // ── accepted without being consumed ──

    /// <summary>
    /// With one nextn block declared, its tensors (any name: the block is not loaded, MTP is phase 3) are accepted; the same tensors one block further
    /// are still refused, so the acceptance is the declared range and not "any high block".
    /// </summary>
    [Fact]
    public void NextnBlockTensors_AreAccepted_WhenDeclared_AndOnlyThen()
    {
        var nextnBlock = new Dictionary<string, (int[] Dims, QuantizationType Type)?>
        {
            [$"blk.{F.Layers}.attn_norm.weight"] = T(F.Hidden),
            [$"blk.{F.Layers}.nextn.eh_proj.weight"] = T(2 * F.Hidden, F.Hidden),
            [$"blk.{F.Layers}.nextn.shared_head_norm.weight"] = T(F.Hidden),
            [$"blk.{F.Layers}.indexer.proj.weight"] = T(F.Hidden, F.IdxHeads),
        };
        Load(nextnBlock, nextn: 1);
        Assert.Contains($"past block_count {F.Layers}", Assert.Throws<InvalidDataException>(() => Load(nextnBlock, nextn: 0)).Message, StringComparison.Ordinal);
        Assert.Contains($"past block_count {F.Layers + 1}", Refused($"blk.{F.Layers + 1}.nextn.enorm.weight", T(F.Hidden), nextn: 1), StringComparison.Ordinal);
    }

    /// <summary>llama.cpp creates <c>k_scale</c> / <c>v_scale</c> optionally (FP8 KV cache); dotLLM does not use them and must still load the file.</summary>
    [Fact]
    public void KvScaleTensors_AreOnTheAllowList()
    {
        Assert.Equal(new[] { "attn_k.k_scale", "attn_v.v_scale" }, NemoChonkTensorContract.AllowedUnconsumedSuffixes);
        Load(new() { ["blk.1.attn_k.k_scale"] = T(1), ["blk.1.attn_v.v_scale"] = T(1), ["blk.4.attn_k.k_scale"] = T(1) });
    }

    // ── the real files: header only, no weights ──

    public static TheoryData<string, string, string[]> RealFiles => new()
    {
        { "grokked-it", "Mistral-5-Nano-95B-A7B-Preview-GGUF", ["Mistral-5-Nano-95B-A7B-MXFP4-Q8_0.gguf"] },
        { "unsloth", "NemoChonk-Nano-95B-A7B-Preview-GGUF",
          ["UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf", "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf"] },
    };

    /// <summary>
    /// The contract must not refuse a file llama.cpp loads: the tensor tables of both released files (grokked-it with an in-file nextn block, unsloth split
    /// with <c>block_count = 40</c>) match it. Reads GGUF headers only. Control: the same table with one added bias is refused, so an empty result here is
    /// not a blind check. Skips when the file is not cached.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(RealFiles))]
    public void RealFileHeaders_MatchTheContract(string org, string repo, string[] shards)
    {
        var tensors = new List<GgufTensorDescriptor>();
        GgufMetadata? meta = null;
        foreach (string shard in shards)
        {
            string? path = FindCached(org, repo, shard);
            Skip.If(path is null, $"{org}/{repo}/{shard} is not cached (HF hub cache or ~/.dotllm/models).");
            var (m, t) = GgufHeaderOnly.Read(path!);
            meta ??= m;   // the model keys live in the first shard
            tensors.AddRange(t);
        }
        var cfg = GgufModelConfigExtractor.Extract(meta!);
        var problems = NemoChonkTensorContract.Problems(tensors, cfg);
        var nc = cfg.NemoChonk!;
        int nextnTensors = tensors.Count(t => t.Name.StartsWith($"blk.{nc.TrunkLayers}.", StringComparison.Ordinal));
        _out.WriteLine($"{org}/{repo}: {tensors.Count} tensors, {NemoChonkTensorContract.Expected(cfg).Count} consumed, trunk {nc.TrunkLayers} + nextn {nc.NextnLayers} "
                       + $"({nextnTensors} nextn-block tensors), {problems.Count} problems");
        Assert.True(problems.Count == 0, string.Join("\n", problems));
        Assert.Equal(tensors.Count, NemoChonkTensorContract.Expected(cfg).Count + nextnTensors);   // nothing on the allow-list in either file

        tensors.Add(new GgufTensorDescriptor("blk.3.attn_q.bias", new TensorShape(cfg.HiddenSize), QuantizationType.F32, 0));
        Assert.Contains(NemoChonkTensorContract.Problems(tensors, cfg), p => p.StartsWith("unexpected tensor blk.3.attn_q.bias", StringComparison.Ordinal));
    }

    /// <summary>Header-only lookup: <c>~/.dotllm/models</c> then the HF hub cache snapshots (opened as a file; no directory symlink is followed by name).</summary>
    private static string? FindCached(string org, string repo, string relative)
    {
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        var candidates = new List<string> { Path.Combine(home, ".dotllm", "models", org, repo, relative), Path.Combine(home, ".dotllm", "models", org, repo, Path.GetFileName(relative)) };
        string hub = Environment.GetEnvironmentVariable("HF_HUB_CACHE")
                     ?? (Environment.GetEnvironmentVariable("HF_HOME") is { Length: > 0 } hf ? Path.Combine(hf, "hub") : Path.Combine(home, ".cache", "huggingface", "hub"));
        string snapshots = Path.Combine(hub, $"models--{org}--{repo}", "snapshots");
        if (Directory.Exists(snapshots))
            foreach (string snap in Directory.GetDirectories(snapshots))
                candidates.Add(Path.Combine(snap, relative));
        foreach (string c in candidates)
        {
            try { using var fs = File.OpenRead(c); if (fs.Length > 0) return c; }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
        return null;
    }
}
