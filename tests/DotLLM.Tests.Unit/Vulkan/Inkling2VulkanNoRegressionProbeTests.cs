using System.Runtime.InteropServices;
using System.Security.Cryptography;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// No regression without a DoRA adapter on Vulkan (#2516): the logits of the Vulkan Inkling 2 model with NO adapter and with a PLAIN LoRA adapter (every site, rank 5), on the Q8_0 synthetic fixture and
/// each activation arm, are byte-identical to the build before layer-site DoRA landed (origin/dev 5525258ba). The shaders the change touched (the router, MoE gate-up / down LoRA variants) run with their DoRA
/// path off in these runs. <c>DOTLLM_HASH_PROBE_OUT</c> appends the current hashes to a file (how the baseline was recorded, on that commit).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class Inkling2VulkanNoRegressionProbeTests : IDisposable
{
    private static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11];
    private readonly ITestOutputHelper _output;
    private readonly List<IDisposable> _owned = [];
    public Inkling2VulkanNoRegressionProbeTests(ITestOutputHelper output) => _output = output;
    public void Dispose() { for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); }

    /// <summary>Hashes recorded on the baseline commit (empty: record only).</summary>
    internal static readonly Dictionary<string, string> Baseline = new()
    {
        ["vk-f32-no-adapter"] = "08AA71A9E58976DF67281D8136E544F9B975C5CEB284ADD5FBA1558FBBD41B86",
        ["vk-f32-plain-lora"] = "1F006A83B6926FA5237BD761EE0EB7E583BD29EB70DD5ED46C479BF3DD4CFC3B",
        ["vk-f16-no-adapter"] = "EC2EC4B529EC81D0606A642DC493D8E1A814384145DEB50C0DD794101A624ADA",
        ["vk-f16-plain-lora"] = "FDC4A043E451D1CABEE3A2938033D738364BA544D4583D0B7F98A35BEE26B937",
        ["vk-bf16-no-adapter"] = "FA02A01B2C79C0B239692CA9EBE9594B2EC3295DF2BFB158FCA541463FF14685",
        ["vk-bf16-plain-lora"] = "D01BEDF89AB3650FE03E688F5984433754C7601B5E37EC9CC4CE1DD4999E85F7",
    };

    [SkippableFact]
    public void VulkanNoAdapterAndPlainLora_LogitsAreByteIdentical_ToTheBaseline()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1; set it only while holding the GPU lock");
        var fx = new Inkling2LoraFixture(); _owned.Add(fx);
        var file = GgufFile.Open(fx.WriteGguf(q8: true)); _owned.Add(file);
        var dev = VulkanDevice.Create(); _owned.Add(dev);
        using var plain = Inkling2LoraFixture.BuildAdapter("plain", Inkling2LoraFixture.AllSites(), 5, 7f);
        var lines = new List<string>();
        foreach (var (arm, opt) in new[] { ("f32", new Inkling2VulkanOptions(ActivationF32: true, MaxChunk: 128)), ("f16", new Inkling2VulkanOptions(MaxChunk: 128)), ("bf16", new Inkling2VulkanOptions(ActivationF16: false, MaxChunk: 128)) })
        {
            using var m = VulkanInkling2TransformerModel.BuildFromGguf(dev, file, GgufModelConfigExtractor.Extract(file.Metadata), Inkling2VulkanTests.SpvDir(), opt);
            float[] Run(ILoraAdapter? a)
            {
                m.ResetSequenceState();
                using var r = ((IModel)m).Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null, a);
                return new ReadOnlySpan<float>((void*)r.DataPointer, Prompt.Length * r.Shape[1]).ToArray();
            }
            static string H(float[] x) => Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(x.AsSpan())));
            foreach (var (name, a) in new (string, ILoraAdapter?)[] { ("no-adapter", null), ("plain-lora", plain) })
            {
                string h = H(Run(a)), again = H(Run(a));
                Assert.Equal(h, again);   // the probe itself is deterministic run to run
                lines.Add($"vk-{arm}-{name} {h}");
            }
        }
        string text = string.Join('\n', lines) + "\n";
        _output.WriteLine(text);
        if (Environment.GetEnvironmentVariable("DOTLLM_HASH_PROBE_OUT") is { Length: > 0 } path) File.AppendAllText(path, text);
        if (Baseline.Count > 0)
            foreach (var l in lines) { var kv = l.Split(' '); Assert.Equal(Baseline[kv[0]], kv[1]); }
    }
}
