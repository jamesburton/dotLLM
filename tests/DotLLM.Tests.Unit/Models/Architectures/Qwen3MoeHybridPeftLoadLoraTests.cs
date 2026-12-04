using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Cpu;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// End to end (#2143): an adapter written in Hugging Face PEFT layout (every GDN, attention, shared-expert, router and shared-gate site, HF tensor names under
/// <c>base_model.model.model.language_model.layers.N</c>) is loaded by <see cref="PeftAdapterLoader"/> and run on the CPU qwen35moe model; the logits must equal the run with the same adapter
/// built in memory AND the run with the adapter merged into the weights. The fixture has NKHead = 1, so the value-head permutation is the identity here (the permutation itself is covered
/// with NKHead = 2, NVHead = 6 by <c>PeftGdnSharedLoaderTests</c>); this test covers the name mapping, the admission contract and the application of every newly loadable site.
/// </summary>
public sealed unsafe class Qwen3MoeHybridPeftLoadLoraTests
{
    private static readonly int[] Tok = [3, 1, 4, 2, 6], Pos = [0, 1, 2, 3, 4];

    internal static string HfName(int layer, string proj) => proj switch
    {
        "in_proj_qkv" or "in_proj_z" or "in_proj_a" or "in_proj_b" or "out_proj" => $"linear_attn.{proj}",
        "q_proj" or "k_proj" or "v_proj" or "o_proj" => $"self_attn.{proj}",
        _ => proj,   // mlp.shared_expert.*, mlp.gate, mlp.shared_expert_gate
    };

    private static float[] Run(Fx fx, ILoraAdapter? adapter)
    {
        using var m = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden);
        using ITensor p = m.Forward(Tok, Pos, -1, null, adapter);
        int n = checked(p.Shape[0] * p.Shape[1]);
        var a = new float[n];
        new ReadOnlySpan<float>((void*)p.DataPointer, n).CopyTo(a);
        return a;
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }

    internal static string WritePeft(string dir, LoraAdapter source)
    {
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"),
            JsonSerializer.Serialize(new { r = source.Rank, lora_alpha = source.Alpha, target_modules = new[] { "q_proj" }, task_type = "CAUSAL_LM", use_rslora = false, use_dora = false }));
        var b = new SafetensorsFixtureBuilder();
        foreach (var (layer, proj, _, w) in source.EnumerateWeights()!)
        {
            string stem = $"base_model.model.model.language_model.layers.{layer}.{HfName(layer, proj)}";
            // dotLLM B [rank, in] is PEFT lora_A, dotLLM A [out, rank] is PEFT lora_B.
            b.AddFloat32($"{stem}.lora_A.weight", [source.Rank, w.InputDim], new ReadOnlySpan<float>((void*)w.BHandle, source.Rank * w.InputDim));
            b.AddFloat32($"{stem}.lora_B.weight", [w.OutputDim, source.Rank], new ReadOnlySpan<float>((void*)w.AHandle, w.OutputDim * source.Rank));
        }
        b.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        return dir;
    }

    [Fact]
    public void HfLayoutAdapter_AllNewlyLoadableSites_MatchesInMemoryAdapterAndMergedWeights()
    {
        var sites = Fx.AllSites(withExperts: false).Concat(Fx.RoutingSites()).ToArray();
        using var source = Fx.BuildAdapter("hf-source", sites, rank: 3, alpha: 6f, amplitude: 0.1f);
        string dir = WritePeft(Path.Combine(Path.GetTempPath(), $"dotllm-peft-q35-{Guid.NewGuid():N}"), source);
        try
        {
            using var fxBase = Fx.Build(5);
            using var loaded = PeftAdapterLoader.LoadFromDirectory("hf-loaded", dir, fxBase.Config);
            Assert.Equal(sites.Length, loaded.EnumerateWeights()!.Count());
            Assert.Contains(loaded.EnumerateWeights()!, e => e.Proj == "in_proj_qkv");
            Assert.Contains(loaded.EnumerateWeights()!, e => e.Proj == Qwen3MoeHybridLora.SharedDownProj);
            Assert.Contains(loaded.EnumerateWeights()!, e => e.Proj == Qwen3MoeHybridLora.RouterSite);
            Assert.Contains(loaded.EnumerateWeights()!, e => e.Proj == Qwen3MoeHybridLora.SharedGateVectorSite);

            float[] baseLogits = Run(fxBase, null);
            float[] fromMemory = Run(Fx.Build(5), source);
            float[] fromDisk = Run(Fx.Build(5), loaded);
            using var fxMerged = Fx.Build(5);
            fxMerged.Merge(source);
            float[] merged = Run(fxMerged, null);

            Assert.True(MaxDiff(baseLogits, merged) > 2e-3f, "the adapter must visibly act, else the comparison is vacuous");
            Assert.True(MaxDiff(fromMemory, fromDisk) < 1e-6f, $"disk vs in-memory adapter differ by {MaxDiff(fromMemory, fromDisk):E2}");
            Assert.True(MaxDiff(merged, fromDisk) < 1e-4f, $"disk adapter vs merged weights differ by {MaxDiff(merged, fromDisk):E2}");
        }
        finally { try { Directory.Delete(dir, recursive: true); } catch { } }
    }
}
