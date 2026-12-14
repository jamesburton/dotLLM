using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.Qwen4Exp;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Embedding + LM-head LoRA on the CPU Qwen4-Exp host (#2334). The tiny reference checkpoint fixes vocabulary 100 and hidden 64 (not the 301 of the other suites; 100 is still not a SIMD-width
/// multiple of 64). The head input is the head-mixer output; the merged oracle replaces <c>token_embd.weight</c> / <c>output.weight</c> through the GGUF writer's edit hook.
/// </summary>
public sealed unsafe class Qwen4ExpModelSiteLoraTests : ModelSiteLoraHostSuite
{
    private static readonly Qwen4ExpReferenceFixture Fx = Qwen4ExpReferenceFixture.Load("tiny_model.json");
    protected override int V => Fx.Int("vocab");
    protected override int Hidden => 64;
    protected override bool SupportsTied => false;   // the reference checkpoint carries output.weight
    protected override float TableAmp => 0.3f;

    protected override object Build(SiteTables t)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-q4esite-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, Qwen4ExpTinyGguf.Build(Fx, editTensor: (name, values) => name switch
        {
            "token_embd.weight" => t.Emb,
            "output.weight" => t.Head ?? t.Emb,
            _ => values,
        }));
        Owned.Add(new TempFile(path));
        var (m, g, _) = ModelLoader.LoadFromGguf(path);
        Owned.Add(g); Owned.Add(m);
        return m;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (Qwen4ExpTransformerModel)model;
        using var r = ((IModel)m).Forward([1, 20, 7, 99, 4], [0, 1, 2, 3, 4], -1, null, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, r.Shape[0] * r.Shape[1]).ToArray();
    }

    private sealed class TempFile(string path) : IDisposable { public void Dispose() { try { File.Delete(path); } catch (IOException) { } } }
}
