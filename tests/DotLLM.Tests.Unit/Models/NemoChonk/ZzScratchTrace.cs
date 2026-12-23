using DotLLM.Core.Configuration;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;
namespace DotLLM.Tests.Unit.Models.NemoChonk;
public sealed class ZzScratchTrace(ITestOutputHelper o)
{
    [Fact]
    public void Dump()
    {
        string dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "nemochonk-tiny");
        using var f = GgufFile.Open(Path.Combine(dir, "nemochonk-tiny.gguf"));
        var tok = GgufBpeTokenizerFactory.Load(f.Metadata);
        int[] ids = tok.Encode("Hello world 1234");
        o.WriteLine("ids " + string.Join(",", ids));
        var cfg = GgufModelConfigExtractor.Extract(f.Metadata);
        using var m = NemoChonkTransformerModel.LoadFromGguf(f, cfg, ThreadingConfig.Auto);
        m.Trace = (name, data, rows, cols) =>
        {
            double s = 0; foreach (var x in data) s += x;
            o.WriteLine($"{name} sum={s:F6} first=[{data[0]:F4},{data[1]:F4},{data[2]:F4}] last=[{data[data.Length - 1]:F4}]");
        };
        using var r = m.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1);
    }
}
