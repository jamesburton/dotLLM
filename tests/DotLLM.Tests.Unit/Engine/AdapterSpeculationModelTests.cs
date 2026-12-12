using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// Draft-model and prompt-lookup speculation under a LoRA adapter on every CPU model that claims
/// <see cref="DotLLM.Core.Models.IModel.SupportsSpeculativeVerifyWithAdapter"/> (#2143): dense qwen3, the Qwen3.5 dense hybrid, qwen35moe, LFM2-MoE and
/// Qwen4Exp. Engine-level identity (streaming and not) and decoder-level rounds with a drop-the-adapter arm that must diverge. The Vulkan / CUDA classes
/// run the same <see cref="AdapterSpeculationCases"/> checks on their own hosts.
/// </summary>
public sealed class AdapterSpeculationModelTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("dotllm-spec-adapter-models-").FullName;
    private readonly ITestOutputHelper _out;

    public AdapterSpeculationModelTests(ITestOutputHelper output) => _out = output;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ }
    }

    public static IEnumerable<object[]> EngineCases()
    {
        foreach (var c in AdapterSpeculationCases.Cpu)
            foreach (bool lookup in new[] { false, true })
                foreach (bool streaming in new[] { false, true })
                    yield return [c.Name, lookup, streaming];
    }

    public static IEnumerable<object[]> DecoderCases()
    {
        foreach (var c in AdapterSpeculationCases.Cpu)
            foreach (bool lookup in new[] { false, true })
                yield return [c.Name, lookup];
    }

    private static SpecCase Case(string name) => AdapterSpeculationCases.Cpu.Single(c => c.Name == name);

    [Theory]
    [MemberData(nameof(EngineCases))]
    public Task TextGenerator_UnderAdapter_EqualsPlain(string model, bool lookup, bool streaming)
        => AdapterSpeculationCases.TextGenerator_UnderAdapter_EqualsPlain(_dir, Case(model), lookup, streaming, _out);

    [Theory]
    [MemberData(nameof(DecoderCases))]
    public void DecoderRounds_UnderAdapter_MatchPlain_AndDroppingTheAdapterDiverges(string model, bool lookup)
        => AdapterSpeculationCases.DecoderRounds_UnderAdapter_MatchPlain_AndDroppingTheAdapterDiverges(_dir, Case(model), lookup, _out);
}
