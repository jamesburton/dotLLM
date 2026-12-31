using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;

namespace DotLLM.Cuda.Architectures;

public sealed unsafe partial class CudaQwen3MoeHybridTransformerModel
{
    /// <summary>
    /// The adapter the Edge0 host-side legs (router, routed experts) run with, or null (#2260). An Edge0 layer's router and routed experts run on the host (the router reads the BF16 matrix in
    /// place, the experts read the strata pack in place), so their deltas are the CPU model's own kernels at the CPU model's own width (the experts' at the latent width) on the adapter's own
    /// F32 factors: the same code path as the CPU reference, nothing is staged on the device for them. The shared expert and the shared-expert gate are device-resident and take the ordinary
    /// <see cref="ApplyLoraSite"/> hooks. Test mutants wrap the adapter (<see cref="Edge0HostLoraView"/>).
    /// </summary>
    private ILoraAdapter? Edge0HostAdapter()
    {
        if (_moeLora is not { } hook) return null;
        var m = hook.Mutation;
        if (m == CudaMoeLoraHook.Mutant.SkipAll) return null;
        return m is CudaMoeLoraHook.Mutant.SkipRouter or CudaMoeLoraHook.Mutant.Edge0SkipExperts or CudaMoeLoraHook.Mutant.Edge0SwapGateUp or CudaMoeLoraHook.Mutant.Edge0WrongLayer
            ? new Edge0HostLoraView(hook.Source, m)
            : hook.Source;
    }

    /// <summary>Whether a site is one the Edge0 host legs apply on the host (so the device staging skips it): the routed experts (latent width) and the router.</summary>
    private static bool IsEdge0HostSite(string proj) => proj == "mlp.gate" || proj.StartsWith("mlp.experts.", StringComparison.Ordinal);

    /// <summary>A mutated view of an adapter for the Edge0 host legs (test mutants only).</summary>
    private sealed class Edge0HostLoraView(ILoraAdapter inner, CudaMoeLoraHook.Mutant mutant) : ILoraAdapter
    {
        public string Name => inner.Name;
        public bool HasDora => inner.HasDora;
        public int Rank => inner.Rank;
        public float Alpha => inner.Alpha;
        public int RankFor(in LoraLayerWeights w) => inner.RankFor(in w);
        public float ScaleFor(in LoraLayerWeights w) => inner.ScaleFor(in w);
        public IReadOnlyList<string> TargetModules => inner.TargetModules;
        public bool IsCompatible(ModelConfig baseConfig) => inner.IsCompatible(baseConfig);
        public IReadOnlyList<(int Layer, string Proj, LoraRegion Region, LoraLayerWeights Weights)>? EnumerateWeights() => inner.EnumerateWeights();
        public LoraLayerWeights? GetVisionWeights(int index, string site) => inner.GetVisionWeights(index, site);
        public IReadOnlyList<(int Index, string Site, LoraLayerWeights Weights)> EnumerateVisionWeights() => inner.EnumerateVisionWeights();
        public void Dispose() { }

        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any)
        {
            switch (mutant)
            {
                case CudaMoeLoraHook.Mutant.SkipRouter when projName == "mlp.gate":
                case CudaMoeLoraHook.Mutant.Edge0SkipExperts when projName.StartsWith("mlp.experts.", StringComparison.Ordinal):
                    return null;
                case CudaMoeLoraHook.Mutant.Edge0WrongLayer when IsEdge0HostSite(projName):
                    return inner.GetLayerWeights(layerIndex ^ 1, projName, region);
                case CudaMoeLoraHook.Mutant.Edge0SwapGateUp:
                    return inner.GetLayerWeights(layerIndex, projName.EndsWith(".gate_proj", StringComparison.Ordinal) && projName.StartsWith("mlp.experts.", StringComparison.Ordinal)
                        ? projName.Replace(".gate_proj", ".up_proj")
                        : projName.EndsWith(".up_proj", StringComparison.Ordinal) && projName.StartsWith("mlp.experts.", StringComparison.Ordinal) ? projName.Replace(".up_proj", ".gate_proj") : projName, region);
                default:
                    return inner.GetLayerWeights(layerIndex, projName, region);
            }
        }
    }
}
