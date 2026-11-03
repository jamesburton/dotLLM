using DotLLM.ChunkReuse.Backends;
using Xunit;

namespace DotLLM.Tests.Unit.ChunkReuse;

/// <summary>
/// Research lab (fork only): the ChunkKvLab store-assembly guard. Moved out of <see cref="StoredAssemblyTests"/> because it
/// references the lab, which never goes upstream.
/// </summary>
public sealed class StoreAssemblyGuardTests
{
    [Fact]
    public void StoreAssemblyCheck_RefusesNonCpuBackend_BeforeLoading()
    {
        // ChunkKvLab store-assembly compares against CPU-only paths (fresh ChunkEncoder encodes, SimpleKvCache); on vulkan it must
        // refuse with a clear message, not fail later with "lab and assembler fingerprints differ".
        var ex = Assert.Throws<NotSupportedException>(() => ChunkKvLab.StoreAssemblyGuard.RequireCpu(ChunkBackendTags.Vulkan));
        Assert.Contains("CPU backend only", ex.Message, StringComparison.Ordinal);
        Assert.Contains("vulkan", ex.Message, StringComparison.Ordinal);
        ChunkKvLab.StoreAssemblyGuard.RequireCpu(ChunkBackendTags.Cpu);
    }
}
