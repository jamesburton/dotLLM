using DotLLM.Models.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>The MTP head is auto-detected in the layouts qwen4exp releases use (#2229).</summary>
public sealed class Qwen4ExpMtpHeadFindTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "dotllm-q4e-mtpfind-" + Guid.NewGuid().ToString("N"));

    public void Dispose() { try { Directory.Delete(_root, recursive: true); } catch (IOException) { } }

    [Fact]
    public void Find_UpstreamHfLayout_MtpSubfolderBesideTheQuantFolder()
    {
        // unsloth/Qwen4-35B-A3B-GGUF: UD-Q4_K_M/<shards> and MTP/mtp-*.gguf under the snapshot root.
        string quant = Path.Combine(_root, "UD-Q4_K_M"), mtp = Path.Combine(_root, "MTP");
        Directory.CreateDirectory(quant); Directory.CreateDirectory(mtp);
        string shard = Path.Combine(quant, "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
        string head = Path.Combine(mtp, "mtp-Qwen4-35B-A3B-Q8_0.gguf");
        File.WriteAllBytes(shard, [0]); File.WriteAllBytes(head, [0, 0]);
        Assert.Equal(head, Qwen4ExpMtpHeadResolver.Find(shard));
        Assert.Equal(head, Qwen4ExpMtpHeadResolver.Find(quant));
    }

    [Fact]
    public void Find_NoHead_ReturnsNull()
    {
        string quant = Path.Combine(_root, "UD-Q4_K_M");
        Directory.CreateDirectory(quant);
        string shard = Path.Combine(quant, "m-00001-of-00002.gguf");
        File.WriteAllBytes(shard, [0]);
        Assert.Null(Qwen4ExpMtpHeadResolver.Find(shard));
    }

    [Fact]
    public void Find_BrokenSymlink_IsSkippedNotThrown()
    {
        string quant = Path.Combine(_root, "UD-Q4_K_M"), mtp = Path.Combine(_root, "MTP");
        Directory.CreateDirectory(quant); Directory.CreateDirectory(mtp);
        string shard = Path.Combine(quant, "m-00001-of-00002.gguf");
        File.WriteAllBytes(shard, [0]);
        string good = Path.Combine(mtp, "mtp-good.gguf"); File.WriteAllBytes(good, [0, 0]);
        try { File.CreateSymbolicLink(Path.Combine(mtp, "mtp-broken.gguf"), Path.Combine(_root, "does-not-exist.gguf")); }
        catch (Exception ex) when (ex is UnauthorizedAccessException or IOException or PlatformNotSupportedException) { return; }   // no symlink privilege here
        Assert.Equal(good, Qwen4ExpMtpHeadResolver.Find(shard));
    }
}
