using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Builds mutated copies of the Neutrino-2 Vulkan shaders (#2509) so a test can prove it fails against a deliberately wrong kernel. The tracked <c>.spv</c> and <c>.glsl</c> are never edited:
/// the shader sources are copied to a temp directory, one text edit is applied (it must match exactly once), the affected wrappers are compiled with <c>glslc</c> (same flags as the build) and the
/// result is laid over a copy of the shipped <c>spv</c> directory, which a model or kernel can then be pointed at. Results are cached by content hash; the tests skip when <c>glslc</c> is absent.
/// </summary>
internal static class Neutrino2ShaderMutants
{
    private static readonly object Gate = new();

    /// <summary>The wrappers every Neutrino-2 mutant recompiles: all <c>n2_*</c> kernels plus the q8_g64 / f16 GEMVs and routers that share <c>olala_wdot.glsl</c> / <c>olala_moe_route.glsl</c>.</summary>
    public static readonly string[] AllN2 = ["n2_*.comp", "olala_gemv_q8g64*.comp", "olala_gemv_f16*.comp", "inkling2_route_q8g64*.comp", "inkling2_route_lora_q8g64*.comp"];

    /// <summary>The wrappers that include <c>olala_wdot.glsl</c> with <c>WT_Q8G64</c>.</summary>
    public static readonly string[] Q8G64 = ["olala_gemv_q8g64*.comp"];

    private static string? Find(string rel)
    {
        for (var d = new DirectoryInfo(AppContext.BaseDirectory); d is not null; d = d.Parent)
            if (Directory.Exists(Path.Combine(d.FullName, rel))) return Path.Combine(d.FullName, rel);
        return null;
    }

    /// <summary>True when <c>glslc</c> runs and the shader sources are reachable.</summary>
    public static bool Available
    {
        get
        {
            if (Find(Path.Combine("native", "vulkan", "shaders")) is null) return false;
            try
            {
                using var p = Process.Start(new ProcessStartInfo("glslc", "--version") { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false });
                p!.WaitForExit(15000);
                return p.ExitCode == 0;
            }
            catch { return false; }
        }
    }

    /// <summary>Returns a directory holding every shipped <c>.spv</c> with the <paramref name="wrappers"/> recompiled after the <paramref name="edits"/>.</summary>
    /// <param name="name">Mutant name (cache key part).</param>
    /// <param name="wrappers">Glob patterns (relative to the shader directory) of the <c>.comp</c> wrappers to recompile.</param>
    /// <param name="edits">Exact text replacements <c>(file, from, to)</c>; each <c>from</c> must occur exactly once.</param>
    public static string Build(string name, string[] wrappers, params (string File, string From, string To)[] edits)
    {
        string shaders = Find(Path.Combine("native", "vulkan", "shaders")) ?? throw new DirectoryNotFoundException("native/vulkan/shaders");
        string spv = Inkling2VulkanTests.SpvDir();
        var key = new StringBuilder(name);
        foreach (var e in edits) key.Append('|').Append(e.File).Append('|').Append(e.From).Append('|').Append(e.To);
        key.Append('|').Append(string.Join(',', wrappers));
        string hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(key.ToString())))[..12];
        string root = Path.Combine(Path.GetTempPath(), "dotllm-n2-mutants", $"{name}-{hash}");
        string done = Path.Combine(root, ".done");
        lock (Gate)
        {
            if (File.Exists(done)) return Path.Combine(root, "spv");
            if (Directory.Exists(root)) Directory.Delete(root, true);
            string src = Path.Combine(root, "src"), outDir = Path.Combine(root, "spv");
            Directory.CreateDirectory(src); Directory.CreateDirectory(outDir);
            foreach (var f in Directory.EnumerateFiles(shaders, "*.glsl")) File.Copy(f, Path.Combine(src, Path.GetFileName(f)));
            foreach (var f in Directory.EnumerateFiles(spv, "*.spv")) File.Copy(f, Path.Combine(outDir, Path.GetFileName(f)));
            foreach (var (file, from, to) in edits)
            {
                string p = Path.Combine(src, file);
                string text = File.ReadAllText(p).Replace("\r\n", "\n");
                int at = text.IndexOf(from.Replace("\r\n", "\n"), StringComparison.Ordinal);
                if (at < 0 || text.IndexOf(from.Replace("\r\n", "\n"), at + 1, StringComparison.Ordinal) >= 0)
                    throw new InvalidOperationException($"Mutant '{name}': the text to replace must occur exactly once in {file}:\n{from}");
                File.WriteAllText(p, text.Remove(at, from.Length).Insert(at, to));
            }
            var comps = new List<string>();
            foreach (var pat in wrappers) comps.AddRange(Directory.EnumerateFiles(shaders, pat));
            foreach (var c in comps.Distinct())
            {
                string local = Path.Combine(src, Path.GetFileName(c));
                File.Copy(c, local, true);
                string o = Path.Combine(outDir, Path.GetFileNameWithoutExtension(c) + ".spv");
                using var p = Process.Start(new ProcessStartInfo("glslc", $"--target-env=vulkan1.2 -O -o \"{o}\" \"{local}\"") { RedirectStandardError = true, RedirectStandardOutput = true, UseShellExecute = false })!;
                string err = p.StandardError.ReadToEnd();
                p.WaitForExit();
                if (p.ExitCode != 0) throw new InvalidOperationException($"glslc failed for {Path.GetFileName(c)} (mutant '{name}'):\n{err}");
            }
            File.WriteAllText(done, "ok");
            return outDir;
        }
    }

    // ───────────── the mutants the PR records (name -> edits)

    /// <summary>Trellis rotation r replaced by r + 1.</summary>
    public static string TrellisRotationPlusOne() => Build(nameof(TrellisRotationPlusOne), AllN2,
        ("n2_codec.glsl", "uint sg = (code >> 10u) & 15u, r = code >> 14u;", "uint sg = (code >> 10u) & 15u, r = (code >> 14u) + 1u;"));

    /// <summary>One of the four trellis sign bits is ignored.</summary>
    public static string TrellisSignBitDropped() => Build(nameof(TrellisSignBitDropped), AllN2,
        ("n2_codec.glsl", "    if ((sg & 1u) != 0u) v.w = -v.w;\n", "\n"));

    /// <summary>The first two negative levels of the nf4 and nf5 tables swapped.</summary>
    public static string NfLevelsSwapped() => Build(nameof(NfLevelsSwapped), AllN2,
        ("n2_common.glsl", "-2.7326, -2.0690, -1.6180", "-2.0690, -2.7326, -1.6180"),
        ("n2_common.glsl", "-3.2604, -2.6907, -2.3173", "-2.6907, -3.2604, -2.3173"));

    /// <summary>The q8_g64 scale index uses 128-wide groups instead of 64.</summary>
    public static string Q8G64WrongScaleIndex() => Build(nameof(Q8G64WrongScaleIndex), AllN2,
        ("olala_wdot.glsl", "uint sidx = (row * K + k0) >> 6u;", "uint sidx = (row * K + k0) >> 7u;"));

    /// <summary>The r51 forward rotation skips the sign vector.</summary>
    public static string R51SignsDropped() => Build(nameof(R51SignsDropped), AllN2,
        ("n2_codec.glsl", "void n2R51Forward(uint n, uint k, uint tid) {\n    for (uint i = tid; i < n; i += 256u) r51s[i] *= r51sg[i];\n    barrier();", "void n2R51Forward(uint n, uint k, uint tid) {\n    barrier();"));

    /// <summary>Resolves a mutant by name.</summary>
    public static string ByName(string name) => name switch
    {
        nameof(TrellisRotationPlusOne) => TrellisRotationPlusOne(),
        nameof(TrellisSignBitDropped) => TrellisSignBitDropped(),
        nameof(NfLevelsSwapped) => NfLevelsSwapped(),
        nameof(Q8G64WrongScaleIndex) => Q8G64WrongScaleIndex(),
        nameof(R51SignsDropped) => R51SignsDropped(),
        _ => throw new ArgumentException(name),
    };
}
