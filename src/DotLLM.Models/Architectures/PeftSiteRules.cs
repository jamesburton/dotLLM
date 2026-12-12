using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace DotLLM.Models.Architectures;

/// <summary>
/// The per-module rank and scale rules of a PEFT <c>adapter_config.json</c> (#2172): the global <c>r</c> / <c>lora_alpha</c>, the <c>rank_pattern</c> /
/// <c>alpha_pattern</c> overrides and <c>use_rslora</c>, resolved for one module exactly as <c>peft</c> does.
/// </summary>
/// <remarks>
/// <para>Reference: peft 0.18.1.</para>
/// <list type="bullet">
/// <item><c>peft/tuners/lora/model.py</c> lines 187-190 (<c>LoraModel._create_and_replace</c>): <c>r_key = get_pattern_key(rank_pattern.keys(), current_key)</c>,
/// <c>alpha_key = get_pattern_key(alpha_pattern.keys(), current_key)</c>, <c>r = rank_pattern.get(r_key, r)</c>, <c>alpha = alpha_pattern.get(alpha_key, lora_alpha)</c>.</item>
/// <item><c>peft/utils/other.py</c> lines 1410-1418 (<c>get_pattern_key</c>): each key is tried in dict order as <c>re.match(rf"(.*\.)?({key})$", current_key)</c>; the FIRST key
/// that matches wins; none matching falls back to the global value. Each key is a regular expression, so <c>proj</c> does not match <c>q_proj</c> (the preceding character must be
/// a dot or the start) while <c>q_proj</c> and <c>self_attn\.q_proj</c> do.</item>
/// <item><c>peft/tuners/lora/layer.py</c> lines 200-203 (Linear <c>update_layer</c>), 913-916 (Embedding), 1236-1239 (Conv): <c>scaling = lora_alpha / math.sqrt(r)</c> under
/// <c>use_rslora</c>, else <c>lora_alpha / r</c>, with the RESOLVED per-module <c>r</c> and <c>lora_alpha</c>.</item>
/// </list>
/// <para><c>current_key</c> is the module's name inside the wrapped model (<c>model.layers.0.self_attn.q_proj</c>), i.e. the saved tensor name without the leading
/// <c>base_model.model.</c> and without the trailing <c>.lora_A[.default].weight</c> (<see cref="ModuleKey"/>).</para>
/// </remarks>
internal sealed class PeftSiteRules
{
    private readonly List<(Regex Pattern, string Key, double Value)> _rankPattern = new();
    private readonly List<(Regex Pattern, string Key, double Value)> _alphaPattern = new();

    /// <summary>The global <c>r</c>.</summary>
    public int R { get; }

    /// <summary>The global <c>lora_alpha</c>.</summary>
    public double LoraAlpha { get; }

    /// <summary><c>use_rslora</c>.</summary>
    public bool UseRsLora { get; }

    /// <summary>True when <c>rank_pattern</c> or <c>alpha_pattern</c> has an entry.</summary>
    public bool HasPatterns => _rankPattern.Count > 0 || _alphaPattern.Count > 0;

    /// <summary>Creates rules with no patterns.</summary>
    public PeftSiteRules(int r, double loraAlpha, bool useRsLora)
    {
        R = r; LoraAlpha = loraAlpha; UseRsLora = useRsLora;
    }

    /// <summary>Adds a <c>rank_pattern</c> entry (declaration order is match order).</summary>
    public void AddRankPattern(string key, int rank) => _rankPattern.Add((Compile(key, "rank_pattern"), key, rank));

    /// <summary>Adds an <c>alpha_pattern</c> entry (declaration order is match order).</summary>
    public void AddAlphaPattern(string key, double alpha) => _alphaPattern.Add((Compile(key, "alpha_pattern"), key, alpha));

    private static Regex Compile(string key, string what)
    {
        try
        {
            // re.match(rf"(.*\.)?({key})$", current_key): anchored at the start, the key a group so an alternation inside it stays inside.
            return new Regex($@"^(?:.*\.)?(?:{key})$", RegexOptions.CultureInvariant | RegexOptions.Compiled);
        }
        catch (ArgumentException ex)
        {
            throw new InvalidDataException($"PEFT adapter_config.json {what} key '{key}' is not a valid regular expression: {ex.Message}");
        }
    }

    /// <summary>Reads the rules from <paramref name="configPath"/> (declaration order of the pattern objects is preserved).</summary>
    public static PeftSiteRules Parse(string configPath, int r, bool useRsLora)
    {
        using var stream = File.OpenRead(configPath);
        using var doc = JsonDocument.Parse(stream);
        var root = doc.RootElement;
        // lora_alpha as a double (peft computes lora_alpha / r in float64); the PEFT default is 8 when absent.
        double loraAlpha = root.TryGetProperty("lora_alpha", out var la) && la.ValueKind == JsonValueKind.Number ? la.GetDouble() : 8.0;
        var rules = new PeftSiteRules(r, loraAlpha, useRsLora);
        if (root.TryGetProperty("rank_pattern", out var rp) && rp.ValueKind == JsonValueKind.Object)
        {
            foreach (var p in rp.EnumerateObject())
            {
                if (p.Value.ValueKind != JsonValueKind.Number || !p.Value.TryGetInt32(out int rk) || rk <= 0)
                    throw new InvalidDataException($"PEFT adapter_config.json rank_pattern['{p.Name}'] must be a positive integer (got {p.Value}).");
                rules.AddRankPattern(p.Name, rk);
            }
        }
        if (root.TryGetProperty("alpha_pattern", out var ap) && ap.ValueKind == JsonValueKind.Object)
        {
            foreach (var p in ap.EnumerateObject())
            {
                if (p.Value.ValueKind != JsonValueKind.Number)
                    throw new InvalidDataException($"PEFT adapter_config.json alpha_pattern['{p.Name}'] must be a number (got {p.Value.ValueKind}).");
                rules.AddAlphaPattern(p.Name, p.Value.GetDouble());
            }
        }
        return rules;
    }

    /// <summary>
    /// The module name PEFT matches the patterns against, from a saved tensor name: the leading <c>base_model.model.</c> and the trailing
    /// <c>.lora_{A,B}[.default].weight</c> (or <c>.lora_embedding_{A,B}</c>) removed.
    /// </summary>
    public static string ModuleKey(string tensorName)
    {
        string s = tensorName;
        if (s.StartsWith("base_model.model.", StringComparison.Ordinal)) s = s["base_model.model.".Length..];
        else if (s.StartsWith("base_model.", StringComparison.Ordinal)) s = s["base_model.".Length..];
        int i = s.LastIndexOf(".lora_", StringComparison.Ordinal);
        return i >= 0 ? s[..i] : s;
    }

    private static double Pick(List<(Regex Pattern, string Key, double Value)> list, string moduleKey, double fallback)
    {
        foreach (var (pattern, _, value) in list)
            if (pattern.IsMatch(moduleKey)) return value;   // first match in declaration order wins (get_pattern_key returns on the first hit)
        return fallback;
    }

    /// <summary>The rank, alpha and scale PEFT gives the module <paramref name="moduleKey"/>.</summary>
    public (int Rank, double Alpha, double Scale) Resolve(string moduleKey)
    {
        int rank = (int)Pick(_rankPattern, moduleKey, R);
        double alpha = Pick(_alphaPattern, moduleKey, LoraAlpha);
        double scale = UseRsLora ? alpha / Math.Sqrt(rank) : alpha / rank;
        return (rank, alpha, scale);
    }

    /// <summary>Formats a value for an error message.</summary>
    internal static string Fmt(double v) => v.ToString("R", CultureInfo.InvariantCulture);

    /// <summary>
    /// The adapter-level rank and alpha for the sites named by <paramref name="tensorNames"/>: the rank is the MAXIMUM site rank (PEFT does the same, model.py:524, so any scratch
    /// sized from it fits every site), and <c>Alpha / Rank</c> is the scale of the first site that has that rank, so those sites carry no per-site override. A uniform adapter gets
    /// exactly <c>r</c> and <c>lora_alpha</c> back (<c>lora_alpha * sqrt(r)</c> under rsLoRA).
    /// </summary>
    public (int Rank, float Alpha) AdapterDefaults(IEnumerable<string> tensorNames)
    {
        var sites = new List<(int Rank, double Scale)>();
        foreach (string name in tensorNames)
        {
            if (!IsLinearLoraA(name) && !IsEmbeddingLoraA(name)) continue;   // the embedding site (#2173) counts toward the adapter's maximum rank like any other
            var site = Resolve(ModuleKey(name));
            sites.Add((site.Rank, site.Scale));
        }
        if (sites.Count == 0) { var g = Resolve(""); return (g.Rank, (float)(g.Scale * g.Rank)); }
        int rank = sites.Max(x => x.Rank);
        // The scale of the first largest-rank site, so those sites carry no per-site override; but never 0 while any site has a non-zero scale (a host treats Alpha == 0 as "this adapter
        // does nothing"), so a zero-scale first site falls through to the first non-zero one (its sites, and every other differing site, then carry their own scale).
        double scale = sites.Where(x => x.Rank == rank).Select(x => x.Scale).FirstOrDefault(x => x != 0);
        if (scale == 0) scale = sites.Select(x => x.Scale).FirstOrDefault(x => x != 0);
        return (rank, (float)(scale * rank));
    }

    /// <summary>True for an Embedding LoRA <c>lora_embedding_A</c> parameter (peft stores it without a <c>.weight</c> suffix).</summary>
    internal static bool IsEmbeddingLoraA(string tensorName)
        => tensorName.EndsWith(".lora_embedding_A", StringComparison.Ordinal) || tensorName.EndsWith(".lora_embedding_A.default", StringComparison.Ordinal);

    /// <summary>True for a plain <c>lora_A</c> factor (not a fused-expert ParamWrapper stack, whose first dimension is <c>r * numExperts</c>).</summary>
    internal static bool IsLinearLoraA(string tensorName)
        => (tensorName.EndsWith(".lora_A.weight", StringComparison.Ordinal) || tensorName.EndsWith(".lora_A.default.weight", StringComparison.Ordinal))
           && !tensorName.Contains(".experts.lora_A", StringComparison.Ordinal)
           && !tensorName.Contains(".experts.base_layer.lora_A", StringComparison.Ordinal);
}
