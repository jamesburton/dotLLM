using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Tokenizers;

namespace DotLLM.Models.Neutrino2;

/// <summary>
/// A Neutrino-2 model on disk (#2511, epic #2494): the two <c>.weights</c> containers plus the companion files that make it a runnable model
/// without any GGUF. Fermion's distribution (<c>FermionResearch/Neutrino-2</c>) ships <c>tokenizer.json</c>, <c>chat_template.jinja</c> and a small
/// <c>config.json</c> beside the containers; the model hyper-parameters are the HF config the Mac container embeds in its header. Nothing is borrowed
/// from another model's files: a missing companion is refused with the name of the file and the documented place to put it
/// (<see cref="CompanionDirEnv"/>).
/// </summary>
/// <remarks>
/// <para>Detection is by container magic (<c>FV51MAC1</c> / <c>FERMV510</c>), never by file name, so a renamed file still resolves and a
/// <c>.weights</c> file of another format does not. A directory holding more than one container of a flavour (the
/// <c>Neutrino-2-Draft</c> repo ships two Mac files) is refused as ambiguous: the drafter is not this loader's model.</para>
/// <para>Resolution never downloads: the Hub id is looked up in the dotLLM model store and the HF hub cache only.</para>
/// </remarks>
public sealed record Neutrino2Distribution
{
    /// <summary>The Hub repo of Fermion Research's Neutrino-2 release.</summary>
    public const string RepoId = "FermionResearch/Neutrino-2";

    /// <summary>
    /// Environment variable naming the documented minimal companion directory: a folder with <c>tokenizer.json</c> and <c>chat_template.jinja</c>
    /// (and optionally <c>config.json</c>), used for any companion file the container directory does not hold. The companion must come from the
    /// Neutrino-2 release; it is never searched for among other models' files.
    /// </summary>
    public const string CompanionDirEnv = "DOTLLM_NEUTRINO2_COMPANION_DIR";

    /// <summary>Directory holding the containers.</summary>
    public required string Directory { get; init; }

    /// <summary>The Mac container (<c>FV51MAC1</c>).</summary>
    public required string MacPath { get; init; }

    /// <summary>The server container (<c>FERMV510</c>).</summary>
    public required string ServerPath { get; init; }

    /// <summary>Companion directory (<see cref="CompanionDirEnv"/>), or null.</summary>
    public string? CompanionDirectory { get; init; }

    /// <summary>The tokenizer file, or null when missing.</summary>
    public string? TokenizerPath => FindCompanion("tokenizer.json");

    /// <summary>The Jinja chat template file, or null when missing.</summary>
    public string? ChatTemplatePath => FindCompanion("chat_template.jinja");

    /// <summary>The distribution's small <c>config.json</c>, or null when missing (optional).</summary>
    public string? ConfigPath => FindCompanion("config.json");

    private string? FindCompanion(string name)
    {
        string p = Path.Combine(Directory, name);
        if (File.Exists(p)) return p;
        if (CompanionDirectory is { } c && Path.Combine(c, name) is var q && File.Exists(q)) return q;
        return null;
    }

    /// <summary>Total size of both containers (the weights the load reads in place).</summary>
    public long TotalBytes => new FileInfo(Neutrino2Resolver.Final(MacPath)).Length + new FileInfo(Neutrino2Resolver.Final(ServerPath)).Length;

    /// <summary>The model id: <c>org/repo</c> for a hub-cache or model-store layout, else the directory name.</summary>
    public string Id => Neutrino2Resolver.IdFor(Directory);

    /// <summary>
    /// A refusal naming every companion file this model needs and does not have, or null when all are present. The tokenizer and the chat template are
    /// required; <c>config.json</c> is not.
    /// </summary>
    public string? MissingCompanionMessage()
    {
        var missing = new List<string>();
        if (TokenizerPath is null) missing.Add("tokenizer.json");
        if (ChatTemplatePath is null) missing.Add("chat_template.jinja");
        if (missing.Count == 0) return null;
        return $"Neutrino-2 model '{Directory}' is missing {string.Join(" and ", missing)}. The Neutrino-2 release ships them beside the .weights files "
             + $"(`hf download {RepoId}`); dotLLM does not borrow another model's tokenizer or template. If you only have the containers, put those files "
             + $"in a folder and point {CompanionDirEnv} at it.";
    }

    /// <summary>Loads the tokenizer from the distribution's <c>tokenizer.json</c> (BOS: none; EOS: <c>eos_token_id</c> of the distribution's config, else of the Mac container's embedded config).</summary>
    /// <param name="mac">The opened Mac container.</param>
    /// <returns>The tokenizer.</returns>
    public ITokenizer LoadTokenizer(Neutrino2Weights mac)
    {
        string path = TokenizerPath ?? throw new FileNotFoundException(MissingCompanionMessage());
        var declared = new List<int>();
        static void Collect(JsonElement root, List<int> into)
        {
            if (!root.TryGetProperty("eos_token_id", out var e)) return;
            if (e.ValueKind == JsonValueKind.Array) { foreach (var x in e.EnumerateArray()) if (x.TryGetInt32(out int v)) into.Add(v); }
            else if (e.TryGetInt32(out int v1)) into.Add(v1);
        }
        // Precedence: generation_config.json, else config.json, else the Mac container's embedded config (all the release's own files).
        var fromMac = new List<int>(); var fromCfg = new List<int>(); var fromGen = new List<int>();
        if (mac.Header.RootElement.TryGetProperty("config", out var cfg)) Collect(cfg, fromMac);
        if (ConfigPath is { } cp) { using var d = JsonDocument.Parse(File.ReadAllText(cp)); Collect(d.RootElement, fromCfg); }
        if (FindCompanion("generation_config.json") is { } gp) { using var d = JsonDocument.Parse(File.ReadAllText(gp)); Collect(d.RootElement, fromGen); }
        declared = fromGen.Count > 0 ? fromGen : fromCfg.Count > 0 ? fromCfg : fromMac;
        if (declared.Count == 0) throw new InvalidDataException("Neutrino-2: none of generation_config.json, config.json or the Mac container's config names eos_token_id.");
        var tok = (Tokenizers.Bpe.BpeTokenizer)Tokenizers.Hf.HfBpeTokenizerFactory.Create(File.ReadAllText(path), bosId: Tokenizers.Hf.HfBpeTokenizerFactory.NoBos, eosId: declared[0]);
        // The message terminator is an added (special) token: ids above the BPE vocabulary, so read it from tokenizer.json's added_tokens.
        var added = new Dictionary<string, int>(StringComparer.Ordinal);
        using (var td = JsonDocument.Parse(File.ReadAllText(path)))
            if (td.RootElement.TryGetProperty("added_tokens", out var at))
                foreach (var t in at.EnumerateArray())
                    if (t.TryGetProperty("content", out var c) && t.TryGetProperty("id", out var i) && c.GetString() is { } cs && i.TryGetInt32(out int iv)) added[cs] = iv;
        tok.ExtraEndOfGenerationTokenIds = Inkling2StopTokens.Derive(declared.Skip(1), text => added.GetValueOrDefault(text, -1))
            .Where(i => i != declared[0]).ToArray();
        return tok;
    }

    /// <summary>Reads the config and the tokenizer (opens the Mac container only for its header and releases it).</summary>
    /// <returns>The config and the tokenizer.</returns>
    public (ModelConfig Config, ITokenizer Tokenizer) LoadSkeleton()
    {
        using var mac = Neutrino2Weights.Open(MacPath);
        return (LoadConfig(mac), LoadTokenizer(mac));
    }

    /// <summary>Builds the <see cref="ModelConfig"/> from the Mac container's embedded HF config and the chat template.</summary>
    /// <param name="mac">The opened Mac container.</param>
    /// <returns>The config.</returns>
    public ModelConfig LoadConfig(Neutrino2Weights mac)
    {
        string template = File.ReadAllText(ChatTemplatePath ?? throw new FileNotFoundException(MissingCompanionMessage()));
        int? maxPositions = null;
        if (ConfigPath is { } cp)
        {
            using var d = JsonDocument.Parse(File.ReadAllText(cp));
            if (d.RootElement.TryGetProperty("max_position_embeddings", out var m) && m.TryGetInt32(out int mp) && mp > 0) maxPositions = mp;
        }
        return Neutrino2ConfigExtractor.Extract(mac.Header.RootElement, template, maxPositions);
    }
}

/// <summary>Finds a <see cref="Neutrino2Distribution"/> from a path or a Hub id (#2511). Pure file-system work; never downloads.</summary>
public static class Neutrino2Resolver
{
    /// <summary>The flavour of the container at <paramref name="path"/> by its magic bytes, or null when it is not a Neutrino-2 container.</summary>
    /// <param name="path">A file path.</param>
    /// <returns>The flavour, or null.</returns>
    public static Neutrino2Flavor? SniffFlavor(string path)
    {
        try
        {
            using var fs = new FileStream(Final(path), FileMode.Open, FileAccess.Read, FileShare.Read);
            Span<byte> b = stackalloc byte[8];
            if (fs.Read(b) < 8) return null;
            if (b.SequenceEqual(Neutrino2Weights.MacMagic)) return Neutrino2Flavor.Mac;
            if (b.SequenceEqual(Neutrino2Weights.ServerMagic)) return Neutrino2Flavor.Server;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        return null;
    }

    /// <summary>
    /// Resolves <paramref name="modelArg"/> (a directory, a container file, or a Hub id such as <c>FermionResearch/Neutrino-2</c>) to a Neutrino-2
    /// model. Returns false when the argument is not a Neutrino-2 reference at all (the caller falls through to its normal resolution); true with
    /// <paramref name="dist"/> set when it resolved, or with <paramref name="error"/> set (and <paramref name="dist"/> null) when it IS a Neutrino-2
    /// reference that cannot be loaded (incomplete, ambiguous, or not downloaded).
    /// </summary>
    /// <param name="modelArg">The user's model argument.</param>
    /// <param name="dist">The resolved distribution.</param>
    /// <param name="error">An actionable refusal.</param>
    /// <param name="modelsDir">dotLLM model store (null = <c>~/.dotllm/models</c>); test seam.</param>
    /// <param name="hubCache">HF hub cache root (null = default); test seam.</param>
    /// <param name="companionDir">Companion directory (null = <see cref="Neutrino2Distribution.CompanionDirEnv"/>); test seam.</param>
    /// <returns>True when <paramref name="modelArg"/> is a Neutrino-2 reference.</returns>
    public static bool TryResolve(string modelArg, out Neutrino2Distribution? dist, out string? error,
        string? modelsDir = null, string? hubCache = null, string? companionDir = null)
    {
        dist = null; error = null;
        if (string.IsNullOrWhiteSpace(modelArg)) return false;
        companionDir ??= Environment.GetEnvironmentVariable(Neutrino2Distribution.CompanionDirEnv) is { Length: > 0 } c ? c : null;

        string? dir = null;
        bool isRepoId = false;
        if (File.Exists(modelArg))
        {
            if (SniffFlavor(modelArg) is null) return false;   // a GGUF or anything else: not ours
            dir = Path.GetDirectoryName(Path.GetFullPath(modelArg));
        }
        else if (System.IO.Directory.Exists(modelArg)) dir = Path.GetFullPath(modelArg);
        else if (TryRepoId(modelArg, out string org, out string repo))
        {
            // The repo-id match is case-insensitive, so the probes must be too (a case-sensitive file system would otherwise miss "fermionresearch/neutrino-2"): probe the canonical spelling.
            isRepoId = string.Equals($"{org}/{repo}", Neutrino2Distribution.RepoId, StringComparison.OrdinalIgnoreCase);
            if (isRepoId) (org, repo) = (Neutrino2Distribution.RepoId[..Neutrino2Distribution.RepoId.IndexOf('/')], Neutrino2Distribution.RepoId[(Neutrino2Distribution.RepoId.IndexOf('/') + 1)..]);
            foreach (string cand in CandidateDirs(org, repo, modelsDir, hubCache))
                if (System.IO.Directory.Exists(cand) && System.IO.Directory.EnumerateFiles(cand, "*.weights").Any(f => SniffFlavor(f) is not null)) { dir = cand; break; }
            if (dir is null)
            {
                if (!isRepoId) return false;
                error = $"Neutrino-2 model '{modelArg}' is not downloaded: no {Neutrino2Distribution.RepoId} snapshot with its two .weights files was found in the dotLLM model store or the "
                      + $"HF hub cache. Download it with `hf download {Neutrino2Distribution.RepoId}` (about 4.8 GB, Fermion Community License 1.1); dotLLM never downloads it for you.";
                return true;
            }
        }
        else return false;
        if (dir is null) return false;

        var macs = new List<string>(); var srvs = new List<string>();
        foreach (string f in System.IO.Directory.EnumerateFiles(dir, "*.weights").Order(StringComparer.Ordinal))
            switch (SniffFlavor(f)) { case Neutrino2Flavor.Mac: macs.Add(f); break; case Neutrino2Flavor.Server: srvs.Add(f); break; }
        if (macs.Count == 0 && srvs.Count == 0) return false;   // a directory of something else
        if (macs.Count != 1 || srvs.Count != 1)
        {
            error = macs.Count > 1 || srvs.Count > 1
                ? $"'{dir}' holds {macs.Count} Mac and {srvs.Count} server Neutrino-2 containers: it is ambiguous (the Neutrino-2-Draft repo ships several, and the drafter is not supported by this loader). Point at a folder with exactly one of each."
                : $"'{dir}' holds {(macs.Count == 0 ? "no Mac container (FV51MAC1, neutrino-2-mac.weights)" : "no server container (FERMV510, neutrino-2-server.weights)")}; Neutrino-2 needs both. `hf download {Neutrino2Distribution.RepoId}` fetches them.";
            return true;
        }
        string? comp = companionDir is not null && System.IO.Directory.Exists(companionDir) ? Path.GetFullPath(companionDir) : null;
        var d = new Neutrino2Distribution { Directory = dir, MacPath = macs[0], ServerPath = srvs[0], CompanionDirectory = comp };
        if (d.MissingCompanionMessage() is { } missing) { error = missing; return true; }
        dist = d;
        return true;
    }

    /// <summary>True when <paramref name="path"/> is a directory or container file that <see cref="TryResolve"/> recognises as Neutrino-2 (resolved or refused).</summary>
    /// <param name="path">A path.</param>
    /// <returns>True for a Neutrino-2 model.</returns>
    public static bool IsNeutrino2Path(string path) => TryResolve(path, out _, out _);

    private static bool TryRepoId(string arg, out string org, out string repo)
    {
        org = repo = "";
        string s = arg.Trim();
        foreach (string prefix in new[] { "hf://", "huggingface.co/", "hf.co/", "https://huggingface.co/", "https://hf.co/" })
            if (s.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)) { s = s[prefix.Length..]; break; }
        if (Path.IsPathRooted(s) || s.Contains(':') || s.Contains('\\')) return false;
        string[] parts = s.Split('/', StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length != 2) return false;
        org = parts[0]; repo = parts[1];
        return true;
    }

    private static IEnumerable<string> CandidateDirs(string org, string repo, string? modelsDir, string? hubCache)
    {
        modelsDir ??= Environment.GetEnvironmentVariable("DOTLLM_MODELS_DIR") is { Length: > 0 } m ? m
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "models");
        yield return Path.Combine(modelsDir, org, repo);
        string root = hubCache ?? DotLLMHubRoot();
        string snaps = Path.Combine(root, $"models--{org}--{repo}", "snapshots");
        if (!System.IO.Directory.Exists(snaps)) yield break;
        string refMain = Path.Combine(root, $"models--{org}--{repo}", "refs", "main");
        if (File.Exists(refMain) && File.ReadAllText(refMain).Trim() is { Length: > 0 } commit) yield return Path.Combine(snaps, commit);
        foreach (string s in new DirectoryInfo(snaps).EnumerateDirectories().OrderByDescending(x => x.LastWriteTimeUtc).Select(x => x.FullName))
            yield return s;
    }

    private static string DotLLMHubRoot()
    {
        string? e = Environment.GetEnvironmentVariable("HF_HUB_CACHE");
        if (!string.IsNullOrEmpty(e)) return e;
        e = Environment.GetEnvironmentVariable("HF_HOME");
        if (!string.IsNullOrEmpty(e)) return Path.Combine(e, "hub");
        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache", "huggingface", "hub");
    }

    internal static string Final(string path)
    {
        try { return new FileInfo(path).ResolveLinkTarget(returnFinalTarget: true)?.FullName ?? path; }
        catch (IOException) { return path; }
        catch (UnauthorizedAccessException) { return path; }
    }

    internal static string IdFor(string dir)
    {
        string full = Path.GetFullPath(dir).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        string[] parts = full.Split(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        for (int i = 0; i + 2 < parts.Length; i++)
            if (parts[i].StartsWith("models--", StringComparison.Ordinal) && parts[i + 1] == "snapshots")
            {
                string folder = parts[i]["models--".Length..];
                int sep = folder.IndexOf("--", StringComparison.Ordinal);
                if (sep > 0) return $"{folder[..sep]}/{folder[(sep + 2)..]}";
            }
        string models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "models") + Path.DirectorySeparatorChar;
        if (full.StartsWith(models, StringComparison.OrdinalIgnoreCase))
        {
            string[] rel = full[models.Length..].Split(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            if (rel.Length >= 2) return $"{rel[0]}/{rel[1]}";
        }
        return parts[^1];
    }
}

/// <summary>Builds the Inkling 2 <see cref="ModelConfig"/> of a Neutrino-2 model from the HF config embedded in its Mac container (#2511).</summary>
public static class Neutrino2ConfigExtractor
{
    /// <summary>
    /// Extracts the config. The Mac header's <c>config.text_config</c> is Inkling-2-Mini's HF text config; every key is mapped to the GGUF
    /// <c>inkling2_loop</c> field the existing loader reads (<see cref="Gguf.GgufModelConfigExtractor"/>), and anything the host does not implement
    /// is refused rather than run as a different model.
    /// </summary>
    /// <param name="macHeader">The Mac container's header root.</param>
    /// <param name="chatTemplate">The Jinja chat template text.</param>
    /// <param name="maxPositions">The distribution's <c>max_position_embeddings</c>, or null (then <c>model_max_length</c> bounds the window).</param>
    /// <returns>The config.</returns>
    public static ModelConfig Extract(JsonElement macHeader, string chatTemplate, int? maxPositions)
    {
        if (!macHeader.TryGetProperty("config", out var root) || !root.TryGetProperty("text_config", out var t))
            throw new InvalidDataException("Neutrino-2 Mac container header has no config.text_config.");
        int I(string k) => t.TryGetProperty(k, out var v) && v.TryGetInt32(out int i) ? i : throw new InvalidDataException($"Neutrino-2 config.text_config.{k} is missing or not an integer.");
        float F(string k) => t.TryGetProperty(k, out var v) && v.TryGetSingle(out float f) ? f : throw new InvalidDataException($"Neutrino-2 config.text_config.{k} is missing or not a number.");

        int hidden = I("hidden_size"), layers = I("num_hidden_layers"), heads = I("num_attention_heads"), kv = I("num_key_value_heads"), headDim = I("head_dim");
        if (kv <= 0 || heads % kv != 0) throw new InvalidDataException($"Neutrino-2: num_attention_heads {heads} is not a multiple of num_key_value_heads {kv}.");
        foreach (var (k, want) in new[] { ("swa_head_dim", headDim), ("swa_num_attention_heads", heads), ("swa_num_key_value_heads", kv) })
            if (t.TryGetProperty(k, out var v) && v.TryGetInt32(out int got) && got != want)
                throw new NotSupportedException($"Neutrino-2: {k} {got} differs from the global value {want}; per-layer-kind head geometry is not implemented.");
        if (I("n_shared_experts") != 0) throw new NotSupportedException("Neutrino-2: shared experts are not implemented in the Inkling 2 host.");
        if (!(t.TryGetProperty("use_gate_bias", out var ugb) && ugb.ValueKind == JsonValueKind.True))
            throw new NotSupportedException("Neutrino-2: use_gate_bias must be true (the router bias is part of the Inkling 2 contract).");

        var pattern = new bool[layers];
        foreach (var e in t.GetProperty("local_layer_ids").EnumerateArray())
        {
            int id = e.GetInt32();
            if ((uint)id >= (uint)layers) throw new InvalidDataException($"Neutrino-2: local_layer_ids has {id}, outside [0, {layers}).");
            pattern[id] = true;
        }

        int block = I("n_layers_per_attn_res_block"), experts = I("n_routed_experts"), used = I("num_experts_per_tok");
        if (used > experts) throw new InvalidDataException($"Neutrino-2: num_experts_per_tok {used} exceeds n_routed_experts {experts}.");
        var loop = t.GetProperty("loop_config");
        if (loop.TryGetProperty("is_varloop", out var vl) && vl.ValueKind == JsonValueKind.True)
            throw new NotSupportedException("Neutrino-2: is_varloop=true (a variable number of passes) is not implemented.");
        int start = loop.GetProperty("core_start").GetInt32(), end = loop.GetProperty("core_end").GetInt32(), passes = loop.GetProperty("num_passes").GetInt32(), rank = loop.GetProperty("gate_rank").GetInt32();
        if (passes < 2 || start >= end || end > layers || start % block != 0 || end % block != 0)
            throw new InvalidDataException($"Neutrino-2: invalid loop core [{start}, {end}) with block size {block}, {passes} passes for {layers} layers.");

        int padded = I("vocab_size"), unpadded = I("unpadded_vocab_size");
        if (unpadded > padded) throw new InvalidDataException($"Neutrino-2: unpadded_vocab_size {unpadded} exceeds vocab_size {padded}.");
        float eps = F("rms_norm_eps");
        float qk = F("qk_l2_clip_threshold"), rel = F("rel_l2_clip_threshold"), gate = F("mlp_gate_softcap"), up = F("mlp_up_softcap");
        foreach (float v in new[] { eps, qk, rel, gate })
            if (!float.IsFinite(v) || v <= 0f) throw new InvalidDataException("Neutrino-2: normalisation, clipping and SITU parameters must be finite and positive.");
        int window = I("sliding_window_size");
        int modelMax = t.TryGetProperty("model_max_length", out var mml) && mml.TryGetInt32(out int mm) ? mm : 131072;
        int ctx = maxPositions ?? Math.Min(modelMax, 131072);

        return new ModelConfig
        {
            Architecture = Architecture.Inkling2,
            VocabSize = unpadded,
            HiddenSize = hidden,
            IntermediateSize = I("intermediate_size"),
            NumLayers = layers,
            NumAttentionHeads = heads,
            NumKvHeads = kv,
            HeadDim = headDim,
            MaxSequenceLength = ctx,
            NormEpsilon = eps,
            AttentionType = AttentionType.GQA,
            ActivationFunction = ActivationFunction.SiLU,
            NormType = NormType.RMSNorm,
            TiedEmbeddings = false,
            PositionEncodingType = PositionEncodingType.None,
            SlidingWindowSize = window,
            UseQkNorm = false,
            ChatTemplate = string.IsNullOrEmpty(chatTemplate) ? null : chatTemplate,
            Inkling2 = new Inkling2Config
            {
                IsLocalLayer = pattern,
                SlidingWindow = window,
                RelativeLength = I("d_rel"),
                RelativeExtent = I("rel_extent"),
                QkClip = qk,
                RelativeClip = rel,
                LogScaleFloor = I("log_scaling_n_floor"),
                LogScaleAlpha = F("log_scaling_alpha"),
                ConvKernel = I("sconv_kernel_size"),
                AttnResBlockSize = block,
                SituBeta = gate,
                SituLinearBeta = up,
                ExpertCount = experts,
                ExpertUsedCount = used,
                ExpertFfLength = I("intermediate_size"),
                ExpertWeightsScale = F("route_scale"),
                FinalLogitSoftcap = F("final_logit_softcapping"),
                PaddedVocabSize = padded,
                LoopStart = start,
                LoopEnd = end,
                LoopPasses = passes,
                LoopGateRank = rank,
            },
        };
    }
}
