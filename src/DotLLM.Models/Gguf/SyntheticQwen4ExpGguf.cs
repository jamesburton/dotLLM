using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Models.Architectures;

namespace DotLLM.Models.Gguf;

/// <summary>
/// Deterministic synthetic <c>qwen4exp</c> (Qwen3.8-Flash-Next) GGUF fixture builder: a TINY but architecturally complete
/// checkpoint carrying every tensor family of the real model under the real names and (scaled) shapes — 4 hyper-connection
/// streams, four blocks (GDN, GDN + n-gram module, GDN, QSA), a 8-expert top-2 softmax MoE with a sigmoid-gated shared
/// expert in every block, the final head mixer, the n-gram table, and (optionally) a trailing MTP block.
/// </summary>
/// <remarks>
/// <para><b>Why it exists.</b> The CPU reference forward (issue #814 / I2) needs a model it can load in milliseconds, and the
/// config / tensor-contract tests need bytes that round-trip through the real <see cref="GgufFile"/> +
/// <see cref="GgufModelConfigExtractor"/> path. The tensor names and per-layer-kind sets are asserted against the real
/// header dump by <c>Qwen4ExpRealHeaderTests</c>; the shapes follow <see cref="Qwen4ExpTensors"/>.</para>
/// <para><b>Split output.</b> <see cref="WriteSplit"/> emits the same model as a <c>-0000N-of-0000M</c> set laid out like the
/// real Unsloth files: shard 1 is metadata only, the tensors are spread over shards 2..M with shard-local offsets.</para>
/// <para><b>Determinism.</b> Weights come from the seeded xorshift PRNG shared with the other synthetic fixtures; all tensors
/// are F32. The n-gram hash multipliers deliberately include a value above 2^63 so any float / signed round-trip is caught.</para>
/// </remarks>
public static class SyntheticQwen4ExpGguf
{
    /// <summary>Hidden size.</summary>
    public const int HiddenSize = 32;
    /// <summary>Vocabulary size.</summary>
    public const int VocabSize = 16;
    /// <summary>Trunk block count (GDN, GDN+PLE, GDN, QSA).</summary>
    public const int TrunkLayers = 4;
    /// <summary>Hyper-connection stream count.</summary>
    public const int HcCount = 4;
    /// <summary>Hyper-connection low rank.</summary>
    public const int HcLowRank = 8;
    /// <summary>Attention heads.</summary>
    public const int NumHeads = 2;
    /// <summary>KV heads.</summary>
    public const int NumKvHeads = 1;
    /// <summary>Per-head width (query/key/value).</summary>
    public const int HeadDim = 16;
    /// <summary>Rotary dimension count.</summary>
    public const int RopeDim = 8;
    /// <summary>Routed experts per MoE.</summary>
    public const int NumExperts = 8;
    /// <summary>Experts used per token.</summary>
    public const int NumExpertsUsed = 2;
    /// <summary>Routed-expert intermediate size.</summary>
    public const int MoeIntermediate = 16;
    /// <summary>Shared-expert intermediate size.</summary>
    public const int SharedIntermediate = 8;
    /// <summary>GDN key/value head width (<c>ssm.state_size</c>).</summary>
    public const int DState = 8;
    /// <summary>GDN key heads (<c>ssm.group_count</c>).</summary>
    public const int NKHead = 1;
    /// <summary>GDN value heads (<c>ssm.time_step_rank</c>).</summary>
    public const int NVHead = 2;
    /// <summary>GDN conv kernel.</summary>
    public const int DConv = 4;
    /// <summary>Full-attention interval (layer 3 is the QSA layer).</summary>
    public const int FullAttnInterval = 4;
    /// <summary>QSA indexer query heads.</summary>
    public const int IndexerHeads = 2;
    /// <summary>QSA indexer head width.</summary>
    public const int IndexerKeyLength = 8;
    /// <summary>QSA token budget.</summary>
    public const int IndexerTopK = 8;
    /// <summary>QSA pooling ratio.</summary>
    public const int CompressRatio = 4;
    /// <summary>PLE module layer (zero-based).</summary>
    public const int PleLayer = 1;
    /// <summary>PLE n-gram order.</summary>
    public const int PleNgram = 3;
    /// <summary>PLE heads per n-gram order.</summary>
    public const int PleHeadsPerNgram = 2;
    /// <summary>PLE conv kernel.</summary>
    public const int PleConvKernel = 4;
    /// <summary>PLE row width.</summary>
    public const int PleRowDim = 8;
    /// <summary>PLE EOS token id.</summary>
    public const int PleEosTokenId = 2;
    /// <summary>PLE image stand-in token id.</summary>
    public const int PleImageTokenId = 3;
    /// <summary>Context length.</summary>
    public const int ContextLength = 64;

    /// <summary>Exact uint64 hash multipliers (the last one is above 2^63).</summary>
    public static readonly ulong[] PleMultipliers = [23703573157769UL, 20109073645365UL, 18446744073709551557UL];

    /// <summary>Per-head hash moduli (distinct small primes, mirroring the real "distinct prime per head" scheme).</summary>
    public static readonly ulong[] PleHeadVocabSizes = [11UL, 13UL, 17UL, 19UL];

    /// <summary>Per-head first rows: the running sum of <see cref="PleHeadVocabSizes"/>, exactly as the real file chains its ranges.</summary>
    public static readonly ulong[] PleHeadOffsets = [0UL, 11UL, 24UL, 41UL];

    /// <summary>Rows in the (padded) n-gram table: the head ranges end at row 60, padded to 64 like the real table is padded.</summary>
    public const int PleTableRows = 64;

    /// <summary>
    /// The 35B-shaped variant (#2229): the structural features of Qwen4-35B-A3B that differ from the default tiny model (and from Flash-Next) at a
    /// test-sized hidden width: 16 query heads over 2 KV heads (GQA 8) of width 256, rope dim 64 with sections [11, 11, 10, 0], 16 GDN key heads of
    /// width 128 over 32 value heads, a 16-head n-gram module (16 heads x row 4 = hidden, as heads x row = hidden in the real file), indexer 4 x 128, 8 of 64 experts, full attention every 4th of 8 blocks.
    /// </summary>
    /// <param name="seed">PRNG seed.</param>
    public static byte[] Build35BShaped(uint seed = 0xC0FFEEu) => BuildShaped(Shape.Shaped35B, seed, includeMtp: false, Shape.Shaped35B.NumKvHeads);

    /// <summary>Writes <see cref="Build35BShaped"/> to <paramref name="path"/>.</summary>
    public static string Write35BShaped(string path, uint seed = 0xC0FFEEu)
    {
        File.WriteAllBytes(path, Build35BShaped(seed));
        return path;
    }

    /// <summary>The per-fixture dimensions (the public constants are the default tiny instance).</summary>
    private sealed record Shape
    {
        public required int HiddenSize { get; init; }
        public required int VocabSize { get; init; }
        public required int TrunkLayers { get; init; }
        public required int HcCount { get; init; }
        public required int HcLowRank { get; init; }
        public required int NumHeads { get; init; }
        public required int NumKvHeads { get; init; }
        public required int HeadDim { get; init; }
        public required int RopeDim { get; init; }
        public required int[] RopeSections { get; init; }
        public required int NumExperts { get; init; }
        public required int NumExpertsUsed { get; init; }
        public required int MoeIntermediate { get; init; }
        public required int SharedIntermediate { get; init; }
        public required int DState { get; init; }
        public required int NKHead { get; init; }
        public required int NVHead { get; init; }
        public required int DConv { get; init; }
        public required int FullAttnInterval { get; init; }
        public required int IndexerHeads { get; init; }
        public required int IndexerKeyLength { get; init; }
        public required int IndexerTopK { get; init; }
        public required int CompressRatio { get; init; }
        public required int PleLayer { get; init; }
        public required int PleNgram { get; init; }
        public required int PleHeadsPerNgram { get; init; }
        public required int PleConvKernel { get; init; }
        public required int PleRowDim { get; init; }
        public required int PleEosTokenId { get; init; }
        public required int PleImageTokenId { get; init; }
        public required int ContextLength { get; init; }
        public required ulong[] PleMultipliers { get; init; }
        public required ulong[] PleHeadVocabSizes { get; init; }
        public required ulong[] PleHeadOffsets { get; init; }
        public required int PleTableRows { get; init; }

        public static Shape Tiny { get; } = new()
        {
            HiddenSize = SyntheticQwen4ExpGguf.HiddenSize, VocabSize = SyntheticQwen4ExpGguf.VocabSize, TrunkLayers = SyntheticQwen4ExpGguf.TrunkLayers,
            HcCount = SyntheticQwen4ExpGguf.HcCount, HcLowRank = SyntheticQwen4ExpGguf.HcLowRank, NumHeads = SyntheticQwen4ExpGguf.NumHeads,
            NumKvHeads = SyntheticQwen4ExpGguf.NumKvHeads, HeadDim = SyntheticQwen4ExpGguf.HeadDim, RopeDim = SyntheticQwen4ExpGguf.RopeDim,
            RopeSections = [3, 3, 2, 0], NumExperts = SyntheticQwen4ExpGguf.NumExperts, NumExpertsUsed = SyntheticQwen4ExpGguf.NumExpertsUsed,
            MoeIntermediate = SyntheticQwen4ExpGguf.MoeIntermediate, SharedIntermediate = SyntheticQwen4ExpGguf.SharedIntermediate,
            DState = SyntheticQwen4ExpGguf.DState, NKHead = SyntheticQwen4ExpGguf.NKHead, NVHead = SyntheticQwen4ExpGguf.NVHead, DConv = SyntheticQwen4ExpGguf.DConv,
            FullAttnInterval = SyntheticQwen4ExpGguf.FullAttnInterval, IndexerHeads = SyntheticQwen4ExpGguf.IndexerHeads,
            IndexerKeyLength = SyntheticQwen4ExpGguf.IndexerKeyLength, IndexerTopK = SyntheticQwen4ExpGguf.IndexerTopK, CompressRatio = SyntheticQwen4ExpGguf.CompressRatio,
            PleLayer = SyntheticQwen4ExpGguf.PleLayer, PleNgram = SyntheticQwen4ExpGguf.PleNgram, PleHeadsPerNgram = SyntheticQwen4ExpGguf.PleHeadsPerNgram,
            PleConvKernel = SyntheticQwen4ExpGguf.PleConvKernel, PleRowDim = SyntheticQwen4ExpGguf.PleRowDim, PleEosTokenId = SyntheticQwen4ExpGguf.PleEosTokenId,
            PleImageTokenId = SyntheticQwen4ExpGguf.PleImageTokenId, ContextLength = SyntheticQwen4ExpGguf.ContextLength,
            PleMultipliers = SyntheticQwen4ExpGguf.PleMultipliers, PleHeadVocabSizes = SyntheticQwen4ExpGguf.PleHeadVocabSizes,
            PleHeadOffsets = SyntheticQwen4ExpGguf.PleHeadOffsets, PleTableRows = SyntheticQwen4ExpGguf.PleTableRows,
        };

        // 16 n-gram heads (2 orders x 8), distinct primes per head, chained offsets, table padded to a multiple of 64 rows.
        private static readonly ulong[] Primes16 = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179];

        public static Shape Shaped35B { get; } = Tiny with
        {
            HiddenSize = 64, VocabSize = 64, TrunkLayers = 8, HcCount = 4, HcLowRank = 32,
            NumHeads = 16, NumKvHeads = 2, HeadDim = 256, RopeDim = 64, RopeSections = [11, 11, 10, 0],
            NumExperts = 64, NumExpertsUsed = 8, MoeIntermediate = 16, SharedIntermediate = 16,
            DState = 128, NKHead = 16, NVHead = 32, DConv = 4, FullAttnInterval = 4,
            IndexerHeads = 4, IndexerKeyLength = 128, IndexerTopK = 64, CompressRatio = 4,
            PleLayer = 1, PleNgram = 3, PleHeadsPerNgram = 8, PleConvKernel = 4, PleRowDim = 4, // 16 heads x 4 = hidden (the real file pairs heads x row = hidden; row 128 at hidden 2048)
            PleEosTokenId = 2, PleImageTokenId = 3, ContextLength = 256,
            PleHeadVocabSizes = Primes16, PleHeadOffsets = Offsets(Primes16), PleTableRows = 2240,
        };

        private static ulong[] Offsets(ulong[] sizes)
        {
            var o = new ulong[sizes.Length];
            for (int i = 1; i < o.Length; i++) o[i] = o[i - 1] + sizes[i - 1];
            return o;
        }
    }

    private static int NumHeadsPle => (PleNgram - 1) * PleHeadsPerNgram;

    private sealed record Tensor(string Name, int[] Dims, byte[] Data);

    /// <summary>Builds the synthetic fixture to a single-file byte array.</summary>
    /// <param name="seed">PRNG seed.</param>
    /// <param name="includeMtp">Append a QSA + nextn MTP block (<c>block_count</c> 5, <c>nextn_predict_layers</c> 1).</param>
    /// <param name="numKvHeads">KV heads of the QSA layers (default <see cref="NumKvHeads"/> = 1, a 16-wide KV row; 2 gives the 32-wide row
    /// a quantised KV cache needs, #841). Must divide <see cref="NumHeads"/>.</param>
    public static byte[] Build(uint seed = 0xC0FFEEu, bool includeMtp = false, int numKvHeads = NumKvHeads)
    {
        return BuildShaped(Shape.Tiny, seed, includeMtp, numKvHeads);
    }

    private static byte[] BuildShaped(Shape s, uint seed, bool includeMtp, int numKvHeads)
    {
        var w = new GgufWriter();
        WriteMetadata(s, w, includeMtp, numKvHeads);
        foreach (var t in BuildTensors(s, seed, includeMtp, numKvHeads))
            w.AddTensor(t.Name, t.Dims, (uint)QuantizationType.F32, t.Data);
        return w.Build();
    }

    /// <summary>Writes the single-file fixture to <paramref name="path"/>.</summary>
    public static string Write(string path, uint seed = 0xC0FFEEu, bool includeMtp = false, int numKvHeads = NumKvHeads)
    {
        File.WriteAllBytes(path, Build(seed, includeMtp, numKvHeads));
        return path;
    }

    /// <summary>
    /// Writes the fixture as a <c>{stem}-0000N-of-0000M.gguf</c> set into <paramref name="directory"/>, laid out like the real
    /// Unsloth files (shard 1 = metadata only, tensors spread over shards 2..M).
    /// </summary>
    /// <param name="directory">Existing output directory.</param>
    /// <param name="stem">File-name stem.</param>
    /// <param name="shardCount">Total shards (at least 2).</param>
    /// <param name="seed">PRNG seed.</param>
    /// <param name="includeMtp">Append the MTP block, as in <see cref="Build"/>.</param>
    /// <returns>Path of the FIRST shard — the one to hand to <see cref="GgufFile.Open"/>.</returns>
    public static string WriteSplit(string directory, string stem, int shardCount, uint seed = 0xC0FFEEu, bool includeMtp = false)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(shardCount, 2);
        var shape = Shape.Tiny;
        var tensors = BuildTensors(shape, seed, includeMtp, NumKvHeads);
        int dataShards = shardCount - 1;

        for (int s = 1; s <= shardCount; s++)
        {
            var w = new GgufWriter();
            if (s == 1)
                WriteMetadata(shape, w, includeMtp, NumKvHeads);
            w.AddUInt16("split.no", (ushort)(s - 1)).AddUInt16("split.count", (ushort)shardCount).AddInt32("split.tensors.count", tensors.Count);
            if (s > 1)
            {
                // Contiguous slice of the tensor list for data shard (s - 1).
                int lo = (int)((long)tensors.Count * (s - 2) / dataShards);
                int hi = (int)((long)tensors.Count * (s - 1) / dataShards);
                for (int i = lo; i < hi; i++)
                    w.AddTensor(tensors[i].Name, tensors[i].Dims, (uint)QuantizationType.F32, tensors[i].Data);
            }
            File.WriteAllBytes(Path.Combine(directory, $"{stem}-{s:D5}-of-{shardCount:D5}.gguf"), w.Build());
        }
        return Path.Combine(directory, $"{stem}-{1:D5}-of-{shardCount:D5}.gguf");
    }

    // ───────────────────────────── metadata ─────────────────────────────

    private static void WriteMetadata(Shape s, GgufWriter w, bool includeMtp, int numKvHeads)
    {
        const string arch = "qwen4exp";
        int blocks = s.TrunkLayers + (includeMtp ? 1 : 0);

        w.AddString("general.architecture", arch);
        w.AddString("general.name", "synthetic-qwen4exp-tiny");
        w.AddUInt32("general.alignment", 32);

        w.AddUInt32($"{arch}.block_count", (uint)blocks);
        w.AddUInt32($"{arch}.context_length", (uint)(s.ContextLength));
        w.AddUInt32($"{arch}.embedding_length", (uint)(s.HiddenSize));
        w.AddUInt32($"{arch}.attention.head_count", (uint)(s.NumHeads));
        w.AddUInt32($"{arch}.attention.head_count_kv", (uint)numKvHeads);
        w.AddInt32Array($"{arch}.rope.dimension_sections", s.RopeSections);
        w.AddFloat32($"{arch}.rope.freq_base", 10000000.0f);
        w.AddFloat32($"{arch}.attention.layer_norm_rms_epsilon", 1e-6f);
        w.AddUInt32($"{arch}.expert_count", (uint)(s.NumExperts));
        w.AddUInt32($"{arch}.expert_used_count", (uint)(s.NumExpertsUsed));
        w.AddUInt32($"{arch}.attention.key_length", (uint)(s.HeadDim));
        w.AddUInt32($"{arch}.attention.value_length", (uint)(s.HeadDim));
        w.AddUInt32($"{arch}.expert_feed_forward_length", (uint)(s.MoeIntermediate));
        w.AddUInt32($"{arch}.expert_shared_feed_forward_length", (uint)(s.SharedIntermediate));
        if (includeMtp)
            w.AddUInt32($"{arch}.nextn_predict_layers", 1);
        w.AddUInt32($"{arch}.ssm.conv_kernel", (uint)(s.DConv));
        w.AddUInt32($"{arch}.ssm.state_size", (uint)(s.DState));
        w.AddUInt32($"{arch}.ssm.group_count", (uint)(s.NKHead));
        w.AddUInt32($"{arch}.ssm.time_step_rank", (uint)(s.NVHead));
        w.AddUInt32($"{arch}.ssm.inner_size", (uint)(s.DState * s.NVHead));
        w.AddUInt32($"{arch}.full_attention_interval", (uint)(s.FullAttnInterval));
        w.AddUInt32($"{arch}.rope.dimension_count", (uint)(s.RopeDim));

        w.AddUInt32($"{arch}.hyper_connection.count", (uint)(s.HcCount));
        w.AddUInt32($"{arch}.hyper_connection.low_rank", (uint)(s.HcLowRank));

        w.AddUInt32($"{arch}.attention.indexer.head_count", (uint)(s.IndexerHeads));
        w.AddUInt32($"{arch}.attention.indexer.key_length", (uint)(s.IndexerKeyLength));
        w.AddUInt32($"{arch}.attention.indexer.top_k", (uint)(s.IndexerTopK));
        var ratios = new int[blocks];
        for (int i = 0; i < blocks; i++)
            ratios[i] = i >= s.TrunkLayers || (i + 1) % s.FullAttnInterval == 0 ? s.CompressRatio : 0;
        w.AddInt32Array($"{arch}.attention.compress_ratios", ratios);

        w.AddInt32Array($"{arch}.ple.layers", [s.PleLayer]);
        w.AddUInt32($"{arch}.ple.ngram_size", (uint)(s.PleNgram));
        w.AddUInt32($"{arch}.ple.heads_per_ngram", (uint)(s.PleHeadsPerNgram));
        w.AddUInt32($"{arch}.ple.conv_kernel", (uint)(s.PleConvKernel));
        w.AddUInt32($"{arch}.ple.eos_token_id", (uint)(s.PleEosTokenId));
        w.AddUInt32($"{arch}.embedding_length_per_layer_input", (uint)(s.PleRowDim));
        w.AddUInt64Array($"{arch}.ple.layer_multipliers", s.PleMultipliers);
        w.AddUInt64Array($"{arch}.ple.head_offsets", s.PleHeadOffsets);
        w.AddUInt64Array($"{arch}.ple.head_vocab_sizes", s.PleHeadVocabSizes);
        w.AddUInt32($"{arch}.ple.image_token_id", (uint)(s.PleImageTokenId));

        AddTokenizer(s, w);
    }

    private static void AddTokenizer(Shape s, GgufWriter w)
    {
        w.AddString("tokenizer.ggml.model", "llama");
        var tokens = new string[s.VocabSize];
        var scores = new float[s.VocabSize];
        var types = new int[s.VocabSize];
        for (int i = 0; i < s.VocabSize; i++)
        {
            tokens[i] = i switch { 0 => "<unk>", 1 => "<bos>", 2 => "<eos>", 3 => "<image>", _ => $"tok{i}" };
            types[i] = i switch { 0 => 2, 1 or 2 => 3, _ => 1 };
        }
        w.AddStringArray("tokenizer.ggml.tokens", tokens);
        w.AddFloat32Array("tokenizer.ggml.scores", scores);
        w.AddInt32Array("tokenizer.ggml.token_type", types);
        w.AddUInt32("tokenizer.ggml.bos_token_id", 1);
        w.AddUInt32("tokenizer.ggml.eos_token_id", 2);
        w.AddUInt32("tokenizer.ggml.unknown_token_id", 0);
    }

    // ───────────────────────────── tensors ─────────────────────────────

    private static List<Tensor> BuildTensors(Shape s, uint seed, bool includeMtp, int numKvHeads)
    {
        var rng = new SyntheticGemma4Gguf.Xorshift(seed);
        var list = new List<Tensor>();
        int hcDim = s.HcCount * s.HiddenSize;

        Matrix(list, rng, Qwen4ExpTensors.TokenEmbd, s.HiddenSize, s.VocabSize);
        Matrix(list, rng, Qwen4ExpTensors.Output, s.HiddenSize, s.VocabSize);
        Norm(list, rng, Qwen4ExpTensors.OutputHcNorm, hcDim);
        Matrix(list, rng, Qwen4ExpTensors.OutputHcDown, hcDim, s.HcLowRank);
        Matrix(list, rng, Qwen4ExpTensors.OutputHcUp, s.HcLowRank, hcDim);
        Matrix(list, rng, Qwen4ExpTensors.PerLayerTokenEmbd, s.PleRowDim, s.PleTableRows);

        for (int il = 0; il < s.TrunkLayers; il++)
        {
            bool attention = (il + 1) % s.FullAttnInterval == 0;
            AddBlock(s, list, rng, il, attention, hasPle: il == s.PleLayer, numKvHeads);
        }

        if (includeMtp)
            AddMtpBlock(s, list, rng, numKvHeads);

        return list;
    }

    private static void AddMtpBlock(Shape s, List<Tensor> list, SyntheticGemma4Gguf.Xorshift rng, int numKvHeads)
    {
        int hcDim = s.HcCount * s.HiddenSize;
        int il = s.TrunkLayers;
        AddBlock(s, list, rng, il, attention: true, hasPle: false, numKvHeads);
        Matrix(list, rng, Qwen4ExpTensors.Block(il, Qwen4ExpTensors.Suffix.NextnEhProj), 2 * s.HiddenSize, s.HiddenSize);
        Norm(list, rng, Qwen4ExpTensors.Block(il, Qwen4ExpTensors.Suffix.NextnEnorm), s.HiddenSize);
        Norm(list, rng, Qwen4ExpTensors.Block(il, Qwen4ExpTensors.Suffix.NextnHnorm), hcDim);
        Norm(list, rng, Qwen4ExpTensors.Block(il, Qwen4ExpTensors.Suffix.NextnHcHeadNorm), hcDim);
        Matrix(list, rng, Qwen4ExpTensors.Block(il, Qwen4ExpTensors.Suffix.NextnHcHeadDown), hcDim, s.HcLowRank);
        Matrix(list, rng, Qwen4ExpTensors.Block(il, Qwen4ExpTensors.Suffix.NextnHcHeadUp), s.HcLowRank, hcDim);
    }

    /// <summary>
    /// Builds a STANDALONE MTP-head file shaped like the released <c>mtp-*.gguf</c> (issue #820): <c>block_count</c> 5, <c>nextn_predict_layers</c> 1,
    /// its own <c>token_embd</c> / <c>output</c> and ONLY the <c>blk.4.*</c> QSA + MoE block with its <c>nextn.*</c> tensors (no trunk blocks, no head
    /// mixer, no n-gram table). Pair it with <see cref="Build"/> (<c>includeMtp: false</c>) as the trunk.
    /// </summary>
    /// <param name="seed">PRNG seed (use a different one from the trunk's so the head is not accidentally the trunk).</param>
    /// <param name="numKvHeads">KV heads of the head's attention layer.</param>
    public static byte[] BuildMtpOnly(uint seed = 0xBEEF01u, int numKvHeads = NumKvHeads)
    {
        var s = Shape.Tiny;
        var w = new GgufWriter();
        WriteMetadata(s, w, includeMtp: true, numKvHeads);
        var rng = new SyntheticGemma4Gguf.Xorshift(seed);
        var list = new List<Tensor>();
        Matrix(list, rng, Qwen4ExpTensors.TokenEmbd, s.HiddenSize, s.VocabSize);
        Matrix(list, rng, Qwen4ExpTensors.Output, s.HiddenSize, s.VocabSize);
        AddMtpBlock(s, list, rng, numKvHeads);
        foreach (var t in list)
            w.AddTensor(t.Name, t.Dims, (uint)QuantizationType.F32, t.Data);
        return w.Build();
    }

    /// <summary>Writes <see cref="BuildMtpOnly"/> to <paramref name="path"/>.</summary>
    public static string WriteMtpOnly(string path, uint seed = 0xBEEF01u, int numKvHeads = NumKvHeads)
    {
        File.WriteAllBytes(path, BuildMtpOnly(seed, numKvHeads));
        return path;
    }

    private static void AddBlock(Shape s, List<Tensor> t, SyntheticGemma4Gguf.Xorshift rng, int il, bool attention, bool hasPle, int numKvHeads)
    {
        int hcDim = s.HcCount * s.HiddenSize;
        string B(string suffix) => Qwen4ExpTensors.Block(il, suffix);

        foreach (var (norm, down, up, inject) in new[]
        {
            (Qwen4ExpTensors.Suffix.HcAttnNorm, Qwen4ExpTensors.Suffix.HcAttnDown, Qwen4ExpTensors.Suffix.HcAttnUp, Qwen4ExpTensors.Suffix.HcAttnInject),
            (Qwen4ExpTensors.Suffix.HcFfnNorm, Qwen4ExpTensors.Suffix.HcFfnDown, Qwen4ExpTensors.Suffix.HcFfnUp, Qwen4ExpTensors.Suffix.HcFfnInject),
        })
        {
            Norm(t, rng, B(norm), hcDim);
            Matrix(t, rng, B(down), hcDim, s.HcLowRank);
            Matrix(t, rng, B(up), s.HcLowRank, hcDim);
            Matrix(t, rng, B(inject), hcDim, s.HcCount);
        }

        if (attention)
        {
            Matrix(t, rng, B(Qwen4ExpTensors.Suffix.AttnQ), s.HiddenSize, s.NumHeads * s.HeadDim * 2);
            Matrix(t, rng, B(Qwen4ExpTensors.Suffix.AttnK), s.HiddenSize, numKvHeads * s.HeadDim);
            Matrix(t, rng, B(Qwen4ExpTensors.Suffix.AttnV), s.HiddenSize, numKvHeads * s.HeadDim);
            Matrix(t, rng, B(Qwen4ExpTensors.Suffix.AttnOutput), s.NumHeads * s.HeadDim, s.HiddenSize);
            Norm(t, rng, B(Qwen4ExpTensors.Suffix.AttnQNorm), s.HeadDim);
            Norm(t, rng, B(Qwen4ExpTensors.Suffix.AttnKNorm), s.HeadDim);
            Matrix(t, rng, B(Qwen4ExpTensors.Suffix.IndexerQProj), s.HiddenSize, s.IndexerHeads * s.IndexerKeyLength);
            Matrix(t, rng, B(Qwen4ExpTensors.Suffix.IndexerKProj), s.HiddenSize, s.IndexerKeyLength);
            Norm(t, rng, B(Qwen4ExpTensors.Suffix.IndexerQNorm), s.IndexerKeyLength);
            Norm(t, rng, B(Qwen4ExpTensors.Suffix.IndexerKNorm), s.IndexerKeyLength);
        }
        else
        {
            int valueDim = s.DState * s.NVHead;
            int convDim = 2 * s.DState * s.NKHead + valueDim;
            Matrix(t, rng, B(Qwen4ExpTensors.Suffix.AttnQkv), s.HiddenSize, convDim);
            Matrix(t, rng, B(Qwen4ExpTensors.Suffix.AttnGate), s.HiddenSize, valueDim);
            Matrix(t, rng, B(Qwen4ExpTensors.Suffix.SsmConv1d), s.DConv, convDim);
            Vector(t, rng, B(Qwen4ExpTensors.Suffix.SsmDtBias), s.NVHead, 0.1f, offset: 0f);
            Vector(t, rng, B(Qwen4ExpTensors.Suffix.SsmA), s.NVHead, 0.25f, offset: -0.5f); // decay base must be negative
            Matrix(t, rng, B(Qwen4ExpTensors.Suffix.SsmBeta), s.HiddenSize, s.NVHead);
            Matrix(t, rng, B(Qwen4ExpTensors.Suffix.SsmAlpha), s.HiddenSize, s.NVHead);
            Norm(t, rng, B(Qwen4ExpTensors.Suffix.SsmNorm), s.DState);
            Matrix(t, rng, B(Qwen4ExpTensors.Suffix.SsmOut), valueDim, s.HiddenSize);
        }

        if (hasPle)
        {
            Matrix(t, rng, B(Qwen4ExpTensors.Suffix.PleKey), s.HiddenSize, hcDim);
            Matrix(t, rng, B(Qwen4ExpTensors.Suffix.PleValue), s.HiddenSize, s.HiddenSize);
            Norm(t, rng, B(Qwen4ExpTensors.Suffix.PleNormKey), hcDim);
            Norm(t, rng, B(Qwen4ExpTensors.Suffix.PleNormQuery), hcDim);
            Norm(t, rng, B(Qwen4ExpTensors.Suffix.PleNormConv), hcDim);
            Matrix(t, rng, B(Qwen4ExpTensors.Suffix.PleConv1d), s.PleConvKernel, hcDim);
        }

        Matrix(t, rng, B(Qwen4ExpTensors.Suffix.FfnGateInp), s.HiddenSize, s.NumExperts);
        Bank(s, t, rng, B(Qwen4ExpTensors.Suffix.FfnDownExps), s.MoeIntermediate, s.HiddenSize);
        Bank(s, t, rng, B(Qwen4ExpTensors.Suffix.FfnGateExps), s.HiddenSize, s.MoeIntermediate);
        Bank(s, t, rng, B(Qwen4ExpTensors.Suffix.FfnUpExps), s.HiddenSize, s.MoeIntermediate);
        Vector(t, rng, B(Qwen4ExpTensors.Suffix.FfnGateInpShexp), s.HiddenSize, 0.05f, offset: 0f);
        Matrix(t, rng, B(Qwen4ExpTensors.Suffix.FfnGateShexp), s.HiddenSize, s.SharedIntermediate);
        Matrix(t, rng, B(Qwen4ExpTensors.Suffix.FfnUpShexp), s.HiddenSize, s.SharedIntermediate);
        Matrix(t, rng, B(Qwen4ExpTensors.Suffix.FfnDownShexp), s.SharedIntermediate, s.HiddenSize);
    }

    private static void Matrix(List<Tensor> t, SyntheticGemma4Gguf.Xorshift rng, string name, int ne0, int ne1)
        => Add(t, name, [ne0, ne1], Fill(rng, (long)ne0 * ne1, 0.05f, 0f));

    private static void Bank(Shape s, List<Tensor> t, SyntheticGemma4Gguf.Xorshift rng, string name, int ne0, int ne1)
        => Add(t, name, [ne0, ne1, s.NumExperts], Fill(rng, (long)ne0 * ne1 * s.NumExperts, 0.05f, 0f));

    private static void Vector(List<Tensor> t, SyntheticGemma4Gguf.Xorshift rng, string name, int n, float scale, float offset)
        => Add(t, name, [n], Fill(rng, n, scale, offset));

    /// <summary>Norm gammas: small values (values are irrelevant to the config / contract tests).</summary>
    private static void Norm(List<Tensor> t, SyntheticGemma4Gguf.Xorshift rng, string name, int n)
        => Add(t, name, [n], Fill(rng, n, 0.05f, 0f));

    private static float[] Fill(SyntheticGemma4Gguf.Xorshift rng, long count, float scale, float offset)
    {
        var f = new float[count];
        for (long i = 0; i < f.LongLength; i++) f[i] = offset + rng.NextSigned(scale);
        return f;
    }

    private static void Add(List<Tensor> t, string name, int[] dims, float[] values)
        => t.Add(new Tensor(name, dims, MemoryMarshal.AsBytes(values.AsSpan()).ToArray()));
}
