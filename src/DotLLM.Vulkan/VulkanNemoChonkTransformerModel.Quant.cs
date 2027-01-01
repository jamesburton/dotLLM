using DotLLM.Core.Configuration;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Weight types of the nemochonk Vulkan forward beyond MXFP4 / Q8_0 (#2525): the K-quant, IQ-codebook and BF16 tensors of the unsloth UD files, every one
/// read in place from the GGUF blob (decoded in registers inside the kernel that consumes it; CLAUDE.md precision rule 2, nothing is widened into a stored
/// copy). A type is accepted per ROLE, and only where that role has a kernel: the pre-scan refuses anything else by role, type, count and first tensor name.
/// </summary>
public sealed unsafe partial class VulkanNemoChonkTransformerModel
{
    /// <summary>What a trunk tensor is used as, which decides the kernels that read it.</summary>
    internal enum WeightRole
    {
        /// <summary>A projection read by the GEMV / dense GEMM: attention, SSM, indexer, latent, shared-expert and dense-FFN matrices and the output head.</summary>
        Dense,
        /// <summary>The token embedding table (row gather).</summary>
        Embedding,
        /// <summary>A routed-expert bank (<c>ffn_up_exps</c> / <c>ffn_down_exps</c>).</summary>
        Expert,
        /// <summary>Everything else (norms, hyper-connection weights, the router, SSM constants): the contract keeps it F32.</summary>
        Other,
    }

    private static readonly string[] s_denseSuffixes =
    [
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight", ".attn_gate.weight", ".ssm_alpha.weight", ".ssm_beta.weight",
        ".indexer.attn_q_b.weight", ".indexer.attn_k.weight", ".indexer.proj.weight", ".ffn_up.weight", ".ffn_down.weight",
        ".ffn_latent_down.weight", ".ffn_latent_up.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
    ];

    /// <summary>The role of a trunk tensor, by name.</summary>
    internal static WeightRole RoleOf(string name)
    {
        if (name == "token_embd.weight") return WeightRole.Embedding;
        if (name == "output.weight") return WeightRole.Dense;
        if (name.EndsWith(".ffn_up_exps.weight", StringComparison.Ordinal) || name.EndsWith(".ffn_down_exps.weight", StringComparison.Ordinal)) return WeightRole.Expert;
        foreach (string s in s_denseSuffixes)
            if (name.EndsWith(s, StringComparison.Ordinal)) return WeightRole.Dense;
        return WeightRole.Other;
    }

    /// <summary>Quantized types the dense GEMV reads in place (F32 is added where the model declares it or a test allows it).</summary>
    internal static readonly QuantizationType[] DenseTypes =
        [QuantizationType.Q8_0, QuantizationType.Q6_K, QuantizationType.Q5_K, QuantizationType.Q4_K, QuantizationType.IQ4_XS, QuantizationType.BF16];

    /// <summary>Types the embedding gather reads in place.</summary>
    internal static readonly QuantizationType[] EmbeddingTypes =
        [QuantizationType.Q8_0, QuantizationType.Q6_K, QuantizationType.Q5_K, QuantizationType.Q4_K, QuantizationType.BF16];

    /// <summary>Types the routed-expert kernels read in place.</summary>
    internal static readonly QuantizationType[] ExpertTypes =
    [
        QuantizationType.MXFP4, QuantizationType.Q8_0, QuantizationType.Q3_K, QuantizationType.Q2_K, QuantizationType.IQ3_S, QuantizationType.IQ3_XXS,
        QuantizationType.IQ2_S, QuantizationType.IQ2_XS, QuantizationType.IQ2_XXS, QuantizationType.IQ1_S,
    ];

    /// <summary>True when the role has an in-place kernel for the type. F32 passes for the dense and other roles (the per-tensor checks decide where it is declared).</summary>
    internal static bool RoleReads(WeightRole role, QuantizationType qt) => role switch
    {
        WeightRole.Dense => qt == QuantizationType.F32 || Array.IndexOf(DenseTypes, qt) >= 0,
        WeightRole.Embedding => Array.IndexOf(EmbeddingTypes, qt) >= 0,
        WeightRole.Expert => Array.IndexOf(ExpertTypes, qt) >= 0,
        _ => qt == QuantizationType.F32,
    };

    /// <summary>The input-width multiple a type's kernel needs (one whole block per step: 256 for the super-block types, 32 for Q8_0 / MXFP4, 8 otherwise).</summary>
    internal static int InputMultiple(QuantizationType qt) => qt switch
    {
        QuantizationType.Q8_0 or QuantizationType.MXFP4 => 32,
        QuantizationType.F32 or QuantizationType.BF16 => 8,
        _ => 256,
    };

    /// <summary>The shader-name suffix of a weight type (<c>nemochonk_moe_up_iq3_s</c>, <c>nemochonk_embed_q5_k</c>, ...).</summary>
    private static string WtName(QuantizationType qt) => qt switch
    {
        QuantizationType.MXFP4 => "mxfp4", QuantizationType.Q8_0 => "q8_0", QuantizationType.Q6_K => "q6_k", QuantizationType.Q5_K => "q5_k",
        QuantizationType.Q4_K => "q4_k", QuantizationType.Q3_K => "q3_k", QuantizationType.Q2_K => "q2_k", QuantizationType.BF16 => "bf16",
        QuantizationType.IQ4_XS => "iq4_xs", QuantizationType.IQ3_S => "iq3_s", QuantizationType.IQ3_XXS => "iq3_xxs", QuantizationType.IQ2_S => "iq2_s",
        QuantizationType.IQ2_XS => "iq2_xs", QuantizationType.IQ2_XXS => "iq2_xxs", QuantizationType.IQ1_S => "iq1_s",
        _ => throw new NotSupportedException($"nemochonk Vulkan forward has no kernel for {qt}."),
    };

    /// <summary>True for the types decoded by <c>nemochonk_wdot_kq.glsl</c> in the given role (they take the <c>KQ_MUT</c> specialization constant).</summary>
    private static bool IsKq(QuantizationType qt) => qt is not (QuantizationType.MXFP4 or QuantizationType.Q8_0 or QuantizationType.F32 or QuantizationType.Q6_K or QuantizationType.BF16);

    private Iq1Codebooks? _iq1;
    private Iq2Codebooks? _iq2;
    private Iq3Codebooks? _iq3;

    /// <summary>The codebook table a type's kernel binds after its ordinary buffers (the CPU decoder's own bytes, uploaded once), or null for the types without one.</summary>
    private VulkanDevice.Buffer? Grid(QuantizationType qt) => qt switch
    {
        QuantizationType.IQ3_XXS => (_iq3 ??= Iq3Codebooks.Create(_device)).Iq3XxsGrid,
        QuantizationType.IQ3_S => (_iq3 ??= Iq3Codebooks.Create(_device)).Iq3SGrid,
        QuantizationType.IQ2_XXS => (_iq2 ??= Iq2Codebooks.Create(_device)).Iq2XxsGrid,
        QuantizationType.IQ2_XS => (_iq2 ??= Iq2Codebooks.Create(_device)).Iq2XsGrid,
        QuantizationType.IQ2_S => (_iq2 ??= Iq2Codebooks.Create(_device)).Iq2SGrid,
        QuantizationType.IQ1_S => (_iq1 ??= Iq1Codebooks.Create(_device)).Iq1SGrid,
        _ => null,
    };

    private void DisposeCodebooks() { _iq1?.Dispose(); _iq2?.Dispose(); _iq3?.Dispose(); }

    /// <summary>Specialization constant 7 of the kernels that read <paramref name="w"/>: MX_MUT (MXFP4), Q8_MUT (Q8_0 banks) or KQ_MUT (the #2525 types). 0 in production.</summary>
    private uint WeightMutant(Mat w) => w.Qt switch
    {
        QuantizationType.MXFP4 => Mutant switch { NemoChonkVkMutant.Mxfp4NibbleSwap => 1u, NemoChonkVkMutant.Mxfp4ScaleOffByOne => 2u, NemoChonkVkMutant.Mxfp4DecDropLastBlock => 3u,
            NemoChonkVkMutant.Mxfp4DecIgnoreSlotWeight => 4u, NemoChonkVkMutant.Mxfp4DecNoFunnel => 5u, _ => 0u },
        QuantizationType.Q8_0 => Mutant == NemoChonkVkMutant.Q8ExpertQuadSwap ? 1u : 0u,
        _ when IsKq(w.Qt) => Mutant switch { NemoChonkVkMutant.KqDropLastChunk => 1u, NemoChonkVkMutant.KqSwapQuads => 2u, _ => 0u },
        _ => 0u,
    };

    /// <summary>A routed-expert kernel for <paramref name="bank"/>'s type: <paramref name="stem"/> + the type suffix, one more binding when the type has a codebook.</summary>
    private OlalaKernel ExpertKernel(string stem, Mat bank, int buffers, int pushWords)
        => Kernel(stem + WtName(bank.Qt), buffers + (Grid(bank.Qt) is null ? 0 : 1), pushWords, 0, 0, 0, 0, 0, 0, 0, WeightMutant(bank));

    /// <summary><paramref name="bufs"/> followed by the codebook table of <paramref name="w"/>'s type, when it has one.</summary>
    private VulkanDevice.Buffer[] WithGrid(Mat w, params VulkanDevice.Buffer[] bufs) => Grid(w.Qt) is { } g ? [.. bufs, g] : bufs;

    /// <summary>Tests: how many weight tensors of each type the loaded model reads (evidence of which kernels a forward exercises).</summary>
    internal IReadOnlyDictionary<QuantizationType, int> WeightTypeCounts
    {
        get
        {
            var d = new Dictionary<QuantizationType, int>();
            void Add(Mat? m) { if (m is not null) d[m.Qt] = d.GetValueOrDefault(m.Qt) + 1; }
            Add(_embed); Add(_output);
            foreach (var l in _layers)
                foreach (var m in new[] { l.Q, l.K, l.V, l.Out, l.Gate, l.Alpha, l.Beta, l.IdxQ, l.IdxK, l.IdxProj, l.Up, l.Down, l.LatentDown, l.LatentUp, l.SharedUp, l.SharedDown, l.UpExps, l.DownExps })
                    Add(m);
            return d;
        }
    }
}
