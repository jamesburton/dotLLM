namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Picks the grouped MoE MMQ shader form (#2486): the llama.cpp mul_mmq layout (<c>moe_grouped_matmul_{q4_k,q5_k,q6_k}_mmq_l128_n{16,32}</c>,
/// the grouped port of #2480's <c>matmul_q4_k_mmq_l128</c>) or the shipped 16x16-thread form. The l128 form is the default on Intel,
/// where the shipped form compiles at SIMD8 with ~1.2 KB of spill and the l128 split measured 2.1-2.9x faster on Qwen4-35B-A3B's
/// expert shapes (Meteor Lake Arc). Elsewhere the shipped form stays. <see cref="EnvVar"/> = 1 / 0 overrides in both directions.
/// The 64-row tile has no l128 twin and always keeps the shipped form. Q6_K gains a 16-row twin only through this form.
/// </summary>
internal static class GroupedMmqL128Policy
{
    /// <summary>1 = l128 form, 0 = shipped form, unset or anything else = the vendor default (on for Intel).</summary>
    public const string EnvVar = "DOTLLM_VULKAN_GROUPED_MMQ_L128";

    private const uint IntelVendorId = 0x8086;
    private static int _logged;

    /// <summary>Pure decision, for tests: <paramref name="env"/> "1" / "0" wins, otherwise Intel.</summary>
    public static bool Resolve(string? env, uint vendorId) => env switch
    {
        "1" => true,
        "0" => false,
        _ => vendorId == IntelVendorId,
    };

    /// <summary>The l128 SPIR-V base name for <paramref name="q"/> / <paramref name="tileN"/>, or null when the shipped form applies.</summary>
    public static string? L128Name(MoeGroupedKQuant q, int tileN) => (q, tileN) switch
    {
        (MoeGroupedKQuant.Q4_K, 16) => "moe_grouped_matmul_q4_k_mmq_l128_n16.spv",
        (MoeGroupedKQuant.Q4_K, 32) => "moe_grouped_matmul_q4_k_mmq_l128_n32.spv",
        (MoeGroupedKQuant.Q5_K, 16) => "moe_grouped_matmul_q5_k_mmq_l128_n16.spv",
        (MoeGroupedKQuant.Q5_K, 32) => "moe_grouped_matmul_q5_k_mmq_l128_n32.spv",
        (MoeGroupedKQuant.Q6_K, 16) => "moe_grouped_matmul_q6_k_mmq_l128_n16.spv",
        (MoeGroupedKQuant.Q6_K, 32) => "moe_grouped_matmul_q6_k_mmq_l128_n32.spv",
        _ => null,
    };

    /// <summary>Whether <see cref="Select"/> would load the l128 form for <paramref name="q"/> / <paramref name="tileN"/> on this device.</summary>
    public static bool SelectsL128(VulkanDevice device, string spvDir, MoeGroupedKQuant q, int tileN)
        => SelectsL128(Environment.GetEnvironmentVariable(EnvVar), device.VendorId, spvDir, q, tileN);

    /// <summary>Device-free seam of <see cref="SelectsL128(VulkanDevice, string, MoeGroupedKQuant, int)"/>: the env value and vendor id are passed in (tests).</summary>
    public static bool SelectsL128(string? env, uint vendorId, string spvDir, MoeGroupedKQuant q, int tileN)
        => L128Name(q, tileN) is { } name && Resolve(env, vendorId) && File.Exists(Path.Combine(spvDir, name));

    /// <summary>Device-free seam of <see cref="Select"/> without the log line: the file a variant loads for this env value and vendor id.</summary>
    public static string Choose(string? env, uint vendorId, string spvDir, MoeGroupedKQuant q, int tileN, string shippedName)
        => SelectsL128(env, vendorId, spvDir, q, tileN) ? L128Name(q, tileN)! : shippedName;

    /// <summary>
    /// The file to load for a grouped MMQ variant: the l128 form when the policy selects it and its SPIR-V exists, else
    /// <paramref name="shippedName"/>. Logs the first l128 choice per process.
    /// </summary>
    public static string Select(VulkanDevice device, string spvDir, MoeGroupedKQuant q, int tileN, string shippedName)
    {
        if (!SelectsL128(device, spvDir, q, tileN)) return shippedName;
        string name = L128Name(q, tileN)!;
        if (Interlocked.Exchange(ref _logged, 1) == 0)
            Console.Error.WriteLine($"[vulkan] grouped MoE MMQ (Q4_K/Q5_K/Q6_K, 16/32-row tiles): l128 form (vendor 0x{device.VendorId:X4}; {EnvVar}=0/1 overrides)");
        return name;
    }
}
