using System.Text.Json.Serialization;

namespace DotLLM.Server.Models;

// ─────────────────────────────── settings (#454) ───────────────────────────────

/// <summary>
/// Runtime settings body, returned by <c>GET /v1/settings</c> and echoed by
/// <c>PUT /v1/settings</c>. Deliberately separate from <c>/v1/config</c>, which covers
/// <i>sampling</i> defaults only.
/// </summary>
public sealed record SettingsDto
{
    /// <summary>Server-wide default idle-unload duration. 0 = unload after each use. Negative = never.</summary>
    [JsonPropertyName("keep_alive_seconds")]
    public double KeepAliveSeconds { get; init; }

    /// <summary>Maximum models resident at once, counting the active one.</summary>
    [JsonPropertyName("max_resident_models")]
    public int MaxResidentModels { get; init; }

    /// <summary>Total byte budget across all resident models. 0 = unlimited.</summary>
    [JsonPropertyName("resident_memory_budget_bytes")]
    public long ResidentMemoryBudgetBytes { get; init; }

    /// <summary>Interval between idle-unload sweeps, in seconds.</summary>
    [JsonPropertyName("idle_sweep_interval_seconds")]
    public double IdleSweepIntervalSeconds { get; init; }

    /// <summary>Whether the #454 model-admin write routes are enabled. Read-only (startup flag).</summary>
    [JsonPropertyName("model_admin_api_enabled")]
    public bool ModelAdminApiEnabled { get; init; }

    /// <summary>Whether the LoRA admin write routes are enabled. Read-only (startup flag).</summary>
    [JsonPropertyName("lora_admin_api_enabled")]
    public bool LoraAdminApiEnabled { get; init; }

    /// <summary>Model keys currently disabled via <c>POST /v1/models/disable</c>.</summary>
    [JsonPropertyName("disabled_models")]
    public string[] DisabledModels { get; init; } = [];
}

/// <summary>
/// Partial update body for <c>PUT /v1/settings</c>. Every field is optional; only the fields
/// present in the JSON are applied.
/// </summary>
public sealed record SettingsUpdateRequest
{
    [JsonPropertyName("keep_alive_seconds")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? KeepAliveSeconds { get; init; }

    [JsonPropertyName("max_resident_models")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? MaxResidentModels { get; init; }

    [JsonPropertyName("resident_memory_budget_bytes")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? ResidentMemoryBudgetBytes { get; init; }

    [JsonPropertyName("idle_sweep_interval_seconds")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? IdleSweepIntervalSeconds { get; init; }
}

/// <summary>
/// Result of <c>PUT /v1/settings</c>: the settings after the update, which fields were applied
/// live, which would need a restart, and any models evicted as a side effect of a tightened
/// residency budget.
/// </summary>
public sealed record SettingsUpdateResponse
{
    [JsonPropertyName("settings")]
    public required SettingsDto Settings { get; init; }

    /// <summary>Field names that took effect immediately.</summary>
    [JsonPropertyName("applied")]
    public string[] Applied { get; init; } = [];

    /// <summary>Field names that were accepted but need a server restart to take effect.</summary>
    [JsonPropertyName("restart_required")]
    public string[] RestartRequired { get; init; } = [];

    /// <summary>Model keys evicted right away because the new budget no longer fits them.</summary>
    [JsonPropertyName("evicted")]
    public string[] Evicted { get; init; } = [];
}

// ─────────────────────────── unload / enable / disable ─────────────────────────

/// <summary>Request body for <c>POST /v1/models/unload</c>.</summary>
public sealed record ModelUnloadRequest
{
    /// <summary>Model key to unload. Omit to unload the currently-active model.</summary>
    [JsonPropertyName("model")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Model { get; init; }

    /// <summary>When true, unload every resident model (active + stashed). Overrides <see cref="Model"/>.</summary>
    [JsonPropertyName("all")]
    public bool All { get; init; }
}

/// <summary>Response for <c>POST /v1/models/unload</c>.</summary>
public sealed record ModelUnloadResponse
{
    /// <summary><c>unloaded</c>, or <c>not_resident</c> when nothing matched.</summary>
    [JsonPropertyName("status")]
    public required string Status { get; init; }

    /// <summary>Model keys actually unloaded.</summary>
    [JsonPropertyName("unloaded")]
    public string[] Unloaded { get; init; } = [];
}

/// <summary>Request body for <c>POST /v1/models/enable</c> and <c>POST /v1/models/disable</c>.</summary>
public sealed record ModelEnableRequest
{
    /// <summary>Model key (the id reported by <c>GET /v1/models</c>).</summary>
    [JsonPropertyName("model")]
    public required string Model { get; init; }
}

/// <summary>Response for the enable/disable routes.</summary>
public sealed record ModelEnableResponse
{
    [JsonPropertyName("model")]
    public required string Model { get; init; }

    /// <summary>Whether the model is loadable after this call.</summary>
    [JsonPropertyName("enabled")]
    public bool Enabled { get; init; }

    /// <summary>
    /// True when this model is still the <i>active</i>, serving model even though it was just
    /// disabled. Disabling blocks the next activation; it does not interrupt a loaded model.
    /// </summary>
    [JsonPropertyName("still_loaded")]
    public bool StillLoaded { get; init; }
}

// ──────────────────────────────── devices (#454) ───────────────────────────────

/// <summary>Response for <c>GET /v1/devices</c>.</summary>
public sealed record DeviceListResponse
{
    [JsonPropertyName("backends")]
    public required BackendInfoDto[] Backends { get; init; }

    /// <summary>
    /// (#757) The device string a UI should preselect: the best servable GPU (<c>gpu:N</c> / <c>vulkan</c>, same ordering as
    /// <c>--device auto</c>), or <c>cpu</c> only when no GPU is servable. Optionally sized to a model via <c>?model_bytes=</c>.
    /// </summary>
    [JsonPropertyName("recommended_device")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RecommendedDevice { get; init; }
}

/// <summary>One compute backend and the devices it can enumerate.</summary>
public sealed record BackendInfoDto
{
    /// <summary><c>cpu</c>, <c>cuda</c> or <c>vulkan</c>.</summary>
    [JsonPropertyName("name")]
    public required string Name { get; init; }

    /// <summary>Whether the backend's runtime/driver is present on this machine.</summary>
    [JsonPropertyName("available")]
    public bool Available { get; init; }

    /// <summary>Number of devices this backend enumerates (0 when unavailable).</summary>
    [JsonPropertyName("device_count")]
    public int DeviceCount { get; init; }

    /// <summary>
    /// Whether <c>POST /v1/models/load</c> can actually place a model on this backend (Vulkan needs the SPIR-V blobs beside the binary).
    /// </summary>
    [JsonPropertyName("servable")]
    public bool Servable { get; init; }

    /// <summary>Human-readable explanation, present when something is unavailable or unservable.</summary>
    [JsonPropertyName("note")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Note { get; init; }

    [JsonPropertyName("devices")]
    public DeviceInfoDto[] Devices { get; init; } = [];
}

/// <summary>One enumerated device.</summary>
public sealed record DeviceInfoDto
{
    [JsonPropertyName("index")]
    public int Index { get; init; }

    [JsonPropertyName("name")]
    public required string Name { get; init; }

    /// <summary>
    /// The exact string to pass as <c>device</c> on <c>POST /v1/models/load</c> to target this
    /// device, or null when the backend is not servable.
    /// </summary>
    [JsonPropertyName("device_string")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DeviceString { get; init; }

    /// <summary>Total device memory in bytes, when the backend reports it.</summary>
    [JsonPropertyName("total_memory_bytes")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? TotalMemoryBytes { get; init; }

    /// <summary>
    /// Device-wide free memory in bytes right now (all processes), when the backend reports it - CUDA via NVML (#1023). This, not
    /// <see cref="TotalMemoryBytes"/>, decides whether <c>--device auto</c> tries the device.
    /// </summary>
    [JsonPropertyName("free_memory_bytes")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? FreeMemoryBytes { get; init; }

    /// <summary>
    /// Vulkan only: true on the device plain <c>vulkan</c> selects (the process default); absent otherwise. Nullable rather than a
    /// <c>bool</c> with an initializer, per the source-generation rule in CLAUDE.md.
    /// </summary>
    [JsonPropertyName("is_default")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? IsDefault { get; init; }

    /// <summary>CUDA compute capability ("8.6"), CUDA only.</summary>
    [JsonPropertyName("compute_capability")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ComputeCapability { get; init; }

    /// <summary>PCI vendor id (GPU backends), when known. Part of the tuning-result device identity (#1902).</summary>
    [JsonPropertyName("pci_vendor_id")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public uint? PciVendorId { get; init; }

    /// <summary>PCI device id (Vulkan; CUDA through NVML), when known.</summary>
    [JsonPropertyName("pci_device_id")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public uint? PciDeviceId { get; init; }

    /// <summary>Driver version: the raw Vulkan <c>driverVersion</c>, or the NVIDIA driver version from NVML (e.g. <c>566.36</c>).</summary>
    [JsonPropertyName("driver_version")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DriverVersion { get; init; }

    /// <summary>True on an integrated (UMA) GPU, whose memory limit drifts and so stays out of the tuning key (#1902); null when unknown or not integrated.</summary>
    [JsonPropertyName("is_integrated")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? IsIntegrated { get; init; }

    /// <summary>Graphics API version: Vulkan <c>apiVersion</c> as <c>major.minor.patch</c>, or the CUDA version the driver supports (<c>cuDriverGetVersion</c>).</summary>
    [JsonPropertyName("api_version")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ApiVersion { get; init; }

    /// <summary>Vulkan <c>VkDriverId</c> (Vulkan 1.2+), when known.</summary>
    [JsonPropertyName("driver_id")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DriverId { get; init; }

    /// <summary>Vulkan <c>driverInfo</c>: the driver's own version string (Vulkan 1.2+), when known.</summary>
    [JsonPropertyName("driver_info")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DriverInfo { get; init; }
}

// ───────────────────────────────── pull (#454) ─────────────────────────────────

/// <summary>Request body for <c>POST /v1/models/pull</c>.</summary>
public sealed record ModelPullRequest
{
    /// <summary>HuggingFace repo id, e.g. <c>bartowski/Qwen2.5-3B-Instruct-GGUF</c>.</summary>
    [JsonPropertyName("repo_id")]
    public required string RepoId { get; init; }

    /// <summary>File within the repo, e.g. <c>Qwen2.5-3B-Instruct-Q4_K_M.gguf</c>. Required unless <see cref="Variant"/> is set (a variant pins its file).</summary>
    [JsonPropertyName("filename")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Filename { get; init; }

    /// <summary>Git revision. Defaults to <c>main</c>. Not allowed together with <see cref="Variant"/> (a variant pins its revision).</summary>
    [JsonPropertyName("revision")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Revision { get; init; }

    /// <summary>
    /// Variant tag from the model variants index (#2105), e.g. <c>abliterated</c> or <c>abliterated:kelsey</c>. <see cref="RepoId"/> is then the
    /// BASE model repo (optionally narrowed by <see cref="Quant"/>), <see cref="Filename"/> must be omitted, and the pinned file is downloaded
    /// at its pinned revision and sha256-verified. Unknown variant: 400 <c>variant_not_found</c> listing the available ones; never stock.
    /// </summary>
    [JsonPropertyName("variant")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Variant { get; init; }

    /// <summary>Quant / file family of the base to take the variant for (e.g. <c>PQ2_0-mtp</c>); only with <see cref="Variant"/>.</summary>
    [JsonPropertyName("quant")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Quant { get; init; }

    /// <summary>
    /// When true or omitted, the response is an SSE progress stream. When false the call returns
    /// <c>202 Accepted</c> with the job and the caller polls <c>GET /v1/models/pull/{id}</c>.
    /// </summary>
    /// <remarks>
    /// Nullable, with null meaning "stream", rather than a <c>bool</c> defaulting to <c>true</c>:
    /// <see cref="ServerJsonContext"/> is source-generated, and for a type carrying
    /// <c>required</c> members the generated deserializer does <b>not</b> run property
    /// initializers — an omitted <c>stream</c> would silently arrive as <c>false</c>, turning
    /// every default pull into a non-streaming one. Verified, not assumed: see
    /// <c>ModelManagementEndpointsTests.PullRequest_OmittedStream_IsTreatedAsStreaming</c>.
    /// </remarks>
    [JsonPropertyName("stream")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? Stream { get; init; }
}

/// <summary>Observable state of a download job.</summary>
public sealed record ModelPullJobDto
{
    [JsonPropertyName("id")]
    public required string Id { get; init; }

    [JsonPropertyName("repo_id")]
    public required string RepoId { get; init; }

    [JsonPropertyName("filename")]
    public required string Filename { get; init; }

    [JsonPropertyName("revision")]
    public required string Revision { get; init; }

    /// <summary><c>running</c>, <c>completed</c>, <c>failed</c> or <c>cancelled</c>.</summary>
    [JsonPropertyName("status")]
    public required string Status { get; init; }

    [JsonPropertyName("bytes_downloaded")]
    public long BytesDownloaded { get; init; }

    /// <summary>Total size once known; null while the server has not reported a length.</summary>
    [JsonPropertyName("total_bytes")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? TotalBytes { get; init; }

    /// <summary>0–100, null while <see cref="TotalBytes"/> is unknown.</summary>
    [JsonPropertyName("percent")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? Percent { get; init; }

    /// <summary>Failure message, present only when <c>status == "failed"</c>.</summary>
    [JsonPropertyName("error")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Error { get; init; }

    /// <summary>Hub-cache blob path (the single physical copy), set on completion.</summary>
    [JsonPropertyName("blob_path")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? BlobPath { get; init; }

    /// <summary>Hub-cache snapshot path, set on completion.</summary>
    [JsonPropertyName("snapshot_path")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SnapshotPath { get; init; }

    /// <summary>
    /// Path under the models directory that <c>POST /v1/models/load</c> resolves, set on
    /// completion. A hardlink to <see cref="BlobPath"/>, not a second copy.
    /// </summary>
    [JsonPropertyName("model_path")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ModelPath { get; init; }

    /// <summary>The variant tag (<c>abliterated</c>, <c>abliterated:kelsey</c>) when this job pulls a variant (#2105); omitted for a stock pull.</summary>
    [JsonPropertyName("variant")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Variant { get; init; }

    /// <summary>The sha256 the downloaded file was verified against (variant pulls only); set when the job completed, i.e. the check passed.</summary>
    [JsonPropertyName("verified_sha256")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? VerifiedSha256 { get; init; }

    /// <summary>For a base + LoRA adapter variant (#2111): the path of the verified adapter GGUF (the job's own file is the stock base); omitted otherwise.</summary>
    [JsonPropertyName("adapter_path")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? AdapterPath { get; init; }

    /// <summary>The sha256 the adapter was verified against (adapter variants only; set when the job completed).</summary>
    [JsonPropertyName("adapter_sha256")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? AdapterSha256 { get; init; }

    /// <summary>A warning the job raised (a variant pull that moved an older same-size file aside: its path, size and that it is safe to delete); omitted otherwise.</summary>
    [JsonPropertyName("warning")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Warning { get; init; }

    [JsonPropertyName("started_at")]
    public long StartedAt { get; init; }

    [JsonPropertyName("completed_at")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? CompletedAt { get; init; }
}

/// <summary>One entry of the model variants index, as <c>GET /v1/models/variants</c> reports it (#2105).</summary>
public sealed record ModelVariantInfoDto
{
    /// <summary>Base model repo.</summary>
    [JsonPropertyName("base")] public string? Base { get; init; }
    /// <summary>Quant / file family of the base.</summary>
    [JsonPropertyName("quant")] public string? Quant { get; init; }
    /// <summary>Variant tag, as passed to <c>--variant</c> / the pull request's <c>variant</c>: <c>tag</c> or <c>tag:source</c>.</summary>
    [JsonPropertyName("variant")] public string? Variant { get; init; }
    /// <summary>Repo the file comes from.</summary>
    [JsonPropertyName("repo")] public string? Repo { get; init; }
    /// <summary>Pinned file name.</summary>
    [JsonPropertyName("file")] public string? File { get; init; }
    /// <summary>Pinned revision.</summary>
    [JsonPropertyName("revision")] public string? Revision { get; init; }
    /// <summary>Pinned sha256.</summary>
    [JsonPropertyName("sha256")] public string? Sha256 { get; init; }
    /// <summary>Size in bytes when known.</summary>
    [JsonPropertyName("size_bytes")] [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public long? SizeBytes { get; init; }
    /// <summary>Licence.</summary>
    [JsonPropertyName("license")] public string? License { get; init; }
    /// <summary>Notes.</summary>
    [JsonPropertyName("notes")] [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? Notes { get; init; }
    /// <summary>Warning flags (e.g. <c>empty-greedy-replies</c>).</summary>
    [JsonPropertyName("flags")] public string[]? Flags { get; init; }
    /// <summary>True when a sha256-verified copy is already on disk (for an adapter variant: the stock base AND the adapter).</summary>
    [JsonPropertyName("downloaded")] public bool? Downloaded { get; init; }
    /// <summary>
    /// For a "base + LoRA adapter" variant (#2111): the adapter pin. <see cref="Repo"/>, <see cref="File"/>, <see cref="Revision"/> and
    /// <see cref="Sha256"/> then describe the stock BASE file; the adapter is applied at runtime and never merged. Omitted for a whole-file variant.
    /// </summary>
    [JsonPropertyName("adapter")] [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public ModelVariantAdapterInfoDto? Adapter { get; init; }
}

/// <summary>The adapter pin of a "base + LoRA adapter" entry of <c>GET /v1/models/variants</c> (#2111).</summary>
public sealed record ModelVariantAdapterInfoDto
{
    /// <summary>Adapter repo.</summary>
    [JsonPropertyName("repo")] public string? Repo { get; init; }
    /// <summary>Adapter file.</summary>
    [JsonPropertyName("file")] public string? File { get; init; }
    /// <summary>Pinned adapter revision.</summary>
    [JsonPropertyName("revision")] public string? Revision { get; init; }
    /// <summary>Pinned adapter sha256.</summary>
    [JsonPropertyName("sha256")] public string? Sha256 { get; init; }
    /// <summary>Adapter size in bytes when known.</summary>
    [JsonPropertyName("size_bytes")] [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public long? SizeBytes { get; init; }
    /// <summary>Adapter licence.</summary>
    [JsonPropertyName("license")] public string? License { get; init; }
    /// <summary>Default scale applied on top of the adapter's own alpha/rank scale.</summary>
    [JsonPropertyName("scale")] public double? Scale { get; init; }
    /// <summary>The model id this variant is served and requested as (the stock base's id plus the variant suffix).</summary>
    [JsonPropertyName("model_id")] public string? ModelId { get; init; }
}

/// <summary>Response for <c>GET /v1/models/variants</c>.</summary>
public sealed record ModelVariantListResponse
{
    /// <summary>The index entries (for <c>?base=</c> only that base), preferred first.</summary>
    [JsonPropertyName("variants")] public ModelVariantInfoDto[]? Variants { get; init; }
}

/// <summary>Response for <c>GET /v1/models/pull</c>.</summary>
public sealed record ModelPullJobListResponse
{
    [JsonPropertyName("jobs")]
    public required ModelPullJobDto[] Jobs { get; init; }
}
