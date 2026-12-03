using System.Text;
using System.Text.Json;
using DotLLM.HuggingFace;
using DotLLM.Server.Models;

namespace DotLLM.Server.Endpoints;

/// <summary>
/// Model lifecycle endpoints.
/// <list type="bullet">
///   <item><c>GET  /v1/models/available</c> — list locally downloaded models (ungated).</item>
///   <item><c>POST /v1/models/load</c> — hot-swap the loaded model.</item>
///   <item><c>POST /v1/models/unload</c> — explicitly unload one or all resident models (#454, gated).</item>
///   <item><c>POST /v1/models/enable</c> / <c>/v1/models/disable</c> — curate what is loadable (#454, gated).</item>
///   <item><c>POST /v1/models/pull</c> — download into the HF hub cache, streaming progress (#454, gated).</item>
///   <item><c>GET  /v1/models/pull</c>, <c>GET /v1/models/pull/{id}</c> — poll jobs (ungated).</item>
///   <item><c>DELETE /v1/models/pull/{id}</c> — cancel a job (#454, gated).</item>
/// </list>
/// </summary>
public static class ModelManagementEndpoint
{
    /// <summary>
    /// Validates an explicit GGUF path from a load request: it must be a <c>.gguf</c> file that exists and is inside an allowed model location
    /// (<see cref="ModelInspectEndpoint.IsAllowedModelPath"/>). Returns the normalised path, or null.
    /// </summary>
    internal static string? ResolveExactPath(string path, ServerState state)
    {
        string full;
        try { full = Path.GetFullPath(path); } catch { return null; }
        return (full.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) || OllamaStore.IsBlobPath(full))
            && ModelInspectEndpoint.IsAllowedModelPath(full, state)
            && File.Exists(full) ? full : null;
    }

    /// <summary>
    /// Precedence request > profile > startup, except that the "all layers" sentinel (-1) is returned as null; auto (-2, #1851) passes through
    /// (unset: a GPU device then loads every layer as the loader counts them) so no profile/startup count can leak in.
    /// </summary>
    internal static int? ResolveRequestedGpuLayers(int? request, int? profile, int? startup) =>
        request is -1 ? null : request ?? profile ?? startup;

    /// <summary>
    /// KV cache type for a load (#1416). Omitted field: the operator's startup default (never the previous model's
    /// per-load choice). Explicit <c>auto</c>/empty: no override, so the model/backend picks its supported default.
    /// Anything else: that explicit choice.
    /// </summary>
    internal static string? ResolveRequestedCacheType(string? request, string? startup)
    {
        if (request is null) return startup;
        return request.Length == 0 || string.Equals(request, "auto", StringComparison.OrdinalIgnoreCase) ? null : request;
    }

    /// <summary>
    /// The adapter a <c>/v1/models/load</c> of <paramref name="model"/> must carry (#2111): the variant id's (or a variant profile's) verified adapter, null for
    /// any other model. An explicit <paramref name="explicitPath"/> names ONE file, so it cannot be combined with a base + adapter variant: that would register
    /// the stock file under the variant's id (the id parses to the variant whatever file is loaded). Refused, never reinterpreted.
    /// </summary>
    /// <exception cref="ModelVariantException">The variant's adapter is missing or fails its pin, or a path is combined with the variant.</exception>
    internal static (string AdapterPath, float Scale, string Spec)? ResolveLoadAdapter(string model, string? explicitPath, string? quant)
    {
        var adapter = ServerStartup.ResolveVariantAdapter(model, quant);
        if (adapter is not null && !string.IsNullOrEmpty(explicitPath))
            throw new ModelVariantException("variant_path_conflict",
                $"'{model}' is a base + LoRA adapter variant (a base file plus an adapter), so it cannot be loaded from an explicit file path: that would serve the file without the adapter under the variant's id. Omit 'path', or load the file under its own id.");
        return adapter;
    }

    public static void Map(WebApplication app)
    {
        app.MapGet("/v1/models/available", (ServerState state) =>
        {
            // The LoRA adapter GGUF of a base + adapter variant (#2111) is not a loadable model: it is listed through its variant's row below.
            var models = ModelResolver.EnumerateLocal(includeOllama: true).Where(m => ModelVariantStore.ReadRecord(m) is not { IsAdapter: true }).ToList();
            var adapterRows = new List<AvailableModelDto>();
            try
            {
                foreach (var e in ModelVariantIndex.Load().Entries.Where(e => e.IsAdapter))
                {
                    if (ModelVariantStore.TryFindRecordedResolved(e) is not { } r) continue;
                    string vid = AdapterVariantId.Of(e);
                    adapterRows.Add(new AvailableModelDto
                    {
                        RepoId = e.Repo, Filename = e.File, FullPath = r.ModelPath,
                        SizeBytes = ModelResolver.FileLength(r.ModelPath) + ModelResolver.FileLength(r.AdapterPath!),
                        Variant = e.Spec, VariantAdapter = $"{e.Adapter!.Repo}/{e.Adapter.File}",
                        ModelId = vid, Enabled = state.Catalog.IsEnabled(vid),
                    });
                }
            }
            catch (ModelVariantException) { /* a broken index is reported by /v1/models/variants; the listing of files still works */ }
            return new AvailableModelsResponse
            {
                Models = models.Select(m =>
                {
                    var modelId = ModelResolver.IdFor(m);
                    return new AvailableModelDto
                    {
                        RepoId = m.RepoId,
                        Filename = m.Filename,
                        FullPath = m.FullPath,
                        SizeBytes = m.SizeBytes,
                        Variant = ModelVariantStore.ReadRecord(m)?.Spec,
                        // (#454) The key a tray correlates against GET /v1/models and passes to
                        // the enable/disable routes — the same id a load of this file produces.
                        ModelId = modelId,
                        Enabled = state.Catalog.IsEnabled(modelId),
                    };
                }).Concat(adapterRows).ToArray(),
            };
        });

        app.MapPost("/v1/models/load", async (ModelLoadRequest request, ServerState state, CancellationToken ct) =>
        {
            // An explicit file wins: resolving by repo+quant can pick a different GGUF from the same repo directory than the one the UI inspected.
            if (!string.IsNullOrEmpty(request.ModelPath) && ResolveExactPath(request.ModelPath, state) is null)
                return Results.BadRequest(ErrorResponse.InvalidRequest($"Model file not found or not allowed: {request.ModelPath}", param: "path", code: "model_not_found"));
            string? resolvedPath;
            try
            {
                resolvedPath = !string.IsNullOrEmpty(request.ModelPath)
                    ? ResolveExactPath(request.ModelPath, state)
                    // An id this server handed out maps to the exact file it was minted for (#1021).
                    : (request.Quant is null ? state.PathForIssuedId(request.Model) : null)
                      ?? await ServerStartup.ResolveOrPullAsync(request.Model, request.Quant, state.Options.AutoPull, ct);
            }
            catch (AmbiguousModelReferenceException ex)
            {
                // (#1021) Two repos' q4_k_m.gguf: name one, never guess.
                return Results.BadRequest(ErrorResponse.InvalidRequest(ex.Message, param: "model", code: AmbiguousModelReferenceException.ErrorCode));
            }
            catch (ModelVariantException ex)
            {
                // (#2105) A profile's variant is missing from the index, or its file fails the sha256 check: never a silent stock load.
                return Results.BadRequest(ErrorResponse.InvalidRequest(ex.Message, param: "model", code: ex.Code));
            }
            if (resolvedPath is null)
                return Results.BadRequest(ErrorResponse.InvalidRequest(ServerStartup.NotFoundMessage(request.Model), param: "model", code: "model_not_found"));

            // (#454) Honour the operator's enable/disable curation. Checked against both the
            // requested argument and the model id this load would produce, since a client may
            // legitimately name either.
            var loadKey = ServerStartup.ModelIdFor(request.Model, resolvedPath);
            // (#2111) The adapter of a base + adapter variant belongs to THIS load: it is resolved (and verified) here, and always set on the new options,
            // so a load of any other model (or of an explicit stock file path) can never inherit the previous model's adapter.
            (string AdapterPath, float Scale, string Spec)? loadAdapter;
            try { loadAdapter = ResolveLoadAdapter(request.Model, request.ModelPath, request.Quant); }
            catch (ModelVariantException ex)
            {
                return Results.BadRequest(ErrorResponse.InvalidRequest(ex.Message, param: "model", code: ex.Code));
            }
            if (!state.Catalog.IsEnabled(request.Model) || !state.Catalog.IsEnabled(loadKey))
                return Results.BadRequest(ErrorResponse.InvalidRequest($"Model is disabled: {request.Model}", param: "model", code: "model_disabled"));

            // (#1023 review) The placement this load will actually use - computed ONCE, so the pre-free fit check judges the same device
            // and layer count the load uses (request, then profile, then server default), not the current model's.
            var loadProfile = ModelProfileStore.Resolve(request.Model) is { } lp ? ModelProfileStore.Merge(lp.Chain) : null;
            string loadDevice = request.Device ?? loadProfile?.Device ?? state.Options.Device;
            int? loadGpuLayers = ResolveRequestedGpuLayers(request.GpuLayers, loadProfile?.GpuLayers, state.Options.GpuLayers);

            try
            {
                await state.SwapModelAsync(async () =>
                {
                    var newOptions = state.Options with
                    {
                        Model = request.Model,
                        Quant = request.Quant,
                        Device = loadDevice,
                        GpuLayers = loadGpuLayers,
                        CacheTypeK = ResolveRequestedCacheType(request.CacheTypeK, state.Options.StartupCacheTypeK),
                        CacheTypeV = ResolveRequestedCacheType(request.CacheTypeV, state.Options.StartupCacheTypeV),
                        Threads = request.Threads ?? state.Options.Threads,
                        DecodeThreads = request.DecodeThreads ?? state.Options.DecodeThreads,
                        SpeculativeModel = request.SpeculativeModel,
                        MtpEnabled = request.Mtp ?? state.Options.MtpEnabled,
                        SpeculativeCandidates = request.SpeculativeK ?? state.Options.SpeculativeCandidates,
                        ModelId = ServerStartup.ModelIdFor(request.Model, resolvedPath),
                        VariantAdapterPath = loadAdapter?.AdapterPath,
                        VariantAdapterScale = loadAdapter?.Scale,
                        VariantSpec = loadAdapter?.Spec,
                        RopeOverride = ServerOptions.BuildRopeOverride(
                            request.RopeScaling, request.RopeFreqBase, request.RopeScale,
                            request.YarnOrigCtx, request.YarnAttnFactor,
                            request.YarnBetaFast, request.YarnBetaSlow)
                            ?? state.Options.RopeOverride,
                    };
                    // (#1023 review) Not cancellable: the old model is already freed, so abandoning the load would leave no model.
                    var newState = await Task.Run(() => ServerStartup.LoadModel(resolvedPath, newOptions), CancellationToken.None);

                    // Transfer new state fields into the existing ServerState
                    state.Options = newOptions with { ResolvedDevice = newState.Options.ResolvedDevice };   // #790: keep the device actually used
                    state.Config = newState.Config;
                    state.DeviceFallbackWarning = newState.DeviceFallbackWarning;
                    state.Model = newState.Model;
                    state.Tokenizer = newState.Tokenizer;
                    state.ChatTemplate = newState.ChatTemplate;
                    state.Generator = newState.Generator;
                    state.ToolCallParser = newState.ToolCallParser;
                    state.KvCacheConfig = newState.KvCacheConfig;
                    state.KvCacheFactory = newState.KvCacheFactory;
                    state.PrefixCache = newState.PrefixCache;
                    state.PrefixTrieManager = newState.PrefixTrieManager;
                    state.PagedFactory = newState.PagedFactory;
                    state.LoadedModelPath = resolvedPath;
                    state.RememberIssuedId(state.Options.ModelId, resolvedPath);
                    state.CurrentGguf = newState.CurrentGguf;
                    state.DraftModel = newState.DraftModel;
                    state.DraftModelPath = newState.DraftModelPath;
                    state.DraftGguf = newState.DraftGguf;
                    state.MtpActive = newState.MtpActive;
                    state.MtpStatus = newState.MtpStatus;
                    // (#369) Multi-model residency bookkeeping and the continuous-batch scheduler
                    // (previously dropped on every explicit /v1/models/load swap — the server
                    // silently fell back to the single-request gate after the first swap).
                    state.EstimatedBytes = SafeFileLength(resolvedPath);
                    state.KeepAliveSecondsOverride = request.KeepAlive ?? (ModelProfileStore.Resolve(request.Model) is { } kp ? ModelProfileStore.Merge(kp.Chain).KeepAlive : null);
                    state.Scheduler = newState.Scheduler;
                    state.StartSchedulerLoop();
                    // Preserve the existing LoRA registry across model swap so loaded
                    // adapters survive (LoadModel mints a fresh registry for fresh starts).
                    if (newState.LoraRegistry is not null && !ReferenceEquals(newState.LoraRegistry, state.LoraRegistry))
                        newState.LoraRegistry.Dispose();

                    await Task.CompletedTask;
                }, ct, incomingModelId: loadKey, incomingBytes: SafeFileLength(resolvedPath),   // (#1023) free before loading
                    incomingPlacement: (loadDevice, loadGpuLayers));

                return Results.Ok(new ModelLoadResponse
                {
                    Status = "loaded",
                    Model = request.Model,
                });
            }
            catch (Exception ex)
            {
                return Results.BadRequest(ErrorResponse.InvalidRequest(ex.Message));
            }
        });

        MapUnload(app);
        MapEnableDisable(app);
        MapPull(app);
    }

    // ───────────────────────────── unload (#454) ─────────────────────────────

    private static void MapUnload(WebApplication app) =>
        app.MapPost("/v1/models/unload", async (ModelUnloadRequest request, ServerState state, CancellationToken ct) =>
        {
            if (!state.Options.AllowModelAdminApi)
                return AdminGate.Forbidden("POST /v1/models/unload");

            var unloaded = await state.UnloadAsync(request.Model, request.All, ct);
            return Results.Ok(new ModelUnloadResponse
            {
                Status = unloaded.Count > 0 ? "unloaded" : "not_resident",
                Unloaded = unloaded.ToArray(),
            });
        });

    // ────────────────────────── enable / disable (#454) ──────────────────────

    private static void MapEnableDisable(WebApplication app)
    {
        app.MapPost("/v1/models/enable", (ModelEnableRequest request, ServerState state) =>
        {
            if (!state.Options.AllowModelAdminApi)
                return AdminGate.Forbidden("POST /v1/models/enable");
            if (string.IsNullOrWhiteSpace(request.Model))
                return Results.BadRequest(ErrorResponse.InvalidRequest("model is required", param: "model"));

            state.Catalog.Enable(request.Model);
            return Results.Ok(new ModelEnableResponse
            {
                Model = request.Model,
                Enabled = true,
                StillLoaded = IsActive(state, request.Model),
            });
        });

        app.MapPost("/v1/models/disable", (ModelEnableRequest request, ServerState state) =>
        {
            if (!state.Options.AllowModelAdminApi)
                return AdminGate.Forbidden("POST /v1/models/disable");
            if (string.IsNullOrWhiteSpace(request.Model))
                return Results.BadRequest(ErrorResponse.InvalidRequest("model is required", param: "model"));

            state.Catalog.Disable(request.Model);

            // Disabling blocks the next activation; it deliberately does not interrupt a model
            // that is loaded and serving right now. `still_loaded` says so, and
            // POST /v1/models/unload is the verb that actually frees it.
            return Results.Ok(new ModelEnableResponse
            {
                Model = request.Model,
                Enabled = false,
                StillLoaded = IsActive(state, request.Model),
            });
        });
    }

    private static bool IsActive(ServerState state, string key) => state.IsActiveModel(key);   // (#1821) by any alias

    // ────────────────────────────── pull (#454) ──────────────────────────────

    private static void MapPull(WebApplication app)
    {
        // The curated variants index (#2105): read-only, ungated. The tray's pull dropdown reads it.
        app.MapGet("/v1/models/variants", (string? @base) =>
        {
            ModelVariantIndex index;
            try { index = ModelVariantIndex.Load(); }
            catch (ModelVariantException ex)
            {
                return Results.Json(ErrorResponse.Internal(ex.Message, code: ex.Code), statusCode: StatusCodes.Status500InternalServerError);
            }
            string? baseRepo = string.IsNullOrWhiteSpace(@base) ? null : ModelResolver.Parse(@base).RepoId ?? @base.Trim();
            var entries = baseRepo is null ? index.Entries : index.For(baseRepo);
            return Results.Ok(new ModelVariantListResponse
            {
                Variants = entries.Select(e => new ModelVariantInfoDto
                {
                    Base = e.Base, Quant = e.Quant, Variant = e.Spec, Repo = e.Repo, File = e.File, Revision = e.Revision, Sha256 = e.Sha256,
                    SizeBytes = e.SizeBytes, License = e.License, Notes = e.Notes, Flags = e.Flags.ToArray(),
                    Downloaded = ModelVariantStore.TryFindRecordedResolved(e) is not null,
                    Adapter = e.Adapter is { } ad ? new ModelVariantAdapterInfoDto
                    {
                        Repo = ad.Repo, File = ad.File, Revision = ad.Revision, Sha256 = ad.Sha256, SizeBytes = ad.SizeBytes, License = ad.License,
                        Scale = ad.Scale, ModelId = AdapterVariantId.Of(e),
                    } : null,
                }).ToArray(),
            });
        });

        app.MapGet("/v1/models/pull", (ServerState state) =>
            Results.Ok(new ModelPullJobListResponse
            {
                Jobs = state.PullManager.List().Select(j => j.ToDto()).ToArray(),
            }));

        app.MapGet("/v1/models/pull/{id}", (string id, ServerState state) =>
        {
            var job = state.PullManager.Get(id);
            return job is null
                ? Results.NotFound(ErrorResponse.NotFound($"No such pull job: {id}", param: "id", code: "pull_job_not_found"))
                : Results.Ok(job.ToDto());
        });

        app.MapDelete("/v1/models/pull/{id}", (string id, ServerState state) =>
        {
            if (!state.Options.AllowModelAdminApi)
                return AdminGate.Forbidden("DELETE /v1/models/pull/{id}");

            return state.PullManager.Cancel(id)
                ? Results.Ok(new StatusResponse { Status = "cancelling" })
                : Results.NotFound(ErrorResponse.NotFound($"No such pull job: {id}", param: "id", code: "pull_job_not_found"));
        });

        app.MapPost("/v1/models/pull", async (ModelPullRequest request, HttpContext http, ServerState state) =>
        {
            if (!state.Options.AllowModelAdminApi)
                return AdminGate.Forbidden("POST /v1/models/pull");
            if (string.IsNullOrWhiteSpace(request.RepoId))
                return Results.BadRequest(ErrorResponse.InvalidRequest("repo_id is required", param: "repo_id"));

            PullJob job;
            if (!string.IsNullOrWhiteSpace(request.Variant))
            {
                // (#2105) The index pins repo, file and revision: a client-supplied file or revision would defeat the pin, so it is refused.
                if (!string.IsNullOrWhiteSpace(request.Filename) || !string.IsNullOrWhiteSpace(request.Revision))
                    return Results.BadRequest(ErrorResponse.InvalidRequest("a variant pins its own file and revision; omit filename and revision", param: "variant"));
                ModelVariant variant;
                try
                {
                    variant = ModelVariantIndex.SelectFor(request.RepoId, request.Quant, request.Variant);
                }
                catch (ModelVariantException ex)
                {
                    // Never a silent stock pull: the message lists the variants that do exist.
                    return Results.BadRequest(ErrorResponse.InvalidRequest(ex.Message, param: "variant", code: ex.Code));
                }
                job = state.PullManager.StartVariant(variant);
            }
            else
            {
                if (string.IsNullOrWhiteSpace(request.Filename))
                    return Results.BadRequest(ErrorResponse.InvalidRequest("filename is required", param: "filename"));
                job = state.PullManager.Start(request.RepoId, request.Filename, request.Revision);
            }

            // Non-streaming: hand back the job and let the caller poll. The download keeps
            // running regardless.
            if (request.Stream is false)
                return Results.Json(job.ToDto(), statusCode: StatusCodes.Status202Accepted);

            await StreamPullProgressAsync(http, job);
            return Results.Empty;
        });
    }

    /// <summary>
    /// Streams a pull job's progress as SSE until the job reaches a terminal state.
    /// </summary>
    /// <remarks>
    /// The client disconnecting (<see cref="HttpContext.RequestAborted"/>) ends the <i>stream</i>
    /// only — it never cancels the job. A tray app closing its window must not abort a
    /// multi-gigabyte download; <c>DELETE /v1/models/pull/{id}</c> is the only thing that cancels.
    /// </remarks>
    private static async Task StreamPullProgressAsync(HttpContext http, PullJob job)
    {
        SseResponse.ApplyHeaders(http);

        // A bounded DropOldest channel keeps the writer (the download loop, which raises Progress
        // synchronously) from ever blocking on a slow SSE consumer. Only intermediate progress
        // ticks are dropped; the terminal state is written last, so it always lands.
        var channel = System.Threading.Channels.Channel.CreateBounded<ModelPullJobDto>(
            new System.Threading.Channels.BoundedChannelOptions(4)
            {
                FullMode = System.Threading.Channels.BoundedChannelFullMode.DropOldest,
                SingleReader = true,
            });

        void OnProgress(PullJob j) => channel.Writer.TryWrite(j.ToDto());
        job.Progress += OnProgress;
        _ = job.WaitAsync().ContinueWith(_ =>
        {
            channel.Writer.TryWrite(job.ToDto());
            channel.Writer.TryComplete();
        }, TaskScheduler.Default);

        try
        {
            channel.Writer.TryWrite(job.ToDto());
            await foreach (var dto in channel.Reader.ReadAllAsync(http.RequestAborted))
            {
                var json = JsonSerializer.Serialize(dto, ServerJsonContext.Default.ModelPullJobDto);
                await http.Response.WriteAsync($"data: {json}\n\n", Encoding.UTF8, http.RequestAborted);
                await http.Response.Body.FlushAsync(http.RequestAborted);
            }
            await http.Response.WriteAsync("data: [DONE]\n\n", Encoding.UTF8, http.RequestAborted);
            await http.Response.Body.FlushAsync(http.RequestAborted);
        }
        catch (OperationCanceledException)
        {
            // Client went away. The job keeps running - see the remarks above.
        }
        finally
        {
            job.Progress -= OnProgress;
        }
    }

    private static long SafeFileLength(string path) => ServerStartup.SafeFileLength(path);
}
