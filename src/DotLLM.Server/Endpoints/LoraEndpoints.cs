using DotLLM.Core.Lora;
using DotLLM.Server.Models;

namespace DotLLM.Server.Endpoints;

/// <summary>
/// LoRA adapter administration endpoints:
/// <list type="bullet">
///   <item><c>GET    /v1/lora</c> — list registered adapter names (always available).</item>
///   <item><c>POST   /v1/lora/load</c> — register a new adapter (gated by <c>Server:AllowLoraAdminApi</c>).</item>
///   <item><c>DELETE /v1/lora/{name}</c> — unload an adapter (gated by <c>Server:AllowLoraAdminApi</c>).</item>
/// </list>
/// The write endpoints are disabled by default — operators must opt-in via
/// <see cref="ServerOptions.AllowLoraAdminApi"/> to expose them. This matches
/// the existing pattern for any state-mutating admin surface.
/// </summary>
public static class LoraEndpoints
{
    public static void Map(WebApplication app)
    {
        // ── GET /v1/lora — read-only list (always available) ──
        app.MapGet("/v1/lora", (ServerState state) =>
        {
            var registry = state.LoraRegistry;
            var names = registry?.List() ?? Array.Empty<string>();
            string[] arr = names is string[] a ? a : names.ToArray();
            return Results.Ok(new LoraListResponse { Adapters = arr });
        });

        // ── POST /v1/lora/load — admin (gated) ──
        app.MapPost("/v1/lora/load", (LoraLoadRequest request, ServerState state) =>
        {
            if (!state.Options.AllowLoraAdminApi)
                return Results.StatusCode(403);

            if (string.IsNullOrWhiteSpace(request.Name))
                return Results.BadRequest(ErrorResponse.InvalidRequest("name is required", param: "name"));
            if (string.IsNullOrWhiteSpace(request.Path))
                return Results.BadRequest(ErrorResponse.InvalidRequest("path is required", param: "path"));

            var registry = state.LoraRegistry;
            if (registry is null)
                return Results.StatusCode(503);

            try
            {
                registry.Load(request.Name, request.Path);
                using var lease = registry.Acquire(request.Name);   // a DELETE racing this response cannot free what it reads (#2143)
                if (lease is null)
                    return Results.StatusCode(500);
                var adapter = lease.Adapter;

                return Results.Ok(new LoraLoadResponse
                {
                    Status = "loaded",
                    Name = adapter.Name,
                    Rank = adapter.Rank,
                    Alpha = adapter.Alpha,
                    TargetModules = adapter.TargetModules.ToArray(),
                });
            }
            catch (InvalidOperationException ex)
            {
                return Results.BadRequest(ErrorResponse.InvalidRequest(ex.Message));
            }
            catch (DirectoryNotFoundException ex)
            {
                return Results.BadRequest(ErrorResponse.InvalidRequest(ex.Message));
            }
            catch (FileNotFoundException ex)
            {
                return Results.BadRequest(ErrorResponse.InvalidRequest(ex.Message));
            }
            catch (NotSupportedException ex)
            {
                return Results.BadRequest(ErrorResponse.InvalidRequest(ex.Message));
            }
            catch (InvalidDataException ex)
            {
                return Results.BadRequest(ErrorResponse.InvalidRequest(ex.Message));
            }
        });

        // ── DELETE /v1/lora/{name} — admin (gated) ──
        app.MapDelete("/v1/lora/{name}", (string name, ServerState state) =>
        {
            if (!state.Options.AllowLoraAdminApi)
                return Results.StatusCode(403);

            var registry = state.LoraRegistry;
            if (registry is null)
                return Results.StatusCode(503);

            registry.Unload(name);
            return Results.Ok(new StatusResponse { Status = "unloaded" });
        });
    }

    /// <summary>
    /// Resolves a <c>lora_adapter</c> request field against the server's
    /// registry and takes a lease on it (#2143): the caller holds it, in a <c>using</c> spanning every forward of the request (streaming or
    /// not, queued or running), so a concurrent <c>DELETE /v1/lora/{name}</c> cannot dispose the adapter under it. Returns <c>null</c> when
    /// the field is unset or empty;
    /// throws <see cref="LoraAdapterNotFoundException"/> with the available
    /// names when the requested adapter is unknown (or was unloaded), and
    /// <see cref="DotLLM.Core.Lora.LoraNotSupportedException"/> when the loaded model cannot apply adapters (#2108); no lease is left held on a throw.
    /// </summary>
    public static LoraAdapterLease? Resolve(string? loraAdapterName, ServerState state)
        => Resolve(loraAdapterName, state, null);

    /// <summary>
    /// As <see cref="Resolve(string?, ServerState)"/>, for a request admitted against <paramref name="view"/> (the model captured under the gate by the activation):
    /// the adapter is admitted against THAT model, not whichever is live by now, and the base+adapter-variant rule applies only while the admitted model is the live one (#2135).
    /// A swap between admission and scheduling is settled by <c>BindSchedulerAsync</c> / <c>ExecuteAsync</c> (which re-activate the admitted id) and, authoritatively, by the
    /// scheduler's own admission at Submit against the model it runs.
    /// </summary>
    /// <param name="loraAdapterName">The request's <c>lora_adapter</c>.</param>
    /// <param name="state">The server state.</param>
    /// <param name="view">The admitted model's view, or null to use the live model.</param>
    /// <returns>A lease on the adapter (the caller disposes it), or null.</returns>
    public static LoraAdapterLease? Resolve(string? loraAdapterName, ServerState state, ServerState.ModelView? view)
    {
        var admitted = view?.Model ?? state.Model;
        bool admittedIsLive = view?.Model is null || ReferenceEquals(view.Model, state.Model);
        // A model served as "base + adapter" (#2111) applies its adapter to every request, and takes no other: stacking a request adapter on top
        // would be an undefined combination, and ignoring it would silently answer with something else than was asked for.
        if (admittedIsLive && state.Generator?.DefaultAdapter is not null)
        {
            // Null: the adapter is NOT passed per request. The generator of this model applies its own DefaultAdapter on every path (chat, completions,
            // Messages, Ollama, ...), so a request that raced a model swap can never carry this model's adapter object onto another model.
            if (string.IsNullOrWhiteSpace(loraAdapterName)) return null;
            throw new LoraAdapterNotFoundException(
                $"Model '{state.Options.ModelId}' is a LoRA adapter variant ('{state.Options.VariantSpec}'): it already applies its adapter to every request " +
                "and takes no per-request lora_adapter. Remove the field, or request the stock model for another adapter.");
        }

        if (string.IsNullOrWhiteSpace(loraAdapterName))
            return null;

        var registry = state.LoraRegistry;
        var lease = registry?.Acquire(loraAdapterName);
        if (lease is not null)
        {
            try
            {
                // A model that does not apply adapters must refuse here (HTTP 400 lora_not_supported), never run the base model (#2108).
                DotLLM.Core.Lora.LoraAdmission.EnsureSupported(admitted, lease.Adapter);
                return lease;
            }
            catch
            {
                lease.Dispose();
                throw;
            }
        }

        var available = registry?.List() ?? Array.Empty<string>();
        string availableStr = available.Count == 0
            ? "none loaded"
            : string.Join(", ", available);
        throw new LoraAdapterNotFoundException(
            $"LoRA adapter '{loraAdapterName}' is not loaded. Available adapters: [{availableStr}]. "
            + "Load via POST /v1/lora/load (requires AllowLoraAdminApi=true).");
    }
}

/// <summary>
/// Thrown when a request references a LoRA adapter that the server
/// has no record of. The message includes the list of currently-loaded
/// adapters to aid debugging.
/// </summary>
public sealed class LoraAdapterNotFoundException : Exception
{
    public LoraAdapterNotFoundException(string message) : base(message) { }
}
