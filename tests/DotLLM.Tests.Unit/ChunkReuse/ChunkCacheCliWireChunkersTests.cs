using System.Net;
using System.Text.Json;
using DotLLM.ChunkCache;
using Xunit;

namespace DotLLM.Tests.Unit.ChunkReuse;

/// <summary>
/// Issue #1916: the server-backed verbs read <c>wire_chunkers</c> from <c>GET /v1/chunk-cache</c> and refuse a chunker the server
/// does not list (exit 1, code <c>chunker_unsupported</c>), before anything is sent or written. The servers here are real
/// loopback HTTP listeners, so the CLI reads the capabilities as bytes off a socket and sends real requests; the request log
/// shows what reached them.
/// </summary>
public sealed partial class ChunkCacheCliTests
{
    private const string PrewarmAnswer = """{"requested":1,"already_stored":0,"queued":1,"queued_tokens":10,"refused":0,"refused_reasons":[]}""";

    /// <summary>A listener that serves capabilities with <paramref name="wireChunkers"/> (null: the fixture's own list; omit: no field at all) and logs "METHOD path".</summary>
    private Listener Server(ModelHandle model, List<string> log, string[]? wireChunkers = null, bool omit = false, string? rawWireChunkers = null) => new(r =>
    {
        string path = r.Url!.AbsolutePath;
        lock (log) log.Add($"{r.HttpMethod} {path}");
        if (r.HttpMethod == "GET" && path == "/v1/chunk-cache")
            return (200, CapsJson(model.ModelId, model.Producer, wireChunkers: wireChunkers, omitWireChunkers: omit, rawWireChunkersJson: rawWireChunkers));
        if (r.HttpMethod == "POST" && path == "/v1/chunk-cache/prewarm") return (200, PrewarmAnswer);
        if (r.HttpMethod == "POST" && path == "/v1/chunk-cache/explain") return (200, """{"policy_would_apply":"exact","chunks":[],"warnings":[]}""");
        return (404, "{}");
    });

    /// <summary>Each server-backed verb that takes a chunker, spelled for <paramref name="chunker"/> (<c>symbol</c> or <c>lines</c>).</summary>
    private (string Verb, string[] Args, string Store)[] ServerVerbs(string url, string tree, string chunker)
    {
        string store = NewDir("store");
        string[] common = ["--model", _fx.ModelA, "--directory", tree, "--server", url, "--chunker", chunker, "--json"];
        return
        [
            ("build", ["build", .. common, "--store", store, "--index-only"], store),
            ("prewarm", ["prewarm", .. common, "--path", "src/Calc.cs"], store),
            ("select", ["select", .. common, "--path", "src/Calc.cs"], store),
            ("status", ["status", .. common, "--store", store], store),
        ];
    }

    [Theory]
    [InlineData("lines", new[] { "symbol-512" }, "lines-512")]
    [InlineData("symbol", new[] { "lines-512" }, "symbol-512")]
    public void ServerThatDoesNotListTheChunker_IsRefused_ByEveryServerBackedVerb_BeforeAnythingIsSentOrWritten(string chunker, string[] listed, string refused)
    {
        string tree = NewTree();
        using ModelHandle model = OpenModel(_fx.ModelA);
        var requests = new List<string>();
        using Listener server = Server(model, requests, listed);

        foreach ((string verb, string[] args, string store) in ServerVerbs(server.Url, tree, chunker))
        {
            requests.Clear();
            var r = CliRaw(args);
            Assert.True(r.Code == 1, $"{verb}: exit {r.Code}: {r.Err}");
            JsonElement err = JsonDocument.Parse(r.Out).RootElement.GetProperty("error");
            Assert.Equal("chunker_unsupported", err.GetProperty("code").GetString());
            Assert.Equal(1, err.GetProperty("exit_code").GetInt32());
            string message = err.GetProperty("message").GetString()!;
            Assert.Contains(refused, message, StringComparison.Ordinal);       // names the refused chunker
            Assert.Contains(listed[0], message, StringComparison.Ordinal);     // and what the server does list
            Assert.Equal(["GET /v1/chunk-cache"], requests);                   // only the capabilities read: no prewarm, no explain
            Assert.Empty(Directory.EnumerateFileSystemEntries(store));         // and nothing written
        }
    }

    [Theory]
    [InlineData("lines", new[] { "lines-512", "symbol-512" })]
    [InlineData("symbol", new[] { "symbol-512" })]
    [InlineData("lines", null)] // control: the fixture's own list (both) is accepted; the refusals above come from the field, not the flag
    public void ServerThatListsTheChunker_IsAccepted_ByEveryServerBackedVerb(string chunker, string[]? listed)
    {
        string tree = NewTree();
        using ModelHandle model = OpenModel(_fx.ModelA);
        var requests = new List<string>();
        using Listener server = Server(model, requests, listed);

        // In order: build writes the index that status then reads.
        foreach ((string verb, string[] args, _) in ServerVerbs(server.Url, tree, chunker))
        {
            var r = CliRaw(args);
            Assert.True(r.Code == 0, $"{verb}: exit {r.Code}: {r.Err}");
        }
    }

    [Fact]
    public void ServerWithoutTheWireChunkersField_IsTreatedAsSymbol512Only()
    {
        // A non-conforming server omits the (contract-required) field: only the original chunker is assumed.
        string tree = NewTree();
        using ModelHandle model = OpenModel(_fx.ModelA);
        var requests = new List<string>();
        using Listener server = Server(model, requests, omit: true);

        foreach ((string verb, string[] args, string store) in ServerVerbs(server.Url, tree, "lines"))
        {
            requests.Clear();
            var r = CliRaw(args);
            Assert.True(r.Code == 1, $"{verb}: exit {r.Code}: {r.Err}");
            JsonElement err = JsonDocument.Parse(r.Out).RootElement.GetProperty("error");
            Assert.Equal("chunker_unsupported", err.GetProperty("code").GetString());
            string message = err.GetProperty("message").GetString()!;
            Assert.Contains("wire_chunkers", message, StringComparison.Ordinal); // says why: the server does not advertise the field
            Assert.Contains("lines-512", message, StringComparison.Ordinal);
            Assert.Equal(["GET /v1/chunk-cache"], requests);                   // only the capabilities read, as for a server that lists other chunkers
            Assert.Empty(Directory.EnumerateFileSystemEntries(store));
        }

        // The original chunker still works against it.
        string indexStore = NewDir("store");
        Assert.Equal(0, CliRaw(["build", "--model", _fx.ModelA, "--directory", tree, "--server", server.Url, "--store", indexStore, "--index-only", "--json"]).Code);
    }

    [Theory]
    [InlineData("\"symbol-512\"")]         // a string, not an array
    [InlineData("null")]
    [InlineData("{\"symbol-512\": true}")] // an object
    [InlineData("[\"symbol-512\", 1]")]    // a non-string element
    [InlineData("[[\"symbol-512\"]]")]
    public void MalformedWireChunkersField_RefusesEveryWireChunker_AsMalformed_NotAsMissing(string rawField)
    {
        // Decision: a malformed field says nothing reliable, so every wire chunker is refused, symbol-512 too (a missing field
        // still lets symbol-512 through; see ServerWithoutTheWireChunkersField...). The message says "malformed", not "does not advertise".
        string tree = NewTree();
        using ModelHandle model = OpenModel(_fx.ModelA);
        var requests = new List<string>();
        using Listener server = Server(model, requests, rawWireChunkers: rawField);

        foreach (string chunker in new[] { "symbol", "lines" })
            foreach ((string verb, string[] args, string store) in ServerVerbs(server.Url, tree, chunker))
            {
                requests.Clear();
                var r = CliRaw(args);
                Assert.True(r.Code == 1, $"{verb} {chunker}: exit {r.Code}: {r.Err}");
                JsonElement err = JsonDocument.Parse(r.Out).RootElement.GetProperty("error");
                Assert.Equal("chunker_unsupported", err.GetProperty("code").GetString());
                string message = err.GetProperty("message").GetString()!;
                Assert.Contains("malformed", message, StringComparison.Ordinal);
                Assert.DoesNotContain("does not advertise", message, StringComparison.Ordinal);
                Assert.Equal(["GET /v1/chunk-cache"], requests);
                Assert.Empty(Directory.EnumerateFileSystemEntries(store));
            }
    }

    [Fact]
    public void RefusedRun_NeverOpensTheModel()
    {
        // The capabilities read and the check come first: a --model that does not exist is not reached (a run that is not refused
        // fails on it instead). Control: the same missing model against a server that lists the chunker fails on the model.
        string tree = NewTree();
        using ModelHandle model = OpenModel(_fx.ModelA);
        string missing = Path.Combine(NewDir("nomodel"), "missing.gguf");
        using Listener refusing = Server(model, [], ["symbol-512"]);
        using Listener accepting = Server(model, [], ["symbol-512", "lines-512"]);
        foreach ((string verb, string[] args, _) in ServerVerbs(refusing.Url, tree, "lines"))
        {
            string[] withMissing = [.. args.Select(a => a == _fx.ModelA ? missing : a)];
            var refused = CliRaw(withMissing);
            Assert.Equal("chunker_unsupported", JsonDocument.Parse(refused.Out).RootElement.GetProperty("error").GetProperty("code").GetString());
            var control = CliRaw([.. withMissing.Select(a => a == refusing.Url ? accepting.Url : a)]);
            Assert.True(control.Code == 1, $"{verb}: {control.Err}");
            Assert.NotEqual("chunker_unsupported", JsonDocument.Parse(control.Out).RootElement.GetProperty("error").GetProperty("code").GetString()); // fails on the missing model instead
            Assert.Contains("missing.gguf", control.Err, StringComparison.Ordinal);
        }
    }

    [Fact]
    public void ChunkerOffTheWire_IsNotAskedOfTheServersList()
    {
        // fixed-512 is never sent to a server (build needs --lab, select and status only read). The server's list does not apply to it.
        string tree = NewTree();
        using ModelHandle model = OpenModel(_fx.ModelA);
        using Listener server = Server(model, [], ["symbol-512"]);
        var r = CliRaw(["select", "--model", _fx.ModelA, "--directory", tree, "--server", server.Url, "--chunker", "fixed", "--path", "src/Calc.cs", "--json"]);
        Assert.True(r.Code == 0, r.Err);
    }

    [Theory]
    [InlineData("--chunker", "fixed")]      // fixed-512
    [InlineData("--chunk-tokens", "64")]    // symbol-64
    public void Status_OfAChunkerOffTheWire_IsNotAskedOfTheServersList(string flag, string value)
    {
        // status names a chunker too, so it goes through the same check as select. A server that lists no wire chunker at all
        // must still answer a status for a chunker that is never sent to a server (not refused as chunker_unsupported).
        string tree = NewTree();
        string store = NewDir("store");
        using ModelHandle model = OpenModel(_fx.ModelA);
        var requests = new List<string>();
        using Listener server = Server(model, requests, []);
        var r = CliRaw(["status", "--model", _fx.ModelA, "--directory", tree, "--server", server.Url, flag, value, "--store", store, "--json"]);
        // It gets past the capabilities check and fails only on the empty store (a lab chunker has no server-built index): not as
        // chunker_unsupported. (A lab index cannot be built through --server, so "no index" is the furthest a status can go here.)
        Assert.Equal(1, r.Code);
        JsonElement err = JsonDocument.Parse(r.Out).RootElement.GetProperty("error");
        Assert.NotEqual("chunker_unsupported", err.GetProperty("code").GetString());
        Assert.Contains("has no ", err.GetProperty("message").GetString(), StringComparison.Ordinal);
        Assert.Contains("GET /v1/chunk-cache", requests); // the server was consulted, just not about the chunker

        // Control: the same call with a wire chunker the server does not list is refused, so an empty list does bite.
        var refused = CliRaw(["status", "--model", _fx.ModelA, "--directory", tree, "--server", server.Url, "--chunker", "lines", "--store", store, "--json"]);
        Assert.Equal("chunker_unsupported", JsonDocument.Parse(refused.Out).RootElement.GetProperty("error").GetProperty("code").GetString());
    }
}
