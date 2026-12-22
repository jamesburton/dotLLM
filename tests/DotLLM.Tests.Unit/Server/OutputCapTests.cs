using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using DotLLM.Cli.Commands;
using DotLLM.Server;
using DotLLM.Server.ChunkCache;
using DotLLM.Server.Models;
using DotLLM.Server.RateLimiting;
using DotLLM.Tests.Unit.Server.ChunkCache;
using Microsoft.AspNetCore.Http;
using Xunit;

namespace DotLLM.Tests.Unit.Server;

/// <summary>
/// The output cap of a request: <c>max_completion_tokens</c> (#1036), <c>serve --max-tokens</c> and the built-in default,
/// which was 2,048 and cut coding-agent replies off before their tool call.
/// </summary>
[Collection(ChunkCacheServerCollection.Name)]
public sealed class OutputCapTests : IDisposable
{
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), "dotllm-output-cap-" + Guid.NewGuid().ToString("N")[..12]);
    private readonly string _model;

    public OutputCapTests() => _model = ChunkCacheTestServer.WriteModel(Path.Combine(_scratch, "tiny.gguf"));

    public void Dispose()
    {
        try { Directory.Delete(_scratch, recursive: true); }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    [Theory]
    [InlineData(""","max_completion_tokens":3""", 3)]
    [InlineData(""","max_tokens":5""", 5)]
    [InlineData(""","max_tokens":5,"max_completion_tokens":3""", 3)]
    [InlineData("", 4)] // the server's configured default
    public async Task TheCapThatAppliesIsTheOneGenerationStopsAt(string caps, int expected)
    {
        await using var server = await ChunkCacheTestServer.StartAsync(_model, ChunkCacheOptions.Disabled,
            customize: o => o with { DefaultMaxTokens = 4 });

        var response = await server.PostAsync("/v1/chat/completions",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":0,\"ignore_eos\":true" + caps + "}");

        Assert.Equal(200, response.Status);
        var json = JsonNode.Parse(response.Body)!;
        Assert.Equal(expected, json["usage"]!["completion_tokens"]!.GetValue<int>());
        Assert.Equal("length", json["choices"]![0]!["finish_reason"]!.GetValue<string>());
    }

    [Fact]
    public void TheBuiltInDefaultIs16384()
    {
        Assert.Equal(16_384, new SamplingDefaults().MaxTokens);
        Assert.Equal(16_384, new ServerOptions { Model = "m", ModelId = "m" }.DefaultMaxTokens);
    }

    [Theory]
    [InlineData(null, 16_384, 16_384, 2048)] // nothing chosen: a diffusion model keeps its old length
    [InlineData(null, 16_384, 900, 900)]     // the window still wins
    [InlineData(null, 6000, 6000, 6000)]     // a configured default is honoured
    [InlineData(9000, 16_384, 9000, 9000)]   // so is a request's own cap
    public void ADiffusionModelDoesNotRunToTheLargeBuiltInDefault(int? requested, int serverDefault, int effective, int expected)
        => Assert.Equal(expected, DotLLM.Server.Endpoints.ChatCompletionEndpoint.DiffusionTargetLength(requested, serverDefault, effective));

    [Fact]
    public void ServeMaxTokensReachesTheServerOptions()
    {
        Assert.Equal(16_384, ServeCommand.BuildServerOptions(new ServeCommand.Settings(), null).DefaultMaxTokens);
        Assert.Equal(512, ServeCommand.BuildServerOptions(new ServeCommand.Settings { MaxTokens = 512 }, null).DefaultMaxTokens);
        Assert.False(new ServeCommand.Settings { MaxTokens = 0 }.Validate().Successful);
    }

    [Fact]
    public void ANonPositiveMaxCompletionTokensIsRefused()
    {
        var request = JsonSerializer.Deserialize("""{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":0}""",
            ServerJsonContext.Default.ChatCompletionRequest)!;

        Assert.Equal("max_completion_tokens must be a positive integer", RequestValidator.ValidateChatRequest(request));
    }

    [Theory]
    [InlineData("/v1/chat/completions", true)]
    [InlineData("/v1/completions", false)] // the field is not read there, so it must not shrink the reservation
    public async Task TheRateLimiterReservesMaxCompletionTokensOnlyWhereItIsRead(string path, bool counted)
    {
        var config = new RateLimitConfig();
        const string body = """{"messages":[],"max_completion_tokens":5000}""";
        var context = new DefaultHttpContext();
        context.Request.Method = "POST";
        context.Request.Path = path;
        context.Request.Body = new MemoryStream(Encoding.UTF8.GetBytes(body));

        int estimate = await RateLimitMiddleware.EstimateTotalTokensAsync(context, config);

        Assert.Equal((body.Length / 4) + (counted ? 5000 : config.EstimatedCompletionTokensFallback), estimate);
    }
}
