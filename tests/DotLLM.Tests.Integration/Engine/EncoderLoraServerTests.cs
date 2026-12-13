using System.Net;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Engine.Embeddings;
using DotLLM.Models;
using DotLLM.Models.Gguf;
using DotLLM.Server;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace DotLLM.Tests.Integration.Engine;

/// <summary>
/// <c>POST /v1/embeddings</c> with <c>lora_adapter</c> (#2163) through the real server on a synthetic CPU encoder: the adapted vector equals the direct adapter forward, differs from the base vector,
/// concurrent adapted and plain requests are never mixed by the batcher, and an unknown adapter name is a 400.
/// </summary>
public sealed class EncoderLoraServerTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-enc-lora-srv-" + Guid.NewGuid().ToString("N"));

    public EncoderLoraServerTests() => Directory.CreateDirectory(_dir);

    public void Dispose() { try { Directory.Delete(_dir, recursive: true); } catch { /* best effort */ } }

    /// <summary>Writes the adapter as a llama.cpp adapter GGUF (the loader the server registry uses accepts it).</summary>
    private static unsafe string WriteAdapterGguf(string path, LoraAdapter a, SyntheticEncoderGguf.Dims d)
    {
        var w = new GgufWriter();
        w.AddString("general.architecture", d.Arch);
        w.AddString("general.type", "adapter");
        w.AddString("adapter.type", "lora");
        w.AddFloat32("adapter.lora.alpha", a.Alpha);
        string Site(string p) => p switch
        {
            "q_proj" => "attn_q", "k_proj" => "attn_k", "v_proj" => "attn_v", "o_proj" => "attn_output",
            "up_proj" => "ffn_up", "gate_proj" => "ffn_gate", _ => "ffn_down",
        };
        foreach (var (layer, proj, _, lw) in a.EnumerateWeights()!)
        {
            int r = a.Rank;
            byte[] A = new ReadOnlySpan<byte>((void*)lw.AHandle, lw.OutputDim * r * 4).ToArray();   // [out, rank]  = lora_b [rank, out]
            byte[] B = new ReadOnlySpan<byte>((void*)lw.BHandle, r * lw.InputDim * 4).ToArray();    // [rank, in]   = lora_a [in, rank]
            w.AddTensor($"blk.{layer}.{Site(proj)}.weight.lora_a", [lw.InputDim, r], (uint)QuantizationType.F32, B);
            w.AddTensor($"blk.{layer}.{Site(proj)}.weight.lora_b", [r, lw.OutputDim], (uint)QuantizationType.F32, A);
        }
        File.WriteAllBytes(path, w.Build());
        return path;
    }

    private static async Task<float[]> Embed(HttpClient c, string json)
    {
        var r = await c.PostAsync("/v1/embeddings", new StringContent(json, Encoding.UTF8, "application/json"));
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        using var doc = JsonDocument.Parse(await r.Content.ReadAsStringAsync());
        return doc.RootElement.GetProperty("data")[0].GetProperty("embedding").EnumerateArray().Select(x => x.GetSingle()).ToArray();
    }

    private static unsafe float[] Direct(IEmbeddingModel m, int hidden, int[] tokens, PoolingType pooling, ILoraAdapter? adapter)
    {
        var v = new float[hidden];
        m.ForwardHiddenForPooling([tokens], pooling, (_, rows) => EmbeddingPooler.Pool(rows, rows.Length / hidden, hidden, pooling, v), 0, adapter);
        EmbeddingPooler.L2Normalize(v);
        return v;
    }

    [Theory]
    [InlineData("Bert")]
    [InlineData("NomicBert")]
    public async Task LoraAdapter_FieldAppliesTheAdapter_AndNeverMixesBatches(string flavour)
    {
        var d = flavour == "Bert" ? SyntheticEncoderGguf.Bert : SyntheticEncoderGguf.NomicBert;
        string model = Path.Combine(_dir, "enc.gguf");
        SyntheticEncoderGguf.Write(model, d);
        using var src = SyntheticEncoderGguf.BuildAdapter(d, 6, 9f, seed: 77);
        string adapterPath = WriteAdapterGguf(Path.Combine(_dir, "adapter.gguf"), src, d);

        var state = ServerStartup.LoadModel(model, new ServerOptions { Model = model, Device = "cpu", ModelId = "enc" });
        var app = ServerStartup.BuildApp(state, ["--urls", "http://127.0.0.1:0"]);
        await app.StartAsync();
        string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        using var client = new HttpClient { BaseAddress = new Uri(address) };
        try
        {
            state.LoraRegistry!.Load("tuned", adapterPath);
            var loaded = state.LoraRegistry.Get("tuned")!;
            var emb = (IEmbeddingModel)state.Model!;
            var pooling = emb.DeclaredPoolingType ?? PoolingType.Mean;
            int[][] docs = [[3, 7, 11, 5, 9], [20, 4, 33], [8, 8, 29, 41, 6, 12]];
            string Body(int[] t, bool lora) => JsonSerializer.Serialize(lora ? new { input = t, lora_adapter = "tuned" } : (object)new { input = t });

            var plain = new float[docs.Length][];
            var tuned = new float[docs.Length][];
            for (int i = 0; i < docs.Length; i++)
            {
                plain[i] = await Embed(client, Body(docs[i], false));
                tuned[i] = await Embed(client, Body(docs[i], true));
                var wantPlain = Direct(emb, d.Heads * d.HeadDim, docs[i], pooling, null);
                var wantTuned = Direct(emb, d.Heads * d.HeadDim, docs[i], pooling, loaded);
                Assert.True(MaxAbs(plain[i], wantPlain) < 1e-6, "plain request must equal the base forward");
                Assert.True(MaxAbs(tuned[i], wantTuned) < 1e-6, "adapted request must equal the direct adapter forward");
                Assert.True(MaxAbs(plain[i], tuned[i]) > 1e-2, "the adapter must change the served vector");
            }

            // Concurrent adapted and plain requests share the batcher: each must get exactly its own vector.
            var tasks = Enumerable.Range(0, 24).Select(i => Task.Run(async () =>
            {
                bool lora = i % 2 == 0;
                var got = await Embed(client, Body(docs[i % docs.Length], lora));
                Assert.True(MaxAbs(got, (lora ? tuned : plain)[i % docs.Length]) < 1e-6, $"request {i} (lora={lora}) got another request's vector");
            })).ToArray();
            await Task.WhenAll(tasks);

            var bad = await client.PostAsync("/v1/embeddings", new StringContent(JsonSerializer.Serialize(new { input = docs[0], lora_adapter = "nope" }), Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.BadRequest, bad.StatusCode);
            Assert.Contains("lora_adapter", await bad.Content.ReadAsStringAsync());
        }
        finally { await app.StopAsync(); await app.DisposeAsync(); }
    }

    private static double MaxAbs(float[] a, float[] b)
    {
        double m = 0;
        for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i]));
        return m;
    }
}
