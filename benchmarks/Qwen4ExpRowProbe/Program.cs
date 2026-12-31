// Diagnostics tool (not shipped). The GPU-lock refresh path below is the author's checkout: /c/Development/dotLLM/scripts/gpu-lock.sh.
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using DotLLM.Core.Configuration;
using DotLLM.Engine;
using DotLLM.Engine.Samplers;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;

// Model-resident driver for the qwen4exp small-row work (#876). The real-file load takes ~160 s, so this process loads ONCE and then
// executes job files dropped into <workdir>/jobs: <id>.job (one command per line) -> <id>.out, then an empty <id>.done marker.
//
// Commands:
//   fwd <rows> <reps> [ctx=16]     wall ms of a forward over <rows> tokens after <ctx> context tokens (fresh state each rep): min/median/mean
//   stage <rows> <reps> [ctx=16]   split-submit per-stage wall ms, averaged per forward (sync cost ~50us/stage is included)
//   dump <name> <rows> [tokens=48] prefill <tokens> fixed pseudo-random ids in chunks of <rows>; store each chunk's last-row logits in <workdir>/<name>.f32
//   kl <name> <rows> [tokens=48]   same run, compared with the stored <name>.f32 (mean/max KL(stored||now), max |dlogit|, top-1 agree)
//   env NAME=VALUE                 set a process env var (for switches read per call)
//   quit
const string Marker = "[probe]";
string[] prompts =
{
    "The capital of France is Paris, and the capital of Germany is",
    "Mixture-of-experts models route each token to a small subset of expert networks, which lets the total parameter count grow much faster than the compute per token. Explain in detail how the router is trained and why load balancing matters for throughput.",
    "def is_palindrome(s: str) -> bool:" + (char)10 + "    cleaned = " + "''" + ".join(c.lower() for c in s if c.isalnum())" + (char)10 + "    return cleaned == cleaned[::-1]" + (char)10 + (char)10 + "# Write unit tests for the function above",
    "The French Revolution began in 1789 and transformed the political landscape of Europe. Key events included the storming of the Bastille, the Declaration of the Rights of Man, the Reign of Terror, and the rise of Napoleon Bonaparte, who eventually crowned himself emperor in 1804. Summarize the main causes.",
};
if (args[0] == "detdump") { DetDump.Run(args, prompts); return; }
if (args[0] == "vrows") { VerifyRows.Run(args); return; }
if (args[0] == "margin2290") { Margin2290.Run(args); return; }
if (args[0] == "moestage") { MoeVerifyStage.Run(args); return; }
if (args[0] == "cloverdec") { CloverDecode.Run(args); return; }
if (args[0] == "ovident") { Environment.Exit(SharedOverlapIdent.Run(args)); return; }
if (args[0] == "tier") { TierRun.Run(args); return; }
if (args[0] == "kbench") { KBench.Run(args); return; }
if (args[0] == "grbench") { GrBench.Run(args); return; }
if (args[0] == "grdbench") { GrdBench.Run(args); return; }
if (args[0] == "moetile") { MoeTileBench.Run(args); return; }
if (args[0] == "qsabench") { QsaBench.Run(args); return; }
if (args[0] == "iqbench") { IqKBench.Run(args); return; }
if (args[0] == "mimobench") { MimoIqBench.Run(args); return; }
if (args[0] == "q41bench") { Q41Bench.Run(args); return; }
if (args[0] == "sinkf16") { SinkF16Probe.Run(args); return; }
if (args[0] == "mimofwd") { MimoFwd.Run(args); return; }
if (args[0] == "smlsweep") { SmlSweep.Run(args); return; }
if (args[0] == "leakprobe") { LeakProbe.Run(args); return; }
if (args[0] == "residency") { Residency.Run(args); return; }
if (args[0] == "rowdump") { RowDump.Run(args); return; }
if (args[0] == "decodekl") { Environment.Exit(DecodeKl.Run(args)); return; }
if (args[0] == "mcbench") { McBench.Run(args); return; }
if (args[0] == "capscan")
{
    // capscan [chunkMiB=128]: how much device memory ONE process can allocate and touch on a fresh device before the driver reports out-of-memory (no model).
    long chunk = (args.Length > 1 ? long.Parse(args[1]) : 128) << 20;
    using var dev = VulkanDevice.Create();
    var bufs = new List<VulkanDevice.Buffer>();
    long avail0 = HostMem.AvailableBytes();
    try
    {
        var first = dev.AllocateDeviceLocal(chunk); bufs.Add(first);
        for (int i = 0; i < 4000; i++)
        {
            var b = dev.AllocateDeviceLocal(chunk); bufs.Add(b);
            dev.CopyBufferSynchronous(first, b, (ulong)chunk);
            if (bufs.Count % 64 == 0) Console.WriteLine($"[capscan] {bufs.Count * chunk / 1073741824.0:F1} GiB ok, available RAM {HostMem.AvailableBytes() / 1073741824.0:F1} GiB");
        }
    }
    catch (Exception e) { Console.WriteLine($"[capscan] stopped: {e.GetType().Name}"); }
    Console.WriteLine($"[capscan] RESULT: {(bufs.Count - 1) * chunk / 1073741824.0:F2} GiB held OK (total allocated {bufs.Count * chunk / 1073741824.0:F2}), others {(dev.ReadOtherProcessPressure()?.OtherBytes ?? 0) / 1073741824.0:F2} GiB, available RAM {avail0 / 1073741824.0:F1} -> {HostMem.AvailableBytes() / 1073741824.0:F1} GiB");
    foreach (var b in bufs) b.Dispose();
    return;
}
if (args[0] == "mkids")
{
    // mkids <gguf> <text file> <out.i32> <maxTokens>: tokenize a text file with the model's tokenizer (raw int32 ids, no BOS added by us).
    using var g = GgufFile.Open(args[1]);
    var tk = GgufTokenizerFactory.Load(g.Metadata);
    var all = tk.Encode(File.ReadAllText(args[2])).Take(int.Parse(args[4])).ToArray();
    File.WriteAllBytes(args[3], MemoryMarshal.AsBytes(all.AsSpan()).ToArray());
    Console.WriteLine($"mkids: {all.Length} tokens -> {args[3]}");
    return;
}
if (args[0] == "curvecpu")
{
    // curvecpu <gguf> <ids.i32> <prefix> <n> <rows> <stride> [dense]: CPU oracle position curve (see KlCurve).
    var (cm, cg, cc) = DotLLM.Models.ModelLoader.LoadFromGguf(args[1], new DotLLM.Core.Configuration.ThreadingConfig(0));
    var q4 = (DotLLM.Models.Architectures.Qwen4ExpTransformerModel)cm;
    if (args.Length > 7 && args[7] == "dense") q4.SetForceDenseAttention(true);
    var cids = MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(args[2]).AsSpan()).ToArray();
    using var cst = q4.CreateState();
    KlCurve.Run((c, p) => q4.Forward(c, p, -1, cst, false), cids, args[3], int.Parse(args[4]), int.Parse(args[5]), int.Parse(args[6]), cc.VocabSize, Console.WriteLine);
    return;
}
if (args[0] == "oracle")
{
    // CPU oracle of the real file: final-position logits of the four probe prompts, single-shot prefill, stored in the rdump format (<work>/oracle.f32).
    var (cpuModel, cpuGguf, cpuCfg) = DotLLM.Models.ModelLoader.LoadFromGguf(args[1], new DotLLM.Core.Configuration.ThreadingConfig(0));
    var cpuTok = GgufTokenizerFactory.Load(cpuGguf.Metadata);
    Directory.CreateDirectory(args[2]);
    var all = new List<float>();
    foreach (var pr in prompts)
    {
        var ids = cpuTok.Encode(pr);
        var sw = Stopwatch.StartNew();
        using var lg = cpuModel.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1);
        unsafe { all.AddRange(new ReadOnlySpan<float>((void*)(lg.DataPointer + (nint)((long)(ids.Length - 1) * cpuCfg.VocabSize * 4)), cpuCfg.VocabSize).ToArray()); }
        Console.WriteLine($"oracle prompt {ids.Length} tok: {sw.Elapsed.TotalSeconds:F1} s");
    }
    File.WriteAllBytes(Path.Combine(args[2], "oracle.f32"), MemoryMarshal.AsBytes(all.ToArray().AsSpan()).ToArray());
    Console.WriteLine("oracle written");
    return;
}
string gguf = args[0];
string work = args[1];
Directory.CreateDirectory(Path.Combine(work, "jobs"));
string lockName = args.Length > 2 ? args[2] : "";

void Log(string s) { Console.WriteLine($"{Marker} {DateTime.Now:HH:mm:ss} {s}"); Console.Out.Flush(); }

var sw0 = Stopwatch.StartNew();
using var file = GgufFile.Open(gguf);
var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
using var device = VulkanDevice.Create();
if (Environment.GetEnvironmentVariable("PROBE_MONITOR") == "1")
{
    // Resident-live / available-RAM sampler (#820 cap measurement): the last line before a failed load says where the process died.
    var monDevice = device;
    new Thread(() =>
    {
        while (true)
        {
            try { Console.WriteLine($"[mon] live {monDevice.ResidentLiveBytes() / 1073741824.0:F2} GiB, available RAM {HostMem.AvailableBytes() / 1073741824.0:F1} GiB"); Console.Out.Flush(); } catch { }
            Thread.Sleep(2000);
        }
    }) { IsBackground = true }.Start();
}
string spv = Path.Combine(AppContext.BaseDirectory, "spv");
int probeTqBits = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_PROBE_TQ"), out int ptq) ? ptq : 0;   // #2299: 4 / 8 = run the qwen4exp KV as in-place TurboQuant
using var model = probeTqBits > 0
    ? VulkanQwen4ExpTransformerModel.BuildFromGguf(device, file, cfg, spv, probeTqBits)
    : VulkanQwen4ExpTransformerModel.BuildFromGguf(device, file, cfg, spv);
if (probeTqBits > 0)
{
    var ck = new DotLLM.Engine.KvCache.Codecs.TurboQuantCodec(cfg.HeadDim, probeTqBits, 0x5DEECE66DUL);
    var cv = new DotLLM.Engine.KvCache.Codecs.TurboQuantCodec(cfg.HeadDim, probeTqBits, 0x5DEECE66DUL ^ DotLLM.Engine.KvCache.Codecs.TurboQuantCodec.VSeedMask);
    if (!model.TryUseInPlaceTurboQuantKv(ck.MseBits, ck.Centroids, ck.RotationSigns, cv.RotationSigns, ck.InvSqrtD)) throw new Exception("TQ not available");
}
Log($"loaded in {sw0.Elapsed.TotalSeconds:F0} s");
int vocab = cfg.VocabSize;
var tok = GgufTokenizerFactory.Load(file.Metadata);

int[]? pfIds = null;
bool realText = true;
int[] longText = null!;
bool wikiIds = false;
int[] Ids(int n, int seed)
{
    if (wikiIds && pfIds is not null) return pfIds.AsSpan(seed == 11 ? 0 : 5000 + seed * 997, n).ToArray();
    if (realText)
    {
        longText ??= Enumerable.Range(0, 8).SelectMany(_ => prompts.SelectMany(p => tok.Encode(p))).ToArray();
        // seed 11 = the shared context; other seeds pick distinct windows after it
        int start = seed == 11 ? 0 : 16 + ((seed * 37) % 200);
        return Enumerable.Range(0, n).Select(i => longText[(start + i) % longText.Length]).ToArray();
    }
    var r = new Random(seed);
    var a = new int[n];
    for (int i = 0; i < n; i++) a[i] = r.Next(1000, 60000);
    return a;
}

unsafe float[] Run(int rows, int tokens, out List<double> perChunkMs)
{
    perChunkMs = new();
    var ids = Ids(tokens, 7);
    using var st = model.CreateState();
    var outv = new List<float>();
    for (int p = 0; p < tokens; p += rows)
    {
        int n = Math.Min(rows, tokens - p);
        var pos = Enumerable.Range(p, n).ToArray();
        var t0 = Stopwatch.GetTimestamp();
        using var lg = model.ForwardLastRowLogits(ids.AsSpan(p, n), pos, -1, st);   // #2239 P6: explicit last-row request
        perChunkMs.Add(Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
        outv.AddRange(new ReadOnlySpan<float>((void*)lg.DataPointer, vocab).ToArray());
    }
    return outv.ToArray();
}

double TimeFwd(int rows, int ctx, int seed)
{
    var ctxIds = Ids(ctx, 11);
    var ids = Ids(rows, seed);
    using var st = model.CreateState();
    if (ctx > 0)
    {
        using var w = model.Forward(ctxIds, Enumerable.Range(0, ctx).ToArray(), -1, st);
    }
    var pos = Enumerable.Range(ctx, rows).ToArray();
    var t0 = Stopwatch.GetTimestamp();
    using var lg = model.Forward(ids, pos, -1, st);
    return Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
}


static int ArgMaxOf(ReadOnlySpan<float> r) { int b = 0; for (int i = 1; i < r.Length; i++) if (r[i] > r[b]) b = i; return b; }

unsafe float[] LastRow(DotLLM.Core.Tensors.ITensor t)
{
    using (t) return new ReadOnlySpan<float>((void*)(t.DataPointer + (nint)((long)(t.Shape[0] - 1) * vocab * 4)), vocab).ToArray();
}

// Plain 1-row greedy decode (the engine's non-speculative path) and MTP speculative decode over the SAME prompt in this process.
// Both prefill in 512-row chunks; decode timing excludes the prefill. Returns a report block.
void SpecRun(int[] ids, int n, int k, StringBuilder o, string label)
{
    int cap = Math.Min(ids.Length + n + 16, model.DenseContextLimit);
    var plainTok = new List<int>(); var plainLogits = new List<float[]>();
    double plainMs;
    (double TotalMs, double WaitMs, double DownloadMs, long Forwards, long Submits) plainSplit, specSplit;
    double plainPle, specPle;
    (double PreMs, double AcceptMs, double PostMs) rs;
    {
        model.ResetSequenceState();
        using var kv = model.CreateKvCache(cap);
        float[] last = Array.Empty<float>();
        for (int p = 0; p < ids.Length; p += 512)
        {
            int m = Math.Min(512, ids.Length - p);
            last = LastRow(model.Forward(ids.AsSpan(p, m), Enumerable.Range(p, m).ToArray(), -1, kv, true));
        }
        plainTok.Add(ArgMaxOf(last)); plainLogits.Add(last);
        model.ResetForwardSplit();
        var t0 = Stopwatch.GetTimestamp();
        while (plainTok.Count < n)
        {
            last = LastRow(model.Forward([plainTok[^1]], [ids.Length + plainTok.Count - 1], -1, kv, true));
            plainTok.Add(ArgMaxOf(last)); plainLogits.Add(last);
        }
        plainMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        plainSplit = model.ForwardSplit; plainPle = model.ForwardPleMs;
    }
    var gen = new List<int>(); var rounds = new List<int>(); double draftMs = 0, verifyMs = 0; double specMs;
    {
        model.ResetSequenceState();
        using var kv = model.CreateKvCache(cap);
        using var st = model.CreateMtpState(kv.MaxLength)!;
        model.ResetMtpTimings();
        var dec = new MtpSpeculativeDecoder(greedy: true);
        var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 0f });
        float[] last = Array.Empty<float>();
        for (int p = 0; p < ids.Length; p += 512)
        {
            int m = Math.Min(512, ids.Length - p);
            last = LastRow(model.Forward(ids.AsSpan(p, m), Enumerable.Range(p, m).ToArray(), -1, kv, null, st, true));
        }
        gen.Add(ArgMaxOf(last));
        var buf = new int[k + 1];
        model.ResetForwardSplit(); model.ResetMtpTimings();
        var t0 = Stopwatch.GetTimestamp();
        while (gen.Count < n)
        {
            int pos = ids.Length + gen.Count - 1;
            var r = dec.DraftAndVerify(model, kv, st, pipeline, gen, null, pos, vocab, Math.Min(k, n - gen.Count), buf);
            rounds.Add(r.AcceptedCount);
            draftMs += r.DraftTicks * 1000.0 / Stopwatch.Frequency; verifyMs += r.VerifyTicks * 1000.0 / Stopwatch.Frequency;
            for (int i = 0; i < r.AcceptedCount && gen.Count < n; i++) gen.Add(buf[i]);
        }
        specMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        specSplit = model.ForwardSplit; specPle = model.ForwardPleMs; rs = dec.RoundSplitMs;
    }
    var mt = model.MtpTimings;
    int div = -1;
    for (int i = 0; i < n; i++) if (plainTok[i] != gen[i]) { div = i; break; }
    string divTxt = "identical to plain 1-row greedy";
    if (div >= 0)
    {
        var l = plainLogits[div]; float mx = l.Max(), mn = l.Min();
        divTxt = $"DIVERGES at token {div}: 1-row logit gap(plain pick - verify pick) {l[plainTok[div]] - l[gen[div]]:F4} of range {mx - mn:F2}";
    }
    double plainTps = (n - 1) * 1000.0 / plainMs, specTps = (n - 1) * 1000.0 / specMs;
    o.AppendLine($"{label}: ctx={ids.Length} n={n} K={k}: plain {plainTps:F2} tok/s ({plainMs / (n - 1):F1} ms/tok) | MTP {specTps:F2} tok/s | ratio {specTps / plainTps:F2}x | " +
                 $"rounds {rounds.Count}, tokens/round {(double)(n - 1) / rounds.Count:F2}, draft {draftMs / rounds.Count:F1} ms/round, verify {verifyMs / rounds.Count:F1} ms/round, round {specMs / rounds.Count:F1} ms | {divTxt}");
    o.AppendLine($"   in-process: absorb {mt.AbsorbMs / rounds.Count:F1} ms/round (incl. prefill absorbs), restore {mt.RestoreMs / rounds.Count:F1} ms/round, draft steps {mt.DraftMs / Math.Max(mt.DraftSteps, 1):F1} ms each");
    var ds = model.DraftSplitMs; long dn = Math.Max(mt.DraftSteps, 1);
    o.AppendLine($"   draft step split (ms each): record {ds.RecordMs / dn:F2}, submit+wait {ds.SubmitMs / dn:F2}, download+argmax {ds.DownloadMs / dn:F2}, prefetch {ds.PrefetchMs / dn:F2}");
    {
        int R = rounds.Count; double pn = Math.Max(plainSplit.Forwards, 1), vn = Math.Max(specSplit.Forwards, 1);
        o.AppendLine($"   plain fwd (ms each): total {plainSplit.TotalMs / pn:F2} = wait {plainSplit.WaitMs / pn:F2} + logits dl {plainSplit.DownloadMs / pn:F2} + ple host {plainPle / pn:F2} + record/other {(plainSplit.TotalMs - plainSplit.WaitMs - plainSplit.DownloadMs - plainPle) / pn:F2}; submits/fwd {plainSplit.Submits / pn:F1}");
        o.AppendLine($"   verify fwd (ms each): total {specSplit.TotalMs / vn:F2} = wait {specSplit.WaitMs / vn:F2} + logits dl {specSplit.DownloadMs / vn:F2} + ple host {specPle / vn:F2} + record/other {(specSplit.TotalMs - specSplit.WaitMs - specSplit.DownloadMs - specPle) / vn:F2}; submits/fwd {specSplit.Submits / vn:F1}; fwds/round {vn / R:F2}");
        o.AppendLine($"   round (ms each): draft {draftMs / R:F2} | verify {verifyMs / R:F2} (fwd {specSplit.TotalMs / R:F2}, separate absorb {mt.AbsorbMs / R:F2}) | pre {rs.PreMs / R:F2} | accept {rs.AcceptMs / R:F2} | post {rs.PostMs / R:F2} (restore {mt.RestoreMs / R:F2}) | " +
                     $"unaccounted {(specMs - draftMs - verifyMs - rs.PreMs - rs.AcceptMs - rs.PostMs) / R:F2} | total {specMs / R:F2}");
    }
    o.AppendLine($"   accepted-per-round histogram: {string.Join(" ", rounds.GroupBy(x => x).OrderBy(g => g.Key).Select(g => $"{g.Key}:{g.Count()}"))}");
}

List<double> PfRun(int total, int hist, int reps, int prof, int chunk, StringBuilder? o)
{
    if (pfIds is null) throw new Exception("load ids first");
    int need = hist + total;
    var tps = new List<double>(); var sums = new Dictionary<string, double>(); double wallProf = 0;
    for (int r = -1; r < reps; r++)
    {
        int off = (Math.Max(r, 0) * 20011) % Math.Max(1, pfIds.Length - need);
        var ids = pfIds.AsSpan(off, need).ToArray();
        using var st = model.CreateState();
        for (int p = 0; p < hist; p += chunk)
        {
            int n = Math.Min(chunk, hist - p);
            using var w = model.Forward(ids.AsSpan(p, n), Enumerable.Range(p, n).ToArray(), -1, st);
        }
        if (prof > 0 && r >= 0)
        {
            VulkanQwen4ExpTransformerModel.StageProfile = true;
            VulkanQwen4ExpTransformerModel.StageTimestamps = prof == 2;
            model.TakeStageTimes();
        }
        var t0 = Stopwatch.GetTimestamp();
        for (int p = 0; p < total; p += chunk)
        {
            int n = Math.Min(chunk, total - p);
            using var lg = model.ForwardLastRowLogits(ids.AsSpan(hist + p, n), Enumerable.Range(hist + p, n).ToArray(), -1, st);   // the serving prefill's explicit request (#2239 P6)
        }
        double ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        if (prof > 0 && r >= 0)
        {
            foreach (var kv in model.TakeStageTimes()) sums[kv.Key] = sums.GetValueOrDefault(kv.Key) + kv.Value;
            VulkanQwen4ExpTransformerModel.StageProfile = false;
            VulkanQwen4ExpTransformerModel.StageTimestamps = false;
            wallProf += ms;
        }
        if (r >= 0) tps.Add(total * 1000.0 / ms);
    }
    if (o is not null)
    {
        var srt = tps.OrderBy(x => x).ToList();
        o.AppendLine($"pf total={total} hist={hist} chunk={chunk} prof={prof} reps={reps}: tok/s {string.Join(" ", tps.Select(x => x.ToString("F1")))} | median {srt[srt.Count / 2]:F1} min {srt[0]:F1} max {srt[^1]:F1}");
        if (prof > 0)
        {
            o.AppendLine($"   mean wall {wallProf / reps:F0} ms per {total}-token prefill; stage sum {sums.Values.Sum() / reps:F0} ms");
            foreach (var kv in sums.OrderByDescending(k => k.Value)) o.AppendLine($"   {kv.Key,-22} {kv.Value / reps,9:F1} ms {100 * kv.Value / Math.Max(1e-9, wallProf):F1}%");
        }
    }
    return tps;
}

void Setp(string name, string val)
{
    if (name.Contains(','))   // "P1,P2" "v1,v2": several switches flipped together (#2239 decode depth all-old vs all-new arm)
    {
        var ns = name.Split(','); var vs = val.Split(',');
        for (int i = 0; i < ns.Length; i++) Setp(ns[i], vs[Math.Min(i, vs.Length - 1)]);
        return;
    }
    if (name == "PleHost") { DotLLM.Cpu.Kernels.Qwen4ExpPleBranch.ParallelHost = val == "1" || val == "true"; return; }   // #2239 PLE host A/B arm (serial = 0)
    // Union of both sides (#2239): split at the LAST dot so "Kernels.Foo.Prop" reaches DotLLM.Vulkan.Kernels.Foo, and fall back to the
    // Kernels namespace so a bare "Foo.Prop" also resolves a kernel type.
    int dot = name.LastIndexOf('.');
    string typeName = name[..dot], propName = name[(dot + 1)..];
    var asm = typeof(VulkanQwen4ExpTransformerModel).Assembly;
    var t = asm.GetType("DotLLM.Vulkan." + typeName) ?? asm.GetType("DotLLM.Vulkan.Kernels." + typeName) ?? throw new Exception("no type " + typeName);
    var pi = t.GetProperty(propName, System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic) ?? throw new Exception("no prop");
    object v = pi.PropertyType == typeof(bool) ? (val == "1" || val == "true") : pi.PropertyType.IsEnum ? Enum.Parse(pi.PropertyType, val, true) : Convert.ChangeType(val, pi.PropertyType);   // enums: e.g. KvStorage F16 (#2239 P1)
    pi.SetValue(null, v);
}

void Exec(string line, StringBuilder o)
{
    var a = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
    if (a.Length == 0) return;
    switch (a[0])
    {
        case "set":
        {
            // set <Type.Prop> <value>: static property on the Vulkan model classes (internal ones included), int/bool.
            Setp(a[1], a[2]);
            o.AppendLine($"set {a[1]}={a[2]}");
            break;
        }
        case "abfwd":
        {
            // abfwd <rows> <reps> <ctx> <Prop> <valA> <valB>: interleaved A/B of a 1..N-row forward in one process.
            int rows = int.Parse(a[1]), reps = int.Parse(a[2]), ctx = int.Parse(a[3]);
            Setp(a[4], a[5]); TimeFwd(rows, ctx, 1); Setp(a[4], a[6]); TimeFwd(rows, ctx, 1);
            var ta = new List<double>(); var tb = new List<double>();
            for (int i = 0; i < reps; i++)
            {
                Setp(a[4], a[5]); TimeFwd(rows, ctx, 2 + i); ta.Add(TimeFwd(rows, ctx, 2 + i));   // first call warms the PLE table pages for this seed
                Setp(a[4], a[6]); tb.Add(TimeFwd(rows, ctx, 2 + i));
            }
            Setp(a[4], a[5]);
            ta.Sort(); tb.Sort();
            o.AppendLine($"abfwd rows={rows} ctx={ctx} {a[4]}: A={a[5]} min {ta[0]:F1} med {ta[ta.Count / 2]:F1} | B={a[6]} min {tb[0]:F1} med {tb[tb.Count / 2]:F1} ms");
            break;
        }
        case "sleep":   // sleep <seconds> : idle gap between blocks (the box throttles under minutes of sustained GPU load)
            Thread.Sleep(int.Parse(a[1]) * 1000);
            o.AppendLine($"slept {a[1]} s");
            break;
        case "decab":
        case "decstage":
        {
            // decab <ctx> <steps> <Prop> <valA> <valB> : prefill ONCE to ctx (2048-row chunks), then <steps> sequential 1-row decode steps,
            //   arms in A B B A order per 4 steps (the context grows by one token per step, as in llama-bench tg at depth).
            // decstage <ctx> <steps> : same prefill, then GPU-timestamp stage profile (PROBE_TS=1) of <steps> decode steps (#2239 decode depth).
            int ctx = int.Parse(a[1]), steps = int.Parse(a[2]);
            bool ab = a[0] == "decab";
            var ctxIds = Ids(ctx, 11);
            int vrows = int.TryParse(Environment.GetEnvironmentVariable("PROBE_ROWS"), out var pr) && pr > 0 ? pr : 1;   // #2299: 3 = an MTP K=2 verify step
            var stepIds = Ids((steps + 8) * vrows, 3);
            using var st = model.CreateState();
            for (int p = 0; p < ctx; p += 2048)
            {
                int n = Math.Min(2048, ctx - p);
                using var w = model.ForwardLastRowLogits(ctxIds.AsSpan(p, n), Enumerable.Range(p, n).ToArray(), -1, st);
            }
            int pos = ctx;
            double Step(int i)
            {
                var t0 = Stopwatch.GetTimestamp();
                using var lg = model.Forward(stepIds.AsSpan(i * vrows % (stepIds.Length - vrows), vrows), Enumerable.Range(pos, vrows).ToArray(), -1, st);
                pos += vrows;
                return Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            }
            if (ab) { Setp(a[3], a[4]); Step(0); Step(1); Setp(a[3], a[5]); Step(2); Step(3); }
            else for (int i = 0; i < 4; i++) Step(i);
            if (!ab)
            {
                VulkanQwen4ExpTransformerModel.StageProfile = true;
                VulkanQwen4ExpTransformerModel.StageTimestamps = true;
                model.TakeStageTimes();
                double tot = 0;
                var sums = new Dictionary<string, double>();
                for (int i = 0; i < steps; i++)
                {
                    tot += Step(4 + i);
                    foreach (var kv in model.TakeStageTimes()) sums[kv.Key] = sums.GetValueOrDefault(kv.Key) + kv.Value;
                }
                VulkanQwen4ExpTransformerModel.StageProfile = false;
                VulkanQwen4ExpTransformerModel.StageTimestamps = false;
                o.AppendLine($"decstage ctx={ctx} steps={steps}: forward {tot / steps:F2} ms, stages sum {sums.Values.Sum() / steps:F2} ms");
                foreach (var kv in sums.OrderByDescending(k => k.Value)) o.AppendLine($"   {kv.Key,-22} {kv.Value / steps,8:F3} ms");
                break;
            }
            var ta = new List<double>(); var tb = new List<double>();
            for (int i = 0; i < steps; i++)
            {
                bool isA = (i & 3) is 0 or 3;
                Setp(a[3], isA ? a[4] : a[5]);
                (isA ? ta : tb).Add(Step(4 + i));
            }
            Setp(a[3], a[4]);
            ta.Sort(); tb.Sort();
            static double q1(List<double> l) => l[l.Count / 4];
            static double q3(List<double> l) => l[3 * l.Count / 4];
            o.AppendLine($"decab ctx={ctx} steps={steps} {a[3]}: A={a[4]} min {ta[0]:F2} q1 {q1(ta):F2} med {ta[ta.Count / 2]:F2} q3 {q3(ta):F2} | " +
                         $"B={a[5]} min {tb[0]:F2} q1 {q1(tb):F2} med {tb[tb.Count / 2]:F2} q3 {q3(tb):F2} ms | med B/A {tb[tb.Count / 2] / ta[ta.Count / 2]:F3}");
            break;
        }
        case "realloc":
        {
            // realloc <padMiB>: #2239 P2 two-state: free + re-allocate the GR scratch at the same capacity after a kept pad allocation (placement probe).
            var mi = typeof(VulkanQwen4ExpTransformerModel).GetMethod("ReallocateGrScratchForTest", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;
            o.AppendLine("realloc " + (string)mi.Invoke(model, new object[] { long.Parse(a[1]) << 20 })!);
            break;
        }
        case "smallrow":
            VulkanQwen4ExpTransformerModel.SmallRowGemv = a[1] == "1";
            o.AppendLine("smallrow " + a[1]);
            break;
        case "ratio":
        {
            int rows = int.Parse(a[1]), reps = int.Parse(a[2]);
            TimeFwd(1, 16, 1); TimeFwd(rows, 16, 1);
            var t1 = new List<double>(); var tn = new List<double>();
            for (int i = 0; i < reps; i++) { t1.Add(TimeFwd(1, 16, 2 + i)); tn.Add(TimeFwd(rows, 16, 2 + i)); }
            t1.Sort(); tn.Sort();
            o.AppendLine($"ratio rows={rows}: 1-row med {t1[t1.Count / 2]:F1} min {t1[0]:F1} | {rows}-row med {tn[tn.Count / 2]:F1} min {tn[0]:F1} | med ratio {tn[tn.Count / 2] / t1[t1.Count / 2]:F2} min ratio {tn[0] / t1[0]:F2}");
            break;
        }
        case "grouped":
            model.MoeGroupedMinTokens = int.Parse(a[1]);
            o.AppendLine("grouped " + a[1]);
            break;
        case "text":
            realText = a[1] == "real";
            o.AppendLine("text " + a[1]);
            break;
        case "alt1":
        {
            // 1-row decode A/B, interleaved: multi-row MoE MMVQ off (min rows 2 = default) vs on at 1 row
            int reps = int.Parse(a[1]);
            var d = new List<double>(); var e = new List<double>();
            int saved = VulkanQwen4ExpTransformerModel.MoeMultiRowMinRows;
            TimeFwd(1, 16, 1);
            for (int i = 0; i < reps; i++)
            {
                VulkanQwen4ExpTransformerModel.MoeMultiRowMinRows = 2; d.Add(TimeFwd(1, 16, 2 + i));
                VulkanQwen4ExpTransformerModel.MoeMultiRowMinRows = 1; e.Add(TimeFwd(1, 16, 2 + i));
            }
            VulkanQwen4ExpTransformerModel.MoeMultiRowMinRows = saved;
            d.Sort(); e.Sort();
            o.AppendLine($"alt1: default 1-row med {d[d.Count / 2]:F1} min {d[0]:F1} | MR-at-1-row med {e[e.Count / 2]:F1} min {e[0]:F1}");
            break;
        }
        case "moemr":
            VulkanQwen4ExpTransformerModel.MoeMultiRowMinRows = int.Parse(a[1]);
            o.AppendLine("moemr " + a[1]);
            break;
        case "split":
            VulkanQwen4ExpTransformerModel.SplitAbove = int.Parse(a[1]);
            o.AppendLine("split " + a[1]);
            break;
        case "env":
        {
            var kv = a[1].Split('=', 2);
            Environment.SetEnvironmentVariable(kv[0], kv[1].Length == 0 ? null : kv[1]);
            o.AppendLine($"env {a[1]}");
            break;
        }
        case "fwd":
        {
            int rows = int.Parse(a[1]), reps = int.Parse(a[2]), ctx = a.Length > 3 ? int.Parse(a[3]) : 16;
            TimeFwd(rows, ctx, 1);   // warm
            var t = new List<double>();
            for (int i = 0; i < reps; i++) t.Add(TimeFwd(rows, ctx, 2 + i));
            t.Sort();
            o.AppendLine($"fwd rows={rows} ctx={ctx} reps={reps}: min {t[0]:F1} med {t[t.Count / 2]:F1} mean {t.Average():F1} max {t[^1]:F1} ms");
            break;
        }
        case "attach":
        {
            var t0 = Stopwatch.GetTimestamp();
            long live0 = device.ResidentLiveBytes();
            model.AttachMtpHead(a[1]);
            long live1 = device.ResidentLiveBytes();
            o.AppendLine($"attach: {Stopwatch.GetElapsedTime(t0).TotalSeconds:F1} s, SupportsMtp={model.SupportsMtp}, requantised={model.MtpHeadRequantized}, resident live {live0 / 1073741824.0:F2} -> {live1 / 1073741824.0:F2} GiB (+{(live1 - live0) / 1073741824.0:F2})");
            break;
        }
        case "standin":   // standin <trunkQsaLayer> : benchmark-only head from a trunk layer (no extra device memory)
            model.AttachStandInMtpHead(int.Parse(a[1]));
            o.AppendLine($"standin head from layer {a[1]}: SupportsMtp={model.SupportsMtp}");
            break;
        case "spec":   // spec <ctx> <n> <k> : the shared long text, ctx tokens
            SpecRun(Ids(int.Parse(a[1]), 11), int.Parse(a[2]), int.Parse(a[3]), o, "spec");
            break;
        case "hybab":   // hybab <copy|json|prose> <tokens> <reps> <arm,arm,...> : #2290 forced/suffix drafting vs MTP, interleaved, through TextGenerator (needs `attach`)
            HybridAb.Run(model, tok, a, o);
            break;
        case "lorab":   // lorab <promptIdx|all> <tokens> <reps> <arm,arm,...> [amp] : #2291 MTP under a LoRA adapter vs plain under it, interleaved, through TextGenerator (needs `attach`)
            AdapterAb.Run(model, tok, prompts, a, o);
            break;
        case "branchgate":   // branchgate <promptIdx|all> <tokens> <k> : #2291 phase 3 gate: first-draft rejected while the head's runner-up is the target's token (needs `attach`)
            BranchGate.Run(model, tok, prompts, a, o);
            break;
        case "forcedscan":   // forcedscan <tokens> : #2290 fraction of JSON-schema steps with exactly one legal token along the model's own output
            HybridAb.ForcedScan(model, tok, a, o);
            break;
        case "specp":  // specp <promptIdx|all> <n> <k> : the short chat/code prompts
        {
            for (int pi = 0; pi < prompts.Length; pi++)
                if (a[1] == "all" || a[1] == pi.ToString())
                    SpecRun(tok.Encode(prompts[pi]).ToArray(), int.Parse(a[2]), int.Parse(a[3]), o, $"prompt{pi}");
            break;
        }
        case "tapdiv":   // tapdiv <promptIdx> <R> <skip> <layer> : #2290 sub-layer taps of one layer, row 0 of an R-row verify forward vs the same token run 1-row (identical state): the first tap that differs
        {
            int pi = int.Parse(a[1]), R = int.Parse(a[2]), skip = int.Parse(a[3]), layer = int.Parse(a[4]);
            var pids = tok.Encode(prompts[pi]).ToArray();
            int cap = pids.Length + skip + R + 8;
            var seq = new List<int>(pids);
            model.ResetSequenceState();
            using (var kv = model.CreateKvCache(cap))
            {
                var last = LastRow(model.Forward(pids, Enumerable.Range(0, pids.Length).ToArray(), -1, kv, true));
                for (int i = 0; i < skip + R; i++) { int t = ArgMaxOf(last); seq.Add(t); last = LastRow(model.Forward([t], [seq.Count - 1], -1, kv, true)); }
            }
            int s0 = pids.Length + skip;
            var toks = seq.GetRange(s0, R).ToArray();
            var posn = Enumerable.Range(s0, R).ToArray();
            void BuildPlain(VulkanNemotronHKvCache kvc)
            {
                model.Forward(pids, Enumerable.Range(0, pids.Length).ToArray(), -1, kvc, true).Dispose();
                for (int q = pids.Length; q < s0; q++) model.Forward([seq[q]], [q], -1, kvc, true).Dispose();
            }
            List<(string Name, int Rows, int Width, float[] Data)> one, batch;
            model.ResetSequenceState();
            using (var kv = model.CreateKvCache(cap))
            {
                BuildPlain(kv);
                model.TapLayer = layer;
                model.Forward([toks[0]], [posn[0]], -1, kv, true).Dispose();
                one = model.TakeTaps(); model.TapLayer = -1;
            }
            model.ResetSequenceState();
            using (var kv = model.CreateKvCache(cap))
            {
                BuildPlain(kv);
                model.TapLayer = layer;
                model.ForwardWithRecurrentSnapshots(toks, posn, -1, kv, null).Dispose();
                batch = model.TakeTaps(); model.TapLayer = -1;
            }
            o.AppendLine($"tapdiv prompt{pi} skip={skip} layer {layer} ({cfg.HybridLayout!.LayerKind[layer]}): row 0 of {R} rows vs 1-row, {one.Count} / {batch.Count} taps");
            foreach (var t1 in one)
            {
                var tb = batch.FirstOrDefault(x => x.Name == t1.Name);
                if (tb.Data is null) { o.AppendLine($"   {t1.Name,-22} (missing in the batch forward)"); continue; }
                double mx = 0, mag = 0; int differ = 0;
                for (int i = 0; i < t1.Width; i++)
                {
                    float x1 = t1.Data[i], x2 = tb.Data[i];
                    if (x1 != x2) differ++;
                    mx = Math.Max(mx, Math.Abs((double)x1 - x2)); mag = Math.Max(mag, Math.Abs(x1));
                }
                o.AppendLine($"   {t1.Name,-22} width {t1.Width,6} differing {differ,6}  maxdiff {mx,10:G3}  maxabs {mag,10:G3}  rel {mx / Math.Max(mag, 1e-30),10:G3}");
            }
            break;
        }
        case "layerdiv":   // layerdiv <promptIdx> <R> <skip> : per-layer residual of row j of an R-row verify forward vs the same token run 1-row (identical state), first divergent layer
        {
            int pi = int.Parse(a[1]), R = int.Parse(a[2]), skip = a.Length > 3 ? int.Parse(a[3]) : 0;
            var pids = tok.Encode(prompts[pi]).ToArray();
            int cap = pids.Length + skip + R + 8;
            // Greedy continuation from the plain 1-row run: the tokens to verify.
            var seq = new List<int>(pids);
            model.ResetSequenceState();
            using (var kv = model.CreateKvCache(cap))
            {
                var last = LastRow(model.Forward(pids, Enumerable.Range(0, pids.Length).ToArray(), -1, kv, true));
                for (int i = 0; i < skip + R; i++) { int t = ArgMaxOf(last); seq.Add(t); last = LastRow(model.Forward([t], [seq.Count - 1], -1, kv, true)); }
            }
            int s = pids.Length + skip;
            var toks = seq.GetRange(s, R).ToArray();
            var posn = Enumerable.Range(s, R).ToArray();
            void BuildPlain(VulkanNemotronHKvCache kvc)
            {
                model.Forward(pids, Enumerable.Range(0, pids.Length).ToArray(), -1, kvc, true).Dispose();
                for (int q = pids.Length; q < s; q++) model.Forward([seq[q]], [q], -1, kvc, true).Dispose();
            }
            var oneRow = new List<Dictionary<int, float[]>>();   // per verified token: layer -> residual (1 x row)
            model.ResetSequenceState();
            using (var kv = model.CreateKvCache(cap))
            {
                BuildPlain(kv);
                for (int j = 0; j < R; j++)
                {
                    var d = new Dictionary<int, float[]>();
                    model.Trace = (name, data, t, row) => { int il = int.Parse(name.Split('.')[1]); d[il] = (float[])data.Clone(); };
                    model.Forward([toks[j]], [posn[j]], -1, kv, true).Dispose();
                    model.Trace = null;
                    oneRow.Add(d);
                }
            }
            var batch = new Dictionary<int, float[]>();
            int rowLen = 0;
            model.ResetSequenceState();
            using (var kv = model.CreateKvCache(cap))
            {
                BuildPlain(kv);
                model.Trace = (name, data, t, row) => { int il = int.Parse(name.Split('.')[1]); batch[il] = (float[])data.Clone(); rowLen = row; };
                model.ForwardWithRecurrentSnapshots(toks, posn, -1, kv, null).Dispose();
                model.Trace = null;
            }
            for (int j = 0; j < R; j++)
            {
                int first = -1; var lineSb = new StringBuilder();
                for (int il = 0; il < cfg.NumLayers; il++)
                {
                    var one = oneRow[j][il]; var b = batch[il];
                    double mx = 0, mag = 0; bool eq = true;
                    for (int i = 0; i < rowLen; i++)
                    {
                        float x1 = one[i], x2 = b[j * rowLen + i];
                        if (x1 != x2) eq = false;
                        mx = Math.Max(mx, Math.Abs((double)x1 - x2)); mag = Math.Max(mag, Math.Abs(x1));
                    }
                    if (!eq && first < 0) first = il;
                    lineSb.Append(eq ? "=" : (mx / Math.Max(mag, 1e-9) < 1e-6 ? "u" : mx / Math.Max(mag, 1e-9) < 1e-4 ? "m" : "X"));
                    if (il < 8 && j == 0) o.AppendLine($"   L{il} maxdiff {mx:G3} maxabs {mag:G3} rel {mx / Math.Max(mag, 1e-9):G3}");
                }
                string kinds = string.Concat(Enumerable.Range(0, cfg.NumLayers).Select(il => cfg.HybridLayout!.LayerKind[il] == DotLLM.Core.Models.HybridLayerKind.GatedDeltaNet ? 'g' : 'a'));
                o.AppendLine($"layerdiv prompt{pi} skip={skip} row {j}: first divergent layer {first} ({(first >= 0 ? kinds[first].ToString() : "-")})");
                o.AppendLine($"   kinds {kinds}");
                o.AppendLine($"   rel   {lineSb}   (= identical, u <1e-6, m <1e-4, X larger)");
            }
            break;
        }
        case "rowident":   // rowident <promptIdx|all> <gen> <rows> <stride> : verify-row logits vs the plain 1-row run, per row index (#820 greedy identity)
        {
            int gen = int.Parse(a[2]), R = int.Parse(a[3]), stride = int.Parse(a[4]);
            var agg = new RowIdentAgg(R);
            for (int pi = 0; pi < prompts.Length; pi++)
            {
                if (a[1] != "all" && a[1] != pi.ToString()) continue;
                var pids = tok.Encode(prompts[pi]).ToArray();
                // ROWIDENT_PREFIX=N: put N tokens of the shared long text in front of the prompt (the attention kernels differ most at long context).
                if (int.TryParse(Environment.GetEnvironmentVariable("ROWIDENT_PREFIX"), out int pre) && pre > 0)
                    pids = Ids(pre, 11).Concat(pids).ToArray();
                // Plain greedy run, 1-row decode: the reference tokens and the reference logits (state built by 1-row steps).
                int cap = Math.Min(pids.Length + gen + R + 8, model.DenseContextLimit);
                var seq = new List<int>(pids);
                var refRows = new List<float[]>();   // refRows[i] = logits after consuming seq[0..pids.Length+i-1+1)... see below
                model.ResetSequenceState();
                using (var kv = model.CreateKvCache(cap))
                {
                    var last = LastRow(model.Forward(pids, Enumerable.Range(0, pids.Length).ToArray(), -1, kv, true));
                    refRows.Add(last);   // refRows[0] = logits for the token after the prompt
                    for (int i = 0; i < gen + R; i++)
                    {
                        int t = ArgMaxOf(last); seq.Add(t);
                        last = LastRow(model.Forward([t], [seq.Count - 1], -1, kv, true));
                        refRows.Add(last);
                    }
                }
                // Windows: state = prefill of seq[0..s) (kernels of the verify/prefill family), then verify seq[s..s+R) and compare row j with refRows[s - pids.Length + j + 1]...
                for (int s = pids.Length; s <= pids.Length + gen; s += stride)
                {
                    var toks = seq.GetRange(s, R).ToArray();
                    var pos = Enumerable.Range(s, R).ToArray();
                    var refs = Enumerable.Range(0, R).Select(j => refRows[s - pids.Length + j + 1]).ToArray();
                    // (A) 1-row replay on a prefill-built state; (B) one R-row verify forward on an identical state.
                    float[][] rowsA = new float[R][], rowsB = new float[R][];
                    // State at s: "plain" = the prompt prefill, then 1-row steps (exactly the reference run's state, so only the verify kernels differ);
                    // "prefill" = one prefill over seq[0..s) (the >= 9-row path builds the generated tokens' state).
                    bool plainState = a.Length <= 5 || a[5] == "plain";
                    void BuildState(VulkanNemotronHKvCache kvc)
                    {
                        if (!plainState) { model.Forward(seq.GetRange(0, s).ToArray(), Enumerable.Range(0, s).ToArray(), -1, kvc, true).Dispose(); return; }
                        model.Forward(pids, Enumerable.Range(0, pids.Length).ToArray(), -1, kvc, true).Dispose();
                        for (int q = pids.Length; q < s; q++) model.Forward([seq[q]], [q], -1, kvc, true).Dispose();
                    }
                    model.ResetSequenceState();
                    using (var kv = model.CreateKvCache(cap))
                    {
                        BuildState(kv);
                        for (int j = 0; j < R; j++) rowsA[j] = LastRow(model.Forward([toks[j]], [pos[j]], -1, kv, true));
                    }
                    model.ResetSequenceState();
                    using (var kv = model.CreateKvCache(cap))
                    {
                        BuildState(kv);
                        using var lg = model.ForwardWithRecurrentSnapshots(toks, pos, -1, kv, null);
                        unsafe { for (int j = 0; j < R; j++) rowsB[j] = new ReadOnlySpan<float>((void*)(lg.DataPointer + (nint)((long)j * vocab * 4)), vocab).ToArray(); }
                    }
                    for (int j = 0; j < R; j++) { agg.Add(0, j, refs[j], rowsA[j]); agg.Add(1, j, refs[j], rowsB[j]); }
                }
            }
            o.Append(agg.Report());
            break;
        }
        case "calib":   // calib <promptIdx> <n> : n zero-draft MTP rounds (#906 calibration) vs n plain 1-row steps, per-step ms (needs an attached head)
        {
            var pids = tok.Encode(prompts[int.Parse(a[1])]).ToArray();
            int n = int.Parse(a[2]);
            int cap = Math.Min(pids.Length + 2 * n + 16, model.DenseContextLimit);
            var plainMs = new List<double>(); var zeroMs = new List<double>();
            model.ResetSequenceState();
            using (var kv = model.CreateKvCache(cap))
            {
                var last = LastRow(model.Forward(pids, Enumerable.Range(0, pids.Length).ToArray(), -1, kv, true));
                int t = ArgMaxOf(last);
                for (int i = 0; i < n; i++)
                {
                    var t0 = Stopwatch.GetTimestamp();
                    last = LastRow(model.Forward([t], [pids.Length + i], -1, kv, true));
                    plainMs.Add(Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
                    t = ArgMaxOf(last);
                }
            }
            model.ResetSequenceState();
            using (var kv = model.CreateKvCache(cap))
            {
                using var st = model.CreateMtpState(kv.MaxLength)!;
                var last = LastRow(model.Forward(pids, Enumerable.Range(0, pids.Length).ToArray(), -1, kv, null, st, true));
                var gen = new List<int> { ArgMaxOf(last) };
                var dec = new MtpSpeculativeDecoder(greedy: true);
                var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 0f });
                var buf = new int[2];
                for (int i = 0; i < n; i++)
                {
                    var t0 = Stopwatch.GetTimestamp();
                    var r = dec.DraftAndVerify(model, kv, st, pipeline, gen, null, pids.Length + i, vocab, 0, buf, allowZeroDraft: true);
                    zeroMs.Add(Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
                    gen.Add(buf[0]);
                }
            }
            string F(List<double> l) => string.Join(" ", l.Select(x => x.ToString("F0")));
            var ps = plainMs.OrderBy(x => x).ToList(); var zs = zeroMs.OrderBy(x => x).ToList();
            o.AppendLine($"calib prompt{a[1]} n={n}: plain per step ms [{F(plainMs)}] median {ps[ps.Count / 2]:F1}");
            o.AppendLine($"calib prompt{a[1]} n={n}: zero-draft round ms [{F(zeroMs)}] median {zs[zs.Count / 2]:F1}");
            break;
        }
        case "pfill":   // pfill <rows> <reps> <prefetch 0|1> : prefill of FRESH random ids (cold table pages) from position 0, wall ms
        {
            int rows = int.Parse(a[1]), reps = int.Parse(a[2]);
            VulkanQwen4ExpTransformerModel.NgramPrefetch = a[3] == "1";
            var t = new List<double>();
            var rnd = new Random(Environment.TickCount);
            for (int i = 0; i < reps; i++)
            {
                var ids = Enumerable.Range(0, rows).Select(_ => rnd.Next(1000, Math.Max(2000, vocab - 10))).ToArray();
                using var st = model.CreateState();
                var t0 = Stopwatch.GetTimestamp();
                using var lg = model.Forward(ids, Enumerable.Range(0, rows).ToArray(), -1, st);
                t.Add(Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
            }
            VulkanQwen4ExpTransformerModel.NgramPrefetch = true;
            var ps = model.PleTableStats;
            o.AppendLine($"pfill rows={rows} prefetch={a[3]}: ms [{string.Join(", ", t.Select(x => x.ToString("F0")))}] median {t.OrderBy(x => x).ElementAt(t.Count / 2):F0}" +
                         (ps is { } s ? $" | table requests {s.Requests} rows {s.Rows} pages {s.UniquePages} waitMs {s.WaitMicros / 1000}" : ""));
            break;
        }
        case "canary":   // canary <mib> <count> : memtest on a SECOND VulkanDevice in this process (does a failed submit there leave the model's device usable?)
        {
            long bytes = long.Parse(a[1]) << 20; int count = int.Parse(a[2]);
            using var dev2 = VulkanDevice.Create();
            var bufs = new List<VulkanDevice.Buffer>();
            int ok = 0;
            try
            {
                var first = dev2.AllocateDeviceLocal(bytes); bufs.Add(first);
                for (int i = 0; i < count; i++)
                {
                    var b = dev2.AllocateDeviceLocal(bytes); bufs.Add(b);
                    dev2.CopyBufferSynchronous(first, b, (ulong)bytes);
                    ok++;
                }
            }
            catch (Exception e) { o.AppendLine($"canary stopped: {e.GetType().Name}: {e.Message.Substring(0, Math.Min(100, e.Message.Length))}"); }
            o.AppendLine($"canary: {ok} x {a[1]} MiB on device 2 (model device live {device.ResidentLiveBytes() / 1073741824.0:F2} GiB, device 2 live {dev2.ResidentLiveBytes() / 1073741824.0:F2} GiB)");
            foreach (var b in bufs) b.Dispose();
            break;
        }
        case "memtest":   // memtest <mib> <count> : how many extra <mib> buffers can be allocated AND used (copy) after the model is resident
        {
            long bytes = long.Parse(a[1]) << 20; int count = int.Parse(a[2]);
            var bufs = new List<VulkanDevice.Buffer>();
            int ok = 0;
            try
            {
                var first = device.AllocateDeviceLocal(bytes); bufs.Add(first);
                for (int i = 0; i < count; i++)
                {
                    var b = device.AllocateDeviceLocal(bytes); bufs.Add(b);
                    device.CopyBufferSynchronous(first, b, (ulong)bytes);
                    ok++;
                }
            }
            catch (Exception e) { o.AppendLine($"memtest stopped: {e.GetType().Name}: {e.Message.Substring(0, Math.Min(120, e.Message.Length))}"); }
            o.AppendLine($"memtest: {ok} x {a[1]} MiB extra buffers allocated+used (resident live now {device.ResidentLiveBytes() / 1073741824.0:F2} GiB, other processes {(device.ReadOtherProcessPressure()?.OtherBytes ?? 0) / 1073741824.0:F2} GiB); heap0 fallback bytes {device.FallbackBytesOnHeap(0)}, heap1 {device.FallbackBytesOnHeap(1)}");
            foreach (var b in bufs) b.Dispose();
            break;
        }
        case "vtime":   // vtime <ctx> <rows> <reps> : the verify forward by ingredient (needs an attached head)
        {
            int ctx = int.Parse(a[1]), rows = int.Parse(a[2]), reps = int.Parse(a[3]);
            var ctxIds = Ids(ctx, 11); var ids = Ids(rows, 5);
            var res = new Dictionary<string, List<double>> { ["plain"] = new(), ["snap"] = new(), ["mtp"] = new(), ["snap+mtp"] = new() };
            for (int rep = 0; rep <= reps; rep++)
                foreach (var mode in res.Keys.ToArray())
                {
                    model.ResetSequenceState();
                    using var kv = model.CreateKvCache(Math.Min(ctx + rows + 16, model.DenseContextLimit));
                    using var st = model.CreateMtpState(kv.MaxLength)!;
                    bool useMtp = mode.Contains("mtp"), useSnap = mode.Contains("snap");
                    for (int p = 0; p < ctx; p += 512)
                    {
                        int m = Math.Min(512, ctx - p);
                        using var w = model.Forward(ctxIds.AsSpan(p, m), Enumerable.Range(p, m).ToArray(), -1, kv, null, st, true);
                    }
                    var pos = Enumerable.Range(ctx, rows).ToArray();
                    var t0 = Stopwatch.GetTimestamp();
                    using var lg = useSnap ? model.ForwardWithRecurrentSnapshots(ids, pos, -1, kv, useMtp ? st : null)
                                           : model.Forward(ids, pos, -1, kv, null, useMtp ? st : null);
                    double ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                    if (rep > 0) res[mode].Add(ms);
                }
            o.AppendLine($"vtime ctx={ctx} rows={rows}: " + string.Join(" | ", res.Select(kv => $"{kv.Key} med {kv.Value.OrderBy(x => x).ElementAt(kv.Value.Count / 2):F1} min {kv.Value.Min():F1}")));
            break;
        }
        case "vstage":   // vstage <ctx> <rows> <reps> : split-submit stages of the real verify forward (snapshots + MTP absorb)
        {
            int ctx = int.Parse(a[1]), rows = int.Parse(a[2]), reps = int.Parse(a[3]);
            var ctxIds = Ids(ctx, 11); var ids = Ids(rows, 5);
            var sums = new Dictionary<string, double>(); double tot = 0, absorb = 0;
            for (int rep = 0; rep <= reps; rep++)
            {
                model.ResetSequenceState();
                using var kv = model.CreateKvCache(Math.Min(ctx + rows + 16, model.DenseContextLimit));
                using var st = model.CreateMtpState(kv.MaxLength)!;
                for (int p = 0; p < ctx; p += 512)
                {
                    int m = Math.Min(512, ctx - p);
                    using var w = model.Forward(ctxIds.AsSpan(p, m), Enumerable.Range(p, m).ToArray(), -1, kv, null, st, true);
                }
                VulkanQwen4ExpTransformerModel.StageProfile = true;
                model.TakeStageTimes(); model.ResetMtpTimings();
                var t0 = Stopwatch.GetTimestamp();
                using (var lg = model.ForwardWithRecurrentSnapshots(ids, Enumerable.Range(ctx, rows).ToArray(), -1, kv, st)) { }
                double ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                VulkanQwen4ExpTransformerModel.StageProfile = false;
                if (rep == 0) continue;
                tot += ms; absorb += model.MtpTimings.AbsorbMs;
                foreach (var kv2 in model.TakeStageTimes()) sums[kv2.Key] = sums.GetValueOrDefault(kv2.Key) + kv2.Value;
            }
            o.AppendLine($"vstage ctx={ctx} rows={rows}: forward {tot / reps:F1} ms (absorb {absorb / reps:F1} ms inside), stages sum {sums.Values.Sum() / reps:F1} ms");
            foreach (var kv3 in sums.OrderByDescending(k => k.Value)) o.AppendLine($"   {kv3.Key,-22} {kv3.Value / reps,8:F2} ms");
            break;
        }
        case "curve":   // curve <ids.i32> <prefix> <n> <rows> <stride> : Vulkan position curve (raises the all-row logits limit to <rows>)
        {
            int rows = int.Parse(a[4]);
            model.TrySetAllRowLogitsLimit(rows);
            var cids = MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(a[1]).AsSpan()).ToArray();
            using var cst = model.CreateState();
            KlCurve.Run((c, p) => model.Forward(c, p, -1, cst), cids, a[2], int.Parse(a[3]), rows, int.Parse(a[5]), vocab, s => Log(s));
            o.AppendLine($"curve {a[2]} done");
            break;
        }
        case "allrows":   // allrows <n> : ask for a logit row per input position up to n rows (raises the limit; it never lowers)
            o.AppendLine($"allrows {a[1]}: {model.TrySetAllRowLogitsLimit(int.Parse(a[1]))}, limit now {model.MaxAllRowLogitsLength}");
            break;
        case "draft":
        {
            // MTP draft-step proxy (#820): GR-read, QSA, GR-write, GR-read, MoE, GR-write, head mixer, LM head, host argmax - 1 row, one submit
            int reps = int.Parse(a[1]), ctx = a.Length > 2 ? int.Parse(a[2]) : 16;
            using var st = model.CreateState();
            var ctxIds = Ids(ctx, 11);
            using (var w = model.Forward(ctxIds, Enumerable.Range(0, ctx).ToArray(), -1, st)) { }
            model.ProbeDraftStepMs(st, 3);
            var t = model.ProbeDraftStepMs(st, reps).OrderBy(x => x).ToArray();
            o.AppendLine($"draft proxy ctx={ctx} reps={reps}: min {t[0]:F2} med {t[t.Length / 2]:F2} mean {t.Average():F2} max {t[^1]:F2} ms");
            break;
        }
        case "ids":   // ids <file.i32> : real-text token ids (mkids) used by pf instead of the repeated probe prompts
            pfIds = MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(a[1]).AsSpan()).ToArray();
            o.AppendLine($"ids {pfIds.Length} tokens");
            break;
        case "wiki":   // wiki 0|1 : dump/kl/fwd use the real wikitext ids loaded by `ids` instead of the repeated probe prompts
            wikiIds = a[1] != "0"; o.AppendLine($"wiki {wikiIds}");
            break;
        case "qsasplits":   // qsasplits N : cap the gather-attention KV splits (0 = off); a harmless summation-order change, the KL noise-floor control
        {
            var qt = typeof(VulkanQwen4ExpTransformerModel).Assembly.GetType("DotLLM.Vulkan.VulkanQwen4ExpQsa")!;
            qt.GetProperty("SplitsOverride", System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic)!.SetValue(null, int.Parse(a[1]));
            o.AppendLine($"qsasplits {a[1]}");
            break;
        }
        case "qsacm":   // qsacm 0|1 : cooperative-matrix QSA gather attention off/on (#1356 in-process A/B)
            DotLLM.Vulkan.Kernels.Qwen4ExpQsaKernels.CoopmatGather = a[1] != "0";
            o.AppendLine($"qsacm {DotLLM.Vulkan.Kernels.Qwen4ExpQsaKernels.CoopmatGather}");
            break;
        case "perturb":   // perturb <target> <after1|after2..> | perturb off : suppress dispatches between stage markers (#1334; timing attribution only, outputs are garbage)
        {
            var mt = typeof(VulkanQwen4ExpTransformerModel).Assembly.GetType("DotLLM.Vulkan.VulkanQwen3MoeHybridTransformerModel")!;
            const System.Reflection.BindingFlags bf = System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic;
            bool off = a[1] == "off";
            mt.GetProperty("PerturbTarget", bf)!.SetValue(null, off ? null : a[1]);
            mt.GetProperty("PerturbAfter", bf)!.SetValue(null, off ? Array.Empty<string>() : a[2].Split('|'));
            o.AppendLine(off ? "perturb off" : $"perturb target={a[1]} after={a[2]}");
            break;
        }
        case "pf":
        {
            // pf <total> <hist> <reps> [prof=0|1|2] [chunk=MaxRowsPerForward]: #1334 prefill throughput. Per rep: fresh state, untimed prefill of <hist> tokens,
            // then <total> tokens prefilled in chunks (the engine's chunking), last-row logits only. Reports tok/s per rep + median/range.
            // prof 1 = split-submit stage times, 2 = GPU-timestamp stage times (those runs are NOT throughput numbers). One untimed warm-up rep precedes the timed ones.
            int total = int.Parse(a[1]), hist = int.Parse(a[2]), reps = int.Parse(a[3]);
            int prof = a.Length > 4 ? int.Parse(a[4]) : 0;
            int chunk = a.Length > 5 ? int.Parse(a[5]) : model.MaxRowsPerForward;
            PfRun(total, hist, reps, prof, chunk, o);
            break;
        }
        case "abpf":
        {
            // abpf <total> <reps> <blocks> <env|set> <NAME> <valA> <valB> [chunk]: #2239 V4 interleaved prefill A/B in this process. Blocks run A B, B A, B A, A B
            // (palindromic), each block = pf <total> 0 <reps> (own untimed warm-up rep). Prints per-block medians, per-arm range and the per-block ratio B/A.
            // env value "-" unsets the variable.
            int total = int.Parse(a[1]), reps = int.Parse(a[2]), blocks = int.Parse(a[3]);
            string kind = a[4], name = a[5], va = a[6], vb = a[7];
            int chunk = a.Length > 8 ? int.Parse(a[8]) : model.MaxRowsPerForward;
            void SetArm(string v) { if (kind == "env") Environment.SetEnvironmentVariable(name, v == "-" ? null : v); else Setp(name, v); }
            var meds = new Dictionary<string, List<double>> { [va] = new(), [vb] = new() };
            var all = new Dictionary<string, List<double>> { [va] = new(), [vb] = new() };
            for (int b = 0; b < blocks; b++)
            {
                string[] order = (b % 4) switch { 0 => new[] { va, vb }, 1 => new[] { vb, va }, 2 => new[] { vb, va }, _ => new[] { va, vb } };
                foreach (var v in order)
                {
                    SetArm(v);
                    var tps = PfRun(total, 0, reps, 0, chunk, null);
                    var srt = tps.OrderBy(x => x).ToList();
                    meds[v].Add(srt[srt.Count / 2]); all[v].AddRange(tps);
                    o.AppendLine($"   block {b} {name}={v}: {string.Join(" ", tps.Select(x => x.ToString("F1")))} med {srt[srt.Count / 2]:F1}");
                }
            }
            SetArm(va);
            var ratios = meds[va].Zip(meds[vb], (x, y) => y / x).OrderBy(x => x).ToList();
            o.AppendLine($"abpf total={total} {name}: A={va} med-of-blocks {meds[va].OrderBy(x => x).ElementAt(meds[va].Count / 2):F1} range {all[va].Min():F1}-{all[va].Max():F1} | " +
                         $"B={vb} med-of-blocks {meds[vb].OrderBy(x => x).ElementAt(meds[vb].Count / 2):F1} range {all[vb].Min():F1}-{all[vb].Max():F1} | B/A block ratios {string.Join(" ", ratios.Select(x => x.ToString("F3")))}");
            break;
        }
        case "strace":
        {
            // strace <total> <reps> [ctx=0]: #2239 split-gap per-submission host/GPU attribution of a <total>-row forward (wiki ids when loaded).
            // One untimed warm-up forward, then <reps> traced forwards (fresh state each). Also prints descriptor writes / dispatches per forward.
            int total = int.Parse(a[1]), reps = int.Parse(a[2]), ctx = a.Length > 3 ? int.Parse(a[3]) : 0;
            int[] TIds(int n, int r) => pfIds is not null ? pfIds.AsSpan((r * 20011) % Math.Max(1, pfIds.Length - n - ctx), n + ctx).ToArray() : Ids(n + ctx, 2 + r);
            double wall = 0;
            for (int r = -1; r < reps; r++)
            {
                var ids = TIds(total, Math.Max(r, 0));
                using var st = model.CreateState();
                if (ctx > 0) { using var w = model.Forward(ids.AsSpan(0, ctx), Enumerable.Range(0, ctx).ToArray(), -1, st); }
                VulkanQwen4ExpTransformerModel.SplitTraceEnabled = r >= 0;
                var t0 = Stopwatch.GetTimestamp();
                using var lg = model.Forward(ids.AsSpan(ctx, total), Enumerable.Range(ctx, total).ToArray(), -1, st);
                if (r >= 0) wall += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                VulkanQwen4ExpTransformerModel.SplitTraceEnabled = false;
            }
            o.AppendLine($"strace total={total} ctx={ctx} reps={reps}: caller wall {wall / reps:F1} ms ({total * 1000.0 * reps / wall:F1} tok/s incl. trace overhead)");
            o.Append(model.TakeSplitTraceReport());
            break;
        }
        case "dumpcounts":
        {
            // dumpcounts <rows> <file>: #2239 prefill-B: per-expert routed-row counts of the LAST MoE layer of one <rows>-row forward (real text when `ids` is loaded), for `moetile`.
            int rows = int.Parse(a[1]);
            using (var st = model.CreateState())
            {
                var ids = pfIds is not null ? pfIds.AsSpan(0, rows).ToArray() : Ids(rows, 3);
                using var lg = model.Forward(ids, Enumerable.Range(0, rows).ToArray(), -1, st);
            }
            const System.Reflection.BindingFlags bfi = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public;
            var core = typeof(VulkanQwen4ExpTransformerModel).GetField("_core", bfi)!.GetValue(model)!;
            var stt = core.GetType().GetField("_state", bfi)!.GetValue(core)!;
            var offBuf = (VulkanDevice.Buffer)stt.GetType().GetProperty("MoeGroupOffsets")!.GetValue(stt)!;
            int ne = cfg.Moe!.NumExperts;
            var raw = new float[ne + 1];
            device.Download(offBuf, raw.AsSpan());
            var offs = raw.Select(BitConverter.SingleToUInt32Bits).ToArray();
            var cnt = Enumerable.Range(0, ne).Select(e => (int)(offs[e + 1] - offs[e])).ToArray();
            File.WriteAllText(a[2], string.Join(" ", cnt));
            o.AppendLine($"dumpcounts rows={rows}: total {cnt.Sum()} max {cnt.Max()} zero {cnt.Count(c => c == 0)} -> {a[2]}");
            o.AppendLine($"   MoeTileSplitLayers={core.GetType().GetProperty("MoeTileSplitLayers", bfi)!.GetValue(core)} GrNormInjectReads={typeof(VulkanQwen4ExpTransformerModel).GetProperty("GrNormInjectReads", bfi)!.GetValue(model)}");
            break;
        }
        case "census":
        {
            // census <rows> [ctx=0] [seed=2]: #2239 S0 per-layer MoE arm census of ONE forward (counter deltas per layer; no timing). Prints layer classes + paths.
            int rows = int.Parse(a[1]), ctx = a.Length > 2 ? int.Parse(a[2]) : 0, seed = a.Length > 3 ? int.Parse(a[3]) : 2;
            VulkanQwen4ExpTransformerModel.CensusEnabled = true;
            TimeFwd(rows, ctx, seed);   // warm (also fills pipelines); discarded below
            model.CensusLog.Clear();
            long f0 = model.Q4MoeFusedLayersTotal, c0 = model.Q4CombineFusedLayersTotal;
            var mp0 = Enum.GetValues<VulkanQwen3MoeHybridTransformerModel.MoePath>().Select(p => model.MoePathCount(p)).ToArray();
            var sp0 = Enum.GetValues<VulkanQwen3MoeHybridTransformerModel.SmallRowPath>().Select(p => model.SmallRowPathCount(p)).ToArray();
            long dm0 = model.DenseMmqPrefillDispatches, ds0 = model.DenseScalarPrefillDispatches, dd0 = model.DenseMmqPrefillScratchDeclines;
            TimeFwd(rows, ctx, seed + 1);
            VulkanQwen4ExpTransformerModel.CensusEnabled = false;
            var log = model.CensusLog.ToList();
            int nl = model.ExpertBankDeviceTypes.Count;
            var last = log.Skip(Math.Max(0, log.Count - nl)).ToList();
            o.AppendLine($"   dense prefill projections (#2465): dp4a MMQ +{model.DenseMmqPrefillDispatches - dm0}, tiled F32 GEMM +{model.DenseScalarPrefillDispatches - ds0} (of which scratch too small +{model.DenseMmqPrefillScratchDeclines - dd0})");
            o.AppendLine($"census rows={rows} ctx={ctx}: MoE layers {nl}, Q4MoeFusedLayers delta {model.Q4MoeFusedLayersTotal - f0}, Q4CombineFusedLayers delta {model.Q4CombineFusedLayersTotal - c0} (both incl. any ctx forward)");
            foreach (var g in last.GroupBy(x => (x.Class, x.Paths)))
                o.AppendLine($"   layers {string.Join(",", g.Select(x => x.Layer))} (n={g.Count()}) {g.Key.Class}: {g.Key.Paths}");
            int i = 0;
            foreach (var p in Enum.GetValues<VulkanQwen3MoeHybridTransformerModel.MoePath>()) { o.AppendLine($"   total MoePath.{p} +{model.MoePathCount(p) - mp0[i]}"); i++; }
            i = 0;
            foreach (var p in Enum.GetValues<VulkanQwen3MoeHybridTransformerModel.SmallRowPath>()) { o.AppendLine($"   total SmallRowPath.{p} +{model.SmallRowPathCount(p) - sp0[i]}"); i++; }
            break;
        }
        case "route":
        {
            // route <rows> <reps> [ctx=16]: #2239 routing-overlap census of real-text <rows>-row forwards: distinct (layer, expert) pairs / (rows * topK),
            // per layer class, and the histogram of tokens-per-selected-expert (1 = no reuse possible).
            int rows = int.Parse(a[1]), reps = int.Parse(a[2]), ctx = a.Length > 3 ? int.Parse(a[3]) : 16;
            int topK = 8, nl = model.ExpertBankDeviceTypes.Count;
            var cls = new[] { (0, 8, "L0-7"), (8, 32, "L8-31"), (32, nl, "L32-39") };
            var distinct = new double[3]; var total = new double[3];
            var hist = new long[rows + 1];
            VulkanQwen3MoeHybridTransformerModel.Q4RouteDebug = 1;
            try
            {
                for (int i = 0; i < reps; i++)
                {
                    var ctxIds = Ids(ctx, 11);
                    using var st = model.CreateState();
                    if (ctx > 0) { using var w = model.Forward(ctxIds, Enumerable.Range(0, ctx).ToArray(), -1, st); }
                    using var lg = model.Forward(Ids(rows, 2 + i), Enumerable.Range(ctx, rows).ToArray(), -1, st);
                    var cap = model.TakeRouteCapture();
                    for (int l = 0; l < nl; l++)
                    {
                        var ids = cap.AsSpan(l * 64, rows * topK).ToArray();
                        int c = Array.FindIndex(cls, x => l >= x.Item1 && l < x.Item2);
                        foreach (var grp in ids.GroupBy(x => x)) hist[Math.Min(rows, grp.Count())]++;
                        distinct[c] += ids.Distinct().Count(); total[c] += ids.Length;
                    }
                }
            }
            finally { VulkanQwen3MoeHybridTransformerModel.Q4RouteDebug = 0; }
            o.AppendLine($"route rows={rows} reps={reps} ctx={ctx} text={(realText ? "real" : "random")}: distinct/total " + string.Join(", ", cls.Select((x, j) => $"{x.Item3} {distinct[j] / Math.Max(1, total[j]):F3}"))
                + $" | all {distinct.Sum() / total.Sum():F3}; tokens-per-expert histogram {string.Join(" ", hist.Select((h, k) => $"{k}:{h}").Skip(1))}");
            break;
        }
        case "rcap":
        {
            // rcap <rows> <off> <file>: #2239 P8: one <rows>-row forward over the loaded ids at offset <off>; capture every layer's top-k ids
            // (Q4RouteDebug 3), save them (replay format) and print per-class routing histograms + tile counts per row-tile height.
            int rows = int.Parse(a[1]), off = int.Parse(a[2]);
            var core = typeof(VulkanQwen3MoeHybridTransformerModel);
            VulkanQwen3MoeHybridTransformerModel.Q4RouteDebug = 3;
            try
            {
                using var st = model.CreateState();
                var ids = pfIds!.AsSpan(off, rows).ToArray();
                using var lg = model.Forward(ids, Enumerable.Range(0, rows).ToArray(), -1, st);
            }
            finally { VulkanQwen3MoeHybridTransformerModel.Q4RouteDebug = 0; }
            var cap = model.TakeRouteFull();
            File.WriteAllBytes(a[3], MemoryMarshal.AsBytes(cap.AsSpan()).ToArray());
            int ne = cfg.Moe!.NumExperts, topK = cfg.Moe.NumExpertsPerTok, slots = VulkanQwen3MoeHybridTransformerModel.RouteFullSlots;
            var types = model.ExpertBankDeviceTypes;
            var byClass = new SortedDictionary<string, List<int[]>>();
            for (int l = 0; l < types.Count; l++)
            {
                var c = new int[ne];
                for (int i = 0; i < rows * topK; i++) { int e = cap[l * slots + i]; if ((uint)e < (uint)ne) c[e]++; }
                string key = $"{types[l].Gate}/{types[l].Down}";
                if (!byClass.TryGetValue(key, out var lst)) byClass[key] = lst = new();
                lst.Add(c);
            }
            o.AppendLine($"rcap rows={rows} off={off} -> {a[3]}");
            foreach (var (key, lst) in byClass)
            {
                double Avg(Func<int[], double> f) => lst.Average(f);
                int Tiles(int[] c, int t) => c.Sum(x => (x + t - 1) / t);
                o.AppendLine($"   {key} (n={lst.Count}): active {Avg(c => c.Count(x => x > 0)):F1} max {Avg(c => c.Max()):F1} sum(rows^2)/rows {Avg(c => c.Sum(x => (double)x * x) / c.Sum()):F1} | " +
                             $"tiles n16 {Avg(c => Tiles(c, 16)):F1} n32 {Avg(c => Tiles(c, 32)):F1} n64 {Avg(c => Tiles(c, 64)):F1} | rows in tiles>=50%-full n32 {Avg(c => c.Sum(x => x - (x % 32 is > 0 and < 16 ? x % 32 : 0)) / (double)c.Sum()):F3}");
                string Bin(int x) => x == 0 ? "0" : x <= 8 ? "1-8" : x <= 16 ? "9-16" : x <= 32 ? "17-32" : x <= 64 ? "33-64" : x <= 128 ? "65-128" : "129+";
                var bins = new[] { "0", "1-8", "9-16", "17-32", "33-64", "65-128", "129+" };
                o.AppendLine("      experts per bin (avg/layer): " + string.Join(" ", bins.Select(b => $"{b}:{lst.Average(c => c.Count(x => Bin(x) == b)):F1}")));
            }
            break;
        }
        case "rrep":
        {
            // rrep <file>|off: #2239 P8: replay a routing captured by rcap in every following forward (Q4RouteDebug 4; OUTPUTS ARE GARBAGE).
            if (a[1] == "off") { VulkanQwen3MoeHybridTransformerModel.Q4RouteDebug = 0; o.AppendLine("rrep off"); break; }
            VulkanQwen3MoeHybridTransformerModel.Q4RouteReplay = MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(a[1]).AsSpan()).ToArray();
            VulkanQwen3MoeHybridTransformerModel.Q4RouteDebug = 4;
            o.AppendLine($"rrep {a[1]}");
            break;
        }
        case "stage":
        {
            int rows = int.Parse(a[1]), reps = int.Parse(a[2]), ctx = a.Length > 3 ? int.Parse(a[3]) : 16;
            TimeFwd(rows, ctx, 1);
            VulkanQwen4ExpTransformerModel.StageProfile = true;
            VulkanQwen4ExpTransformerModel.StageTimestamps = Environment.GetEnvironmentVariable("PROBE_TS") == "1";
            model.TakeStageTimes();
            double tot = 0;
            var sums = new Dictionary<string, double>();
            for (int i = 0; i < reps; i++)
            {
                var ctxIds = Ids(ctx, 11);
                using var st = model.CreateState();
                if (ctx > 0) { using var w = model.Forward(ctxIds, Enumerable.Range(0, ctx).ToArray(), -1, st); }
                model.TakeStageTimes();
                var ids = Ids(rows, 2 + i);
                var t0 = Stopwatch.GetTimestamp();
                using var lg = model.Forward(ids, Enumerable.Range(ctx, rows).ToArray(), -1, st);
                tot += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                foreach (var kv in model.TakeStageTimes()) sums[kv.Key] = sums.GetValueOrDefault(kv.Key) + kv.Value;
            }
            VulkanQwen4ExpTransformerModel.StageProfile = false;
            VulkanQwen4ExpTransformerModel.StageTimestamps = false;
            o.AppendLine($"stage rows={rows} ctx={ctx} reps={reps}: forward {tot / reps:F1} ms, stages sum {sums.Values.Sum() / reps:F1} ms");
            foreach (var kv in sums.OrderByDescending(k => k.Value))
                o.AppendLine($"   {kv.Key,-22} {kv.Value / reps,8:F2} ms");
            break;
        }
        case "gdump":
        case "gcmp":
        {
            // gdump|gcmp <name> <steps>: #2465 greedy text identity over the 4 probe prompts (whole prompt in one forward, then 1-row steps; fresh state each).
            // gdump stores the token ids in <work>/<name>.tok; gcmp regenerates and prints the first divergent step per prompt (and the token counts).
            string name = a[1]; int steps = int.Parse(a[2]);
            string path = Path.Combine(work, name + ".tok");
            var lines = new List<string>();
            unsafe int Argmax(nint p) { var s = new ReadOnlySpan<float>((void*)p, vocab); int b = 0; for (int i = 1; i < vocab; i++) if (s[i] > s[b]) b = i; return b; }
            foreach (var pr in prompts)
            {
                var ids = tok.Encode(pr).ToArray();
                using var st = model.CreateState();
                var outIds = new List<int>();
                int next;
                using (var lg = model.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, st)) next = Argmax(lg.DataPointer);
                for (int s = 0; s < steps; s++)
                {
                    outIds.Add(next);
                    using var lg = model.Forward(new[] { next }, new[] { ids.Length + s }, -1, st);
                    next = Argmax(lg.DataPointer);
                }
                lines.Add($"{ids.Length} " + string.Join(" ", outIds));
            }
            if (a[0] == "gdump") { File.WriteAllLines(path, lines); o.AppendLine($"gdump {name}: {steps} greedy tokens x {prompts.Length} prompts -> {path}"); }
            else
            {
                var old = File.ReadAllLines(path);
                for (int v = 0; v < lines.Count; v++)
                {
                    var x = old[v].Split(' '); var y = lines[v].Split(' ');
                    int div = -1; for (int i = 1; i < Math.Min(x.Length, y.Length); i++) if (x[i] != y[i]) { div = i - 1; break; }
                    o.AppendLine($"gcmp {name} prompt{v} ({x[0]} tok): " + (div < 0 ? $"IDENTICAL over {steps} tokens" : $"first divergence at generated token {div}: '{tok.Decode(new[] { int.Parse(x[div + 1]) })}' vs '{tok.Decode(new[] { int.Parse(y[div + 1]) })}'"));
                }
            }
            break;
        }
        case "rdump":
        case "rkl":
        {
            // Real prompts: prefill each in chunks of <rows>, keep the final-position logits (4 vectors).
            string name = a[1]; int rows = int.Parse(a[2]);
            var vecs = new List<float>(); var ms = new List<double>(); var counts = new List<int>();
            foreach (var pr in prompts)
            {
                var ids = tok.Encode(pr); counts.Add(ids.Length);
                using var st = model.CreateState();
                float[] last = Array.Empty<float>();
                for (int p = 0; p < ids.Length; p += rows)
                {
                    int n = Math.Min(rows, ids.Length - p);
                    var t0 = Stopwatch.GetTimestamp();
                    using var lg = model.Forward(ids.AsSpan(p, n), Enumerable.Range(p, n).ToArray(), -1, st);
                    ms.Add(Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
                    unsafe { last = new ReadOnlySpan<float>((void*)lg.DataPointer, vocab).ToArray(); }
                }
                vecs.AddRange(last);
            }
            var now = vecs.ToArray();
            string path = Path.Combine(work, name + ".f32");
            if (a[0] == "rdump")
            {
                File.WriteAllBytes(path, MemoryMarshal.AsBytes(now.AsSpan()).ToArray());
                o.AppendLine($"rdump {name} rows={rows} prompts tokens [{string.Join(",", counts)}] -> {path}");
            }
            else
            {
                var old = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(path).AsSpan()).ToArray();
                for (int v = 0; v < prompts.Length; v++)
                {
                    var A = old.AsSpan(v * vocab, vocab); var B = now.AsSpan(v * vocab, vocab);
                    double ma = double.MinValue, mb = double.MinValue, za = 0, zb = 0, md = 0, kl = 0; int ia = 0, ib = 0;
                    for (int i = 0; i < vocab; i++) { ma = Math.Max(ma, A[i]); mb = Math.Max(mb, B[i]); }
                    for (int i = 0; i < vocab; i++) { za += Math.Exp(A[i] - ma); zb += Math.Exp(B[i] - mb); }
                    double la = Math.Log(za) + ma, lb = Math.Log(zb) + mb;
                    for (int i = 0; i < vocab; i++)
                    {
                        kl += Math.Exp(A[i] - la) * ((A[i] - la) - (B[i] - lb)); md = Math.Max(md, Math.Abs(A[i] - B[i]));
                        if (A[i] > A[ia]) ia = i; if (B[i] > B[ib]) ib = i;
                    }
                    o.AppendLine($"rkl {name} rows={rows} prompt{v} ({counts[v]} tok): KL {kl:E3} max|dlogit| {md:E3} top1 {(ia == ib ? "same" : "DIFF")}");
                }
            }
            break;
        }
        case "dump":
        case "kl":
        {
            string name = a[1]; int rows = int.Parse(a[2]); int tokens = a.Length > 3 ? int.Parse(a[3]) : 48;
            Run(rows, tokens, out _);   // warm
            var now = Run(rows, tokens, out var ms);
            string path = Path.Combine(work, name + ".f32");
            double med = ms.OrderBy(x => x).ElementAt(ms.Count / 2);
            if (a[0] == "dump")
            {
                File.WriteAllBytes(path, MemoryMarshal.AsBytes(now.AsSpan()).ToArray());
                o.AppendLine($"dump {name} rows={rows} tokens={tokens}: {now.Length / vocab} vectors, {new FileInfo(path).Length} bytes, chunk ms med {med:F1}");
            }
            else
            {
                var raw = File.ReadAllBytes(path);
                var old = MemoryMarshal.Cast<byte, float>(raw.AsSpan()).ToArray();
                if (old.Length != now.Length) { o.AppendLine($"kl {name}: SIZE MISMATCH {old.Length} vs {now.Length}"); break; }
                int nv = now.Length / vocab; double sumKl = 0, maxKl = 0, maxD = 0; int agree = 0;
                for (int v = 0; v < nv; v++)
                {
                    var A = old.AsSpan(v * vocab, vocab); var B = now.AsSpan(v * vocab, vocab);
                    double ma = double.MinValue, mb = double.MinValue, za = 0, zb = 0;
                    for (int i = 0; i < vocab; i++) { if (A[i] > ma) ma = A[i]; if (B[i] > mb) mb = B[i]; }
                    for (int i = 0; i < vocab; i++) { za += Math.Exp(A[i] - ma); zb += Math.Exp(B[i] - mb); }
                    double la = Math.Log(za) + ma, lb = Math.Log(zb) + mb, kl = 0; int ia = 0, ib = 0;
                    for (int i = 0; i < vocab; i++)
                    {
                        double pa = Math.Exp(A[i] - la);
                        kl += pa * ((A[i] - la) - (B[i] - lb));
                        maxD = Math.Max(maxD, Math.Abs(A[i] - B[i]));
                        if (A[i] > A[ia]) ia = i;
                        if (B[i] > B[ib]) ib = i;
                    }
                    sumKl += kl; maxKl = Math.Max(maxKl, kl); if (ia == ib) agree++;
                }
                o.AppendLine($"kl {name} rows={rows} tokens={tokens}: vectors {nv}  meanKL {sumKl / nv:E3}  maxKL {maxKl:E3}  max|dlogit| {maxD:E3}  top1 {agree}/{nv}  chunk ms med {med:F1}");
            }
            break;
        }
        default: o.AppendLine("unknown command " + line); break;
    }
}

var lastRefresh = Stopwatch.StartNew();
var idle = Stopwatch.StartNew();   // exit after 5 minutes without a job so a model-resident process never lingers (70 GiB)
string jobs = Path.Combine(work, "jobs");
Log("ready");
File.WriteAllText(Path.Combine(work, "ready"), "1");
while (true)
{
    var job = Directory.GetFiles(jobs, "*.job").OrderBy(f => f).FirstOrDefault();
    if (job is null)
    {
        if (idle.Elapsed.TotalMinutes > 5) { Log("idle timeout, exiting"); break; }
        if (lockName.Length > 0 && lastRefresh.Elapsed.TotalMinutes > 10)
        {
            try
            {
                var psi = new ProcessStartInfo("bash", "/c/Development/dotLLM/scripts/gpu-lock.sh refresh " + lockName)
                    { UseShellExecute = false, CreateNoWindow = true };
                psi.Environment["DOTLLM_GPU_LOCK_DIR"] = "/c/Development/dotLLM/.gpu-lock";
                Process.Start(psi)?.WaitForExit();
            }
            catch { }
            lastRefresh.Restart();
        }
        Thread.Sleep(500);
        continue;
    }
    idle.Restart();
    string id = Path.GetFileNameWithoutExtension(job);
    var sb = new StringBuilder();
    bool quit = false;
    foreach (var line in File.ReadAllLines(job))
    {
        if (line.Trim() == "quit") { quit = true; break; }
        try { Exec(line.Trim(), sb); } catch (Exception e) { sb.AppendLine($"ERROR in '{line}': {e}"); }
        File.WriteAllText(Path.Combine(jobs, id + ".out"), sb.ToString());
    }
    File.Delete(job);
    File.WriteAllText(Path.Combine(jobs, id + ".out"), sb.ToString());
    File.WriteAllText(Path.Combine(jobs, id + ".done"), "");
    idle.Restart();
    Log($"job {id} done");
    if (quit) break;
}
