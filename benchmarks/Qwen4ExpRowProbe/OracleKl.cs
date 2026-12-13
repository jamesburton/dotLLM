// #2239 round 2: the Qwen4Exp35BRealModelTests KL gate (Score + Inkling2RealModelTests.Kl, same arithmetic) inside the resident probe, so switch arms are
// scored against the llama.cpp CPU oracle (.kld) without a test-project build. Gate = 1.8 x 0.0216 = 0.0389.
internal static class OracleKl
{
    public sealed record Result(double MeanKl, double MaxKl, double Top1, int N);

    public static Result Score(Func<int[], int, float[]> forward, int vocab, string path, int maxChunks, int sub, int prefillSub = 0)
    {
        using var f0 = File.OpenRead(path);
        using var br = new BinaryReader(f0);
        if (new string(br.ReadChars(8)) != "_logits_") throw new InvalidDataException("not a llama.cpp logits file");
        int nCtx = br.ReadInt32(), nVocab = br.ReadInt32(), nChunk = br.ReadInt32();
        var tokens = new int[nCtx * nChunk];
        for (int i = 0; i < tokens.Length; i++) tokens[i] = br.ReadInt32();
        long rowsOffset = f0.Position;
        int first = nCtx / 2, nScored = nCtx - 1 - first;
        int nv = 2 * ((nVocab + 1) / 2) + 4;
        long rowBytes = (long)nv * 2;
        var buf = new byte[rowBytes];
        var lp = new float[nVocab];
        double sum = 0, max = 0; int top = 0, n = 0;
        for (int chunk = 0; chunk < Math.Min(nChunk, maxChunks); chunk++)
        {
            var ids = tokens.AsSpan(chunk * nCtx, nCtx).ToArray();
            for (int at = 0, len; at < nCtx; at += len)
            {
                len = prefillSub > 0 && at < first ? Math.Min(prefillSub, first - at) : Math.Min(sub, nCtx - at);
                float[] rows = forward(ids.AsSpan(at, len).ToArray(), at);
                for (int j = 0; j < len; j++)
                {
                    int pos = at + j;
                    if (pos < first || pos >= nCtx - 1) continue;
                    f0.Seek(rowsOffset + ((long)chunk * nScored + (pos - first)) * rowBytes, SeekOrigin.Begin);
                    f0.ReadExactly(buf);
                    float scale = BitConverter.ToSingle(buf, 0), mn = BitConverter.ToSingle(buf, 4);
                    for (int v = 0; v < nVocab; v++) lp[v] = scale * BitConverter.ToUInt16(buf, 8 + 2 * v) + mn;
                    var (kl, same) = Kl(lp, rows.AsSpan(j * vocab, vocab));
                    sum += kl; max = Math.Max(max, kl); if (same) top++; n++;
                }
            }
        }
        return new Result(sum / n, max, (double)top / n, n);
    }

    private static (double Kl, bool SameTop) Kl(ReadOnlySpan<float> baseLogProb, ReadOnlySpan<float> logits)
    {
        float max = float.NegativeInfinity; int amax = 0;
        for (int i = 0; i < logits.Length; i++) if (logits[i] > max) { max = logits[i]; amax = i; }
        double sum = 0;
        for (int i = 0; i < logits.Length; i++) sum += Math.Exp(logits[i] - max);
        double lse = max + Math.Log(sum);
        double kl = 0; int bmax = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            if (baseLogProb[i] > baseLogProb[bmax]) bmax = i;
            if (baseLogProb[i] > -16f) { double pb = Math.Exp(baseLogProb[i]); kl += pb * (baseLogProb[i] - (logits[i] - lse)); }
        }
        return (kl, amax == bmax);
    }
}
