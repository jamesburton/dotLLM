namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2158, CPU only: a small re-implementation of the ABSORBED MLA forward of the <see cref="MlaKvLoraFixture"/> network, with the kv_b LoRA applied exactly where the Vulkan
/// shaders apply it (q_abs += B^T ((A_h^nope)^T q_nope); out += A_h^v (B lat)) and an optional round-to-nearest-even BF16 store of the rank-sized stage-1 intermediate at the
/// point <c>mla_lora_head_bo</c> stores it (the V side after the alpha / rank scale was folded into B, as on the device). With the rounding off it must equal the CPU model
/// under the same adapter (validated by <see cref="MlaKvLoraBf16TmpPredictionTests"/>); with it on, the difference is the logit error the BF16 intermediate predicts.
/// </summary>
internal static class MlaAbsorbedLoraEmulator
{
    public static float Bf16(float f)
    {
        uint u = BitConverter.SingleToUInt32Bits(f);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return BitConverter.UInt32BitsToSingle(u & 0xFFFF0000u);
    }

    private static float[] Rms(float[] x, float[] w)
    {
        double ss = 0;
        foreach (float v in x) ss += (double)v * v;
        float scale = 1f / MathF.Sqrt((float)(ss / x.Length) + 1e-6f);
        var o = new float[x.Length];
        for (int i = 0; i < x.Length; i++) o[i] = x[i] * scale * w[i];
        return o;
    }

    private static float[] MatVec(float[] w, int rows, int cols, float[] x)
    {
        var o = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            double a = 0;
            for (int c = 0; c < cols; c++) a += (double)w[(long)r * cols + c] * x[c];
            o[r] = (float)a;
        }
        return o;
    }

    private static void Rope(float[] v, int off, int dim, int pos)
    {
        for (int i = 0; i < dim / 2; i++)
        {
            float ang = pos * MathF.Pow(10000f, -2f * i / dim);
            float c = MathF.Cos(ang), s = MathF.Sin(ang);
            float a = v[off + 2 * i], b = v[off + 2 * i + 1];
            v[off + 2 * i] = a * c - b * s;
            v[off + 2 * i + 1] = b * c + a * s;
        }
    }

    /// <summary>Last-row output for the prefill and after each decode token (the same stream as <see cref="MlaKvLoraFixture.CpuStream"/>).</summary>
    public static float[] Stream(MlaKvLoraShape s, int[] prefill, int decodeSteps, IReadOnlyList<MlaKvLoraFixture.Site> sites, int rank, float alpha, bool bf16Tmp)
    {
        var seq = new List<int>(prefill);
        var rows = new List<float>();
        for (int step = 0; step <= decodeSteps; step++)
        {
            if (step > 0) seq.Add(((step - 1) * 3 + 2) % s.Vocab);
            rows.AddRange(Forward(s, seq.ToArray(), sites, rank, alpha, bf16Tmp));
        }
        return rows.ToArray();
    }

    private static float[] Forward(MlaKvLoraShape s, int[] tokens, IReadOnlyList<MlaKvLoraFixture.Site> sites, int rank, float alpha, bool bf16)
    {
        int Hd = s.Hidden, H = s.Heads, nope = s.Nope, rope = s.Rope, v = s.VHead, kvLora = s.KvLora, qkHead = nope + rope;
        float sc = alpha / rank;
        float attnScale = 1f / MathF.Sqrt(qkHead);
        float[] emb = MlaKvLoraFixture.Values((long)Hd * s.Vocab, 1, 0.5f);
        int n = tokens.Length;
        var h = new float[n][];
        for (int t = 0; t < n; t++) h[t] = emb.AsSpan(tokens[t] * Hd, Hd).ToArray();

        for (int l = 0; l < s.Layers; l++)
        {
            int sd = 100 * (l + 1);
            float[] attnNorm = MlaKvLoraFixture.Values(Hd, sd + 4, 0.1f, 1f), ffnNorm = MlaKvLoraFixture.Values(Hd, sd + 5, 0.1f, 1f);
            float[] wq = MlaKvLoraFixture.Values((long)Hd * H * qkHead, sd + 6, s.QScale), wa = MlaKvLoraFixture.Values((long)Hd * s.KvAOut, sd + 7, 0.1f);
            float[] aNorm = MlaKvLoraFixture.Values(kvLora, sd + 8, 0.1f, 1f);
            var (kb, vb, _, _) = MlaKvLoraFixture.KvB(s, l);
            float[] wo = MlaKvLoraFixture.Values((long)H * v * Hd, sd + 11, 0.1f);
            float[] wg = MlaKvLoraFixture.Values((long)Hd * s.Inter, sd + 12, 0.1f), wu = MlaKvLoraFixture.Values((long)Hd * s.Inter, sd + 13, 0.1f), wd = MlaKvLoraFixture.Values((long)s.Inter * Hd, sd + 14, 0.1f);
            var kvA = sites.FirstOrDefault(x => x.Layer == l && x.Proj == "kv_a_proj_with_mqa");
            var kvB = sites.FirstOrDefault(x => x.Layer == l && x.Proj == "kv_b_proj");

            var qAll = new float[n][];
            var cAll = new float[n][];
            var kpeAll = new float[n][];
            for (int t = 0; t < n; t++)
            {
                float[] x = Rms(h[t], attnNorm);
                float[] q = MatVec(wq, H * qkHead, Hd, x);
                float[] kva = MatVec(wa, s.KvAOut, Hd, x);
                if (kvA is not null)
                {
                    var tmp = new float[rank];
                    for (int r = 0; r < rank; r++) { double a = 0; for (int i = 0; i < Hd; i++) a += (double)kvA.B[r * Hd + i] * x[i]; tmp[r] = (float)a; }
                    for (int o = 0; o < s.KvAOut; o++) { double a = 0; for (int r = 0; r < rank; r++) a += (double)kvA.A[o * rank + r] * tmp[r]; kva[o] += sc * (float)a; }
                }
                cAll[t] = Rms(kva.AsSpan(0, kvLora).ToArray(), aNorm);
                kpeAll[t] = kva.AsSpan(kvLora, rope).ToArray();
                Rope(kpeAll[t], 0, rope, t);
                for (int hd = 0; hd < H; hd++) Rope(q, hd * qkHead + nope, rope, t);
                qAll[t] = q;
            }

            for (int t = 0; t < n; t++)
            {
                var cat = new float[H * v];
                for (int hd = 0; hd < H; hd++)
                {
                    int qo = hd * qkHead;
                    var qabs = new float[kvLora];
                    for (int j = 0; j < kvLora; j++)
                    {
                        double a = 0;
                        for (int i = 0; i < nope; i++) a += (double)kb[((long)hd * kvLora + j) * nope + i] * qAll[t][qo + i];
                        qabs[j] = (float)a;
                    }
                    if (kvB is not null)
                    {
                        var u = new float[rank];
                        for (int r = 0; r < rank; r++)
                        {
                            double a = 0;
                            for (int i = 0; i < nope; i++) a += (double)kvB.A[(hd * (nope + v) + i) * rank + r] * qAll[t][qo + i];
                            u[r] = bf16 ? Bf16((float)a) : (float)a;
                        }
                        for (int j = 0; j < kvLora; j++)
                        {
                            double a = 0;
                            for (int r = 0; r < rank; r++) a += (double)(sc * kvB.B[r * kvLora + j]) * u[r];
                            qabs[j] += (float)a;
                        }
                    }
                    var p = new double[t + 1];
                    double mx = double.NegativeInfinity;
                    for (int j = 0; j <= t; j++)
                    {
                        double a = 0;
                        for (int i = 0; i < kvLora; i++) a += (double)qabs[i] * cAll[j][i];
                        for (int i = 0; i < rope; i++) a += (double)qAll[t][qo + nope + i] * kpeAll[j][i];
                        p[j] = a * attnScale; mx = Math.Max(mx, p[j]);
                    }
                    double z = 0;
                    for (int j = 0; j <= t; j++) { p[j] = Math.Exp(p[j] - mx); z += p[j]; }
                    var lat = new float[kvLora];
                    for (int j = 0; j <= t; j++) for (int i = 0; i < kvLora; i++) lat[i] += (float)(p[j] / z) * cAll[j][i];
                    float[] w = null!;
                    if (kvB is not null)
                    {
                        w = new float[rank];
                        for (int r = 0; r < rank; r++)
                        {
                            double a = 0;
                            for (int j = 0; j < kvLora; j++) a += (double)(sc * kvB.B[r * kvLora + j]) * lat[j];
                            w[r] = bf16 ? Bf16((float)a) : (float)a;
                        }
                    }
                    for (int i = 0; i < v; i++)
                    {
                        double a = 0;
                        for (int j = 0; j < kvLora; j++) a += (double)vb[((long)hd * v + i) * kvLora + j] * lat[j];
                        if (kvB is not null) for (int r = 0; r < rank; r++) a += (double)kvB.A[(hd * (nope + v) + nope + i) * rank + r] * w[r];
                        cat[hd * v + i] = (float)a;
                    }
                }
                float[] o = MatVec(wo, Hd, H * v, cat);
                for (int i = 0; i < Hd; i++) h[t][i] += o[i];
            }

            for (int t = 0; t < n; t++)
            {
                float[] x = Rms(h[t], ffnNorm);
                float[] g = MatVec(wg, s.Inter, Hd, x), u = MatVec(wu, s.Inter, Hd, x);
                for (int i = 0; i < s.Inter; i++) g[i] = g[i] / (1f + MathF.Exp(-g[i])) * u[i];
                float[] d = MatVec(wd, Hd, s.Inter, g);
                for (int i = 0; i < Hd; i++) h[t][i] += d[i];
            }
        }

        float[] fin = Rms(h[n - 1], MlaKvLoraFixture.Values(Hd, 2, 0.1f, 1f));
        return MatVec(MlaKvLoraFixture.Values((long)Hd * s.Vocab, 3, 0.5f), s.Vocab, Hd, fin);
    }
}
