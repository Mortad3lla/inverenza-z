// AttCpu.cs — attenzione causale sulla CPU, veloce sui contesti lunghi (una sola copia, usata da tutti i motori di inverenza-z).
// Le teste Q che condividono la stessa testa K/V (GQA) e tutti i token del blocco vengono fatti insieme:
// ogni riga di K e di V della memoria viene letta UNA volta per blocco invece che una volta per token e per testa.
// celle[b] != null (QSA di Qwen4): quel token guarda solo le posizioni elencate, invece di tutte da 0 a pos0+b.
// La memoria K/V è in FP16 (2 byte per numero, metà RAM e metà letture): ogni riga torna float32 solo quando serve, i conti restano in float32.
using System.Numerics;
using System.Runtime.InteropServices;

static class AttCpu
{
    /// att[b][h*hd..] = softmax(q·K / sqrt) · V per ogni token b (posizione pos0+b) e testa h. kc/vc: memoria [pos][nKv*hd].
    public static void Calcola(float[][] q, float[][] att, ushort[] kc, ushort[] vc, int pos0, int nTeste, int nKv, int hd, float scala, int[]?[]? celle = null)
    {
        int B = q.Length, grp = nTeste / nKv;
        // abbastanza pezzi per tenere occupati tutti i core (ogni pezzo rilegge K e V: pochi pezzi = meno letture, troppi pochi = core fermi)
        int pezziPerTesta = Math.Clamp((3 * Environment.ProcessorCount + nKv - 1) / nKv, 1, B);
        int bc = (B + pezziPerTesta - 1) / pezziPerTesta;
        // ogni pezzo tiene i punteggi di bc token × grp teste × tutte le posizioni: al massimo ~16 MB (blocchi grandi, contesti lunghi)
        bc = Math.Min(bc, (int)Math.Max(1L, 4_000_000L / ((long)(pos0 + B) * grp)));
        int nBlocchi = (B + bc - 1) / bc;
        Parallel.For(0, nKv * nBlocchi, lavoro =>
        {
            int kvh = lavoro % nKv, b0 = lavoro / nKv * bc, b1 = Math.Min(B, b0 + bc);
            var piene = new List<int>();
            for (int b = b0; b < b1; b++)
                if (celle?[b] is int[] cel) Scelte(q[b], att[b], kc, vc, cel, kvh, grp, nKv, hd, scala);
                else piene.Add(b);
            if (piene.Count > 0) Piene(q, att, kc, vc, piene, pos0, kvh, grp, nKv, hd, scala);
        });
    }

    /// Token che guardano tutte le posizioni 0..p: K e V letti una volta per tutto il gruppo di token e teste.
    /// Punteggi salvati per posizione (sc[t*nr + r]): le domande della stessa posizione stanno vicine in memoria.
    static void Piene(float[][] q, float[][] att, ushort[] kc, ushort[] vc, List<int> bs, int pos0, int kvh, int grp, int nKv, int hd, float scala)
    {
        int nr = bs.Count * grp, kvDim = nKv * hd;
        int T = pos0 + bs[^1] + 1;                       // i token sono in ordine: l'ultimo vede più posizioni
        var lim = new int[nr]; var qr = new float[nr][];
        for (int i = 0; i < bs.Count; i++)
            for (int g = 0; g < grp; g++)
            {
                int r = i * grp + g; lim[r] = pos0 + bs[i];
                qr[r] = new float[hd]; Array.Copy(q[bs[i]], (kvh * grp + g) * hd, qr[r], 0, hd);
            }
        var sc = new float[(long)T * nr]; var kbuf = new float[hd];
        int r0 = 0;
        for (int t = 0; t < T; t++)
        {
            while (r0 < nr && lim[r0] < t) r0++;     // le domande prima di r0 non vedono la posizione t
            Mezzi(kc.AsSpan(t * kvDim + kvh * hd, hd), kbuf); ReadOnlySpan<float> kr = kbuf;
            var st = sc.AsSpan((int)((long)t * nr), nr);
            int r = r0;
            for (; r + 4 <= nr; r += 4) Dot4(qr[r], qr[r + 1], qr[r + 2], qr[r + 3], kr, st.Slice(r, 4), scala);
            for (; r < nr; r++) st[r] = Dot(qr[r], kr) * scala;
        }
        var mx = new float[nr]; Array.Fill(mx, float.NegativeInfinity);
        r0 = 0;
        for (int t = 0; t < T; t++)
        {
            while (r0 < nr && lim[r0] < t) r0++;
            var st = sc.AsSpan((int)((long)t * nr), nr);
            for (int r = r0; r < nr; r++) if (st[r] > mx[r]) mx[r] = st[r];
        }
        var sum = new float[nr];
        r0 = 0;
        for (int t = 0; t < T; t++)
        {
            while (r0 < nr && lim[r0] < t) r0++;
            var st = sc.AsSpan((int)((long)t * nr), nr);
            for (int r = r0; r < nr; r++) { float e = MathF.Exp(st[r] - mx[r]); st[r] = e; sum[r] += e; }
        }
        var outr = new float[nr][]; for (int r = 0; r < nr; r++) outr[r] = new float[hd];
        r0 = 0;
        for (int t = 0; t < T; t++)
        {
            while (r0 < nr && lim[r0] < t) r0++;
            Mezzi(vc.AsSpan(t * kvDim + kvh * hd, hd), kbuf); ReadOnlySpan<float> vr = kbuf;
            var st = sc.AsSpan((int)((long)t * nr), nr);
            for (int r = r0; r < nr; r++) Mad(outr[r], vr, st[r]);
        }
        for (int i = 0; i < bs.Count; i++)
            for (int g = 0; g < grp; g++)
            {
                int r = i * grp + g; float inv = 1f / sum[r];
                var o = att[bs[i]].AsSpan((kvh * grp + g) * hd, hd);
                for (int j = 0; j < hd; j++) o[j] = outr[r][j] * inv;
            }
    }

    /// Quattro prodotti scalari contro la stessa riga k (k letto una volta sola).
    static void Dot4(float[] a0, float[] a1, float[] a2, float[] a3, ReadOnlySpan<float> k, Span<float> o, float scala)
    {
        var vk = MemoryMarshal.Cast<float, Vector<float>>(k);
        var v0 = MemoryMarshal.Cast<float, Vector<float>>(a0.AsSpan(0, k.Length)); var v1 = MemoryMarshal.Cast<float, Vector<float>>(a1.AsSpan(0, k.Length));
        var v2 = MemoryMarshal.Cast<float, Vector<float>>(a2.AsSpan(0, k.Length)); var v3 = MemoryMarshal.Cast<float, Vector<float>>(a3.AsSpan(0, k.Length));
        Vector<float> s0 = default, s1 = default, s2 = default, s3 = default;
        for (int i = 0; i < vk.Length; i++) { var x = vk[i]; s0 += v0[i] * x; s1 += v1[i] * x; s2 += v2[i] * x; s3 += v3[i] * x; }
        float d0 = Vector.Dot(s0, Vector<float>.One), d1 = Vector.Dot(s1, Vector<float>.One), d2 = Vector.Dot(s2, Vector<float>.One), d3 = Vector.Dot(s3, Vector<float>.One);
        for (int i = vk.Length * Vector<float>.Count; i < k.Length; i++) { d0 += a0[i] * k[i]; d1 += a1[i] * k[i]; d2 += a2[i] * k[i]; d3 += a3[i] * k[i]; }
        o[0] = d0 * scala; o[1] = d1 * scala; o[2] = d2 * scala; o[3] = d3 * scala;
    }

    /// Token con le posizioni scelte (QSA): le teste dello stesso gruppo leggono ogni riga una volta sola.
    static void Scelte(float[] qb, float[] ab, ushort[] kc, ushort[] vc, int[] cel, int kvh, int grp, int nKv, int hd, float scala)
    {
        int n = cel.Length, kvDim = nKv * hd;
        var sc = new float[grp * n]; var buf = new float[hd];
        for (int i = 0; i < n; i++)
        {
            Mezzi(kc.AsSpan(cel[i] * kvDim + kvh * hd, hd), buf); ReadOnlySpan<float> kr = buf;
            for (int g = 0; g < grp; g++) sc[g * n + i] = Dot(qb.AsSpan((kvh * grp + g) * hd, hd), kr) * scala;
        }
        for (int g = 0; g < grp; g++)
        {
            var s = sc.AsSpan(g * n, n);
            float mx = float.NegativeInfinity; foreach (var x in s) if (x > mx) mx = x;
            float sum = 0; for (int i = 0; i < n; i++) { s[i] = MathF.Exp(s[i] - mx); sum += s[i]; }
            float inv = 1f / sum; for (int i = 0; i < n; i++) s[i] *= inv;
            ab.AsSpan((kvh * grp + g) * hd, hd).Clear();
        }
        for (int i = 0; i < n; i++)
        {
            Mezzi(vc.AsSpan(cel[i] * kvDim + kvh * hd, hd), buf); ReadOnlySpan<float> vr = buf;
            for (int g = 0; g < grp; g++) Mad(ab.AsSpan((kvh * grp + g) * hd, hd), vr, sc[g * n + i]);
        }
    }

    /// Salva un vettore float32 nella memoria FP16 a partire da da (arrotondamento al più vicino).
    public static void Scrivi(float[] x, ushort[] dst, long da)
    {
        var d = dst.AsSpan((int)da, x.Length);
        for (int i = 0; i < x.Length; i++) d[i] = BitConverter.HalfToUInt16Bits((Half)x[i]);
    }

    /// FP16 → float32 con istruzioni vettoriali: i bit di esponente+mantissa spostati di 13 posti e moltiplicati per 2^112
    /// danno il valore giusto anche per i numeri piccolissimi (subnormali); il segno si rimette a parte.
    static void Mezzi(ReadOnlySpan<ushort> h, Span<float> f)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            var mag = new Vector<uint>(0x7FFFu); var seg = new Vector<uint>(0x8000u); var mul = new Vector<float>(5.192296858534828e33f);
            var vh = MemoryMarshal.Cast<ushort, Vector<ushort>>(h);
            var vf = MemoryMarshal.Cast<float, Vector<float>>(f);
            for (int j = 0; j < vh.Length; j++)
            {
                Vector.Widen(vh[j], out var a, out var b);
                vf[2 * j] = Vector.AsVectorSingle(Vector.AsVectorUInt32(Vector.AsVectorSingle((a & mag) << 13) * mul) | ((a & seg) << 16));
                vf[2 * j + 1] = Vector.AsVectorSingle(Vector.AsVectorUInt32(Vector.AsVectorSingle((b & mag) << 13) * mul) | ((b & seg) << 16));
            }
            i = vh.Length * Vector<ushort>.Count;
        }
        for (; i < h.Length; i++) f[i] = (float)BitConverter.UInt16BitsToHalf(h[i]);
    }

    static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var va = MemoryMarshal.Cast<float, Vector<float>>(a); var vb = MemoryMarshal.Cast<float, Vector<float>>(b[..a.Length]);
        var acc = Vector<float>.Zero;
        for (int i = 0; i < va.Length; i++) acc += va[i] * vb[i];
        float s = Vector.Dot(acc, Vector<float>.One);
        for (int i = va.Length * Vector<float>.Count; i < a.Length; i++) s += a[i] * b[i];
        return s;
    }

    static void Mad(Span<float> o, ReadOnlySpan<float> v, float w)
    {
        var vo = MemoryMarshal.Cast<float, Vector<float>>(o); var vv = MemoryMarshal.Cast<float, Vector<float>>(v[..o.Length]);
        var vw = new Vector<float>(w);
        for (int i = 0; i < vo.Length; i++) vo[i] += vw * vv[i];
        for (int i = vo.Length * Vector<float>.Count; i < o.Length; i++) o[i] += w * v[i];
    }
}
