// MatCpu.cs — moltiplicazioni matrice × vettori sulla CPU (una sola copia, usata da tutti i motori di inverenza-z).
//  - Le righe dei pesi si decodificano 4 alla volta (BF16, compresso, quantizzato: lo fa chi chiama) e ogni vettore x
//    viene letto UNA volta per 4 righe; con più token si fanno 2 token insieme (8 somme in parallelo).
//  - Più moltiplicazioni indipendenti (per esempio gli 8 esperti di un MoE, gate e up) vanno in UN solo passaggio
//    parallelo: niente attese tra una e l'altra, e i core restano pieni anche quando ogni matrice è piccola.
//  - Il lavoro è diviso in pezzi abbastanza grossi da non perdere tempo a coordinare i thread.
using System.Numerics;
using System.Runtime.InteropServices;

static class MatCpu
{
    /// Decodifica la riga r (indice assoluto nella matrice) in dst (lungo esattamente le colonne).
    public delegate void Riga(long r, float[] dst);

    /// ys[b][i] = riga (R0 + i) · xs[b], per i = 0..Righe−1 e b = 0..xs.Length−1.
    /// Decod = quanto costa decodificare un peso, contato in moltiplicazioni (BF16 1, quantizzato 3, compresso .ggufz 12):
    /// serve a dividere bene il lavoro quando i token sono pochi e il grosso del tempo è la decodifica.
    /// Bf16 = la matrice è BF16 (serve solo alla prova --comellama).
    public readonly record struct Compito(Riga Leggi, long R0, int Righe, int Col, float[][] Xs, float[][] Ys, int Decod = 1, bool Bf16 = false);

    /// Prova --comellama: come llama.cpp sulla CPU, arrotonda in BF16 i vettori che entrano nelle matrici BF16
    /// (llama.cpp li converte nel tipo della matrice prima del prodotto; noi di solito li teniamo in float32).
    public static bool ArrotondaBF16;

    static IReadOnlyList<Compito> Arrotonda(IReadOnlyList<Compito> lista)
    {
        var fatti = new Dictionary<float[][], float[][]>(ReferenceEqualityComparer.Instance);
        var nuova = new Compito[lista.Count];
        for (int i = 0; i < lista.Count; i++)
        {
            var c = lista[i];
            if (c.Bf16 && c.Xs.Length > 0)
            {
                if (!fatti.TryGetValue(c.Xs, out var xr))
                {
                    xr = new float[c.Xs.Length][];
                    for (int b = 0; b < xr.Length; b++)
                    {
                        var x = c.Xs[b]; var y = new float[x.Length];
                        for (int j = 0; j < x.Length; j++)
                        {
                            uint u = BitConverter.SingleToUInt32Bits(x[j]);   // come GGML_FP32_TO_BF16: al più vicino, pari
                            u = (u & 0x7fffffff) > 0x7f800000 ? (u >> 16 | 64) << 16 : (u + (0x7fff + ((u >> 16) & 1))) >> 16 << 16;
                            y[j] = BitConverter.UInt32BitsToSingle(u);
                        }
                        xr[b] = y;
                    }
                    fatti[c.Xs] = xr;
                }
                c = c with { Xs = xr };
            }
            nuova[i] = c;
        }
        return nuova;
    }

    [ThreadStatic] static Dictionary<int, float[][]>? buffer;

    public static void Uno(Riga leggi, long r0, int righe, int col, float[][] xs, float[][] ys, int decod = 1, bool bf16 = false) =>
        Tutti(new[] { new Compito(leggi, r0, righe, col, xs, ys, decod, bf16) });

    public static void Tutti(IReadOnlyList<Compito> lista)
    {
        if (ArrotondaBF16) lista = Arrotonda(lista);
        long lavoro = 0;
        foreach (var c in lista) if (c.Xs.Length > 0) lavoro += (long)c.Righe * c.Col * (c.Xs.Length + c.Decod);
        if (lavoro == 0) return;
        int core = Environment.ProcessorCount;
        // pezzi da almeno ~256 mila moltiplicazioni, al massimo circa 4 per core
        long perPezzo = Math.Max(lavoro / (4L * core), 1L << 18);
        var pezzi = new List<(int c, int a, int b)>();
        for (int i = 0; i < lista.Count; i++)
        {
            var c = lista[i];
            if (c.Righe == 0 || c.Xs.Length == 0) continue;
            if (c.Xs[0].Length < c.Col) throw new Exception($"ingresso di {c.Xs[0].Length} valori invece di {c.Col}");
            long r = perPezzo / Math.Max(1L, (long)c.Col * (c.Xs.Length + c.Decod));
            int passo = (int)Math.Clamp((r + 3) / 4 * 4, 4, (c.Righe + 3) / 4 * 4);
            for (int a = 0; a < c.Righe; a += passo) pezzi.Add((i, a, Math.Min(c.Righe, a + passo)));
        }
        if (pezzi.Count == 1) { var p = pezzi[0]; Fai(lista[p.c], p.a, p.b); return; }
        Parallel.For(0, pezzi.Count, k => { var p = pezzi[k]; Fai(lista[p.c], p.a, p.b); });
    }

    const int MaxRighe = 32;   // righe decodificate per giro (al massimo)

    static float[][] Buf(int col)
    {
        var d = buffer ??= new();
        if (!d.TryGetValue(col, out var t)) { t = new float[MaxRighe][]; for (int i = 0; i < MaxRighe; i++) t[i] = new float[col]; d[col] = t; }
        return t;
    }

    static void Fai(in Compito c, int a, int b)
    {
        int col = c.Col, B = c.Xs.Length;
        var t = Buf(col); float[][] xs = c.Xs, ys = c.Ys;
        // con tanti token: più righe per giro (quante ne stanno in ~256 KB, la cache L2), così ogni vettore x
        // viene letto una volta ogni 4·ng righe invece che ogni 4
        int gMax = B >= 4 ? Math.Clamp(65536 / Math.Max(1, col) / 4, 1, MaxRighe / 4) : 1;
        int r = a;
        while (r + 4 <= b)
        {
            int ng = Math.Min(gMax, (b - r) / 4);
            for (int i = 0; i < 4 * ng; i++) c.Leggi(c.R0 + r + i, t[i]);
            int bb = 0;
            for (; bb + 2 <= B; bb += 2)
                for (int g = 0; g < ng; g++) Dot4x2(t[4 * g], t[4 * g + 1], t[4 * g + 2], t[4 * g + 3], xs[bb], xs[bb + 1], ys[bb], ys[bb + 1], r + 4 * g);
            for (; bb < B; bb++)
                for (int g = 0; g < ng; g++) Dot4(t[4 * g], t[4 * g + 1], t[4 * g + 2], t[4 * g + 3], xs[bb], ys[bb], r + 4 * g);
            r += 4 * ng;
        }
        for (; r < b; r++)
        {
            c.Leggi(c.R0 + r, t[0]);
            for (int bb = 0; bb < B; bb++) ys[bb][r] = Dot(t[0], xs[bb], col);
        }
    }

    /// 4 righe contro 2 vettori: ogni dato letto serve 4 o 2 volte.
    static void Dot4x2(float[] w0, float[] w1, float[] w2, float[] w3, float[] x0, float[] x1, float[] y0, float[] y1, int r)
    {
        int n = w0.Length;
        var a0 = MemoryMarshal.Cast<float, Vector<float>>(w0.AsSpan()); var a1 = MemoryMarshal.Cast<float, Vector<float>>(w1.AsSpan());
        var a2 = MemoryMarshal.Cast<float, Vector<float>>(w2.AsSpan()); var a3 = MemoryMarshal.Cast<float, Vector<float>>(w3.AsSpan());
        var v0 = MemoryMarshal.Cast<float, Vector<float>>(x0.AsSpan(0, n)); var v1 = MemoryMarshal.Cast<float, Vector<float>>(x1.AsSpan(0, n));
        Vector<float> s00 = default, s10 = default, s20 = default, s30 = default, s01 = default, s11 = default, s21 = default, s31 = default;
        for (int i = 0; i < a0.Length; i++)
        {
            var p = v0[i]; var q = v1[i];
            var k0 = a0[i]; s00 += k0 * p; s01 += k0 * q;
            var k1 = a1[i]; s10 += k1 * p; s11 += k1 * q;
            var k2 = a2[i]; s20 += k2 * p; s21 += k2 * q;
            var k3 = a3[i]; s30 += k3 * p; s31 += k3 * q;
        }
        float d00 = Vector.Sum(s00), d10 = Vector.Sum(s10), d20 = Vector.Sum(s20), d30 = Vector.Sum(s30);
        float d01 = Vector.Sum(s01), d11 = Vector.Sum(s11), d21 = Vector.Sum(s21), d31 = Vector.Sum(s31);
        for (int i = a0.Length * Vector<float>.Count; i < n; i++)
        {
            float p = x0[i], q = x1[i];
            d00 += w0[i] * p; d10 += w1[i] * p; d20 += w2[i] * p; d30 += w3[i] * p;
            d01 += w0[i] * q; d11 += w1[i] * q; d21 += w2[i] * q; d31 += w3[i] * q;
        }
        y0[r] = d00; y0[r + 1] = d10; y0[r + 2] = d20; y0[r + 3] = d30;
        y1[r] = d01; y1[r + 1] = d11; y1[r + 2] = d21; y1[r + 3] = d31;
    }

    static void Dot4(float[] w0, float[] w1, float[] w2, float[] w3, float[] x, float[] y, int r)
    {
        int n = w0.Length;
        var a0 = MemoryMarshal.Cast<float, Vector<float>>(w0.AsSpan()); var a1 = MemoryMarshal.Cast<float, Vector<float>>(w1.AsSpan());
        var a2 = MemoryMarshal.Cast<float, Vector<float>>(w2.AsSpan()); var a3 = MemoryMarshal.Cast<float, Vector<float>>(w3.AsSpan());
        var v = MemoryMarshal.Cast<float, Vector<float>>(x.AsSpan(0, n));
        Vector<float> s0 = default, s1 = default, s2 = default, s3 = default;
        for (int i = 0; i < a0.Length; i++) { var p = v[i]; s0 += a0[i] * p; s1 += a1[i] * p; s2 += a2[i] * p; s3 += a3[i] * p; }
        float d0 = Vector.Sum(s0), d1 = Vector.Sum(s1), d2 = Vector.Sum(s2), d3 = Vector.Sum(s3);
        for (int i = a0.Length * Vector<float>.Count; i < n; i++) { float p = x[i]; d0 += w0[i] * p; d1 += w1[i] * p; d2 += w2[i] * p; d3 += w3[i] * p; }
        y[r] = d0; y[r + 1] = d1; y[r + 2] = d2; y[r + 3] = d3;
    }

    static float Dot(float[] a, float[] b, int n)
    {
        var va = MemoryMarshal.Cast<float, Vector<float>>(a.AsSpan(0, n)); var vb = MemoryMarshal.Cast<float, Vector<float>>(b.AsSpan(0, n));
        var acc = Vector<float>.Zero;
        for (int i = 0; i < va.Length; i++) acc += va[i] * vb[i];
        float s = Vector.Sum(acc);
        for (int i = va.Length * Vector<float>.Count; i < n; i++) s += a[i] * b[i];
        return s;
    }

    /// BF16 → float32 con istruzioni vettoriali (i 16 bit diventano la parte alta del float).
    public static void DaBf16(ReadOnlySpan<ushort> h, Span<float> f)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            var vh = MemoryMarshal.Cast<ushort, Vector<ushort>>(h);
            var vf = MemoryMarshal.Cast<float, Vector<uint>>(f[..h.Length]);
            for (int j = 0; j < vh.Length; j++)
            {
                Vector.Widen(vh[j], out var a, out var b);
                vf[2 * j] = a << 16; vf[2 * j + 1] = b << 16;
            }
            i = vh.Length * Vector<ushort>.Count;
        }
        for (; i < h.Length; i++) f[i] = BitConverter.UInt32BitsToSingle((uint)h[i] << 16);
    }

    /// FP16 → float32 con istruzioni vettoriali (esponente+mantissa spostati di 13 bit × 2^112, il segno a parte).
    public static void DaF16(ReadOnlySpan<ushort> h, Span<float> f)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            var mag = new Vector<uint>(0x7FFFu); var seg = new Vector<uint>(0x8000u); var mul = new Vector<float>(5.192296858534828e33f);
            var vh = MemoryMarshal.Cast<ushort, Vector<ushort>>(h);
            var vf = MemoryMarshal.Cast<float, Vector<float>>(f[..h.Length]);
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
}
