// TuttoGpu.cs — calcolo del token TUTTO sulla GPU per GgufChat35GPU e GgufChatQwen4GPU (file IDENTICO nei due programmi).
// Le attivazioni restano nella memoria della GPU per tutto il token: la CPU manda le parole e riceve i logit
// (più qualche vettore piccolo dove serve una scelta: esperti MoE, attenzione sparsa, n-grammi).
//  - Disp: le operazioni del calcolo. Due versioni:
//      Gpu.Vera  = la GPU vera (kernel PTX per NVIDIA, Metal per il Mac, scritti qui sotto);
//      GpuFinta  = gli STESSI conti in C# sulla CPU (--gpufinta): servono a provare tutto il percorso senza GPU,
//                  e sono la "specifica" dei kernel (ogni kernel fa esattamente quello che fa il suo metodo qui).
//  - I kernel hanno prima i puntatori, poi gli interi, poi i float (così vuole anche il ponte Metal).
using System.Runtime.InteropServices;
using System.Text;

/// Le operazioni del calcolo tutto sulla GPU. Indirizzi = ulong (memoria del dispositivo), dimensioni in float.
abstract class Disp
{
    public abstract ulong Alloca(long byteN);
    public abstract void Libera(ulong p);
    public abstract long LiberaByte();
    public abstract void Scrivi(ulong p, float[] a, long n);
    public abstract void ScriviI(ulong p, int[] a, int n);
    public abstract void Leggi(ulong p, float[] a, long n);
    /// Y (B righe da `righe`) = W · X (B righe da `col`), X e Y già nella memoria del dispositivo.
    public abstract void MatMul(GpuMatrice? g, Action<float[][], float[][]> cpu, int righe, int col, ulong pX, ulong pY, int B);
    /// Norma di nvec vettori da n valori per token: modo 0 = RmsNorm (· w), modo 1 = L2 (senza peso).
    /// Vettore v del token b: da off + b·passo + v·pv; peso del vettore v: da v·wpasso.
    public abstract void Norm(ulong x, ulong w, ulong y, int n, int nvec, int B, int pv, int passo, int wpasso, int off, float eps, int modo);
    /// RoPE sui primi nrot valori di ogni vettore (coppie i, i+nrot/2), tabella [posizione][nrot] = coseni | seni.
    public abstract void Rope(ulong buf, ulong tab, int nvec, int B, int pos0, int passo, int pv, int off, int nrot);
    /// Copia a pezzi: dst[b·rds + s·sds + i] = src[off + b·rss + s·sss + i], s < segs, i < nps.
    public abstract void Copia(ulong src, ulong dst, int B, int nps, int segs, int sss, int sds, int rss, int rds, int off);
    /// Attenzione: q (B·nteste·hd contigui), K/V in FP16; con usaC ogni token guarda solo le sue celle (co[b]..co[b+1]).
    public abstract void Att(ulong q, ulong k, ulong v, ulong s, ulong o, ulong c, ulong co, int B, int pos0, int nteste, int grp, int kvdim, int ctx, int hd, bool usaC, float scala);
    /// K e V dei B token → memoria della conversazione FP16 dalle posizioni pos0.
    public abstract void Kvs(ulong ks, ulong vs, ulong dk, ulong dv, int B, int rsk, int rsv, int offk, int offv, int kvdim, int pos0);
    /// a *= sigmoid(g) (modo 0) oppure a *= silu(g) (modo 1).
    public abstract void Sig(ulong a, ulong g, long n, int modo);
    /// Convoluzione causale per canale (stato cs: gli ultimi K−1 ingressi) e SiLU, token in ordine.
    public abstract void Conv(ulong mix, ulong w, ulong cs, ulong y, int rsm, int convdim, int K, int B);
    public abstract void DecBeta(ulong al, ulong be, ulong dtb, ulong a, ulong dec, ulong bet, int rsa, int rsb, int offa, int offb, int nv, int B);
    /// Ricorrenza del Gated DeltaNet (stato st: nv matrici hk×hk, riga j di h in st[h·hk·hk + j·hk ...]).
    public abstract void Delta(ulong y, ulong dec, ulong bet, ulong st, ulong o, int convdim, int nkh, int nv, int hk, int B, int dinner, float scala);
    /// dst[b·rsd + i] = src[b·rss + off + i]·mult (modo 1: poi SiLU).
    public abstract void Lin(ulong src, ulong dst, int B, int rss, int off, int rsd, int n, int modo, float mult);
    public abstract void HcMix(ulong xn, ulong g, ulong mix, int B, int D, int hcn, float k);
    public abstract void HcComb(ulong res, ulong o, ulong inj, int B, int rsi, int D, int hcn);
    /// o[idx[j]·D + i] += d[j·D + i] · w[j]
    public abstract void MadIdx(ulong o, ulong d, ulong idx, ulong w, int n, int D);
    /// dst[j·D + i] = src[idx[j]·D + i]
    public abstract void Racc(ulong src, ulong dst, ulong idx, int n, int D);
    /// o[b] = sigmoid(w · x[b])
    public abstract void DotSig(ulong x, ulong w, ulong o, int B, int D);
    public abstract void Zero(ulong p, long n);
    public abstract void PleDot(ulong kc, ulong q, ulong gt, int B, int D, int hcn);
    public abstract void PleGate(ulong val, ulong gt, ulong gated, int B, int D, int hcn);
    public abstract void PleConv(ulong res, ulong gated, ulong nrm, ulong w, ulong hist, int B, int HD, int K, int dil);
    /// x += y
    public abstract void Somma(ulong x, ulong y, long n);
    /// g = silu(g)·u
    public abstract void Silu(ulong g, ulong u, long n);

    public ulong Carica(float[] a) { ulong p = Alloca(Math.Max(4, a.LongLength * 4)); Scrivi(p, a, a.LongLength); return p; }
    public ulong CaricaI(int[] a) { ulong p = Alloca(Math.Max(4, a.LongLength * 4)); ScriviI(p, a, a.Length); return p; }
    public float[] LeggiTutto(ulong p, long n) { var a = new float[n]; Leggi(p, a, n); return a; }
    public static ulong Piu(ulong p, long nFloat) => p + (ulong)(nFloat * 4);

    /// Tabella della RoPE: per ogni posizione p e ogni i < nrot/2: cos e sin di angolo(p, i), calcolati in double come sulla CPU.
    public ulong TabellaRope(int ctx, int nrot, Func<int, int, double> angolo)
    {
        int half = nrot / 2; var t = new float[(long)ctx * nrot];
        for (int p = 0; p < ctx; p++)
            for (int i = 0; i < half; i++)
            {
                double a = angolo(p, i);
                t[(long)p * nrot + i] = (float)Math.Cos(a); t[(long)p * nrot + half + i] = (float)Math.Sin(a);
            }
        return Carica(t);
    }
}

// =====================================================================================================
/// La "GPU finta": gli stessi conti dei kernel, in C# sulla CPU (memoria = array di byte). Lenta, ma serve
/// a provare con --gpufinta, senza GPU, che il percorso tutto sulla GPU dà gli stessi risultati del calcolo normale.
sealed class GpuFinta : Disp
{
    readonly List<byte[]?> mem = new() { null };
    const int Sposta = 40;
    (byte[] a, int off) T(ulong p) => (mem[(int)(p >> Sposta)]!, (int)(p & ((1UL << Sposta) - 1)));
    Span<float> F(ulong p, long n) { var (a, o) = T(p); return MemoryMarshal.Cast<byte, float>(a.AsSpan(o, (int)(n * 4))); }
    Span<float> F(ulong p) { var (a, o) = T(p); return MemoryMarshal.Cast<byte, float>(a.AsSpan(o, (a.Length - o) / 4 * 4)); }
    Span<int> I(ulong p) { var (a, o) = T(p); return MemoryMarshal.Cast<byte, int>(a.AsSpan(o, (a.Length - o) / 4 * 4)); }
    Span<Half> H(ulong p) { var (a, o) = T(p); return MemoryMarshal.Cast<byte, Half>(a.AsSpan(o, (a.Length - o) / 2 * 2)); }
    static float Sig(float x) => 1f / (1f + MathF.Exp(-x));
    static float Sl(float x) => x / (1f + MathF.Exp(-x));

    public override ulong Alloca(long n) { mem.Add(new byte[n]); return (ulong)(mem.Count - 1) << Sposta; }
    public override void Libera(ulong p) => mem[(int)(p >> Sposta)] = null;
    public override long LiberaByte() => 1L << 40;
    public override void Scrivi(ulong p, float[] a, long n) => a.AsSpan(0, (int)n).CopyTo(F(p, n));
    public override void ScriviI(ulong p, int[] a, int n) => a.AsSpan(0, n).CopyTo(I(p));
    public override void Leggi(ulong p, float[] a, long n) => F(p, n).CopyTo(a);

    public override void MatMul(GpuMatrice? g, Action<float[][], float[][]> cpu, int righe, int col, ulong pX, ulong pY, int B)
    {
        var xs = new float[B][]; var ys = new float[B][];
        var X = F(pX);
        for (int b = 0; b < B; b++) { xs[b] = X.Slice(b * col, col).ToArray(); ys[b] = new float[righe]; }
        cpu(xs, ys);
        var Y = F(pY);
        for (int b = 0; b < B; b++) ys[b].CopyTo(Y.Slice(b * righe, righe));
    }

    public override void Norm(ulong x, ulong w, ulong y, int n, int nvec, int B, int pv, int passo, int wpasso, int off, float eps, int modo)
    {
        var X = F(x); var Y = F(y); var W = modo == 0 ? F(w) : Span<float>.Empty;
        for (int b = 0; b < B; b++)
            for (int v = 0; v < nvec; v++)
            {
                int bs = off + b * passo + v * pv, wb = v * wpasso; float ss = 0;
                for (int i = 0; i < n; i++) ss += X[bs + i] * X[bs + i];
                if (modo == 0) ss /= n;
                float inv = 1f / MathF.Sqrt(ss + eps);
                for (int i = 0; i < n; i++) { float t = X[bs + i] * inv; if (modo == 0) t *= W[wb + i]; Y[bs + i] = t; }
            }
    }

    public override void Rope(ulong buf, ulong tab, int nvec, int B, int pos0, int passo, int pv, int off, int nrot)
    {
        var X = F(buf); var Tb = F(tab); int half = nrot / 2;
        for (int b = 0; b < B; b++)
            for (int v = 0; v < nvec; v++)
            {
                int bs = off + b * passo + v * pv, p = pos0 + b;
                for (int i = 0; i < half; i++)
                {
                    float c = Tb[p * nrot + i], s = Tb[p * nrot + half + i], x0 = X[bs + i], x1 = X[bs + i + half];
                    X[bs + i] = x0 * c - x1 * s; X[bs + i + half] = x0 * s + x1 * c;
                }
            }
    }

    public override void Copia(ulong src, ulong dst, int B, int nps, int segs, int sss, int sds, int rss, int rds, int off)
    {
        var S = F(src); var Dd = F(dst);
        for (int b = 0; b < B; b++) for (int s = 0; s < segs; s++) for (int i = 0; i < nps; i++)
            Dd[b * rds + s * sds + i] = S[off + b * rss + s * sss + i];
    }

    public override void Att(ulong q, ulong k, ulong v, ulong s, ulong o, ulong c, ulong co, int B, int pos0, int nteste, int grp, int kvdim, int ctx, int hd, bool usaC, float scala)
    {
        var Q = F(q); var K = H(k); var V = H(v); var S = F(s); var O = F(o);
        var C = usaC ? I(c) : Span<int>.Empty; var CO = usaC ? I(co) : Span<int>.Empty;
        for (int b = 0; b < B; b++)
            for (int h = 0; h < nteste; h++)
            {
                int kvh = h / grp, riga = b * nteste + h, p = pos0 + b;
                int c0 = usaC ? CO[b] : 0, n = usaC ? CO[b + 1] - c0 : p + 1;
                float mx = float.NegativeInfinity;
                for (int t = 0; t < n; t++)
                {
                    int pos = usaC ? C[c0 + t] : t; float d = 0;
                    for (int i = 0; i < hd; i++) d += Q[riga * hd + i] * (float)K[pos * kvdim + kvh * hd + i];
                    d *= scala; S[riga * ctx + t] = d; mx = MathF.Max(mx, d);
                }
                float sum = 0;
                for (int t = 0; t < n; t++) { float e = MathF.Exp(S[riga * ctx + t] - mx); S[riga * ctx + t] = e; sum += e; }
                for (int i = 0; i < hd; i++)
                {
                    float acc = 0;
                    for (int t = 0; t < n; t++) { int pos = usaC ? C[c0 + t] : t; acc += S[riga * ctx + t] * (float)V[pos * kvdim + kvh * hd + i]; }
                    O[riga * hd + i] = acc / sum;
                }
            }
    }

    public override void Kvs(ulong ks, ulong vs, ulong dk, ulong dv, int B, int rsk, int rsv, int offk, int offv, int kvdim, int pos0)
    {
        var Ks = F(ks); var Vs = F(vs); var DK = H(dk); var DV = H(dv);
        for (int b = 0; b < B; b++) for (int i = 0; i < kvdim; i++)
        {
            DK[(pos0 + b) * kvdim + i] = (Half)Ks[b * rsk + offk + i];
            DV[(pos0 + b) * kvdim + i] = (Half)Vs[b * rsv + offv + i];
        }
    }

    public override void Sig(ulong a, ulong g, long n, int modo)
    {
        var A = F(a); var G = F(g);
        for (int i = 0; i < n; i++) A[i] *= modo == 0 ? Sig(G[i]) : Sl(G[i]);
    }

    public override void Conv(ulong mix, ulong w, ulong cs, ulong y, int rsm, int convdim, int K, int B)
    {
        var M = F(mix); var W = F(w); var CS = F(cs); var Y = F(y); int K1 = K - 1;
        for (int c = 0; c < convdim; c++)
            for (int b = 0; b < B; b++)
            {
                int so = c * K1, wo = c * K;
                float x = M[b * rsm + c], s = x * W[wo + K1];
                for (int i = 0; i < K1; i++) s += CS[so + i] * W[wo + i];
                for (int i = 0; i < K1 - 1; i++) CS[so + i] = CS[so + i + 1];
                if (K1 > 0) CS[so + K1 - 1] = x;
                Y[b * convdim + c] = Sl(s);
            }
    }

    public override void DecBeta(ulong al, ulong be, ulong dtb, ulong a, ulong dec, ulong bet, int rsa, int rsb, int offa, int offb, int nv, int B)
    {
        var AL = F(al); var BE = F(be); var DT = F(dtb); var A = F(a); var DE = F(dec); var BT = F(bet);
        for (int b = 0; b < B; b++) for (int h = 0; h < nv; h++)
        {
            float x = AL[b * rsa + offa + h] + DT[h];
            float sp = x > 20f ? x : MathF.Log(1f + MathF.Exp(x));
            DE[b * nv + h] = MathF.Exp(sp * A[h]); BT[b * nv + h] = Sig(BE[b * rsb + offb + h]);
        }
    }

    public override void Delta(ulong y, ulong dec, ulong bet, ulong st, ulong o, int convdim, int nkh, int nv, int hk, int B, int dinner, float scala)
    {
        var Y = F(y); var DE = F(dec); var BT = F(bet); var S = F(st); var O = F(o); int nk = nkh * hk;
        for (int h = 0; h < nv; h++)
            for (int j = 0; j < hk; j++)
            {
                int kh = h % nkh, sb = h * hk * hk + j * hk;
                for (int b = 0; b < B; b++)
                {
                    int yb = b * convdim; float d = DE[b * nv + h], be = BT[b * nv + h], dk = 0, oq = 0;
                    for (int i = 0; i < hk; i++) S[sb + i] *= d;
                    for (int i = 0; i < hk; i++) dk += S[sb + i] * Y[yb + nk + kh * hk + i];
                    float delta = (Y[yb + 2 * nk + h * hk + j] - dk) * be;
                    for (int i = 0; i < hk; i++) S[sb + i] += Y[yb + nk + kh * hk + i] * delta;
                    for (int i = 0; i < hk; i++) oq += S[sb + i] * Y[yb + kh * hk + i];
                    O[b * dinner + h * hk + j] = oq * scala;
                }
            }
    }

    public override void Lin(ulong src, ulong dst, int B, int rss, int off, int rsd, int n, int modo, float mult)
    {
        var S = F(src); var Dd = F(dst);
        for (int b = 0; b < B; b++) for (int i = 0; i < n; i++) { float v = S[b * rss + off + i] * mult; Dd[b * rsd + i] = modo == 1 ? Sl(v) : v; }
    }

    public override void HcMix(ulong xn, ulong g, ulong mix, int B, int D, int hcn, float k)
    {
        var X = F(xn); var G = F(g); var M = F(mix); int HD = hcn * D;
        for (int b = 0; b < B; b++) for (int i = 0; i < D; i++)
        {
            float m = 0;
            for (int c = 0; c < hcn; c++) { int ix = b * HD + c * D + i; m += X[ix] * Sig(G[ix]) * k; }
            M[b * D + i] = m;
        }
    }

    public override void HcComb(ulong res, ulong o, ulong inj, int B, int rsi, int D, int hcn)
    {
        var R = F(res); var O = F(o); var IJ = F(inj); int HD = hcn * D;
        for (int b = 0; b < B; b++) for (int c = 0; c < hcn; c++)
        {
            float w = 2f * Sig(IJ[b * rsi + c]);
            for (int i = 0; i < D; i++) R[b * HD + c * D + i] += O[b * D + i] * w;
        }
    }

    public override void MadIdx(ulong o, ulong d, ulong idx, ulong w, int n, int D)
    {
        var O = F(o); var Dd = F(d); var IX = I(idx); var W = F(w);
        for (int j = 0; j < n; j++) for (int i = 0; i < D; i++) O[IX[j] * D + i] += Dd[j * D + i] * W[j];
    }

    public override void Racc(ulong src, ulong dst, ulong idx, int n, int D)
    {
        var S = F(src); var Dd = F(dst); var IX = I(idx);
        for (int j = 0; j < n; j++) for (int i = 0; i < D; i++) Dd[j * D + i] = S[IX[j] * D + i];
    }

    public override void DotSig(ulong x, ulong w, ulong o, int B, int D)
    {
        var X = F(x); var W = F(w); var O = F(o);
        for (int b = 0; b < B; b++) { float s = 0; for (int i = 0; i < D; i++) s += W[i] * X[b * D + i]; O[b] = Sig(s); }
    }

    public override void Zero(ulong p, long n) => F(p, n).Clear();

    public override void PleDot(ulong kc, ulong q, ulong gt, int B, int D, int hcn)
    {
        var K = F(kc); var Q = F(q); var G = F(gt); int HD = hcn * D;
        for (int b = 0; b < B; b++) for (int c = 0; c < hcn; c++)
        {
            float s = 0; int bs = b * HD + c * D;
            for (int i = 0; i < D; i++) s += K[bs + i] * Q[bs + i];
            s /= MathF.Sqrt(D);
            G[b * hcn + c] = Sig(MathF.Sign(s) * MathF.Sqrt(MathF.Max(MathF.Abs(s), 1e-6f)));
        }
    }

    public override void PleGate(ulong val, ulong gt, ulong gated, int B, int D, int hcn)
    {
        var V = F(val); var G = F(gt); var O = F(gated); int HD = hcn * D;
        for (int b = 0; b < B; b++) for (int c = 0; c < hcn; c++) for (int i = 0; i < D; i++)
            O[b * HD + c * D + i] = V[b * D + i] * G[b * hcn + c];
    }

    public override void PleConv(ulong res, ulong gated, ulong nrm, ulong w, ulong hist, int B, int HD, int K, int dil)
    {
        int Hh = (K - 1) * dil;
        var R = F(res); var G = F(gated); var N = F(nrm); var W = F(w); var Hs = Hh > 0 ? F(hist) : Span<float>.Empty;
        for (int ch = 0; ch < HD; ch++)
            for (int b = 0; b < B; b++)
            {
                float sum = W[ch * K + K - 1] * N[b * HD + ch];
                for (int kk = 0; kk < K - 1; kk++) { int m = (K - 1 - kk) * dil; sum += W[ch * K + kk] * Hs[(Hh - m) * HD + ch]; }
                R[b * HD + ch] += G[b * HD + ch] + Sl(sum);
                if (Hh > 0) { for (int j = 0; j < Hh - 1; j++) Hs[j * HD + ch] = Hs[(j + 1) * HD + ch]; Hs[(Hh - 1) * HD + ch] = N[b * HD + ch]; }
            }
    }

    public override void Somma(ulong x, ulong y, long n) { var X = F(x); var Y = F(y); for (int i = 0; i < n; i++) X[i] += Y[i]; }
    public override void Silu(ulong g, ulong u, long n) { var G = F(g); var U = F(u); for (int i = 0; i < n; i++) G[i] = Sl(G[i]) * U[i]; }
}

// =====================================================================================================
/// La GPU vera: ogni operazione lancia il suo kernel (in coda, senza aspettare); si aspetta solo in Leggi.
unsafe sealed partial class Gpu
{
    public static bool Misto;   // --misto: calcolo di prima (solo le moltiplicazioni sulla GPU, il resto sulla CPU)
    readonly Dictionary<string, IntPtr> fTutto = new();

    bool tuttoProvato; string? tuttoErrore;

    /// Carica i kernel del calcolo tutto sulla GPU in un modulo A PARTE: se il driver (o Metal) non li accetta,
    /// il calcolo di prima continua a funzionare uguale. Restituisce null se tutto ok, altrimenti il motivo.
    public string? CaricaTutto()
    {
        if (tuttoProvato) return tuttoErrore;
        tuttoProvato = true;
        string testo = Mac ? "#include <metal_stdlib>\nusing namespace metal;\n" + TuttoKernel.Msl
                           : ".version 6.4\n.target sm_61\n.address_size 64\n" + TuttoKernel.Ptx;
        try
        {
            Ok(cuCtxSetCurrent(ctx), "contesto GPU");
            IntPtr mod = 1;
            if (Mac)
            {
                foreach (var kv in TuttoKernel.Firme) Metallo.AltreFirme[kv.Key] = kv.Value;
                if (Metallo.CompilaAltro(testo) != 0) throw new Exception(Metallo.Errore);
            }
            else
            {
                var img = Encoding.ASCII.GetBytes(testo + "\0"); var log = new byte[16384]; int r;
                fixed (byte* pi = img, pe = log)
                {
                    int* opz = stackalloc int[2]; void** val = stackalloc void*[2];
                    opz[0] = 5; val[0] = pe; opz[1] = 6; val[1] = (void*)(nint)log.Length;
                    r = cuModuleLoadDataEx(out mod, pi, 2, opz, val);
                }
                if (r != 0) throw new Exception($"il driver non accetta i kernel ({NomeErrore(r)}): " + Encoding.ASCII.GetString(log).TrimEnd('\0'));
            }
            foreach (var n in TuttoKernel.Nomi) fTutto[n] = Funzione(mod, n);
        }
        catch (Exception ex)
        {
            string file = Path.Combine(AppContext.BaseDirectory, Mac ? "kernel_tutto.metal" : "kernel_tutto.ptx");
            try { File.WriteAllText(file, testo); } catch { }
            tuttoErrore = ex.Message.Trim() + $" (kernel salvati in {file})";
        }
        return tuttoErrore;
    }

    public long MemoriaLiberaT()
    {
        Ok(cuCtxSetCurrent(ctx), "contesto GPU");
        Ok(cuMemGetInfo_v2(out nuint libera, out _), "memoria GPU");
        return (long)libera;
    }

    /// Lancia un kernel di TuttoGpu: argomenti ulong (puntatori), int, float, in quest'ordine.
    void LanciaK(string nome, long nx, uint gy, uint bx, params object[] a)
    {
        int n = a.Length;
        ulong* v = stackalloc ulong[n]; void** p = stackalloc void*[n];
        for (int i = 0; i < n; i++)
        {
            switch (a[i])
            {
                case ulong u: v[i] = u; break;
                case int k: *(uint*)&v[i] = (uint)k; break;
                case float f: *(float*)&v[i] = f; break;
                default: throw new Exception("argomento del kernel " + nome);
            }
            p[i] = &v[i];
        }
        uint gx = (uint)Math.Max(1, nx);
        Ok(cuLaunchKernel(fTutto[nome], gx, Math.Max(1u, gy), 1, bx, 1, 1, 0, IntPtr.Zero, p, null), "avvio kernel " + nome);
    }
    static long Gruppi(long n) => (n + 255) / 256;

    public sealed class Vera : Disp
    {
        readonly Gpu g; readonly ulong finto;   // finto: un buffer qualsiasi per i puntatori non usati (Metal vuole sempre un buffer)
        public Vera(Gpu gpu) { g = gpu; Ok(cuCtxSetCurrent(g.ctx), "contesto GPU"); finto = Alloca(256); }
        public override ulong Alloca(long n) => g.Alloca(Math.Max(16, n));
        public override void Libera(ulong p) => cuMemFree_v2(p);
        public override long LiberaByte() => g.MemoriaLiberaT();
        public override void Scrivi(ulong p, float[] a, long n) { Ok(cuCtxSetCurrent(g.ctx), "contesto GPU"); Su(p, a, n); }
        public override void ScriviI(ulong p, int[] a, int n) { Ok(cuCtxSetCurrent(g.ctx), "contesto GPU"); Su(p, a, n); }
        public override void Leggi(ulong p, float[] a, long n)
        {
            fixed (float* h = a) Ok(cuMemcpyDtoH_v2(h, p, (nuint)(n * 4)), "calcolo GPU");
        }
        public override void MatMul(GpuMatrice? m, Action<float[][], float[][]> cpu, int righe, int col, ulong pX, ulong pY, int B) => g.Lancia(m!, pX, pY, B);
        ulong W(ulong p) => p == 0 ? finto : p;

        public override void Norm(ulong x, ulong w, ulong y, int n, int nvec, int B, int pv, int passo, int wpasso, int off, float eps, int modo) =>
            g.LanciaK("t_norm", nvec, (uint)B, 256, x, W(w), y, n, pv, passo, wpasso, off, modo, eps);
        public override void Rope(ulong buf, ulong tab, int nvec, int B, int pos0, int passo, int pv, int off, int nrot) =>
            g.LanciaK("t_rope", nvec, (uint)B, 128, buf, tab, pos0, passo, pv, off, nrot);
        public override void Copia(ulong src, ulong dst, int B, int nps, int segs, int sss, int sds, int rss, int rds, int off)
        {
            int tot = B * segs * nps;
            g.LanciaK("t_copia", Gruppi(tot), 1, 256, src, dst, nps, segs, sss, sds, rss, rds, off, tot);
        }
        public override void Att(ulong q, ulong k, ulong v, ulong s, ulong o, ulong c, ulong co, int B, int pos0, int nteste, int grp, int kvdim, int ctx, int hd, bool usaC, float scala) =>
            g.LanciaK("t_att", nteste, (uint)B, 256, q, k, v, s, o, W(c), W(co), pos0, nteste, grp, kvdim, ctx, hd, usaC ? 1 : 0, scala);
        public override void Kvs(ulong ks, ulong vs, ulong dk, ulong dv, int B, int rsk, int rsv, int offk, int offv, int kvdim, int pos0)
        {
            int tot = B * kvdim;
            g.LanciaK("t_kvs", Gruppi(tot), 1, 256, ks, vs, dk, dv, rsk, rsv, offk, offv, kvdim, pos0 * kvdim, tot);
        }
        public override void Sig(ulong a, ulong gg, long n, int modo) => g.LanciaK("t_sig", Gruppi(n), 1, 256, a, gg, (int)n, modo);
        public override void Conv(ulong mix, ulong w, ulong cs, ulong y, int rsm, int convdim, int K, int B) =>
            g.LanciaK("t_conv", Gruppi(convdim), 1, 256, mix, w, cs, y, rsm, convdim, K, B);
        public override void DecBeta(ulong al, ulong be, ulong dtb, ulong a, ulong dec, ulong bet, int rsa, int rsb, int offa, int offb, int nv, int B)
        {
            int tot = B * nv;
            g.LanciaK("t_decbeta", Gruppi(tot), 1, 256, al, be, dtb, a, dec, bet, rsa, rsb, offa, offb, nv, tot);
        }
        public override void Delta(ulong y, ulong dec, ulong bet, ulong st, ulong o, int convdim, int nkh, int nv, int hk, int B, int dinner, float scala)
        {
            if (hk > 256) throw new Exception("DeltaNet: stato più largo di 256 non supportato sulla GPU");
            g.LanciaK("t_delta", (hk + 7) / 8, (uint)nv, 256, y, dec, bet, st, o, convdim, nkh, nv, hk, B, dinner, scala);
        }
        public override void Lin(ulong src, ulong dst, int B, int rss, int off, int rsd, int n, int modo, float mult)
        {
            int tot = B * n;
            g.LanciaK("t_lin", Gruppi(tot), 1, 256, src, dst, rss, off, rsd, n, tot, modo, mult);
        }
        public override void HcMix(ulong xn, ulong gg, ulong mix, int B, int D, int hcn, float k)
        {
            int tot = B * D;
            g.LanciaK("t_hcmix", Gruppi(tot), 1, 256, xn, gg, mix, D, hcn, tot, k);
        }
        public override void HcComb(ulong res, ulong o, ulong inj, int B, int rsi, int D, int hcn)
        {
            int tot = B * D;
            g.LanciaK("t_hccomb", Gruppi(tot), 1, 256, res, o, inj, rsi, D, hcn, tot);
        }
        public override void MadIdx(ulong o, ulong d, ulong idx, ulong w, int n, int D)
        {
            int tot = n * D;
            g.LanciaK("t_madidx", Gruppi(tot), 1, 256, o, d, idx, w, D, tot);
        }
        public override void Racc(ulong src, ulong dst, ulong idx, int n, int D)
        {
            int tot = n * D;
            g.LanciaK("t_racc", Gruppi(tot), 1, 256, src, dst, idx, D, tot);
        }
        public override void DotSig(ulong x, ulong w, ulong o, int B, int D) => g.LanciaK("t_dotsig", B, 1, 256, x, w, o, D);
        public override void Zero(ulong p, long n) => g.LanciaK("t_azzera", Gruppi(n), 1, 256, p, (int)n);
        public override void PleDot(ulong kc, ulong q, ulong gt, int B, int D, int hcn) => g.LanciaK("t_pledot", hcn, (uint)B, 256, kc, q, gt, D, hcn);
        public override void PleGate(ulong val, ulong gt, ulong gated, int B, int D, int hcn)
        {
            int tot = B * hcn * D;
            g.LanciaK("t_plegate", Gruppi(tot), 1, 256, val, gt, gated, D, hcn, tot);
        }
        public override void PleConv(ulong res, ulong gated, ulong nrm, ulong w, ulong hist, int B, int HD, int K, int dil) =>
            g.LanciaK("t_pleconv", Gruppi(HD), 1, 256, res, gated, nrm, w, W(hist), HD, K, dil, B);
        public override void Somma(ulong x, ulong y, long n) => g.LanciaK("t_somma", Gruppi(n), 1, 256, x, y, (int)n);
        public override void Silu(ulong gg, ulong u, long n) => g.LanciaK("t_silu", Gruppi(n), 1, 256, gg, u, (int)n);
    }
}

// =====================================================================================================
/// I kernel: PTX (NVIDIA) generato da un piccolo costruttore, e Metal (Mac). Stessi parametri, stessa griglia.
static class TuttoKernel
{
    public static readonly string[] Nomi =
    {
        "t_norm", "t_rope", "t_copia", "t_att", "t_kvs", "t_sig", "t_conv", "t_decbeta", "t_delta", "t_lin", "t_hcmix", "t_hccomb",
        "t_madidx", "t_racc", "t_dotsig", "t_azzera", "t_pledot", "t_plegate", "t_pleconv", "t_somma", "t_silu",
    };

    /// Per il ponte Metal: (puntatori, parametri in tutto, thread per gruppo).
    public static readonly Dictionary<string, (int, int, int)> Firme = new()
    {
        ["t_norm"] = (3, 10, 256), ["t_rope"] = (2, 7, 128), ["t_copia"] = (2, 10, 256), ["t_att"] = (7, 15, 256),
        ["t_kvs"] = (4, 11, 256), ["t_sig"] = (2, 4, 256), ["t_conv"] = (4, 8, 256), ["t_decbeta"] = (6, 12, 256),
        ["t_delta"] = (5, 12, 256), ["t_lin"] = (2, 9, 256), ["t_hcmix"] = (3, 7, 256), ["t_hccomb"] = (3, 7, 256),
        ["t_madidx"] = (4, 6, 256), ["t_racc"] = (3, 5, 256), ["t_dotsig"] = (3, 4, 256), ["t_azzera"] = (1, 2, 256),
        ["t_pledot"] = (3, 5, 256), ["t_plegate"] = (3, 6, 256), ["t_pleconv"] = (5, 9, 256), ["t_somma"] = (2, 3, 256),
        ["t_silu"] = (2, 3, 256),
    };

    // ------------------------------------------------------------------ costruttore PTX
    // Registri: puntatori %rd1.., interi %r1.., float %f1..; tid %r30, ctaid.x %r31, ctaid.y %r32, indice 1D %r33.
    // Lavoro: %r40-%r89, %rd20-%rd69, %f20-%f89. Macro: %r90-%r99, %f90-%f99, %rd70-%rd79, %p14-%p15.
    sealed class K
    {
        readonly StringBuilder s = new();
        public K(string nome, int np, int ni, int nf)
        {
            s.Append($"\n.visible .entry {nome}(\n");
            var par = new List<string>();
            for (int i = 0; i < np; i++) par.Add($"\t.param .u64 {nome}_p{i}");
            for (int i = 0; i < ni; i++) par.Add($"\t.param .u32 {nome}_i{i}");
            for (int i = 0; i < nf; i++) par.Add($"\t.param .f32 {nome}_f{i}");
            s.Append(string.Join(",\n", par)).Append("\n)\n{\n");
            s.Append("\t.reg .pred %p<16>;\n\t.reg .b16 %h<8>;\n\t.reg .b32 %r<100>;\n\t.reg .b64 %rd<80>;\n\t.reg .f32 %f<100>;\n");
            for (int i = 0; i < np; i++) s.Append($"\tld.param.u64 %rd{i + 1}, [{nome}_p{i}];\n\tcvta.to.global.u64 %rd{i + 1}, %rd{i + 1};\n");
            for (int i = 0; i < ni; i++) s.Append($"\tld.param.u32 %r{i + 1}, [{nome}_i{i}];\n");
            for (int i = 0; i < nf; i++) s.Append($"\tld.param.f32 %f{i + 1}, [{nome}_f{i}];\n");
            s.Append("\tmov.u32 %r30, %tid.x;\n\tmov.u32 %r31, %ctaid.x;\n\tmov.u32 %r32, %ctaid.y;\n");
        }
        public K A(string riga) { s.Append('\t').Append(riga).Append('\n'); return this; }
        public K Et(string et) { s.Append(et).Append(":\n"); return this; }
        /// indice 1D in %r33; esce se >= tot
        public K Id1(string tot) => A("mad.lo.u32 %r33, %r31, 256, %r30;").A($"setp.ge.u32 %p15, %r33, {tot};").A("@%p15 bra FINE;");
        /// rdDst = base + 4·idx (float/int)
        public K Ind(string rd, string bas, string idx) => A($"mul.wide.u32 {rd}, {idx}, 4;").A($"add.s64 {rd}, {bas}, {rd};");
        public K Ld(string f, string bas, string idx) => Ind("%rd70", bas, idx).A($"ld.global.f32 {f}, [%rd70];");
        public K LdI(string r, string bas, string idx) => Ind("%rd70", bas, idx).A($"ld.global.u32 {r}, [%rd70];");
        public K St(string bas, string idx, string f) => Ind("%rd71", bas, idx).A($"st.global.f32 [%rd71], {f};");
        public K LdH(string f, string bas, string idx) => A($"mul.wide.u32 %rd72, {idx}, 2;").A($"add.s64 %rd72, {bas}, %rd72;").A("ld.global.b16 %h1, [%rd72];").A($"cvt.f32.f16 {f}, %h1;");
        public K StH(string bas, string idx, string f) => A($"cvt.rn.f16.f32 %h2, {f};").A($"mul.wide.u32 %rd73, {idx}, 2;").A($"add.s64 %rd73, {bas}, %rd73;").A("st.global.b16 [%rd73], %h2;");
        /// dst = e^src
        public K Exp(string d, string x) => A($"mul.f32 %f97, {x}, 0f3FB8AA3B;").A($"ex2.approx.f32 {d}, %f97;");
        /// dst = 1/(1+e^-x)
        public K Sigm(string d, string x) => A($"neg.f32 %f96, {x};").Exp("%f96", "%f96").A("add.f32 %f96, %f96, 0f3F800000;").A($"rcp.rn.f32 {d}, %f96;");
        /// dst = x/(1+e^-x)
        public K Silu(string d, string x) => A($"neg.f32 %f96, {x};").Exp("%f96", "%f96").A("add.f32 %f96, %f96, 0f3F800000;").A($"div.rn.f32 {d}, {x}, %f96;");
        public K WarpRid(string f, string op)
        {
            foreach (int o in new[] { 16, 8, 4, 2, 1 })
                A($"mov.b32 %r98, {f};").A($"shfl.sync.bfly.b32 %r99, %r98, {o}, 31, -1;").A("mov.b32 %f99, %r99;").A($"{op}.f32 {f}, {f}, %f99;");
            return this;
        }
        /// riduzione su tutto il blocco (nw warp): il risultato in f per tutti i thread
        public K BloccoRid(string f, string op, int nw)
        {
            WarpRid(f, op);
            A("and.b32 %r97, %r30, 31;").A("shr.u32 %r96, %r30, 5;").A("setp.ne.u32 %p14, %r97, 0;").A("mov.u32 %r95, tRid;")
             .A("shl.b32 %r94, %r96, 2;").A("add.u32 %r94, %r95, %r94;").A($"@!%p14 st.shared.f32 [%r94], {f};").A("bar.sync 0;")
             .A($"ld.shared.f32 {f}, [%r95];");
            for (int w = 1; w < nw; w++) A($"ld.shared.f32 %f98, [%r95+{4 * w}];").A($"{op}.f32 {f}, {f}, %f98;");
            return A("bar.sync 0;");
        }
        public string Fine() { s.Append("FINE:\n\tret;\n}\n"); return s.ToString(); }
    }

    public static string Ptx => ptx ??= CreaPtx();
    static string? ptx;

    static string CreaPtx()
    {
        var t = new StringBuilder("\n.shared .align 4 .b8 tRid[64];\n.shared .align 4 .b8 tQ[1024];\n");

        // t_norm(x, w, y | n, pv, passo, wpasso, off, modo ; eps)   griglia (nvec, B), 256 thread
        var k = new K("t_norm", 3, 6, 1);
        k.A("mad.lo.u32 %r40, %r32, %r3, %r5;").A("mad.lo.u32 %r40, %r31, %r2, %r40;").A("mul.lo.u32 %r41, %r31, %r4;")
         .A("mov.f32 %f20, 0f00000000;").A("mov.u32 %r42, %r30;")
         .Et("N1").A("setp.ge.u32 %p1, %r42, %r1;").A("@%p1 bra N2;").A("add.u32 %r43, %r40, %r42;").Ld("%f21", "%rd1", "%r43")
         .A("fma.rn.f32 %f20, %f21, %f21, %f20;").A("add.u32 %r42, %r42, 256;").A("bra N1;")
         .Et("N2").BloccoRid("%f20", "add", 8)
         .A("setp.ne.u32 %p2, %r6, 0;").A("@%p2 bra N3;").A("cvt.rn.f32.u32 %f22, %r1;").A("div.rn.f32 %f20, %f20, %f22;")
         .Et("N3").A("add.f32 %f20, %f20, %f1;").A("sqrt.rn.f32 %f20, %f20;").A("rcp.rn.f32 %f23, %f20;").A("mov.u32 %r42, %r30;")
         .Et("N4").A("setp.ge.u32 %p1, %r42, %r1;").A("@%p1 bra FINE;").A("add.u32 %r43, %r40, %r42;").Ld("%f21", "%rd1", "%r43")
         .A("mul.rn.f32 %f21, %f21, %f23;").A("@%p2 bra N5;").A("add.u32 %r44, %r41, %r42;").Ld("%f24", "%rd2", "%r44").A("mul.rn.f32 %f21, %f21, %f24;")
         .Et("N5").St("%rd3", "%r43", "%f21").A("add.u32 %r42, %r42, 256;").A("bra N4;");
        t.Append(k.Fine());

        // t_rope(buf, tab | pos0, passo, pv, off, nrot)   griglia (nvec, B), 128 thread
        k = new K("t_rope", 2, 5, 0);
        k.A("shr.u32 %r40, %r5, 1;").A("setp.ge.u32 %p1, %r30, %r40;").A("@%p1 bra FINE;")
         .A("mad.lo.u32 %r41, %r32, %r2, %r4;").A("mad.lo.u32 %r41, %r31, %r3, %r41;").A("add.u32 %r42, %r1, %r32;")
         .A("mad.lo.u32 %r43, %r42, %r5, %r30;").A("add.u32 %r44, %r43, %r40;")
         .A("add.u32 %r45, %r41, %r30;").A("add.u32 %r46, %r45, %r40;")
         .Ld("%f20", "%rd1", "%r45").Ld("%f21", "%rd1", "%r46").Ld("%f22", "%rd2", "%r43").Ld("%f23", "%rd2", "%r44")
         .A("mul.rn.f32 %f24, %f20, %f22;").A("mul.rn.f32 %f25, %f21, %f23;").A("sub.rn.f32 %f24, %f24, %f25;")
         .A("mul.rn.f32 %f26, %f20, %f23;").A("mul.rn.f32 %f27, %f21, %f22;").A("add.rn.f32 %f26, %f26, %f27;")
         .St("%rd1", "%r45", "%f24").St("%rd1", "%r46", "%f26");
        t.Append(k.Fine());

        // t_copia(src, dst | nps, segs, sss, sds, rss, rds, off, tot)
        k = new K("t_copia", 2, 8, 0);
        k.Id1("%r8").A("mul.lo.u32 %r40, %r2, %r1;").A("div.u32 %r41, %r33, %r40;").A("mul.lo.u32 %r42, %r41, %r40;").A("sub.u32 %r42, %r33, %r42;")
         .A("div.u32 %r43, %r42, %r1;").A("mul.lo.u32 %r44, %r43, %r1;").A("sub.u32 %r44, %r42, %r44;")
         .A("mad.lo.u32 %r45, %r41, %r5, %r7;").A("mad.lo.u32 %r45, %r43, %r3, %r45;").A("add.u32 %r45, %r45, %r44;")
         .A("mul.lo.u32 %r46, %r41, %r6;").A("mad.lo.u32 %r46, %r43, %r4, %r46;").A("add.u32 %r46, %r46, %r44;")
         .Ld("%f20", "%rd1", "%r45").St("%rd2", "%r46", "%f20");
        t.Append(k.Fine());

        // t_att(q, k, v, s, o, c, co | pos0, nteste, grp, kvdim, ctx, hd, usaC ; scala)   griglia (nteste, B), 256 thread
        k = new K("t_att", 7, 7, 1);
        k.A("add.u32 %r40, %r1, %r32;").A("div.u32 %r41, %r31, %r3;").A("mad.lo.u32 %r42, %r32, %r2, %r31;")
         .A("setp.ge.u32 %p1, %r30, %r6;").A("@%p1 bra A1;").A("mad.lo.u32 %r43, %r42, %r6, %r30;").Ld("%f20", "%rd1", "%r43")
         .A("mov.u32 %r44, tQ;").A("shl.b32 %r45, %r30, 2;").A("add.u32 %r44, %r44, %r45;").A("st.shared.f32 [%r44], %f20;")
         .Et("A1").A("bar.sync 0;")
         .A("setp.ne.u32 %p2, %r7, 0;").A("add.u32 %r46, %r40, 1;").A("mov.u32 %r47, 0;")
         .A("@!%p2 bra A2;").LdI("%r47", "%rd7", "%r32").A("add.u32 %r48, %r32, 1;").LdI("%r49", "%rd7", "%r48").A("sub.u32 %r46, %r49, %r47;")
         .Et("A2").A("mul.wide.u32 %rd20, %r42, %r5;").A("shl.b64 %rd20, %rd20, 2;").A("add.s64 %rd20, %rd4, %rd20;")
         .A("mul.lo.u32 %r50, %r41, %r6;").A("shr.u32 %r51, %r30, 5;").A("and.b32 %r52, %r30, 31;")
         .A("mov.f32 %f21, 0fFF800000;").A("mov.u32 %r53, %r51;")
         .Et("P1").A("setp.ge.u32 %p3, %r53, %r46;").A("@%p3 bra P1E;").A("mov.u32 %r54, %r53;")
         .A("@!%p2 bra P1A;").A("add.u32 %r55, %r47, %r53;").LdI("%r54", "%rd6", "%r55")
         .Et("P1A").A("mad.lo.u32 %r56, %r54, %r4, %r50;").A("mov.f32 %f22, 0f00000000;").A("mov.u32 %r57, %r52;")
         .Et("P1I").A("setp.ge.u32 %p4, %r57, %r6;").A("@%p4 bra P1J;").A("mov.u32 %r58, tQ;").A("shl.b32 %r59, %r57, 2;").A("add.u32 %r58, %r58, %r59;")
         .A("ld.shared.f32 %f23, [%r58];").A("add.u32 %r60, %r56, %r57;").LdH("%f24", "%rd2", "%r60").A("fma.rn.f32 %f22, %f23, %f24, %f22;")
         .A("add.u32 %r57, %r57, 32;").A("bra P1I;")
         .Et("P1J").WarpRid("%f22", "add").A("mul.f32 %f22, %f22, %f1;")
         .A("setp.ne.u32 %p5, %r52, 0;").A("@%p5 bra P1K;").A("mul.wide.u32 %rd21, %r53, 4;").A("add.s64 %rd21, %rd20, %rd21;").A("st.global.f32 [%rd21], %f22;")
         .Et("P1K").A("max.f32 %f21, %f21, %f22;").A("add.u32 %r53, %r53, 8;").A("bra P1;")
         .Et("P1E").BloccoRid("%f21", "max", 8)
         .A("mov.f32 %f25, 0f00000000;").A("mov.u32 %r53, %r30;")
         .Et("P2").A("setp.ge.u32 %p3, %r53, %r46;").A("@%p3 bra P2E;").A("mul.wide.u32 %rd21, %r53, 4;").A("add.s64 %rd21, %rd20, %rd21;")
         .A("ld.global.f32 %f26, [%rd21];").A("sub.f32 %f26, %f26, %f21;").Exp("%f26", "%f26").A("st.global.f32 [%rd21], %f26;")
         .A("add.f32 %f25, %f25, %f26;").A("add.u32 %r53, %r53, 256;").A("bra P2;")
         .Et("P2E").BloccoRid("%f25", "add", 8)
         .A("setp.ge.u32 %p1, %r30, %r6;").A("@%p1 bra FINE;").A("mov.f32 %f27, 0f00000000;").A("mov.u32 %r53, 0;")
         .Et("P3").A("setp.ge.u32 %p3, %r53, %r46;").A("@%p3 bra P3E;").A("mov.u32 %r54, %r53;")
         .A("@!%p2 bra P3A;").A("add.u32 %r55, %r47, %r53;").LdI("%r54", "%rd6", "%r55")
         .Et("P3A").A("mad.lo.u32 %r56, %r54, %r4, %r50;").A("add.u32 %r56, %r56, %r30;").LdH("%f28", "%rd3", "%r56")
         .A("mul.wide.u32 %rd21, %r53, 4;").A("add.s64 %rd21, %rd20, %rd21;").A("ld.global.f32 %f29, [%rd21];")
         .A("fma.rn.f32 %f27, %f29, %f28, %f27;").A("add.u32 %r53, %r53, 1;").A("bra P3;")
         .Et("P3E").A("div.rn.f32 %f27, %f27, %f25;").A("mad.lo.u32 %r43, %r42, %r6, %r30;").St("%rd5", "%r43", "%f27");
        t.Append(k.Fine());

        // t_kvs(ks, vs, dk, dv | rsk, rsv, offk, offv, kvdim, posoff, tot)
        k = new K("t_kvs", 4, 7, 0);
        k.Id1("%r7").A("div.u32 %r40, %r33, %r5;").A("mul.lo.u32 %r41, %r40, %r5;").A("sub.u32 %r41, %r33, %r41;")
         .A("mad.lo.u32 %r42, %r40, %r1, %r3;").A("add.u32 %r42, %r42, %r41;").Ld("%f20", "%rd1", "%r42")
         .A("mad.lo.u32 %r43, %r40, %r2, %r4;").A("add.u32 %r43, %r43, %r41;").Ld("%f21", "%rd2", "%r43")
         .A("add.u32 %r44, %r6, %r33;").StH("%rd3", "%r44", "%f20").StH("%rd4", "%r44", "%f21");
        t.Append(k.Fine());

        // t_sig(a, g | n, modo)
        k = new K("t_sig", 2, 2, 0);
        k.Id1("%r1").Ld("%f20", "%rd2", "%r33").A("setp.ne.u32 %p1, %r2, 0;").A("@%p1 bra S1;").Sigm("%f21", "%f20").A("bra S2;")
         .Et("S1").Silu("%f21", "%f20")
         .Et("S2").Ld("%f22", "%rd1", "%r33").A("mul.rn.f32 %f22, %f22, %f21;").St("%rd1", "%r33", "%f22");
        t.Append(k.Fine());

        // t_conv(mix, w, cs, y | rsm, convdim, K, B)   un thread per canale
        k = new K("t_conv", 4, 4, 0);
        k.Id1("%r2").A("sub.u32 %r40, %r3, 1;").A("mul.lo.u32 %r41, %r33, %r40;").A("mul.lo.u32 %r42, %r33, %r3;").A("mov.u32 %r43, 0;")
         .Et("C1").A("setp.ge.u32 %p1, %r43, %r4;").A("@%p1 bra FINE;")
         .A("mad.lo.u32 %r44, %r43, %r1, %r33;").Ld("%f20", "%rd1", "%r44")
         .A("add.u32 %r45, %r42, %r40;").Ld("%f21", "%rd2", "%r45").A("mul.rn.f32 %f22, %f20, %f21;").A("mov.u32 %r46, 0;")
         .Et("C2").A("setp.ge.u32 %p2, %r46, %r40;").A("@%p2 bra C3;").A("add.u32 %r47, %r41, %r46;").Ld("%f23", "%rd3", "%r47")
         .A("add.u32 %r48, %r42, %r46;").Ld("%f24", "%rd2", "%r48").A("mul.rn.f32 %f23, %f23, %f24;").A("add.rn.f32 %f22, %f22, %f23;")
         .A("add.u32 %r46, %r46, 1;").A("bra C2;")
         .Et("C3").A("mov.u32 %r46, 0;").A("sub.u32 %r49, %r40, 1;")
         .Et("C4").A("setp.ge.s32 %p2, %r46, %r49;").A("@%p2 bra C5;").A("add.u32 %r47, %r41, %r46;").A("add.u32 %r50, %r47, 1;")
         .Ld("%f23", "%rd3", "%r50").St("%rd3", "%r47", "%f23").A("add.u32 %r46, %r46, 1;").A("bra C4;")
         .Et("C5").A("setp.eq.u32 %p2, %r40, 0;").A("@%p2 bra C6;").A("add.u32 %r47, %r41, %r49;").St("%rd3", "%r47", "%f20")
         .Et("C6").Silu("%f25", "%f22").A("mad.lo.u32 %r51, %r43, %r2, %r33;").St("%rd4", "%r51", "%f25")
         .A("add.u32 %r43, %r43, 1;").A("bra C1;");
        t.Append(k.Fine());

        // t_decbeta(al, be, dtb, a, dec, bet | rsa, rsb, offa, offb, nv, tot)
        k = new K("t_decbeta", 6, 6, 0);
        k.Id1("%r6").A("div.u32 %r40, %r33, %r5;").A("mul.lo.u32 %r41, %r40, %r5;").A("sub.u32 %r41, %r33, %r41;")
         .A("mad.lo.u32 %r42, %r40, %r1, %r3;").A("add.u32 %r42, %r42, %r41;").Ld("%f20", "%rd1", "%r42").Ld("%f21", "%rd3", "%r41")
         .A("add.f32 %f20, %f20, %f21;").A("mov.f32 %f22, %f20;").A("setp.gt.f32 %p1, %f20, 0f41A00000;").A("@%p1 bra D1;")
         .Exp("%f22", "%f20").A("add.f32 %f22, %f22, 0f3F800000;").A("lg2.approx.f32 %f22, %f22;").A("mul.f32 %f22, %f22, 0f3F317218;")
         .Et("D1").Ld("%f23", "%rd4", "%r41").A("mul.rn.f32 %f22, %f22, %f23;").Exp("%f24", "%f22").St("%rd5", "%r33", "%f24")
         .A("mad.lo.u32 %r43, %r40, %r2, %r4;").A("add.u32 %r43, %r43, %r41;").Ld("%f25", "%rd2", "%r43").Sigm("%f26", "%f25").St("%rd6", "%r33", "%f26");
        t.Append(k.Fine());

        // t_delta(y, dec, bet, st, o | convdim, nkh, nv, hk, B, dinner ; scala)   griglia (hk/8, nv): un warp per riga j
        k = new K("t_delta", 5, 6, 1);
        k.A("shr.u32 %r40, %r30, 5;").A("and.b32 %r41, %r30, 31;").A("shl.b32 %r42, %r31, 3;").A("add.u32 %r42, %r42, %r40;")
         .A("setp.ge.u32 %p9, %r42, %r4;").A("@%p9 bra FINE;")
         .A("mov.u32 %r43, %r32;").A("rem.u32 %r44, %r43, %r2;").A("mul.lo.u32 %r45, %r2, %r4;")
         .A("mul.lo.u32 %r46, %r43, %r4;").A("mul.lo.u32 %r46, %r46, %r4;").A("mad.lo.u32 %r46, %r42, %r4, %r46;");
        for (int m = 0; m < 8; m++)
            k.A($"add.u32 %r{50 + m}, %r41, {32 * m};").A($"setp.lt.u32 %p{1 + m}, %r{50 + m}, %r4;").A($"mov.f32 %f{30 + m}, 0f00000000;")
             .A($"add.u32 %r58, %r46, %r{50 + m};").A($"@%p{1 + m} mul.wide.u32 %rd20, %r58, 4;").A($"@%p{1 + m} add.s64 %rd20, %rd4, %rd20;")
             .A($"@%p{1 + m} ld.global.f32 %f{30 + m}, [%rd20];");
        k.A("mov.u32 %r60, 0;")
         .Et("R1").A("setp.ge.u32 %p10, %r60, %r5;").A("@%p10 bra R2;")
         .A("mul.lo.u32 %r61, %r60, %r1;").A("mad.lo.u32 %r62, %r60, %r3, %r43;").Ld("%f20", "%rd2", "%r62").Ld("%f21", "%rd3", "%r62")
         .A("mad.lo.u32 %r63, %r44, %r4, %r61;").A("add.u32 %r64, %r63, %r45;");   // r63 = inizio q (testa kh), r64 = inizio k
        for (int m = 0; m < 8; m++)
            k.A($"mul.rn.f32 %f{30 + m}, %f{30 + m}, %f20;").A($"mov.f32 %f{40 + m}, 0f00000000;").A($"mov.f32 %f{50 + m}, 0f00000000;")
             .A($"add.u32 %r65, %r64, %r{50 + m};").A($"@%p{1 + m} mul.wide.u32 %rd21, %r65, 4;").A($"@%p{1 + m} add.s64 %rd21, %rd1, %rd21;")
             .A($"@%p{1 + m} ld.global.f32 %f{40 + m}, [%rd21];")
             .A($"add.u32 %r65, %r63, %r{50 + m};").A($"@%p{1 + m} mul.wide.u32 %rd21, %r65, 4;").A($"@%p{1 + m} add.s64 %rd21, %rd1, %rd21;")
             .A($"@%p{1 + m} ld.global.f32 %f{50 + m}, [%rd21];");
        k.A("mov.f32 %f22, 0f00000000;");
        for (int m = 0; m < 8; m++) k.A($"fma.rn.f32 %f22, %f{30 + m}, %f{40 + m}, %f22;");
        k.WarpRid("%f22", "add")
         .A("shl.b32 %r66, %r45, 1;").A("add.u32 %r66, %r66, %r61;").A("mad.lo.u32 %r66, %r43, %r4, %r66;").A("add.u32 %r66, %r66, %r42;")
         .Ld("%f23", "%rd1", "%r66").A("sub.rn.f32 %f23, %f23, %f22;").A("mul.rn.f32 %f23, %f23, %f21;");
        for (int m = 0; m < 8; m++) k.A($"mul.rn.f32 %f60, %f{40 + m}, %f23;").A($"add.rn.f32 %f{30 + m}, %f{30 + m}, %f60;");
        k.A("mov.f32 %f24, 0f00000000;");
        for (int m = 0; m < 8; m++) k.A($"fma.rn.f32 %f24, %f{30 + m}, %f{50 + m}, %f24;");
        k.WarpRid("%f24", "add").A("setp.ne.u32 %p11, %r41, 0;").A("@%p11 bra R3;")
         .A("mul.f32 %f24, %f24, %f1;").A("mul.lo.u32 %r67, %r60, %r6;").A("mad.lo.u32 %r67, %r43, %r4, %r67;").A("add.u32 %r67, %r67, %r42;")
         .St("%rd5", "%r67", "%f24")
         .Et("R3").A("add.u32 %r60, %r60, 1;").A("bra R1;")
         .Et("R2");
        for (int m = 0; m < 8; m++)
            k.A($"add.u32 %r58, %r46, %r{50 + m};").A($"@%p{1 + m} mul.wide.u32 %rd20, %r58, 4;").A($"@%p{1 + m} add.s64 %rd20, %rd4, %rd20;")
             .A($"@%p{1 + m} st.global.f32 [%rd20], %f{30 + m};");
        t.Append(k.Fine());

        // t_lin(src, dst | rss, off, rsd, n, tot, modo ; mult)
        k = new K("t_lin", 2, 6, 1);
        k.Id1("%r5").A("div.u32 %r40, %r33, %r4;").A("mul.lo.u32 %r41, %r40, %r4;").A("sub.u32 %r41, %r33, %r41;")
         .A("mad.lo.u32 %r42, %r40, %r1, %r2;").A("add.u32 %r42, %r42, %r41;").Ld("%f20", "%rd1", "%r42").A("mul.rn.f32 %f20, %f20, %f1;")
         .A("setp.eq.u32 %p1, %r6, 0;").A("@%p1 bra L1;").Silu("%f20", "%f20")
         .Et("L1").A("mad.lo.u32 %r43, %r40, %r3, %r41;").St("%rd2", "%r43", "%f20");
        t.Append(k.Fine());

        // t_hcmix(xn, g, mix | D, hcn, tot ; k)
        k = new K("t_hcmix", 3, 3, 1);
        k.Id1("%r3").A("div.u32 %r40, %r33, %r1;").A("mul.lo.u32 %r41, %r40, %r1;").A("sub.u32 %r41, %r33, %r41;")
         .A("mul.lo.u32 %r42, %r1, %r2;").A("mad.lo.u32 %r43, %r40, %r42, %r41;").A("mov.f32 %f20, 0f00000000;").A("mov.u32 %r44, 0;")
         .Et("H1").A("setp.ge.u32 %p1, %r44, %r2;").A("@%p1 bra H2;").Ld("%f21", "%rd1", "%r43").Ld("%f22", "%rd2", "%r43").Sigm("%f23", "%f22")
         .A("mul.rn.f32 %f21, %f21, %f23;").A("mul.rn.f32 %f21, %f21, %f1;").A("add.rn.f32 %f20, %f20, %f21;")
         .A("add.u32 %r43, %r43, %r1;").A("add.u32 %r44, %r44, 1;").A("bra H1;")
         .Et("H2").St("%rd3", "%r33", "%f20");
        t.Append(k.Fine());

        // t_hccomb(res, o, inj | rsi, D, hcn, tot)
        k = new K("t_hccomb", 3, 4, 0);
        k.Id1("%r4").A("div.u32 %r40, %r33, %r2;").A("mul.lo.u32 %r41, %r40, %r2;").A("sub.u32 %r41, %r33, %r41;")
         .Ld("%f20", "%rd2", "%r33").A("mul.lo.u32 %r42, %r2, %r3;").A("mad.lo.u32 %r43, %r40, %r42, %r41;").A("mul.lo.u32 %r45, %r40, %r1;").A("mov.u32 %r44, 0;")
         .Et("H1").A("setp.ge.u32 %p1, %r44, %r3;").A("@%p1 bra FINE;").A("add.u32 %r46, %r45, %r44;").Ld("%f21", "%rd3", "%r46").Sigm("%f22", "%f21")
         .A("mul.rn.f32 %f22, %f22, 0f40000000;").Ld("%f23", "%rd1", "%r43").A("mul.rn.f32 %f24, %f20, %f22;").A("add.rn.f32 %f23, %f23, %f24;").St("%rd1", "%r43", "%f23")
         .A("add.u32 %r43, %r43, %r2;").A("add.u32 %r44, %r44, 1;").A("bra H1;");
        t.Append(k.Fine());

        // t_madidx(o, d, idx, w | D, tot)
        k = new K("t_madidx", 4, 2, 0);
        k.Id1("%r2").A("div.u32 %r40, %r33, %r1;").A("mul.lo.u32 %r41, %r40, %r1;").A("sub.u32 %r41, %r33, %r41;")
         .LdI("%r42", "%rd3", "%r40").A("mad.lo.u32 %r43, %r42, %r1, %r41;").Ld("%f20", "%rd2", "%r33").Ld("%f21", "%rd4", "%r40")
         .Ld("%f22", "%rd1", "%r43").A("mul.rn.f32 %f20, %f20, %f21;").A("add.rn.f32 %f22, %f22, %f20;").St("%rd1", "%r43", "%f22");
        t.Append(k.Fine());

        // t_racc(src, dst, idx | D, tot)
        k = new K("t_racc", 3, 2, 0);
        k.Id1("%r2").A("div.u32 %r40, %r33, %r1;").A("mul.lo.u32 %r41, %r40, %r1;").A("sub.u32 %r41, %r33, %r41;")
         .LdI("%r42", "%rd3", "%r40").A("mad.lo.u32 %r43, %r42, %r1, %r41;").Ld("%f20", "%rd1", "%r43").St("%rd2", "%r33", "%f20");
        t.Append(k.Fine());

        // t_dotsig(x, w, o | D)   griglia B, 256 thread
        k = new K("t_dotsig", 3, 1, 0);
        k.A("mul.lo.u32 %r40, %r31, %r1;").A("mov.f32 %f20, 0f00000000;").A("mov.u32 %r41, %r30;")
         .Et("G1").A("setp.ge.u32 %p1, %r41, %r1;").A("@%p1 bra G2;").Ld("%f21", "%rd2", "%r41").A("add.u32 %r42, %r40, %r41;").Ld("%f22", "%rd1", "%r42")
         .A("fma.rn.f32 %f20, %f21, %f22, %f20;").A("add.u32 %r41, %r41, 256;").A("bra G1;")
         .Et("G2").BloccoRid("%f20", "add", 8).A("setp.ne.u32 %p2, %r30, 0;").A("@%p2 bra FINE;").Sigm("%f23", "%f20").St("%rd3", "%r31", "%f23");
        t.Append(k.Fine());

        // t_azzera(p | tot)
        k = new K("t_azzera", 1, 1, 0);
        k.Id1("%r1").A("mov.f32 %f20, 0f00000000;").St("%rd1", "%r33", "%f20");
        t.Append(k.Fine());

        // t_pledot(kc, q, gt | D, hcn)   griglia (hcn, B), 256 thread
        k = new K("t_pledot", 3, 2, 0);
        k.A("mul.lo.u32 %r40, %r1, %r2;").A("mul.lo.u32 %r41, %r32, %r40;").A("mad.lo.u32 %r41, %r31, %r1, %r41;")
         .A("mov.f32 %f20, 0f00000000;").A("mov.u32 %r42, %r30;")
         .Et("Q1").A("setp.ge.u32 %p1, %r42, %r1;").A("@%p1 bra Q2;").A("add.u32 %r43, %r41, %r42;").Ld("%f21", "%rd1", "%r43").Ld("%f22", "%rd2", "%r43")
         .A("fma.rn.f32 %f20, %f21, %f22, %f20;").A("add.u32 %r42, %r42, 256;").A("bra Q1;")
         .Et("Q2").BloccoRid("%f20", "add", 8).A("setp.ne.u32 %p2, %r30, 0;").A("@%p2 bra FINE;")
         .A("cvt.rn.f32.u32 %f21, %r1;").A("sqrt.rn.f32 %f21, %f21;").A("div.rn.f32 %f20, %f20, %f21;")
         .A("abs.f32 %f22, %f20;").A("max.f32 %f22, %f22, 0f358637BD;").A("sqrt.rn.f32 %f22, %f22;")
         .A("setp.lt.f32 %p3, %f20, 0f00000000;").A("@%p3 neg.f32 %f22, %f22;").A("setp.eq.f32 %p4, %f20, 0f00000000;").A("@%p4 mov.f32 %f22, 0f00000000;")
         .Sigm("%f23", "%f22").A("mad.lo.u32 %r44, %r32, %r2, %r31;").St("%rd3", "%r44", "%f23");
        t.Append(k.Fine());

        // t_plegate(val, gt, gated | D, hcn, tot)
        k = new K("t_plegate", 3, 3, 0);
        k.Id1("%r3").A("mul.lo.u32 %r40, %r1, %r2;").A("div.u32 %r41, %r33, %r40;").A("mul.lo.u32 %r42, %r41, %r40;").A("sub.u32 %r42, %r33, %r42;")
         .A("div.u32 %r43, %r42, %r1;").A("mul.lo.u32 %r44, %r43, %r1;").A("sub.u32 %r44, %r42, %r44;")
         .A("mad.lo.u32 %r45, %r41, %r1, %r44;").Ld("%f20", "%rd1", "%r45").A("mad.lo.u32 %r46, %r41, %r2, %r43;").Ld("%f21", "%rd2", "%r46")
         .A("mul.rn.f32 %f20, %f20, %f21;").St("%rd3", "%r33", "%f20");
        t.Append(k.Fine());

        // t_pleconv(res, gated, nrm, w, hist | HD, K, dil, B)   un thread per canale
        k = new K("t_pleconv", 5, 4, 0);
        k.Id1("%r1").A("sub.u32 %r40, %r2, 1;").A("mul.lo.u32 %r41, %r40, %r3;").A("mul.lo.u32 %r42, %r33, %r2;").A("mov.u32 %r43, 0;")
         .Et("V1").A("setp.ge.u32 %p1, %r43, %r4;").A("@%p1 bra FINE;").A("mad.lo.u32 %r44, %r43, %r1, %r33;")
         .A("add.u32 %r45, %r42, %r40;").Ld("%f20", "%rd4", "%r45").Ld("%f21", "%rd3", "%r44").A("mul.rn.f32 %f22, %f20, %f21;").A("mov.u32 %r46, 0;")
         .Et("V2").A("setp.ge.u32 %p2, %r46, %r40;").A("@%p2 bra V3;").A("sub.u32 %r47, %r40, %r46;").A("mul.lo.u32 %r47, %r47, %r3;")
         .A("sub.u32 %r48, %r41, %r47;").A("mad.lo.u32 %r48, %r48, %r1, %r33;").Ld("%f23", "%rd5", "%r48")
         .A("add.u32 %r49, %r42, %r46;").Ld("%f24", "%rd4", "%r49").A("mul.rn.f32 %f24, %f24, %f23;").A("add.rn.f32 %f22, %f22, %f24;")
         .A("add.u32 %r46, %r46, 1;").A("bra V2;")
         .Et("V3").Silu("%f25", "%f22").Ld("%f26", "%rd2", "%r44").A("add.rn.f32 %f26, %f26, %f25;").Ld("%f27", "%rd1", "%r44")
         .A("add.rn.f32 %f27, %f27, %f26;").St("%rd1", "%r44", "%f27")
         .A("setp.eq.u32 %p2, %r41, 0;").A("@%p2 bra V5;").A("mov.u32 %r46, 0;").A("sub.u32 %r50, %r41, 1;")
         .Et("V4").A("setp.ge.u32 %p3, %r46, %r50;").A("@%p3 bra V4E;").A("mad.lo.u32 %r51, %r46, %r1, %r33;").A("add.u32 %r52, %r51, %r1;")
         .Ld("%f28", "%rd5", "%r52").St("%rd5", "%r51", "%f28").A("add.u32 %r46, %r46, 1;").A("bra V4;")
         .Et("V4E").A("mad.lo.u32 %r51, %r50, %r1, %r33;").St("%rd5", "%r51", "%f21")
         .Et("V5").A("add.u32 %r43, %r43, 1;").A("bra V1;");
        t.Append(k.Fine());

        // t_somma(x, y | tot)   t_silu(g, u | tot)
        k = new K("t_somma", 2, 1, 0);
        k.Id1("%r1").Ld("%f20", "%rd1", "%r33").Ld("%f21", "%rd2", "%r33").A("add.rn.f32 %f20, %f20, %f21;").St("%rd1", "%r33", "%f20");
        t.Append(k.Fine());
        k = new K("t_silu", 2, 1, 0);
        k.Id1("%r1").Ld("%f20", "%rd1", "%r33").Ld("%f21", "%rd2", "%r33").Silu("%f22", "%f20").A("mul.rn.f32 %f22, %f22, %f21;").St("%rd1", "%r33", "%f22");
        t.Append(k.Fine());
        return t.ToString();
    }

    // ------------------------------------------------------------------ Metal (Mac): stessi conti, stessi parametri
    public const string Msl = @"
// ---- calcolo TUTTO sulla GPU (TuttoGpu.cs)
static float t_sg(float x) { return 1.0f / (1.0f + exp(-x)); }
static float t_sl(float x) { return x / (1.0f + exp(-x)); }

kernel void t_norm(device const float* X [[buffer(0)]], device const float* W [[buffer(1)]], device float* Y [[buffer(2)]],
                   constant uint& n [[buffer(3)]], constant uint& pv [[buffer(4)]], constant uint& passo [[buffer(5)]],
                   constant uint& wpasso [[buffer(6)]], constant uint& off [[buffer(7)]], constant uint& modo [[buffer(8)]],
                   constant float& eps [[buffer(9)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]])
{
    threadgroup float red[8];
    uint bs = off + tg.y * passo + tg.x * pv, wb = tg.x * wpasso;
    float s = 0;
    for (uint i = tid; i < n; i += 256) s = fma(X[bs + i], X[bs + i], s);
    s = simd_sum(s); if (ln == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = red[0]; for (uint w = 1; w < 8; w++) s += red[w];
    if (modo == 0) s = s / (float)n;
    float inv = 1.0f / sqrt(s + eps);
    for (uint i = tid; i < n; i += 256) { float t = X[bs + i] * inv; if (modo == 0) t = t * W[wb + i]; Y[bs + i] = t; }
}

kernel void t_rope(device float* Bf [[buffer(0)]], device const float* T [[buffer(1)]], constant uint& pos0 [[buffer(2)]],
                   constant uint& passo [[buffer(3)]], constant uint& pv [[buffer(4)]], constant uint& off [[buffer(5)]],
                   constant uint& nrot [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    uint hm = nrot / 2; if (tid >= hm) return;
    uint bs = off + tg.y * passo + tg.x * pv, tb = (pos0 + tg.y) * nrot + tid;
    float x0 = Bf[bs + tid], x1 = Bf[bs + tid + hm], c = T[tb], s = T[tb + hm];
    Bf[bs + tid] = x0 * c - x1 * s; Bf[bs + tid + hm] = x0 * s + x1 * c;
}

kernel void t_copia(device const float* S [[buffer(0)]], device float* D [[buffer(1)]], constant uint& nps [[buffer(2)]],
                    constant uint& segs [[buffer(3)]], constant uint& sss [[buffer(4)]], constant uint& sds [[buffer(5)]],
                    constant uint& rss [[buffer(6)]], constant uint& rds [[buffer(7)]], constant uint& off [[buffer(8)]],
                    constant uint& tot [[buffer(9)]], uint e [[thread_position_in_grid]])
{
    if (e >= tot) return;
    uint per = segs * nps, b = e / per, r = e - b * per, s = r / nps, i = r - s * nps;
    D[b * rds + s * sds + i] = S[off + b * rss + s * sss + i];
}

kernel void t_att(device const float* Q [[buffer(0)]], device const half* K [[buffer(1)]], device const half* V [[buffer(2)]],
                  device float* S [[buffer(3)]], device float* O [[buffer(4)]], device const int* C [[buffer(5)]], device const int* CO [[buffer(6)]],
                  constant uint& pos0 [[buffer(7)]], constant uint& nteste [[buffer(8)]], constant uint& grp [[buffer(9)]],
                  constant uint& kv [[buffer(10)]], constant uint& cx [[buffer(11)]], constant uint& hd [[buffer(12)]],
                  constant uint& usaC [[buffer(13)]], constant float& scala [[buffer(14)]],
                  uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]])
{
    threadgroup float q[256];
    threadgroup float red[8];
    uint h = tg.x, b = tg.y, kvh = h / grp, riga = b * nteste + h;
    if (tid < hd) q[tid] = Q[riga * hd + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c0 = usaC ? (uint)CO[b] : 0, n = usaC ? (uint)CO[b + 1] - c0 : pos0 + b + 1;
    device float* s = S + (ulong)riga * cx;
    uint koff = kvh * hd;
    float mx = -INFINITY;
    for (uint t = sg; t < n; t += 8)
    {
        uint pos = usaC ? (uint)C[c0 + t] : t;
        device const half* k = K + (ulong)pos * kv + koff;
        float d = 0;
        for (uint i = ln; i < hd; i += 32) d = fma(q[i], (float)k[i], d);
        d = simd_sum(d) * scala;
        if (ln == 0) s[t] = d;
        mx = max(mx, d);
    }
    mx = simd_max(mx); if (ln == 0) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    mx = red[0]; for (uint w = 1; w < 8; w++) mx = max(mx, red[w]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint t = tid; t < n; t += 256) { float e = exp(s[t] - mx); s[t] = e; sum += e; }
    sum = simd_sum(sum); if (ln == 0) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    sum = red[0]; for (uint w = 1; w < 8; w++) sum += red[w];
    if (tid >= hd) return;
    float acc = 0;
    for (uint t = 0; t < n; t++) { uint pos = usaC ? (uint)C[c0 + t] : t; acc = fma(s[t], (float)V[(ulong)pos * kv + koff + tid], acc); }
    O[riga * hd + tid] = acc / sum;
}

kernel void t_kvs(device const float* KS [[buffer(0)]], device const float* VS [[buffer(1)]], device half* DK [[buffer(2)]],
                  device half* DV [[buffer(3)]], constant uint& rsk [[buffer(4)]], constant uint& rsv [[buffer(5)]],
                  constant uint& offk [[buffer(6)]], constant uint& offv [[buffer(7)]], constant uint& kvdim [[buffer(8)]],
                  constant uint& posoff [[buffer(9)]], constant uint& tot [[buffer(10)]], uint e [[thread_position_in_grid]])
{
    if (e >= tot) return;
    uint b = e / kvdim, i = e - b * kvdim;
    DK[(ulong)posoff + e] = (half)KS[b * rsk + offk + i]; DV[(ulong)posoff + e] = (half)VS[b * rsv + offv + i];
}

kernel void t_sig(device float* A [[buffer(0)]], device const float* G [[buffer(1)]], constant uint& n [[buffer(2)]],
                  constant uint& modo [[buffer(3)]], uint e [[thread_position_in_grid]])
{
    if (e >= n) return;
    float g = G[e]; A[e] = A[e] * (modo == 0 ? t_sg(g) : t_sl(g));
}

kernel void t_conv(device const float* M [[buffer(0)]], device const float* W [[buffer(1)]], device float* CS [[buffer(2)]],
                   device float* Y [[buffer(3)]], constant uint& rsm [[buffer(4)]], constant uint& convdim [[buffer(5)]],
                   constant uint& K [[buffer(6)]], constant uint& B [[buffer(7)]], uint c [[thread_position_in_grid]])
{
    if (c >= convdim) return;
    uint K1 = K - 1, so = c * K1, wo = c * K;
    for (uint b = 0; b < B; b++)
    {
        float x = M[b * rsm + c], s = x * W[wo + K1];
        for (uint i = 0; i < K1; i++) s = s + CS[so + i] * W[wo + i];
        for (uint i = 0; i + 1 < K1; i++) CS[so + i] = CS[so + i + 1];
        if (K1 > 0) CS[so + K1 - 1] = x;
        Y[b * convdim + c] = t_sl(s);
    }
}

kernel void t_decbeta(device const float* AL [[buffer(0)]], device const float* BE [[buffer(1)]], device const float* DT [[buffer(2)]],
                      device const float* A [[buffer(3)]], device float* DE [[buffer(4)]], device float* BT [[buffer(5)]],
                      constant uint& rsa [[buffer(6)]], constant uint& rsb [[buffer(7)]], constant uint& offa [[buffer(8)]],
                      constant uint& offb [[buffer(9)]], constant uint& nv [[buffer(10)]], constant uint& tot [[buffer(11)]],
                      uint e [[thread_position_in_grid]])
{
    if (e >= tot) return;
    uint b = e / nv, h = e - b * nv;
    float x = AL[b * rsa + offa + h] + DT[h];
    float sp = x > 20.0f ? x : log(1.0f + exp(x));
    DE[e] = exp(sp * A[h]); BT[e] = t_sg(BE[b * rsb + offb + h]);
}

kernel void t_delta(device const float* Y [[buffer(0)]], device const float* DE [[buffer(1)]], device const float* BT [[buffer(2)]],
                    device float* ST [[buffer(3)]], device float* O [[buffer(4)]], constant uint& convdim [[buffer(5)]],
                    constant uint& nkh [[buffer(6)]], constant uint& nv [[buffer(7)]], constant uint& hk [[buffer(8)]],
                    constant uint& B [[buffer(9)]], constant uint& dinner [[buffer(10)]], constant float& scala [[buffer(11)]],
                    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]])
{
    uint j = tg.x * 8 + sg; if (j >= hk) return;
    uint h = tg.y, kh = h % nkh, nk = nkh * hk, sb = h * hk * hk + j * hk;
    float r[8], kk[8], qq[8];
    for (uint m = 0; m < 8; m++) { uint i = ln + 32 * m; r[m] = i < hk ? ST[sb + i] : 0.0f; }
    for (uint b = 0; b < B; b++)
    {
        uint yb = b * convdim; float d = DE[b * nv + h], be = BT[b * nv + h], dk = 0, oq = 0;
        for (uint m = 0; m < 8; m++)
        {
            uint i = ln + 32 * m; r[m] = r[m] * d;
            kk[m] = i < hk ? Y[yb + nk + kh * hk + i] : 0.0f; qq[m] = i < hk ? Y[yb + kh * hk + i] : 0.0f;
            dk = fma(r[m], kk[m], dk);
        }
        dk = simd_sum(dk);
        float delta = (Y[yb + 2 * nk + h * hk + j] - dk) * be;
        for (uint m = 0; m < 8; m++) { r[m] = r[m] + kk[m] * delta; oq = fma(r[m], qq[m], oq); }
        oq = simd_sum(oq);
        if (ln == 0) O[b * dinner + h * hk + j] = oq * scala;
    }
    for (uint m = 0; m < 8; m++) { uint i = ln + 32 * m; if (i < hk) ST[sb + i] = r[m]; }
}

kernel void t_lin(device const float* S [[buffer(0)]], device float* D [[buffer(1)]], constant uint& rss [[buffer(2)]],
                  constant uint& off [[buffer(3)]], constant uint& rsd [[buffer(4)]], constant uint& n [[buffer(5)]],
                  constant uint& tot [[buffer(6)]], constant uint& modo [[buffer(7)]], constant float& mult [[buffer(8)]],
                  uint e [[thread_position_in_grid]])
{
    if (e >= tot) return;
    uint b = e / n, i = e - b * n;
    float v = S[b * rss + off + i] * mult;
    D[b * rsd + i] = modo == 1 ? t_sl(v) : v;
}

kernel void t_hcmix(device const float* XN [[buffer(0)]], device const float* G [[buffer(1)]], device float* M [[buffer(2)]],
                    constant uint& D [[buffer(3)]], constant uint& hcn [[buffer(4)]], constant uint& tot [[buffer(5)]],
                    constant float& k [[buffer(6)]], uint e [[thread_position_in_grid]])
{
    if (e >= tot) return;
    uint b = e / D, i = e - b * D, ix = b * hcn * D + i;
    float m = 0;
    for (uint c = 0; c < hcn; c++, ix += D) m = m + (XN[ix] * t_sg(G[ix])) * k;
    M[e] = m;
}

kernel void t_hccomb(device float* R [[buffer(0)]], device const float* O [[buffer(1)]], device const float* IJ [[buffer(2)]],
                     constant uint& rsi [[buffer(3)]], constant uint& D [[buffer(4)]], constant uint& hcn [[buffer(5)]],
                     constant uint& tot [[buffer(6)]], uint e [[thread_position_in_grid]])
{
    if (e >= tot) return;
    uint b = e / D, i = e - b * D, ix = b * hcn * D + i;
    float o = O[e];
    for (uint c = 0; c < hcn; c++, ix += D) { float w = 2.0f * t_sg(IJ[b * rsi + c]); R[ix] = R[ix] + o * w; }
}

kernel void t_madidx(device float* O [[buffer(0)]], device const float* Dd [[buffer(1)]], device const int* IX [[buffer(2)]],
                     device const float* W [[buffer(3)]], constant uint& D [[buffer(4)]], constant uint& tot [[buffer(5)]],
                     uint e [[thread_position_in_grid]])
{
    if (e >= tot) return;
    uint j = e / D, i = e - j * D, o = (uint)IX[j] * D + i;
    O[o] = O[o] + Dd[e] * W[j];
}

kernel void t_racc(device const float* S [[buffer(0)]], device float* Dd [[buffer(1)]], device const int* IX [[buffer(2)]],
                   constant uint& D [[buffer(3)]], constant uint& tot [[buffer(4)]], uint e [[thread_position_in_grid]])
{
    if (e >= tot) return;
    uint j = e / D, i = e - j * D;
    Dd[e] = S[(uint)IX[j] * D + i];
}

kernel void t_dotsig(device const float* X [[buffer(0)]], device const float* W [[buffer(1)]], device float* O [[buffer(2)]],
                     constant uint& D [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]])
{
    threadgroup float red[8];
    float s = 0;
    for (uint i = tid; i < D; i += 256) s = fma(W[i], X[tg.x * D + i], s);
    s = simd_sum(s); if (ln == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    s = red[0]; for (uint w = 1; w < 8; w++) s += red[w];
    O[tg.x] = t_sg(s);
}

kernel void t_azzera(device float* P [[buffer(0)]], constant uint& tot [[buffer(1)]], uint e [[thread_position_in_grid]])
{
    if (e < tot) P[e] = 0.0f;
}

kernel void t_pledot(device const float* KC [[buffer(0)]], device const float* Q [[buffer(1)]], device float* GT [[buffer(2)]],
                     constant uint& D [[buffer(3)]], constant uint& hcn [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]])
{
    threadgroup float red[8];
    uint bs = tg.y * hcn * D + tg.x * D;
    float s = 0;
    for (uint i = tid; i < D; i += 256) s = fma(KC[bs + i], Q[bs + i], s);
    s = simd_sum(s); if (ln == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    s = red[0]; for (uint w = 1; w < 8; w++) s += red[w];
    s = s / sqrt((float)D);
    float a = sqrt(max(fabs(s), 1e-6f));
    a = s > 0 ? a : (s < 0 ? -a : 0.0f);
    GT[tg.y * hcn + tg.x] = t_sg(a);
}

kernel void t_plegate(device const float* V [[buffer(0)]], device const float* GT [[buffer(1)]], device float* O [[buffer(2)]],
                      constant uint& D [[buffer(3)]], constant uint& hcn [[buffer(4)]], constant uint& tot [[buffer(5)]],
                      uint e [[thread_position_in_grid]])
{
    if (e >= tot) return;
    uint HD = hcn * D, b = e / HD, r = e - b * HD, c = r / D, i = r - c * D;
    O[e] = V[b * D + i] * GT[b * hcn + c];
}

kernel void t_pleconv(device float* R [[buffer(0)]], device const float* G [[buffer(1)]], device const float* N [[buffer(2)]],
                      device const float* W [[buffer(3)]], device float* HS [[buffer(4)]], constant uint& HD [[buffer(5)]],
                      constant uint& K [[buffer(6)]], constant uint& dil [[buffer(7)]], constant uint& B [[buffer(8)]],
                      uint ch [[thread_position_in_grid]])
{
    if (ch >= HD) return;
    uint H = (K - 1) * dil;
    for (uint b = 0; b < B; b++)
    {
        uint ix = b * HD + ch;
        float sum = W[ch * K + K - 1] * N[ix];
        for (uint kk = 0; kk + 1 < K; kk++) { uint m = (K - 1 - kk) * dil; sum = sum + W[ch * K + kk] * HS[(H - m) * HD + ch]; }
        R[ix] = R[ix] + (G[ix] + t_sl(sum));
        if (H > 0) { for (uint j = 0; j + 1 < H; j++) HS[j * HD + ch] = HS[(j + 1) * HD + ch]; HS[(H - 1) * HD + ch] = N[ix]; }
    }
}

kernel void t_somma(device float* X [[buffer(0)]], device const float* Y [[buffer(1)]], constant uint& tot [[buffer(2)]],
                    uint e [[thread_position_in_grid]])
{
    if (e < tot) X[e] = X[e] + Y[e];
}

kernel void t_silu(device float* G [[buffer(0)]], device const float* U [[buffer(1)]], constant uint& tot [[buffer(2)]],
                   uint e [[thread_position_in_grid]])
{
    if (e < tot) G[e] = t_sl(G[e]) * U[e];
}
";
}
