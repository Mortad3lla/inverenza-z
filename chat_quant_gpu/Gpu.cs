// Gpu.cs — tutta la parte GPU di GgufChatQGPU (copia di quella di GgufChatGPU + kernel per i pesi QUANTIZZATI e F16).
// Parla DIRETTAMENTE con il driver NVIDIA (libcuda.so.1 su Ubuntu, nvcuda.dll su Windows) tramite la CUDA driver API.
// I kernel sono in PTX (l'"assembly" delle GPU NVIDIA) scritti a mano qui sotto: il driver li compila al volo
// per la scheda presente. Niente CUDA Toolkit, niente NuGet, niente da installare.
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;

unsafe sealed partial class Gpu   // sul Mac: Metal.cs
{
    const string L = "cuda";
    static readonly IntPtr libreria;

    static Gpu()
    {
        foreach (var n in OperatingSystem.IsWindows() ? new[] { "nvcuda.dll" } : new[] { "libcuda.so.1", "libcuda.so" })
            if (NativeLibrary.TryLoad(n, out libreria)) break;
        if (libreria != IntPtr.Zero)
            NativeLibrary.SetDllImportResolver(typeof(Gpu).Assembly, (nome, _, _) => nome == L ? libreria : IntPtr.Zero);
    }

    [DllImport(L, EntryPoint = "cuInit")] static extern int nv_cuInit(uint flags);
    [DllImport(L, EntryPoint = "cuDeviceGetCount")] static extern int nv_cuDeviceGetCount(out int n);
    [DllImport(L, EntryPoint = "cuDeviceGet")] static extern int nv_cuDeviceGet(out int dev, int ordinale);
    [DllImport(L, EntryPoint = "cuDeviceGetName")] static extern int nv_cuDeviceGetName(byte* nome, int len, int dev);
    [DllImport(L, EntryPoint = "cuDeviceGetAttribute")] static extern int nv_cuDeviceGetAttribute(out int v, int attributo, int dev);
    [DllImport(L, EntryPoint = "cuDevicePrimaryCtxRetain")] static extern int nv_cuDevicePrimaryCtxRetain(out IntPtr ctx, int dev);
    [DllImport(L, EntryPoint = "cuCtxSetCurrent")] static extern int nv_cuCtxSetCurrent(IntPtr ctx);
    [DllImport(L, EntryPoint = "cuMemGetInfo_v2")] static extern int nv_cuMemGetInfo_v2(out nuint libera, out nuint totale);
    [DllImport(L, EntryPoint = "cuMemAlloc_v2")] static extern int nv_cuMemAlloc_v2(out ulong p, nuint n);
    [DllImport(L, EntryPoint = "cuMemFree_v2")] static extern int nv_cuMemFree_v2(ulong p);
    [DllImport(L, EntryPoint = "cuMemcpyHtoD_v2")] static extern int nv_cuMemcpyHtoD_v2(ulong dst, void* src, nuint n);
    [DllImport(L, EntryPoint = "cuMemcpyDtoH_v2")] static extern int nv_cuMemcpyDtoH_v2(void* dst, ulong src, nuint n);
    [DllImport(L, EntryPoint = "cuModuleLoadDataEx")] static extern int nv_cuModuleLoadDataEx(out IntPtr mod, byte* immagine, uint nOpz, int* opz, void** valori);
    [DllImport(L, EntryPoint = "cuModuleGetFunction")] static extern int nv_cuModuleGetFunction(out IntPtr f, IntPtr mod, byte* nome);
    [DllImport(L, EntryPoint = "cuLaunchKernel")] static extern int nv_cuLaunchKernel(IntPtr f, uint gx, uint gy, uint gz, uint bx, uint by, uint bz,
                                                    uint memCondivisa, IntPtr stream, void** parametri, void** extra);
    [DllImport(L, EntryPoint = "cuGetErrorName")] static extern int nv_cuGetErrorName(int errore, out IntPtr testo);

    public static bool ZSemplice;
    public static bool Misto;       // --misto: norme, rope e somme sulla CPU come prima (solo le moltiplicazioni e l'attenzione sulla GPU)
    public static bool AttCpu;      // --attcpu: attenzione sulla CPU come prima   // --zsemplice: vecchio kernel compresso (un thread per riga)
    public string Nome = "";
    int nSM = 16;
    public long BytePesi, Libera;
    readonly IntPtr ctx, fBf, fZ, fZw, fAtt, fBf1, fZw1, fQ, fQ1, fNorm, fQk, fKv, fSilu, fSomma;   // ...1: versioni da 1 token (PTX e Metal); fQ: quantizzati e F16
    ulong dX, dY; long capX, capY;
    float[] hx = Array.Empty<float>(), hy = Array.Empty<float>();
    const double GB = 1073741824.0;

    public Gpu()
    {
        if (libreria == IntPtr.Zero && !Mac)
            throw new Exception(OperatingSystem.IsWindows() ? "nvcuda.dll non trovato (manca il driver NVIDIA)"
                                                            : "libcuda.so.1 non trovato (manca il driver NVIDIA)");
        Ok(cuInit(0), "avvio driver");
        Ok(cuDeviceGetCount(out int quante), "conteggio GPU");
        if (quante == 0) throw new Exception("nessuna GPU NVIDIA trovata");
        Ok(cuDeviceGet(out int dev, 0), "scelta GPU");
        byte* nb = stackalloc byte[256];
        Ok(cuDeviceGetName(nb, 256, dev), "nome GPU");
        Nome = Marshal.PtrToStringAnsi((IntPtr)nb) ?? "?";
        cuDeviceGetAttribute(out int maj, 75, dev); cuDeviceGetAttribute(out int min, 76, dev);
        if (cuDeviceGetAttribute(out int sm, 16, dev) == 0 && sm > 0) nSM = sm;
        Ok(cuDevicePrimaryCtxRetain(out ctx, dev), "contesto GPU");
        Ok(cuCtxSetCurrent(ctx), "contesto GPU");
        Ok(cuMemGetInfo_v2(out nuint libera, out nuint totale), "memoria GPU");
        Console.WriteLine(Mac ? $"GPU: {Nome} · memoria per la GPU {totale / GB:N1} GB, libera {libera / GB:N1} GB"
                              : $"GPU: {Nome} (compute {maj}.{min}) · VRAM {totale / GB:N1} GB, libera {libera / GB:N1} GB");
        Libera = (long)libera;

        // compila i kernel PTX
        string testo = Mac ? Metallo.Sorgente : Ptx.Testo();
        var img = Encoding.ASCII.GetBytes(testo + "\0");
        var logErr = new byte[16384]; var logInfo = new byte[16384];
        IntPtr mod; int r;
        fixed (byte* pi = img, pe = logErr, pn = logInfo)
        {
            int* opz = stackalloc int[4]; void** val = stackalloc void*[4];
            opz[0] = 5; val[0] = pe;  opz[1] = 6; val[1] = (void*)(nint)logErr.Length;     // log errori
            opz[2] = 3; val[2] = pn;  opz[3] = 4; val[3] = (void*)(nint)logInfo.Length;    // log info
            r = cuModuleLoadDataEx(out mod, pi, 4, opz, val);
        }
        if (r != 0)
        {
            string file = Path.Combine(AppContext.BaseDirectory, Mac ? "kernel_gpu.metal" : "kernel_gpu.ptx");
            try { File.WriteAllText(file, testo); } catch { }
            throw new Exception((Mac ? "Metal non accetta i kernel.\n" : $"il driver non accetta il codice PTX ({NomeErrore(r)}).\n") +
                                Encoding.ASCII.GetString(logErr).TrimEnd('\0') + $"\n(i kernel sono salvati in {file})");
        }
        fBf = Funzione(mod, "mv_bf16");
        fZ = Funzione(mod, "mv_z");
        fZw = Funzione(mod, "mv_zw");
        fBf1 = Funzione(mod, "mv_bf16_1"); fZw1 = Funzione(mod, "mv_zw1");   // versioni da 1 token: in chat si genera 1 token alla volta
        fAtt = Funzione(mod, "att");
        fQ = Funzione(mod, "mv_q"); fQ1 = Funzione(mod, "mv_q1");
        fNorm = Funzione(mod, "rmsnorm"); fQk = Funzione(mod, "qkrope"); fKv = Funzione(mod, "kvscrivi");   // calcolo tutto sulla GPU
        fSilu = Funzione(mod, "silu"); fSomma = Funzione(mod, "somma");
    }

    static IntPtr Funzione(IntPtr mod, string nome)
    {
        var b = Encoding.ASCII.GetBytes(nome + "\0");
        IntPtr f;
        fixed (byte* p = b) Ok(cuModuleGetFunction(out f, mod, p), "kernel " + nome);
        return f;
    }

    static string NomeErrore(int e) => cuGetErrorName(e, out IntPtr s) == 0 && s != IntPtr.Zero ? Marshal.PtrToStringAnsi(s) ?? e.ToString() : e.ToString();

    static void Ok(int r, string cosa)
    {
        if (r == 0) return;
        string n = NomeErrore(r);
        throw new Exception($"{cosa}: errore {(Mac ? "Metal" : "CUDA")} {n} ({r})" + (n.Contains("OUT_OF_MEMORY") ? " → VRAM insufficiente" : ""));
    }

    ulong Alloca(long n)
    {
        Ok(cuMemAlloc_v2(out ulong p, (nuint)n), $"memoria GPU ({n / 1048576.0:N0} MB)");
        return p;
    }

    static void Su<T>(ulong dst, T[] src, long quanti) where T : unmanaged
    {
        fixed (T* s = src) Ok(cuMemcpyHtoD_v2(dst, s, (nuint)(quanti * sizeof(T))), "copia verso la GPU");
    }

    ulong Carica<T>(T[] dati) where T : unmanaged
    {
        long n = dati.LongLength * sizeof(T);
        ulong p = Alloca(n); Su(p, dati, dati.LongLength); BytePesi += n;
        return p;
    }

    public GpuMatrice CaricaBF16(MatriceBF16 m)
    {
        if (m.Colonne % 2 != 0) throw new Exception("GPU: servono colonne pari");
        return new GpuMatrice { Righe = m.Righe, Colonne = m.Colonne, W = Carica(m.D) };
    }

    /// Pesi quantizzati: i blocchi vanno nella VRAM così come sono nel file e si decodificano dentro il kernel.
    public GpuMatrice CaricaQ(MatriceQ m)
    {
        int qk = MatriceQ.Tipi[m.Tipo].qk;
        if (m.Colonne % qk != 0) throw new Exception($"GPU: colonne {m.Colonne} non multiple del blocco ({qk})");
        return new GpuMatrice { Righe = m.Righe, Colonne = m.Colonne, Q = m.Tipo, Bpr = (uint)m.BytePerRiga, W = Carica(m.D) };
    }

    public GpuMatrice CaricaF16(MatriceF16 m)
    {
        if (m.Colonne % 2 != 0) throw new Exception("GPU: servono colonne pari");
        return new GpuMatrice { Righe = m.Righe, Colonne = m.Colonne, Q = 1, Bpr = (uint)(m.Colonne * 2), W = Carica(m.D) };
    }

    public GpuMatrice CaricaZ(MatriceZ m) => CaricaZ(m, ZSemplice);

    public GpuMatrice CaricaZ(MatriceZ m, bool semplice)
    {
        if (m.Colonne % 4 != 0) throw new Exception("GPU: le colonne devono essere multiple di 4");
        if (!semplice)
        {
            var v = m.PreparaGpuV();
            return new GpuMatrice
            {
                Z = true, V = true, Righe = m.Righe, Colonne = m.Colonne,
                Tab = Carica(m.Tab), T12 = Carica(v.T12), Ew = Carica(v.Ew), RowW = Carica(v.RowW), Sm = Carica(m.SmTutto()),
            };
        }
        var d = m.PreparaGpu();
        return new GpuMatrice
        {
            Z = true, Righe = m.Righe, Colonne = m.Colonne,
            Tab = Carica(m.Tab), Ex = Carica(d.Ex), Sm = Carica(d.Sm),
            Start = Carica(d.Start), Split = Carica(d.Split), After = Carica(d.After),
        };
    }

    // ------------------------------------------------------------------ attenzione
    // Memoria della conversazione: per ogni strato K e V in FP16, [posizione][kvDim].
    ulong[] dK = Array.Empty<ulong>(), dV = Array.Empty<ulong>();
    ulong dQ, dO, dS; int aCtx, aKv, aTeste;
    const int MaxB = 32;                       // token per passata (il prompt va a pezzi da 32)
    ushort[] hk = Array.Empty<ushort>(), hv = Array.Empty<ushort>();
    float[] hq = Array.Empty<float>(), ho = Array.Empty<float>();

    /// Quanti token di conversazione stanno nella VRAM libera adesso (multiplo di 256), lasciando un margine.
    public int CtxMassimo(int strati, int kvDim, int teste)
    {
        Ok(cuCtxSetCurrent(ctx), "contesto GPU");
        Ok(cuMemGetInfo_v2(out nuint libera, out _), "memoria GPU");
        long margine = (Mac ? 1024L : 192L) << 20;   // sul Mac la stessa memoria serve anche a macOS
        long perToken = (long)strati * kvDim * 2 * 2 + (long)MaxB * teste * 4;
        long n = ((long)libera - margine - (long)MaxB * teste * 128 * 4 * 2) / perToken;
        return (int)Math.Clamp(n / 256 * 256, 0, 1 << 20);
    }

    public void PreparaAttenzione(int strati, int ctxTok, int kvDim, int teste)
    {
        aCtx = ctxTok; aKv = kvDim; aTeste = teste;
        dK = new ulong[strati]; dV = new ulong[strati];
        for (int l = 0; l < strati; l++) { dK[l] = Alloca((long)ctxTok * kvDim * 2); dV[l] = Alloca((long)ctxTok * kvDim * 2); }
        dQ = Alloca((long)MaxB * teste * 128 * 4); dO = Alloca((long)MaxB * teste * 128 * 4);
        dS = Alloca((long)MaxB * teste * ctxTok * 4);
    }

    /// Scrive K e V dei B token (posizioni pos0..pos0+B-1) nella memoria della conversazione dello strato l.
    public void ScriviKV(int l, int pos0, float[][] k, float[][] v)
    {
        Ok(cuCtxSetCurrent(ctx), "contesto GPU");
        int B = k.Length; long n = (long)B * aKv;
        if (pos0 + B > aCtx) throw new Exception("contesto pieno");
        if (hk.LongLength < n) { hk = new ushort[n]; hv = new ushort[n]; }
        for (int b = 0; b < B; b++)
            for (int i = 0; i < aKv; i++)
            {
                hk[b * aKv + i] = BitConverter.HalfToUInt16Bits((Half)k[b][i]);
                hv[b * aKv + i] = BitConverter.HalfToUInt16Bits((Half)v[b][i]);
            }
        ulong off = (ulong)pos0 * (ulong)aKv * 2;
        Su(dK[l] + off, hk, n); Su(dV[l] + off, hv, n);
    }

    /// att[b] = attenzione dei B token (q già normalizzato e ruotato) su tutte le posizioni fino alla propria.
    public void Attenzione(int l, int pos0, float[][] q, float[][] att, float scala)
    {
        Ok(cuCtxSetCurrent(ctx), "contesto GPU");
        int B = q.Length, qDim = aTeste * 128;
        if (B > MaxB) throw new Exception("troppi token in una passata");
        long n = (long)B * qDim;
        if (hq.LongLength < n) { hq = new float[n]; ho = new float[n]; }
        for (int b = 0; b < B; b++) Array.Copy(q[b], 0, hq, (long)b * qDim, qDim);
        Su(dQ, hq, n);
        ulong a0 = dQ, a1 = dK[l], a2 = dV[l], a3 = dS, a4 = dO;
        uint p0 = (uint)pos0, nt = (uint)aTeste, grp = (uint)(aTeste / (aKv / 128)), kv = (uint)aKv, cx = (uint)aCtx; float sc = scala;
        void** p = stackalloc void*[11];
        p[0] = &a0; p[1] = &a1; p[2] = &a2; p[3] = &a3; p[4] = &a4;
        p[5] = &p0; p[6] = &nt; p[7] = &grp; p[8] = &kv; p[9] = &cx; p[10] = &sc;
        Ok(cuLaunchKernel(fAtt, (uint)aTeste, (uint)B, 1, 256, 1, 1, 0, IntPtr.Zero, p, null), "avvio kernel attenzione");
        fixed (float* h = ho) Ok(cuMemcpyDtoH_v2(h, dO, (nuint)(n * 4)), "calcolo attenzione GPU");
        for (int b = 0; b < B; b++) Array.Copy(ho, (long)b * qDim, att[b], 0, qDim);
    }

    // ------------------------------------------------------------------ calcolo TUTTO sulla GPU (GgufChatQGPU)
    // Le attivazioni restano nella VRAM per tutto il token: dalla CPU arrivano solo i vettori delle parole (all'inizio)
    // e tornano solo i logit (alla fine). Niente attese tra un kernel e l'altro: il driver li esegue in ordine.
    public ulong tX, tXb, tK, tV, tAo, tG, tU, tL, tRope;   // residuo, normalizzato, k, v, uscite, ffn gate/up, logit; tabella rope
    public ulong TQ => dQ;                                 // q (uscita di Wq) = ingresso del kernel di attenzione
    public ulong TO => dO;                                 // uscita dell'attenzione = ingresso di Wo
    int tD, tVoc;

    /// Buffer delle attivazioni (MaxB token + 4 di margine: i kernel a 4 token leggono il gruppo intero)
    /// e tabella di rope: coseni e seni calcolati dalla CPU in double, come Rope() del motore (identici).
    public void PreparaTutto(int d, int ffn, int vocab, int ctxTok, double[] invFreq)
    {
        Ok(cuCtxSetCurrent(ctx), "contesto GPU");
        tD = d; tVoc = vocab; int r = MaxB + 4, half = invFreq.Length;
        tX = Alloca((long)r * d * 4); tXb = Alloca((long)r * d * 4); tAo = Alloca((long)r * d * 4);
        tK = Alloca((long)r * aKv * 4); tV = Alloca((long)r * aKv * 4);
        tG = Alloca((long)r * ffn * 4); tU = Alloca((long)r * ffn * 4); tL = Alloca((long)r * vocab * 4);
        var tab = new float[(long)ctxTok * half * 2];
        for (int p = 0; p < ctxTok; p++)
            for (int i = 0; i < half; i++)
            {
                double a = p * invFreq[i];
                tab[(long)p * half * 2 + i] = (float)Math.Cos(a); tab[(long)p * half * 2 + half + i] = (float)Math.Sin(a);
            }
        tRope = Alloca(tab.LongLength * 4); Su(tRope, tab, tab.LongLength);
    }

    public ulong CaricaVettore(float[] v) => Carica(v);

    /// I vettori delle parole (B token) nel residuo tX.
    public void ScriviX(float[][] x)
    {
        Ok(cuCtxSetCurrent(ctx), "contesto GPU");
        int B = x.Length, d = x[0].Length; long n = (long)B * d;
        if (hx.LongLength < n) hx = new float[n];
        for (int b = 0; b < B; b++) Array.Copy(x[b], 0, hx, (long)b * d, d);
        Su(tX, hx, n);
    }

    /// Riga b dei logit (tL) → dst. È l'unica attesa del token: aspetta che la GPU abbia finito tutto.
    public void LeggiLogit(int b, float[] dst)
    {
        fixed (float* h = dst) Ok(cuMemcpyDtoH_v2(h, tL + (ulong)b * (ulong)tVoc * 4, (nuint)(tVoc * 4L)), "calcolo GPU");
    }

    /// y = rmsnorm(x) * w per B righe da n valori (come RmsNorm della CPU).
    public void RmsNorm(ulong x, ulong w, ulong y, int B, int n, float eps)
    {
        uint nn = (uint)n; float e = eps;
        void** p = stackalloc void*[5]; p[0] = &x; p[1] = &w; p[2] = &y; p[3] = &nn; p[4] = &e;
        Ok(cuLaunchKernel(fNorm, (uint)B, 1, 1, 256, 1, 1, 0, IntPtr.Zero, p, null), "avvio kernel rmsnorm");
    }

    /// Per ogni testa da 128 di B token (passo = valori per token): rmsnorm con w, poi rope della posizione pos0+b.
    public void QkRope(ulong buf, ulong w, int B, int teste, int passo, int pos0, float eps)
    {
        ulong tab = tRope; uint p0 = (uint)pos0, ps = (uint)passo; float e = eps;
        void** p = stackalloc void*[6]; p[0] = &buf; p[1] = &w; p[2] = &tab; p[3] = &p0; p[4] = &ps; p[5] = &e;
        Ok(cuLaunchKernel(fQk, (uint)teste, (uint)B, 1, 128, 1, 1, 0, IntPtr.Zero, p, null), "avvio kernel qkrope");
    }

    /// K e V (tK, tV, float) dei B token → memoria della conversazione dello strato l in FP16, posizioni pos0...
    public void KvScrivi(int l, int pos0, int B)
    {
        if (pos0 + B > aCtx) throw new Exception("contesto pieno");
        ulong a0 = tK, a1 = tV, a2 = dK[l], a3 = dV[l]; uint n = (uint)(B * aKv), off = (uint)(pos0 * aKv);
        void** p = stackalloc void*[6]; p[0] = &a0; p[1] = &a1; p[2] = &a2; p[3] = &a3; p[4] = &n; p[5] = &off;
        Ok(cuLaunchKernel(fKv, (n + 255) / 256, 1, 1, 256, 1, 1, 0, IntPtr.Zero, p, null), "avvio kernel kvscrivi");
    }

    /// Attenzione dei B token: q in dQ (già normalizzato e ruotato) → dO. Come Attenzione() ma senza copie.
    public void AttenzioneGpu(int l, int pos0, int B, float scala)
    {
        if (B > MaxB) throw new Exception("troppi token in una passata");
        ulong a0 = dQ, a1 = dK[l], a2 = dV[l], a3 = dS, a4 = dO;
        uint p0 = (uint)pos0, nt = (uint)aTeste, grp = (uint)(aTeste / (aKv / 128)), kv = (uint)aKv, cx = (uint)aCtx; float sc = scala;
        void** p = stackalloc void*[11];
        p[0] = &a0; p[1] = &a1; p[2] = &a2; p[3] = &a3; p[4] = &a4;
        p[5] = &p0; p[6] = &nt; p[7] = &grp; p[8] = &kv; p[9] = &cx; p[10] = &sc;
        Ok(cuLaunchKernel(fAtt, (uint)aTeste, (uint)B, 1, 256, 1, 1, 0, IntPtr.Zero, p, null), "avvio kernel attenzione");
    }

    /// g = silu(g) * u sui primi n valori.
    public void Silu(ulong g, ulong u, long n)
    {
        uint nn = (uint)n;
        void** p = stackalloc void*[3]; p[0] = &g; p[1] = &u; p[2] = &nn;
        Ok(cuLaunchKernel(fSilu, (uint)((n + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, p, null), "avvio kernel silu");
    }

    /// x += y sui primi n valori.
    public void Somma(ulong x, ulong y, long n)
    {
        uint nn = (uint)n;
        void** p = stackalloc void*[3]; p[0] = &x; p[1] = &y; p[2] = &nn;
        Ok(cuLaunchKernel(fSomma, (uint)((n + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, p, null), "avvio kernel somma");
    }

    /// Y = W · X con X e Y già nella VRAM (B token, righe di X da g.Colonne valori, di Y da g.Righe): niente copie, niente attese.
    public void MatMulGpu(GpuMatrice g, ulong pX, ulong pY, int B) => Lancia(g, pX, pY, B);

    /// ys[b] = W · xs[b] sulla GPU. I token vanno a gruppi di 4 (il gruppo incompleto è riempito di zeri).
    public void MatMul(GpuMatrice g, float[][] xs, float[][] ys)
    {
        Ok(cuCtxSetCurrent(ctx), "contesto GPU");
        int B = xs.Length, G = (B + 3) / 4, righe = g.Righe, col = g.Colonne;
        long nx = (long)G * 4 * col, ny = (long)G * 4 * righe;
        if (nx > capX) { if (dX != 0) cuMemFree_v2(dX); dX = Alloca(nx * 4); capX = nx; }
        if (ny > capY) { if (dY != 0) cuMemFree_v2(dY); dY = Alloca(ny * 4); capY = ny; }
        if (hx.LongLength < nx) hx = new float[nx];
        if (hy.LongLength < ny) hy = new float[ny];
        for (int b = 0; b < G * 4; b++)
            if (b < B) Array.Copy(xs[b], 0, hx, (long)b * col, col);
            else Array.Clear(hx, b * col, col);
        Su(dX, hx, nx);

        Lancia(g, dX, dY, B);
        fixed (float* h = hy) Ok(cuMemcpyDtoH_v2(h, dY, (nuint)((long)B * righe * 4)), "calcolo GPU");
        for (int b = 0; b < B; b++) Array.Copy(hy, (long)b * righe, ys[b], 0, righe);
    }

    /// Lancia il kernel giusto per la matrice g: X (B token, gruppi di 4) in pX, risultato in pY.
    void Lancia(GpuMatrice g, ulong pX, ulong pY, int B)
    {
        int G = (B + 3) / 4, righe = g.Righe, col = g.Colonne;
        uint nr = (uint)righe, nc = (uint)col;
        if (g.Q != 0)
        {
            ulong pW = g.W; uint tipo = g.Q, bpr = g.Bpr;
            void** p = stackalloc void*[7];
            p[0] = &pW; p[1] = &pX; p[2] = &pY; p[3] = &nr; p[4] = &nc; p[5] = &tipo; p[6] = &bpr;
            Ok(cuLaunchKernel(B == 1 ? fQ1 : fQ, (uint)((righe + 7) / 8), (uint)G, 1, 256, 1, 1, 0, IntPtr.Zero, p, null), "avvio kernel quantizzato");
        }
        else if (!g.Z)
        {
            ulong pW = g.W;
            void** p = stackalloc void*[5];
            p[0] = &pW; p[1] = &pX; p[2] = &pY; p[3] = &nr; p[4] = &nc;
            Ok(cuLaunchKernel(B == 1 && fBf1 != IntPtr.Zero ? fBf1 : fBf, (uint)((righe + 7) / 8), (uint)G, 1, 256, 1, 1, 0, IntPtr.Zero, p, null), "avvio kernel BF16");
        }
        else if (g.V)
        {
            ulong a0 = g.Tab, a1 = g.T12, a2 = g.Ew, a3 = g.RowW, a4 = g.Sm;
            void** p = stackalloc void*[9];
            p[0] = &a0; p[1] = &a1; p[2] = &a2; p[3] = &a3; p[4] = &a4;
            p[5] = &pX; p[6] = &pY; p[7] = &nr; p[8] = &nc;
            uint gx = (uint)Math.Min((righe + 7) / 8, nSM * 16);
            Ok(cuLaunchKernel(B == 1 && fZw1 != IntPtr.Zero ? fZw1 : fZw, gx, (uint)G, 1, 256, 1, 1, 0, IntPtr.Zero, p, null), "avvio kernel compresso veloce");
        }
        else
        {
            ulong a0 = g.Tab, a1 = g.Ex, a2 = g.Sm, a3 = g.Start, a4 = g.Split, a5 = g.After;
            void** p = stackalloc void*[10];
            p[0] = &a0; p[1] = &a1; p[2] = &a2; p[3] = &a3; p[4] = &a4; p[5] = &a5;
            p[6] = &pX; p[7] = &pY; p[8] = &nr; p[9] = &nc;
            Ok(cuLaunchKernel(fZ, (uint)((righe + 127) / 128), (uint)G, 1, 128, 1, 1, 0, IntPtr.Zero, p, null), "avvio kernel compresso");
        }
    }
}

// =====================================================================================================
/// I due kernel in PTX.
///  mv_bf16: un warp (32 thread) per riga; ogni thread legge 2 pesi BF16 alla volta; somma finale con shfl.
///  mv_z:    un thread per riga; decodifica gli esponenti Huffman della SUA riga (tabella 65536 voci)
///           e moltiplica subito, senza mai scrivere i pesi decompressi.
///  Tutti e due calcolano 4 token per volta (blockIdx.y = gruppo di 4 token).
static class Ptx
{
    public static string Testo()
    {
        var s = new StringBuilder();
        s.Append(@"
.version 6.4
.target sm_61
.address_size 64

.shared .align 4 .b8 tabSh[8192];
.shared .align 16 .b8 attSh[4160];
.shared .align 4 .b8 nrmSh[64];
.shared .align 4 .b8 qkSh[544];

.visible .entry mv_bf16(
	.param .u64 pW,
	.param .u64 pX,
	.param .u64 pY,
	.param .u32 pRighe,
	.param .u32 pCol
)
{
	.reg .pred %p<4>;
	.reg .b32 %r<32>;
	.reg .b64 %rd<16>;
	.reg .f32 %f<16>;

	ld.param.u64 %rd1, [pW];
	ld.param.u64 %rd2, [pX];
	ld.param.u64 %rd3, [pY];
	ld.param.u32 %r1, [pRighe];
	ld.param.u32 %r2, [pCol];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	mov.u32 %r3, %tid.x;
	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %ctaid.y;
	shr.u32 %r6, %r3, 5;
	and.b32 %r7, %r3, 31;
	shl.b32 %r8, %r4, 3;
	add.u32 %r8, %r8, %r6;
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra BF_FINE;
	shr.u32 %r9, %r2, 1;
	mul.wide.u32 %rd4, %r8, %r2;
	shl.b64 %rd4, %rd4, 1;
	add.s64 %rd4, %rd1, %rd4;
	mul.wide.u32 %rd5, %r5, %r2;
	shl.b64 %rd5, %rd5, 4;
	add.s64 %rd5, %rd2, %rd5;
	mul.wide.u32 %rd6, %r2, 4;
	mov.f32 %f1, 0f00000000;
	mov.f32 %f2, 0f00000000;
	mov.f32 %f3, 0f00000000;
	mov.f32 %f4, 0f00000000;
	mov.u32 %r10, %r7;
BF_CICLO:
	setp.ge.u32 %p2, %r10, %r9;
	@%p2 bra BF_SOMMA;
	mul.wide.u32 %rd7, %r10, 4;
	add.s64 %rd7, %rd4, %rd7;
	ld.global.nc.u32 %r11, [%rd7];
	shl.b32 %r12, %r11, 16;
	and.b32 %r13, %r11, -65536;
	mov.b32 %f5, %r12;
	mov.b32 %f6, %r13;
	mul.wide.u32 %rd8, %r10, 8;
	add.s64 %rd8, %rd5, %rd8;
");
        for (int b = 0; b < 4; b++)
        {
            if (b > 0) s.Append("\tadd.s64 %rd8, %rd8, %rd6;\n");
            s.Append("\tld.global.nc.v2.f32 {%f7, %f8}, [%rd8];\n");
            s.Append($"\tfma.rn.f32 %f{b + 1}, %f5, %f7, %f{b + 1};\n");
            s.Append($"\tfma.rn.f32 %f{b + 1}, %f6, %f8, %f{b + 1};\n");
        }
        s.Append(@"	add.u32 %r10, %r10, 32;
	bra BF_CICLO;
BF_SOMMA:
");
        for (int b = 1; b <= 4; b++)
            foreach (int o in new[] { 16, 8, 4, 2, 1 })
                s.Append($"\tmov.b32 %r20, %f{b};\n\tshfl.sync.bfly.b32 %r21, %r20, {o}, 31, -1;\n\tmov.b32 %f9, %r21;\n\tadd.f32 %f{b}, %f{b}, %f9;\n");
        s.Append(@"	setp.ne.u32 %p3, %r7, 0;
	@%p3 bra BF_FINE;
	shl.b32 %r22, %r5, 2;
	mad.lo.u32 %r23, %r22, %r1, %r8;
	mul.wide.u32 %rd9, %r23, 4;
	add.s64 %rd9, %rd3, %rd9;
	mul.wide.u32 %rd10, %r1, 4;
	st.global.f32 [%rd9], %f1;
	add.s64 %rd9, %rd9, %rd10;
	st.global.f32 [%rd9], %f2;
	add.s64 %rd9, %rd9, %rd10;
	st.global.f32 [%rd9], %f3;
	add.s64 %rd9, %rd9, %rd10;
	st.global.f32 [%rd9], %f4;
BF_FINE:
	ret;
}

.visible .entry mv_z(
	.param .u64 zTab,
	.param .u64 zEx,
	.param .u64 zSm,
	.param .u64 zStart,
	.param .u64 zSplit,
	.param .u64 zAfter,
	.param .u64 zX,
	.param .u64 zY,
	.param .u32 zRighe,
	.param .u32 zCol
)
{
	.reg .pred %p<8>;
	.reg .b16 %h<4>;
	.reg .b32 %r<64>;
	.reg .b64 %rd<40>;
	.reg .f32 %f<40>;

	ld.param.u64 %rd1, [zTab];
	ld.param.u64 %rd2, [zEx];
	ld.param.u64 %rd3, [zSm];
	ld.param.u64 %rd4, [zStart];
	ld.param.u64 %rd5, [zSplit];
	ld.param.u64 %rd6, [zAfter];
	ld.param.u64 %rd7, [zX];
	ld.param.u64 %rd8, [zY];
	ld.param.u32 %r1, [zRighe];
	ld.param.u32 %r2, [zCol];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	cvta.to.global.u64 %rd4, %rd4;
	cvta.to.global.u64 %rd5, %rd5;
	cvta.to.global.u64 %rd6, %rd6;
	cvta.to.global.u64 %rd7, %rd7;
	cvta.to.global.u64 %rd8, %rd8;
	mov.u32 %r3, %tid.x;
	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %ctaid.y;
	mov.u32 %r6, %ntid.x;
	mad.lo.u32 %r7, %r4, %r6, %r3;
	setp.ge.u32 %p1, %r7, %r1;
	@%p1 bra Z_FINE;
	mul.wide.u32 %rd9, %r7, 8;
	add.s64 %rd10, %rd4, %rd9;
	ld.global.nc.u64 %rd11, [%rd10];
	add.s64 %rd10, %rd6, %rd9;
	ld.global.nc.u64 %rd12, [%rd10];
	mul.wide.u32 %rd9, %r7, 4;
	add.s64 %rd10, %rd5, %rd9;
	ld.global.nc.u32 %r8, [%rd10];
	mul.wide.u32 %rd13, %r7, %r2;
	add.s64 %rd13, %rd3, %rd13;
	mul.wide.u32 %rd14, %r5, %r2;
	shl.b64 %rd14, %rd14, 4;
	add.s64 %rd14, %rd7, %rd14;
	mul.wide.u32 %rd15, %r2, 4;
	mov.f32 %f1, 0f00000000;
	mov.f32 %f2, 0f00000000;
	mov.f32 %f3, 0f00000000;
	mov.f32 %f4, 0f00000000;
	mov.u32 %r9, 0;
Z_CICLO:
	setp.ge.u32 %p2, %r9, %r2;
	@%p2 bra Z_SCRIVI;
	setp.eq.u32 %p3, %r9, %r8;
	selp.b64 %rd11, %rd12, %rd11, %p3;
	cvt.u64.u32 %rd16, %r9;
	add.s64 %rd17, %rd13, %rd16;
	ld.global.nc.u32 %r10, [%rd17];
	shl.b64 %rd18, %rd16, 2;
	add.s64 %rd19, %rd14, %rd18;
	ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd19];
	add.s64 %rd19, %rd19, %rd15;
	ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd19];
	add.s64 %rd19, %rd19, %rd15;
	ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd19];
	add.s64 %rd19, %rd19, %rd15;
	ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd19];
");
        for (int j = 0; j < 4; j++)
        {
            s.Append($@"	shr.u64 %rd20, %rd11, 5;
	shl.b64 %rd20, %rd20, 2;
	add.s64 %rd20, %rd2, %rd20;
	ld.global.nc.u32 %r11, [%rd20];
	ld.global.nc.u32 %r12, [%rd20+4];
	prmt.b32 %r13, %r11, 0, 0x0123;
	prmt.b32 %r14, %r12, 0, 0x0123;
	cvt.u32.u64 %r15, %rd11;
	and.b32 %r15, %r15, 31;
	shf.l.clamp.b32 %r16, %r14, %r13, %r15;
	shr.u32 %r17, %r16, 16;
	mul.wide.u32 %rd21, %r17, 2;
	add.s64 %rd21, %rd1, %rd21;
	ld.global.nc.u16 %h1, [%rd21];
	cvt.u32.u16 %r18, %h1;
	and.b32 %r19, %r18, 255;
	shr.u32 %r20, %r18, 8;
	cvt.u64.u32 %rd22, %r19;
	add.s64 %rd11, %rd11, %rd22;
	bfe.u32 %r21, %r10, {8 * j}, 8;
	and.b32 %r22, %r21, 128;
	shl.b32 %r22, %r22, 24;
	shl.b32 %r23, %r20, 23;
	and.b32 %r24, %r21, 127;
	shl.b32 %r24, %r24, 16;
	or.b32 %r22, %r22, %r23;
	or.b32 %r22, %r22, %r24;
	mov.b32 %f5, %r22;
	fma.rn.f32 %f1, %f5, %f{10 + j}, %f1;
	fma.rn.f32 %f2, %f5, %f{14 + j}, %f2;
	fma.rn.f32 %f3, %f5, %f{18 + j}, %f3;
	fma.rn.f32 %f4, %f5, %f{22 + j}, %f4;
");
        }
        s.Append(@"	add.u32 %r9, %r9, 4;
	bra Z_CICLO;
Z_SCRIVI:
	shl.b32 %r30, %r5, 2;
	mad.lo.u32 %r31, %r30, %r1, %r7;
	mul.wide.u32 %rd23, %r31, 4;
	add.s64 %rd24, %rd8, %rd23;
	mul.wide.u32 %rd25, %r1, 4;
	st.global.f32 [%rd24], %f1;
	add.s64 %rd24, %rd24, %rd25;
	st.global.f32 [%rd24], %f2;
	add.s64 %rd24, %rd24, %rd25;
	st.global.f32 [%rd24], %f3;
	add.s64 %rd24, %rd24, %rd25;
	st.global.f32 [%rd24], %f4;
Z_FINE:
	ret;
}

.visible .entry mv_zw(
	.param .u64 wTab,
	.param .u64 wT12,
	.param .u64 wEw,
	.param .u64 wRowW,
	.param .u64 wSm,
	.param .u64 wX,
	.param .u64 wY,
	.param .u32 wRighe,
	.param .u32 wCol
)
{
	.reg .pred %p<16>;
	.reg .b16 %h<4>;
	.reg .b32 %r<80>;
	.reg .b64 %rd<48>;
	.reg .f32 %f<40>;

	ld.param.u64 %rd1, [wTab];
	ld.param.u64 %rd2, [wT12];
	ld.param.u64 %rd3, [wEw];
	ld.param.u64 %rd4, [wRowW];
	ld.param.u64 %rd5, [wSm];
	ld.param.u64 %rd6, [wX];
	ld.param.u64 %rd7, [wY];
	ld.param.u32 %r1, [wRighe];
	ld.param.u32 %r2, [wCol];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	cvta.to.global.u64 %rd4, %rd4;
	cvta.to.global.u64 %rd5, %rd5;
	cvta.to.global.u64 %rd6, %rd6;
	cvta.to.global.u64 %rd7, %rd7;
	mov.u32 %r3, %tid.x;
	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %ctaid.y;
	mov.u32 %r6, %ntid.x;
	mov.u32 %r7, %nctaid.x;
	mov.u32 %r8, tabSh;
	mov.u32 %r9, %r3;
W_TAB:
	setp.ge.u32 %p1, %r9, 4096;
	@%p1 bra W_TAB_FINE;
	mul.wide.u32 %rd8, %r9, 2;
	add.s64 %rd8, %rd2, %rd8;
	ld.global.nc.u16 %h1, [%rd8];
	shl.b32 %r10, %r9, 1;
	add.u32 %r10, %r8, %r10;
	st.shared.u16 [%r10], %h1;
	add.u32 %r9, %r9, %r6;
	bra W_TAB;
W_TAB_FINE:
	bar.sync 0;
	shr.u32 %r11, %r3, 5;
	and.b32 %r12, %r3, 31;
	shr.u32 %r13, %r6, 5;
	mad.lo.u32 %r14, %r4, %r13, %r11;
	mul.lo.u32 %r15, %r7, %r13;
	shr.u32 %r16, %r2, 2;
	mul.wide.u32 %rd9, %r5, %r2;
	shl.b64 %rd9, %rd9, 4;
	add.s64 %rd9, %rd6, %rd9;
	mul.wide.u32 %rd10, %r2, 4;
	mov.u32 %r60, 32;
W_RIGA:
	setp.ge.u32 %p2, %r14, %r1;
	@%p2 bra W_FINE;
	mul.wide.u32 %rd11, %r14, 4;
	add.s64 %rd11, %rd4, %rd11;
	ld.global.nc.u32 %r17, [%rd11];
	add.u32 %r17, %r17, %r12;
	mul.wide.u32 %rd12, %r17, 4;
	add.s64 %rd12, %rd3, %rd12;
	mul.wide.u32 %rd13, %r14, %r2;
	add.s64 %rd13, %rd5, %rd13;
	mov.u64 %rd14, 0;
	mov.u32 %r18, 0;
	mov.f32 %f1, 0f00000000;
	mov.f32 %f2, 0f00000000;
	mov.f32 %f3, 0f00000000;
	mov.f32 %f4, 0f00000000;
	mov.u32 %r19, %r12;
W_PAROLA:
	setp.ge.u32 %p3, %r19, %r16;
	@%p3 bra W_SOMMA;
	mul.wide.u32 %rd15, %r19, 4;
	add.s64 %rd16, %rd13, %rd15;
	ld.global.nc.u32 %r20, [%rd16];
	mul.wide.u32 %rd17, %r19, 16;
	add.s64 %rd18, %rd9, %rd17;
	ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd18];
	add.s64 %rd18, %rd18, %rd10;
	ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd18];
	add.s64 %rd18, %rd18, %rd10;
	ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd18];
	add.s64 %rd18, %rd18, %rd10;
	ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd18];
	setp.lt.u32 %p4, %r18, 16;
	@!%p4 bra W_P0;
	ld.global.nc.u32 %r21, [%rd12];
	add.s64 %rd12, %rd12, 128;
	cvt.u64.u32 %rd19, %r21;
	sub.u32 %r22, %r60, %r18;
	shl.b64 %rd19, %rd19, %r22;
	or.b64 %rd14, %rd14, %rd19;
	add.u32 %r18, %r18, 32;
W_P0:
	shr.b64 %rd20, %rd14, 52;
	cvt.u32.u64 %r23, %rd20;
	shl.b32 %r23, %r23, 1;
	add.u32 %r23, %r8, %r23;
	ld.shared.u16 %h2, [%r23];
	cvt.u32.u16 %r24, %h2;
	setp.ne.u32 %p5, %r24, 0;
	@%p5 bra W_Q0;
	shr.b64 %rd21, %rd14, 48;
	shl.b64 %rd21, %rd21, 1;
	add.s64 %rd21, %rd1, %rd21;
	ld.global.nc.u16 %h3, [%rd21];
	cvt.u32.u16 %r24, %h3;
W_Q0:
	and.b32 %r25, %r24, 255;
	shr.u32 %r26, %r24, 8;
	shl.b64 %rd14, %rd14, %r25;
	sub.u32 %r18, %r18, %r25;
	bfe.u32 %r27, %r20, 0, 8;
	and.b32 %r28, %r27, 128;
	shl.b32 %r28, %r28, 24;
	shl.b32 %r29, %r26, 23;
	and.b32 %r30, %r27, 127;
	shl.b32 %r30, %r30, 16;
	or.b32 %r28, %r28, %r29;
	or.b32 %r28, %r28, %r30;
	mov.b32 %f5, %r28;
	fma.rn.f32 %f1, %f5, %f10, %f1;
	fma.rn.f32 %f2, %f5, %f14, %f2;
	fma.rn.f32 %f3, %f5, %f18, %f3;
	fma.rn.f32 %f4, %f5, %f22, %f4;
	setp.lt.u32 %p4, %r18, 16;
	@!%p4 bra W_P1;
	ld.global.nc.u32 %r21, [%rd12];
	add.s64 %rd12, %rd12, 128;
	cvt.u64.u32 %rd19, %r21;
	sub.u32 %r22, %r60, %r18;
	shl.b64 %rd19, %rd19, %r22;
	or.b64 %rd14, %rd14, %rd19;
	add.u32 %r18, %r18, 32;
W_P1:
	shr.b64 %rd20, %rd14, 52;
	cvt.u32.u64 %r23, %rd20;
	shl.b32 %r23, %r23, 1;
	add.u32 %r23, %r8, %r23;
	ld.shared.u16 %h2, [%r23];
	cvt.u32.u16 %r24, %h2;
	setp.ne.u32 %p5, %r24, 0;
	@%p5 bra W_Q1;
	shr.b64 %rd21, %rd14, 48;
	shl.b64 %rd21, %rd21, 1;
	add.s64 %rd21, %rd1, %rd21;
	ld.global.nc.u16 %h3, [%rd21];
	cvt.u32.u16 %r24, %h3;
W_Q1:
	and.b32 %r25, %r24, 255;
	shr.u32 %r26, %r24, 8;
	shl.b64 %rd14, %rd14, %r25;
	sub.u32 %r18, %r18, %r25;
	bfe.u32 %r27, %r20, 8, 8;
	and.b32 %r28, %r27, 128;
	shl.b32 %r28, %r28, 24;
	shl.b32 %r29, %r26, 23;
	and.b32 %r30, %r27, 127;
	shl.b32 %r30, %r30, 16;
	or.b32 %r28, %r28, %r29;
	or.b32 %r28, %r28, %r30;
	mov.b32 %f5, %r28;
	fma.rn.f32 %f1, %f5, %f11, %f1;
	fma.rn.f32 %f2, %f5, %f15, %f2;
	fma.rn.f32 %f3, %f5, %f19, %f3;
	fma.rn.f32 %f4, %f5, %f23, %f4;
	setp.lt.u32 %p4, %r18, 16;
	@!%p4 bra W_P2;
	ld.global.nc.u32 %r21, [%rd12];
	add.s64 %rd12, %rd12, 128;
	cvt.u64.u32 %rd19, %r21;
	sub.u32 %r22, %r60, %r18;
	shl.b64 %rd19, %rd19, %r22;
	or.b64 %rd14, %rd14, %rd19;
	add.u32 %r18, %r18, 32;
W_P2:
	shr.b64 %rd20, %rd14, 52;
	cvt.u32.u64 %r23, %rd20;
	shl.b32 %r23, %r23, 1;
	add.u32 %r23, %r8, %r23;
	ld.shared.u16 %h2, [%r23];
	cvt.u32.u16 %r24, %h2;
	setp.ne.u32 %p5, %r24, 0;
	@%p5 bra W_Q2;
	shr.b64 %rd21, %rd14, 48;
	shl.b64 %rd21, %rd21, 1;
	add.s64 %rd21, %rd1, %rd21;
	ld.global.nc.u16 %h3, [%rd21];
	cvt.u32.u16 %r24, %h3;
W_Q2:
	and.b32 %r25, %r24, 255;
	shr.u32 %r26, %r24, 8;
	shl.b64 %rd14, %rd14, %r25;
	sub.u32 %r18, %r18, %r25;
	bfe.u32 %r27, %r20, 16, 8;
	and.b32 %r28, %r27, 128;
	shl.b32 %r28, %r28, 24;
	shl.b32 %r29, %r26, 23;
	and.b32 %r30, %r27, 127;
	shl.b32 %r30, %r30, 16;
	or.b32 %r28, %r28, %r29;
	or.b32 %r28, %r28, %r30;
	mov.b32 %f5, %r28;
	fma.rn.f32 %f1, %f5, %f12, %f1;
	fma.rn.f32 %f2, %f5, %f16, %f2;
	fma.rn.f32 %f3, %f5, %f20, %f3;
	fma.rn.f32 %f4, %f5, %f24, %f4;
	setp.lt.u32 %p4, %r18, 16;
	@!%p4 bra W_P3;
	ld.global.nc.u32 %r21, [%rd12];
	add.s64 %rd12, %rd12, 128;
	cvt.u64.u32 %rd19, %r21;
	sub.u32 %r22, %r60, %r18;
	shl.b64 %rd19, %rd19, %r22;
	or.b64 %rd14, %rd14, %rd19;
	add.u32 %r18, %r18, 32;
W_P3:
	shr.b64 %rd20, %rd14, 52;
	cvt.u32.u64 %r23, %rd20;
	shl.b32 %r23, %r23, 1;
	add.u32 %r23, %r8, %r23;
	ld.shared.u16 %h2, [%r23];
	cvt.u32.u16 %r24, %h2;
	setp.ne.u32 %p5, %r24, 0;
	@%p5 bra W_Q3;
	shr.b64 %rd21, %rd14, 48;
	shl.b64 %rd21, %rd21, 1;
	add.s64 %rd21, %rd1, %rd21;
	ld.global.nc.u16 %h3, [%rd21];
	cvt.u32.u16 %r24, %h3;
W_Q3:
	and.b32 %r25, %r24, 255;
	shr.u32 %r26, %r24, 8;
	shl.b64 %rd14, %rd14, %r25;
	sub.u32 %r18, %r18, %r25;
	bfe.u32 %r27, %r20, 24, 8;
	and.b32 %r28, %r27, 128;
	shl.b32 %r28, %r28, 24;
	shl.b32 %r29, %r26, 23;
	and.b32 %r30, %r27, 127;
	shl.b32 %r30, %r30, 16;
	or.b32 %r28, %r28, %r29;
	or.b32 %r28, %r28, %r30;
	mov.b32 %f5, %r28;
	fma.rn.f32 %f1, %f5, %f13, %f1;
	fma.rn.f32 %f2, %f5, %f17, %f2;
	fma.rn.f32 %f3, %f5, %f21, %f3;
	fma.rn.f32 %f4, %f5, %f25, %f4;
	add.u32 %r19, %r19, 32;
	bra W_PAROLA;
W_SOMMA:
	mov.b32 %r40, %f1;
	shfl.sync.bfly.b32 %r41, %r40, 16, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f1, %f1, %f9;
	mov.b32 %r40, %f1;
	shfl.sync.bfly.b32 %r41, %r40, 8, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f1, %f1, %f9;
	mov.b32 %r40, %f1;
	shfl.sync.bfly.b32 %r41, %r40, 4, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f1, %f1, %f9;
	mov.b32 %r40, %f1;
	shfl.sync.bfly.b32 %r41, %r40, 2, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f1, %f1, %f9;
	mov.b32 %r40, %f1;
	shfl.sync.bfly.b32 %r41, %r40, 1, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f1, %f1, %f9;
	mov.b32 %r40, %f2;
	shfl.sync.bfly.b32 %r41, %r40, 16, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f2, %f2, %f9;
	mov.b32 %r40, %f2;
	shfl.sync.bfly.b32 %r41, %r40, 8, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f2, %f2, %f9;
	mov.b32 %r40, %f2;
	shfl.sync.bfly.b32 %r41, %r40, 4, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f2, %f2, %f9;
	mov.b32 %r40, %f2;
	shfl.sync.bfly.b32 %r41, %r40, 2, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f2, %f2, %f9;
	mov.b32 %r40, %f2;
	shfl.sync.bfly.b32 %r41, %r40, 1, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f2, %f2, %f9;
	mov.b32 %r40, %f3;
	shfl.sync.bfly.b32 %r41, %r40, 16, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f3, %f3, %f9;
	mov.b32 %r40, %f3;
	shfl.sync.bfly.b32 %r41, %r40, 8, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f3, %f3, %f9;
	mov.b32 %r40, %f3;
	shfl.sync.bfly.b32 %r41, %r40, 4, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f3, %f3, %f9;
	mov.b32 %r40, %f3;
	shfl.sync.bfly.b32 %r41, %r40, 2, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f3, %f3, %f9;
	mov.b32 %r40, %f3;
	shfl.sync.bfly.b32 %r41, %r40, 1, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f3, %f3, %f9;
	mov.b32 %r40, %f4;
	shfl.sync.bfly.b32 %r41, %r40, 16, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f4, %f4, %f9;
	mov.b32 %r40, %f4;
	shfl.sync.bfly.b32 %r41, %r40, 8, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f4, %f4, %f9;
	mov.b32 %r40, %f4;
	shfl.sync.bfly.b32 %r41, %r40, 4, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f4, %f4, %f9;
	mov.b32 %r40, %f4;
	shfl.sync.bfly.b32 %r41, %r40, 2, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f4, %f4, %f9;
	mov.b32 %r40, %f4;
	shfl.sync.bfly.b32 %r41, %r40, 1, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f4, %f4, %f9;
	setp.ne.u32 %p6, %r12, 0;
	@%p6 bra W_AVANTI;
	shl.b32 %r42, %r5, 2;
	mad.lo.u32 %r43, %r42, %r1, %r14;
	mul.wide.u32 %rd22, %r43, 4;
	add.s64 %rd22, %rd7, %rd22;
	mul.wide.u32 %rd23, %r1, 4;
	st.global.f32 [%rd22], %f1;
	add.s64 %rd22, %rd22, %rd23;
	st.global.f32 [%rd22], %f2;
	add.s64 %rd22, %rd22, %rd23;
	st.global.f32 [%rd22], %f3;
	add.s64 %rd22, %rd22, %rd23;
	st.global.f32 [%rd22], %f4;
W_AVANTI:
	add.u32 %r14, %r14, %r15;
	bra W_RIGA;
W_FINE:
	ret;
}

.visible .entry att(
	.param .u64 aQ,
	.param .u64 aK,
	.param .u64 aV,
	.param .u64 aS,
	.param .u64 aO,
	.param .u32 aPos0,
	.param .u32 aTeste,
	.param .u32 aGrp,
	.param .u32 aKvDim,
	.param .u32 aCtx,
	.param .f32 aScala
)
{
	.reg .pred %p<16>;
	.reg .b16 %h<12>;
	.reg .b32 %r<80>;
	.reg .b64 %rd<32>;
	.reg .f32 %f<64>;

	ld.param.u64 %rd1, [aQ];
	ld.param.u64 %rd2, [aK];
	ld.param.u64 %rd3, [aV];
	ld.param.u64 %rd4, [aS];
	ld.param.u64 %rd5, [aO];
	ld.param.u32 %r1, [aPos0];
	ld.param.u32 %r2, [aTeste];
	ld.param.u32 %r3, [aGrp];
	ld.param.u32 %r4, [aKvDim];
	ld.param.u32 %r5, [aCtx];
	ld.param.f32 %f1, [aScala];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	cvta.to.global.u64 %rd4, %rd4;
	cvta.to.global.u64 %rd5, %rd5;
	mov.u32 %r6, %tid.x;
	mov.u32 %r7, %ctaid.x;
	mov.u32 %r8, %ctaid.y;
	shr.u32 %r9, %r6, 5;
	and.b32 %r10, %r6, 31;
	add.u32 %r11, %r1, %r8;
	add.u32 %r12, %r11, 1;
	div.u32 %r13, %r7, %r3;
	mov.u32 %r14, attSh;
	shl.b32 %r15, %r2, 7;
	mul.lo.u32 %r16, %r8, %r15;
	shl.b32 %r17, %r7, 7;
	add.u32 %r16, %r16, %r17;
	shl.b32 %r18, %r10, 2;
	add.u32 %r19, %r16, %r18;
	mul.wide.u32 %rd6, %r19, 4;
	add.s64 %rd6, %rd1, %rd6;
	ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd6];
	mul.f32 %f2, %f2, %f1;
	mul.f32 %f3, %f3, %f1;
	mul.f32 %f4, %f4, %f1;
	mul.f32 %f5, %f5, %f1;
	shl.b32 %r20, %r13, 7;
	add.u32 %r20, %r20, %r18;
	mad.lo.u32 %r21, %r8, %r2, %r7;
	mul.wide.u32 %rd7, %r21, %r5;
	shl.b64 %rd7, %rd7, 2;
	add.s64 %rd7, %rd4, %rd7;
	mov.f32 %f6, 0fFF800000;
	mov.u32 %r22, %r9;
A_P1:
	setp.ge.u32 %p1, %r22, %r12;
	@%p1 bra A_P1F;
	mad.lo.u32 %r23, %r22, %r4, %r20;
	mul.wide.u32 %rd8, %r23, 2;
	add.s64 %rd8, %rd2, %rd8;
	ld.global.nc.v4.u16 {%h1, %h2, %h3, %h4}, [%rd8];
	cvt.f32.f16 %f7, %h1;
	cvt.f32.f16 %f8, %h2;
	cvt.f32.f16 %f9, %h3;
	cvt.f32.f16 %f10, %h4;
	mul.f32 %f11, %f2, %f7;
	fma.rn.f32 %f11, %f3, %f8, %f11;
	fma.rn.f32 %f11, %f4, %f9, %f11;
	fma.rn.f32 %f11, %f5, %f10, %f11;
	mov.b32 %r40, %f11;
	shfl.sync.bfly.b32 %r41, %r40, 16, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f11, %f11, %f19;
	mov.b32 %r40, %f11;
	shfl.sync.bfly.b32 %r41, %r40, 8, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f11, %f11, %f19;
	mov.b32 %r40, %f11;
	shfl.sync.bfly.b32 %r41, %r40, 4, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f11, %f11, %f19;
	mov.b32 %r40, %f11;
	shfl.sync.bfly.b32 %r41, %r40, 2, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f11, %f11, %f19;
	mov.b32 %r40, %f11;
	shfl.sync.bfly.b32 %r41, %r40, 1, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f11, %f11, %f19;
	max.f32 %f6, %f6, %f11;
	setp.ne.u32 %p2, %r10, 0;
	@%p2 bra A_P1N;
	mul.wide.u32 %rd9, %r22, 4;
	add.s64 %rd9, %rd7, %rd9;
	st.global.f32 [%rd9], %f11;
A_P1N:
	add.u32 %r22, %r22, 8;
	bra A_P1;
A_P1F:
	setp.ne.u32 %p3, %r10, 0;
	@%p3 bra A_M1;
	shl.b32 %r24, %r9, 2;
	add.u32 %r24, %r24, %r14;
	st.shared.f32 [%r24+4096], %f6;
A_M1:
	bar.sync 0;
	ld.shared.f32 %f12, [%r14+4096];
	ld.shared.f32 %f13, [%r14+4100];
	max.f32 %f12, %f12, %f13;
	ld.shared.f32 %f13, [%r14+4104];
	max.f32 %f12, %f12, %f13;
	ld.shared.f32 %f13, [%r14+4108];
	max.f32 %f12, %f12, %f13;
	ld.shared.f32 %f13, [%r14+4112];
	max.f32 %f12, %f12, %f13;
	ld.shared.f32 %f13, [%r14+4116];
	max.f32 %f12, %f12, %f13;
	ld.shared.f32 %f13, [%r14+4120];
	max.f32 %f12, %f12, %f13;
	ld.shared.f32 %f13, [%r14+4124];
	max.f32 %f12, %f12, %f13;
	mov.f32 %f20, 0f00000000;
	mov.u32 %r26, %r6;
A_P2:
	setp.ge.u32 %p4, %r26, %r12;
	@%p4 bra A_P2F;
	mul.wide.u32 %rd10, %r26, 4;
	add.s64 %rd10, %rd7, %rd10;
	ld.global.f32 %f21, [%rd10];
	sub.f32 %f21, %f21, %f12;
	mul.f32 %f21, %f21, 0f3FB8AA3B;
	ex2.approx.f32 %f21, %f21;
	st.global.f32 [%rd10], %f21;
	add.f32 %f20, %f20, %f21;
	add.u32 %r26, %r26, 256;
	bra A_P2;
A_P2F:
	mov.b32 %r40, %f20;
	shfl.sync.bfly.b32 %r41, %r40, 16, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f20, %f20, %f19;
	mov.b32 %r40, %f20;
	shfl.sync.bfly.b32 %r41, %r40, 8, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f20, %f20, %f19;
	mov.b32 %r40, %f20;
	shfl.sync.bfly.b32 %r41, %r40, 4, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f20, %f20, %f19;
	mov.b32 %r40, %f20;
	shfl.sync.bfly.b32 %r41, %r40, 2, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f20, %f20, %f19;
	mov.b32 %r40, %f20;
	shfl.sync.bfly.b32 %r41, %r40, 1, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f20, %f20, %f19;
	setp.ne.u32 %p5, %r10, 0;
	@%p5 bra A_M2;
	shl.b32 %r27, %r9, 2;
	add.u32 %r27, %r27, %r14;
	st.shared.f32 [%r27+4128], %f20;
A_M2:
	bar.sync 0;
	ld.shared.f32 %f22, [%r14+4128];
	ld.shared.f32 %f13, [%r14+4132];
	add.f32 %f22, %f22, %f13;
	ld.shared.f32 %f13, [%r14+4136];
	add.f32 %f22, %f22, %f13;
	ld.shared.f32 %f13, [%r14+4140];
	add.f32 %f22, %f22, %f13;
	ld.shared.f32 %f13, [%r14+4144];
	add.f32 %f22, %f22, %f13;
	ld.shared.f32 %f13, [%r14+4148];
	add.f32 %f22, %f22, %f13;
	ld.shared.f32 %f13, [%r14+4152];
	add.f32 %f22, %f22, %f13;
	ld.shared.f32 %f13, [%r14+4156];
	add.f32 %f22, %f22, %f13;
	rcp.rn.f32 %f23, %f22;
	mov.f32 %f30, 0f00000000;
	mov.f32 %f31, 0f00000000;
	mov.f32 %f32, 0f00000000;
	mov.f32 %f33, 0f00000000;
	mov.u32 %r28, %r9;
A_P3:
	setp.ge.u32 %p6, %r28, %r12;
	@%p6 bra A_P3F;
	mul.wide.u32 %rd11, %r28, 4;
	add.s64 %rd11, %rd7, %rd11;
	ld.global.f32 %f24, [%rd11];
	mad.lo.u32 %r29, %r28, %r4, %r20;
	mul.wide.u32 %rd12, %r29, 2;
	add.s64 %rd12, %rd3, %rd12;
	ld.global.nc.v4.u16 {%h5, %h6, %h7, %h8}, [%rd12];
	cvt.f32.f16 %f25, %h5;
	cvt.f32.f16 %f26, %h6;
	cvt.f32.f16 %f27, %h7;
	cvt.f32.f16 %f28, %h8;
	fma.rn.f32 %f30, %f24, %f25, %f30;
	fma.rn.f32 %f31, %f24, %f26, %f31;
	fma.rn.f32 %f32, %f24, %f27, %f32;
	fma.rn.f32 %f33, %f24, %f28, %f33;
	add.u32 %r28, %r28, 8;
	bra A_P3;
A_P3F:
	shl.b32 %r30, %r9, 7;
	add.u32 %r30, %r30, %r18;
	shl.b32 %r30, %r30, 2;
	add.u32 %r30, %r30, %r14;
	st.shared.v4.f32 [%r30], {%f30, %f31, %f32, %f33};
	bar.sync 0;
	setp.ge.u32 %p7, %r6, 128;
	@%p7 bra A_FINE;
	shl.b32 %r31, %r6, 2;
	add.u32 %r31, %r31, %r14;
	ld.shared.f32 %f40, [%r31];
	ld.shared.f32 %f41, [%r31+512];
	add.f32 %f40, %f40, %f41;
	ld.shared.f32 %f41, [%r31+1024];
	add.f32 %f40, %f40, %f41;
	ld.shared.f32 %f41, [%r31+1536];
	add.f32 %f40, %f40, %f41;
	ld.shared.f32 %f41, [%r31+2048];
	add.f32 %f40, %f40, %f41;
	ld.shared.f32 %f41, [%r31+2560];
	add.f32 %f40, %f40, %f41;
	ld.shared.f32 %f41, [%r31+3072];
	add.f32 %f40, %f40, %f41;
	ld.shared.f32 %f41, [%r31+3584];
	add.f32 %f40, %f40, %f41;
	mul.f32 %f40, %f40, %f23;
	add.u32 %r32, %r16, %r6;
	mul.wide.u32 %rd13, %r32, 4;
	add.s64 %rd13, %rd5, %rd13;
	st.global.f32 [%rd13], %f40;
A_FINE:
	ret;
}
");
        string tutto = s.ToString().Replace("\r\n", "\n");
        return tutto + UnToken(tutto, "mv_bf16", "mv_bf16_1", "BF_", "B1_") + UnToken(tutto, "mv_zw", "mv_zw1", "W_", "V1_")
                     + Quant("mv_q", 4, "Q_") + Quant("mv_q1", 1, "Q1_") + TuttoGpu.Replace("\r\n", "\n");
    }

    /// Kernel per i pesi QUANTIZZATI (formati di llama.cpp) e F16. Come mv_bf16: un warp (32 thread) per riga, 8 righe
    /// per blocco; a ogni giro ogni thread prende la coppia di pesi i (pesi 2i e 2i+1), la decodifica direttamente dai
    /// blocchi del file (scala, minimo, bit alti...) e la moltiplica per i token. tipo: 1 F16, 8 Q8_0, 12 Q4_K, 13 Q5_K,
    /// 14 Q6_K (stesse formule di MatriceQ.Riga sulla CPU). tok = 4 (prompt, 4 token per gruppo) oppure 1 (risposta).
    /// Le due coppie di una stessa riga stanno sempre nello stesso blocco (i blocchi hanno 32 o 256 pesi).
    // ---- kernel del calcolo TUTTO sulla GPU: le parti del token che prima faceva la CPU (stessi conti di Program.cs)
    //  rmsnorm:  un blocco da 256 per riga: somma dei quadrati (warp + memoria condivisa), y = x * inv * w
    //  qkrope:   un blocco da 128 per testa: rmsnorm della testa (QNorm/KNorm) e poi rope con la tabella coseni/seni
    //  kvscrivi: k e v (float) → memoria della conversazione FP16
    //  silu:     g = g / (1 + e^-g) * u        somma: x += y
    const string TuttoGpu = @"
.visible .entry rmsnorm(
	.param .u64 nX,
	.param .u64 nW,
	.param .u64 nY,
	.param .u32 nN,
	.param .f32 nEps
)
{
	.reg .pred %p<4>;
	.reg .b32 %r<24>;
	.reg .b64 %rd<12>;
	.reg .f32 %f<20>;
	ld.param.u64 %rd1, [nX];
	ld.param.u64 %rd2, [nW];
	ld.param.u64 %rd3, [nY];
	ld.param.u32 %r1, [nN];
	ld.param.f32 %f1, [nEps];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	mov.u32 %r2, %ctaid.x;
	mov.u32 %r3, %tid.x;
	mul.wide.u32 %rd4, %r2, %r1;
	shl.b64 %rd4, %rd4, 2;
	add.s64 %rd5, %rd1, %rd4;
	add.s64 %rd6, %rd3, %rd4;
	mov.f32 %f2, 0f00000000;
	mov.u32 %r4, %r3;
N_C1:
	setp.ge.u32 %p1, %r4, %r1;
	@%p1 bra N_R;
	mul.wide.u32 %rd7, %r4, 4;
	add.s64 %rd8, %rd5, %rd7;
	ld.global.f32 %f3, [%rd8];
	fma.rn.f32 %f2, %f3, %f3, %f2;
	add.u32 %r4, %r4, 256;
	bra N_C1;
N_R:
	mov.b32 %r5, %f2;
	shfl.sync.bfly.b32 %r6, %r5, 16, 31, -1;
	mov.b32 %f3, %r6;
	add.f32 %f2, %f2, %f3;
	mov.b32 %r5, %f2;
	shfl.sync.bfly.b32 %r6, %r5, 8, 31, -1;
	mov.b32 %f3, %r6;
	add.f32 %f2, %f2, %f3;
	mov.b32 %r5, %f2;
	shfl.sync.bfly.b32 %r6, %r5, 4, 31, -1;
	mov.b32 %f3, %r6;
	add.f32 %f2, %f2, %f3;
	mov.b32 %r5, %f2;
	shfl.sync.bfly.b32 %r6, %r5, 2, 31, -1;
	mov.b32 %f3, %r6;
	add.f32 %f2, %f2, %f3;
	mov.b32 %r5, %f2;
	shfl.sync.bfly.b32 %r6, %r5, 1, 31, -1;
	mov.b32 %f3, %r6;
	add.f32 %f2, %f2, %f3;
	mov.u32 %r7, nrmSh;
	and.b32 %r8, %r3, 31;
	shr.u32 %r9, %r3, 5;
	setp.ne.u32 %p2, %r8, 0;
	shl.b32 %r10, %r9, 2;
	add.u32 %r10, %r7, %r10;
	@!%p2 st.shared.f32 [%r10], %f2;
	bar.sync 0;
	ld.shared.f32 %f2, [%r7];
	ld.shared.f32 %f3, [%r7+4];
	add.f32 %f2, %f2, %f3;
	ld.shared.f32 %f3, [%r7+8];
	add.f32 %f2, %f2, %f3;
	ld.shared.f32 %f3, [%r7+12];
	add.f32 %f2, %f2, %f3;
	ld.shared.f32 %f3, [%r7+16];
	add.f32 %f2, %f2, %f3;
	ld.shared.f32 %f3, [%r7+20];
	add.f32 %f2, %f2, %f3;
	ld.shared.f32 %f3, [%r7+24];
	add.f32 %f2, %f2, %f3;
	ld.shared.f32 %f3, [%r7+28];
	add.f32 %f2, %f2, %f3;
	cvt.rn.f32.u32 %f4, %r1;
	div.rn.f32 %f2, %f2, %f4;
	add.f32 %f2, %f2, %f1;
	sqrt.rn.f32 %f2, %f2;
	rcp.rn.f32 %f5, %f2;
	mov.u32 %r4, %r3;
N_C2:
	setp.ge.u32 %p1, %r4, %r1;
	@%p1 bra N_FINE;
	mul.wide.u32 %rd7, %r4, 4;
	add.s64 %rd8, %rd5, %rd7;
	ld.global.f32 %f3, [%rd8];
	add.s64 %rd9, %rd2, %rd7;
	ld.global.nc.f32 %f6, [%rd9];
	mul.rn.f32 %f3, %f3, %f5;
	mul.rn.f32 %f3, %f3, %f6;
	add.s64 %rd10, %rd6, %rd7;
	st.global.f32 [%rd10], %f3;
	add.u32 %r4, %r4, 256;
	bra N_C2;
N_FINE:
	ret;
}

.visible .entry qkrope(
	.param .u64 rB,
	.param .u64 rW,
	.param .u64 rT,
	.param .u32 rPos0,
	.param .u32 rPasso,
	.param .f32 rEps
)
{
	.reg .pred %p<4>;
	.reg .b32 %r<24>;
	.reg .b64 %rd<16>;
	.reg .f32 %f<20>;
	ld.param.u64 %rd1, [rB];
	ld.param.u64 %rd2, [rW];
	ld.param.u64 %rd3, [rT];
	ld.param.u32 %r1, [rPos0];
	ld.param.u32 %r2, [rPasso];
	ld.param.f32 %f1, [rEps];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ctaid.y;
	mov.u32 %r5, %tid.x;
	mul.lo.u32 %r6, %r4, %r2;
	shl.b32 %r7, %r3, 7;
	add.u32 %r6, %r6, %r7;
	mul.wide.u32 %rd4, %r6, 4;
	add.s64 %rd4, %rd1, %rd4;
	mul.wide.u32 %rd5, %r5, 4;
	add.s64 %rd6, %rd4, %rd5;
	ld.global.f32 %f2, [%rd6];
	mul.rn.f32 %f3, %f2, %f2;
	mov.b32 %r8, %f3;
	shfl.sync.bfly.b32 %r9, %r8, 16, 31, -1;
	mov.b32 %f4, %r9;
	add.f32 %f3, %f3, %f4;
	mov.b32 %r8, %f3;
	shfl.sync.bfly.b32 %r9, %r8, 8, 31, -1;
	mov.b32 %f4, %r9;
	add.f32 %f3, %f3, %f4;
	mov.b32 %r8, %f3;
	shfl.sync.bfly.b32 %r9, %r8, 4, 31, -1;
	mov.b32 %f4, %r9;
	add.f32 %f3, %f3, %f4;
	mov.b32 %r8, %f3;
	shfl.sync.bfly.b32 %r9, %r8, 2, 31, -1;
	mov.b32 %f4, %r9;
	add.f32 %f3, %f3, %f4;
	mov.b32 %r8, %f3;
	shfl.sync.bfly.b32 %r9, %r8, 1, 31, -1;
	mov.b32 %f4, %r9;
	add.f32 %f3, %f3, %f4;
	mov.u32 %r10, qkSh;
	and.b32 %r11, %r5, 31;
	shr.u32 %r12, %r5, 5;
	setp.ne.u32 %p1, %r11, 0;
	shl.b32 %r13, %r12, 2;
	add.u32 %r13, %r10, %r13;
	@!%p1 st.shared.f32 [%r13+512], %f3;
	bar.sync 0;
	ld.shared.f32 %f3, [%r10+512];
	ld.shared.f32 %f4, [%r10+516];
	add.f32 %f3, %f3, %f4;
	ld.shared.f32 %f4, [%r10+520];
	add.f32 %f3, %f3, %f4;
	ld.shared.f32 %f4, [%r10+524];
	add.f32 %f3, %f3, %f4;
	mov.f32 %f4, 0f43000000;
	div.rn.f32 %f3, %f3, %f4;
	add.f32 %f3, %f3, %f1;
	sqrt.rn.f32 %f3, %f3;
	rcp.rn.f32 %f5, %f3;
	add.s64 %rd7, %rd2, %rd5;
	ld.global.nc.f32 %f6, [%rd7];
	mul.rn.f32 %f2, %f2, %f5;
	mul.rn.f32 %f2, %f2, %f6;
	shl.b32 %r14, %r5, 2;
	add.u32 %r14, %r10, %r14;
	st.shared.f32 [%r14], %f2;
	bar.sync 0;
	setp.ge.u32 %p2, %r5, 64;
	@%p2 bra R_FINE;
	ld.shared.f32 %f7, [%r14];
	ld.shared.f32 %f8, [%r14+256];
	add.u32 %r15, %r1, %r4;
	shl.b32 %r15, %r15, 7;
	add.u32 %r15, %r15, %r5;
	mul.wide.u32 %rd8, %r15, 4;
	add.s64 %rd8, %rd3, %rd8;
	ld.global.nc.f32 %f9, [%rd8];
	ld.global.nc.f32 %f10, [%rd8+256];
	mul.rn.f32 %f11, %f7, %f9;
	mul.rn.f32 %f12, %f8, %f10;
	sub.rn.f32 %f11, %f11, %f12;
	mul.rn.f32 %f13, %f7, %f10;
	mul.rn.f32 %f14, %f8, %f9;
	add.rn.f32 %f13, %f13, %f14;
	st.global.f32 [%rd6], %f11;
	st.global.f32 [%rd6+256], %f13;
R_FINE:
	ret;
}

.visible .entry kvscrivi(
	.param .u64 kK,
	.param .u64 kV,
	.param .u64 kDK,
	.param .u64 kDV,
	.param .u32 kN,
	.param .u32 kOff
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<12>;
	.reg .f32 %f<4>;
	.reg .b16 %h<4>;
	ld.param.u64 %rd1, [kK];
	ld.param.u64 %rd2, [kV];
	ld.param.u64 %rd3, [kDK];
	ld.param.u64 %rd4, [kDV];
	ld.param.u32 %r1, [kN];
	ld.param.u32 %r2, [kOff];
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %tid.x;
	mad.lo.u32 %r5, %r3, 256, %r4;
	setp.ge.u32 %p1, %r5, %r1;
	@%p1 bra K_FINE;
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	cvta.to.global.u64 %rd4, %rd4;
	mul.wide.u32 %rd5, %r5, 4;
	add.s64 %rd6, %rd1, %rd5;
	ld.global.f32 %f1, [%rd6];
	add.s64 %rd6, %rd2, %rd5;
	ld.global.f32 %f2, [%rd6];
	cvt.rn.f16.f32 %h1, %f1;
	cvt.rn.f16.f32 %h2, %f2;
	add.u32 %r6, %r5, %r2;
	mul.wide.u32 %rd7, %r6, 2;
	add.s64 %rd8, %rd3, %rd7;
	st.global.b16 [%rd8], %h1;
	add.s64 %rd8, %rd4, %rd7;
	st.global.b16 [%rd8], %h2;
K_FINE:
	ret;
}

.visible .entry silu(
	.param .u64 sG,
	.param .u64 sU,
	.param .u32 sN
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<8>;
	.reg .f32 %f<8>;
	ld.param.u64 %rd1, [sG];
	ld.param.u64 %rd2, [sU];
	ld.param.u32 %r1, [sN];
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %tid.x;
	mad.lo.u32 %r5, %r3, 256, %r4;
	setp.ge.u32 %p1, %r5, %r1;
	@%p1 bra S_FINE;
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	mul.wide.u32 %rd3, %r5, 4;
	add.s64 %rd4, %rd1, %rd3;
	add.s64 %rd5, %rd2, %rd3;
	ld.global.f32 %f1, [%rd4];
	ld.global.f32 %f2, [%rd5];
	mul.rn.f32 %f3, %f1, 0fBFB8AA3B;
	ex2.approx.f32 %f3, %f3;
	add.rn.f32 %f3, %f3, 0f3F800000;
	div.rn.f32 %f4, %f1, %f3;
	mul.rn.f32 %f4, %f4, %f2;
	st.global.f32 [%rd4], %f4;
S_FINE:
	ret;
}

.visible .entry somma(
	.param .u64 aX,
	.param .u64 aY,
	.param .u32 aN
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<8>;
	.reg .f32 %f<4>;
	ld.param.u64 %rd1, [aX];
	ld.param.u64 %rd2, [aY];
	ld.param.u32 %r1, [aN];
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %tid.x;
	mad.lo.u32 %r5, %r3, 256, %r4;
	setp.ge.u32 %p1, %r5, %r1;
	@%p1 bra A_FINE;
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	mul.wide.u32 %rd3, %r5, 4;
	add.s64 %rd4, %rd1, %rd3;
	add.s64 %rd5, %rd2, %rd3;
	ld.global.f32 %f1, [%rd4];
	ld.global.f32 %f2, [%rd5];
	add.rn.f32 %f1, %f1, %f2;
	st.global.f32 [%rd4], %f1;
A_FINE:
	ret;
}
";

    static string Quant(string nome, int tok, string et)
    {
        var s = new StringBuilder();
        s.Append(@"
.visible .entry NOME(
	.param .u64 pW,
	.param .u64 pX,
	.param .u64 pY,
	.param .u32 pRighe,
	.param .u32 pCol,
	.param .u32 pTipo,
	.param .u32 pBpr
)
{
	.reg .pred %p<8>;
	.reg .b32 %r<200>;
	.reg .b64 %rd<60>;
	.reg .f32 %f<240>;
	.reg .b16 %h<8>;

	ld.param.u64 %rd1, [pW];
	ld.param.u64 %rd2, [pX];
	ld.param.u64 %rd3, [pY];
	ld.param.u32 %r1, [pRighe];
	ld.param.u32 %r2, [pCol];
	ld.param.u32 %r30, [pTipo];
	ld.param.u32 %r31, [pBpr];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	mov.u32 %r3, %tid.x;
	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %ctaid.y;
	shr.u32 %r6, %r3, 5;
	and.b32 %r7, %r3, 31;
	shl.b32 %r8, %r4, 3;
	add.u32 %r8, %r8, %r6;
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra ET_FINE;
	shr.u32 %r9, %r2, 1;
	mul.wide.u32 %rd4, %r8, %r31;
	add.s64 %rd4, %rd1, %rd4;
	mul.wide.u32 %rd5, %r5, %r2;
	shl.b64 %rd5, %rd5, 4;
	add.s64 %rd5, %rd2, %rd5;
	mul.wide.u32 %rd6, %r2, 4;
	mov.f32 %f1, 0f00000000;
	mov.f32 %f2, 0f00000000;
	mov.f32 %f3, 0f00000000;
	mov.f32 %f4, 0f00000000;
	mov.u32 %r10, %r7;
	setp.eq.u32 %p3, %r30, 1;
	@%p3 bra ET_F16;
	setp.eq.u32 %p3, %r30, 8;
	@%p3 bra ET_Q8;
	setp.eq.u32 %p3, %r30, 12;
	@%p3 bra ET_Q4;
	setp.eq.u32 %p3, %r30, 13;
	@%p3 bra ET_Q5;
	setp.eq.u32 %p3, %r30, 14;
	@%p3 bra ET_Q6;
	bra ET_SOMMA;
");
        // moltiplicazione della coppia (%f5, %f6) per i token: identica a mv_bf16
        var acc = new StringBuilder("\tmul.wide.u32 %rd8, %r10, 8;\n\tadd.s64 %rd8, %rd5, %rd8;\n");
        for (int b = 0; b < tok; b++)
        {
            if (b > 0) acc.Append("\tadd.s64 %rd8, %rd8, %rd6;\n");
            acc.Append("\tld.global.nc.v2.f32 {%f7, %f8}, [%rd8];\n");
            acc.Append($"\tfma.rn.f32 %f{b + 1}, %f5, %f7, %f{b + 1};\n");
            acc.Append($"\tfma.rn.f32 %f{b + 1}, %f6, %f8, %f{b + 1};\n");
        }
        void Ciclo(string et2, string decodifica)
        {
            s.Append($"ET_{et2}:\n\tsetp.ge.u32 %p2, %r10, %r9;\n\t@%p2 bra ET_SOMMA;\n");
            s.Append(decodifica.Replace("\r\n", "\n"));
            s.Append(acc);
            s.Append($"\tadd.u32 %r10, %r10, 32;\n\tbra ET_{et2};\n");
        }
        // F16: 2 pesi in 4 byte
        Ciclo("F16", @"	mul.wide.u32 %rd20, %r10, 4;
	add.s64 %rd20, %rd4, %rd20;
	ld.global.nc.u32 %r40, [%rd20];
	mov.b32 {%h1, %h2}, %r40;
	cvt.f32.f16 %f5, %h1;
	cvt.f32.f16 %f6, %h2;
");
        // Q4_K e Q5_K: blocchi da 256 pesi = half d, half dmin, 12 byte di scale/minimi a 6 bit, [Q5: 32 byte di bit alti], 128 byte di nibble.
        // Peso j: gruppo g = j/64, metà h = (j/32)%2 (nibble basso/alto), l = j%32; scala/minimo numero 2g+h; peso = d*sc*q - dmin*m
        string K45(int sz, int qs, bool alti) => $@"	shr.u32 %r40, %r10, 7;
	and.b32 %r41, %r10, 127;
	shl.b32 %r41, %r41, 1;
	shr.u32 %r44, %r41, 6;
	bfe.u32 %r45, %r41, 5, 1;
	and.b32 %r46, %r41, 31;
	mul.wide.u32 %rd20, %r40, {sz};
	add.s64 %rd20, %rd4, %rd20;
	ld.global.nc.b16 %h1, [%rd20];
	cvt.f32.f16 %f30, %h1;
	ld.global.nc.b16 %h2, [%rd20+2];
	cvt.f32.f16 %f33, %h2;
	shl.b32 %r47, %r44, 1;
	add.u32 %r47, %r47, %r45;
	cvt.u64.u32 %rd23, %r47;
	add.s64 %rd23, %rd20, %rd23;
	ld.global.nc.u8 %r52, [%rd23+4];
	ld.global.nc.u8 %r53, [%rd23+8];
	ld.global.nc.u8 %r56, [%rd23];
	setp.lt.u32 %p6, %r47, 4;
	and.b32 %r54, %r52, 63;
	and.b32 %r55, %r53, 63;
	and.b32 %r57, %r53, 15;
	shr.u32 %r58, %r56, 6;
	shl.b32 %r58, %r58, 4;
	or.b32 %r57, %r57, %r58;
	shr.u32 %r59, %r53, 4;
	shr.u32 %r60, %r52, 6;
	shl.b32 %r60, %r60, 4;
	or.b32 %r59, %r59, %r60;
	selp.b32 %r50, %r54, %r57, %p6;
	selp.b32 %r51, %r55, %r59, %p6;
	shl.b32 %r48, %r44, 5;
	add.u32 %r48, %r48, %r46;
	cvt.u64.u32 %rd22, %r48;
	add.s64 %rd22, %rd20, %rd22;
	ld.global.nc.u8 %r42, [%rd22+{qs}];
	ld.global.nc.u8 %r43, [%rd22+{qs + 1}];
	shl.b32 %r49, %r45, 2;
	shr.u32 %r42, %r42, %r49;
	and.b32 %r42, %r42, 15;
	shr.u32 %r43, %r43, %r49;
	and.b32 %r43, %r43, 15;
" + (alti ? @"	cvt.u64.u32 %rd24, %r46;
	add.s64 %rd24, %rd20, %rd24;
	ld.global.nc.u8 %r61, [%rd24+16];
	ld.global.nc.u8 %r62, [%rd24+17];
	shr.u32 %r61, %r61, %r47;
	and.b32 %r61, %r61, 1;
	shl.b32 %r61, %r61, 4;
	add.u32 %r42, %r42, %r61;
	shr.u32 %r62, %r62, %r47;
	and.b32 %r62, %r62, 1;
	shl.b32 %r62, %r62, 4;
	add.u32 %r43, %r43, %r62;
" : "") + @"	cvt.rn.f32.u32 %f34, %r50;
	mul.f32 %f35, %f30, %f34;
	cvt.rn.f32.u32 %f34, %r51;
	mul.f32 %f36, %f33, %f34;
	neg.f32 %f36, %f36;
	cvt.rn.f32.u32 %f31, %r42;
	fma.rn.f32 %f5, %f35, %f31, %f36;
	cvt.rn.f32.u32 %f32, %r43;
	fma.rn.f32 %f6, %f35, %f32, %f36;
";
        Ciclo("Q5", K45(176, 48, true));
        // Q6_K: blocchi da 256 pesi = 128 byte ql (4 bit bassi), 64 byte qh (2 bit alti), 16 scale int8, half d.
        // Peso j: metà nh = j/128, quarto qq = (j%128)/32, l = j%32; q = (nibble di ql[nh*64 + l + 32*(qq%2)], alto se qq>=2)
        //         | (2 bit di qh[nh*32 + l] dalla posizione 2qq) << 4, meno 32; peso = d * scala[nh*8 + l/16 + 2qq] * q
        // ---- Q8_0, Q4_K e Q6_K VELOCI, 2 BLOCCHI PER GIRO: ogni thread chiede subito alla memoria i dati di due blocchi
        // (registri "set" 0 e 1), poi fa i conti del primo e del secondo: il doppio di letture in volo, meno attese.
        // Se resta un blocco solo (numero dispari) lo fa da solo (ET_xxU). Stessi conti, nello stesso ordine, di prima.
        // set 0: %r100.., %f100.., %rd40..   set 1: %r150.., %f170.., %rd50..
        static (int r, int f, int d) Base(int set) => set == 0 ? (100, 100, 40) : (150, 170, 50);
        string Due(string tipo, string preambolo, int passo, Func<int, string, string> leggi, Func<int, string, string> calcola)
        {
            var q = new StringBuilder();
            q.Append($"ET_{tipo}:\n").Append(preambolo.Replace("\r\n", "\n"));
            q.Append($"ET_{tipo}C:\n\tsetp.ge.u32 %p2, %r41, %r40;\n\t@%p2 bra ET_SOMMA;\n\tadd.u32 %r48, %r41, {passo};\n");
            q.Append($"\tsetp.ge.u32 %p5, %r48, %r40;\n\t@%p5 bra ET_{tipo}U;\n");
            q.Append(leggi(0, "%r41")).Append(leggi(1, "%r48")).Append(calcola(0, "%r41")).Append(calcola(1, "%r48"));
            q.Append($"\tadd.u32 %r41, %r41, {2 * passo};\n\tbra ET_{tipo}C;\n");
            q.Append($"ET_{tipo}U:\n").Append(leggi(0, "%r41")).Append(calcola(0, "%r41")).Append("\tbra ET_SOMMA;\n");
            return q.ToString();
        }

        // Q8_0: blocchi da 34 byte = half d + 32 int8. 2 thread per blocco (16 pesi ciascuno, metà h = lane%2),
        // 16 blocchi per passo del warp; la scala d una volta sola sulla somma: somma += d * Σq·x
        s.Append(Due("Q8", @"	shr.u32 %r40, %r2, 5;
	shr.u32 %r41, %r7, 1;
	and.b32 %r42, %r7, 1;
	shl.b32 %r43, %r42, 4;
	add.u32 %r44, %r43, 2;
	cvt.u64.u32 %rd30, %r44;
", 16, (set, bi) =>
        {
            var (R, F, D) = Base(set); var q = new StringBuilder();
            q.Append($"\tmul.wide.u32 %rd{D}, {bi}, 34;\n\tadd.s64 %rd{D}, %rd4, %rd{D};\n\tld.global.nc.b16 %h{1 + set}, [%rd{D}];\n");
            q.Append($"\tadd.s64 %rd{D + 1}, %rd{D}, %rd30;\n");
            for (int k = 0; k < 8; k++) q.Append($"\tld.global.nc.u16 %r{R + k}, [%rd{D + 1}+{2 * k}];\n");
            return q.ToString();
        }, (set, bi) =>
        {
            var (R, F, D) = Base(set); var q = new StringBuilder();
            q.Append($"\tcvt.f32.f16 %f{F}, %h{1 + set};\n");
            for (int k = 0; k < 8; k++)
                q.Append($"\tbfe.s32 %r{R + 10}, %r{R + k}, 0, 8;\n\tcvt.rn.f32.s32 %f{F + 1 + 2 * k}, %r{R + 10};\n\tbfe.s32 %r{R + 10}, %r{R + k}, 8, 8;\n\tcvt.rn.f32.s32 %f{F + 2 + 2 * k}, %r{R + 10};\n");
            q.Append($"\tshl.b32 %r{R + 11}, {bi}, 5;\n\tadd.u32 %r{R + 11}, %r{R + 11}, %r43;\n\tmul.wide.u32 %rd{D + 2}, %r{R + 11}, 4;\n\tadd.s64 %rd{D + 2}, %rd5, %rd{D + 2};\n");
            for (int b = 0; b < tok; b++)
            {
                if (b > 0) q.Append($"\tadd.s64 %rd{D + 2}, %rd{D + 2}, %rd6;\n");
                for (int v = 0; v < 4; v++)
                    q.Append($"\tld.global.nc.v4.f32 {{%f{F + 20 + 4 * v}, %f{F + 21 + 4 * v}, %f{F + 22 + 4 * v}, %f{F + 23 + 4 * v}}}, [%rd{D + 2}+{16 * v}];\n");
                q.Append($"\tmul.f32 %f{F + 40}, %f{F + 1}, %f{F + 20};\n\tmul.f32 %f{F + 41}, %f{F + 2}, %f{F + 21};\n");
                for (int k = 2; k < 16; k += 2)
                    q.Append($"\tfma.rn.f32 %f{F + 40}, %f{F + 1 + k}, %f{F + 20 + k}, %f{F + 40};\n\tfma.rn.f32 %f{F + 41}, %f{F + 2 + k}, %f{F + 21 + k}, %f{F + 41};\n");
                q.Append($"\tadd.f32 %f{F + 40}, %f{F + 40}, %f{F + 41};\n\tfma.rn.f32 %f{b + 1}, %f{F}, %f{F + 40}, %f{b + 1};\n");
            }
            return q.ToString();
        }));

        // Q4_K: 16 thread per blocco da 256 pesi (2 blocchi per passo del warp). Il thread t prende il gruppo g = t/4 e
        // 8 byte di nibble (l = (t%4)*8): 8 pesi del sotto-blocco 2g (nibble bassi) e 8 del sotto-blocco 2g+1 (nibble alti).
        // Scala e minimo una volta per blocco: somma += d*sc1*Σq·x - dmin*m1*Σx + d*sc2*Σq·x - dmin*m2*Σx
        s.Append(Due("Q4", @"	shr.u32 %r40, %r2, 8;
	shr.u32 %r41, %r7, 4;
	and.b32 %r42, %r7, 15;
	shr.u32 %r43, %r42, 2;
	and.b32 %r44, %r42, 3;
	shl.b32 %r44, %r44, 3;
	shl.b32 %r45, %r43, 6;
	add.u32 %r45, %r45, %r44;
	shl.b32 %r46, %r43, 5;
	add.u32 %r46, %r46, %r44;
	add.u32 %r46, %r46, 16;
	shl.b32 %r47, %r43, 1;
	setp.lt.u32 %p6, %r43, 2;
	cvt.u64.u32 %rd30, %r47;
	cvt.u64.u32 %rd31, %r46;
", 2, (set, bi) =>
        {
            var (R, F, D) = Base(set); var q = new StringBuilder();
            q.Append($"\tmul.wide.u32 %rd{D}, {bi}, 144;\n\tadd.s64 %rd{D}, %rd4, %rd{D};\n\tld.global.nc.u32 %r{R}, [%rd{D}];\n");
            q.Append($"\tadd.s64 %rd{D + 1}, %rd{D}, %rd30;\n");
            foreach (var (k, o) in new[] { (1, 4), (2, 5), (3, 8), (4, 9), (5, 0), (6, 1) })
                q.Append($"\tld.global.nc.u8 %r{R + k}, [%rd{D + 1}+{o}];\n");
            q.Append($"\tadd.s64 %rd{D + 2}, %rd{D}, %rd31;\n\tld.global.nc.v2.u32 {{%r{R + 7}, %r{R + 8}}}, [%rd{D + 2}];\n");
            return q.ToString();
        }, (set, bi) =>
        {
            var (R, F, D) = Base(set); var q = new StringBuilder();
            q.Append($"\tmov.b32 {{%h{1 + 2 * set}, %h{2 + 2 * set}}}, %r{R};\n\tcvt.f32.f16 %f{F}, %h{1 + 2 * set};\n\tcvt.f32.f16 %f{F + 1}, %h{2 + 2 * set};\n");
            // scala e minimo del sotto-blocco: A = s[j], B = s[j+4], C = s[j-4] (j < 4: solo A e B)
            void ScalaMin(int A, int B, int C, int fd, int fm)
            {
                q.Append($"\tand.b32 %r{R + 20}, %r{A}, 63;\n\tand.b32 %r{R + 21}, %r{B}, 63;\n");
                q.Append($"\tand.b32 %r{R + 22}, %r{B}, 15;\n\tshr.u32 %r{R + 24}, %r{C}, 6;\n\tshl.b32 %r{R + 24}, %r{R + 24}, 4;\n\tor.b32 %r{R + 22}, %r{R + 22}, %r{R + 24};\n");
                q.Append($"\tshr.u32 %r{R + 23}, %r{B}, 4;\n\tshr.u32 %r{R + 24}, %r{A}, 6;\n\tshl.b32 %r{R + 24}, %r{R + 24}, 4;\n\tor.b32 %r{R + 23}, %r{R + 23}, %r{R + 24};\n");
                q.Append($"\tselp.b32 %r{R + 20}, %r{R + 20}, %r{R + 22}, %p6;\n\tselp.b32 %r{R + 21}, %r{R + 21}, %r{R + 23}, %p6;\n");
                q.Append($"\tcvt.rn.f32.u32 %f{fd}, %r{R + 20};\n\tmul.f32 %f{fd}, %f{F}, %f{fd};\n");
                q.Append($"\tcvt.rn.f32.u32 %f{fm}, %r{R + 21};\n\tmul.f32 %f{fm}, %f{F + 1}, %f{fm};\n\tneg.f32 %f{fm}, %f{fm};\n");
            }
            ScalaMin(R + 1, R + 3, R + 5, F + 2, F + 3);
            ScalaMin(R + 2, R + 4, R + 6, F + 4, F + 5);
            for (int k = 0; k < 8; k++)
            {
                int w = k < 4 ? R + 7 : R + 8, pos = 8 * (k % 4);
                q.Append($"\tbfe.u32 %r{R + 25}, %r{w}, {pos}, 4;\n\tcvt.rn.f32.u32 %f{F + 10 + k}, %r{R + 25};\n");
                q.Append($"\tbfe.u32 %r{R + 25}, %r{w}, {pos + 4}, 4;\n\tcvt.rn.f32.u32 %f{F + 18 + k}, %r{R + 25};\n");
            }
            q.Append($"\tshl.b32 %r{R + 26}, {bi}, 8;\n\tadd.u32 %r{R + 26}, %r{R + 26}, %r45;\n\tmul.wide.u32 %rd{D + 3}, %r{R + 26}, 4;\n\tadd.s64 %rd{D + 3}, %rd5, %rd{D + 3};\n");
            int X = F + 30, SL = F + 50, XL = F + 51, SH = F + 52, XH = F + 53;
            for (int b = 0; b < tok; b++)
            {
                if (b > 0) q.Append($"\tadd.s64 %rd{D + 3}, %rd{D + 3}, %rd6;\n");
                foreach (var (v, o) in new[] { (0, 0), (1, 16), (2, 128), (3, 144) })
                    q.Append($"\tld.global.nc.v4.f32 {{%f{X + 4 * v}, %f{X + 4 * v + 1}, %f{X + 4 * v + 2}, %f{X + 4 * v + 3}}}, [%rd{D + 3}+{o}];\n");
                q.Append($"\tmul.f32 %f{SL}, %f{F + 10}, %f{X};\n\tmul.f32 %f{SH}, %f{F + 18}, %f{X + 8};\n\tadd.f32 %f{XL}, %f{X}, %f{X + 1};\n\tadd.f32 %f{XH}, %f{X + 8}, %f{X + 9};\n");
                q.Append($"\tfma.rn.f32 %f{SL}, %f{F + 11}, %f{X + 1}, %f{SL};\n\tfma.rn.f32 %f{SH}, %f{F + 19}, %f{X + 9}, %f{SH};\n");
                for (int k = 2; k < 8; k++)
                    q.Append($"\tfma.rn.f32 %f{SL}, %f{F + 10 + k}, %f{X + k}, %f{SL};\n\tadd.f32 %f{XL}, %f{XL}, %f{X + k};\n\tfma.rn.f32 %f{SH}, %f{F + 18 + k}, %f{X + 8 + k}, %f{SH};\n\tadd.f32 %f{XH}, %f{XH}, %f{X + 8 + k};\n");
                q.Append($"\tfma.rn.f32 %f{b + 1}, %f{F + 2}, %f{SL}, %f{b + 1};\n\tfma.rn.f32 %f{b + 1}, %f{F + 3}, %f{XL}, %f{b + 1};\n");
                q.Append($"\tfma.rn.f32 %f{b + 1}, %f{F + 4}, %f{SH}, %f{b + 1};\n\tfma.rn.f32 %f{b + 1}, %f{F + 5}, %f{XH}, %f{b + 1};\n");
            }
            return q.ToString();
        }));

        // Q6_K: 16 thread per blocco (2 blocchi per passo). Il thread t prende la metà nh = t/8 e 4 posizioni l..l+3
        // (l = (t%8)*4) in tutti e 4 i quarti: 16 pesi, letti con 6 letture da 2 byte (i blocchi da 210 byte sono allineati a 2).
        // Quarto qq: nibble basso/alto di ql[l] o ql[l+32], 2 bit di qh[l] dalla posizione 2qq, scala sc[l/16 + 2qq].
        s.Append(Due("Q6", @"	shr.u32 %r40, %r2, 8;
	shr.u32 %r41, %r7, 4;
	and.b32 %r42, %r7, 15;
	shr.u32 %r43, %r42, 3;
	and.b32 %r44, %r42, 7;
	shl.b32 %r44, %r44, 2;
	shl.b32 %r45, %r43, 6;
	add.u32 %r45, %r45, %r44;
	shl.b32 %r46, %r43, 5;
	add.u32 %r46, %r46, %r44;
	add.u32 %r46, %r46, 128;
	shl.b32 %r47, %r43, 3;
	shr.u32 %r49, %r44, 4;
	add.u32 %r47, %r47, %r49;
	add.u32 %r47, %r47, 192;
	shl.b32 %r49, %r43, 7;
	add.u32 %r49, %r49, %r44;
	cvt.u64.u32 %rd30, %r45;
	cvt.u64.u32 %rd31, %r46;
	cvt.u64.u32 %rd32, %r47;
", 2, (set, bi) =>
        {
            var (R, F, D) = Base(set); var q = new StringBuilder();
            q.Append($"\tmul.wide.u32 %rd{D}, {bi}, 210;\n\tadd.s64 %rd{D}, %rd4, %rd{D};\n\tld.global.nc.b16 %h{1 + set}, [%rd{D}+208];\n");
            q.Append($"\tadd.s64 %rd{D + 1}, %rd{D}, %rd30;\n");
            foreach (var (k, o) in new[] { (0, 0), (1, 2), (2, 32), (3, 34) }) q.Append($"\tld.global.nc.u16 %r{R + k}, [%rd{D + 1}+{o}];\n");
            q.Append($"\tadd.s64 %rd{D + 2}, %rd{D}, %rd31;\n\tld.global.nc.u16 %r{R + 4}, [%rd{D + 2}];\n\tld.global.nc.u16 %r{R + 5}, [%rd{D + 2}+2];\n");
            q.Append($"\tadd.s64 %rd{D + 3}, %rd{D}, %rd32;\n");
            for (int k = 0; k < 4; k++) q.Append($"\tld.global.nc.s8 %r{R + 6 + k}, [%rd{D + 3}+{2 * k}];\n");
            return q.ToString();
        }, (set, bi) =>
        {
            var (R, F, D) = Base(set); var q = new StringBuilder();
            q.Append($"\tcvt.f32.f16 %f{F}, %h{1 + set};\n");
            q.Append($"\tshl.b32 %r{R + 1}, %r{R + 1}, 16;\n\tor.b32 %r{R + 10}, %r{R}, %r{R + 1};\n");
            q.Append($"\tshl.b32 %r{R + 3}, %r{R + 3}, 16;\n\tor.b32 %r{R + 11}, %r{R + 2}, %r{R + 3};\n");
            q.Append($"\tshl.b32 %r{R + 5}, %r{R + 5}, 16;\n\tor.b32 %r{R + 12}, %r{R + 4}, %r{R + 5};\n");
            for (int k = 0; k < 4; k++) q.Append($"\tcvt.rn.f32.s32 %f{F + 1 + k}, %r{R + 6 + k};\n\tmul.f32 %f{F + 1 + k}, %f{F}, %f{F + 1 + k};\n");
            for (int qq = 0; qq < 4; qq++)
                for (int k = 0; k < 4; k++)
                {
                    int w = (qq & 1) == 1 ? R + 11 : R + 10, pos = 8 * k + (qq >= 2 ? 4 : 0);
                    q.Append($"\tbfe.u32 %r{R + 13}, %r{w}, {pos}, 4;\n\tbfe.u32 %r{R + 14}, %r{R + 12}, {8 * k + 2 * qq}, 2;\n\tbfi.b32 %r{R + 13}, %r{R + 14}, %r{R + 13}, 4, 2;\n");
                    q.Append($"\tsub.s32 %r{R + 13}, %r{R + 13}, 32;\n\tcvt.rn.f32.s32 %f{F + 10 + qq * 4 + k}, %r{R + 13};\n");
                }
            q.Append($"\tshl.b32 %r{R + 15}, {bi}, 8;\n\tadd.u32 %r{R + 15}, %r{R + 15}, %r49;\n\tmul.wide.u32 %rd{D + 4}, %r{R + 15}, 4;\n\tadd.s64 %rd{D + 4}, %rd5, %rd{D + 4};\n");
            int X = F + 30;
            for (int b = 0; b < tok; b++)
            {
                if (b > 0) q.Append($"\tadd.s64 %rd{D + 4}, %rd{D + 4}, %rd6;\n");
                for (int qq = 0; qq < 4; qq++)
                    q.Append($"\tld.global.nc.v4.f32 {{%f{X + qq * 4}, %f{X + qq * 4 + 1}, %f{X + qq * 4 + 2}, %f{X + qq * 4 + 3}}}, [%rd{D + 4}+{qq * 128}];\n");
                for (int qq = 0; qq < 4; qq++)
                {
                    int qf = F + 10 + qq * 4, xf = X + qq * 4, sf = F + 50 + qq;
                    q.Append($"\tmul.f32 %f{sf}, %f{qf}, %f{xf};\n");
                    for (int k = 1; k < 4; k++) q.Append($"\tfma.rn.f32 %f{sf}, %f{qf + k}, %f{xf + k}, %f{sf};\n");
                }
                for (int qq = 0; qq < 4; qq++) q.Append($"\tfma.rn.f32 %f{b + 1}, %f{F + 1 + qq}, %f{F + 50 + qq}, %f{b + 1};\n");
            }
            return q.ToString();
        }));

        s.Append("ET_SOMMA:\n");
        for (int b = 1; b <= tok; b++)
            foreach (int o in new[] { 16, 8, 4, 2, 1 })
                s.Append($"\tmov.b32 %r20, %f{b};\n\tshfl.sync.bfly.b32 %r21, %r20, {o}, 31, -1;\n\tmov.b32 %f9, %r21;\n\tadd.f32 %f{b}, %f{b}, %f9;\n");
        s.Append(@"	setp.ne.u32 %p4, %r7, 0;
	@%p4 bra ET_FINE;
	shl.b32 %r22, %r5, 2;
	mad.lo.u32 %r23, %r22, %r1, %r8;
	mul.wide.u32 %rd9, %r23, 4;
	add.s64 %rd9, %rd3, %rd9;
	mul.wide.u32 %rd10, %r1, 4;
	st.global.f32 [%rd9], %f1;
");
        for (int b = 2; b <= tok; b++) s.Append($"\tadd.s64 %rd9, %rd9, %rd10;\n\tst.global.f32 [%rd9], %f{b};\n");
        s.Append("ET_FINE:\n\tret;\n}\n");
        return s.ToString().Replace("\r\n", "\n").Replace("NOME", nome).Replace("ET_", et);
    }

    /// Versione da 1 token di un kernel a 4 token (in chat la risposta va a 1 token per volta): stesso testo senza
    /// le letture di X e le moltiplicazioni dei token 1-3. I loro accumulatori restano a zero (e finiscono in righe di Y
    /// che nessuno legge), tutto il resto, decodifica compresa, è identico.
    static string UnToken(string tutto, string nome, string nuovo, string et, string etNuova)
    {
        int i = tutto.IndexOf(".visible .entry " + nome + "(");
        int j = tutto.IndexOf("\n}\n", i) + 3;
        var o = new StringBuilder("\n");
        bool unaX = false;
        foreach (var riga in tutto[i..j].Split('\n'))
        {
            string r = riga.Trim();
            if (r.StartsWith("fma.rn.f32 %f2,") || r.StartsWith("fma.rn.f32 %f3,") || r.StartsWith("fma.rn.f32 %f4,")) continue;
            if (r == "add.s64 %rd8, %rd8, %rd6;" || r == "add.s64 %rd18, %rd18, %rd10;") continue;      // passo al token dopo
            if (r.StartsWith("ld.global.nc.v4.f32 {%f14") || r.StartsWith("ld.global.nc.v4.f32 {%f18") || r.StartsWith("ld.global.nc.v4.f32 {%f22")) continue;
            if (r == "ld.global.nc.v2.f32 {%f7, %f8}, [%rd8];") { if (unaX) continue; unaX = true; }
            o.Append(riga.Replace(".entry " + nome + "(", ".entry " + nuovo + "(").Replace(et, etNuova)).Append('\n');
        }
        return o.ToString();
    }
}

// =====================================================================================================
/// --provagpu: prova i kernel su matrici finte, senza modello.
///  1) crea una matrice compressa finta (codici Huffman da 1 a 15 bit, righe a cavallo dei blocchi) e controlla
///     che la decodifica CPU ridia i pesi originali;
///  2) SIMULA sulla CPU il kernel compresso, istruzione per istruzione, con gli stessi dati che vanno in VRAM;
///  3) se c'è una GPU NVIDIA: kernel BF16 e compresso contro la CPU.
static class ProvaGpu
{
    public static int Esegui()
    {
        var rnd = new Random(7); bool ok = true;
        Console.WriteLine("1) Matrice compressa finta (777 x 1000, blocchi da 4096 pesi)...");
        var (mz, orig) = CreaZFinta(rnd, 777, 1000, 4096);
        var buf = new float[mz.Colonne]; long diversi = 0;
        for (int r = 0; r < mz.Righe; r++)
        {
            mz.Riga(r, buf);
            for (int k = 0; k < mz.Colonne; k++) if ((BitConverter.SingleToUInt32Bits(buf[k]) >> 16) != orig[(long)r * mz.Colonne + k]) diversi++;
        }
        ok &= Esito(diversi == 0, diversi == 0 ? "decodifica CPU identica ai pesi originali" : $"{diversi} pesi diversi");

        Console.WriteLine("2) Simulazione del kernel compresso sulla CPU...");
        foreach (int B in new[] { 1, 5 })
        {
            var xs = Casuali(rnd, B, mz.Colonne); var yc = Modello.AllocNuovo(B, mz.Righe);
            Modello.MatMulCpu(mz, xs, yc);
            double e = Modello.ErrRel(yc, Simula(mz, xs));
            ok &= Esito(e < 1e-5, $"kernel semplice, {B} token: differenza {e:E1}");
            e = Modello.ErrRel(yc, SimulaV(mz, xs));
            ok &= Esito(e < 1e-5, $"kernel veloce, {B} token: differenza {e:E1}");
        }

        Console.WriteLine("2b) Pesi quantizzati e F16: decodifica del kernel simulata sulla CPU, contro quella del motore...");
        var quant = new List<(string nome, Matrice m)>();
        foreach (var (tipo, nomeT) in new[] { (1u, "F16"), (8u, "Q8_0"), (12u, "Q4_K"), (13u, "Q5_K"), (14u, "Q6_K") })
        {
            var mq = CreaQFinta(rnd, tipo, 77, 1536);
            quant.Add((nomeT, mq));
            byte[] dati = mq is MatriceQ qa ? qa.D : MemoryMarshal.AsBytes(((MatriceF16)mq).D.AsSpan()).ToArray();
            int bpr = mq is MatriceQ qb ? qb.BytePerRiga : mq.Colonne * 2;
            var riga = new float[mq.Colonne]; double mx = 0, dif = 0;
            for (int r = 0; r < mq.Righe; r++)
            {
                mq.Riga(r, riga);
                for (int i = 0; i < mq.Colonne / 2; i++)
                {
                    var (a, b) = CoppiaSim(tipo, dati, r * bpr, i);
                    mx = Math.Max(mx, Math.Max(Math.Abs(riga[2 * i]), Math.Abs(riga[2 * i + 1])));
                    dif = Math.Max(dif, Math.Max(Math.Abs(a - riga[2 * i]), Math.Abs(b - riga[2 * i + 1])));
                    if (float.IsNaN(a) || float.IsNaN(b)) dif = double.PositiveInfinity;
                }
            }
            double e = dif / (mx + 1e-30);
            ok &= Esito(e < 1e-6, $"{nomeT}: differenza {e:E1}");
            if (tipo == 8 || tipo == 12 || tipo == 14)   // kernel veloci a blocchi: simulati thread per thread contro il motore
                foreach (int B in new[] { 1, 5 })
                {
                    var xs = Casuali(rnd, B, mq.Colonne); var yc = Modello.AllocNuovo(B, mq.Righe);
                    Modello.MatMulCpu(mq, xs, yc);
                    double ek = Modello.ErrRel(yc, SimulaK((MatriceQ)mq, xs));
                    ok &= Esito(ek < 1e-5, $"{nomeT} kernel veloce, {B} token: differenza {ek:E1}");
                }
        }

        Console.WriteLine(OperatingSystem.IsMacOS() ? "3) GPU del Mac (Metal)..." : "3) GPU NVIDIA...");
        Gpu g;
        try { g = new Gpu(); }
        catch (Exception ex) { Console.WriteLine("   GPU non disponibile: " + ex.Message); return ok ? 0 : 2; }
        var mb = new MatriceBF16 { Righe = 1000, Colonne = 2050, D = new ushort[1000 * 2050] };
        for (int i = 0; i < mb.D.Length; i++) mb.D[i] = (ushort)(BitConverter.SingleToUInt32Bits(rnd.NextSingle() * 2 - 1) >> 16);
        var gb = g.CaricaBF16(mb); var gz = g.CaricaZ(mz, true); var gv = g.CaricaZ(mz, false);
        var prove = new List<(string, Matrice, GpuMatrice)> { ("BF16", mb, gb), ("compresso semplice", mz, gz), ("compresso veloce", mz, gv) };
        foreach (var (nomeQ, mq) in quant)
            prove.Add(($"quantizzato {nomeQ}", mq, mq is MatriceQ qc ? g.CaricaQ(qc) : g.CaricaF16((MatriceF16)mq)));
        foreach (var (nome, m, gm) in prove)
            foreach (int B in new[] { 1, 5 })
            {
                var xs = Casuali(rnd, B, m.Colonne); var yc = Modello.AllocNuovo(B, m.Righe); var yg = Modello.AllocNuovo(B, m.Righe);
                Modello.MatMulCpu(m, xs, yc);
                try { g.MatMul(gm, xs, yg); }
                catch (Exception ex) { ok &= Esito(false, $"kernel {nome}: {ex.Message}"); continue; }
                double e = Modello.ErrRel(yc, yg);
                ok &= Esito(e < 1e-4, $"kernel {nome}, {B} token: differenza {e:E1}");
            }
        // attenzione: 4 teste (2 di K/V), posizioni oltre 256 per provare tutti i cicli
        foreach (var (pos0, B) in new[] { (0, 1), (37, 5), (1000, 3) })
        {
            const int teste = 4, kvDim = 256; int n = pos0 + B;
            g.PreparaAttenzione(1, 1100, kvDim, teste);
            var ks = Casuali(rnd, n, kvDim); var vs = Casuali(rnd, n, kvDim);
            foreach (var x in ks) for (int i = 0; i < kvDim; i++) x[i] *= 3;   // punteggi più vari
            g.ScriviKV(0, 0, ks, vs);
            var q = Casuali(rnd, B, teste * 128); var ag = Modello.AllocNuovo(B, teste * 128); var ac = Modello.AllocNuovo(B, teste * 128);
            float scala = 1f / MathF.Sqrt(128);
            try { g.Attenzione(0, pos0, q, ag, scala); }
            catch (Exception ex) { ok &= Esito(false, $"kernel attenzione: {ex.Message}"); break; }
            for (int b = 0; b < B; b++)
                for (int h = 0; h < teste; h++)
                {
                    int kvh = h / 2, p = pos0 + b; var sc = new double[p + 1]; double mx = double.NegativeInfinity, sum = 0;
                    for (int t = 0; t <= p; t++)
                    {
                        double d = 0;
                        for (int i = 0; i < 128; i++) d += q[b][h * 128 + i] * (double)(float)(Half)ks[t][kvh * 128 + i];
                        sc[t] = d * scala; mx = Math.Max(mx, sc[t]);
                    }
                    for (int t = 0; t <= p; t++) { sc[t] = Math.Exp(sc[t] - mx); sum += sc[t]; }
                    for (int i = 0; i < 128; i++)
                    {
                        double o = 0;
                        for (int t = 0; t <= p; t++) o += sc[t] / sum * (float)(Half)vs[t][kvh * 128 + i];
                        ac[b][h * 128 + i] = (float)o;
                    }
                }
            double e = Modello.ErrRel(ac, ag);
            ok &= Esito(e < 1e-4, $"kernel attenzione, posizione {pos0}, {B} token: differenza {e:E1}");
        }
        // costo fisso di un lancio (copia dell'ingresso, calcolo minuscolo, attesa, copia del risultato):
        // con 253 moltiplicazioni per token (8B) pesa anche se il calcolo è velocissimo
        {
            var mp = new MatriceBF16 { Righe = 64, Colonne = 64, D = new ushort[64 * 64] }; var gp = g.CaricaBF16(mp);
            var x1 = Casuali(rnd, 1, 64); var y1 = Modello.AllocNuovo(1, 64);
            for (int i = 0; i < 50; i++) g.MatMul(gp, x1, y1);
            var sw = System.Diagnostics.Stopwatch.StartNew();
            for (int i = 0; i < 1000; i++) g.MatMul(gp, x1, y1);
            double ms = sw.Elapsed.TotalMilliseconds / 1000;
            Console.WriteLine($"4) Costo fisso di un lancio sulla GPU: {ms:N3} ms  (x 253 moltiplicazioni dell'8B = {ms * 253:N0} ms per token)");
        }
        Console.WriteLine(ok ? "\nTUTTO OK: la GPU calcola come la CPU." : "\nQUALCOSA NON VA: mandami queste righe.");
        return ok ? 0 : 2;
    }

    /// Matrice quantizzata (o F16) finta: byte casuali, con le scale half piccole e sensate (niente infiniti).
    public static Matrice CreaQFinta(Random rnd, uint tipo, int righe, int col)
    {
        if (tipo == 1)
        {
            var mf = new MatriceF16 { Righe = righe, Colonne = col, D = new ushort[righe * col] };
            for (int i = 0; i < mf.D.Length; i++) mf.D[i] = BitConverter.HalfToUInt16Bits((Half)(rnd.NextSingle() * 2 - 1));
            return mf;
        }
        var (_, qk, sz) = MatriceQ.Tipi[tipo];
        int bpr = col / qk * sz; var d = new byte[(long)bpr * righe]; rnd.NextBytes(d);
        void H(int o) => BinaryPrimitives.WriteUInt16LittleEndian(d.AsSpan(o), BitConverter.HalfToUInt16Bits((Half)(0.001f + rnd.NextSingle() * 0.01f)));
        for (int o = 0; o < d.Length; o += sz)
            switch (tipo)
            {
                case 8: H(o); break;
                case 12: case 13: H(o); H(o + 2); break;
                case 14: H(o + 208); break;
            }
        return new MatriceQ { Righe = righe, Colonne = col, Tipo = tipo, BytePerRiga = bpr, D = d };
    }

    /// Simulazione dei kernel VELOCI Q8_0, Q4_K e Q6_K di mv_q: per ogni riga i 32 thread del warp, ognuno con i suoi
    /// blocchi e i suoi 16 pesi, con gli stessi indici, bit e somme parziali del PTX; poi la somma del warp.
    static float[][] SimulaK(MatriceQ m, float[][] xs)
    {
        int B = xs.Length, nb = m.Colonne / 256; var ys = Modello.AllocNuovo(B, m.Righe); byte[] w = m.D;
        float Hf(int o) => (float)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(w.AsSpan(o)));
        if (m.Tipo == 8)
        {
            int nb8 = m.Colonne / 32;
            for (int r = 0; r < m.Righe; r++)
            {
                var acc = new float[B];
                for (int ln = 0; ln < 32; ln++)
                {
                    int h = ln & 1; var a = new float[B];
                    for (int bi = ln >> 1; bi < nb8; bi += 16)
                    {
                        int blk = r * m.BytePerRiga + bi * 34; float d = Hf(blk); var qv = new float[16];
                        for (int k = 0; k < 16; k++) qv[k] = (sbyte)w[blk + 2 + h * 16 + k];
                        int e = bi * 32 + h * 16;
                        for (int b = 0; b < B; b++)
                        {
                            float s0 = qv[0] * xs[b][e], s1 = qv[1] * xs[b][e + 1];
                            for (int k = 2; k < 16; k += 2) { s0 = MathF.FusedMultiplyAdd(qv[k], xs[b][e + k], s0); s1 = MathF.FusedMultiplyAdd(qv[k + 1], xs[b][e + k + 1], s1); }
                            a[b] = MathF.FusedMultiplyAdd(d, s0 + s1, a[b]);
                        }
                    }
                    for (int b = 0; b < B; b++) acc[b] += a[b];
                }
                for (int b = 0; b < B; b++) ys[b][r] = acc[b];
            }
            return ys;
        }
        static uint Bfe(uint v, int pos, int len) => (v >> pos) & ((1u << len) - 1);
        for (int r = 0; r < m.Righe; r++)
        {
            int riga = r * m.BytePerRiga; var acc = new float[B];
            for (int ln = 0; ln < 32; ln++)
            {
                int tt = ln & 15; var a = new float[B];
                for (int bi = ln >> 4; bi < nb; bi += 2)
                {
                    if (m.Tipo == 12)
                    {
                        int blk = riga + bi * 144, g = tt >> 2, l = (tt & 3) * 8, e0 = g * 64 + l, j = 2 * g; bool basso = g < 2;
                        float d = Hf(blk), dmin = Hf(blk + 2);
                        (float ds, float ndm) Sm(int jj)
                        {
                            uint A = w[blk + 4 + jj], Bb = w[blk + 8 + jj], C = w[blk + jj];
                            uint sc = basso ? A & 63 : (Bb & 15) | ((C >> 6) << 4), mn = basso ? Bb & 63 : (Bb >> 4) | ((A >> 6) << 4);
                            return (d * sc, -(dmin * mn));
                        }
                        var (ds1, ndm1) = Sm(j); var (ds2, ndm2) = Sm(j + 1);
                        uint w0 = BinaryPrimitives.ReadUInt32LittleEndian(w.AsSpan(blk + 16 + g * 32 + l)), w1 = BinaryPrimitives.ReadUInt32LittleEndian(w.AsSpan(blk + 20 + g * 32 + l));
                        var lo = new float[8]; var hi = new float[8];
                        for (int k = 0; k < 8; k++) { uint ww = k < 4 ? w0 : w1; lo[k] = Bfe(ww, 8 * (k % 4), 4); hi[k] = Bfe(ww, 8 * (k % 4) + 4, 4); }
                        int e = bi * 256 + e0;
                        for (int b = 0; b < B; b++)
                        {
                            float sL = lo[0] * xs[b][e], sH = hi[0] * xs[b][e + 32], xL = xs[b][e], xH = xs[b][e + 32];
                            for (int k = 1; k < 8; k++) { sL = MathF.FusedMultiplyAdd(lo[k], xs[b][e + k], sL); xL += xs[b][e + k]; sH = MathF.FusedMultiplyAdd(hi[k], xs[b][e + 32 + k], sH); xH += xs[b][e + 32 + k]; }
                            a[b] = MathF.FusedMultiplyAdd(ds1, sL, a[b]); a[b] = MathF.FusedMultiplyAdd(ndm1, xL, a[b]);
                            a[b] = MathF.FusedMultiplyAdd(ds2, sH, a[b]); a[b] = MathF.FusedMultiplyAdd(ndm2, xH, a[b]);
                        }
                    }
                    else
                    {
                        int blk = riga + bi * 210, nh = tt >> 3, l = (tt & 7) * 4;
                        float d = Hf(blk + 208);
                        int pql = blk + nh * 64 + l, pqh = blk + 128 + nh * 32 + l, psc = blk + 192 + nh * 8 + (l >> 4);
                        uint A = (uint)(w[pql] | w[pql + 1] << 8 | w[pql + 2] << 16 | w[pql + 3] << 24);
                        uint Bq = (uint)(w[pql + 32] | w[pql + 33] << 8 | w[pql + 34] << 16 | w[pql + 35] << 24);
                        uint H = (uint)(w[pqh] | w[pqh + 1] << 8 | w[pqh + 2] << 16 | w[pqh + 3] << 24);
                        var ds = new float[4]; for (int qq = 0; qq < 4; qq++) ds[qq] = d * (sbyte)w[psc + 2 * qq];
                        var q = new float[16];
                        for (int qq = 0; qq < 4; qq++)
                            for (int k = 0; k < 4; k++)
                            {
                                uint v = Bfe((qq & 1) == 1 ? Bq : A, 8 * k + (qq >= 2 ? 4 : 0), 4) | (Bfe(H, 8 * k + 2 * qq, 2) << 4);
                                q[qq * 4 + k] = (int)v - 32;
                            }
                        int e = bi * 256 + nh * 128 + l;
                        for (int b = 0; b < B; b++)
                            for (int qq = 0; qq < 4; qq++)
                            {
                                float sq = q[qq * 4] * xs[b][e + qq * 32];
                                for (int k = 1; k < 4; k++) sq = MathF.FusedMultiplyAdd(q[qq * 4 + k], xs[b][e + qq * 32 + k], sq);
                                a[b] = MathF.FusedMultiplyAdd(ds[qq], sq, a[b]);
                            }
                    }
                }
                for (int b = 0; b < B; b++) acc[b] += a[b];
            }
            for (int b = 0; b < B; b++) ys[b][r] = acc[b];
        }
        return ys;
    }

    /// Decodifica di una coppia di pesi (2i, 2i+1) fatta ESATTAMENTE come nel kernel mv_q (stessi indici, stesse
    /// operazioni, fma compresa): se coincide con MatriceQ.Riga, gli indici del kernel sono giusti.
    static (float, float) CoppiaSim(uint tipo, byte[] w, int o0, int i)
    {
        float Hf(int o) => (float)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(w.AsSpan(o)));
        switch (tipo)
        {
            case 1: return (Hf(o0 + i * 4), Hf(o0 + i * 4 + 2));
            case 8:
            {
                int b = o0 + (i >> 4) * 34, j = (i & 15) * 2; float d = Hf(b);
                return (d * (sbyte)w[b + 2 + j], d * (sbyte)w[b + 3 + j]);
            }
            case 12: case 13:
            {
                int sz = tipo == 12 ? 144 : 176, qs = tipo == 12 ? 16 : 48;
                int b = o0 + (i >> 7) * sz, j = (i & 127) * 2, g = j >> 6, h = (j >> 5) & 1, l = j & 31, idx = 2 * g + h;
                float d = Hf(b), dmin = Hf(b + 2);
                int A = w[b + idx + 4], B = w[b + idx + 8], C = w[b + idx];
                int sc = idx < 4 ? A & 63 : (B & 15) | ((C >> 6) << 4);
                int mn = idx < 4 ? B & 63 : (B >> 4) | ((A >> 6) << 4);
                int p = b + g * 32 + l + qs;
                int q0 = (w[p] >> (h * 4)) & 15, q1 = (w[p + 1] >> (h * 4)) & 15;
                if (tipo == 13) { q0 += ((w[b + l + 16] >> idx) & 1) << 4; q1 += ((w[b + l + 17] >> idx) & 1) << 4; }
                float a = d * sc, c = -(dmin * mn);
                return (MathF.FusedMultiplyAdd(a, q0, c), MathF.FusedMultiplyAdd(a, q1, c));
            }
            default: // 14, Q6_K
            {
                int b = o0 + (i >> 7) * 210, j = (i & 127) * 2, nh = j >> 7, qq = (j & 127) >> 5, l = j & 31;
                int pl = b + nh * 64 + l + 32 * (qq & 1), ph = b + 128 + nh * 32 + l, sh = (qq >> 1) * 4, s2 = 2 * qq;
                int q0 = (((w[pl] >> sh) & 15) | (((w[ph] >> s2) & 3) << 4)) - 32;
                int q1 = (((w[pl + 1] >> sh) & 15) | (((w[ph + 1] >> s2) & 3) << 4)) - 32;
                float a = Hf(b + 208) * (sbyte)w[b + 192 + nh * 8 + (l >> 4) + 2 * qq];
                return (a * q0, a * q1);
            }
        }
    }

    /// --provaformato <modello.ggufz>: (senza GPU) tempo e dimensione del formato veloce su un modello vero,
    /// e simulazione del kernel veloce su due matrici reali.
    public static int Formato(string path)
    {
        var m = Modello.Carica(path, 64, null, false);
        long vecchio = 0, nuovo = 0; var sw = System.Diagnostics.Stopwatch.StartNew();
        foreach (var (nome, w) in m.Pesi)
        {
            if (w is not MatriceZ mz) continue;
            var v = mz.PreparaGpuV();
            nuovo += v.Ew.LongLength * 4 + v.RowW.LongLength * 4 + 8192 + 131072 + (long)mz.Righe * mz.Colonne;
            vecchio += mz.Ex.Sum(e => (long)e.Length - 8) + (long)mz.Righe * (8 + 8 + 4) + 131072 + (long)mz.Righe * mz.Colonne;
        }
        Console.WriteLine($"Formato veloce preparato in {sw.Elapsed.TotalSeconds:N1} s · VRAM: vecchio {vecchio / 1073741824.0:N2} GB, veloce {nuovo / 1073741824.0:N2} GB");
        bool ok = true; var rnd = new Random(3);
        foreach (var nome in new[] { "blk.0.attn_q.weight", "blk.0.ffn_down.weight", "blk.20.ffn_up.weight" })
        {
            var mz = (MatriceZ)m.Pesi[nome];
            var xs = Casuali(rnd, 5, mz.Colonne); var yc = Modello.AllocNuovo(5, mz.Righe);
            Modello.MatMulCpu(mz, xs, yc);
            double e = Modello.ErrRel(yc, SimulaV(mz, xs));
            ok &= Esito(e < 1e-5, $"{nome}: simulazione kernel veloce, differenza {e:E1}");
        }
        return ok ? 0 : 2;
    }

    static bool Esito(bool ok, string testo) { Console.WriteLine($"   {(ok ? "✔" : "✘")} {testo}"); return ok; }

    static float[][] Casuali(Random rnd, int B, int n)
    {
        var xs = Modello.AllocNuovo(B, n);
        foreach (var x in xs) for (int i = 0; i < n; i++) x[i] = rnd.NextSingle() * 2 - 1;
        return xs;
    }

    /// Codice completo: esponente 126 → 1 bit, 125 → 2 bit, ... 112 → 15 bit, 111 → 15 bit.
    static (MatriceZ, ushort[]) CreaZFinta(Random rnd, int righe, int col, int blocco)
    {
        var lens = new byte[256];
        for (int l = 1; l <= 15; l++) lens[127 - l] = (byte)l;
        lens[111] = 15;
        var codici = Modello.Codici(lens);
        long n = (long)righe * col;
        var orig = new ushort[n];
        var ex = new List<byte[]>(); var sm = new List<byte[]>();
        for (long inizio = 0; inizio < n; inizio += blocco)
        {
            int cnt = (int)Math.Min(blocco, n - inizio);
            var s = new byte[cnt]; var bits = new List<byte>(); int acc = 0, nb = 0;
            for (int i = 0; i < cnt; i++)
            {
                int l = 1; while (l < 15 && rnd.Next(2) == 1) l++;
                int e = l < 15 ? 127 - l : (rnd.Next(2) == 0 ? 112 : 111);
                int sv = rnd.Next(256);
                s[i] = (byte)sv;
                orig[inizio + i] = (ushort)(((sv & 0x80) << 8) | (e << 7) | (sv & 0x7F));
                ulong c = codici[e];
                for (int b = lens[e] - 1; b >= 0; b--)
                {
                    acc = (acc << 1) | (int)((c >> b) & 1); nb++;
                    if (nb == 8) { bits.Add((byte)acc); acc = 0; nb = 0; }
                }
            }
            if (nb > 0) bits.Add((byte)(acc << (8 - nb)));
            bits.AddRange(new byte[8]);
            ex.Add(bits.ToArray()); sm.Add(s);
        }
        var mz = new MatriceZ { Righe = righe, Colonne = col, Tab = Modello.TabellaDecodifica(lens), Ex = ex.ToArray(), Sm = sm.ToArray() };
        mz.Indicizza(); mz.CreaMulti();
        return (mz, orig);
    }

    /// Copia fedele del kernel mv_zw (warp per riga, flussi intrecciati), eseguita sulla CPU.
    static float[][] SimulaV(MatriceZ mz, float[][] xs)
    {
        var v = mz.PreparaGpuV(); var sm = mz.SmTutto();
        int B = xs.Length, G = (B + 3) / 4, righe = mz.Righe, col = mz.Colonne, nw = col / 4;
        var hx = new float[G * 4 * col];
        for (int b = 0; b < B; b++) Array.Copy(xs[b], 0, hx, b * col, col);
        var ys = Modello.AllocNuovo(B, righe);
        for (int g = 0; g < G; g++)
            for (int r = 0; r < righe; r++)
            {
                var tot = new float[4];
                for (int l = 0; l < 32; l++)
                {
                    long ep = v.RowW[r] + l; ulong buf = 0; int nb = 0; var acc = new float[4];
                    for (int w = l; w < nw; w += 32)
                    {
                        uint s4 = BitConverter.ToUInt32(sm, (int)((long)r * col + w * 4));
                        for (int j = 0; j < 4; j++)
                        {
                            if (nb < 16) { buf |= (ulong)v.Ew[ep] << (32 - nb); ep += 32; nb += 32; }
                            uint ent = v.T12[(int)(buf >> 52)];
                            if (ent == 0) ent = mz.Tab[(int)(buf >> 48)];
                            int len = (int)(ent & 0xFF); buf <<= len; nb -= len;
                            uint e = ent >> 8, sv = (s4 >> (8 * j)) & 0xFF;
                            float wf = BitConverter.UInt32BitsToSingle(((sv & 0x80) << 24) | (e << 23) | ((sv & 0x7F) << 16));
                            for (int b = 0; b < 4; b++) acc[b] = MathF.FusedMultiplyAdd(wf, hx[(g * 4 + b) * col + w * 4 + j], acc[b]);
                        }
                    }
                    for (int b = 0; b < 4; b++) tot[b] += acc[b];
                }
                for (int b = 0; b < 4; b++) if (g * 4 + b < B) ys[g * 4 + b][r] = tot[b];
            }
        return ys;
    }

    /// Copia fedele del kernel mv_z, eseguita sulla CPU con gli stessi dati che vanno nella VRAM.
    static float[][] Simula(MatriceZ mz, float[][] xs)
    {
        var d = mz.PreparaGpu();
        int B = xs.Length, G = (B + 3) / 4, righe = mz.Righe, col = mz.Colonne;
        var hx = new float[G * 4 * col];
        for (int b = 0; b < B; b++) Array.Copy(xs[b], 0, hx, b * col, col);
        var y = new float[G * 4 * righe];
        for (int g = 0; g < G; g++)
            for (int r = 0; r < righe; r++)
            {
                ulong p = d.Start[r]; var acc = new float[4];
                for (uint c = 0; c < col; c += 4)
                {
                    if (c == d.Split[r]) p = d.After[r];
                    uint s4 = BitConverter.ToUInt32(d.Sm, (int)((long)r * col + c));
                    for (int j = 0; j < 4; j++)
                    {
                        int a = (int)((p >> 5) << 2);
                        uint hi = BinaryPrimitives.ReverseEndianness(BitConverter.ToUInt32(d.Ex, a));
                        uint lo = BinaryPrimitives.ReverseEndianness(BitConverter.ToUInt32(d.Ex, a + 4));
                        int sh = (int)(p & 31);
                        uint top = sh == 0 ? hi : (hi << sh) | (lo >> (32 - sh));
                        uint ent = mz.Tab[top >> 16];
                        p += ent & 0xFF;
                        uint e = ent >> 8, sv = (s4 >> (8 * j)) & 0xFF;
                        float w = BitConverter.UInt32BitsToSingle(((sv & 0x80) << 24) | (e << 23) | ((sv & 0x7F) << 16));
                        for (int b = 0; b < 4; b++) acc[b] = MathF.FusedMultiplyAdd(w, hx[(g * 4 + b) * col + c + j], acc[b]);
                    }
                }
                for (int b = 0; b < 4; b++) y[(g * 4 + b) * righe + r] = acc[b];
            }
        var ys = Modello.AllocNuovo(B, righe);
        for (int b = 0; b < B; b++) Array.Copy(y, b * righe, ys[b], 0, righe);
        return ys;
    }
}
