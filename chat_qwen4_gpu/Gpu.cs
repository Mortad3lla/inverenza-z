// Gpu.cs — parte GPU di GgufChatQwen4GPU: copia della classe Gpu e dei kernel PTX di GgufChatGPU (già provati sulla RTX 3060),
// più Vista(): le righe r0..r0+nr di una matrice già in VRAM (serve per i singoli esperti dentro i tensori MoE).
// Parla DIRETTAMENTE con il driver NVIDIA (libcuda.so.1 su Ubuntu, nvcuda.dll su Windows) tramite la CUDA driver API.
// I kernel sono in PTX (l'"assembly" delle GPU NVIDIA) scritti a mano qui sotto: il driver li compila al volo
// per la scheda presente. Niente CUDA Toolkit, niente NuGet, niente da installare.
#pragma warning disable CS0649   // ZSemplice / AttCpu: opzioni di GgufChatGPU che qui non si usano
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
    public static bool AttCpu;      // --attcpu: attenzione sulla CPU come prima   // --zsemplice: vecchio kernel compresso (un thread per riga)
    public string Nome = "";
    int nSM = 16;
    public long BytePesi, Libera;
    readonly IntPtr ctx, fBf, fZ, fZw, fAtt, fBf1, fZw1;   // ...1: versioni da 1 token (PTX e Metal)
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

    public GpuMatrice CaricaZ(MatriceZ m) => CaricaZ(m, ZSemplice);

    /// Una parte delle righe (r0..r0+nr−1) senza copiare niente: solo i puntatori spostati.
    public static GpuMatrice Vista(GpuMatrice g, long r0, int nr)
    {
        if (!g.Z) return new GpuMatrice { Righe = nr, Colonne = g.Colonne, W = g.W + (ulong)(r0 * g.Colonne * 2) };
        if (!g.V) throw new Exception("vista non disponibile per il kernel compresso semplice");
        return new GpuMatrice
        {
            Z = true, V = true, Righe = nr, Colonne = g.Colonne, Tab = g.Tab, T12 = g.T12, Ew = g.Ew,
            RowW = g.RowW + (ulong)(r0 * 4), Sm = g.Sm + (ulong)(r0 * g.Colonne),
        };
    }

    /// VRAM libera adesso (byte).
    public long LiberaOra()
    {
        Ok(cuCtxSetCurrent(ctx), "contesto GPU");
        Ok(cuMemGetInfo_v2(out nuint libera, out _), "memoria GPU");
        return (long)libera;
    }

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

    /// Lancia la moltiplicazione con X e Y già nella memoria della GPU (pY: almeno 4·⌈B/4⌉ righe). Non aspetta.
    internal void Lancia(GpuMatrice g, ulong pX, ulong pY, int B)
    {
        int G = (B + 3) / 4, righe = g.Righe, col = g.Colonne;
        uint nr = (uint)righe, nc = (uint)col;
        if (!g.Z)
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
