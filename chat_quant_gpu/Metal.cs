// Metal.cs — la GPU del Mac (chip Apple M1/M2/M3/M4) al posto del driver NVIDIA.
// Versione di GgufChatQGPU (quella di GgufChatGPU più i kernel dei quantizzati). GgufChat35GPU e GgufChatQwen4GPU
// usano comune/Metal.cs: da unire in una sola dopo una prova sul Mac.
//
// Gpu.cs chiama le funzioni del driver CUDA (cuMemAlloc, cuLaunchKernel, ...). Qui ci sono funzioni con gli STESSI
// nomi: su Windows e Linux passano al driver NVIDIA (nv_...), sul Mac fanno la stessa cosa con Metal. Così il motore
// e Gpu.cs restano quelli provati, cambia solo chi fa il lavoro.
// Sul Mac la memoria è unificata: CPU e GPU usano la stessa RAM, le "copie in VRAM" sono solo memcpy dentro la RAM
// e tutto il modello sta sulla GPU finché c'è posto (macOS lascia alla GPU circa il 70-75% della RAM).
// I kernel sono in Metal Shading Language (testo qui sotto): macOS li compila da solo all'avvio, niente Xcode.
// Si parla con Metal direttamente da C# tramite il runtime Objective-C (objc_msgSend): niente librerie da installare.
using System.Runtime.InteropServices;
using System.Text;

unsafe sealed partial class Gpu
{
    public static readonly bool Mac = OperatingSystem.IsMacOS();

    static int cuInit(uint f) => Mac ? Metallo.Avvia() : nv_cuInit(f);
    static int cuDeviceGetCount(out int n) { if (Mac) { n = 1; return 0; } return nv_cuDeviceGetCount(out n); }
    static int cuDeviceGet(out int d, int o) { if (Mac) { d = 0; return 0; } return nv_cuDeviceGet(out d, o); }
    static int cuDeviceGetName(byte* nome, int len, int dev)
    {
        if (!Mac) return nv_cuDeviceGetName(nome, len, dev);
        var b = Encoding.UTF8.GetBytes(Metallo.Nome);
        int n = Math.Min(b.Length, len - 1);
        for (int i = 0; i < n; i++) nome[i] = b[i];
        nome[n] = 0;
        return 0;
    }
    static int cuDeviceGetAttribute(out int v, int a, int dev) { if (Mac) { v = 0; return 1; } return nv_cuDeviceGetAttribute(out v, a, dev); }
    static int cuDevicePrimaryCtxRetain(out IntPtr ctx, int dev) { if (Mac) { ctx = 1; return 0; } return nv_cuDevicePrimaryCtxRetain(out ctx, dev); }
    static int cuCtxSetCurrent(IntPtr ctx) => Mac ? 0 : nv_cuCtxSetCurrent(ctx);
    static int cuMemGetInfo_v2(out nuint libera, out nuint totale)
    {
        if (!Mac) return nv_cuMemGetInfo_v2(out libera, out totale);
        var (l, t) = Metallo.Memoria();
        libera = (nuint)l; totale = (nuint)t;
        return 0;
    }
    static int cuMemAlloc_v2(out ulong p, nuint n) => Mac ? Metallo.Alloca(out p, (long)n) : nv_cuMemAlloc_v2(out p, n);
    static int cuMemFree_v2(ulong p) => Mac ? Metallo.Libera(p) : nv_cuMemFree_v2(p);
    static int cuMemcpyHtoD_v2(ulong dst, void* src, nuint n) => Mac ? Metallo.Scrivi(dst, src, (long)n) : nv_cuMemcpyHtoD_v2(dst, src, n);
    static int cuMemcpyDtoH_v2(void* dst, ulong src, nuint n) => Mac ? Metallo.Leggi(dst, src, (long)n) : nv_cuMemcpyDtoH_v2(dst, src, n);
    static int cuModuleLoadDataEx(out IntPtr mod, byte* img, uint nOpz, int* opz, void** val)
    {
        if (!Mac) return nv_cuModuleLoadDataEx(out mod, img, nOpz, opz, val);
        mod = 1;
        int r = Metallo.Compila(Marshal.PtrToStringUTF8((IntPtr)img) ?? "");
        if (r != 0)   // il testo dell'errore va nel log errori, come fa il driver NVIDIA
        {
            byte* log = null; long cap = 0;
            for (int i = 0; i < nOpz; i++) { if (opz[i] == 5) log = (byte*)val[i]; if (opz[i] == 6) cap = (long)val[i]; }
            if (log != null && cap > 1)
            {
                var b = Encoding.UTF8.GetBytes(Metallo.Errore);
                long n = Math.Min(b.Length, cap - 1);
                for (long i = 0; i < n; i++) log[i] = b[i];
                log[n] = 0;
            }
        }
        return r;
    }
    static int cuModuleGetFunction(out IntPtr f, IntPtr mod, byte* nome)
        => Mac ? Metallo.Funzione(out f, Marshal.PtrToStringUTF8((IntPtr)nome) ?? "") : nv_cuModuleGetFunction(out f, mod, nome);
    static int cuLaunchKernel(IntPtr f, uint gx, uint gy, uint gz, uint bx, uint by, uint bz, uint mem, IntPtr stream, void** par, void** extra)
        => Mac ? Metallo.Lancia(f, gx, gy, gz, bx, by, bz, par) : nv_cuLaunchKernel(f, gx, gy, gz, bx, by, bz, mem, stream, par, extra);
    static int cuGetErrorName(int e, out IntPtr testo)
    {
        if (!Mac) return nv_cuGetErrorName(e, out testo);
        testo = Metallo.ErroreAnsi();
        return 0;
    }
}

/// Metal da C#: dispositivo, memoria, compilazione dei kernel e lancio. Tutto passa da objc_msgSend.
/// Indirizzi "finti" per la memoria GPU: (numero del buffer << 36) + posizione dentro il buffer, così Gpu.cs può
/// sommare spostamenti ai puntatori come fa con CUDA (Vista, cache K/V per strato).
static unsafe class Metallo
{
    const string ObjC = "/usr/lib/libobjc.A.dylib";
    const string MetalFw = "/System/Library/Frameworks/Metal.framework/Metal";
    const int Sposta = 36;
    const ulong Maschera = (1UL << Sposta) - 1;

    [DllImport(ObjC)] static extern IntPtr objc_getClass([MarshalAs(UnmanagedType.LPUTF8Str)] string nome);
    [DllImport(ObjC)] static extern IntPtr sel_registerName([MarshalAs(UnmanagedType.LPUTF8Str)] string nome);
    [DllImport(ObjC)] static extern IntPtr objc_autoreleasePoolPush();
    [DllImport(ObjC)] static extern void objc_autoreleasePoolPop(IntPtr pool);
    [DllImport(ObjC, EntryPoint = "objc_msgSend")] static extern IntPtr Msg(IntPtr o, IntPtr s);
    [DllImport(ObjC, EntryPoint = "objc_msgSend")] static extern IntPtr Msg(IntPtr o, IntPtr s, IntPtr a);
    [DllImport(ObjC, EntryPoint = "objc_msgSend")] static extern IntPtr Msg(IntPtr o, IntPtr s, IntPtr a, IntPtr* err);
    [DllImport(ObjC, EntryPoint = "objc_msgSend")] static extern IntPtr Msg(IntPtr o, IntPtr s, IntPtr a, IntPtr b, IntPtr* err);
    [DllImport(ObjC, EntryPoint = "objc_msgSend")] static extern IntPtr Msg(IntPtr o, IntPtr s, nuint a, nuint b);
    [DllImport(ObjC, EntryPoint = "objc_msgSend")] static extern void Msg(IntPtr o, IntPtr s, IntPtr a, nuint b, nuint c);
    [DllImport(ObjC, EntryPoint = "objc_msgSend")] static extern void Msg(IntPtr o, IntPtr s, void* a, nuint b, nuint c);
    [DllImport(ObjC, EntryPoint = "objc_msgSend")] static extern void Msg(IntPtr o, IntPtr s, Dim a, Dim b);
    [DllImport(ObjC, EntryPoint = "objc_msgSend")] static extern IntPtr MsgS(IntPtr o, IntPtr s, byte* testo);
    [DllImport(ObjC, EntryPoint = "objc_msgSend")] static extern ulong MsgU(IntPtr o, IntPtr s);
    [DllImport(ObjC, EntryPoint = "objc_msgSend")] static extern IntPtr Msg(IntPtr o, IntPtr s, IntPtr a, nuint b, nuint c, IntPtr d);
    [DllImport(MetalFw)] static extern IntPtr MTLCreateSystemDefaultDevice();
    const string Sys = "/usr/lib/libSystem.B.dylib";
    [DllImport(Sys)] static extern IntPtr mmap(IntPtr addr, nuint len, int prot, int flags, int fd, long off);
    [DllImport(Sys)] static extern int munmap(IntPtr addr, nuint len);
    [DllImport(Sys)] static extern int mlock(IntPtr addr, nuint len);
    [DllImport(Sys)] static extern int munlock(IntPtr addr, nuint len);

    [StructLayout(LayoutKind.Sequential)] struct Dim { public nuint X, Y, Z; }

    static IntPtr Sel(string n) => sel_registerName(n);
    static readonly object blocco = new();
    static IntPtr dev, coda, lib;
    public static string Nome = "GPU Apple";
    public static string Errore = "";
    static readonly List<IntPtr> inCorso = new();                               // command buffer lanciati e non ancora finiti
    static readonly Dictionary<ulong, (IntPtr buf, IntPtr dati, long n)> buffer = new();
    static ulong prossimo = 1;
    static readonly Dictionary<ulong, (IntPtr mem, long len, bool bloccata)> mappe = new();   // memoria nostra dietro ogni buffer
    public static long Bloccati, NonBloccati;   // byte bloccati in RAM (mlock) e no
    static bool avvisato;
    static readonly List<(IntPtr pso, int puntatori, int tot)> funzioni = new();

    static int Sbaglio(string testo) { Errore = testo; return 999; }

    public static IntPtr ErroreAnsi() => Marshal.StringToHGlobalAnsi(Errore);   // pochi byte, solo quando c'è un errore

    static string Testo(IntPtr nsString) => nsString == IntPtr.Zero ? "" : Marshal.PtrToStringUTF8(Msg(nsString, Sel("UTF8String"))) ?? "";

    static IntPtr NSString(string s)
    {
        var b = Encoding.UTF8.GetBytes(s + "\0");
        fixed (byte* p = b) return MsgS(objc_getClass("NSString"), Sel("stringWithUTF8String:"), p);
    }

    static string TestoErrore(IntPtr err) => err == IntPtr.Zero ? "errore sconosciuto" : Testo(Msg(err, Sel("localizedDescription")));

    public static int Avvia()
    {
        lock (blocco)
        {
            if (dev != IntPtr.Zero) return 0;
            try { NativeLibrary.Load("/System/Library/Frameworks/Foundation.framework/Foundation"); } catch { }
            try { dev = MTLCreateSystemDefaultDevice(); }
            catch (Exception ex) { return Sbaglio("Metal non disponibile: " + ex.Message); }
            if (dev == IntPtr.Zero) return Sbaglio("nessuna GPU Metal trovata");
            var pool = objc_autoreleasePoolPush();
            try { Nome = Testo(Msg(dev, Sel("name"))) + " (Metal, memoria unificata)"; }
            finally { objc_autoreleasePoolPop(pool); }
            coda = Msg(dev, Sel("newCommandQueue"));
            if (coda == IntPtr.Zero) return Sbaglio("Metal: non riesco a creare la coda dei comandi");
            return 0;
        }
    }

    /// (libera, totale) per la GPU. Totale = quanto macOS consiglia di dare alla GPU; libera = quel totale meno
    /// quello che abbiamo già preso, ma mai più della RAM davvero disponibile adesso (la RAM è la stessa della CPU).
    public static (long libera, long totale) Memoria()
    {
        lock (blocco)
        {
            long tot = (long)MsgU(dev, Sel("recommendedMaxWorkingSetSize"));
            long usata = (long)MsgU(dev, Sel("currentAllocatedSize"));
            long lib = Math.Max(0, tot - usata);
            long ram = MemoriaMac.Disponibile();
            if (ram > 0) lib = Math.Min(lib, ram);
            return (lib, tot);
        }
    }

    /// La memoria la prendiamo noi (mmap) e la BLOCCHIAMO in RAM (mlock): così macOS, quando la memoria scarseggia
    /// (browser aperto...), non comprime e non manda su disco i pesi del modello (succedeva: da 0,36 a 1,71 s/token).
    /// Poi Metal la usa così com'è, senza copie (newBufferWithBytesNoCopy). Se macOS non lascia bloccare, si va avanti lo stesso.
    public static int Alloca(out ulong p, long n)
    {
        lock (blocco)
        {
            p = 0;
            long pag = Math.Max(16384, Environment.SystemPageSize);
            long len = (Math.Max(n, 16) + pag - 1) / pag * pag;
            IntPtr mem = mmap(IntPtr.Zero, (nuint)len, 3, 0x0002 | 0x1000, -1, 0);   // PROT_READ|WRITE, MAP_PRIVATE|MAP_ANON
            if (mem == IntPtr.Zero || mem == (IntPtr)(-1))
                return Sbaglio($"OUT_OF_MEMORY: macOS non dà {n / 1048576.0:N0} MB (memoria unificata finita)");
            bool bloccata = mlock(mem, (nuint)len) == 0;
            if (bloccata) Bloccati += len;
            else
            {
                NonBloccati += len;
                if (!avvisato && NonBloccati > 256L << 20)
                {
                    avvisato = true;
                    Console.WriteLine($"\n  attenzione: macOS non lascia bloccare in RAM altra memoria (bloccati {Bloccati / 1073741824.0:N1} GB, fuori {NonBloccati / 1048576.0:N0} MB): " +
                                      "il resto, se la memoria finisce, può essere compresso e la chat rallenta.");
                }
            }
            var b = Msg(dev, Sel("newBufferWithBytesNoCopy:length:options:deallocator:"), mem, (nuint)len, 0, IntPtr.Zero);   // 0 = condivisa CPU+GPU
            if (b == IntPtr.Zero)
            {
                if (bloccata) { munlock(mem, (nuint)len); Bloccati -= len; } else NonBloccati -= len;
                munmap(mem, (nuint)len);
                return Sbaglio($"OUT_OF_MEMORY: Metal non dà {n / 1048576.0:N0} MB (memoria unificata finita)");
            }
            p = prossimo++ << Sposta;
            buffer[p] = (b, mem, n);
            mappe[p] = (mem, len, bloccata);
            return 0;
        }
    }

    public static int Libera(ulong p)
    {
        lock (blocco)
        {
            Aspetta();
            if (!buffer.Remove(p, out var b)) return Sbaglio("Metal: buffer da liberare sconosciuto");
            Msg(b.buf, Sel("release"));
            if (mappe.Remove(p, out var m))
            {
                if (m.bloccata) { munlock(m.mem, (nuint)m.len); Bloccati -= m.len; } else NonBloccati -= m.len;
                munmap(m.mem, (nuint)m.len);
            }
            return 0;
        }
    }

    static bool Trova(ulong p, long n, out (IntPtr buf, IntPtr dati, long n) b, out long off)
    {
        off = (long)(p & Maschera);
        if (!buffer.TryGetValue(p & ~Maschera, out b)) return false;
        return off >= 0 && off + n <= b.n;
    }

    public static int Scrivi(ulong dst, void* src, long n)
    {
        lock (blocco)
        {
            int r = Aspetta(); if (r != 0) return r;
            if (!Trova(dst, n, out var b, out long off)) return Sbaglio("Metal: scrittura fuori dal buffer");
            Buffer.MemoryCopy(src, (byte*)b.dati + off, n, n);
            return 0;
        }
    }

    public static int Leggi(void* dst, ulong src, long n)
    {
        lock (blocco)
        {
            int r = Aspetta(); if (r != 0) return r;
            if (!Trova(src, n, out var b, out long off)) return Sbaglio("Metal: lettura fuori dal buffer");
            Buffer.MemoryCopy((byte*)b.dati + off, dst, n, n);
            return 0;
        }
    }

    /// Aspetta che la GPU abbia finito tutto quello che è stato lanciato.
    static int Aspetta()
    {
        string? err = null;
        foreach (var cb in inCorso)
        {
            Msg(cb, Sel("waitUntilCompleted"));
            if ((long)MsgU(cb, Sel("status")) == 5 && err == null)   // 5 = MTLCommandBufferStatusError
            {
                var pool = objc_autoreleasePoolPush();
                try { err = "Metal: la GPU si è fermata con un errore: " + TestoErrore(Msg(cb, Sel("error"))); }
                finally { objc_autoreleasePoolPop(pool); }
            }
            Msg(cb, Sel("release"));
        }
        inCorso.Clear();
        return err == null ? 0 : Sbaglio(err);
    }

    public static int Compila(string sorgente)
    {
        lock (blocco)
        {
            if (lib != IntPtr.Zero) return 0;
            var pool = objc_autoreleasePoolPush();
            try
            {
                IntPtr err = IntPtr.Zero;
                lib = Msg(dev, Sel("newLibraryWithSource:options:error:"), NSString(sorgente), IntPtr.Zero, &err);
                if (lib == IntPtr.Zero) return Sbaglio("Metal non compila i kernel: " + TestoErrore(err));
                return 0;
            }
            finally { objc_autoreleasePoolPop(pool); }
        }
    }

    // parametri di ogni kernel: i primi sono puntatori (buffer), gli altri numeri da 4 byte; e i thread che servono
    static readonly Dictionary<string, (int puntatori, int tot, int thread)> firme = new()
    {
        ["mv_bf16"] = (3, 5, 256), ["mv_z"] = (8, 10, 128), ["mv_zw"] = (7, 9, 256), ["att"] = (5, 11, 256),
        ["mv_bf16_1"] = (3, 5, 256), ["mv_zw1"] = (7, 9, 256),   // stessi parametri, 1 token solo
        ["mv_q"] = (3, 7, 256), ["mv_q1"] = (3, 7, 256),          // quantizzati e F16 (GgufChatQGPU)
        ["rmsnorm"] = (3, 5, 256), ["qkrope"] = (3, 6, 128), ["kvscrivi"] = (4, 6, 256), ["silu"] = (2, 3, 256), ["somma"] = (2, 3, 256),   // tutto sulla GPU
    };

    public static int Funzione(out IntPtr f, string nome)
    {
        lock (blocco)
        {
            f = IntPtr.Zero;
            if (!firme.TryGetValue(nome, out var firma)) return Sbaglio("Metal: kernel sconosciuto " + nome);
            var pool = objc_autoreleasePoolPush();
            try
            {
                var fn = Msg(lib, Sel("newFunctionWithName:"), NSString(nome));
                if (fn == IntPtr.Zero) return Sbaglio("Metal: manca il kernel " + nome);
                IntPtr err = IntPtr.Zero;
                var pso = Msg(dev, Sel("newComputePipelineStateWithFunction:error:"), fn, &err);
                Msg(fn, Sel("release"));
                if (pso == IntPtr.Zero) return Sbaglio($"Metal: kernel {nome}: " + TestoErrore(err));
                long larg = (long)MsgU(pso, Sel("threadExecutionWidth"));
                long max = (long)MsgU(pso, Sel("maxTotalThreadsPerThreadgroup"));
                if (larg != 32) return Sbaglio($"Metal: la GPU lavora a gruppi di {larg} thread, i kernel vogliono 32 (serve un Mac con chip Apple M1 o successivo)");
                if (max < firma.thread) return Sbaglio($"Metal: kernel {nome}: massimo {max} thread per gruppo, ne servono {firma.thread}");
                funzioni.Add((pso, firma.puntatori, firma.tot));
                f = funzioni.Count;   // 1, 2, 3... (0 = nessuna)
                return 0;
            }
            finally { objc_autoreleasePoolPop(pool); }
        }
    }

    public static int Lancia(IntPtr f, uint gx, uint gy, uint gz, uint bx, uint by, uint bz, void** par)
    {
        lock (blocco)
        {
            int i0 = (int)f - 1;
            if (i0 < 0 || i0 >= funzioni.Count) return Sbaglio("Metal: kernel sconosciuto");
            var (pso, np, tot) = funzioni[i0];
            var pool = objc_autoreleasePoolPush();
            try
            {
                var cb = Msg(coda, Sel("commandBuffer"));
                if (cb == IntPtr.Zero) return Sbaglio("Metal: non riesco a creare un command buffer");
                var enc = Msg(cb, Sel("computeCommandEncoder"));
                Msg(enc, Sel("setComputePipelineState:"), pso);
                var setBuf = Sel("setBuffer:offset:atIndex:"); var setByt = Sel("setBytes:length:atIndex:");
                for (int i = 0; i < tot; i++)
                {
                    if (i < np)
                    {
                        ulong p = *(ulong*)par[i];
                        if (!Trova(p, 0, out var b, out long off)) { Msg(enc, Sel("endEncoding")); return Sbaglio($"Metal: parametro {i} non è un buffer GPU"); }
                        Msg(enc, setBuf, b.buf, (nuint)off, (nuint)i);
                    }
                    else Msg(enc, setByt, par[i], 4, (nuint)i);
                }
                Msg(enc, Sel("dispatchThreadgroups:threadsPerThreadgroup:"), new Dim { X = gx, Y = gy, Z = gz }, new Dim { X = bx, Y = by, Z = bz });
                Msg(enc, Sel("endEncoding"));
                Msg(cb, Sel("retain"));
                Msg(cb, Sel("commit"));
                inCorso.Add(cb);
                return 0;
            }
            finally { objc_autoreleasePoolPop(pool); }
        }
    }

    // =================================================================================================
    /// I kernel in Metal Shading Language. Stessi parametri, stessa griglia e stesso risultato dei kernel PTX:
    ///  mv_bf16: un simdgroup (32 thread) per riga, 2 pesi BF16 per lettura, somma con simd_sum; 4 token per gruppo.
    ///  mv_z:    un thread per riga, decodifica Huffman degli esponenti della sua riga (formato "semplice").
    ///  mv_zw:   formato "veloce": un simdgroup per riga, ogni thread ha il suo flusso di esponenti (intrecciati a 32).
    ///           (provata una tabella multi-simbolo da 10 bit: sull'M4 più lenta, 304 ms contro 280 → tolta)
    ///  mv_bf16_1, mv_zw1: come sopra ma per 1 token solo (in chat la risposta va a 1 token per volta: niente
    ///           3 token di zeri letti e moltiplicati per niente).
    ///  att:     attenzione di una testa per un token: punteggi, softmax, somma pesata di V (K e V in FP16).
    ///  mv_q, mv_q1: pesi quantizzati (Q8_0, Q4_K, Q5_K, Q6_K) e F16, come i kernel PTX: un simdgroup per riga,
    ///           ogni thread decodifica la coppia di pesi 2i, 2i+1 direttamente dai blocchi del file.
    public const string Sorgente = @"
#include <metal_stdlib>
using namespace metal;

kernel void mv_bf16(device const uint* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]],
                    constant uint& righe [[buffer(3)]], constant uint& col [[buffer(4)]],
                    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint ln [[thread_index_in_simdgroup]])
{
    uint r = tg.x * 8 + sg;
    if (r >= righe) return;
    uint m = col >> 1;
    device const uint* w = W + (ulong)r * m;
    device const float2* x0 = (device const float2*)(X + (ulong)tg.y * 4 * col);
    device const float2* x1 = x0 + m; device const float2* x2 = x1 + m; device const float2* x3 = x2 + m;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint i = ln; i < m; i += 32)
    {
        uint p = w[i];
        float w0 = as_type<float>(p << 16), w1 = as_type<float>(p & 0xFFFF0000u);
        float2 v;
        v = x0[i]; a0 = fma(w0, v.x, a0); a0 = fma(w1, v.y, a0);
        v = x1[i]; a1 = fma(w0, v.x, a1); a1 = fma(w1, v.y, a1);
        v = x2[i]; a2 = fma(w0, v.x, a2); a2 = fma(w1, v.y, a2);
        v = x3[i]; a3 = fma(w0, v.x, a3); a3 = fma(w1, v.y, a3);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (ln == 0)
    {
        ulong o = (ulong)tg.y * 4 * righe + r;
        Y[o] = a0; Y[o + righe] = a1; Y[o + 2 * righe] = a2; Y[o + 3 * righe] = a3;
    }
}

static inline uint giro(uint v) { return (v << 24) | ((v & 0xFF00u) << 8) | ((v >> 8) & 0xFF00u) | (v >> 24); }

kernel void mv_z(device const ushort* Tab [[buffer(0)]], device const uchar* Ex [[buffer(1)]], device const uchar* Sm [[buffer(2)]],
                 device const ulong* Start [[buffer(3)]], device const uint* Split [[buffer(4)]], device const ulong* After [[buffer(5)]],
                 device const float* X [[buffer(6)]], device float* Y [[buffer(7)]],
                 constant uint& righe [[buffer(8)]], constant uint& col [[buffer(9)]],
                 uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint3 nt [[threads_per_threadgroup]])
{
    uint r = tg.x * nt.x + tid;
    if (r >= righe) return;
    ulong p = Start[r]; uint split = Split[r];
    device const float* x = X + (ulong)tg.y * 4 * col;
    device const uint* sm = (device const uint*)(Sm + (ulong)r * col);
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint c = 0; c < col; c += 4)
    {
        if (c == split) p = After[r];
        uint s4 = sm[c >> 2];
        for (uint j = 0; j < 4; j++)
        {
            device const uint* q = (device const uint*)(Ex + ((p >> 5) << 2));
            uint hi = giro(q[0]), lo = giro(q[1]);
            uint sh = (uint)(p & 31);
            uint top = sh == 0 ? hi : (hi << sh) | (lo >> (32 - sh));
            uint ent = Tab[top >> 16];
            p += ent & 0xFF;
            uint e = ent >> 8, sv = (s4 >> (8 * j)) & 0xFF;
            float wf = as_type<float>(((sv & 0x80u) << 24) | (e << 23) | ((sv & 0x7Fu) << 16));
            uint k = c + j;
            a0 = fma(wf, x[k], a0); a1 = fma(wf, x[col + k], a1); a2 = fma(wf, x[2 * col + k], a2); a3 = fma(wf, x[3 * col + k], a3);
        }
    }
    ulong o = (ulong)tg.y * 4 * righe + r;
    Y[o] = a0; Y[o + righe] = a1; Y[o + 2 * righe] = a2; Y[o + 3 * righe] = a3;
}

kernel void mv_zw(device const ushort* Tab [[buffer(0)]], device const ushort* T12 [[buffer(1)]], device const uint* Ew [[buffer(2)]],
                  device const uint* RowW [[buffer(3)]], device const uchar* Sm [[buffer(4)]],
                  device const float* X [[buffer(5)]], device float* Y [[buffer(6)]],
                  constant uint& righe [[buffer(7)]], constant uint& col [[buffer(8)]],
                  uint3 tg [[threadgroup_position_in_grid]], uint3 ng [[threadgroups_per_grid]],
                  uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint ln [[thread_index_in_simdgroup]])
{
    threadgroup ushort t12[4096];
    for (uint i = tid; i < 4096; i += 256) t12[i] = T12[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nw = col >> 2;
    device const float4* x0 = (device const float4*)(X + (ulong)tg.y * 4 * col);
    device const float4* x1 = x0 + nw; device const float4* x2 = x1 + nw; device const float4* x3 = x2 + nw;
    for (uint r = tg.x * 8 + sg; r < righe; r += ng.x * 8)
    {
        // flusso di bit in due parole da 32 bit (hi = i primi 32 bit, lo = i successivi): la GPU Apple non ha
        // operazioni a 64 bit e le simulerebbe con più istruzioni. Stessa decodifica del kernel PTX.
        device const uint* ew = Ew + RowW[r] + ln;
        uint hi = 0, lo = 0, nb = 0;
        device const uint* sm = (device const uint*)(Sm + (ulong)r * col);
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (uint w = ln; w < nw; w += 32)
        {
            uint s4 = sm[w];
            float4 v0 = x0[w], v1 = x1[w], v2 = x2[w], v3 = x3[w];
            for (uint j = 0; j < 4; j++)
            {
                if (nb < 16)   // i bit validi (meno di 16) sono tutti in cima a hi e lo è 0: la parola nuova va subito dopo
                {
                    uint p = *ew; ew += 32;
                    hi |= p >> nb; lo = (p << (31 - nb)) << 1; nb += 32;
                }
                uint ent = t12[hi >> 20];
                if (ent == 0) ent = Tab[hi >> 16];
                uint len = ent & 0xFF;   // da 1 a 15 bit
                hi = (hi << len) | (lo >> (32 - len)); lo <<= len; nb -= len;
                uint e = ent >> 8, sv = (s4 >> (8 * j)) & 0xFF;
                float wf = as_type<float>(((sv & 0x80u) << 24) | (e << 23) | ((sv & 0x7Fu) << 16));
                a0 = fma(wf, v0[j], a0); a1 = fma(wf, v1[j], a1); a2 = fma(wf, v2[j], a2); a3 = fma(wf, v3[j], a3);
            }
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (ln == 0)
        {
            ulong o = (ulong)tg.y * 4 * righe + r;
            Y[o] = a0; Y[o + righe] = a1; Y[o + 2 * righe] = a2; Y[o + 3 * righe] = a3;
        }
    }
}

// ---- versioni da 1 token (stessi parametri e stessa griglia con y = 1): solo il token 0 di X e di Y
kernel void mv_bf16_1(device const uint* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]],
                      constant uint& righe [[buffer(3)]], constant uint& col [[buffer(4)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint ln [[thread_index_in_simdgroup]])
{
    uint r = tg.x * 8 + sg;
    if (r >= righe) return;
    uint m = col >> 1;
    device const uint* w = W + (ulong)r * m;
    device const float2* x0 = (device const float2*)X;
    float a0 = 0;
    for (uint i = ln; i < m; i += 32)
    {
        uint p = w[i]; float2 v = x0[i];
        a0 = fma(as_type<float>(p << 16), v.x, a0); a0 = fma(as_type<float>(p & 0xFFFF0000u), v.y, a0);
    }
    a0 = simd_sum(a0);
    if (ln == 0) Y[r] = a0;
}

kernel void mv_zw1(device const ushort* Tab [[buffer(0)]], device const ushort* T12 [[buffer(1)]], device const uint* Ew [[buffer(2)]],
                   device const uint* RowW [[buffer(3)]], device const uchar* Sm [[buffer(4)]],
                   device const float* X [[buffer(5)]], device float* Y [[buffer(6)]],
                   constant uint& righe [[buffer(7)]], constant uint& col [[buffer(8)]],
                   uint3 tg [[threadgroup_position_in_grid]], uint3 ng [[threadgroups_per_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint ln [[thread_index_in_simdgroup]])
{
    threadgroup ushort t12[4096];
    for (uint i = tid; i < 4096; i += 256) t12[i] = T12[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nw = col >> 2;
    device const float4* x0 = (device const float4*)X;
    for (uint r = tg.x * 8 + sg; r < righe; r += ng.x * 8)
    {
        device const uint* ew = Ew + RowW[r] + ln;
        uint hi = 0, lo = 0, nb = 0;
        device const uint* sm = (device const uint*)(Sm + (ulong)r * col);
        float a0 = 0;
        for (uint w = ln; w < nw; w += 32)
        {
            uint s4 = sm[w];
            float4 v0 = x0[w];
            for (uint j = 0; j < 4; j++)
            {
                if (nb < 16)
                {
                    uint p = *ew; ew += 32;
                    hi |= p >> nb; lo = (p << (31 - nb)) << 1; nb += 32;
                }
                uint ent = t12[hi >> 20];
                if (ent == 0) ent = Tab[hi >> 16];
                uint len = ent & 0xFF;
                hi = (hi << len) | (lo >> (32 - len)); lo <<= len; nb -= len;
                uint e = ent >> 8, sv = (s4 >> (8 * j)) & 0xFF;
                a0 = fma(as_type<float>(((sv & 0x80u) << 24) | (e << 23) | ((sv & 0x7Fu) << 16)), v0[j], a0);
            }
        }
        a0 = simd_sum(a0);
        if (ln == 0) Y[r] = a0;
    }
}

// griglia: x = testa, y = token del gruppo; 256 thread. S = appunti [token][testa][ctx].
// ---- pesi quantizzati e F16: stesse formule di MatriceQ.Riga (CPU) e del kernel PTX mv_q
static inline float hf(device const uchar* p) { return float(as_type<half>(*(device const ushort*)p)); }

static inline float2 coppia(uint tipo, device const uchar* w, uint i)
{
    uint e = i * 2;
    if (tipo == 1) { device const ushort* h = (device const ushort*)w; return float2(float(as_type<half>(h[e])), float(as_type<half>(h[e + 1]))); }
    if (tipo == 8)
    {
        device const uchar* b = w + (e >> 5) * 34; float d = hf(b); uint j = e & 31;
        return float2(d * float((char)b[2 + j]), d * float((char)b[3 + j]));
    }
    if (tipo == 12 || tipo == 13)
    {
        device const uchar* b = w + (e >> 8) * (tipo == 12 ? 144u : 176u);
        uint j = e & 255, g = j >> 6, h = (j >> 5) & 1, l = j & 31, idx = 2 * g + h;
        float d = hf(b), dmin = hf(b + 2);
        uint A = b[idx + 4], B = b[idx + 8], C = b[idx];
        uint sc = idx < 4 ? (A & 63) : ((B & 15) | ((C >> 6) << 4));
        uint mn = idx < 4 ? (B & 63) : ((B >> 4) | ((A >> 6) << 4));
        device const uchar* q = b + (tipo == 12 ? 16 : 48) + g * 32 + l;
        uint q0 = (q[0] >> (h * 4)) & 15, q1 = (q[1] >> (h * 4)) & 15;
        if (tipo == 13) { q0 += ((b[16 + l] >> idx) & 1) << 4; q1 += ((b[17 + l] >> idx) & 1) << 4; }
        float a = d * float(sc), c = -(dmin * float(mn));
        return float2(fma(a, float(q0), c), fma(a, float(q1), c));
    }
    // 14: Q6_K
    device const uchar* b = w + (e >> 8) * 210;
    uint j = e & 255, nh = j >> 7, qq = (j & 127) >> 5, l = j & 31, sh = (qq >> 1) * 4, s2 = 2 * qq;
    device const uchar* ql = b + nh * 64 + l + 32 * (qq & 1); device const uchar* qh = b + 128 + nh * 32 + l;
    int q0 = int(((ql[0] >> sh) & 15) | (((qh[0] >> s2) & 3) << 4)) - 32;
    int q1 = int(((ql[1] >> sh) & 15) | (((qh[1] >> s2) & 3) << 4)) - 32;
    float a = hf(b + 208) * float((char)b[192 + nh * 8 + (l >> 4) + 2 * qq]);
    return float2(a * float(q0), a * float(q1));
}

// Q4_K e Q6_K VELOCI (come i PTX): 16 thread per blocco da 256 pesi, 2 blocchi per giro; ogni thread 16 pesi,
// scale e minimi una volta per blocco. a[] = somme parziali dei primi NT token (X = token 0 del gruppo, passo col).
template<int NT>
static inline void blocchi_q4k(device const uchar* w, uint nb, uint ln, device const float* X, uint col, thread float* a)
{
    uint t = ln & 15, g = t >> 2, l = (t & 3) * 8, j = 2 * g; bool basso = g < 2;
    for (uint b0 = ln >> 4; b0 < nb; b0 += 4)   // 2 blocchi per giro (come i PTX): più letture in volo
    #pragma unroll
    for (uint u = 0; u < 2; u++)
    {
        uint bi = b0 + u * 2; if (bi >= nb) break;
        device const uchar* b = w + bi * 144;
        float d = hf(b), dmin = hf(b + 2);
        uint A1 = b[4 + j], A2 = b[5 + j], B1 = b[8 + j], B2 = b[9 + j], C1 = b[j], C2 = b[j + 1];
        float ds1 = d * float(basso ? (A1 & 63) : ((B1 & 15) | ((C1 >> 6) << 4)));
        float nm1 = -(dmin * float(basso ? (B1 & 63) : ((B1 >> 4) | ((A1 >> 6) << 4))));
        float ds2 = d * float(basso ? (A2 & 63) : ((B2 & 15) | ((C2 >> 6) << 4)));
        float nm2 = -(dmin * float(basso ? (B2 & 63) : ((B2 >> 4) | ((A2 >> 6) << 4))));
        uint2 qw = *(device const uint2*)(b + 16 + g * 32 + l);
        float lo[8], hi[8];
        for (int k = 0; k < 8; k++) { uint v = (k < 4 ? qw.x : qw.y) >> (8 * (k & 3)); lo[k] = float(v & 15); hi[k] = float((v >> 4) & 15); }
        uint e = bi * 256 + g * 64 + l;
        for (int tk = 0; tk < NT; tk++)
        {
            device const float* x = X + (ulong)tk * col + e;
            float sL = 0, xL = 0, sH = 0, xH = 0;
            for (int k = 0; k < 8; k++) { sL = fma(lo[k], x[k], sL); xL += x[k]; sH = fma(hi[k], x[32 + k], sH); xH += x[32 + k]; }
            a[tk] = fma(ds1, sL, a[tk]); a[tk] = fma(nm1, xL, a[tk]); a[tk] = fma(ds2, sH, a[tk]); a[tk] = fma(nm2, xH, a[tk]);
        }
    }
}

// Q8_0 VELOCE: 2 thread per blocco da 32 pesi (16 ciascuno), 16 blocchi per giro; d una volta sola sulla somma
template<int NT>
static inline void blocchi_q8(device const uchar* w, uint nb, uint ln, device const float* X, uint col, thread float* a)
{
    uint h = ln & 1;
    for (uint b0 = ln >> 1; b0 < nb; b0 += 32)   // 2 blocchi per giro (come i PTX): più letture in volo
    #pragma unroll
    for (uint u = 0; u < 2; u++)
    {
        uint bi = b0 + u * 16; if (bi >= nb) break;
        device const uchar* b = w + bi * 34;
        float d = hf(b);
        device const char* qb = (device const char*)(b + 2 + h * 16);
        float q[16];
        for (int k = 0; k < 16; k++) q[k] = float(qb[k]);
        uint e = bi * 32 + h * 16;
        for (int tk = 0; tk < NT; tk++)
        {
            device const float* x = X + (ulong)tk * col + e;
            float s0 = q[0] * x[0], s1 = q[1] * x[1];
            for (int k = 2; k < 16; k += 2) { s0 = fma(q[k], x[k], s0); s1 = fma(q[k + 1], x[k + 1], s1); }
            a[tk] = fma(d, s0 + s1, a[tk]);
        }
    }
}

template<int NT>
static inline void blocchi_q6k(device const uchar* w, uint nb, uint ln, device const float* X, uint col, thread float* a)
{
    uint t = ln & 15, nh = t >> 3, l = (t & 7) * 4;
    for (uint b0 = ln >> 4; b0 < nb; b0 += 4)   // 2 blocchi per giro (come i PTX): più letture in volo
    #pragma unroll
    for (uint u = 0; u < 2; u++)
    {
        uint bi = b0 + u * 2; if (bi >= nb) break;
        device const uchar* b = w + bi * 210;
        float d = hf(b + 208);
        device const uchar* ql = b + nh * 64 + l; device const uchar* qh = b + 128 + nh * 32 + l;
        device const char* sc = (device const char*)(b + 192 + nh * 8 + (l >> 4));
        float ds[4] = { d * float(sc[0]), d * float(sc[2]), d * float(sc[4]), d * float(sc[6]) };
        float q[16];
        for (int k = 0; k < 4; k++)
        {
            uint A = ql[k], B = ql[32 + k], H = qh[k];
            q[k]      = float(int((A & 15) | ((H & 3) << 4)) - 32);
            q[4 + k]  = float(int((B & 15) | (((H >> 2) & 3) << 4)) - 32);
            q[8 + k]  = float(int((A >> 4) | (((H >> 4) & 3) << 4)) - 32);
            q[12 + k] = float(int((B >> 4) | (((H >> 6) & 3) << 4)) - 32);
        }
        uint e = bi * 256 + nh * 128 + l;
        for (int tk = 0; tk < NT; tk++)
        {
            device const float* x = X + (ulong)tk * col + e;
            for (int qq = 0; qq < 4; qq++)
            {
                float s = q[qq * 4] * x[qq * 32];
                for (int k = 1; k < 4; k++) s = fma(q[qq * 4 + k], x[qq * 32 + k], s);
                a[tk] = fma(ds[qq], s, a[tk]);
            }
        }
    }
}

kernel void mv_q(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]],
                 constant uint& righe [[buffer(3)]], constant uint& col [[buffer(4)]], constant uint& tipo [[buffer(5)]],
                 constant uint& bpr [[buffer(6)]],
                 uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                 uint ln [[thread_index_in_simdgroup]])
{
    uint r = tg.x * 8 + sg;
    if (r >= righe) return;
    uint m = col >> 1;
    device const uchar* w = W + (ulong)r * bpr;
    device const float2* x0 = (device const float2*)(X + (ulong)tg.y * 4 * col);
    device const float2* x1 = x0 + m; device const float2* x2 = x1 + m; device const float2* x3 = x2 + m;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (tipo == 8 || tipo == 12 || tipo == 14)
    {
        float a[4] = { 0, 0, 0, 0 };
        if (tipo == 8) blocchi_q8<4>(w, col >> 5, ln, X + (ulong)tg.y * 4 * col, col, a);
        else if (tipo == 12) blocchi_q4k<4>(w, col >> 8, ln, X + (ulong)tg.y * 4 * col, col, a);
        else blocchi_q6k<4>(w, col >> 8, ln, X + (ulong)tg.y * 4 * col, col, a);
        a0 = a[0]; a1 = a[1]; a2 = a[2]; a3 = a[3];
    }
    else for (uint i = ln; i < m; i += 32)
    {
        float2 p = coppia(tipo, w, i), v;
        v = x0[i]; a0 = fma(p.x, v.x, a0); a0 = fma(p.y, v.y, a0);
        v = x1[i]; a1 = fma(p.x, v.x, a1); a1 = fma(p.y, v.y, a1);
        v = x2[i]; a2 = fma(p.x, v.x, a2); a2 = fma(p.y, v.y, a2);
        v = x3[i]; a3 = fma(p.x, v.x, a3); a3 = fma(p.y, v.y, a3);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (ln == 0)
    {
        ulong o = (ulong)tg.y * 4 * righe + r;
        Y[o] = a0; Y[o + righe] = a1; Y[o + 2 * righe] = a2; Y[o + 3 * righe] = a3;
    }
}

kernel void mv_q1(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]],
                  constant uint& righe [[buffer(3)]], constant uint& col [[buffer(4)]], constant uint& tipo [[buffer(5)]],
                  constant uint& bpr [[buffer(6)]],
                  uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint ln [[thread_index_in_simdgroup]])
{
    uint r = tg.x * 8 + sg;
    if (r >= righe) return;
    uint m = col >> 1;
    device const uchar* w = W + (ulong)r * bpr;
    device const float2* x0 = (device const float2*)X;
    float a0 = 0;
    if (tipo == 8 || tipo == 12 || tipo == 14)
    {
        float a[1] = { 0 };
        if (tipo == 8) blocchi_q8<1>(w, col >> 5, ln, X, col, a);
        else if (tipo == 12) blocchi_q4k<1>(w, col >> 8, ln, X, col, a); else blocchi_q6k<1>(w, col >> 8, ln, X, col, a);
        a0 = a[0];
    }
    else for (uint i = ln; i < m; i += 32)
    {
        float2 p = coppia(tipo, w, i), v = x0[i];
        a0 = fma(p.x, v.x, a0); a0 = fma(p.y, v.y, a0);
    }
    a0 = simd_sum(a0);
    if (ln == 0) Y[r] = a0;
}

kernel void att(device const float* Q [[buffer(0)]], device const half* K [[buffer(1)]], device const half* V [[buffer(2)]],
                device float* S [[buffer(3)]], device float* O [[buffer(4)]],
                constant uint& pos0 [[buffer(5)]], constant uint& nteste [[buffer(6)]], constant uint& grp [[buffer(7)]],
                constant uint& kv [[buffer(8)]], constant uint& cx [[buffer(9)]], constant float& scala [[buffer(10)]],
                uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]])
{
    threadgroup float q[128];
    threadgroup float red[8];
    threadgroup float part[256];
    uint h = tg.x, b = tg.y, n = pos0 + b + 1, kvh = h / grp;
    ulong riga = (ulong)b * nteste + h;
    if (tid < 128) q[tid] = Q[riga * 128 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* s = S + riga * cx;
    device const half* k0 = K + kvh * 128;
    device const half* v0 = V + kvh * 128;

    float mx = -INFINITY;
    for (uint t = sg; t < n; t += 8)
    {
        device const half* k = k0 + (ulong)t * kv;
        float d = 0;
        for (uint i = ln; i < 128; i += 32) d = fma(q[i], (float)k[i], d);
        d = simd_sum(d) * scala;
        if (ln == 0) s[t] = d;
        mx = max(mx, d);
    }
    if (ln == 0) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    mx = red[0];
    for (uint i = 1; i < 8; i++) mx = max(mx, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float somma = 0;
    for (uint t = tid; t < n; t += 256) { float e = precise::exp(s[t] - mx); s[t] = e; somma += e; }
    somma = simd_sum(somma);
    if (ln == 0) red[sg] = somma;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    float tot = 0;
    for (uint i = 0; i < 8; i++) tot += red[i];

    uint i = tid & 127;
    float o = 0;
    for (uint t = tid >> 7; t < n; t += 2) o = fma(s[t], (float)v0[(ulong)t * kv + i], o);
    part[tid] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) O[riga * 128 + tid] = (part[tid] + part[tid + 128]) / tot;
}
// ---- calcolo TUTTO sulla GPU (come i kernel PTX rmsnorm, qkrope, kvscrivi, silu, somma)
kernel void rmsnorm(device const float* X [[buffer(0)]], device const float* W [[buffer(1)]], device float* Y [[buffer(2)]],
                    constant uint& n [[buffer(3)]], constant float& eps [[buffer(4)]],
                    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]])
{
    threadgroup float red[8];
    device const float* x = X + (ulong)tg.x * n; device float* y = Y + (ulong)tg.x * n;
    float s = 0;
    for (uint i = tid; i < n; i += 256) s = fma(x[i], x[i], s);
    s = simd_sum(s);
    if (ln == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = red[0]; for (uint w = 1; w < 8; w++) s += red[w];
    float inv = 1.0f / sqrt(s / (float)n + eps);
    for (uint i = tid; i < n; i += 256) y[i] = x[i] * inv * W[i];
}

kernel void qkrope(device float* Bf [[buffer(0)]], device const float* W [[buffer(1)]], device const float* T [[buffer(2)]],
                   constant uint& pos0 [[buffer(3)]], constant uint& passo [[buffer(4)]], constant float& eps [[buffer(5)]],
                   uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]])
{
    threadgroup float v[128];
    threadgroup float red[4];
    device float* r = Bf + (ulong)tg.y * passo + tg.x * 128;
    float a = r[tid];
    float s = simd_sum(a * a);
    if (ln == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = red[0] + red[1] + red[2] + red[3];
    float inv = 1.0f / sqrt(s / 128.0f + eps);
    v[tid] = a * inv * W[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 64) return;
    device const float* t = T + (ulong)(pos0 + tg.y) * 128;
    float c = t[tid], sn = t[tid + 64], x0 = v[tid], x1 = v[tid + 64];
    r[tid] = x0 * c - x1 * sn; r[tid + 64] = x0 * sn + x1 * c;
}

kernel void kvscrivi(device const float* K [[buffer(0)]], device const float* V [[buffer(1)]],
                     device half* DK [[buffer(2)]], device half* DV [[buffer(3)]],
                     constant uint& n [[buffer(4)]], constant uint& off [[buffer(5)]], uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    DK[(ulong)off + i] = (half)K[i]; DV[(ulong)off + i] = (half)V[i];
}

kernel void silu(device float* G [[buffer(0)]], device const float* U [[buffer(1)]], constant uint& n [[buffer(2)]],
                 uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float a = G[i]; G[i] = a / (1.0f + exp(-a)) * U[i];
}

kernel void somma(device float* X [[buffer(0)]], device const float* Y [[buffer(1)]], constant uint& n [[buffer(2)]],
                  uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    X[i] = X[i] + Y[i];
}
";
}
