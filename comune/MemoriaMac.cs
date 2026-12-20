// MemoriaMac.cs — RAM del Mac (macOS) per i motori: totale e disponibile adesso.
// Una sola copia, collegata da tutti i motori e da GgufWeb: un cambiamento qui vale per tutti.
// Su Windows e Linux non fa niente (ritorna 0): lì la RAM si legge con GlobalMemoryStatusEx e /proc/meminfo.
using System.Runtime.InteropServices;

/// RAM del Mac: totale (sysctl hw.memsize) e disponibile adesso (pagine libere + inattive + speculative + eliminabili).
/// In più i tempi della CPU (per la barra CPU % di GgufWeb).
static class MemoriaMac
{
    const string Sys = "/usr/lib/libSystem.B.dylib";
    [DllImport(Sys)] static extern int sysctlbyname([MarshalAs(UnmanagedType.LPUTF8Str)] string nome, out long val, ref nint len, IntPtr nuovo, nint nuovoLen);
    [DllImport(Sys)] static extern uint mach_host_self();
    [DllImport(Sys)] static extern int host_statistics64(uint host, int tipo, int[] info, ref uint quanti);
    [DllImport(Sys)] static extern int host_statistics(uint host, int tipo, int[] info, ref uint quanti);

    static long Sysctl(string nome)
    {
        nint len = 8;
        return sysctlbyname(nome, out long v, ref len, IntPtr.Zero, 0) == 0 ? v : 0;
    }

    public static long Totale()
    {
        if (!OperatingSystem.IsMacOS()) return 0;
        try { return Sysctl("hw.memsize"); } catch { return 0; }
    }

    public static long Disponibile()
    {
        if (!OperatingSystem.IsMacOS()) return 0;
        try
        {
            long pagina = Sysctl("hw.pagesize"); if (pagina <= 0) pagina = 16384;
            var info = new int[64]; uint quanti = 38;   // HOST_VM_INFO64_COUNT
            if (host_statistics64(mach_host_self(), 4, info, ref quanti) != 0) return 0;   // 4 = HOST_VM_INFO64
            long libere = (uint)info[0], inattive = (uint)info[2], eliminabili = (uint)info[22], speculative = (uint)info[23];
            long lib = (libere + inattive + eliminabili + speculative) * pagina, tot = Totale();
            return lib > 0 && (tot == 0 || lib <= tot) ? lib : 0;
        }
        catch { return 0; }
    }

    /// Tempi della CPU dall'accensione (tutti i core): (libero, totale) in tick. (0, 0) se non si riesce.
    public static (long libero, long tot) TempiCpu()
    {
        if (!OperatingSystem.IsMacOS()) return (0, 0);
        try
        {
            var t = new int[8]; uint quanti = 4;   // HOST_CPU_LOAD_INFO_COUNT: user, system, idle, nice
            if (host_statistics(mach_host_self(), 3, t, ref quanti) != 0) return (0, 0);   // 3 = HOST_CPU_LOAD_INFO
            long user = (uint)t[0], sys = (uint)t[1], idle = (uint)t[2], nice = (uint)t[3];
            return (idle, user + sys + idle + nice);
        }
        catch { return (0, 0); }
    }
}
