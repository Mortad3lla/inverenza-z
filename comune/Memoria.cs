// Memoria.cs — RAM del PC per i motori: totale e disponibile adesso (Windows, Linux e Mac).
// Una sola copia per tutti i motori (prima era ripetuta in ognuno). Sul Mac usa MemoriaMac.cs.
using System.Runtime.InteropServices;

/// RAM del PC: totale e disponibile (Windows, Linux e Mac).
static class Memoria
{
    [StructLayout(LayoutKind.Sequential)]
    struct Stato { public uint Len, Load; public ulong TotPhys, AvailPhys, TotPage, AvailPage, TotVirt, AvailVirt, AvailExt; }
    [DllImport("kernel32.dll")] static extern bool GlobalMemoryStatusEx(ref Stato s);

    static (long tot, long lib) Leggi()
    {
        try
        {
            if (OperatingSystem.IsWindows())
            {
                var s = new Stato { Len = (uint)Marshal.SizeOf<Stato>() };
                if (GlobalMemoryStatusEx(ref s)) return ((long)s.TotPhys, (long)s.AvailPhys);
            }
            else if (OperatingSystem.IsMacOS())
            {
                long tot = MemoriaMac.Totale(), lib = MemoriaMac.Disponibile();
                if (tot > 0) return (tot, lib > 0 ? lib : tot / 2);
            }
            else if (File.Exists("/proc/meminfo"))
            {
                long tot = 0, lib = 0;
                foreach (var r in File.ReadLines("/proc/meminfo"))
                {
                    var p = r.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                    if (p.Length < 2) continue;
                    if (p[0] == "MemTotal:") tot = long.Parse(p[1]) * 1024;
                    if (p[0] == "MemAvailable:") lib = long.Parse(p[1]) * 1024;
                }
                if (tot > 0) return (tot, lib);
            }
        }
        catch { }
        long t = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
        return (t, t / 2);
    }
    public static long Totale() => Leggi().tot;
    public static long Disponibile() => Leggi().lib;
}
