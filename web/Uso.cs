// Uso.cs — consumo attuale di CPU, RAM e VRAM di tutto il PC, per le barre in cima alla pagina.
// Windows: GetSystemTimes / GlobalMemoryStatusEx. Ubuntu: /proc/stat e /proc/meminfo. Mac: MemoriaMac.cs. VRAM: nvidia-smi (c'è con i driver NVIDIA).
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;

static class Uso
{
    [StructLayout(LayoutKind.Sequential)]
    struct StatoMem { public uint Len, Load; public ulong TotPhys, AvailPhys, TotPage, AvailPage, TotVirt, AvailVirt, AvailExt; }
    [DllImport("kernel32.dll")] static extern bool GlobalMemoryStatusEx(ref StatoMem s);
    [DllImport("kernel32.dll")] static extern bool GetSystemTimes(out long idle, out long kernel, out long user);

    static readonly object lk = new();
    static long prevLibero, prevTot; static double? cpuUltima; static DateTime cpuQuando = DateTime.MinValue;
    static object[]? gpuUltima; static DateTime gpuQuando = DateTime.MinValue, gpuRiprova = DateTime.MinValue;

    public static object Leggi()
    {
        lock (lk)
        {
            var (ramTot, ramLib) = Ram();
            return new
            {
                cpu = Cpu(),
                ramUsataGB = Math.Round((ramTot - ramLib) / 1073741824.0, 1),
                ramTotGB = Math.Round(ramTot / 1073741824.0, 1),
                gpu = Gpu(),
            };
        }
    }

    /// Percentuale di CPU occupata (tutti i core) dall'ultima lettura.
    public static double? Cpu()
    {
        lock (lk)
        {
            if ((DateTime.UtcNow - cpuQuando).TotalSeconds < 0.9) return cpuUltima;
            cpuQuando = DateTime.UtcNow; cpuUltima = CpuOra(); return cpuUltima;
        }
    }

    static double? CpuOra()
    {
        long libero, tot;
        try
        {
            if (OperatingSystem.IsWindows())
            {
                if (!GetSystemTimes(out long idle, out long kernel, out long user)) return null;
                libero = idle; tot = kernel + user;   // kernel comprende già il tempo libero
            }
            else if (OperatingSystem.IsMacOS())
            {
                (libero, tot) = MemoriaMac.TempiCpu();
                if (tot <= 0) return null;
            }
            else
            {
                var p = File.ReadLines("/proc/stat").First().Split(' ', StringSplitOptions.RemoveEmptyEntries).Skip(1).Select(long.Parse).ToArray();
                libero = p[3] + (p.Length > 4 ? p[4] : 0); tot = p.Take(8).Sum();
            }
        }
        catch { return null; }
        long dl = libero - prevLibero, dt = tot - prevTot;
        bool primo = prevTot == 0;
        prevLibero = libero; prevTot = tot;
        if (primo || dt <= 0) return null;
        return Math.Round(Math.Clamp(100.0 * (dt - dl) / dt, 0, 100), 0);
    }

    public static (long tot, long lib) Ram()
    {
        try
        {
            if (OperatingSystem.IsWindows())
            {
                var s = new StatoMem { Len = (uint)Marshal.SizeOf<StatoMem>() };
                if (GlobalMemoryStatusEx(ref s)) return ((long)s.TotPhys, (long)s.AvailPhys);
            }
            else if (OperatingSystem.IsMacOS())
            {
                long tot = MemoriaMac.Totale();
                if (tot > 0) return (tot, MemoriaMac.Disponibile());
            }
            else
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
        return (0, 0);
    }

    /// VRAM usata/totale e uso della GPU per ogni scheda NVIDIA (null se non c'è nvidia-smi). Letta al massimo ogni 1,5 s.
    public static object[]? Gpu()
    {
        var ora = DateTime.UtcNow;
        if ((ora - gpuQuando).TotalSeconds < 1.5 || ora < gpuRiprova) return gpuUltima;
        gpuQuando = ora;
        try
        {
            // prima la richiesta completa; se questa versione di nvidia-smi non conosce un campo, quella base (nome, VRAM, uso)
            var l = Smi("name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit,pcie.link.gen.current,pcie.link.width.current,pcie.link.width.max,fan.speed");
            if (l.Count == 0) l = Smi("name,memory.used,memory.total,utilization.gpu");
            gpuUltima = l.Count > 0 ? l.ToArray() : null;
            if (gpuUltima == null) gpuRiprova = ora.AddSeconds(30);
        }
        catch { gpuUltima = null; gpuRiprova = ora.AddSeconds(30); }   // niente nvidia-smi: riprovo fra 30 s
        return gpuUltima;
    }

    static List<object> Smi(string campi)
    {
        var psi = new ProcessStartInfo("nvidia-smi", $"--query-gpu={campi} --format=csv,noheader,nounits")
        { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true };
        using var p = Process.Start(psi)!;
        string o = p.StandardOutput.ReadToEnd();
        if (!p.WaitForExit(3000)) { try { p.Kill(); } catch { } throw new Exception(); }
        var l = new List<object>();
        if (p.ExitCode != 0) return l;
        foreach (var riga in o.Split((char)10, StringSplitOptions.RemoveEmptyEntries))
        {
            var c = riga.Split(',').Select(x => x.Trim()).ToArray();
            if (c.Length < 4) continue;
            double D(string x) => double.TryParse(x, NumberStyles.Float, CultureInfo.InvariantCulture, out var v) ? v : 0;
            double? N(int i) => i < c.Length && double.TryParse(c[i], NumberStyles.Float, CultureInfo.InvariantCulture, out var v) ? v : null;   // [N/A] → null
            (double?, double?) pc;
            try { pc = Nvml.Pcie(l.Count); } catch { pc = (null, null); }   // NVML è facoltativa: se manca, solo niente traffico PCIe
            l.Add(new
            {
                nome = c[0], usataGB = Math.Round(D(c[1]) / 1024, 1), totGB = Math.Round(D(c[2]) / 1024, 1), perc = D(c[3]),
                temp = N(4), watt = N(5), wattMax = N(6), pcieGen = N(7), pcieLarg = N(8), pcieMax = N(9), ventola = N(10),
                pcieVersoGpuMB = pc.Item2, pcieDaGpuMB = pc.Item1,
            });
        }
        return l;
    }
}
