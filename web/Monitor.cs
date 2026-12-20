// Monitor.cs — dati del PC per la dashboard "Monitor" della pagina: CPU, RAM, disco, GPU (uso, VRAM, temperatura, watt, PCIe).
// Disco: Windows con i contatori di sistema (pdh.dll), Ubuntu con /proc/diskstats. Traffico PCIe: libreria NVML del driver NVIDIA.
// Tutto facoltativo: se una cosa non si può leggere arriva null e la pagina scrive "—".
using System.Reflection;
using System.Runtime.InteropServices;

static class Cruscotto
{
    public static object Leggi()
    {
        var (tot, lib) = Uso.Ram();
        var (let, scr) = Disco.MBs();
        return new
        {
            cpu = Uso.Cpu(), thread = Environment.ProcessorCount,
            ramUsataGB = Math.Round((tot - lib) / 1073741824.0, 1), ramTotGB = Math.Round(tot / 1073741824.0, 1),
            discoLetturaMB = let, discoScritturaMB = scr,
            gpu = Uso.Gpu(),
        };
    }
}

/// Velocità di lettura e scrittura di tutti i dischi, in MB/s, dall'ultima chiamata.
static class Disco
{
    static readonly object lk = new();
    static long prevL, prevS; static DateTime prevQ = DateTime.MinValue;
    static (double?, double?) ultimo;
    static IntPtr query, cL, cS; static bool pdhPronto, pdhRotto;

    [StructLayout(LayoutKind.Explicit)] struct Valore { [FieldOffset(0)] public uint Stato; [FieldOffset(8)] public double D; }
    [DllImport("pdh.dll", CharSet = CharSet.Unicode)] static extern uint PdhOpenQueryW(string? src, IntPtr user, out IntPtr q);
    [DllImport("pdh.dll", CharSet = CharSet.Unicode)] static extern uint PdhAddEnglishCounterW(IntPtr q, string path, IntPtr user, out IntPtr c);
    [DllImport("pdh.dll")] static extern uint PdhCollectQueryData(IntPtr q);
    [DllImport("pdh.dll")] static extern uint PdhGetFormattedCounterValue(IntPtr c, uint fmt, IntPtr tipo, out Valore v);

    public static (double?, double?) MBs()
    {
        lock (lk)
        {
            if ((DateTime.UtcNow - prevQ).TotalSeconds < 0.9) return ultimo;
            try { ultimo = OperatingSystem.IsWindows() ? Windows() : Linux(); } catch { ultimo = (null, null); }
            return ultimo;
        }
    }

    static (double?, double?) Windows()
    {
        if (pdhRotto) return (null, null);
        if (!pdhPronto)
        {
            if (PdhOpenQueryW(null, IntPtr.Zero, out query) != 0
                || PdhAddEnglishCounterW(query, @"\PhysicalDisk(_Total)\Disk Read Bytes/sec", IntPtr.Zero, out cL) != 0
                || PdhAddEnglishCounterW(query, @"\PhysicalDisk(_Total)\Disk Write Bytes/sec", IntPtr.Zero, out cS) != 0)
            { pdhRotto = true; return (null, null); }
            PdhCollectQueryData(query); pdhPronto = true; prevQ = DateTime.UtcNow;
            return (null, null);   // i contatori "al secondo" servono due letture
        }
        PdhCollectQueryData(query); prevQ = DateTime.UtcNow;
        const uint Double = 0x00000200;
        double? M(IntPtr c) => PdhGetFormattedCounterValue(c, Double, IntPtr.Zero, out var v) == 0 ? Math.Round(v.D / 1048576.0, 1) : null;
        return (M(cL), M(cS));
    }

    static (double?, double?) Linux()
    {
        long l = 0, s = 0;
        foreach (var r in File.ReadLines("/proc/diskstats"))
        {
            var p = r.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (p.Length < 10) continue;
            string n = p[2];
            // solo i dischi interi (sda, nvme0n1, vda, mmcblk0): niente partizioni, loop, ram, dm
            if (n.StartsWith("loop") || n.StartsWith("ram") || n.StartsWith("dm-") || n.StartsWith("zram")) continue;
            if (System.Text.RegularExpressions.Regex.IsMatch(n, @"^(sd|vd|hd|xvd)[a-z]+\d+$|^(nvme\d+n\d+|mmcblk\d+)p\d+$")) continue;
            l += long.Parse(p[5]); s += long.Parse(p[9]);   // settori da 512 byte letti / scritti
        }
        var ora = DateTime.UtcNow; double dt = (ora - prevQ).TotalSeconds;
        bool primo = prevQ == DateTime.MinValue;
        long dl = l - prevL, ds = s - prevS; prevL = l; prevS = s; prevQ = ora;
        if (primo || dt <= 0) return (null, null);
        return (Math.Round(dl * 512 / dt / 1048576.0, 1), Math.Round(ds * 512 / dt / 1048576.0, 1));
    }
}

/// Traffico PCIe della GPU (MB/s verso la GPU e dalla GPU) con la libreria NVML del driver NVIDIA.
static class Nvml
{
    static bool pronto, rotto;
    static readonly object lk = new();

    static Nvml()
    {
        NativeLibrary.SetDllImportResolver(typeof(Nvml).Assembly, (nome, asm, dove) =>
        {
            if (nome != "nvml") return IntPtr.Zero;
            var prova = OperatingSystem.IsWindows()
                ? new[] { "nvml.dll", Path.Combine(Environment.SystemDirectory, "nvml.dll"), @"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll" }
                : new[] { "libnvidia-ml.so.1", "libnvidia-ml.so" };
            foreach (var p in prova) if (NativeLibrary.TryLoad(p, out var h)) return h;
            return IntPtr.Zero;
        });
    }

    [DllImport("nvml")] static extern int nvmlInit_v2();
    [DllImport("nvml")] static extern int nvmlDeviceGetHandleByIndex_v2(uint i, out IntPtr dev);
    [DllImport("nvml")] static extern int nvmlDeviceGetPcieThroughput(IntPtr dev, int contatore, out uint kbs);   // 0 = dalla GPU (TX), 1 = verso la GPU (RX)

    public static (double? tx, double? rx) Pcie(int indice)
    {
        lock (lk)
        {
            if (rotto) return (null, null);
            try
            {
                if (!pronto) { if (nvmlInit_v2() != 0) { rotto = true; return (null, null); } pronto = true; }
                if (nvmlDeviceGetHandleByIndex_v2((uint)indice, out var d) != 0) return (null, null);
                double? Leggi(int c) => nvmlDeviceGetPcieThroughput(d, c, out var kb) == 0 ? Math.Round(kb / 1024.0, 0) : null;
                return (Leggi(0), Leggi(1));
            }
            catch { rotto = true; return (null, null); }   // libreria NVML assente o vecchia
        }
    }
}
