// Prestazioni.cs — memoria di lavoro riusata (Arena) e misura dei tempi per parte (--tempi).
// Una sola copia, collegata da tutti i motori: un cambiamento qui vale per tutti.
/// Memoria di lavoro riusata da una passata all'altra: Prendi(n) dà un float[n] azzerato, Reset() rende riusabili tutti.
/// Chi chiama Reset() deve essere sicuro che nessuno usi più gli array presi prima.
static class Arena
{
    public static bool Attiva = true;
    static readonly Dictionary<int, List<float[]>> pool = new();
    static readonly Dictionary<int, int> usati = new();
    public static float[] Prendi(int n)
    {
        if (!Attiva) return new float[n];
        lock (pool)
        {
            if (!pool.TryGetValue(n, out var l)) pool[n] = l = new();
            int u = usati.GetValueOrDefault(n);
            usati[n] = u + 1;
            if (u < l.Count) { Array.Clear(l[u]); return l[u]; }
            var a = new float[n]; l.Add(a); return a;
        }
    }
    public static void Reset() { lock (pool) usati.Clear(); }
}

/// Misura dei tempi per parte (opzione --tempi): somma i secondi di ogni fase e li stampa.
static class Tempi
{
    public static bool Attivo;
    static readonly Dictionary<string, long> somme = new();
    static long allocati = GC.GetTotalAllocatedBytes();
    public static long Ora() => Attivo ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
    public static long Segna(string nome, long da)
    {
        if (!Attivo) return 0;
        long ora = System.Diagnostics.Stopwatch.GetTimestamp();
        lock (somme) somme[nome] = somme.GetValueOrDefault(nome) + (ora - da);
        return ora;
    }
    public static void Stampa(string titolo, double totale)
    {
        if (!Attivo) return;
        Console.WriteLine();
        Console.WriteLine($"  --- tempi {titolo} (totale {totale:N1} s) ---");
        foreach (var (k, v) in somme.OrderByDescending(x => x.Value))
        {
            double sec = v / (double)System.Diagnostics.Stopwatch.Frequency;
            Console.WriteLine($"    {k,-30} {sec,8:N2} s  {100 * sec / Math.Max(totale, 1e-9),5:N1}%");
        }
        long ora = GC.GetTotalAllocatedBytes();
        Console.WriteLine($"    memoria nuova chiesta: {(ora - allocati) / 1073741824.0:N2} GB · arena {(Arena.Attiva ? "attiva" : "spenta")}");
        allocati = ora;
        Console.WriteLine($"    pulizia memoria (GC): {GC.GetTotalPauseDuration().TotalSeconds:N2} s in pausa · raccolte gen0/1/2 {GC.CollectionCount(0)}/{GC.CollectionCount(1)}/{GC.CollectionCount(2)}");
        Console.WriteLine($"    CPU: {Environment.ProcessorCount} thread · vettori da {System.Numerics.Vector<float>.Count} float · AVX2 {System.Runtime.Intrinsics.X86.Avx2.IsSupported} · AVX-512 {System.Runtime.Intrinsics.X86.Avx512F.IsSupported} · GC server {System.Runtime.GCSettings.IsServerGC}");
        somme.Clear();
    }
}

/// Riga dei tempi dopo ogni risposta, uguale in tutti i motori: secondi per token e token al secondo effettivi
/// (token diviso tempo misurato, non arrotondati), per il prompt e per la risposta.
static class RigaTempi
{
    public static string Testo(int tokPrompt, double secPrompt, int generati, double secGen, int pos, int ctx) =>
        $"[prompt {tokPrompt} token in {secPrompt:N1} s ({Velocita(tokPrompt, secPrompt)}) · risposta {generati} token in {secGen:N1} s = " +
        $"{(generati > 0 ? secGen / generati : 0):N2} s/token ({Velocita(generati, secGen)}) · contesto {pos}/{ctx}]";

    public static string Velocita(int token, double sec) => token > 0 && sec > 0 ? $"{token / sec:N1} token/s" : "- token/s";
}
