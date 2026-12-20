// GgufChat35GPU — come GgufChat35 (modelli "qwen35": Qwen3.5 / 3.6 / 3.8 densi) ma le moltiplicazioni dei pesi
// vanno sulla GPU NVIDIA finché c'è VRAM; quello che non ci sta resta in RAM e lo fa la CPU (modo misto).
// La GPU lavora solo con pesi BF16 o .ggufz; F16 e quantizzati restano sulla CPU. La parte GPU è tutta in Gpu.cs.
// Programma SEPARATO: GgufChat35, GgufChat, GgufChatQ e GgufChatGPU non cambiano.
// Legge il modello anche diviso in più file (-00001-of-00002...), in BF16, compresso .ggufz (GgufZip), F16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K.
//
// Uso:  GgufChat35GPU <modello.gguf|modello.ggufz> [--prompt "testo"] [--max 512] [--temp 0.7] [--ctx N (senza: automatico)] [--pensa] [--forza]
//                     [--cpu] [--vram 8] [--controlla] [--misto] [--gpufinta]
//       con tutte le matrici in VRAM il token va TUTTO sulla GPU (Modello35Gpu.cs); --misto = calcolo di prima.
//       per i modelli divisi si indica la PRIMA parte (...-00001-of-0000N.gguf).
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Buffers.Binary;
using System.Numerics;

Versione.Controlla(args);
Console.OutputEncoding = Encoding.UTF8;
Console.InputEncoding = Encoding.UTF8;

int ripeti = 1;
string? percorso = null, promptUnico = null;
int ctx = 0, maxTok = 512; float temp = 0.7f; bool pensa = false, forza = false, logitUno = false, soloCpu = false, controlla = false; double vramMax = 1e9; string? logitIds = null;
string? confronta = null; int pezzi = -1;   // prova --confronta (Confronta.cs)
var op = new Opzioni(args, "GgufChat35GPU");
while (op.Prossima())
    switch (op.Nome)
    {
        case "--prompt": promptUnico = op.Testo(); break;
        case "--salva": Confronta.Salva = op.Testo(); break;           // con --confronta: scrive anche i nostri logit (formato llama.cpp)
        case "--confronta": confronta = op.Testo(); break;            // prova: confronto con llama.cpp (file di --kl-divergence-base)
        case "--pezzi": pezzi = op.Intero(); break;          // con --confronta: quanti pezzi di testo al massimo
        case "--tempi": Tempi.Attivo = true; break;                  // tempo di ogni parte del calcolo
        case "--noarena": Arena.Attiva = false; break;               // prova: array di lavoro nuovi a ogni passata (come prima)
        case "--ripeti": ripeti = op.Intero(); break;       // prova di velocità: lo stesso --prompt N volte nello stesso processo
        case "--max": maxTok = op.Intero(); break;
        case "--temp": temp = op.Decimale(); break;
        case "--ctx": ctx = op.Intero(); break;
        case "--pensa": pensa = true; break;
        case "--forza": forza = true; break;
        case "--cpu": soloCpu = true; break;                                                         // niente GPU
        case "--vram": vramMax = op.DecimaleDoppio(); break;        // GB massimi di VRAM da usare
        case "--controlla": controlla = true; break;                                                 // GPU contro CPU su ogni matrice
        case "--misto": Gpu.Misto = true; break;                                                     // solo le matrici sulla GPU, il resto sulla CPU (come prima)
        case "--gpufinta": Modello35.Finta = true; break;                                            // prova: percorso tutto-GPU con le operazioni fatte dalla CPU
        case "--logit": logitIds = op.Testo(); logitUno = false; break;     // prova: logit di una sequenza di id (tutti insieme)
        case "--logit1": logitIds = op.Testo(); logitUno = true; break;     // prova: idem, un token alla volta
        default: if (op.Posizionale()) percorso = op.Nome; break;
    }
if (percorso == null)
{
    Console.WriteLine("Uso: GgufChat35GPU <modello.gguf|modello.ggufz> [--prompt \"testo\"] [--max 512] [--temp 0.7] [--ctx N (senza: automatico)] [--pensa] [--forza] [--cpu] [--vram GB] [--controlla]");
    Console.WriteLine("     [--misto] norme, DeltaNet, attenzione e somme sulla CPU come prima (di solito, con tutto in VRAM, il token va TUTTO sulla GPU)");
    Console.WriteLine("     per i modelli divisi indica la prima parte (...-00001-of-0000N.gguf)");
    return 1;
}
if (!File.Exists(percorso)) { Console.WriteLine("File non trovato: " + Path.GetFullPath(percorso)); Console.WriteLine("Controlla il percorso (maiuscole/minuscole contano su Ubuntu)."); return 1; }

Gpu? gpu = null;
if (!soloCpu)
{
    try { gpu = new Gpu(); }
    catch (Exception ex) { Console.WriteLine("GPU non disponibile, uso solo la CPU: " + ex.Message); }
}

Modello35 m;
try
{
    long dim = Modello35.DimensioneTotale(percorso);
    long ram = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
    Console.WriteLine($"Modello {dim / 1073741824.0:N1} GB · RAM del PC {ram / 1073741824.0:N1} GB");
    long vramUsabile = gpu == null ? 0 : (long)Math.Min(Math.Max(0, gpu.Libera - Modello35.RiservaVram), vramMax * 1073741824.0);
    if (dim - vramUsabile > ram * 0.92 && !forza)
    {
        Console.WriteLine("La RAM non basta: il modello sta tutto in memoria. Usa un file più piccolo (compresso .ggufz o quantizzato)");
        Console.WriteLine("oppure aggiungi --forza per provare lo stesso.");
        return 1;
    }
    var swc = Stopwatch.StartNew();
    m = Modello35.Carica(percorso, ctx, gpu, vramMax, controlla);
    ctx = m.Ctx;
    Console.WriteLine($"Pronto in {swc.Elapsed.TotalSeconds:N0} s.  Pesi: RAM {m.BytePesi / 1073741824.0:N2} GB" +
                      (gpu != null ? $" + VRAM {gpu.BytePesi / 1073741824.0:N2} GB ({m.QuotaGpu:P0} del calcolo sulla GPU)" : "") +
                      $" ({(m.Compresso ? "COMPRESSI" : m.Formato)})");
    if (controlla) { bool okT = m.ControllaTutto(); return m.ErroriControllo == 0 && okT ? 0 : 2; }
}
catch (Exception ex) { Console.WriteLine(); Console.WriteLine("ERRORE: " + ex.Message); return 1; }

if (logitIds != null)
{
    var ids = logitIds.Split(',').Select(int.Parse).ToArray();
    float[] lg = Array.Empty<float>();
    if (logitUno) for (int i = 0; i < ids.Length; i++) lg = m.Avanti(new[] { ids[i] }, i);
    else lg = m.Avanti(ids, 0);
    Console.WriteLine("LOGIT " + string.Join(" ", lg.Select(v => v.ToString("R", CultureInfo.InvariantCulture))));
    return 0;
}

if (confronta != null)
    return Confronta.Esegui(confronta, pezzi, ctx, tx => m.Tok.Codifica(tx), m.Tok.Controllo, (tk, da) =>
    {
        m.Azzera(); m.LogitRighe.Clear(); m.LogitDa = da;
        for (int i = 0; i < tk.Length; i += m.Blocco) m.Avanti(tk.Skip(i).Take(m.Blocco).ToArray(), i);
        m.LogitDa = int.MaxValue; return m.LogitRighe;
    });

var rnd = new Random();
int pos = 0; int? inSospeso = null;
string suffissoAssistente = pensa ? "<think>\n" : "<think>\n\n</think>\n\n";

while (true)
{
    string? msg = promptUnico;
    if (msg == null)
    {
        Console.Write("\nTu: ");
        msg = Console.ReadLine();
        if (msg == null || msg.Trim() is "esci" or "exit") break;
        if (msg.Trim() == "") continue;
    }
    else Console.WriteLine($"\nTu: {msg}");

    var testo = (pos == 0 ? "" : "\n") + $"<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n{suffissoAssistente}";
    var toks = new List<int>();
    if (inSospeso is int s) toks.Add(s);
    toks.AddRange(m.Tok.Codifica(testo));
    if (pos + toks.Count >= ctx) { Console.WriteLine("(contesto pieno: riavvia il programma)"); break; }

    var sw = Stopwatch.StartNew();
    float[] logits = Array.Empty<float>();
    for (int i = 0; i < toks.Count; i += m.Blocco)
    {
        var parte = toks.Skip(i).Take(m.Blocco).ToArray();
        logits = m.Avanti(parte, pos); pos += parte.Length;
    }
    double secPrompt = sw.Elapsed.TotalSeconds;
    Tempi.Stampa("lettura del prompt", secPrompt);
    Console.Write("Qwen: ");
    sw.Restart(); int generati = 0; inSospeso = null;
    m.Tok.Reset();
    while (generati < maxTok && pos < ctx)
    {
        int id = Campiona(logits, temp, rnd);
        if (m.Fine.Contains(id)) { inSospeso = id; break; }
        Console.Write(m.Tok.Decodifica(id));
        generati++;
        logits = m.Avanti(new[] { id }, pos); pos++;
    }
    double secGen = sw.Elapsed.TotalSeconds;
    Tempi.Stampa("scrittura", secGen);
    Console.WriteLine("\n  " + RigaTempi.Testo(toks.Count, secPrompt, generati, secGen, pos, ctx));
    if (promptUnico != null && --ripeti > 0)
    {
        // stessa domanda da capo, nello stesso processo (pesi già collegati in memoria)
        m.Azzera(); pos = 0; inSospeso = null;
        Console.WriteLine();
        Console.WriteLine($"(di nuovo da capo, ne mancano {ripeti})");
        continue;
    }
    if (promptUnico != null) break;
}
return 0;

static int Campiona(float[] lg, float temp, Random rnd)
{
    if (temp <= 0) { int b = 0; for (int i = 1; i < lg.Length; i++) if (lg[i] > lg[b]) b = i; return b; }
    const int K = 20; const float TopP = 0.8f;
    var idx = new int[K]; var val = new float[K]; Array.Fill(val, float.NegativeInfinity);
    for (int i = 0; i < lg.Length; i++)
    {
        float v = lg[i]; if (v <= val[K - 1]) continue;
        int j = K - 1; while (j > 0 && val[j - 1] < v) { val[j] = val[j - 1]; idx[j] = idx[j - 1]; j--; }
        val[j] = v; idx[j] = i;
    }
    var p = new double[K]; double sum = 0;
    for (int i = 0; i < K; i++) { p[i] = Math.Exp((val[i] - val[0]) / temp); sum += p[i]; }
    int n = 0; double cum = 0;
    while (n < K) { cum += p[n] / sum; n++; if (cum >= TopP) break; }
    double r = rnd.NextDouble() * cum, acc = 0;
    for (int i = 0; i < n; i++) { acc += p[i] / sum; if (r <= acc) return idx[i]; }
    return idx[n - 1];
}


/// Pesi BF16 COMPRESSI: esponenti in codice Huffman (bit), segno+mantissa 1 byte. Decompressi riga per riga.
sealed partial class MatriceZ : Matrice   // decodifica CPU in DecodZ.cs
{
    public override int Costo => 12;   // Huffman degli esponenti: decodificare costa molto più di moltiplicare
    public ushort[] Tab = Array.Empty<ushort>();
    public byte[][] Ex = Array.Empty<byte[]>(), Sm = Array.Empty<byte[]>();
    public override long Byte => Ex.Sum(e => (long)e.Length) + Sm.Sum(s => (long)s.Length) + Tab.Length * 2 + rc.Length * 12L + rtr.Length * 4L;

    /// Dati per la GPU: esponenti e segno+mantissa di tutti i blocchi messi di fila, e per ogni riga
    /// il bit di partenza. Se una riga scavalca la fine di un blocco: a che colonna (Split) salta a quale bit (After).
    public (byte[] Ex, byte[] Sm, ulong[] Start, uint[] Split, ulong[] After) PreparaGpu()
    {
        int nc = Sm.Length;
        var exOff = new long[nc + 1]; var smOff = new long[nc + 1];
        for (int c = 0; c < nc; c++) { exOff[c + 1] = exOff[c] + Ex[c].Length - 8; smOff[c + 1] = smOff[c] + Sm[c].Length; }
        var ex = new byte[exOff[nc] + 16]; var sm = new byte[smOff[nc] + 4];
        for (int c = 0; c < nc; c++)
        {
            Array.Copy(Ex[c], 0L, ex, exOff[c], Ex[c].Length - 8L);
            Array.Copy(Sm[c], 0L, sm, smOff[c], (long)Sm[c].Length);
        }
        var start = new ulong[Righe]; var split = new uint[Righe]; var after = new ulong[Righe];
        for (int r = 0; r < Righe; r++)
        {
            int c = rc[r]; long g = (long)r * Colonne;
            start[r] = (ulong)(exOff[c] * 8 + rbit[r]);
            split[r] = (uint)Colonne;
            if (g + Colonne > smOff[c + 1])
            {
                if (c + 2 > nc || g + Colonne > smOff[c + 2]) throw new Exception("riga a cavallo di più di due blocchi");
                split[r] = (uint)(smOff[c + 1] - g); after[r] = (ulong)(exOff[c + 1] * 8);
            }
        }
        return (ex, sm, start, split, after);
    }

    /// Formato GPU "veloce": la riga è divisa fra i 32 thread di un warp a parole di 4 pesi (parola w → thread w % 32).
    /// Gli esponenti di ogni thread sono ricodificati (stessi codici Huffman) in un flusso suo, a parole da 32 bit,
    /// e i 32 flussi sono intrecciati: parola k del thread l in posizione k*32 + l. RowW = prima parola della riga.
    /// T12 = tabella corta da 12 bit (0 se il codice è più lungo: allora si usa Tab).
    public (uint[] Ew, uint[] RowW, ushort[] T12) PreparaGpuV()
    {
        var lens = new byte[256];
        foreach (ushort ent in Tab) if (ent != 0) lens[ent >> 8] = (byte)(ent & 0xFF);
        var codes = Modello35.Codici(lens);
        int nw = Colonne / 4, giri = (nw + 31) / 32, cap = giri * 2 + 2;
        var reg = new uint[Righe][];
        Parallel.For(0, Righe, () => (new float[Colonne], new uint[32 * cap], new int[32]), (r, _, t) =>
        {
            var (buf, lw, cnt) = t;
            Riga(r, buf);
            int max = 0;
            for (int l = 0; l < 32; l++)
            {
                ulong acc = 0; int nb = 0, k = 0;
                for (int w = l; w < nw; w += 32)
                    for (int j = 0; j < 4; j++)
                    {
                        int e = (int)(BitConverter.SingleToUInt32Bits(buf[w * 4 + j]) >> 23) & 0xFF;
                        acc = (acc << lens[e]) | codes[e]; nb += lens[e];
                        if (nb >= 32) { nb -= 32; lw[l * cap + k++] = (uint)(acc >> nb); acc &= (1UL << nb) - 1; }
                    }
                if (nb > 0) lw[l * cap + k++] = (uint)(acc << (32 - nb));
                cnt[l] = k; if (k > max) max = k;
            }
            var rg = new uint[32 * max];
            for (int l = 0; l < 32; l++) for (int k = 0; k < cnt[l]; k++) rg[k * 32 + l] = lw[l * cap + k];
            reg[r] = rg;
            return t;
        }, _ => { });
        long tot = 0; var rowW = new uint[Righe];
        for (int r = 0; r < Righe; r++)
        {
            if (tot > uint.MaxValue - 1024) throw new Exception("tensore troppo grande per il formato GPU veloce");
            rowW[r] = (uint)tot; tot += reg[r].Length;
        }
        var ew = new uint[tot + 64];
        for (int r = 0; r < Righe; r++) Array.Copy(reg[r], 0, ew, rowW[r], reg[r].Length);
        var t12 = new ushort[4096];
        for (int i = 0; i < 4096; i++) { ushort ent = Tab[i << 4]; t12[i] = (ent & 0xFF) <= 12 ? ent : (ushort)0; }
        return (ew, rowW, t12);
    }

    /// Segno+mantissa di tutti i blocchi di fila (1 byte per peso, nell'ordine originale).
    public byte[] SmTutto()
    {
        long n = Sm.Sum(x => (long)x.Length), o = 0;
        var sm = new byte[n + 4];
        foreach (var x in Sm) { Array.Copy(x, 0L, sm, o, (long)x.Length); o += x.Length; }
        return sm;
    }

    public void LiberaCpu() { Ex = Array.Empty<byte[]>(); Sm = Array.Empty<byte[]>(); }
}

