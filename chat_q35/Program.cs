// GgufChat35 — chat su CPU per i modelli di architettura "qwen35" (Qwen3.5 / Qwen3.6 / Qwen3.8 densi):
// strati Gated DeltaNet + attenzione con cancello. Programma SEPARATO: GgufChat, GgufChatQ e GgufChatGPU non cambiano.
// Legge il modello anche diviso in più file (-00001-of-00002...), in BF16, compresso .ggufz (GgufZip), F16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K.
//
// Uso:  GgufChat35 <modello.gguf|modello.ggufz> [--prompt "testo"] [--max 512] [--temp 0.7] [--ctx N (senza: automatico)] [--pensa] [--forza]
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
int ctx = 0, maxTok = 512; float temp = 0.7f; bool pensa = false, forza = false, logitUno = false; string? logitIds = null;
string? confronta = null; int pezzi = -1;   // prova --confronta (Confronta.cs)
var op = new Opzioni(args, "GgufChat35");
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
        case "--logit": logitIds = op.Testo(); logitUno = false; break;     // prova: logit di una sequenza di id (tutti insieme)
        case "--logit1": logitIds = op.Testo(); logitUno = true; break;     // prova: idem, un token alla volta
        default: if (op.Posizionale()) percorso = op.Nome; break;
    }
if (percorso == null)
{
    Console.WriteLine("Uso: GgufChat35 <modello.gguf|modello.ggufz> [--prompt \"testo\"] [--max 512] [--temp 0.7] [--ctx N (senza: automatico)] [--pensa] [--forza]");
    Console.WriteLine("     per i modelli divisi indica la prima parte (...-00001-of-0000N.gguf)");
    return 1;
}
if (!File.Exists(percorso)) { Console.WriteLine("File non trovato: " + Path.GetFullPath(percorso)); Console.WriteLine("Controlla il percorso (maiuscole/minuscole contano su Ubuntu)."); return 1; }

Modello35 m;
try
{
    long dim = Modello35.DimensioneTotale(percorso);
    long ram = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
    Console.WriteLine($"Modello {dim / 1073741824.0:N1} GB · RAM del PC {ram / 1073741824.0:N1} GB");
    if (dim > ram * 0.92 && !forza)
    {
        Console.WriteLine("La RAM non basta: il modello sta tutto in memoria. Usa un file più piccolo (compresso .ggufz o quantizzato)");
        Console.WriteLine("oppure aggiungi --forza per provare lo stesso.");
        return 1;
    }
    var swc = Stopwatch.StartNew();
    m = Modello35.Carica(percorso, ctx);
    ctx = m.Ctx;
    Console.WriteLine($"Pronto in {swc.Elapsed.TotalSeconds:N0} s.  RAM usata dai pesi: {m.BytePesi / 1073741824.0:N2} GB ({(m.Compresso ? "COMPRESSI" : m.Formato)})");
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
}


