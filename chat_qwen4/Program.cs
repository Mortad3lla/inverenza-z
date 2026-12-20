// GgufChatQwen4 — chat su CPU per Qwen4-35B-A3B (architettura GGUF "qwen4exp"): MoE 256 esperti, hyper-connection,
// Gated DeltaNet + attenzione con cancello, embedding a n-grammi. Programma SEPARATO: gli altri GgufChat non cambiano.
// I pesi non vengono caricati in RAM: il file è mappato in memoria e il sistema legge dal disco solo quello che serve.
// Formati: BF16, F16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, Q4_K, Q5_K, Q6_K. Modelli divisi: indicare la PRIMA parte.
//
// Uso:  GgufChatQwen4 <modello-00001-of-0000N.gguf> [--engram file.gguf] [--prompt "testo"] [--max 512] [--temp 0.7] [--ctx N (senza: automatico)] [--pensa]
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

Versione.Controlla(args);
Console.OutputEncoding = Encoding.UTF8;
Console.InputEncoding = Encoding.UTF8;

string? percorso = null, promptUnico = null, logitIds = null; int ripeti = 1;
int ctx = 0, maxTok = 512; float temp = 0.7f; bool pensa = false, logitUno = false;
var extra = new List<string>();
string? confronta = null; int pezzi = -1;   // prova --confronta (Confronta.cs)
var op = new Opzioni(args, "GgufChatQwen4");
while (op.Prossima())
    switch (op.Nome)
    {
        case "--prompt": promptUnico = op.Testo(); break;
        case "--max": maxTok = op.Intero(); break;
        case "--temp": temp = op.Decimale(); break;
        case "--ctx": ctx = op.Intero(); break;
        case "--pensa": pensa = true; break;
        case "--comellama": MatCpu.ArrotondaBF16 = true; break;      // prova: ingressi delle matrici BF16 arrotondati in BF16 come llama.cpp
        case "--salva": Confronta.Salva = op.Testo(); break;           // con --confronta: scrive anche i nostri logit (formato llama.cpp)
        case "--confronta": confronta = op.Testo(); break;            // prova: confronto con llama.cpp (file di --kl-divergence-base)
        case "--pezzi": pezzi = op.Intero(); break;          // con --confronta: quanti pezzi di testo al massimo
        case "--tempi": Tempi.Attivo = true; break;
        case "--noarena": Arena.Attiva = false; break;
        case "--ripeti": ripeti = op.Intero(); break;   // prova di velocità: lo stesso --prompt N volte nello stesso processo   // prova: array di lavoro nuovi a ogni strato (come prima)   // stampa quanto tempo va in ogni parte del calcolo
        case "--engram": extra.Add(op.Testo()); break;                                // file con la tabella n-grammi, se è a parte
        case "--logit": logitIds = op.Testo(); logitUno = false; break;               // prova: logit di una sequenza di id
        case "--logit1": logitIds = op.Testo(); logitUno = true; break;
        default: if (op.Posizionale()) percorso = op.Nome; break;
    }
if (percorso == null)
{
    Console.WriteLine("Uso: GgufChatQwen4 <modello.gguf> [--engram file.gguf] [--prompt \"testo\"] [--max 512] [--temp 0.7] [--ctx N (senza: automatico)] [--pensa]");
    Console.WriteLine("     per i modelli divisi indica la prima parte (...-00001-of-0000N.gguf)");
    return 1;
}
foreach (var f in extra.Prepend(percorso))
    if (!File.Exists(f)) { Console.WriteLine("File non trovato: " + Path.GetFullPath(f)); Console.WriteLine("Controlla il percorso (maiuscole/minuscole contano su Ubuntu)."); return 1; }

Modello4 m;
try
{
    var swc = Stopwatch.StartNew();
    m = Modello4.Carica(percorso, ctx, extra);
    ctx = m.Ctx;
    long ram = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
    Console.WriteLine($"Pronto in {swc.Elapsed.TotalSeconds:N0} s ({m.Formato}). RAM del PC {ram / 1073741824.0:N1} GB" +
                      (m.ByteFile > ram ? " — il modello è più grande della RAM: le prime risposte saranno lente (legge dal disco)" : ""));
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
string suffissoAssistente = pensa ? "<think>" : "<think></think>";   // formato compatto di Qwen4: niente a capo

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
    Console.Write("Qwen4: ");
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

