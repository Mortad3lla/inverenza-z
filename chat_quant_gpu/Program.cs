// GgufChatQGPU — COPIA SEPARATA di GgufChatGPU che legge anche i modelli QUANTIZZATI (Q8_0, Q4_K, Q5_K, Q6_K, F16,
// come GgufChatQ) e li fa girare sulla GPU (NVIDIA con PTX, Mac con Metal): i blocchi quantizzati vanno nella VRAM così
// come sono nel file e si decodificano dentro il kernel. BF16 e .ggufz funzionano come in GgufChatGPU.
// GgufChatGPU e GgufChatQ non sono toccati. La parte GPU è tutta in Gpu.cs (Metal.cs per il Mac).
//
// Uso:  GgufChatQGPU <modello.gguf|modello.ggufz> [--prompt "testo"] [--max 512] [--temp 0.7] [--ctx N (senza: automatico)] [--pensa]
//                   [--cpu] [--bench] [--controlla]
//       GgufChatQGPU --provagpu        prova i kernel GPU su matrici finte (senza modello)
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;

Versione.Controlla(args);
Console.OutputEncoding = Encoding.UTF8;
Console.InputEncoding = Encoding.UTF8;

if (args.Length == 2 && args[0] == "--provaformato") return ProvaGpu.Formato(args[1]);
int ripeti = 1;
string? percorso = null, promptUnico = null;
int ctx = 0, maxTok = 512; float temp = 0.7f;
bool pensa = false, bench = false, controlla = false, soloCpu = false, provaGpu = false;
string? confronta = null; int pezzi = -1;   // prova --confronta (Confronta.cs)
var op = new Opzioni(args, "GgufChatQGPU");
while (op.Prossima())
    switch (op.Nome)
    {
        case "--prompt": promptUnico = op.Testo(); break;
        case "--logit": ProvaLogit.Ids = op.Testo(); break;           // prova: logit di una sequenza di id (test automatici)
        case "--logit1": ProvaLogit.Ids = op.Testo(); ProvaLogit.UnoAllaVolta = true; break;   // prova: idem, un token alla volta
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
        case "--bench": bench = true; break;
        case "--controlla": controlla = true; break;
        case "--cpu": soloCpu = true; break;
        case "--provagpu": provaGpu = true; break;
        case "--zsemplice": Gpu.ZSemplice = true; break;
        case "--attcpu": Gpu.AttCpu = true; break;
        case "--misto": Gpu.Misto = true; break;
        default: if (op.Posizionale()) percorso = op.Nome; break;
    }
if (provaGpu) return ProvaGpu.Esegui();
if (percorso == null)
{
    Console.WriteLine("Uso: GgufChatQGPU <modello.gguf|modello.ggufz> [--prompt \"testo\"] [--max 512] [--temp 0.7] [--ctx N (senza: automatico)] [--pensa]");
    Console.WriteLine("                 [--cpu] solo CPU   [--bench] velocità   [--controlla] GPU contro CPU   [--zsemplice] vecchio kernel compresso   [--attcpu] attenzione sulla CPU");
    Console.WriteLine("                 [--misto] norme, rope e somme sulla CPU come prima (di solito con la GPU il token va TUTTO sulla GPU)");
    Console.WriteLine("     modelli: BF16, .ggufz, F16 e quantizzati Q8_0 / Q4_K / Q5_K / Q6_K (per esempio Q4_K_M)");
    Console.WriteLine("     GgufChatQGPU --provagpu   prova i kernel GPU senza modello");
    return 1;
}
if (!File.Exists(percorso)) { Console.WriteLine("File non trovato: " + Path.GetFullPath(percorso)); Console.WriteLine("Controlla il percorso (maiuscole/minuscole contano su Ubuntu)."); return 1; }

Gpu? gpu = null;
if (!soloCpu)
{
    try { gpu = new Gpu(); }
    catch (Exception ex) { Console.WriteLine("GPU non disponibile: " + ex.Message); Console.WriteLine("→ continuo sulla CPU."); }
}
if (controlla && gpu == null) { Console.WriteLine("--controlla serve la GPU."); return 1; }

if (gpu != null && gpu.Libera < new FileInfo(percorso).Length * 9 / 10)
{
    Console.WriteLine($"VRAM libera {gpu.Libera / 1073741824.0:N1} GB: non basta per questo modello (ne servono circa {new FileInfo(percorso).Length / 1073741824.0:N1} GB).");
    Console.WriteLine(OperatingSystem.IsMacOS() ? "Sul Mac la GPU usa la RAM: chiudi altri programmi (guarda Monitoraggio Attività → Memoria) o usa un modello più piccolo."
                                              : "Qualcos'altro sta usando la GPU (una chat rimasta aperta? Blender?). Guarda con:  nvidia-smi");
    return 1;
}
var swc = Stopwatch.StartNew();
Modello m;
try { m = Modello.Carica(percorso, ctx, gpu, controlla); }
catch (Exception ex)
{
    Console.WriteLine(); Console.WriteLine("ERRORE: " + ex.Message);
    if (ex.Message.Contains("OUT_OF_MEMORY")) Console.WriteLine(OperatingSystem.IsMacOS() ? "La memoria per la GPU è finita: chiudi altri programmi o usa un modello più piccolo." : "La VRAM è finita. Guarda chi la usa con:  nvidia-smi");
    return 1;
}
ctx = m.Ctx;   // automatico (RAM o VRAM) oppure quello di --ctx, eventualmente ridotto per stare nella VRAM
Console.WriteLine($"Pronto in {swc.Elapsed.TotalSeconds:N0} s.  RAM usata dai pesi: {m.BytePesi / 1073741824.0:N2} GB" +
                  (gpu != null ? $" · VRAM usata dai pesi: {gpu.BytePesi / 1073741824.0:N2} GB" : " · solo CPU") +
                  (m.Compresso ? " (COMPRESSI)" : $" ({m.Formato})"));
if (gpu != null && Gpu.Mac)
    Console.WriteLine($"Memoria GPU bloccata in RAM (macOS non la comprime): {Metallo.Bloccati / 1073741824.0:N2} GB" +
                      (Metallo.NonBloccati > 0 ? $" · NON bloccata: {Metallo.NonBloccati / 1073741824.0:N2} GB" : ""));
if (controlla) { bool okT = m.ControllaTutto(); return m.ControllaGpu() && okT ? 0 : 2; }
if (bench) { m.Bench(); m.Bench(); return 0; }
if (ProvaLogit.Ids != null) return ProvaLogit.Esegui((t, p0) => m.Avanti(t, p0), m.Blocco);

if (confronta != null)
    return Confronta.Esegui(confronta, pezzi, ctx, tx => m.Tok.Codifica(tx), m.Tok.Controllo, (tk, da) =>
    {
        m.Azzera(); m.LogitRighe.Clear(); m.LogitDa = da;
        for (int i = 0; i < tk.Length; i += m.Blocco) m.Avanti(tk.Skip(i).Take(m.Blocco).ToArray(), i);
        m.LogitDa = int.MaxValue; return m.LogitRighe;
    });

var rnd = new Random();
int pos = 0; int? inSospeso = null;
string suffissoAssistente = pensa ? "" : "<think>\n\n</think>\n\n";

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
        var codes = Modello.Codici(lens);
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

sealed partial class Modello
{
    public int D, NStrati, NTeste, NTesteKV, DimTesta, Ffn, Vocab, Ctx; public float Eps; public double BaseRope;
    public Matrice Emb = null!, Out = null!; public float[] OutNorm = null!;
    public Strato[] S = null!;
    public ushort[][] KC = null!, VC = null!;   // memoria della conversazione in FP16
    public int CtxModello = int.MaxValue, Cap;
    /// Byte di memoria per ogni token di contesto (cache K e V di tutti gli strati, FP16).
    public long BytePerToken => 2L * NStrati * NTesteKV * DimTesta * 2;
    public bool AttGpu;
    /// Token del prompt letti in una passata: 32 con l'attenzione sulla GPU (kernel fatto per 32), altrimenti 256.
    public int Blocco => AttGpu ? 32 : 256;
    public Tokenizer Tok = null!;
    public HashSet<int> Fine = new();
    public bool Compresso; public long BytePesi; public string Formato = "BF16";
    public Dictionary<string, Matrice> Pesi = new();
    public Gpu? G;
    double[] invFreq = null!;
    /// Token calcolato TUTTO sulla GPU (tutte le matrici in VRAM e attenzione sulla GPU): le attivazioni restano nella VRAM,
    /// la CPU manda solo i vettori delle parole e riceve solo i logit. Pesi delle norme copiati nella VRAM.
    public bool TuttoGpu; ulong gOutNorm; ulong[] gAN = null!, gQN = null!, gKN = null!, gFN = null!;

    /// Velocità delle sole moltiplicazioni di un token (tutte le matrici una volta, 1 token).
    public void Bench()
    {
        var lista = S.SelectMany(s => new[] { s.Wq, s.Wk, s.Wv, s.Wo, s.Gate, s.Up, s.Down }).Append(Out).ToList();
        var xs = lista.Select(w => new[] { new float[w.Colonne] }).ToList();
        var ys = lista.Select(w => new[] { new float[w.Righe] }).ToList();
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < lista.Count; i++) MatMul(lista[i], xs[i], ys[i]);
        Console.WriteLine($"Bench: {lista.Count} moltiplicazioni (1 token) in {sw.Elapsed.TotalMilliseconds:N0} ms sulla {(Out.Gpu != null ? "GPU" : "CPU")}");
    }

    // risultati del controllo GPU contro CPU (fatto durante il caricamento, matrice per matrice, vettori casuali, 5 token)
    public int CtrlN; public double CtrlPeggiore; public string CtrlNome = "-";

    public bool ControllaGpu()
    {
        bool ok = CtrlPeggiore < 1e-4;
        Console.WriteLine(ok
            ? $"✔ GPU e CPU danno lo stesso risultato su tutte le {CtrlN} matrici (differenza peggiore {CtrlPeggiore:E1}, solo arrotondamenti)."
            : $"✘ GPU DIVERSA dalla CPU: differenza {CtrlPeggiore:E1} su {CtrlNome}");
        return ok;
    }

    public static double ErrRel(float[][] a, float[][] b)
    {
        double mx = 0, d = 0;
        for (int i = 0; i < a.Length; i++)
            for (int k = 0; k < a[i].Length; k++)
            {
                mx = Math.Max(mx, Math.Abs(a[i][k]));
                double x = Math.Abs(a[i][k] - b[i][k]);
                if (double.IsNaN(x)) return double.PositiveInfinity;
                d = Math.Max(d, x);
            }
        return d / (mx + 1e-30);
    }


    // ------------------------------------------------------------------ caricamento
    public static Modello Carica(string path, int ctx, Gpu? gpu, bool controlla)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 22);
        var br = new BinaryReader(fs);
        var magic = new byte[4]; fs.ReadExactly(magic);
        fs.Position = 0;
        bool z = Encoding.ASCII.GetString(magic) == "GGZ1";
        Console.WriteLine($"Carico {Path.GetFileName(path)} ({fs.Length / 1073741824.0:N2} GB) {(z ? "COMPRESSO" : "normale")}...");

        // .ggufz: qui si leggono solo le regioni grezze (intestazione, F32); dei tensori BF16 si annota
        // dove iniziano e si leggono più avanti UNO ALLA VOLTA (così in RAM non sta mai tutto il modello).
        var rawReg = new List<(long off, byte[] d)>();
        var bfPos = new Dictionary<long, long>();
        Dictionary<string, object?> meta; List<TInfo> tens; long ds;
        if (z)
        {
            br.ReadBytes(4); br.ReadInt64(); int nReg = br.ReadInt32();
            for (int r = 0; r < nReg; r++)
            {
                bool bf = br.ReadByte() == 1; long off = br.ReadInt64(), rlen = br.ReadInt64();
                if (!bf) { var d = new byte[rlen]; fs.ReadExactly(d); rawReg.Add((off, d)); }
                else
                {
                    bfPos[off] = fs.Position;
                    fs.Seek(256, SeekOrigin.Current); int nCh = br.ReadInt32();
                    for (int c = 0; c < nCh; c++) { int cnt = br.ReadInt32(), el = br.ReadInt32(); fs.Seek((long)el + cnt, SeekOrigin.Current); }
                }
            }
            (meta, tens, ds) = LettoreGguf.Leggi(new MemoryStream(rawReg.First(r => r.off == 0).d));
        }
        else (meta, tens, ds) = LettoreGguf.Leggi(fs);

        string arch = meta["general.architecture"]?.ToString() ?? "";
        if (arch != "qwen3") throw new Exception($"architettura '{arch}' non supportata (solo qwen3)");
        int I(string k) => Convert.ToInt32(meta[$"{arch}.{k}"]);
        var mo = new Modello
        {
            D = I("embedding_length"), NStrati = I("block_count"), NTeste = I("attention.head_count"),
            NTesteKV = I("attention.head_count_kv"), Ffn = I("feed_forward_length"),
            DimTesta = meta.ContainsKey($"{arch}.attention.key_length") ? I("attention.key_length") : I("embedding_length") / I("attention.head_count"),
            Eps = Convert.ToSingle(meta[$"{arch}.attention.layer_norm_rms_epsilon"]),
            BaseRope = meta.TryGetValue($"{arch}.rope.freq_base", out var fb) ? Convert.ToDouble(fb) : 10000.0,
            Ctx = ctx, Compresso = z, G = gpu,
        };
        if (meta.TryGetValue($"{arch}.context_length", out var cl) && cl != null) mo.CtxModello = Convert.ToInt32(cl);
        Console.WriteLine($"  {meta.GetValueOrDefault("general.name")}: {mo.NStrati} strati, dim {mo.D}, teste {mo.NTeste}/{mo.NTesteKV}x{mo.DimTesta}, " +
                          $"ffn {mo.Ffn}, rope {mo.BaseRope}, eps {mo.Eps}");

        // token_embd serve sulla CPU (lettura dei token); in GPU solo se fa anche da uscita (pesi legati)
        bool legato = !tens.Any(t => t.Nome == "output.weight");
        bool SuGpu(string nome) => gpu != null && (nome != "token_embd.weight" || legato);
        bool InRam(string nome) => gpu == null || nome == "token_embd.weight";
        long totBf = Math.Max(1, tens.Where(t => t.Tipo != 0).Sum(t => t.Dims.Aggregate(1L, (a, b) => a * b))), fatti = 0, liberati = 0;
        int ultimaP = -1; var rnd = new Random(1); var swl = Stopwatch.StartNew();

        // dopo la lettura di ogni matrice: in VRAM, controllo GPU contro CPU (se richiesto), poi via dalla RAM
        void Sistema(string nome, Matrice w)
        {
            if (SuGpu(nome))
            {
                w.Gpu = w switch
                {
                    MatriceZ mz => gpu!.CaricaZ(mz),
                    MatriceQ mq => gpu!.CaricaQ(mq),
                    MatriceF16 mf => gpu!.CaricaF16(mf),
                    _ => gpu!.CaricaBF16((MatriceBF16)w),
                };
                if (controlla)
                {
                    var xs = AllocNuovo(5, w.Colonne);
                    foreach (var x in xs) for (int i = 0; i < x.Length; i++) x[i] = rnd.NextSingle() * 2 - 1;
                    var yc = AllocNuovo(5, w.Righe); var yg = AllocNuovo(5, w.Righe);
                    MatMulCpu(w, xs, yc); gpu.MatMul(w.Gpu, xs, yg);
                    double e = ErrRel(yc, yg); mo.CtrlN++;
                    if (e > mo.CtrlPeggiore) { mo.CtrlPeggiore = e; mo.CtrlNome = nome; }
                }
            }
            if (!InRam(nome))
            {
                liberati += w.Byte;
                switch (w)
                {
                    case MatriceZ mz: mz.LiberaCpu(); break;
                    case MatriceQ mq: mq.D = Array.Empty<byte>(); break;
                    case MatriceF16 mf: mf.D = Array.Empty<ushort>(); break;
                    default: ((MatriceBF16)w).D = Array.Empty<ushort>(); break;
                }
                if (liberati > (1L << 30)) { GC.Collect(); liberati = 0; }
            }
            fatti += (long)w.Righe * w.Colonne; int pc = (int)(fatti * 100 / totBf);
            if (pc != ultimaP)
            {
                ultimaP = pc;
                Console.Write($"\r  pesi {(gpu != null ? "in VRAM" : "in RAM")} {pc}%" + (controlla ? $" · controllate {mo.CtrlN} matrici" : "") + "   ");
            }
        }

        var mat = new Dictionary<string, Matrice>(); var vet = new Dictionary<string, float[]>();
        using var h = z ? null : File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        foreach (var t in tens)
        {
            long abs = ds + t.Off;
            long n = t.Dims.Aggregate(1L, (a, b) => a * b);
            if (t.Tipo == 0) // F32
            {
                var f = new float[n]; var dst = MemoryMarshal.AsBytes(f.AsSpan());
                if (z) { var rg = rawReg.Last(r => r.off <= abs); rg.d.AsSpan((int)(abs - rg.off), dst.Length).CopyTo(dst); }
                else LeggiTutto(h!, dst, abs);
                vet[t.Nome] = f;
            }
            else if (t.Tipo == 30) // BF16
            {
                int cols = (int)t.Dims[0], rows = (int)(n / cols);
                Matrice w;
                if (z)
                {
                    fs.Position = bfPos[abs];
                    var lens = br.ReadBytes(256); int nCh = br.ReadInt32();
                    var ex = new byte[nCh][]; var sm = new byte[nCh][];
                    for (int c = 0; c < nCh; c++)
                    {
                        int cnt = br.ReadInt32(), el = br.ReadInt32();
                        ex[c] = new byte[el + 8]; fs.ReadExactly(ex[c], 0, el);
                        sm[c] = new byte[cnt]; fs.ReadExactly(sm[c]);
                    }
                    var mz = new MatriceZ { Righe = rows, Colonne = cols, Tab = TabellaDecodifica(lens), Ex = ex, Sm = sm };
                    mz.Indicizza(); mz.CreaMulti();
                    w = mz;
                }
                else
                {
                    var d = new ushort[n]; LeggiTutto(h!, MemoryMarshal.AsBytes(d.AsSpan()), abs);
                    w = new MatriceBF16 { Righe = rows, Colonne = cols, D = d };
                }
                Sistema(t.Nome, w);
                mat[t.Nome] = w;
            }
            else if (t.Tipo == 1 && !z) // F16
            {
                var d = new ushort[n]; LeggiTutto(h!, MemoryMarshal.AsBytes(d.AsSpan()), abs);
                Matrice w = new MatriceF16 { Righe = (int)(n / t.Dims[0]), Colonne = (int)t.Dims[0], D = d };
                Sistema(t.Nome, w);
                mat[t.Nome] = w;
            }
            else if (MatriceQ.Tipi.TryGetValue(t.Tipo, out var qi) && !z) // quantizzati: i blocchi così come sono nel file
            {
                int cols = (int)t.Dims[0], rows = (int)(n / cols);
                int bpr = cols / qi.qk * qi.sz;
                long tot = (long)bpr * rows;
                if (tot > Array.MaxLength) throw new Exception($"tensore {t.Nome} troppo grande ({tot:N0} byte)");
                var d = new byte[tot]; LeggiTutto(h!, d, abs);
                Matrice w = new MatriceQ { Righe = rows, Colonne = cols, Tipo = t.Tipo, BytePerRiga = bpr, D = d };
                Sistema(t.Nome, w);
                mat[t.Nome] = w;
            }
            else throw new Exception($"tensore {t.Nome}: tipo {t.Tipo} non supportato (supportati: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K)");
        }
        Console.WriteLine();
        rawReg.Clear();
        GC.Collect();
        mo.BytePesi = mat.Values.Sum(x => x.Byte) + vet.Values.Sum(v => v.LongLength * 4);
        foreach (var t in tens) if (t.Tipo == 30) mo.Pesi[t.Nome] = mat[t.Nome];
        var nomiTipo = new Dictionary<uint, string> { [0] = "F32", [1] = "F16", [30] = "BF16" };
        foreach (var kv in MatriceQ.Tipi) nomiTipo[kv.Key] = kv.Value.nome;
        mo.Formato = string.Join(" + ", tens.Where(t => t.Tipo != 0).GroupBy(t => t.Tipo).OrderByDescending(g => g.Count())
                                            .Select(g => nomiTipo.GetValueOrDefault(g.Key, "tipo " + g.Key)));

        mo.Emb = mat["token_embd.weight"];
        mo.Out = mat.TryGetValue("output.weight", out var ow) ? ow : mo.Emb;
        mo.OutNorm = vet["output_norm.weight"];
        mo.Vocab = mo.Emb.Righe;
        mo.S = new Strato[mo.NStrati];
        for (int l = 0; l < mo.NStrati; l++)
        {
            string p = $"blk.{l}.";
            mo.S[l] = new Strato
            {
                AttnNorm = vet[p + "attn_norm.weight"], QNorm = vet[p + "attn_q_norm.weight"], KNorm = vet[p + "attn_k_norm.weight"],
                FfnNorm = vet[p + "ffn_norm.weight"],
                Wq = mat[p + "attn_q.weight"], Wk = mat[p + "attn_k.weight"], Wv = mat[p + "attn_v.weight"], Wo = mat[p + "attn_output.weight"],
                Gate = mat[p + "ffn_gate.weight"], Up = mat[p + "ffn_up.weight"], Down = mat[p + "ffn_down.weight"],
            };
        }
        int kvDim = mo.NTesteKV * mo.DimTesta;
        // memoria della conversazione (KV cache): nella VRAM in FP16 se c'è la GPU e ci sta, altrimenti in RAM
        if (gpu != null && !Gpu.AttCpu && mo.DimTesta == 128 && mo.NTeste % mo.NTesteKV == 0)
        {
            int max = gpu.CtxMassimo(mo.NStrati, kvDim, mo.NTeste);
            // contesto voluto: quello di --ctx, altrimenti l'automatico (modello e RAM libera)
            // sul Mac la memoria della GPU È la RAM: l'automatico è quanto ci sta (CtxMassimo tiene già 1 GB per macOS)
            int voluto = ctx > 0 ? Math.Min(ctx, mo.CtxModello)
                       : Gpu.Mac ? Math.Max(Math.Min(512, mo.CtxModello), Math.Min(mo.CtxModello, max)) : mo.ScegliCtx(0, false);
            // automatico: se il contesto voluto non sta nella VRAM si prende il massimo che ci sta (attenzione e token tutto
            // sulla GPU, molto più veloci), purché non sia troppo corto (ContestoGpu.Minimo); con --ctx si fa quello chiesto
            bool ridotto = ctx <= 0 && !Gpu.Mac && max < voluto && max >= Math.Min(ContestoGpu.Minimo, mo.CtxModello);
            int lungo = voluto;
            if (ridotto) voluto = max;
            if (max >= voluto)
            {
                string come = ctx > 0 ? "scelto con --ctx" : ridotto ? "automatico: il massimo che sta nella VRAM" : "automatico";
                ctx = voluto;
                gpu.PreparaAttenzione(mo.NStrati, ctx, kvDim, mo.NTeste);
                mo.AttGpu = true; mo.Ctx = ctx;
                Console.WriteLine($"  contesto {ctx:N0} token ({come}) · attenzione sulla GPU · memoria conversazione {(double)mo.NStrati * ctx * kvDim * 4 / 1073741824.0:N2} GB di VRAM (FP16)");
                if (ridotto) Console.WriteLine($"  per un contesto più lungo, con la conversazione in RAM (più lento): --ctx {lungo}");
            }
            else
                // nella VRAM ci stanno meno di ContestoGpu.Minimo token (o meno di quelli chiesti con --ctx): attenzione sulla CPU, i pesi restano sulla GPU
                Console.WriteLine($"  nella VRAM la memoria della conversazione starebbe solo per {max:N0} token: la tengo in RAM (attenzione sulla CPU, i pesi restano sulla GPU)." +
                                  $" Per tenerla sulla GPU, più veloce: --ctx {Math.Max(max, 0)}");
        }
        if (!mo.AttGpu)
        {
            mo.Ctx = mo.ScegliCtx(ctx);
            mo.KC = new ushort[mo.NStrati][]; mo.VC = new ushort[mo.NStrati][];
            for (int l = 0; l < mo.NStrati; l++) { mo.KC[l] = Array.Empty<ushort>(); mo.VC[l] = Array.Empty<ushort>(); }
        }
        mo.invFreq = new double[mo.DimTesta / 2];
        for (int i = 0; i < mo.DimTesta / 2; i++) mo.invFreq[i] = 1.0 / Math.Pow(mo.BaseRope, 2.0 * i / mo.DimTesta);
        if (gpu != null && mo.AttGpu && !Gpu.Misto && mo.Out.Gpu != null
            && mo.S.All(s => new[] { s.Wq, s.Wk, s.Wv, s.Wo, s.Gate, s.Up, s.Down }.All(w => w.Gpu != null)))
        {
            gpu.PreparaTutto(mo.D, mo.Ffn, mo.Vocab, mo.Ctx, mo.invFreq);
            mo.gOutNorm = gpu.CaricaVettore(mo.OutNorm);
            mo.gAN = mo.S.Select(s => gpu.CaricaVettore(s.AttnNorm)).ToArray(); mo.gFN = mo.S.Select(s => gpu.CaricaVettore(s.FfnNorm)).ToArray();
            mo.gQN = mo.S.Select(s => gpu.CaricaVettore(s.QNorm)).ToArray(); mo.gKN = mo.S.Select(s => gpu.CaricaVettore(s.KNorm)).ToArray();
            mo.TuttoGpu = true;
            Console.WriteLine("  calcolo del token TUTTO sulla GPU (norme, rope, attenzione, somme: niente copie tra una matrice e l'altra)");
        }

        mo.Tok = new Tokenizer((string[])meta["tokenizer.ggml.tokens"]!, (int[])meta["tokenizer.ggml.token_type"]!,
                               (string[])meta["tokenizer.ggml.merges"]!);
        if (meta.TryGetValue("tokenizer.ggml.eos_token_id", out var eos)) mo.Fine.Add(Convert.ToInt32(eos));
        foreach (var sp in new[] { "<|im_end|>", "<|endoftext|>" }) if (mo.Tok.Id(sp) is int id) mo.Fine.Add(id);
        return mo;
    }

    /// Codici Huffman canonici (come GgufZip).
    public static ulong[] Codici(byte[] lens)
    {
        var codes = new ulong[256]; ulong code = 0; int prev = 0;
        foreach (int s in Enumerable.Range(0, 256).Where(s => lens[s] > 0).OrderBy(s => lens[s]).ThenBy(s => s))
        { code <<= lens[s] - prev; prev = lens[s]; codes[s] = code++; }
        return codes;
    }

    public static ushort[] TabellaDecodifica(byte[] lens)
    {
        var codes = Codici(lens);
        var tab = new ushort[1 << 16];
        for (int s = 0; s < 256; s++)
        {
            int l = lens[s]; if (l == 0) continue;
            int start = (int)(codes[s] << (16 - l)), cnt = 1 << (16 - l);
            for (int i = 0; i < cnt; i++) tab[start + i] = (ushort)((s << 8) | l);
        }
        return tab;
    }

    static void LeggiTutto(Microsoft.Win32.SafeHandles.SafeFileHandle h, Span<byte> dst, long off)
    {
        int letti = 0;
        while (letti < dst.Length)
        {
            int r = RandomAccess.Read(h, dst[letti..], off + letti);
            if (r <= 0) throw new EndOfStreamException();
            letti += r;
        }
    }

    // ------------------------------------------------------------------ calcolo
    /// Elabora B token a partire dalla posizione pos0; restituisce i logit dell'ultimo.

    /// Contesto: quello chiesto con --ctx, altrimenti il massimo che stanno insieme nel modello e nella RAM libera dopo il caricamento.
    public int ScegliCtx(int chiesto, bool stampa = true)
    {
        long bpt = Math.Max(1, BytePerToken), tot = Memoria.Totale(), lib = Memoria.Disponibile();
        long riserva = Math.Max(4L << 30, tot / 10);
        long ctxRam = Math.Max(0, lib - riserva) / bpt;
        long maxArr = Array.MaxLength / Math.Max(1, NTesteKV * DimTesta);
        long c = chiesto > 0 ? Math.Min(chiesto, Math.Min((long)CtxModello, maxArr))
                             : Math.Max(Math.Min(512, CtxModello), Math.Min(Math.Min((long)CtxModello, ctxRam), maxArr));
        if (!stampa) return (int)c;
        string mod = CtxModello == int.MaxValue ? "senza limite" : $"fino a {CtxModello:N0}";
        Console.WriteLine($"  contesto {c:N0} token ({(chiesto > 0 ? "scelto con --ctx" : "automatico")}: modello {mod}, RAM libera per {ctxRam:N0}; " +
                          $"{bpt * 1000 / 1048576.0:N1} MB ogni 1000 token, occupati solo quando servono)");
        if (chiesto > 0 && c > ctxRam) Console.WriteLine("  attenzione: con un contesto così pieno la RAM potrebbe non bastare");
        return (int)c;
    }

    /// Allarga la memoria della conversazione (raddoppiando) finché ci stanno `servono` token, senza superare il contesto.
    void Cresci(int servono)
    {
        if (servono <= Cap) return;
        int kvDim = NTesteKV * DimTesta;
        int nuova = (int)Math.Min(Math.Max((long)servono, Math.Max(1024L, 2L * Cap)), Math.Max(servono, Ctx));
        for (int l = 0; l < NStrati; l++) { Array.Resize(ref KC[l], nuova * kvDim); Array.Resize(ref VC[l], nuova * kvDim); }
        Cap = nuova;
    }

    /// Nuova conversazione: Qwen3 non ha stati che si portano avanti (la memoria K/V si riscrive per posizione).
    public void Azzera() { }

    public int LogitDa = int.MaxValue;               // prova --confronta: da questa posizione in poi tiene i logit di ogni token
    public readonly List<float[]> LogitRighe = new();

    public float[] Avanti(int[] toks, int pos0)
    {
        if (TuttoGpu) return AvantiGpu(toks, pos0);
        int B = toks.Length, hd = DimTesta, qDim = NTeste * hd, kvDim = NTesteKV * hd, grp = NTeste / NTesteKV;
        float scala = 1f / MathF.Sqrt(hd);
        if (!AttGpu) Cresci(pos0 + B);
        Arena.Reset();   // gli array di lavoro della passata prima si possono riusare
        long t = Tempi.Ora();
        var x = Alloc(B, D);
        for (int b = 0; b < B; b++) Emb.Riga(toks[b], x[b]);
        var xb = Alloc(B, D); var q = Alloc(B, qDim); var k = Alloc(B, kvDim); var v = Alloc(B, kvDim);
        var att = Alloc(B, qDim); var o = Alloc(B, D); var g = Alloc(B, Ffn); var u = Alloc(B, Ffn);
        t = Tempi.Segna("memoria di lavoro e parole", t);

        for (int l = 0; l < NStrati; l++)
        {
            var st = S[l];
            t = Tempi.Ora();
            PerB(B, b => RmsNorm(x[b], st.AttnNorm, xb[b])); t = Tempi.Segna("norme e somme", t);
            Esegui((st.Wq, xb, q), (st.Wk, xb, k), (st.Wv, xb, v));
            t = Tempi.Segna("proiezioni q/k/v", t);
            PerB(B, b =>
            {
                int p = pos0 + b;
                for (int hh = 0; hh < NTeste; hh++) { var sp = q[b].AsSpan(hh * hd, hd); RmsNorm(sp, st.QNorm, sp); Rope(sp, p); }
                for (int hh = 0; hh < NTesteKV; hh++) { var sp = k[b].AsSpan(hh * hd, hd); RmsNorm(sp, st.KNorm, sp); Rope(sp, p); }
                if (!AttGpu) { AttCpu.Scrivi(k[b], KC[l], (long)p * kvDim); AttCpu.Scrivi(v[b], VC[l], (long)p * kvDim); }
            });
            if (AttGpu) { G!.ScriviKV(l, pos0, k, v); G.Attenzione(l, pos0, q, att, scala); }
            else AttenzioneCpu(l, pos0, B, q, att, scala);
            t = Tempi.Segna("attenzione (norme q/k, rope, punteggi)", t);
            MatMul(st.Wo, att, o); t = Tempi.Segna("proiezione uscita attenzione", t);
            PerB(B, b => { for (int i = 0; i < D; i++) x[b][i] += o[b][i]; });

            PerB(B, b => RmsNorm(x[b], st.FfnNorm, xb[b])); t = Tempi.Segna("norme e somme", t);
            Esegui((st.Gate, xb, g), (st.Up, xb, u));
            t = Tempi.Segna("ffn gate+up", t);
            PerB(B, b => { for (int i = 0; i < Ffn; i++) { float a = g[b][i]; g[b][i] = a / (1f + MathF.Exp(-a)) * u[b][i]; } });
            t = Tempi.Segna("ffn SiLU", t);
            MatMul(st.Down, g, o); t = Tempi.Segna("ffn down", t);
            PerB(B, b => { for (int i = 0; i < D; i++) x[b][i] += o[b][i]; });
            Tempi.Segna("norme e somme", t);
        }
        t = Tempi.Ora();
        var xf = new float[D]; RmsNorm(x[B - 1], OutNorm, xf);
        var logits = new float[Vocab];
        MatMul(Out, new[] { xf }, new[] { logits }); Tempi.Segna("uscita (vocabolario)", t);
        if (LogitDa < pos0 + B)   // prova --confronta: logit anche dei token prima dell'ultimo
        {
            var rr = Enumerable.Range(0, B).Where(b => pos0 + b >= LogitDa).ToArray();
            var xi = rr.Select(b => { var r = new float[D]; RmsNorm(x[b], OutNorm, r); return r; }).ToArray();
            var lo = rr.Select(_ => new float[Vocab]).ToArray();
            MatMul(Out, xi, lo); LogitRighe.AddRange(lo);
        }
        return logits;
    }

    /// Lo stesso calcolo di Avanti, ma TUTTO sulla GPU: i kernel vanno in coda uno dopo l'altro senza aspettare,
    /// la CPU aspetta una volta sola, quando legge i logit.
    float[] AvantiGpu(int[] toks, int pos0)
    {
        int B = toks.Length, hd = DimTesta, qDim = NTeste * hd, kvDim = NTesteKV * hd;
        float scala = 1f / MathF.Sqrt(hd);
        var g = G!;
        Arena.Reset();
        long t = Tempi.Ora();
        var x = Alloc(B, D);
        for (int b = 0; b < B; b++) Emb.Riga(toks[b], x[b]);
        g.ScriviX(x);
        t = Tempi.Segna("memoria di lavoro e parole", t);
        for (int l = 0; l < NStrati; l++)
        {
            var st = S[l];
            g.RmsNorm(g.tX, gAN[l], g.tXb, B, D, Eps);
            g.MatMulGpu(st.Wq.Gpu!, g.tXb, g.TQ, B);
            g.MatMulGpu(st.Wk.Gpu!, g.tXb, g.tK, B);
            g.MatMulGpu(st.Wv.Gpu!, g.tXb, g.tV, B);
            g.QkRope(g.TQ, gQN[l], B, NTeste, qDim, pos0, Eps);
            g.QkRope(g.tK, gKN[l], B, NTesteKV, kvDim, pos0, Eps);
            g.KvScrivi(l, pos0, B);
            g.AttenzioneGpu(l, pos0, B, scala);
            g.MatMulGpu(st.Wo.Gpu!, g.TO, g.tAo, B);
            g.Somma(g.tX, g.tAo, (long)B * D);
            g.RmsNorm(g.tX, gFN[l], g.tXb, B, D, Eps);
            g.MatMulGpu(st.Gate.Gpu!, g.tXb, g.tG, B);
            g.MatMulGpu(st.Up.Gpu!, g.tXb, g.tU, B);
            g.Silu(g.tG, g.tU, (long)B * Ffn);
            g.MatMulGpu(st.Down.Gpu!, g.tG, g.tAo, B);
            g.Somma(g.tX, g.tAo, (long)B * D);
        }
        var logits = new float[Vocab];
        if (LogitDa < pos0 + B)   // prova --confronta: logit anche dei token prima dell'ultimo
        {
            g.RmsNorm(g.tX, gOutNorm, g.tXb, B, D, Eps);
            g.MatMulGpu(Out.Gpu!, g.tXb, g.tL, B);
            g.LeggiLogit(B - 1, logits);
            for (int b = 0; b < B; b++)
                if (pos0 + b >= LogitDa) { var r = new float[Vocab]; g.LeggiLogit(b, r); LogitRighe.Add(r); }
        }
        else
        {
            g.RmsNorm(g.tX + (ulong)((long)(B - 1) * D * 4), gOutNorm, g.tXb, 1, D, Eps);
            g.MatMulGpu(Out.Gpu!, g.tXb, g.tL, 1);
            g.LeggiLogit(0, logits);
        }
        Tempi.Segna("strati e uscita (tutto sulla GPU)", t);
        return logits;
    }

    /// --controlla: un pezzo di testo calcolato TUTTO sulla GPU e nel modo di prima (norme, rope e somme sulla CPU):
    /// i logit devono essere uguali a meno di arrotondamenti, e la parola scelta la stessa.
    public bool ControllaTutto()
    {
        if (!TuttoGpu) { Console.WriteLine("(calcolo tutto sulla GPU non attivo: niente da confrontare)"); return true; }
        var toks = Tok.Codifica("La capitale d'Italia è Roma. Il fiume che attraversa la città si chiama Tevere e nasce sul monte Fumaiolo,"
                                + " in Emilia-Romagna; scorre per 405 chilometri prima di arrivare al mar Tirreno.").ToArray();
        float[][] Giro(bool tutto)
        {
            TuttoGpu = tutto; var r = new List<float[]>();
            int n0 = Math.Min(toks.Length - 8, 30);   // 30 e 3 token (gruppi da 4 incompleti), poi uno alla volta
            r.Add(Avanti(toks[..n0], 0)); r.Add(Avanti(toks[n0..(n0 + 3)], n0));
            for (int i = n0 + 3; i < toks.Length; i++) r.Add(Avanti(new[] { toks[i] }, i));
            return r.ToArray();
        }
        var a = Giro(false); var b = Giro(true);
        TuttoGpu = true;
        double peggiore = 0; int uguali = 0;
        for (int i = 0; i < a.Length; i++)
        {
            float mx = a[i].Max(Math.Abs); double d = 0;
            for (int j = 0; j < a[i].Length; j++) d = Math.Max(d, Math.Abs(a[i][j] - b[i][j]));
            peggiore = Math.Max(peggiore, d / mx);
            if (Array.IndexOf(a[i], a[i].Max()) == Array.IndexOf(b[i], b[i].Max())) uguali++;
        }
        bool ok = peggiore < 2e-3 && uguali == a.Length;
        Console.WriteLine(ok
            ? $"✔ token intero TUTTO sulla GPU uguale al modo di prima ({a.Length} passate, differenza peggiore {peggiore:E1} dei logit, stessa parola {uguali}/{a.Length})."
            : $"✘ token intero TUTTO sulla GPU DIVERSO dal modo di prima: differenza {peggiore:E1}, stessa parola {uguali}/{a.Length}");
        return ok;
    }

    /// Attenzione sulla CPU (memoria della conversazione in RAM, float32).
    void AttenzioneCpu(int l, int pos0, int B, float[][] q, float[][] att, float scala)
    {
        int hd = DimTesta, kvDim = NTesteKV * hd, grp = NTeste / NTesteKV;
        AttCpu.Calcola(q, att, KC[l], VC[l], pos0, NTeste, NTesteKV, hd, scala);
    }

    /// Fa f(b) per ogni token: con più token in parallelo sui core (i token sono indipendenti), con uno o due direttamente.
    static void PerB(int B, Action<int> f)
    {
        if (B <= 2) { for (int b = 0; b < B; b++) f(b); return; }
        Parallel.For(0, B, f);
    }

    /// Array di lavoro azzerati, riusati da una passata all'altra (Arena): valgono solo fino al prossimo Arena.Reset().
    public static float[][] Alloc(int b, int n) { var a = new float[b][]; for (int i = 0; i < b; i++) a[i] = Arena.Prendi(n); return a; }
    public static float[][] AllocNuovo(int b, int n) { var a = new float[b][]; for (int i = 0; i < b; i++) a[i] = new float[n]; return a; }

    void RmsNorm(ReadOnlySpan<float> x, float[] w, Span<float> o)
    {
        float ss = Dot(x, x) / x.Length;
        float inv = 1f / MathF.Sqrt(ss + Eps);
        for (int i = 0; i < x.Length; i++) o[i] = x[i] * inv * w[i];
    }

    void Rope(Span<float> v, int p)
    {
        int half = DimTesta / 2;
        for (int i = 0; i < half; i++)
        {
            double a = p * invFreq[i]; float c = (float)Math.Cos(a), s = (float)Math.Sin(a);
            float x0 = v[i], x1 = v[i + half];
            v[i] = x0 * c - x1 * s; v[i + half] = x0 * s + x1 * c;
        }
    }

    /// Più moltiplicazioni indipendenti: quelle in VRAM sulla GPU, le altre insieme in un solo passaggio CPU.
    void Esegui(params (Matrice W, float[][] xs, float[][] ys)[] l)
    {
        var cpu = new List<MatCpu.Compito>();
        foreach (var (W, xs, ys) in l)
            if (W.Gpu != null) G!.MatMul(W.Gpu, xs, ys); else cpu.Add(new(W.L, 0, W.Righe, W.Colonne, xs, ys, W.Costo));
        MatCpu.Tutti(cpu);
    }

    /// ys[b] = W · xs[b]: sulla GPU se la matrice è nella VRAM, altrimenti sulla CPU.
    void MatMul(Matrice W, float[][] xs, float[][] ys)
    {
        if (W.Gpu != null) G!.MatMul(W.Gpu, xs, ys);
        else MatMulCpu(W, xs, ys);
    }

    /// ys[b] = W · xs[b] sulla CPU (MatCpu: 4 righe alla volta, ogni riga convertita una volta per tutti i token).
    public static void MatMulCpu(Matrice W, float[][] xs, float[][] ys) => MatCpu.Uno(W.L, 0, W.Righe, W.Colonne, xs, ys, W.Costo);

    static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var va = MemoryMarshal.Cast<float, Vector<float>>(a); var vb = MemoryMarshal.Cast<float, Vector<float>>(b[..a.Length]);
        var acc = Vector<float>.Zero;
        for (int i = 0; i < va.Length; i++) acc += va[i] * vb[i];
        float s = Vector.Dot(acc, Vector<float>.One);
        for (int i = va.Length * Vector<float>.Count; i < a.Length; i++) s += a[i] * b[i];
        return s;
    }
}

