// GgufChatQ — copia di GgufChat che in più fa girare i modelli QUANTIZZATI (Q4_K, Q5_K, Q6_K, Q8_0, F16).
// Come GgufChat accetta anche il .ggufz compresso e il .gguf BF16.
//
// Uso:  GgufChatQ.exe <modello.gguf|modello.ggufz> [--prompt "testo"] [--max 512] [--temp 0.7] [--ctx N (senza: automatico)] [--pensa]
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

int ripeti = 1;
string? percorso = null, promptUnico = null;
int ctx = 0, maxTok = 512; float temp = 0.7f; bool pensa = false, bench = false; string? controlla = null;
string? confronta = null; int pezzi = -1;   // prova --confronta (Confronta.cs)
var op = new Opzioni(args, "GgufChatQ");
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
        case "--controlla": controlla = op.Testo(); break;
        default: if (op.Posizionale()) percorso = op.Nome; break;
    }
if (percorso == null)
{
    Console.WriteLine("Uso: GgufChatQ.exe <modello.gguf|modello.ggufz> [--prompt \"testo\"] [--max 512] [--temp 0.7] [--ctx N (senza: automatico)] [--pensa]");
    return 1;
}

foreach (var f in new[] { percorso, controlla })
    if (f != null && !File.Exists(f)) { Console.WriteLine("File non trovato: " + Path.GetFullPath(f)); Console.WriteLine("Controlla il percorso (maiuscole/minuscole contano su Ubuntu)."); return 1; }

var swc = Stopwatch.StartNew();
var m = Modello.Carica(percorso, ctx);
ctx = m.Ctx;
Console.WriteLine($"Pronto in {swc.Elapsed.TotalSeconds:N0} s.  RAM usata dai pesi: {m.BytePesi / 1073741824.0:N2} GB" +
                  (m.Compresso ? " (COMPRESSI)" : $" ({m.Formato})"));
if (controlla != null) return m.Controlla(controlla) ? 0 : 2;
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
}

sealed partial class Modello
{
    public int D, NStrati, NTeste, NTesteKV, DimTesta, Ffn, Vocab, Ctx; public float Eps; public double BaseRope;
    public Matrice Emb = null!, Out = null!; public float[] OutNorm = null!;
    public Strato[] S = null!;
    public ushort[][] KC = null!, VC = null!;   // memoria della conversazione in FP16
    /// Token del prompt letti in una passata (ogni riga dei pesi convertita una volta per tutti).
    public int Blocco = 256;
    public int CtxModello = int.MaxValue, Cap;
    /// Byte di memoria per ogni token di contesto (cache K e V di tutti gli strati, FP16).
    public long BytePerToken => 2L * NStrati * NTesteKV * DimTesta * 2;
    public Tokenizer Tok = null!;
    public HashSet<int> Fine = new();
    public bool Compresso; public long BytePesi; public string Formato = "";
    public Dictionary<string, (long abs, Matrice m)> Pesi = new();
    double[] invFreq = null!;

    /// Velocità pura: decomprime tutte le righe di tutti i pesi una volta.
    public void Bench()
    {
        var sw = Stopwatch.StartNew(); long n = 0;
        foreach (var (_, w) in Pesi.Values)
        {
            Parallel.ForEach(Partitioner.Create(0, w.Righe, Math.Max(8, w.Righe / (Environment.ProcessorCount * 16))),
                () => new float[w.Colonne], (rg, _, buf) => { for (int r = rg.Item1; r < rg.Item2; r++) w.Riga(r, buf); return buf; }, _ => { });
            n += (long)w.Righe * w.Colonne;
        }
        double s = sw.Elapsed.TotalSeconds;
        Console.WriteLine($"Bench: {n:N0} pesi decompressi in {s:N2} s = {n / s / 1e6:N0} milioni di pesi/s ({n * 2 / s / 1073741824.0:N2} GB/s di BF16)");
    }

    /// Confronta OGNI peso decompresso con il BF16 del .gguf originale.
    public bool Controlla(string originale)
    {
        using var h = File.OpenHandle(originale, FileMode.Open, FileAccess.Read, FileShare.Read);
        long diversi = 0, tot = 0; var sw = Stopwatch.StartNew();
        foreach (var (nome, (abs, w)) in Pesi)
        {
            int cols = w.Colonne;
            Parallel.ForEach(Partitioner.Create(0, w.Righe, 128), () => new float[cols], (rg, _, buf) =>
            {
                var orig = new ushort[(rg.Item2 - rg.Item1) * cols];
                LeggiTutto(h, MemoryMarshal.AsBytes(orig.AsSpan()), abs + (long)rg.Item1 * cols * 2);
                long d = 0;
                for (int r = rg.Item1; r < rg.Item2; r++)
                {
                    w.Riga(r, buf);
                    int b = (r - rg.Item1) * cols;
                    for (int k = 0; k < cols; k++) if ((BitConverter.SingleToUInt32Bits(buf[k]) >> 16) != orig[b + k]) d++;
                }
                if (d > 0) Interlocked.Add(ref diversi, d);
                return buf;
            }, _ => { });
            tot += (long)w.Righe * cols;
            Console.Write($"\r  controllati {tot:N0} pesi   ");
        }
        Console.WriteLine($"\nControllo in {sw.Elapsed.TotalSeconds:N0} s: " +
                          (diversi == 0 ? $"✔ tutti i {tot:N0} pesi IDENTICI all'originale." : $"✘ {diversi:N0} pesi DIVERSI!"));
        return diversi == 0;
    }


    // ------------------------------------------------------------------ caricamento
    public static Modello Carica(string path, int ctx)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 22);
        var magic = new byte[4]; fs.ReadExactly(magic);
        fs.Position = 0;
        bool z = Encoding.ASCII.GetString(magic) == "GGZ1";
        Console.WriteLine($"Carico {Path.GetFileName(path)} ({fs.Length / 1073741824.0:N2} GB) {(z ? "COMPRESSO" : "normale")}...");

        var rawReg = new List<(long off, byte[] d)>();
        var bfReg = new Dictionary<long, (byte[] lens, byte[][] ex, byte[][] sm)>();
        Dictionary<string, object?> meta; List<TInfo> tens; long ds;
        if (z)
        {
            var br = new BinaryReader(fs);
            br.ReadBytes(4); long len = br.ReadInt64(); int nReg = br.ReadInt32(); int ultimaPerc = -1;
            for (int r = 0; r < nReg; r++)
            {
                bool bf = br.ReadByte() == 1; long off = br.ReadInt64(), rlen = br.ReadInt64();
                if (!bf) { var d = new byte[rlen]; fs.ReadExactly(d); rawReg.Add((off, d)); }
                else
                {
                    var lens = br.ReadBytes(256); int nCh = br.ReadInt32();
                    var ex = new byte[nCh][]; var sm = new byte[nCh][];
                    for (int c = 0; c < nCh; c++)
                    {
                        int cnt = br.ReadInt32(), el = br.ReadInt32();
                        ex[c] = new byte[el + 8]; fs.ReadExactly(ex[c], 0, el);
                        sm[c] = new byte[cnt]; fs.ReadExactly(sm[c]);
                    }
                    bfReg[off] = (lens, ex, sm);
                }
                int perc = (int)(fs.Position * 100 / fs.Length);
                if (perc != ultimaPerc) { ultimaPerc = perc; Console.Write($"\r  lettura {perc}%   "); }
            }
            Console.WriteLine();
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
            Ctx = ctx, Compresso = z,
        };
        if (meta.TryGetValue($"{arch}.context_length", out var cl) && cl != null) mo.CtxModello = Convert.ToInt32(cl);
        Console.WriteLine($"  {meta.GetValueOrDefault("general.name")}: {mo.NStrati} strati, dim {mo.D}, teste {mo.NTeste}/{mo.NTesteKV}x{mo.DimTesta}, " +
                          $"ffn {mo.Ffn}, rope {mo.BaseRope}, eps {mo.Eps}");

        // tensori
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
                if (z)
                {
                    var (lens, ex, sm) = bfReg[abs];
                    mat[t.Nome] = new MatriceZ { Righe = rows, Colonne = cols, Tab = TabellaDecodifica(lens), Ex = ex, Sm = sm };
                }
                else
                {
                    var d = new ushort[n]; LeggiTutto(h!, MemoryMarshal.AsBytes(d.AsSpan()), abs);
                    mat[t.Nome] = new MatriceBF16 { Righe = rows, Colonne = cols, D = d };
                }
            }
            else if (t.Tipo == 1 && !z) // F16
            {
                var d = new ushort[n]; LeggiTutto(h!, MemoryMarshal.AsBytes(d.AsSpan()), abs);
                mat[t.Nome] = new MatriceF16 { Righe = (int)(n / t.Dims[0]), Colonne = (int)t.Dims[0], D = d };
            }
            else if (MatriceQ.Tipi.TryGetValue(t.Tipo, out var qi) && !z) // quantizzati
            {
                int cols = (int)t.Dims[0], rows = (int)(n / cols);
                int bpr = cols / qi.qk * qi.sz;
                long tot = (long)bpr * rows;
                if (tot > Array.MaxLength) throw new Exception($"tensore {t.Nome} troppo grande ({tot:N0} byte)");
                var d = new byte[tot]; LeggiTutto(h!, d, abs);
                mat[t.Nome] = new MatriceQ { Righe = rows, Colonne = cols, Tipo = t.Tipo, BytePerRiga = bpr, D = d };
            }
            else throw new Exception($"tensore {t.Nome}: tipo {t.Tipo} non supportato (supportati: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K)");
        }
        if (z)
        {
            var swi = Stopwatch.StartNew();
            Parallel.ForEach(mat.Values.OfType<MatriceZ>(), new ParallelOptions { MaxDegreeOfParallelism = 2 }, mz => { mz.Indicizza(); mz.CreaMulti(); });
            Console.WriteLine($"  indice delle righe creato in {swi.Elapsed.TotalSeconds:N1} s");
        }
        mo.BytePesi = mat.Values.Sum(x => x.Byte) + vet.Values.Sum(v => v.LongLength * 4);
        var nomiTipo = new Dictionary<uint, string> { [0] = "F32", [1] = "F16", [30] = "BF16" };
        foreach (var kv in MatriceQ.Tipi) nomiTipo[kv.Key] = kv.Value.nome;
        mo.Formato = string.Join(" + ", tens.Where(t => t.Tipo != 0).GroupBy(t => t.Tipo).OrderByDescending(g => g.Count())
                                            .Select(g => nomiTipo.GetValueOrDefault(g.Key, "tipo " + g.Key)));
        foreach (var t in tens) if (t.Tipo == 30) mo.Pesi[t.Nome] = (ds + t.Off, mat[t.Nome]);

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
        mo.Ctx = mo.ScegliCtx(ctx);
        mo.KC = new ushort[mo.NStrati][]; mo.VC = new ushort[mo.NStrati][];
        for (int l = 0; l < mo.NStrati; l++) { mo.KC[l] = Array.Empty<ushort>(); mo.VC[l] = Array.Empty<ushort>(); }
        mo.invFreq = new double[mo.DimTesta / 2];
        for (int i = 0; i < mo.DimTesta / 2; i++) mo.invFreq[i] = 1.0 / Math.Pow(mo.BaseRope, 2.0 * i / mo.DimTesta);

        mo.Tok = new Tokenizer((string[])meta["tokenizer.ggml.tokens"]!, (int[])meta["tokenizer.ggml.token_type"]!,
                               (string[])meta["tokenizer.ggml.merges"]!);
        if (meta.TryGetValue("tokenizer.ggml.eos_token_id", out var eos)) mo.Fine.Add(Convert.ToInt32(eos));
        foreach (var sp in new[] { "<|im_end|>", "<|endoftext|>" }) if (mo.Tok.Id(sp) is int id) mo.Fine.Add(id);
        return mo;
    }

    static ushort[] TabellaDecodifica(byte[] lens)
    {
        var codes = new ulong[256]; ulong code = 0; int prev = 0;
        foreach (int s in Enumerable.Range(0, 256).Where(s => lens[s] > 0).OrderBy(s => lens[s]).ThenBy(s => s))
        { code <<= lens[s] - prev; prev = lens[s]; codes[s] = code++; }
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
    public int ScegliCtx(int chiesto)
    {
        long bpt = Math.Max(1, BytePerToken), tot = Memoria.Totale(), lib = Memoria.Disponibile();
        long riserva = Math.Max(4L << 30, tot / 10);
        long ctxRam = Math.Max(0, lib - riserva) / bpt;
        long maxArr = Array.MaxLength / Math.Max(1, NTesteKV * DimTesta);
        long c = chiesto > 0 ? Math.Min(chiesto, Math.Min((long)CtxModello, maxArr))
                             : Math.Max(Math.Min(512, CtxModello), Math.Min(Math.Min((long)CtxModello, ctxRam), maxArr));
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
        int B = toks.Length, hd = DimTesta, qDim = NTeste * hd, kvDim = NTesteKV * hd, grp = NTeste / NTesteKV;
        float scala = 1f / MathF.Sqrt(hd);
        Cresci(pos0 + B);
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
            MatCpu.Tutti(new MatCpu.Compito[] { new(st.Wq.L, 0, st.Wq.Righe, st.Wq.Colonne, xb, q, st.Wq.Costo), new(st.Wk.L, 0, st.Wk.Righe, st.Wk.Colonne, xb, k, st.Wk.Costo), new(st.Wv.L, 0, st.Wv.Righe, st.Wv.Colonne, xb, v, st.Wv.Costo) });
            t = Tempi.Segna("proiezioni q/k/v", t);
            PerB(B, b =>
            {
                int p = pos0 + b;
                for (int hh = 0; hh < NTeste; hh++) { var sp = q[b].AsSpan(hh * hd, hd); RmsNorm(sp, st.QNorm, sp); Rope(sp, p); }
                for (int hh = 0; hh < NTesteKV; hh++) { var sp = k[b].AsSpan(hh * hd, hd); RmsNorm(sp, st.KNorm, sp); Rope(sp, p); }
                AttCpu.Scrivi(k[b], KC[l], (long)p * kvDim); AttCpu.Scrivi(v[b], VC[l], (long)p * kvDim);
            });
            AttCpu.Calcola(q, att, KC[l], VC[l], pos0, NTeste, NTesteKV, hd, scala);
            t = Tempi.Segna("attenzione (norme q/k, rope, punteggi)", t);
            MatMul(st.Wo, att, o); t = Tempi.Segna("proiezione uscita attenzione", t);
            PerB(B, b => { for (int i = 0; i < D; i++) x[b][i] += o[b][i]; });

            PerB(B, b => RmsNorm(x[b], st.FfnNorm, xb[b])); t = Tempi.Segna("norme e somme", t);
            MatCpu.Tutti(new MatCpu.Compito[] { new(st.Gate.L, 0, st.Gate.Righe, st.Gate.Colonne, xb, g, st.Gate.Costo), new(st.Up.L, 0, st.Up.Righe, st.Up.Colonne, xb, u, st.Up.Costo) });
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

    /// Fa f(b) per ogni token: con più token in parallelo sui core (i token sono indipendenti), con uno o due direttamente.
    static void PerB(int B, Action<int> f)
    {
        if (B <= 2) { for (int b = 0; b < B; b++) f(b); return; }
        Parallel.For(0, B, f);
    }

    /// Array di lavoro azzerati, riusati da una passata all'altra (Arena): valgono solo fino al prossimo Arena.Reset().
    static float[][] Alloc(int b, int n) { var a = new float[b][]; for (int i = 0; i < b; i++) a[i] = Arena.Prendi(n); return a; }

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

    /// ys[b] = W · xs[b] sulla CPU (MatCpu: 4 righe alla volta, ogni riga convertita una volta per tutti i token).
    static void MatMul(Matrice W, float[][] xs, float[][] ys) => MatCpu.Uno(W.L, 0, W.Righe, W.Colonne, xs, ys, W.Costo);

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

