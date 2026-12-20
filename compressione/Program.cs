// GgufCompressione: misura quanto si possono comprimere SENZA PERDITA i pesi BF16 di un modello GGUF.
// Confronta zip/brotli sul file grezzo con il metodo "esponenti separati" (come ZipNN / DFloat11).
// Uso: GgufCompressione.exe <modello.gguf>
using System.Diagnostics;
using System.IO.Compression;
using System.Text;

Versione.Controlla(args);
if (args.Length < 1) { Console.WriteLine("Uso: GgufCompressione.exe <modello.gguf>"); return 1; }
string input = args[0];
if (!File.Exists(input)) { Console.WriteLine("File non trovato: " + Path.GetFullPath(input)); Console.WriteLine("Controlla il percorso (maiuscole/minuscole contano su Ubuntu)."); return 1; }
var rep = new StringBuilder();
void P(string s = "") { Console.WriteLine(s); rep.AppendLine(s); }

// ---------- lettura intestazione GGUF ----------
List<(string nome, ulong n, uint tipo, long off)> tensori;
Dictionary<string, object?> meta;
long dataStart, fileLen;
using (var fs = new FileStream(input, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20))
{
    try
    {
        var (m, tens, ds) = LettoreGguf.Leggi(fs, elenchi: false);   // comune/LettoreGguf.cs
        meta = m; dataStart = ds; fileLen = fs.Length;
        tensori = tens.Select(t => (t.Nome, (ulong)t.Pesi, t.Tipo, t.Off)).ToList();
    }
    catch (Exception) when (!IsGguf(fs)) { Console.WriteLine("Non è un file GGUF."); return 1; }
}
static bool IsGguf(FileStream fs) { fs.Position = 0; var b = new byte[4]; return fs.Read(b) == 4 && Encoding.ASCII.GetString(b) == "GGUF"; }

var nomiTipo = new Dictionary<uint, string> { [0] = "F32", [1] = "F16", [30] = "BF16", [8] = "Q8_0", [12] = "Q4_K", [14] = "Q6_K" };
P($"Modello: {meta.GetValueOrDefault("general.name")}  ({meta.GetValueOrDefault("general.architecture")})   file {Path.GetFileName(input)}");
P($"Dimensione file: {Mb(fileLen)}   intestazione: {Mb(dataStart)}   tensori: {tensori.Count}");
foreach (var g in tensori.GroupBy(t => t.tipo))
{
    ulong np = g.Aggregate(0UL, (s, t) => s + t.n);
    P($"  {nomiTipo.GetValueOrDefault(g.Key, "tipo " + g.Key),-5} {g.Count(),4} tensori  {np,16:N0} pesi");
}

// ---------- blocchi da analizzare (solo BF16) ----------
const int CH = 16 << 20; // 16 MB per blocco, compressi in modo indipendente
var bf = tensori.Select((t, i) => (t, i)).Where(x => x.t.tipo == 30).ToList();
if (bf.Count == 0) { P("\nNessun tensore BF16: il modello è già quantizzato, il test non ha senso."); return 0; }
long byteBf = 0;
var blocchi = new List<(int ti, long pos, int len)>();
foreach (var (t, i) in bf)
{
    long tot = (long)t.n * 2; byteBf += tot;
    for (long p = 0; p < tot; p += CH) blocchi.Add((i, dataStart + t.off + p, (int)Math.Min(CH, tot - p)));
}
long byteAltro = fileLen - byteBf; // intestazione + tensori non BF16 + padding: lasciati come sono

var histExpT = new Dictionary<int, long[]>(); foreach (var (_, i) in bf) histExpT[i] = new long[256];
var histExp = new long[256]; var histSm = new long[256];
long zRaw = 0, bRaw = 0, zExp = 0, bExp = 0, zSm = 0, fatti = 0;
var sw = Stopwatch.StartNew(); long ultimaStampa = 0; object lk = new();
P($"\nAnalisi di {Mb(byteBf)} di pesi BF16 in {blocchi.Count} blocchi da 16 MB, {Environment.ProcessorCount} thread...");

using (var h = File.OpenHandle(input, FileMode.Open, FileAccess.Read, FileShare.Read, FileOptions.RandomAccess))
{
    Parallel.ForEach(blocchi, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount },
        () => (raw: new byte[CH], exp: new byte[CH / 2], sm: new byte[CH / 2], dst: new byte[BrotliEncoder.GetMaxCompressedLength(CH)]),
        (b, _, w) =>
        {
            int letti = 0;
            while (letti < b.len) { int r = RandomAccess.Read(h, w.raw.AsSpan(letti, b.len - letti), b.pos + letti); if (r <= 0) throw new EndOfStreamException(); letti += r; }
            int n = b.len / 2;
            var he = new long[256]; var hs = new long[256];
            for (int i = 0; i < n; i++)
            {
                int u = w.raw[2 * i] | (w.raw[2 * i + 1] << 8);   // BF16: s eeeeeeee mmmmmmm
                int e = (u >> 7) & 0xFF, s = ((u >> 8) & 0x80) | (u & 0x7F);
                w.exp[i] = (byte)e; w.sm[i] = (byte)s; he[e]++; hs[s]++;
            }
            long a1 = Defl(w.raw, b.len), a2 = Brot(w.raw, b.len, w.dst), a3 = Defl(w.exp, n), a4 = Brot(w.exp, n, w.dst), a5 = Defl(w.sm, n);
            lock (lk)
            {
                var ht = histExpT[b.ti];
                for (int k = 0; k < 256; k++) { ht[k] += he[k]; histExp[k] += he[k]; histSm[k] += hs[k]; }
                zRaw += a1; bRaw += a2; zExp += a3; bExp += a4; zSm += a5; fatti += b.len;
                if (sw.ElapsedMilliseconds - ultimaStampa > 1000)
                {
                    ultimaStampa = sw.ElapsedMilliseconds;
                    Console.Write($"\r  {fatti * 100.0 / byteBf:F1}%   {fatti / 1048576.0 / sw.Elapsed.TotalSeconds:N0} MB/s   ");
                }
            }
            return w;
        }, _ => { });
}
Console.WriteLine();
double sec = sw.Elapsed.TotalSeconds;

// ---------- Huffman per tensore (come DFloat11) ed entropia ----------
long nPesi = byteBf / 2;
double bitHuff = 0, bitEntT = 0;
foreach (var ht in histExpT.Values)
{
    var len = Huffman(ht);
    for (int k = 0; k < 256; k++) bitHuff += ht[k] * (double)len[k];
    bitHuff += 256 * 8; // tabella dei codici salvata con ogni tensore
    bitEntT += Entropia(ht) * ht.Sum();
}
double hExp = Entropia(histExp), hSm = Entropia(histSm);
int espUsati = histExp.Count(x => x > 0);
long smRaw = nPesi; // segno+mantissa: 1 byte per peso, lasciato com'è
long huffByte = (long)Math.Ceiling(bitHuff / 8);

P($"\nFatto in {sec:N0} s ({byteBf / 1048576.0 / sec:N0} MB/s).");
P($"\nEsponente (8 bit): usati {espUsati} valori su 256, entropia {hExp:F2} bit (per tensore {bitEntT / nPesi:F2} bit)");
P($"Segno+mantissa (8 bit): entropia {hSm:F2} bit  → {(hSm > 7.9 ? "praticamente casuali, non comprimibili" : "comprimibili in parte")}");
var top = histExp.Select((c, e) => (c, e)).OrderByDescending(x => x.c).Take(8);
P("Esponenti più usati: " + string.Join("  ", top.Select(x => $"{x.e}={x.c * 100.0 / nPesi:F1}%")));

P($"\n{"Metodo",-58}{"Dimensione",14}{"Risparmio",12}");
void Riga(string m, long dim) => P($"{m,-58}{Mb(dim),14}{(1 - (double)dim / fileLen) * 100,11:F1}%");
Riga("Originale", fileLen);
Riga("ZIP (Deflate) sul file grezzo", byteAltro + zRaw);
Riga("Brotli q5 sul file grezzo", byteAltro + bRaw);
Riga("Esponenti separati: esp. ZIP, segno+mantissa ZIP", byteAltro + zExp + Math.Min(zSm, smRaw));
Riga("Esponenti separati: esp. Brotli, segno+mantissa grezzi", byteAltro + bExp + smRaw);
Riga("Esponenti separati: esp. Huffman per tensore (DFloat11)", byteAltro + huffByte + smRaw);
Riga("Limite teorico (entropia esponenti per tensore)", byteAltro + (long)(bitEntT / 8) + smRaw);
P($"\nBit per peso: originale 16   ·   Huffman {(huffByte + smRaw) * 8.0 / nPesi:F2}   ·   limite {(bitEntT / 8 + smRaw) * 8.0 / nPesi:F2}");

string fileRep = Path.Combine(AppContext.BaseDirectory, "risultati_" + Path.GetFileNameWithoutExtension(input) + ".txt");
File.WriteAllText(fileRep, rep.ToString());
Console.WriteLine($"\nRisultati salvati in {fileRep}");
return 0;

static string Mb(long b) => b >= 1L << 30 ? $"{b / 1073741824.0:N2} GB" : $"{b / 1048576.0:N1} MB";

static long Defl(byte[] b, int n)
{
    var c = new Contatore();
    using (var d = new DeflateStream(c, CompressionLevel.Optimal, true)) d.Write(b, 0, n);
    return c.N;
}

static long Brot(byte[] b, int n, byte[] dst) =>
    BrotliEncoder.TryCompress(b.AsSpan(0, n), dst, out int w, 5, 22) ? w : n;

static double Entropia(long[] h)
{
    double tot = h.Sum(), e = 0;
    if (tot == 0) return 0;
    foreach (var c in h) if (c > 0) { double p = c / tot; e -= p * Math.Log2(p); }
    return e;
}

static int[] Huffman(long[] f)
{
    var len = new int[256];
    var pq = new PriorityQueue<int, long>();
    var parent = new int[512]; Array.Fill(parent, -1);
    int nodi = 256;
    for (int i = 0; i < 256; i++) if (f[i] > 0) pq.Enqueue(i, f[i]);
    if (pq.Count == 1) { len[pq.Dequeue()] = 1; return len; }
    while (pq.Count > 1)
    {
        pq.TryDequeue(out int x, out long px); pq.TryDequeue(out int y, out long py);
        parent[x] = nodi; parent[y] = nodi; pq.Enqueue(nodi++, px + py);
    }
    for (int i = 0; i < 256; i++)
        if (f[i] > 0) { int d = 0; for (int p = i; parent[p] >= 0; p = parent[p]) d++; len[i] = d; }
    return len;
}

sealed class Contatore : Stream
{
    public long N;
    public override void Write(byte[] buffer, int offset, int count) => N += count;
    public override void Write(ReadOnlySpan<byte> buffer) => N += buffer.Length;
    public override bool CanRead => false; public override bool CanSeek => false; public override bool CanWrite => true;
    public override long Length => N; public override long Position { get => N; set => throw new NotSupportedException(); }
    public override void Flush() { }
    public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
    public override void SetLength(long value) => throw new NotSupportedException();
}

