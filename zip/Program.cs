// GgufZip — compressione SENZA PERDITA dei pesi BF16 di un modello GGUF.
// Metodo (come DFloat11): di ogni peso BF16 (s eeeeeeee mmmmmmm) l'esponente viene codificato con Huffman
// (un codice per tensore, lunghezza max 16 bit), segno+mantissa restano 1 byte grezzo.
// Tutto il resto del file (intestazione, tensori F32, padding) è copiato così com'è → il file ricostruito è IDENTICO.
// I tensori si leggono a pezzi da 512 MB: vanno bene anche quelli oltre i 2 GB (es. token_embd e output di Qwen3.8-27B,
// 2,54 GB) senza tenerli interi in RAM. Prima questa versione si chiamava GgufZipGrande: il .ggufz è lo stesso di prima.
//
// Uso:
//   GgufZip.exe comprimi   <modello.gguf>  [uscita.ggufz]
//   GgufZip.exe decomprimi <modello.ggufz> [uscita.gguf]
//   GgufZip.exe verifica   <modello.ggufz> <originale.gguf>   (decomprime in memoria e confronta byte per byte)
using System.Diagnostics;
using System.Text;

Versione.Controlla(args);
if (args.Length < 2) { Uso(); return 1; }
foreach (var f in args.Skip(1).Take(args[0].Equals("verifica", StringComparison.OrdinalIgnoreCase) ? 2 : 1))
    if (!File.Exists(f)) { Console.WriteLine("File non trovato: " + Path.GetFullPath(f)); Console.WriteLine("Controlla il percorso (maiuscole/minuscole contano su Ubuntu)."); return 1; }
try
{
    switch (args[0].ToLowerInvariant())
    {
        case "comprimi": Gz.Comprimi(args[1], args.Length > 2 ? args[2] : args[1] + "z"); break;
        case "decomprimi":
            Gz.Decomprimi(args[1], args.Length > 2 ? args[2] : Path.ChangeExtension(args[1], null) + "_ricostruito.gguf", null); break;
        case "verifica":
            if (args.Length < 3) { Uso(); return 1; }
            return Gz.Decomprimi(args[1], null, args[2]) ? 0 : 2;
        default: Uso(); return 1;
    }
}
catch (Exception ex) { Console.WriteLine("\nERRORE: " + ex.Message); return 1; }
return 0;

static void Uso() => Console.WriteLine(
    "Uso:\n  GgufZip.exe comprimi   <modello.gguf>  [uscita.ggufz]\n" +
    "  GgufZip.exe decomprimi <modello.ggufz> [uscita.gguf]\n  GgufZip.exe verifica   <modello.ggufz> <originale.gguf>");

static class Gz
{
    const int MaxLen = 16;            // lunghezza massima di un codice Huffman (tabella di decodifica da 65536 voci)
    const int ChunkPesi = 4 << 20;    // 4M pesi per blocco (8 MB di BF16): i blocchi si (de)comprimono in parallelo
    const int RawPezzo = 16 << 20;
    const int Gruppo = 64;            // blocchi letti insieme (64 x 8 MB = 512 MB): così anche i tensori oltre i 2 GB passano
    static readonly byte[] Magic = Encoding.ASCII.GetBytes("GGZ1");

    // ---------------------------------------------------------------- lettura struttura GGUF
    record Tensore(string Nome, ulong N, uint Tipo, long Off);

    static (List<Tensore> t, long dataStart, long len, string nome) LeggiGguf(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
        var (meta, tens, ds) = LettoreGguf.Leggi(fs, elenchi: false);   // comune/LettoreGguf.cs
        return (tens.Select(t => new Tensore(t.Nome, (ulong)t.Pesi, t.Tipo, t.Off)).ToList(), ds, fs.Length,
                meta.GetValueOrDefault("general.name")?.ToString() ?? "?");
    }

    // ---------------------------------------------------------------- COMPRESSIONE
    public static void Comprimi(string input, string output)
    {
        var (tens, ds, len, nome) = LeggiGguf(input);
        Console.WriteLine($"Comprimo {Path.GetFileName(input)}  ({nome}, {Gb(len)}, {tens.Count} tensori)");

        // il file diventa una sequenza di regioni: grezze (copiate) o BF16 (compresse)
        var reg = new List<(bool bf, long off, long len, string nome)>();
        long cur = 0;
        foreach (var t in tens.Where(t => t.Tipo == 30).OrderBy(t => t.Off))
        {
            long abs = ds + t.Off;
            if (abs > cur) reg.Add((false, cur, abs - cur, ""));
            reg.Add((true, abs, (long)t.N * 2, t.Nome)); cur = abs + (long)t.N * 2;
        }
        if (cur < len) reg.Add((false, cur, len - cur, ""));
        if (!reg.Any(r => r.bf)) throw new Exception("nessun tensore BF16 (modello già quantizzato?)");

        var sw = Stopwatch.StartNew(); double secCodifica = 0;
        using var h = File.OpenHandle(input, FileMode.Open, FileAccess.Read, FileShare.Read, FileOptions.SequentialScan);
        using var ofs = new FileStream(output, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 22);
        using var bw = new BinaryWriter(ofs);
        bw.Write(Magic); bw.Write(len); bw.Write(reg.Count);

        long fatti = 0; int nr = 0;
        var buf = new byte[RawPezzo];
        foreach (var r in reg)
        {
            nr++;
            bw.Write(r.bf ? (byte)1 : (byte)0); bw.Write(r.off); bw.Write(r.len);
            if (!r.bf)
            {
                for (long p = 0; p < r.len; p += RawPezzo)
                {
                    int n = (int)Math.Min(RawPezzo, r.len - p);
                    LeggiTutto(h, buf.AsSpan(0, n), r.off + p); bw.Write(buf, 0, n);
                }
            }
            else
            {
                // tensore BF16 letto a GRUPPI di blocchi (anche se supera i 2 GB): 1° giro istogramma, 2° giro codifica
                var swc = Stopwatch.StartNew();
                long nPesi = r.len / 2;
                int nCh = (int)((nPesi + ChunkPesi - 1) / ChunkPesi);
                var data = new byte[(int)Math.Min(r.len, (long)Gruppo * ChunkPesi * 2)];
                var hist = new long[256]; object lk = new();
                for (int c0 = 0; c0 < nCh; c0 += Gruppo)
                {
                    int c1 = Math.Min(nCh, c0 + Gruppo); long s0 = (long)c0 * ChunkPesi, e0 = Math.Min(nPesi, (long)c1 * ChunkPesi);
                    LeggiTutto(h, data.AsSpan(0, (int)((e0 - s0) * 2)), r.off + s0 * 2);
                    Parallel.For(c0, c1, c =>
                    {
                        var hl = new long[256];
                        long s = (long)(c - c0) * ChunkPesi, e = Math.Min(e0 - s0, s + ChunkPesi);
                        for (long i = s; i < e; i++) hl[((data[2 * i] >> 7) | (data[2 * i + 1] << 1)) & 0xFF]++;
                        lock (lk) for (int k = 0; k < 256; k++) hist[k] += hl[k];
                    });
                }
                var lens = Lunghezze(hist, MaxLen);
                var codes = Canonici(lens);
                bw.Write(lens); bw.Write(nCh);
                var expOut = new byte[Gruppo][]; var expLen = new int[Gruppo]; var smOut = new byte[Gruppo][];
                for (int c0 = 0; c0 < nCh; c0 += Gruppo)
                {
                    int c1 = Math.Min(nCh, c0 + Gruppo); long s0 = (long)c0 * ChunkPesi, e0 = Math.Min(nPesi, (long)c1 * ChunkPesi);
                    if (nCh > Gruppo) LeggiTutto(h, data.AsSpan(0, (int)((e0 - s0) * 2)), r.off + s0 * 2);
                    Parallel.For(c0, c1, c =>
                    {
                        long s = (long)(c - c0) * ChunkPesi; int cnt = (int)Math.Min(ChunkPesi, (e0 - s0) - s);
                        var ex = new byte[cnt * 2 + 8]; var sm = new byte[cnt];
                        ulong acc = 0; int nb = 0, p = 0;
                        for (int i = 0; i < cnt; i++)
                        {
                            long jj = 2 * (s + i);
                            int u = data[jj] | (data[jj + 1] << 8);
                            int e = (u >> 7) & 0xFF;
                            sm[i] = (byte)(((u >> 8) & 0x80) | (u & 0x7F));
                            acc = (acc << lens[e]) | codes[e]; nb += lens[e];
                            while (nb >= 8) { nb -= 8; ex[p++] = (byte)(acc >> nb); }
                        }
                        if (nb > 0) ex[p++] = (byte)(acc << (8 - nb));
                        expOut[c - c0] = ex; expLen[c - c0] = p; smOut[c - c0] = sm;
                    });
                    for (int c = c0; c < c1; c++)
                    {
                        bw.Write(smOut[c - c0].Length); bw.Write(expLen[c - c0]);
                        bw.Write(expOut[c - c0], 0, expLen[c - c0]); bw.Write(smOut[c - c0]);
                    }
                    fatti += (e0 - s0) * 2;
                    Console.Write($"\r  {nr}/{reg.Count} regioni  {fatti * 100.0 / len:F1}%  →  {Gb(ofs.Position)}      ");
                }
                fatti -= r.len;
                secCodifica += swc.Elapsed.TotalSeconds;
            }
            fatti += r.len;
            Console.Write($"\r  {nr}/{reg.Count} regioni  {fatti * 100.0 / len:F1}%  →  {Gb(ofs.Position)}      ");
        }
        bw.Flush();
        Console.WriteLine($"\nFatto in {sw.Elapsed.TotalSeconds:N0} s (di cui codifica pura {secCodifica:N1} s).");
        Console.WriteLine($"Originale {Gb(len)}  →  compresso {Gb(ofs.Length)}   risparmio {(1 - (double)ofs.Length / len) * 100:F1}%");
        Console.WriteLine($"File: {output}");
    }

    // ---------------------------------------------------------------- DECOMPRESSIONE / VERIFICA
    // Se output != null scrive il GGUF ricostruito; se confronto != null lo confronta byte per byte con l'originale.
    public static bool Decomprimi(string input, string? output, string? confronto)
    {
        using var ifs = new FileStream(input, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 22);
        using var br = new BinaryReader(ifs);
        if (!br.ReadBytes(4).SequenceEqual(Magic)) throw new Exception("non è un file .ggufz");
        long len = br.ReadInt64(); int nReg = br.ReadInt32();
        Console.WriteLine((confronto != null ? "Verifica di " : "Decomprimo ") + $"{Path.GetFileName(input)}  ({Gb(ifs.Length)} → {Gb(len)})");

        using var ofs = output != null ? new FileStream(output, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 22) : null;
        using var cfs = confronto != null ? new FileStream(confronto, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 22) : null;
        if (cfs != null && cfs.Length != len) { Console.WriteLine($"Dimensioni diverse: originale {cfs.Length:N0}, atteso {len:N0}"); return false; }

        var sw = Stopwatch.StartNew(); double secDecodifica = 0; long byteDecodificati = 0, fatti = 0;
        var cmp = new byte[RawPezzo];
        long differenze = 0, primaDiff = -1;

        void Uscita(byte[] b, int n, long offsetFile)
        {
            ofs?.Write(b, 0, n);
            if (cfs == null) return;
            for (int p = 0; p < n; p += RawPezzo)
            {
                int k = Math.Min(RawPezzo, n - p);
                cfs.ReadExactly(cmp, 0, k);
                if (!b.AsSpan(p, k).SequenceEqual(cmp.AsSpan(0, k)))
                    for (int i = 0; i < k; i++)
                        if (b[p + i] != cmp[i]) { differenze++; if (primaDiff < 0) primaDiff = offsetFile + p + i; }
            }
        }

        var raw = new byte[RawPezzo];
        for (int nr = 1; nr <= nReg; nr++)
        {
            bool bf = br.ReadByte() == 1; long off = br.ReadInt64(), rlen = br.ReadInt64();
            if (off != fatti) throw new Exception("regioni non contigue: file rovinato");
            if (!bf)
            {
                for (long p = 0; p < rlen; p += RawPezzo)
                {
                    int n = (int)Math.Min(RawPezzo, rlen - p);
                    ifs.ReadExactly(raw, 0, n); Uscita(raw, n, off + p);
                }
            }
            else
            {
                var lens = br.ReadBytes(256);
                var tab = TabellaDecodifica(lens);
                int nCh = br.ReadInt32();
                var data = new byte[(int)Math.Min(rlen, (long)Gruppo * ChunkPesi * 2)];
                var ex = new byte[Gruppo][]; var sm = new byte[Gruppo][];
                for (int c0 = 0; c0 < nCh; c0 += Gruppo)
                {
                    int c1 = Math.Min(nCh, c0 + Gruppo); long nb = 0;
                    for (int c = c0; c < c1; c++)
                    {
                        int cnt = br.ReadInt32(), el = br.ReadInt32();
                        ex[c - c0] = br.ReadBytes(el); sm[c - c0] = br.ReadBytes(cnt); nb += 2L * cnt;
                    }
                    var swd = Stopwatch.StartNew();
                    Parallel.For(c0, c1, c =>
                    {
                        byte[] e = ex[c - c0], s = sm[c - c0];
                        long baseOut = (long)(c - c0) * ChunkPesi * 2;
                        ulong bb = 0; int cntb = 0, p = 0;
                        for (int i = 0; i < s.Length; i++)
                        {
                            while (cntb <= 56) { bb |= (ulong)(p < e.Length ? e[p] : (byte)0) << (56 - cntb); p++; cntb += 8; }
                            int ent = tab[(int)(bb >> 48)];
                            int l = ent & 0xFF, esp = ent >> 8;
                            bb <<= l; cntb -= l;
                            int sv = s[i];
                            int u = ((sv & 0x80) << 8) | (esp << 7) | (sv & 0x7F);
                            data[baseOut + 2 * i] = (byte)u; data[baseOut + 2 * i + 1] = (byte)(u >> 8);
                        }
                    });
                    secDecodifica += swd.Elapsed.TotalSeconds; byteDecodificati += nb;
                    Uscita(data, (int)nb, off + (long)c0 * ChunkPesi * 2);
                }
            }
            fatti += rlen;
            Console.Write($"\r  {nr}/{nReg} regioni  {fatti * 100.0 / len:F1}%      ");
        }
        Console.WriteLine($"\nFatto in {sw.Elapsed.TotalSeconds:N0} s.  Decodifica pura dei pesi: {Gb(byteDecodificati)} in {secDecodifica:N1} s " +
                          $"= {byteDecodificati / 1073741824.0 / Math.Max(secDecodifica, 1e-9):N2} GB/s");
        if (output != null) Console.WriteLine($"File ricostruito: {output}");
        if (cfs != null)
        {
            if (differenze == 0) Console.WriteLine($"✔ IDENTICO: tutti i {len:N0} byte coincidono con l'originale.");
            else Console.WriteLine($"✘ DIVERSO: {differenze:N0} byte diversi, il primo all'offset {primaDiff:N0}.");
            return differenze == 0;
        }
        return true;
    }

    // ---------------------------------------------------------------- Huffman
    static byte[] Lunghezze(long[] f, int maxL)
    {
        var g = (long[])f.Clone();
        while (true)
        {
            var l = Huffman(g);
            if (l.Max() <= maxL) return l.Select(x => (byte)x).ToArray();
            for (int i = 0; i < 256; i++) if (g[i] > 0) g[i] = Math.Max(1, g[i] >> 1); // appiattisce finché sta in maxL bit
        }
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

    static ulong[] Canonici(byte[] lens)
    {
        var codes = new ulong[256];
        ulong code = 0; int prev = 0;
        foreach (int s in Enumerable.Range(0, 256).Where(s => lens[s] > 0).OrderBy(s => lens[s]).ThenBy(s => s))
        {
            code <<= lens[s] - prev; prev = lens[s];
            codes[s] = code++;
        }
        return codes;
    }

    static ushort[] TabellaDecodifica(byte[] lens)
    {
        var codes = Canonici(lens);
        var tab = new ushort[1 << MaxLen];
        for (int s = 0; s < 256; s++)
        {
            int l = lens[s]; if (l == 0) continue;
            int start = (int)(codes[s] << (MaxLen - l)), cnt = 1 << (MaxLen - l);
            for (int i = 0; i < cnt; i++) tab[start + i] = (ushort)((s << 8) | l);
        }
        return tab;
    }

    // ---------------------------------------------------------------- utilità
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

    static string Gb(long b) => b >= 1L << 30 ? $"{b / 1073741824.0:N2} GB" : $"{b / 1048576.0:N1} MB";
}
