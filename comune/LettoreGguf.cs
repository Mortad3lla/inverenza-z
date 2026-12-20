// LettoreGguf.cs — legge l'intestazione di un file GGUF: metadati, elenco dei tensori, inizio dei dati.
// Una sola copia per tutti i programmi: prima lo stesso codice era ripetuto in 8 motori, GgufZip, la vecchia GgufZipGrande,
// GgufCompressione, GgufServer e GgufWeb.
//   Leggi(s)                → tutto, anche gli elenchi (parole del tokenizer, merges, ...): serve ai motori;
//   Leggi(s, elenchi: false) → gli elenchi si saltano (valgono null): più veloce, basta per zip, analisi, server e web.
using System.Text;

/// Un tensore del file: nome, dimensioni, tipo GGUF (0 F32, 1 F16, 8 Q8_0, 30 BF16, ...), posizione dall'inizio dei dati.
record TInfo(string Nome, long[] Dims, uint Tipo, long Off)
{
    public long Pesi { get { long n = 1; foreach (var d in Dims) n *= d; return n; } }
}

static class LettoreGguf
{
    public static (Dictionary<string, object?> meta, List<TInfo> tensori, long dati) Leggi(Stream s, bool elenchi = true)
    {
        var br = new BinaryReader(s);
        string RStr() { ulong n = br.ReadUInt64(); return Encoding.UTF8.GetString(br.ReadBytes((int)n)); }
        int Sz(uint t) => t switch { 0 or 1 or 7 => 1, 2 or 3 => 2, 4 or 5 or 6 => 4, 10 or 11 or 12 => 8, _ => throw new Exception("tipo " + t) };
        object? RVal(uint t)
        {
            switch (t)
            {
                case 0: return br.ReadByte(); case 1: return br.ReadSByte(); case 2: return br.ReadUInt16(); case 3: return br.ReadInt16();
                case 4: return br.ReadUInt32(); case 5: return br.ReadInt32(); case 6: return br.ReadSingle(); case 7: return br.ReadBoolean();
                case 8: return RStr(); case 10: return br.ReadUInt64(); case 11: return br.ReadInt64(); case 12: return br.ReadDouble();
                case 9:
                    uint it = br.ReadUInt32(); long n = (long)br.ReadUInt64();
                    if (!elenchi)
                    {
                        if (it == 8) { for (long i = 0; i < n; i++) RStr(); }
                        else if (it == 9) { for (long i = 0; i < n; i++) RVal(9); }
                        else s.Seek(n * Sz(it), SeekOrigin.Current);
                        return null;
                    }
                    if (it == 8) { var a = new string[n]; for (long i = 0; i < n; i++) a[i] = RStr(); return a; }
                    if (it == 5 || it == 4) { var a = new int[n]; for (long i = 0; i < n; i++) a[i] = br.ReadInt32(); return a; }
                    if (it == 6) { var a = new float[n]; for (long i = 0; i < n; i++) a[i] = br.ReadSingle(); return a; }
                    var o = new object?[n]; for (long i = 0; i < n; i++) o[i] = RVal(it); return o;
                default: throw new Exception("tipo metadato " + t);
            }
        }
        if (Encoding.ASCII.GetString(br.ReadBytes(4)) != "GGUF") throw new Exception("non è un GGUF");
        br.ReadUInt32(); ulong nt = br.ReadUInt64(), nkv = br.ReadUInt64();
        var meta = new Dictionary<string, object?>();
        for (ulong i = 0; i < nkv; i++) { string k = RStr(); meta[k] = RVal(br.ReadUInt32()); }
        var tens = new List<TInfo>();
        for (ulong i = 0; i < nt; i++)
        {
            string nome = RStr(); uint nd = br.ReadUInt32(); var dims = new long[nd];
            for (int d = 0; d < nd; d++) dims[d] = (long)br.ReadUInt64();
            tens.Add(new TInfo(nome, dims, br.ReadUInt32(), (long)br.ReadUInt64()));
        }
        long al = meta.TryGetValue("general.alignment", out var a2) && a2 != null ? Convert.ToInt64(a2) : 32;
        return (meta, tens, (s.Position + al - 1) / al * al);
    }

    /// Pesi totali per tipo GGUF (per dire "BF16", "Q4_K"... e scegliere il motore).
    public static Dictionary<uint, long> PesiPerTipo(List<TInfo> tensori)
    {
        var tipi = new Dictionary<uint, long>();
        foreach (var t in tensori) tipi[t.Tipo] = tipi.GetValueOrDefault(t.Tipo) + t.Pesi;
        return tipi;
    }

    /// Apre l'intestazione di un .gguf o di un .ggufz (nel .ggufz l'intestazione GGUF è nella prima regione, non compressa).
    /// Torna lo stream da passare a Leggi; compresso = true se il file è un .ggufz.
    public static Stream Intestazione(FileStream fs, out bool compresso)
    {
        var mg = new byte[4]; fs.ReadExactly(mg); fs.Position = 0;
        string magic = Encoding.ASCII.GetString(mg);
        compresso = false;
        if (magic == "GGZ1")
        {
            compresso = true; var br = new BinaryReader(fs); br.ReadBytes(4); br.ReadInt64(); br.ReadInt32();
            bool bf = br.ReadByte() == 1; br.ReadInt64(); long rlen = br.ReadInt64();
            if (bf) throw new Exception("formato .ggufz inatteso");
            var d = new byte[Math.Min(rlen, 256L << 20)]; fs.ReadExactly(d); return new MemoryStream(d);
        }
        if (magic != "GGUF") throw new Exception("non è un file GGUF (download incompleto?)");
        return fs;
    }
}
