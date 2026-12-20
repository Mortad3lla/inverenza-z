// Modello35.cs (GgufChat35GPU) — motore per l'architettura "qwen35"; le moltiplicazioni dei pesi in VRAM vanno sulla GPU (Qwen3.5 / 3.6 / 3.8 densi), ricostruito da llama.cpp:
//   ogni strato: x += Misc(RmsNorm(x)) ; x += FFN(RmsNorm(x))
//   Misc = Gated DeltaNet (3 strati su 4) oppure attenzione con cancello (1 su 4).
//   DeltaNet: proiezione qkv → convoluzione causale (4) + SiLU → q,k normalizzati L2 → regola delta con decadimento
//             S = S·exp(g); delta = (v − S·k)·β; S += k⊗delta; o = S·q / √d  → RmsNorm(o)·SiLU(z) → ssm_out.
//   Attenzione: q (con cancello) / k / v, RmsNorm su q e k, RoPE solo sui primi 64 valori della testa,
//               uscita · sigmoid(cancello) → attn_output.
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.Win32.SafeHandles;


sealed partial class Modello35   // il calcolo tutto sulla GPU è in Modello35Gpu.cs
{
    /// Token del prompt letti in una passata (ogni riga dei pesi convertita una volta per tutti).
    public int Blocco = 256;
    public int D, NStrati, Vocab, Ctx, Ffn, CtxModello = int.MaxValue;
    public int NTeste, NTesteKV, DimTesta, NRot; public double BaseRope; public float Eps;
    public int KConv, DState, NTesteK, NTesteV, DInner, ConvDim;
    public Matrice Emb = null!, Out = null!; public float[] OutNorm = null!;
    public Strato35[] S = null!;
    public Tokenizer Tok = null!; public HashSet<int> Fine = new();
    public long BytePesi; public string Formato = ""; public bool Compresso;
    double[] invFreq = null!;
    readonly Dictionary<string, (TInfo t, FileModello f)> tensori = new();
    readonly HashSet<uint> tipiUsati = new();
    long letti, totale; int ultimaP = -1;
    // GPU
    Gpu? G; long limiteVram; bool controlla, gpuPiena; long byteSuGpu, byteSuCpu;
    public int ErroriControllo;
    public double QuotaGpu => byteSuGpu + byteSuCpu == 0 ? 0 : (double)byteSuGpu / (byteSuGpu + byteSuCpu);
    public const long RiservaVram = 512L << 20;   // margine lasciato libero (contesto CUDA, buffer, schermo)

    // ================================================================== caricamento
    public static long DimensioneTotale(string path)
    {
        var f = ApriFile(path, true); long tot = new FileInfo(path).Length;
        foreach (var p in AltreParti(path, f)) tot += new FileInfo(p).Length;
        return tot;
    }

    static List<string> AltreParti(string path, FileModello primo)
    {
        var l = new List<string>();
        int n = primo.Meta.TryGetValue("split.count", out var sc) && sc != null ? Convert.ToInt32(sc) : 1;
        if (n <= 1) return l;
        var m = Regex.Match(Path.GetFileName(path), @"-(\d{5})-of-(\d{5})");
        if (!m.Success) throw new Exception("il modello è diviso in più file, ma il nome non è del tipo -00001-of-0000N");
        string dir = Path.GetDirectoryName(Path.GetFullPath(path))!;
        for (int i = 2; i <= n; i++)
        {
            string p = Path.Combine(dir, Path.GetFileName(path).Replace(m.Value, $"-{i:D5}-of-{n:D5}"));
            if (!File.Exists(p)) throw new Exception("manca la parte " + p);
            l.Add(p);
        }
        return l;
    }

    static FileModello ApriFile(string path, bool soloIntestazione = false)
    {
        var f = new FileModello { Percorso = path };
        var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 22);
        var magic = new byte[4]; fs.ReadExactly(magic); fs.Position = 0;
        f.Z = Encoding.ASCII.GetString(magic) == "GGZ1";
        if (!f.Z)
        {
            (f.Meta, f.Tensori, f.Ds) = LettoreGguf.Leggi(fs);
            fs.Dispose();
            if (!soloIntestazione) f.H = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            return f;
        }
        var br = new BinaryReader(fs);
        br.ReadBytes(4); br.ReadInt64(); int nReg = br.ReadInt32();
        for (int r = 0; r < nReg; r++)
        {
            bool bf = br.ReadByte() == 1; long off = br.ReadInt64(), rlen = br.ReadInt64();
            if (!bf)
            {
                if (soloIntestazione && off > 0) { fs.Seek(rlen, SeekOrigin.Current); continue; }
                var d = new byte[rlen]; fs.ReadExactly(d); f.Raw.Add((off, d));
                if (soloIntestazione) break;
            }
            else
            {
                f.BfPos[off] = fs.Position;
                fs.Seek(256, SeekOrigin.Current); int nCh = br.ReadInt32();
                for (int c = 0; c < nCh; c++) { int cnt = br.ReadInt32(), el = br.ReadInt32(); fs.Seek((long)el + cnt, SeekOrigin.Current); }
            }
        }
        (f.Meta, f.Tensori, f.Ds) = LettoreGguf.Leggi(new MemoryStream(f.Raw.First(r => r.off == 0).d));
        if (soloIntestazione) { fs.Dispose(); return f; }
        f.Fs = fs; f.Br = br;
        return f;
    }

    public static Modello35 Carica(string path, int ctx, Gpu? gpu, double vramMaxGB, bool controlla)
    {
        var mo = new Modello35 { Ctx = ctx, G = gpu, controlla = controlla && gpu != null };
        if (gpu != null) mo.limiteVram = (long)Math.Min(gpu.Libera - RiservaVram, vramMaxGB * 1073741824.0);
        var primo = ApriFile(path);
        var files = new List<FileModello> { primo };
        foreach (var p in AltreParti(path, primo)) files.Add(ApriFile(p));
        mo.Compresso = primo.Z;
        Console.WriteLine($"Carico {Path.GetFileName(path)}" + (files.Count > 1 ? $" + altre {files.Count - 1} parti" : "") +
                          $" ({files.Sum(f => new FileInfo(f.Percorso).Length) / 1073741824.0:N2} GB) {(primo.Z ? "COMPRESSO" : "")}...");
        foreach (var f in files) foreach (var t in f.Tensori) mo.tensori[t.Nome] = (t, f);
        mo.totale = mo.tensori.Values.Sum(x => x.t.Dims.Aggregate(1L, (a, b) => a * b));

        var meta = primo.Meta;
        string arch = meta["general.architecture"]?.ToString() ?? "";
        if (arch != "qwen35") throw new Exception($"architettura '{arch}' non supportata: questo programma è solo per qwen35 (Qwen3.5 / 3.6 / 3.8 densi)");
        int I(string k) => Massimo(meta[$"{arch}.{k}"]);
        int IO(string k, int def) => meta.TryGetValue($"{arch}.{k}", out var v) && v != null ? Massimo(v) : def;
        mo.D = I("embedding_length");
        mo.NStrati = I("block_count") - IO("nextn_predict_layers", 0);
        mo.Ffn = I("feed_forward_length");
        mo.NTeste = I("attention.head_count"); mo.NTesteKV = I("attention.head_count_kv");
        mo.DimTesta = IO("attention.key_length", mo.D / mo.NTeste);
        mo.NRot = IO("rope.dimension_count", mo.DimTesta);
        mo.Eps = Convert.ToSingle(meta[$"{arch}.attention.layer_norm_rms_epsilon"]);
        mo.BaseRope = meta.TryGetValue($"{arch}.rope.freq_base", out var fb) && fb != null ? Convert.ToDouble(fb) : 10000.0;
        mo.CtxModello = IO("context_length", int.MaxValue);
        mo.KConv = I("ssm.conv_kernel"); mo.DState = I("ssm.state_size"); mo.NTesteK = I("ssm.group_count");
        mo.NTesteV = I("ssm.time_step_rank"); mo.DInner = I("ssm.inner_size");
        mo.ConvDim = mo.DInner + 2 * mo.NTesteK * mo.DState;
        if (mo.DInner / mo.NTesteV != mo.DState) throw new Exception("DeltaNet: dimensione testa V diversa da K, non supportato");
        Console.WriteLine($"  {meta.GetValueOrDefault("general.name")}: {mo.NStrati} strati, dim {mo.D}, ffn {mo.Ffn}, eps {mo.Eps}");
        Console.WriteLine($"  attenzione: teste {mo.NTeste}/{mo.NTesteKV} x {mo.DimTesta}, rope {mo.NRot} valori, base {mo.BaseRope}");
        Console.WriteLine($"  DeltaNet: teste K {mo.NTesteK} / V {mo.NTesteV} x {mo.DState}, convoluzione {mo.KConv}");

        mo.Emb = mo.Mat("token_embd.weight");
        mo.Out = mo.MatOpt("output.weight") ?? mo.Emb;
        mo.OutNorm = mo.Vet("output_norm.weight");
        mo.Vocab = mo.Out.Righe;
        mo.S = new Strato35[mo.NStrati];
        int nLin = 0;
        for (int l = 0; l < mo.NStrati; l++)
        {
            string p = $"blk.{l}.";
            var st = new Strato35
            {
                Lineare = mo.tensori.ContainsKey(p + "ssm_conv1d.weight"),
                AttnNorm = mo.Vet(p + "attn_norm.weight"), PostNorm = mo.Vet(p + "post_attention_norm.weight"),
                Gate = mo.Mat(p + "ffn_gate.weight"), Up = mo.Mat(p + "ffn_up.weight"), Down = mo.Mat(p + "ffn_down.weight"),
            };
            if (st.Lineare)
            {
                nLin++;
                // pesi uniti come in llama.cpp (create_merged): qkv+gate = [qkv | gate], beta_alpha = [beta | alpha] per righe
                st.LinQkvz = mo.MatOpt(p + "attn_qkv_gate.weight");
                if (st.LinQkvz == null) { st.LinQkv = mo.Mat(p + "attn_qkv.weight"); st.LinZ = mo.Mat(p + "attn_gate.weight"); }
                else if (st.LinQkvz.Righe != mo.ConvDim + mo.DInner) throw new Exception($"{p}attn_qkv_gate: {st.LinQkvz.Righe} righe, attese {mo.ConvDim + mo.DInner}");
                if (mo.tensori.ContainsKey(p + "ssm_ba.weight")) throw new Exception("formato ssm_ba (beta+alpha intrecciati, Qwen3-Next) non supportato");
                st.BetaAlpha = mo.MatOpt(p + "ssm_beta_alpha.weight");
                if (st.BetaAlpha == null) { st.Beta = mo.Mat(p + "ssm_beta.weight"); st.Alpha = mo.Mat(p + "ssm_alpha.weight"); }
                else if (st.BetaAlpha.Righe != 2 * mo.NTesteV) throw new Exception($"{p}ssm_beta_alpha: {st.BetaAlpha.Righe} righe, attese {2 * mo.NTesteV}");
                st.DtBias = mo.Vet(p + "ssm_dt.bias"); st.A = mo.Vet(p + "ssm_a");
                st.Conv = mo.Vet(p + "ssm_conv1d.weight"); st.SsmNorm = mo.Vet(p + "ssm_norm.weight");
                st.SsmOut = mo.Mat(p + "ssm_out.weight");
                if (st.Conv.Length != mo.ConvDim * mo.KConv) throw new Exception($"{p}ssm_conv1d: dimensione inattesa {st.Conv.Length}");
                if (st.LinQkvz == null && st.LinQkv.Righe != mo.ConvDim) throw new Exception($"{p}attn_qkv: {st.LinQkv.Righe} righe invece di {mo.ConvDim}");
                st.ConvStato = new float[(mo.KConv - 1) * mo.ConvDim];
                st.Stato = new float[mo.NTesteV * mo.DState * mo.DState];
            }
            else
            {
                st.Wqkv = mo.MatOpt(p + "attn_qkv.weight");
                if (st.Wqkv == null) { st.Wq = mo.Mat(p + "attn_q.weight"); st.Wk = mo.Mat(p + "attn_k.weight"); st.Wv = mo.Mat(p + "attn_v.weight"); }
                st.Wo = mo.Mat(p + "attn_output.weight");
                st.QNorm = mo.Vet(p + "attn_q_norm.weight"); st.KNorm = mo.Vet(p + "attn_k_norm.weight");
            }
            mo.S[l] = st;
        }
        Console.WriteLine();
        Console.WriteLine($"  {nLin} strati DeltaNet + {mo.NStrati - nLin} strati di attenzione");
        if (gpu != null)
            Console.WriteLine($"  GPU: {gpu.BytePesi / 1073741824.0:N2} GB di pesi in VRAM, {mo.QuotaGpu:P0} del calcolo per token sulla GPU" +
                              (mo.gpuPiena ? " (VRAM piena: il resto lo fa la CPU)" : ""));
        if (mo.controlla)
            Console.WriteLine(mo.ErroriControllo == 0 ? $"  ✔ controllo GPU contro CPU: {mo.controllate} matrici uguali (differenza peggiore {mo.peggiore:E1})"
                                                       : $"  ✘ controllo: {mo.ErroriControllo} matrici diverse su {mo.controllate}");
        foreach (var f in files) { f.H?.Dispose(); f.Fs?.Dispose(); f.Raw.Clear(); }
        GC.Collect();
        mo.Ctx = mo.ScegliCtx(ctx);

        mo.invFreq = new double[mo.NRot / 2];
        for (int i = 0; i < mo.NRot / 2; i++) mo.invFreq[i] = 1.0 / Math.Pow(mo.BaseRope, 2.0 * i / mo.NRot);
        mo.PreparaTutto(gpu, ctx);
        var nomiTipo = new Dictionary<uint, string> { [0] = "F32", [1] = "F16", [30] = "BF16" };
        foreach (var kv in MatriceQ.Tipi) nomiTipo[kv.Key] = kv.Value.nome;
        mo.Formato = string.Join(" + ", mo.tipiUsati.Where(t => t != 0).Select(t => nomiTipo.GetValueOrDefault(t, "tipo " + t)));

        mo.Tok = new Tokenizer((string[])meta["tokenizer.ggml.tokens"]!, (int[])meta["tokenizer.ggml.token_type"]!,
                               (string[])meta["tokenizer.ggml.merges"]!, meta.GetValueOrDefault("tokenizer.ggml.pre")?.ToString() ?? "");
        if (meta.TryGetValue("tokenizer.ggml.eos_token_id", out var eos)) mo.Fine.Add(Convert.ToInt32(eos));
        foreach (var sp in new[] { "<|im_end|>", "<|endoftext|>" }) if (mo.Tok.Id(sp) is int id) mo.Fine.Add(id);
        return mo;
    }

    /// Valore numerico di un metadato; se è un elenco (un valore per strato) prende il più grande.
    static int Massimo(object? v) => v switch
    {
        int[] a => a.Max(),
        object?[] o => o.Max(x => Convert.ToInt32(x)),
        _ => Convert.ToInt32(v),
    };

    Matrice? MatOpt(string nome) => tensori.ContainsKey(nome) ? Mat(nome) : null;

    Matrice Mat(string nome) => Sistema(nome, Leggi(nome));

    /// Se c'è posto in VRAM la matrice va sulla GPU e la copia in RAM viene liberata.
    /// token_embd resta in RAM (serve solo una riga per token); va anche in VRAM solo se fa da uscita (pesi legati).
    Matrice Sistema(string nome, Matrice m)
    {
        bool legato = !tensori.ContainsKey("output.weight");
        bool adatta = m is MatriceBF16 || m is MatriceZ;
        bool vaSuGpu = G != null && adatta && !gpuPiena && (nome != "token_embd.weight" || legato);
        long uso = nome == "token_embd.weight" && !legato ? 0 : m.Byte;   // byte letti a ogni token
        if (vaSuGpu)
        {
            long serve = m is MatriceZ ? m.Byte * 23 / 20 : m.Byte;
            if (G!.BytePesi + serve > limiteVram) { gpuPiena = true; vaSuGpu = false; }
        }
        if (!vaSuGpu) { BytePesi += m.Byte; byteSuCpu += uso; return m; }

        float[][]? xs = null, yc = null;
        if (controlla)
        {
            var rnd = new Random(nome.GetHashCode());
            xs = AllocNuovo(3, m.Colonne); yc = AllocNuovo(3, m.Righe);
            foreach (var x in xs) for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1);
            MatMulCpu(m, xs, yc);
        }
        try { m.Gpu = m is MatriceZ mz ? G!.CaricaZ(mz) : G!.CaricaBF16((MatriceBF16)m); }
        catch (Exception ex)
        {
            Console.WriteLine(); Console.WriteLine($"  {nome} resta sulla CPU: {ex.Message}");
            gpuPiena = true; BytePesi += m.Byte; byteSuCpu += uso; return m;
        }
        byteSuGpu += uso;
        if (controlla)
        {
            var yg = AllocNuovo(3, m.Righe); G!.MatMul(m.Gpu, xs!, yg);
            double num = 0, den = 0;
            for (int b = 0; b < 3; b++) for (int i = 0; i < m.Righe; i++) { double d = yc![b][i] - yg[b][i]; num += d * d; den += (double)yc[b][i] * yc[b][i]; }
            double e = Math.Sqrt(num / Math.Max(den, 1e-30));
            if (e > 1e-4) { ErroriControllo++; Console.WriteLine($"\n  ✘ {nome}: GPU diversa dalla CPU (errore {e:E2})"); }
            peggiore = Math.Max(peggiore, e); controllate++;
        }
        if (nome != "token_embd.weight")
        {
            liberati += m.Byte;
            if (m is MatriceZ z) z.LiberaCpu(); else ((MatriceBF16)m).D = Array.Empty<ushort>();
            if (liberati > (1L << 30)) { liberati = 0; GC.Collect(); }
        }
        BytePesi += m.Byte;
        return m;
    }
    double peggiore; int controllate; long liberati;

    Matrice Leggi(string nome)
    {
        if (!tensori.TryGetValue(nome, out var x)) throw new Exception("manca il tensore " + nome);
        var (t, f) = x;
        long n = t.Dims.Aggregate(1L, (a, b) => a * b);
        int cols = (int)t.Dims[0], rows = (int)(n / cols);
        long abs = f.Ds + t.Off;
        tipiUsati.Add(t.Tipo);
        Matrice m;
        if (t.Tipo == 30 && f.Z)
        {
            f.Fs!.Position = f.BfPos[abs];
            var br = f.Br!;
            var lens = br.ReadBytes(256); int nCh = br.ReadInt32();
            var ex = new byte[nCh][]; var sm = new byte[nCh][];
            for (int c = 0; c < nCh; c++)
            {
                int cnt = br.ReadInt32(), el = br.ReadInt32();
                ex[c] = new byte[el + 8]; f.Fs.ReadExactly(ex[c], 0, el);
                sm[c] = new byte[cnt]; f.Fs.ReadExactly(sm[c]);
            }
            var mz = new MatriceZ { Righe = rows, Colonne = cols, Tab = TabellaDecodifica(lens), Ex = ex, Sm = sm };
            mz.Indicizza(); mz.CreaMulti();
            m = mz;
        }
        else if (t.Tipo == 30 || t.Tipo == 1)
        {
            var d = new ushort[n];
            LeggiGrande(f, abs, d);
            m = t.Tipo == 30 ? new MatriceBF16 { Righe = rows, Colonne = cols, D = d } : new MatriceF16 { Righe = rows, Colonne = cols, D = d };
        }
        else if (t.Tipo == 0)
        {
            var d = new float[n]; LeggiGrande(f, abs, d);
            m = new MatriceF32 { Righe = rows, Colonne = cols, D = d };
        }
        else if (MatriceQ.Tipi.TryGetValue(t.Tipo, out var qi))
        {
            int bpr = cols / qi.qk * qi.sz;
            long tot = (long)bpr * rows;
            if (tot > Array.MaxLength) throw new Exception($"tensore {t.Nome} troppo grande ({tot:N0} byte)");
            var d = new byte[tot]; LeggiGrande(f, abs, d);
            m = new MatriceQ { Righe = rows, Colonne = cols, Tipo = t.Tipo, BytePerRiga = bpr, D = d };
        }
        else throw new Exception($"tensore {t.Nome}: tipo {t.Tipo} non supportato (supportati: F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K)");
        letti += n; int pc = (int)(letti * 100 / Math.Max(1, totale));
        if (pc != ultimaP) { ultimaP = pc; Console.Write($"\r  pesi in RAM {pc}%   "); }
        return m;
    }

    /// Un tensore qualsiasi come vettore di float (norme, bias, convoluzione...).
    float[] Vet(string nome)
    {
        var m = Leggi(nome); BytePesi += m.Byte;
        if (m is MatriceF32 mf) return mf.D;
        var v = new float[(long)m.Righe * m.Colonne]; var riga = new float[m.Colonne];
        for (int r = 0; r < m.Righe; r++) { m.Riga(r, riga); Array.Copy(riga, 0, v, (long)r * m.Colonne, m.Colonne); }
        BytePesi += v.LongLength * 4 - m.Byte;
        return v;
    }

    /// Legge i byte di un tensore (anche oltre 2 GB) dal file normale o dalle regioni grezze del .ggufz.
    static void LeggiGrande<T>(FileModello f, long abs, T[] dst) where T : unmanaged
    {
        int dim = Marshal.SizeOf<T>(); long n = dst.LongLength, fatti = 0;
        const int Pezzo = 1 << 26;   // elementi per lettura
        while (fatti < n)
        {
            int k = (int)Math.Min(Pezzo, n - fatti);
            var b = MemoryMarshal.AsBytes(dst.AsSpan((int)fatti, k));
            long o = abs + fatti * dim;
            if (!f.Z) LeggiTutto(f.H!, b, o);
            else
            {
                var rg = f.Raw.Last(r => r.off <= o);
                if (o - rg.off + b.Length > rg.d.Length) throw new Exception("dati fuori dalla regione grezza del .ggufz");
                rg.d.AsSpan((int)(o - rg.off), b.Length).CopyTo(b);
            }
            fatti += k;
        }
    }

    /// Codici Huffman canonici (come GgufZip).
    public static ulong[] Codici(byte[] lens)
    {
        var codes = new ulong[256]; ulong code = 0; int prev = 0;
        foreach (int s in Enumerable.Range(0, 256).Where(s => lens[s] > 0).OrderBy(s => lens[s]).ThenBy(s => s))
        { code <<= lens[s] - prev; prev = lens[s]; codes[s] = code++; }
        return codes;
    }

    static ushort[] TabellaDecodifica(byte[] lens)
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

    static void LeggiTutto(SafeFileHandle h, Span<byte> dst, long off)
    {
        int letti = 0;
        while (letti < dst.Length)
        {
            int r = RandomAccess.Read(h, dst[letti..], off + letti);
            if (r <= 0) throw new EndOfStreamException();
            letti += r;
        }
    }

    // ================================================================== calcolo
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

    /// Byte di memoria per ogni token di contesto (cache K e V degli strati di attenzione, FP16).
    public long BytePerToken => S.Count(s => !s.Lineare) * 2L * NTesteKV * DimTesta * 2;

    /// Allarga la cache dello strato (raddoppiando) finché ci stanno `servono` token, senza superare il contesto.
    void Cresci(Strato35 st, int servono)
    {
        if (servono <= st.Cap) return;
        int kvDim = NTesteKV * DimTesta;
        int nuova = (int)Math.Min(Math.Max((long)servono, Math.Max(1024L, 2L * st.Cap)), Math.Max(servono, Ctx));
        Array.Resize(ref st.KC, nuova * kvDim); Array.Resize(ref st.VC, nuova * kvDim);
        st.Cap = nuova;
    }

    /// Nuova conversazione: azzera gli stati che si portano avanti token per token (DeltaNet e convoluzioni).
    /// La memoria K/V si riscrive da sola per posizione.
    public void Azzera()
    {
        foreach (var st in S)
        {
            if (st.ConvStato != null) Array.Clear(st.ConvStato);
            if (st.Stato != null) Array.Clear(st.Stato);
        }
        AzzeraGpu();
    }

    public int LogitDa = int.MaxValue;               // prova --confronta: da questa posizione in poi tiene i logit di ogni token
    public readonly List<float[]> LogitRighe = new();

    public float[] Avanti(int[] toks, int pos0)
    {
        if (TuttoGpu) return AvantiGpu(toks, pos0);
        int B = toks.Length;
        long t = Tempi.Ora();
        var x = AllocNuovo(B, D);
        for (int b = 0; b < B; b++) Emb.Riga(toks[b], x[b]);
        var xb = AllocNuovo(B, D); var o = AllocNuovo(B, D); var g = AllocNuovo(B, Ffn); var u = AllocNuovo(B, Ffn);
        t = Tempi.Segna("memoria di lavoro e parole", t);
        for (int l = 0; l < NStrati; l++)
        {
            var st = S[l];
            Arena.Reset();   // gli array di lavoro dello strato prima si possono riusare
            t = Tempi.Ora();
            PerB(B, b => RmsNorm(x[b], st.AttnNorm, xb[b])); t = Tempi.Segna("norme e somme", t);
            if (st.Lineare) { DeltaNet(st, xb, o); t = Tempi.Ora(); } else { Attenzione(st, xb, o, pos0); t = Tempi.Segna("attenzione (tutto)", t); }
            PerB(B, b => Mad(x[b], o[b], 1f));

            PerB(B, b => RmsNorm(x[b], st.PostNorm, xb[b])); t = Tempi.Segna("norme e somme", t);
            Esegui((st.Gate, xb, g), (st.Up, xb, u)); t = Tempi.Segna("ffn gate+up", t);
            PerB(B, b => { for (int i = 0; i < Ffn; i++) { float a = g[b][i]; g[b][i] = a / (1f + MathF.Exp(-a)) * u[b][i]; } });
            t = Tempi.Segna("ffn SiLU", t);
            MatMul(st.Down, g, o); t = Tempi.Segna("ffn down", t);
            PerB(B, b => Mad(x[b], o[b], 1f));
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

    /// Attenzione con cancello: q e cancello escono insieme dalla stessa proiezione, testa per testa [q | cancello].
    void Attenzione(Strato35 st, float[][] xb, float[][] o, int pos0)
    {
        int B = xb.Length, hd = DimTesta, qDim = NTeste * hd, qf = qDim * 2, kvDim = NTesteKV * hd, grp = NTeste / NTesteKV;
        Cresci(st, pos0 + B);
        float[][] qF = Alloc(B, qf), k = Alloc(B, kvDim), v = Alloc(B, kvDim);
        if (st.Wqkv != null)
        {
            var all = Alloc(B, qf + 2 * kvDim); MatMul(st.Wqkv, xb, all);
            for (int b = 0; b < B; b++)
            {
                Array.Copy(all[b], 0, qF[b], 0, qf); Array.Copy(all[b], qf, k[b], 0, kvDim); Array.Copy(all[b], qf + kvDim, v[b], 0, kvDim);
            }
        }
        else Esegui((st.Wq!, xb, qF), (st.Wk!, xb, k), (st.Wv!, xb, v));
        var q = Alloc(B, qDim); var gate = Alloc(B, qDim);
        PerB(B, b =>
        {
            int p = pos0 + b;
            for (int h = 0; h < NTeste; h++)
            {
                Array.Copy(qF[b], h * 2 * hd, q[b], h * hd, hd);
                Array.Copy(qF[b], h * 2 * hd + hd, gate[b], h * hd, hd);
                var sp = q[b].AsSpan(h * hd, hd); RmsNorm(sp, st.QNorm, sp); Rope(sp, p);
            }
            for (int h = 0; h < NTesteKV; h++) { var sp = k[b].AsSpan(h * hd, hd); RmsNorm(sp, st.KNorm, sp); Rope(sp, p); }
            AttCpu.Scrivi(k[b], st.KC, (long)p * kvDim); AttCpu.Scrivi(v[b], st.VC, (long)p * kvDim);
        });
        float scala = 1f / MathF.Sqrt(hd);
        var att = Alloc(B, qDim);
        AttCpu.Calcola(q, att, st.KC, st.VC, pos0, NTeste, NTesteKV, hd, scala);
        PerB(B, b => { for (int i = 0; i < qDim; i++) att[b][i] *= 1f / (1f + MathF.Exp(-gate[b][i])); });
        MatMul(st.Wo, att, o);
    }

    /// Gated DeltaNet: memoria a stato (una matrice 128x128 per testa V), aggiornata token per token.
    void DeltaNet(Strato35 st, float[][] xb, float[][] o)
    {
        int B = xb.Length, hk = DState, hv = DState, nk = NTesteK * hk, K1 = KConv - 1;
        long td = Tempi.Ora();
        var mix = Alloc(B, ConvDim); var z = Alloc(B, DInner);
        var be = Alloc(B, NTesteV); var al = Alloc(B, NTesteV);
        if (st.LinQkvz != null)
        {
            var all = Alloc(B, ConvDim + DInner); MatMul(st.LinQkvz, xb, all);
            for (int b = 0; b < B; b++) { Array.Copy(all[b], 0, mix[b], 0, ConvDim); Array.Copy(all[b], ConvDim, z[b], 0, DInner); }
        }
        else Esegui((st.LinQkv, xb, mix), (st.LinZ, xb, z));
        if (st.BetaAlpha != null)
        {
            var ba = Alloc(B, 2 * NTesteV); MatMul(st.BetaAlpha, xb, ba);
            for (int b = 0; b < B; b++) { Array.Copy(ba[b], 0, be[b], 0, NTesteV); Array.Copy(ba[b], NTesteV, al[b], 0, NTesteV); }
        }
        else Esegui((st.Beta, xb, be), (st.Alpha, xb, al));
        td = Tempi.Segna("DeltaNet proiezioni", td);

        float scala = 1f / MathF.Sqrt(hv);
        var y = Alloc(B, ConvDim);
        var uscita = Alloc(B, DInner);
        // 1) convoluzione causale per canale sugli ultimi KConv ingressi, poi SiLU: ogni canale scorre i token in ordine, i canali in parallelo
        {
            float[] cs = st.ConvStato, w = st.Conv;
            APezzi(ConvDim, Math.Max(64, 65536 / Math.Max(1, B * KConv)), (c0, c1) =>
            {
                // ogni pezzo di canali scorre i token in ordine (lo stato di ogni canale resta nel suo pezzo)
                for (int b = 0; b < B; b++)
                {
                    float[] mb = mix[b], yb = y[b];
                    for (int c = c0; c < c1; c++)
                    {
                        int so = c * K1, wo = c * KConv;
                        float x = mb[c], s = x * w[wo + K1];
                        for (int i = 0; i < K1; i++) s += cs[so + i] * w[wo + i];
                        for (int i = 0; i < K1 - 1; i++) cs[so + i] = cs[so + i + 1];
                        if (K1 > 0) cs[so + K1 - 1] = x;
                        yb[c] = s / (1f + MathF.Exp(-s));
                    }
                }
            });
        }
        // 2) per token: q e k normalizzati L2 per testa, decadimento e beta per testa V
        var dec = Alloc(B, NTesteV); var bet = Alloc(B, NTesteV);
        PerB(B, b =>
        {
            for (int h = 0; h < NTesteK; h++) { NormaL2(y[b].AsSpan(h * hk, hk)); NormaL2(y[b].AsSpan(nk + h * hk, hk)); }
            for (int h = 0; h < NTesteV; h++)
            {
                float a = al[b][h] + st.DtBias[h];
                float sp = a > 20f ? a : MathF.Log(1f + MathF.Exp(a));
                dec[b][h] = MathF.Exp(sp * st.A[h]); bet[b][h] = 1f / (1f + MathF.Exp(-be[b][h]));
            }
        });
        td = Tempi.Segna("DeltaNet convoluzione+norme", td);
        // 3) ricorrenza: ogni riga dello stato di ogni testa è indipendente → (testa, gruppo di righe) in parallelo, token in ordine
        {
            int cj = B >= 8 ? Math.Clamp((3 * Environment.ProcessorCount + NTesteV - 1) / NTesteV, 1, Math.Max(1, hv / 8)) : 1;
            int rj = (hv + cj - 1) / cj;
            Parallel.For(0, NTesteV * cj, t =>
            {
                int h = t / cj, j0 = t % cj * rj, j1 = Math.Min(hv, j0 + rj), kh = h % NTesteK;   // come ggml: la testa K/Q si ripete a giro
                var S = st.Stato.AsSpan(h * hk * hv, hk * hv);       // S[i][j] in S[j*hk + i]
                for (int b = 0; b < B; b++)
                {
                    var yb = y[b]; float decad = dec[b][h], beta = bet[b][h];
                    var qv = yb.AsSpan(kh * hk, hk); var kv = yb.AsSpan(nk + kh * hk, hk); var vv = yb.AsSpan(2 * nk + h * hv, hv);
                    var ub = uscita[b];
                    for (int j = j0; j < j1; j++)
                    {
                        var riga = S.Slice(j * hk, hk);
                        Scala(riga, decad);
                        float delta = (vv[j] - Dot(riga, kv)) * beta;
                        Mad(riga, kv, delta);
                        ub[h * hv + j] = Dot(riga, qv) * scala;
                    }
                }
            });
        }
        td = Tempi.Segna("DeltaNet ricorrenza", td);
        // 4) per token: RmsNorm per testa · SiLU(z)
        PerB(B, b =>
        {
            var ub = uscita[b];
            for (int h = 0; h < NTesteV; h++)
            {
                var oh = ub.AsSpan(h * hv, hv); RmsNorm(oh, st.SsmNorm, oh);
                for (int j = 0; j < hv; j++) { float zz = z[b][h * hv + j]; oh[j] *= zz / (1f + MathF.Exp(-zz)); }
            }
        });
        td = Tempi.Segna("DeltaNet uscita (norma)", td);
        MatMul(st.SsmOut, uscita, o); Tempi.Segna("DeltaNet proiezioni", td);
    }

    /// Fa f(b) per ogni token: con più token in parallelo sui core (i token sono indipendenti), con uno o due direttamente.
    static void PerB(int B, Action<int> f)
    {
        if (B <= 2) { for (int b = 0; b < B; b++) f(b); return; }
        Parallel.For(0, B, f);
    }

    /// Divide n elementi in pezzi da almeno min e fa f(da, a) in parallelo (un solo pezzo: direttamente).
    static void APezzi(int n, int min, Action<int, int> f)
    {
        int pezzi = Math.Clamp(n / Math.Max(1, min), 1, 4 * Environment.ProcessorCount);
        if (pezzi == 1) { f(0, n); return; }
        int passo = (n + pezzi - 1) / pezzi;
        Parallel.For(0, pezzi, k => { int a = k * passo, b = Math.Min(n, a + passo); if (a < b) f(a, b); });
    }

    void NormaL2(Span<float> x)
    {
        float inv = 1f / MathF.Sqrt(Dot(x, x) + Eps);
        for (int i = 0; i < x.Length; i++) x[i] *= inv;
    }

    static void Scala(Span<float> x, float s)
    {
        var v = MemoryMarshal.Cast<float, Vector<float>>(x); var vs = new Vector<float>(s);
        for (int i = 0; i < v.Length; i++) v[i] *= vs;
        for (int i = v.Length * Vector<float>.Count; i < x.Length; i++) x[i] *= s;
    }

    static void Mad(Span<float> y, ReadOnlySpan<float> x, float a)
    {
        var vy = MemoryMarshal.Cast<float, Vector<float>>(y); var vx = MemoryMarshal.Cast<float, Vector<float>>(x[..y.Length]); var va = new Vector<float>(a);
        for (int i = 0; i < vy.Length; i++) vy[i] += vx[i] * va;
        for (int i = vy.Length * Vector<float>.Count; i < y.Length; i++) y[i] += x[i] * a;
    }

    /// Array di lavoro azzerati. Con l'arena attiva vengono dalla memoria già usata negli strati precedenti
    /// (niente pagine nuove da chiedere al sistema a ogni strato); valgono solo fino al prossimo Arena.Reset().
    public static float[][] Alloc(int b, int n) { var a = new float[b][]; for (int i = 0; i < b; i++) a[i] = Arena.Prendi(n); return a; }
    public static float[][] AllocNuovo(int b, int n) { var a = new float[b][]; for (int i = 0; i < b; i++) a[i] = new float[n]; return a; }

    void RmsNorm(ReadOnlySpan<float> x, float[] w, Span<float> o)
    {
        float ss = Dot(x, x) / x.Length;
        float inv = 1f / MathF.Sqrt(ss + Eps);
        for (int i = 0; i < x.Length; i++) o[i] = x[i] * inv * w[i];
    }

    /// RoPE solo sui primi NRot valori della testa, coppie (i, i + NRot/2). Per il testo le posizioni di
    /// tutte le sezioni (imrope) coincidono, quindi è una RoPE normale.
    void Rope(Span<float> v, int p)
    {
        int half = NRot / 2;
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

    /// ys[b] = W · xs[b]: sulla GPU se la matrice è in VRAM, altrimenti sulla CPU.
    void MatMul(Matrice W, float[][] xs, float[][] ys)
    {
        if (W.Gpu != null) G!.MatMul(W.Gpu, xs, ys); else MatMulCpu(W, xs, ys);
    }

    /// ys[b] = W · xs[b] sulla CPU (MatCpu: 4 righe alla volta, ogni riga convertita una volta per tutti i token).
    static void MatMulCpu(Matrice W, float[][] xs, float[][] ys) => MatCpu.Uno(W.L, 0, W.Righe, W.Colonne, xs, ys, W.Costo);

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

