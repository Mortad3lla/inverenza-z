// Modello4.cs — motore CPU per l'architettura "qwen4exp" (Qwen4-35B-A3B), ricostruito da llama.cpp (src/models/qwen4exp.cpp).
//  - Residuo "largo" a hyper-connection: HC flussi paralleli da D valori. Ogni blocco legge una miscela dei flussi
//    (build_hc_mix) e ci riscrive il suo risultato con pesi 2·sigmoid(inject) (build_hc_combine).
//  - 3 strati su 4: Gated DeltaNet (uscita con cancello sigmoid). 1 su 4: attenzione con cancello (q|gate per testa).
//  - FFN: MoE con 256 esperti (softmax, top-8, pesi normalizzati) + esperto condiviso con cancello sigmoid.
//  - Uno strato riceve l'embedding a n-grammi (PLE): righe di una tabella enorme scelte con un hash degli ultimi token.
//  - I pesi NON vengono copiati in RAM: il file è mappato in memoria, il sistema legge solo le parti che servono
//    (con il MoE ogni token usa solo 8 esperti su 256, e della tabella n-grammi poche righe).
using System.Collections.Concurrent;
using System.IO.MemoryMappedFiles;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;


/// Un tensore dentro un file mappato in memoria. Le righe sono decodificate al momento.
unsafe sealed class Tens
{
    public string Nome = ""; public uint Tipo; public byte* P; public int Col; public long Righe; public long ByteRiga; public long[] Dims = null!;
    public void Riga(long r, Span<float> y) => Dequant.Riga(Tipo, P + r * ByteRiga, y, Col);
    public float[] Tutto()
    {
        var v = new float[Righe * Col];
        for (long r = 0; r < Righe; r++) Riga(r, v.AsSpan((int)(r * Col), Col));
        return v;
    }
    public long Byte => Righe * ByteRiga;
    MatCpu.Riga? leggi;
    public MatCpu.Riga L => leggi ??= (r, d) => Riga(r, d);   // per MatCpu
}

sealed class Hc { public float[] Norm = null!; public Tens? DownInject, Down, Inject; public Tens Up = null!; }

sealed class Strato4
{
    public bool Lineare;
    public Hc HcAttn = null!, HcFfn = null!;
    // attenzione
    public Tens? Wq, Wk, Wv, Wqkv; public Tens Wo = null!; public float[] QNorm = null!, KNorm = null!;
    public ushort[] KC = null!, VC = null!; public int Cap;   // cache K/V in FP16, cresce man mano fino al contesto
    // attenzione sparsa QSA: indicizzatore (chiave grezza per token, chiave media per blocco)
    public Tens? IdxQ, IdxK; public float[]? IdxQNorm, IdxKNorm, IdxRaw, IdxPool;
    // Gated DeltaNet
    public Tens? LinQkv, LinZ, LinQkvz; public Tens Beta = null!, Alpha = null!, SsmOut = null!; public int AlphaR0;
    public float[] DtBias = null!, A = null!, Conv = null!, SsmNorm = null!;
    public float[] ConvStato = null!, Stato = null!;
    // FFN
    public Tens? Router, GateE, UpE, GateUpE, DownE, GateS, UpS, DownS; public float[]? GateInpS;
    public Tens? Gate, Up, Down;   // FFN densa (se non ci sono esperti)
    // PLE (embedding a n-grammi)
    public Tens? PleKey, PleValue; public float[]? PleNormKey, PleNormQuery, PleNormConv, PleConv; public float[]? PleStorico;
}

unsafe sealed partial class Modello4
{
    public int D, NStrati, Vocab, Ctx, Hcn, HcLr;
    public int NTeste, NTesteKV, DimTesta, NRot; public double BaseRope; public float Eps, ScalaAtt; int[] Sezioni = { 0, 0, 0, 0 };
    public int KConv, DState, NTesteK, NTesteV, DInner, ConvDim;
    /// Token del prompt letti in una passata: con il MoE più token insieme = ogni esperto riusato per più token.
    public int Blocco = 512;
    public int CtxModello = int.MaxValue, IdxTeste, IdxDim, IdxTopK, KPool; int[] Rapporti = Array.Empty<int>();
    public int NEsperti, NUsati, FfE, FfS; public float ScalaEsperti;
    public int PleStrato = -1, PleN, PlePerN, PleK, PleDim, PleTeste, PleEos; ulong[] PleMolt = null!, PleOff = null!, PleVoc = null!;
    public Tens? PleTab; public float PleScala = 1f;
    public Tens Emb = null!, Out = null!; public Hc HcTesta = null!;
    public Strato4[] S = null!;
    public Tokenizer Tok = null!; public HashSet<int> Fine = new();
    public long ByteFile; public string Formato = ""; public int CtxMassimo = int.MaxValue;
    readonly List<int> storia = new();
    double[] invFreq = null!;
    readonly Dictionary<string, Tens> tensori = new();
    readonly List<(MemoryMappedFile f, MemoryMappedViewAccessor a)> mappe = new();

    // ================================================================== caricamento
    public static List<string> Parti(string path)
    {
        var l = new List<string> { path };
        var (meta, _, _) = LeggiIntestazioneFile(path);
        int n = meta.TryGetValue("split.count", out var sc) && sc != null ? Convert.ToInt32(sc) : 1;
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

    static (Dictionary<string, object?>, List<TInfo>, long) LeggiIntestazioneFile(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
        var magic = new byte[4]; fs.ReadExactly(magic); fs.Position = 0;
        if (Encoding.ASCII.GetString(magic) == "GGZ1") throw new Exception("i file .ggufz (compressi) qui non si usano: serve il .gguf");
        if (Encoding.ASCII.GetString(magic) != "GGUF") throw new Exception(Path.GetFileName(path) + " non è un file GGUF (download incompleto?)");
        return LettoreGguf.Leggi(fs);
    }

    public static Modello4 Carica(string path, int ctx, List<string> extra)
    {
        var mo = new Modello4();
        var files = Parti(path); files.AddRange(extra);
        Dictionary<string, object?> meta = null!;
        foreach (var f in files)
        {
            var (m, tens, ds) = LeggiIntestazioneFile(f);
            if (meta == null) meta = m;
            var mmf = MemoryMappedFile.CreateFromFile(f, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
            var acc = mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            byte* p = null; acc.SafeMemoryMappedViewHandle.AcquirePointer(ref p); p += acc.PointerOffset;
            mo.mappe.Add((mmf, acc));
            mo.ByteFile += new FileInfo(f).Length;
            foreach (var t in tens)
            {
                int cols = (int)t.Dims[0]; long n = t.Dims.Aggregate(1L, (a, b) => a * b);
                mo.tensori[t.Nome] = new Tens
                {
                    Nome = t.Nome, Tipo = t.Tipo, P = p + ds + t.Off, Col = cols, Righe = n / cols, Dims = t.Dims,
                    ByteRiga = Dequant.ByteRiga(t.Tipo, cols, t.Nome),
                };
            }
        }
        Console.WriteLine($"Modello: {Path.GetFileName(path)}" + (files.Count > 1 ? $" + altri {files.Count - 1} file" : "") +
                          $" ({mo.ByteFile / 1073741824.0:N1} GB, letto dal disco solo quando serve)");

        string arch = meta["general.architecture"]?.ToString() ?? "";
        if (arch != "qwen4exp") throw new Exception($"architettura '{arch}' non supportata: questo programma è solo per qwen4exp (Qwen4-35B-A3B)");
        bool Ha(string k) => meta.TryGetValue($"{arch}.{k}", out var v) && v != null;
        int I(string k) => Massimo(meta[$"{arch}.{k}"]);
        int IO(string k, int def) => Ha(k) ? Massimo(meta[$"{arch}.{k}"]) : def;
        float FO(string k, float def) => Ha(k) ? Convert.ToSingle(meta[$"{arch}.{k}"]) : def;

        mo.D = I("embedding_length");
        int tutti = I("block_count");
        mo.NStrati = tutti - IO("nextn_predict_layers", 0);
        while (mo.NStrati > 0 && mo.tensori.ContainsKey($"blk.{mo.NStrati - 1}.nextn.eh_proj.weight")) mo.NStrati--;
        mo.Eps = FO("attention.layer_norm_rms_epsilon", 1e-6f);
        mo.Hcn = I("hyper_connection.count"); mo.HcLr = I("hyper_connection.low_rank");
        mo.NTeste = I("attention.head_count"); mo.NTesteKV = I("attention.head_count_kv");
        mo.DimTesta = IO("attention.key_length", mo.D / mo.NTeste);
        mo.NRot = IO("rope.dimension_count", mo.DimTesta);
        mo.BaseRope = Ha("rope.freq_base") ? Convert.ToDouble(meta[$"{arch}.rope.freq_base"]) : 10000.0;
        if (Ha("rope.dimension_sections")) { var s = Interi(meta[$"{arch}.rope.dimension_sections"]); for (int i = 0; i < 4 && i < s.Length; i++) mo.Sezioni[i] = (int)s[i]; }
        float sc = FO("attention.scale", 0f);
        mo.ScalaAtt = sc == 0f ? 1f / MathF.Sqrt(mo.DimTesta) : sc;
        mo.KConv = I("ssm.conv_kernel"); mo.DState = I("ssm.state_size"); mo.NTesteK = I("ssm.group_count");
        mo.NTesteV = I("ssm.time_step_rank"); mo.DInner = I("ssm.inner_size");
        mo.ConvDim = mo.DInner + 2 * mo.NTesteK * mo.DState;
        if (mo.DInner / mo.NTesteV != mo.DState) throw new Exception("DeltaNet: dimensione testa V diversa da K, non supportato");
        mo.NEsperti = IO("expert_count", 0); mo.NUsati = IO("expert_used_count", 0);
        float ws = FO("expert_weights_scale", 0f); mo.ScalaEsperti = ws == 0f ? 1f : ws;
        if (Ha("context_length")) mo.CtxModello = I("context_length");
        if (Ha("attention.indexer.head_count") && Ha("attention.compress_ratios"))
        {
            // QSA come llama.cpp qwen4exp: blocchi di KPool token, ogni token guarda i migliori IdxTopK/KPool blocchi + la coda
            mo.IdxTeste = I("attention.indexer.head_count"); mo.IdxDim = I("attention.indexer.key_length"); mo.IdxTopK = I("attention.indexer.top_k");
            var r = Interi(meta[$"{arch}.attention.compress_ratios"]); int nb = I("block_count");
            mo.Rapporti = new int[nb];
            for (int i = 0; i < nb; i++) mo.Rapporti[i] = (int)(r.Length == 1 ? r[0] : i < r.Length ? r[i] : 0);
            foreach (int x in mo.Rapporti)
            {
                if (x == 0) continue;
                if (mo.KPool != 0 && x != mo.KPool) throw new Exception($"QSA: blocchi di grandezza diversa ({mo.KPool} e {x})");
                mo.KPool = x;
            }
            if (mo.KPool == 1 || (mo.KPool > 0 && mo.IdxTopK % mo.KPool != 0)) throw new Exception($"QSA: blocco {mo.KPool} non valido per {mo.IdxTopK}");
            if (mo.KPool > 0 && mo.IdxDim < mo.NRot) throw new Exception("QSA: chiave dell'indicizzatore più corta della RoPE");
        }

        Console.WriteLine($"  {meta.GetValueOrDefault("general.name")}: {mo.NStrati} strati, dim {mo.D}, hyper-connection {mo.Hcn} flussi (rango {mo.HcLr}), eps {mo.Eps}");
        Console.WriteLine($"  attenzione: teste {mo.NTeste}/{mo.NTesteKV} x {mo.DimTesta}, rope {mo.NRot} valori base {mo.BaseRope}, sezioni [{string.Join(",", mo.Sezioni)}]");
        Console.WriteLine($"  DeltaNet: teste K {mo.NTesteK} / V {mo.NTesteV} x {mo.DState}, convoluzione {mo.KConv}");
        Console.WriteLine($"  MoE: {mo.NEsperti} esperti, {mo.NUsati} per token, scala {mo.ScalaEsperti}");
        if (mo.KPool > 0) Console.WriteLine($"  attenzione sparsa QSA: indicizzatore {mo.IdxTeste} teste x {mo.IdxDim}, blocchi da {mo.KPool} token, ne guarda {mo.IdxTopK} + la coda");

        // PLE
        if (Ha("ple.layers"))
        {
            var pl = Interi(meta[$"{arch}.ple.layers"]);
            if (pl.Length != 1) throw new Exception("ple.layers: atteso un solo strato");
            mo.PleStrato = (int)pl[0];
            mo.PleN = I("ple.ngram_size"); mo.PlePerN = I("ple.heads_per_ngram"); mo.PleK = I("ple.conv_kernel");
            mo.PleEos = I("ple.eos_token_id"); mo.PleDim = I("embedding_length_per_layer_input");
            mo.PleMolt = Interi(meta[$"{arch}.ple.layer_multipliers"]);
            mo.PleOff = Interi(meta[$"{arch}.ple.head_offsets"]); mo.PleVoc = Interi(meta[$"{arch}.ple.head_vocab_sizes"]);
            mo.PleTeste = (mo.PleN - 1) * mo.PlePerN;
            if (mo.PleDim * mo.PleTeste != mo.D) throw new Exception($"PLE: {mo.PleTeste} teste x {mo.PleDim} non fa {mo.D}");
            if (!mo.tensori.TryGetValue("per_layer_token_embd.weight", out mo.PleTab))
                throw new Exception("manca la tabella n-grammi (per_layer_token_embd): scarica il file \"engram\" e aggiungi --engram <file>");
            if (mo.tensori.TryGetValue("per_layer_token_embd.scale", out var ps)) mo.PleScala = ps.Tutto()[0];
            Console.WriteLine($"  n-grammi: strato {mo.PleStrato}, fino a {mo.PleN}-grammi, {mo.PleTeste} teste x {mo.PleDim}, " +
                              $"tabella {mo.PleTab.Righe:N0} righe ({Dequant.Nome(mo.PleTab.Tipo)})");
        }

        mo.Emb = mo.T("token_embd.weight");
        mo.Out = mo.TO("output.weight") ?? mo.Emb;
        mo.Vocab = (int)mo.Out.Righe;
        mo.HcTesta = new Hc
        {
            Norm = mo.V("output_hc_norm.weight", "hc_head_norm.weight"),
            Down = mo.TO("output_hc_down.weight") ?? mo.T("hc_head_down.weight"),
            Up = mo.TO("output_hc_up.weight") ?? mo.T("hc_head_up.weight"),
        };
        mo.Ctx = ctx;
        mo.S = new Strato4[mo.NStrati];
        int nLin = 0;
        for (int l = 0; l < mo.NStrati; l++)
        {
            string p = $"blk.{l}.";
            var st = new Strato4
            {
                Lineare = mo.tensori.ContainsKey(p + "ssm_conv1d.weight"),
                HcAttn = mo.CaricaHc(p + "hc_attn_"), HcFfn = mo.CaricaHc(p + "hc_ffn_"),
            };
            if (st.Lineare)
            {
                nLin++;
                st.LinQkvz = mo.TO(p + "attn_qkv_gate.weight");
                if (st.LinQkvz == null) { st.LinQkv = mo.T(p + "attn_qkv.weight"); st.LinZ = mo.T(p + "attn_gate.weight"); }
                if (mo.tensori.ContainsKey(p + "ssm_beta_alpha.weight"))
                {   // beta e alpha uniti: righe 0..NTesteV-1 = beta, righe NTesteV..2*NTesteV-1 = alpha (come llama.cpp qwen4exp)
                    st.Beta = st.Alpha = mo.T(p + "ssm_beta_alpha.weight"); st.AlphaR0 = mo.NTesteV;
                    if (st.Beta.Righe != 2L * mo.NTesteV) throw new Exception($"{p}ssm_beta_alpha: {st.Beta.Righe} righe, attese {2 * mo.NTesteV}");
                }
                else { st.Beta = mo.T(p + "ssm_beta.weight"); st.Alpha = mo.T(p + "ssm_alpha.weight"); }
                st.DtBias = mo.V(p + "ssm_dt.bias"); st.A = mo.V(p + "ssm_a");
                st.Conv = mo.V(p + "ssm_conv1d.weight"); st.SsmNorm = mo.V(p + "ssm_norm.weight");
                st.SsmOut = mo.T(p + "ssm_out.weight");
                if (st.Conv.Length != mo.ConvDim * mo.KConv) throw new Exception($"{p}ssm_conv1d: dimensione inattesa {st.Conv.Length}");
                st.ConvStato = new float[(mo.KConv - 1) * mo.ConvDim];
                st.Stato = new float[mo.NTesteV * mo.DState * mo.DState];
            }
            else
            {
                st.Wqkv = mo.TO(p + "attn_qkv.weight");
                if (st.Wqkv == null) { st.Wq = mo.T(p + "attn_q.weight"); st.Wk = mo.T(p + "attn_k.weight"); st.Wv = mo.T(p + "attn_v.weight"); }
                st.Wo = mo.T(p + "attn_output.weight");
                st.QNorm = mo.V(p + "attn_q_norm.weight"); st.KNorm = mo.V(p + "attn_k_norm.weight");
                if (mo.KPool > 0 && mo.Rapporti[l] > 0)
                {
                    st.IdxQ = mo.T(p + "indexer.q_proj.weight"); st.IdxK = mo.T(p + "indexer.k_proj.weight");
                    st.IdxQNorm = mo.V(p + "indexer.q_norm.weight"); st.IdxKNorm = mo.V(p + "indexer.k_norm.weight");
                    if (st.IdxK.Righe != mo.IdxDim || st.IdxQ.Righe != (long)mo.IdxTeste * mo.IdxDim) throw new Exception($"{p}indexer: dimensioni inattese");
                }
            }
            st.Router = mo.TO(p + "ffn_gate_inp.weight");
            if (st.Router != null)
            {
                st.GateUpE = mo.TO(p + "ffn_gate_up_exps.weight");
                if (st.GateUpE == null) { st.GateE = mo.T(p + "ffn_gate_exps.weight"); st.UpE = mo.T(p + "ffn_up_exps.weight"); }
                st.DownE = mo.T(p + "ffn_down_exps.weight");
                mo.FfE = st.DownE.Col;
                st.GateS = mo.TO(p + "ffn_gate_shexp.weight");
                if (st.GateS != null)
                {
                    st.UpS = mo.T(p + "ffn_up_shexp.weight"); st.DownS = mo.T(p + "ffn_down_shexp.weight");
                    st.GateInpS = mo.tensori.ContainsKey(p + "ffn_gate_inp_shexp.weight") ? mo.V(p + "ffn_gate_inp_shexp.weight") : null;
                    mo.FfS = st.DownS.Col;
                }
            }
            else { st.Gate = mo.T(p + "ffn_gate.weight"); st.Up = mo.T(p + "ffn_up.weight"); st.Down = mo.T(p + "ffn_down.weight"); }
            if (l == mo.PleStrato)
            {
                st.PleKey = mo.T(p + "ple_key.weight"); st.PleValue = mo.T(p + "ple_value.weight");
                st.PleNormKey = mo.V(p + "ple_norm_key.weight"); st.PleNormQuery = mo.V(p + "ple_norm_query.weight");
                st.PleNormConv = mo.V(p + "ple_norm_conv.weight"); st.PleConv = mo.V(p + "ple_conv1d.weight");
                if (st.PleConv.Length != mo.PleK * mo.Hcn * mo.D) throw new Exception("ple_conv1d: dimensione inattesa");
                st.PleStorico = new float[(mo.PleK - 1) * mo.PleN * mo.Hcn * mo.D];
            }
            mo.S[l] = st;
        }
        if (mo.NEsperti > 0 && mo.NUsati == 0) throw new Exception("manca expert_used_count");
        Console.WriteLine($"  {nLin} strati DeltaNet + {mo.NStrati - nLin} strati di attenzione · esperti da {mo.FfE}, condiviso da {mo.FfS}");
        mo.Ctx = mo.ScegliCtx(ctx);

        mo.invFreq = new double[mo.NRot / 2];
        for (int i = 0; i < mo.NRot / 2; i++) mo.invFreq[i] = 1.0 / Math.Pow(mo.BaseRope, 2.0 * i / mo.NRot);
        mo.Formato = string.Join(" + ", mo.tensori.Values.GroupBy(t => t.Tipo).OrderByDescending(g => g.Sum(t => t.Byte))
                                                    .Select(g => Dequant.Nome(g.Key)));

        mo.Tok = new Tokenizer((string[])meta["tokenizer.ggml.tokens"]!, (int[])meta["tokenizer.ggml.token_type"]!,
                               meta.GetValueOrDefault("tokenizer.ggml.merges") as string[], meta.GetValueOrDefault("tokenizer.ggml.pre")?.ToString() ?? "");
        if (meta.TryGetValue("tokenizer.ggml.eos_token_id", out var eos)) mo.Fine.Add(Convert.ToInt32(eos));
        foreach (var sp in new[] { "<|im_end|>", "<|endoftext|>" }) if (mo.Tok.Id(sp) is int id) mo.Fine.Add(id);
        return mo;
    }

    Hc CaricaHc(string p)
    {
        var h = new Hc { Norm = V(p + "norm.weight"), Up = T(p + "up.weight"), DownInject = TO(p + "down_inject.weight") };
        if (h.DownInject == null) { h.Down = T(p + "down.weight"); h.Inject = T(p + "inject.weight"); }
        return h;
    }

    static int Massimo(object? v) => v switch
    {
        int[] a => a.Max(),
        object?[] o => o.Max(x => Convert.ToInt32(x)),
        _ => Convert.ToInt32(v),
    };

    static ulong[] Interi(object? v) => v switch
    {
        int[] a => a.Select(x => (ulong)(uint)x).ToArray(),
        object?[] o => o.Select(x => Convert.ToUInt64(x)).ToArray(),
        _ => new[] { Convert.ToUInt64(v) },
    };

    Tens? TO(string nome) => tensori.TryGetValue(nome, out var t) ? t : null;
    Tens T(string nome) => TO(nome) ?? throw new Exception("manca il tensore " + nome);
    float[] V(params string[] nomi)
    {
        foreach (var n in nomi) if (tensori.TryGetValue(n, out var t)) return t.Tutto();
        throw new Exception("manca il tensore " + nomi[0]);
    }

    // ================================================================== calcolo
    /// Elabora B token dalla posizione pos0; restituisce i logit dell'ultimo.
    /// Nuova conversazione: azzera gli stati che si portano avanti token per token (DeltaNet, convoluzioni, n-grammi).
    /// La memoria K/V e l'indicizzatore si riscrivono da soli per posizione.
    public void Azzera()
    {
        foreach (var st in S)
        {
            if (st.ConvStato != null) Array.Clear(st.ConvStato);
            if (st.Stato != null) Array.Clear(st.Stato);
            if (st.PleStorico != null) Array.Clear(st.PleStorico);
        }
        storia.Clear();
    }

    public int LogitDa = int.MaxValue;               // prova --confronta: da questa posizione in poi tiene i logit di ogni token
    public readonly List<float[]> LogitRighe = new();

    public float[] Avanti(int[] toks, int pos0)
    {
        int B = toks.Length, HD = Hcn * D;
        if (storia.Count > pos0) storia.RemoveRange(pos0, storia.Count - pos0);
        storia.AddRange(toks);
        var res = AllocNuovo(B, HD); var e = new float[D];
        for (int b = 0; b < B; b++) { Emb.Riga(toks[b], e); for (int c = 0; c < Hcn; c++) e.CopyTo(res[b], c * D); }
        var o = AllocNuovo(B, D);
        for (int l = 0; l < NStrati; l++)
        {
            var st = S[l];
            Arena.Reset();   // gli array di lavoro dello strato prima si possono riusare
            long t = Tempi.Ora();
            if (l == PleStrato) { Ple(st, res, pos0); t = Tempi.Segna("n-grammi (PLE)", t); }
            var xs = Mix(res, st.HcAttn, out var inj); t = Tempi.Ora();
            if (st.Lineare) { DeltaNet(st, xs, o); t = Tempi.Ora(); } else { Attenzione(st, xs, o, pos0); t = Tempi.Segna("attenzione (tutto)", t); }
            Combina(res, o, inj!); Tempi.Segna("hc: combina", t);
            xs = Mix(res, st.HcFfn, out inj);
            Ffn(st, xs, o); t = Tempi.Ora();
            Combina(res, o, inj!); Tempi.Segna("hc: combina", t);
        }
        var h = Mix(new[] { res[B - 1] }, HcTesta, out _);
        var logits = new float[Vocab];
        long tu = Tempi.Ora(); MatMul(Out, 0, Vocab, h, new[] { logits }); Tempi.Segna("uscita (vocabolario)", tu);
        if (LogitDa < pos0 + B)   // prova --confronta: logit anche dei token prima dell'ultimo
        {
            var ri = Enumerable.Range(0, B).Where(b => pos0 + b >= LogitDa).Select(b => res[b]).ToArray();
            var hi = Mix(ri, HcTesta, out _);
            var lo = ri.Select(_ => new float[Vocab]).ToArray();
            MatMul(Out, 0, Vocab, hi, lo); LogitRighe.AddRange(lo);
        }
        return logits;
    }

    /// build_hc_mix: norma per flusso, cancello a basso rango, media dei flussi. inject = pesi di riscrittura (o null).
    float[][] Mix(float[][] res, Hc w, out float[][]? inject)
    {
        int B = res.Length, HD = Hcn * D;
        long tm = Tempi.Ora();
        var xn = Alloc(B, HD); tm = Tempi.Segna("hc: memoria di lavoro", tm);
        PerB(B, b => { for (int c = 0; c < Hcn; c++) RmsNorm(res[b].AsSpan(c * D, D), w.Norm.AsSpan(c * D, D), xn[b].AsSpan(c * D, D)); });
        tm = Tempi.Segna("hc: norme", tm);
        float[][] lo; float[][]? inj = null;
        float k = 1f / Hcn;
        if (w.DownInject != null)
        {
            var li = Alloc(B, HcLr + Hcn); MatMul(w.DownInject, 0, HcLr + Hcn, xn, li);
            lo = Alloc(B, HcLr); inj = Alloc(B, Hcn);
            var lo1 = lo; var inj1 = inj;
            PerB(B, b => { for (int i = 0; i < HcLr; i++) lo1[b][i] = li[b][i] * k; for (int c = 0; c < Hcn; c++) inj1[b][c] = li[b][HcLr + c] * k; });
        }
        else
        {
            lo = Alloc(B, HcLr);
            if (w.Inject != null) { inj = Alloc(B, Hcn); MatCpu.Tutti(new[] { C(w.Down!, 0, HcLr, xn, lo), C(w.Inject, 0, Hcn, xn, inj) }); }
            else MatMul(w.Down!, 0, HcLr, xn, lo);
            var lo1 = lo; var inj1 = inj;
            PerB(B, b => { for (int i = 0; i < HcLr; i++) lo1[b][i] *= k; if (inj1 != null) for (int c = 0; c < Hcn; c++) inj1[b][c] *= k; });
        }
        var lo2 = lo;
        PerB(B, b => { for (int i = 0; i < HcLr; i++) lo2[b][i] = Silu(lo2[b][i]); });
        tm = Tempi.Segna("hc: proiezione giù (down)", tm);
        var g = Alloc(B, HD); var mix = Alloc(B, D); tm = Tempi.Segna("hc: memoria di lavoro", tm);
        MatMul(w.Up, 0, HD, lo, g); tm = Tempi.Segna("hc: proiezione su (up)", tm);
        PerB(B, b =>
        {
            float[] m = mix[b], x = xn[b], gb = g[b];
            for (int c = 0; c < Hcn; c++)
                for (int i = 0; i < D; i++) m[i] += x[c * D + i] * Sigm(gb[c * D + i]) * k;
        });
        Tempi.Segna("hc: sigmoidi e media", tm);
        inject = inj;
        return mix;
    }

    /// build_hc_combine: ogni flusso riceve l'uscita del blocco con peso 2·sigmoid(inject).
    void Combina(float[][] res, float[][] o, float[][] inj) =>
        PerB(res.Length, b =>
        {
            for (int c = 0; c < Hcn; c++)
            {
                float w = 2f * Sigm(inj[b][c]);
                Mad(res[b].AsSpan(c * D, D), o[b], w);
            }
        });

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

    /// Embedding a n-grammi: righe scelte con l'hash degli ultimi token, mescolate nel residuo con un cancello per flusso
    /// e una convoluzione causale dilatata.
    void Ple(Strato4 st, float[][] res, int pos0)
    {
        int B = res.Length, HD = Hcn * D;
        var emb = Alloc(B, D);
        PerB(B, b =>
        {
            var ctxT = new long[PleN];
            int p = pos0 + b;
            ctxT[0] = storia[p]; bool cut = false;
            for (int s = 1; s < PleN; s++)
            {
                long t = cut || p - s < 0 ? -1 : storia[p - s];
                cut = cut || t < 0 || t == PleEos;
                ctxT[s] = cut ? PleEos : t;
            }
            for (int n = 2; n <= PleN; n++)
            {
                ulong mixed = (ulong)ctxT[0] * PleMolt[0];
                for (int j = 1; j < n; j++) mixed ^= (ulong)ctxT[j] * PleMolt[j];
                for (int g = 0; g < PlePerN; g++)
                {
                    int h = (n - 2) * PlePerN + g;
                    long riga = (int)(mixed % PleVoc[h] + PleOff[h]);
                    PleTab!.Riga(riga, emb[b].AsSpan(h * PleDim, PleDim));
                }
            }
            if (PleScala != 1f) for (int i = 0; i < D; i++) emb[b][i] *= PleScala;
        });
        var key = Alloc(B, HD); var val = Alloc(B, D);
        MatCpu.Tutti(new[] { C(st.PleKey!, 0, HD, emb, key), C(st.PleValue!, 0, D, emb, val) });
        int K = PleK, dil = PleN, H = (K - 1) * dil;
        float[] w = st.PleConv!, hist = st.PleStorico!;
        var gatedB = Alloc(B, HD); var nrmB = Alloc(B, HD);
        PerB(B, b =>
        {
            var q = new float[D]; float[] gated = gatedB[b], nrm = nrmB[b];
            for (int c = 0; c < Hcn; c++)
            {
                var kc = key[b].AsSpan(c * D, D); RmsNorm(kc, st.PleNormKey!.AsSpan(c * D, D), kc);
                RmsNorm(res[b].AsSpan(c * D, D), st.PleNormQuery!.AsSpan(c * D, D), q);
                float s = Dot(kc, q) / MathF.Sqrt(D);
                float gt = Sigm(MathF.Sign(s) * MathF.Sqrt(MathF.Max(MathF.Abs(s), 1e-6f)));
                for (int i = 0; i < D; i++) gated[c * D + i] = val[b][i] * gt;
                RmsNorm(gated.AsSpan(c * D, D), st.PleNormConv!.AsSpan(c * D, D), nrm.AsSpan(c * D, D));
            }
        });
        for (int b = 0; b < B; b++)
        {
            float[] gated = gatedB[b], nrm = nrmB[b];
            // convoluzione per canale: out[ch] = Σ_k w[ch·K+k] · x(t − (K−1−k)·dil); storico: hist[j] = x(t − H + j), j = 0..H−1
            var r = res[b];
            for (int ch = 0; ch < HD; ch++)
            {
                float sum = w[ch * K + K - 1] * nrm[ch];
                for (int kk = 0; kk < K - 1; kk++) { int m = (K - 1 - kk) * dil; sum += w[ch * K + kk] * hist[(long)(H - m) * HD + ch]; }
                r[ch] += gated[ch] + Silu(sum);
            }
            if (H > 0) { Array.Copy(hist, HD, hist, 0, (long)(H - 1) * HD); Array.Copy(nrm, 0, hist, (long)(H - 1) * HD, HD); }
        }
    }

    /// Attenzione con cancello: per testa [q | cancello], RmsNorm su q e k, RoPE (imrope) sui primi NRot valori.
    void Attenzione(Strato4 st, float[][] xb, float[][] o, int pos0)
    {
        int B = xb.Length, hd = DimTesta, qDim = NTeste * hd, qf = qDim * 2, kvDim = NTesteKV * hd, grp = NTeste / NTesteKV;
        Cresci(st, pos0 + B);
        var scelti = Qsa(st, xb, pos0);   // per token: le celle da guardare (null = tutte, da 0 a p)
        float[][] qF = Alloc(B, qf), k = Alloc(B, kvDim), v = Alloc(B, kvDim);
        if (st.Wqkv != null)
        {
            var all = Alloc(B, qf + 2 * kvDim); MatMul(st.Wqkv, 0, qf + 2 * kvDim, xb, all);
            for (int b = 0; b < B; b++) { Array.Copy(all[b], 0, qF[b], 0, qf); Array.Copy(all[b], qf, k[b], 0, kvDim); Array.Copy(all[b], qf + kvDim, v[b], 0, kvDim); }
        }
        else MatCpu.Tutti(new[] { C(st.Wq!, 0, qf, xb, qF), C(st.Wk!, 0, kvDim, xb, k), C(st.Wv!, 0, kvDim, xb, v) });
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
        var att = Alloc(B, qDim);
        AttCpu.Calcola(q, att, st.KC, st.VC, pos0, NTeste, NTesteKV, hd, ScalaAtt, scelti);
        PerB(B, b => { for (int i = 0; i < qDim; i++) att[b][i] *= Sigm(gate[b][i]); });
        MatMul(st.Wo, 0, D, att, o);
    }

    /// Byte di memoria per ogni token di contesto (cache K/V degli strati di attenzione + indicizzatore QSA).
    public long BytePerToken => S.Where(s => !s.Lineare).Sum(s => 2L * NTesteKV * DimTesta * 2 + (s.IdxK != null ? IdxDim * 4L + (IdxDim * 4L + KPool - 1) / KPool : 0));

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

    /// Allarga le cache dello strato (raddoppiando) finché ci stanno `servono` token, senza superare il contesto.
    void Cresci(Strato4 st, int servono)
    {
        if (servono <= st.Cap) return;
        int kvDim = NTesteKV * DimTesta;
        int nuova = (int)Math.Min(Math.Max((long)servono, Math.Max(1024L, 2L * st.Cap)), Math.Max(servono, Ctx));
        Array.Resize(ref st.KC, nuova * kvDim); Array.Resize(ref st.VC, nuova * kvDim);
        if (st.IdxK != null) { Array.Resize(ref st.IdxRaw, nuova * IdxDim); Array.Resize(ref st.IdxPool, (nuova / KPool + 1) * IdxDim); }
        st.Cap = nuova;
    }

    /// Attenzione sparsa QSA (llama.cpp qwen4exp build_qsa_sel): salva la chiave grezza dell'indicizzatore di ogni token,
    /// a ogni blocco completo di KPool token calcola la chiave del blocco (media, RmsNorm, RoPE alla posizione del primo),
    /// poi ogni token con più di IdxTopK/KPool blocchi visibili sceglie i blocchi col punteggio più alto
    /// (somma sulle teste di ReLU(q·k) / sqrt(dim)) e guarda solo quelli più la coda del blocco incompleto.
    int[]?[] Qsa(Strato4 st, float[][] xb, int pos0)
    {
        int B = xb.Length; var res = new int[]?[B];
        if (st.IdxK == null) return res;
        int di = IdxDim, kp = KPool, ni = IdxTeste, budget = IdxTopK / kp;
        var kr = Alloc(B, di); MatMul(st.IdxK, 0, di, xb, kr);
        float[] raw = st.IdxRaw!, pool = st.IdxPool!;
        for (int b = 0; b < B; b++)
        {
            int p = pos0 + b;
            kr[b].CopyTo(raw, (long)p * di);
            if ((p + 1) % kp != 0) continue;
            int j = (p + 1) / kp - 1;
            var pk = pool.AsSpan(j * di, di); pk.Clear();
            for (int m = 0; m < kp; m++) { var r = raw.AsSpan((j * kp + m) * di, di); for (int i = 0; i < di; i++) pk[i] += r[i]; }
            for (int i = 0; i < di; i++) pk[i] *= 1f / kp;
            RmsNorm(pk, st.IdxKNorm, pk); Rope(pk, j * kp);
        }
        if ((pos0 + B) / kp <= budget) return res;   // nessun token ha più blocchi del budget: attenzione piena
        var q = Alloc(B, ni * di); MatMul(st.IdxQ!, 0, ni * di, xb, q);
        float w = 1f / MathF.Sqrt(di);
        Parallel.For(0, B, b =>
        {
            int p = pos0 + b, nv = (p + 1) / kp;
            if (nv <= budget) return;
            for (int h = 0; h < ni; h++) { var sp = q[b].AsSpan(h * di, di); RmsNorm(sp, st.IdxQNorm, sp); Rope(sp, p); }
            var sc = new float[nv]; var id = new int[nv];
            for (int j = 0; j < nv; j++)
            {
                var kj = pool.AsSpan(j * di, di); float s = 0;
                for (int h = 0; h < ni; h++) { float d = Dot(q[b].AsSpan(h * di, di), kj); if (d > 0) s += d * w; }
                sc[j] = -s; id[j] = j;
            }
            Array.Sort(sc, id);   // dal punteggio più alto
            var top = id.AsSpan(0, budget).ToArray(); Array.Sort(top);
            int coda0 = nv * kp;
            var cel = new int[budget * kp + (p + 1 - coda0)]; int c = 0;
            foreach (int j in top) for (int m = 0; m < kp; m++) cel[c++] = j * kp + m;
            for (int t = coda0; t <= p; t++) cel[c++] = t;
            res[b] = cel;
        });
        return res;
    }

    /// Gated DeltaNet (come Qwen3.5, ma l'uscita usa sigmoid(z) invece di SiLU(z)).
    void DeltaNet(Strato4 st, float[][] xb, float[][] o)
    {
        int B = xb.Length, hk = DState, hv = DState, nk = NTesteK * hk, K1 = KConv - 1;
        var mix = Alloc(B, ConvDim); var z = Alloc(B, DInner);
        var be = Alloc(B, NTesteV); var al = Alloc(B, NTesteV);
        var cc = new List<MatCpu.Compito> { C(st.Beta, 0, NTesteV, xb, be), C(st.Alpha, st.AlphaR0, NTesteV, xb, al) };
        if (st.LinQkvz != null)
        {
            // stessa matrice, due tratti di righe: qkv in mix, z in z
            cc.Add(C(st.LinQkvz, 0, ConvDim, xb, mix)); cc.Add(C(st.LinQkvz, ConvDim, DInner, xb, z));
        }
        else { cc.Add(C(st.LinQkv!, 0, ConvDim, xb, mix)); cc.Add(C(st.LinZ!, 0, DInner, xb, z)); }
        long td = Tempi.Ora();
        MatCpu.Tutti(cc); td = Tempi.Segna("DeltaNet proiezioni", td);

        float scala = 1f / MathF.Sqrt(hv);
        var y = Alloc(B, ConvDim);
        var uscita = Alloc(B, DInner);
        // 1) convoluzione causale: ogni canale scorre i token in ordine, i canali vanno in parallelo
        {
            float[] cs = st.ConvStato, w = st.Conv;
            // ogni pezzo di canali scorre i token in ordine (lo stato di ogni canale resta nel suo pezzo)
            APezzi(ConvDim, Math.Max(64, 65536 / Math.Max(1, B * KConv)), (c0, c1) =>
            {
                for (int b = 0; b < B; b++)
                {
                    float[] mb = mix[b], yb = y[b];
                    for (int c = c0; c < c1; c++)
                    {
                        int so = c * K1, wo = c * KConv;
                        float x = mb[c], sum = x * w[wo + K1];
                        for (int i = 0; i < K1; i++) sum += cs[so + i] * w[wo + i];
                        for (int i = 0; i < K1 - 1; i++) cs[so + i] = cs[so + i + 1];
                        if (K1 > 0) cs[so + K1 - 1] = x;
                        yb[c] = Silu(sum);
                    }
                }
            });
        }
        // 2) per token: norme di q e k, decadimento e beta per testa
        var dec = Alloc(B, NTesteV); var bet = Alloc(B, NTesteV);
        PerB(B, b =>
        {
            for (int h = 0; h < NTesteK; h++) { NormaL2(y[b].AsSpan(h * hk, hk)); NormaL2(y[b].AsSpan(nk + h * hk, hk)); }
            for (int h = 0; h < NTesteV; h++)
            {
                float a = al[b][h] + st.DtBias[h];
                float sp = a > 20f ? a : MathF.Log(1f + MathF.Exp(a));
                dec[b][h] = MathF.Exp(sp * st.A[h]); bet[b][h] = Sigm(be[b][h]);
            }
        });
        td = Tempi.Segna("DeltaNet convoluzione+norme", td);
        // 3) ricorrenza: ogni riga dello stato di ogni testa è indipendente → (testa, gruppo di righe) in parallelo, token in ordine
        {
            int cj = B >= 8 ? Math.Clamp((3 * Environment.ProcessorCount + NTesteV - 1) / NTesteV, 1, hv / 8) : 1;
            int rj = (hv + cj - 1) / cj;
            Parallel.For(0, NTesteV * cj, t =>
            {
                int h = t / cj, j0 = t % cj * rj, j1 = Math.Min(hv, j0 + rj), kh = h % NTesteK;
                var S = st.Stato.AsSpan(h * hk * hv, hk * hv);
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
        // 4) per token: norma dell'uscita e cancello sigmoid(z)
        PerB(B, b =>
        {
            var ub = uscita[b];
            for (int h = 0; h < NTesteV; h++)
            {
                var oh = ub.AsSpan(h * hv, hv); RmsNorm(oh, st.SsmNorm, oh);
                for (int j = 0; j < hv; j++) oh[j] *= Sigm(z[b][h * hv + j]);
            }
        });
        td = Tempi.Segna("DeltaNet uscita (norma)", td);
        MatMul(st.SsmOut, 0, D, uscita, o); Tempi.Segna("DeltaNet proiezioni", td);
    }

    /// MoE: softmax sul router, i migliori NUsati esperti, pesi normalizzati; più l'esperto condiviso con cancello sigmoid.
    void Ffn(Strato4 st, float[][] xs, float[][] o)
    {
        int B = xs.Length;
        if (st.Router == null)
        {
            int f = (int)st.Gate!.Righe;
            var g = Alloc(B, f); var u = Alloc(B, f);
            MatMul(st.Gate, 0, f, xs, g); MatMul(st.Up!, 0, f, xs, u);
            for (int b = 0; b < B; b++) for (int i = 0; i < f; i++) g[b][i] = Silu(g[b][i]) * u[b][i];
            MatMul(st.Down!, 0, D, g, o);
            return;
        }
        long tf = Tempi.Ora();
        var lg = Alloc(B, NEsperti); MatMul(st.Router, 0, NEsperti, xs, lg); tf = Tempi.Segna("MoE: router (matrice)", tf);
        // per token (in parallelo): softmax, i migliori NUsati, pesi normalizzati
        var tops = new int[B][]; var pesi = new float[B][];
        PerB(B, b =>
        {
            var p = lg[b]; float mx = p.Max(); float sum = 0;
            for (int i = 0; i < NEsperti; i++) { p[i] = MathF.Exp(p[i] - mx); sum += p[i]; }
            for (int i = 0; i < NEsperti; i++) p[i] /= sum;
            var top = Enumerable.Range(0, NEsperti).OrderByDescending(i => p[i]).Take(NUsati).ToArray();
            float s = MathF.Max(top.Sum(i => p[i]), 6.103515625e-5f);
            tops[b] = top; pesi[b] = top.Select(e => p[e] / s * ScalaEsperti).ToArray();
            Array.Clear(o[b]);
        });
        tf = Tempi.Segna("MoE: router (softmax e scelta)", tf);
        var perEsperto = new Dictionary<int, List<(int b, float w)>>();
        for (int b = 0; b < B; b++)
            for (int t = 0; t < tops[b].Length; t++)
            {
                int e = tops[b][t];
                if (!perEsperto.TryGetValue(e, out var lst)) perEsperto[e] = lst = new();
                lst.Add((b, pesi[b][t]));
            }
        // tutti gli esperti usati (e l'esperto condiviso) in un solo passaggio parallelo per gate+up e uno per down:
        // ogni esperto moltiplica i suoi pesi una volta per tutti i token che lo hanno scelto
        int ff = FfE;
        var lista = perEsperto.ToArray();
        var xe = new float[lista.Length][][]; var ge = new float[lista.Length][][]; var ue = new float[lista.Length][][]; var de = new float[lista.Length][][];
        var c1 = new List<MatCpu.Compito>(); var c2 = new List<MatCpu.Compito>();
        for (int k = 0; k < lista.Length; k++)
        {
            var (e, lst) = lista[k];
            var x = xe[k] = lst.Select(t => xs[t.b]).ToArray();
            ge[k] = Alloc(x.Length, ff); ue[k] = Alloc(x.Length, ff); de[k] = Alloc(x.Length, D);
            if (st.GateUpE != null) { c1.Add(C(st.GateUpE, (long)e * 2 * ff, ff, x, ge[k])); c1.Add(C(st.GateUpE, (long)e * 2 * ff + ff, ff, x, ue[k])); }
            else { c1.Add(C(st.GateE!, (long)e * ff, ff, x, ge[k])); c1.Add(C(st.UpE!, (long)e * ff, ff, x, ue[k])); }
            c2.Add(C(st.DownE!, (long)e * D, D, ge[k], de[k]));
        }
        float[][]? gs = null, us = null, ds = null; int fs = FfS;
        if (st.GateS != null)
        {
            gs = Alloc(B, fs); us = Alloc(B, fs); ds = Alloc(B, D);
            c1.Add(C(st.GateS, 0, fs, xs, gs)); c1.Add(C(st.UpS!, 0, fs, xs, us));
            c2.Add(C(st.DownS!, 0, D, gs, ds));
        }
        tf = Tempi.Segna("MoE: preparazione esperti", tf);
        MatCpu.Tutti(c1); tf = Tempi.Segna("MoE: esperti gate+up", tf);
        // SiLU(gate)·up: ogni riga (esperto, token) è indipendente
        var righe = new List<(float[] g, float[] u)>();
        for (int k = 0; k < lista.Length; k++) for (int i = 0; i < ge[k].Length; i++) righe.Add((ge[k][i], ue[k][i]));
        if (gs != null) for (int b = 0; b < B; b++) righe.Add((gs[b], us![b]));
        PerB(righe.Count, i => { var (g, u) = righe[i]; for (int j = 0; j < g.Length; j++) g[j] = Silu(g[j]) * u[j]; });
        tf = Tempi.Segna("MoE: SiLU", tf);
        MatCpu.Tutti(c2); tf = Tempi.Segna("MoE: esperti down", tf);
        // somma pesata delle uscite degli esperti, per token (in parallelo: ogni token scrive solo la sua riga)
        var contributi = new List<(float[] d, float w)>[B];
        for (int b = 0; b < B; b++) contributi[b] = new();
        for (int k = 0; k < lista.Length; k++)
            for (int i = 0; i < de[k].Length; i++) { var (b, w) = lista[k].Value[i]; contributi[b].Add((de[k][i], w)); }
        PerB(B, b =>
        {
            foreach (var (d, w) in contributi[b]) Mad(o[b], d, w);
            if (ds != null) Mad(o[b], ds[b], st.GateInpS != null ? Sigm(Dot(st.GateInpS, xs[b])) : 1f);
        });
        Tempi.Segna("MoE: somma", tf);
    }

    /// RoPE "imrope" sui primi NRot valori, coppie (i, i + NRot/2). Per il testo le posizioni t/h/w valgono p, la quarta 0.
    void Rope(Span<float> v, int p)
    {
        int half = NRot / 2, sect = Sezioni[0] + Sezioni[1] + Sezioni[2] + Sezioni[3];
        for (int i = 0; i < half; i++)
        {
            double pos = p;
            if (sect > 0)
            {
                int s = i % sect;
                bool txt = (s % 3 == 1 && s < 3 * Sezioni[1]) || (s % 3 == 2 && s < 3 * Sezioni[2]) || (s % 3 == 0 && s < 3 * Sezioni[0]);
                if (!txt) pos = 0;
            }
            double a = pos * invFreq[i]; float c = (float)Math.Cos(a), s2 = (float)Math.Sin(a);
            float x0 = v[i], x1 = v[i + half];
            v[i] = x0 * c - x1 * s2; v[i + half] = x0 * s2 + x1 * c;
        }
    }

    // ------------------------------------------------------------------ utilità
    static float Sigm(float x) => 1f / (1f + MathF.Exp(-x));
    static float Silu(float x) => x / (1f + MathF.Exp(-x));
    /// Array di lavoro azzerati. Con l'arena attiva vengono dalla memoria già usata negli strati precedenti
    /// (niente pagine nuove da chiedere al sistema a ogni strato); valgono solo fino al prossimo Arena.Reset().
    public static float[][] Alloc(int b, int n) { var a = new float[b][]; for (int i = 0; i < b; i++) a[i] = Arena.Prendi(n); return a; }
    static float[][] AllocNuovo(int b, int n) { var a = new float[b][]; for (int i = 0; i < b; i++) a[i] = new float[n]; return a; }

    void RmsNorm(ReadOnlySpan<float> x, ReadOnlySpan<float> w, Span<float> o)
    {
        float inv = 1f / MathF.Sqrt(Dot(x, x) / x.Length + Eps);
        for (int i = 0; i < x.Length; i++) o[i] = x[i] * inv * w[i];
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

    static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var va = MemoryMarshal.Cast<float, Vector<float>>(a); var vb = MemoryMarshal.Cast<float, Vector<float>>(b[..a.Length]);
        var acc = Vector<float>.Zero;
        for (int i = 0; i < va.Length; i++) acc += va[i] * vb[i];
        float s = Vector.Dot(acc, Vector<float>.One);
        for (int i = va.Length * Vector<float>.Count; i < a.Length; i++) s += a[i] * b[i];
        return s;
    }

    /// ys[b][i] = riga (r0 + i) di W · xs[b], per i = 0..nr−1 (MatCpu: 4 righe alla volta, ogni riga decodificata una volta per tutti i token).
    static void MatMul(Tens W, long r0, int nr, float[][] xs, float[][] ys) => MatCpu.Uno(W.L, r0, nr, W.Col, xs, ys, 1, W.Tipo == 30);
    static MatCpu.Compito C(Tens W, long r0, int nr, float[][] xs, float[][] ys) => new(W.L, r0, nr, W.Col, xs, ys, 1, W.Tipo == 30);
}

