// Confronta.cs — prova --confronta: quanto il motore si avvicina a llama.cpp sullo stesso testo.
// Una sola copia per tutti gli 8 motori (comune/). --salva funziona anche con un testo normale
// (--confronta testo.txt --salva base.kld): così un nostro modello BF16 fa da riferimento per i quantizzati
// senza llama.cpp, poi  --confronta base.kld  con il modello quantizzato.
//
// Il file di riferimento si crea con llama.cpp (stesso modello, stesso testo):
//   llama-perplexity -m modello.gguf -f testo.txt --kl-divergence-base base.kld
// Formato (llama.cpp tools/perplexity/perplexity.cpp): "_logits_", n_ctx, n_vocab, n_chunk (int32),
// token int32[n_ctx*n_chunk], poi per ogni pezzo (n_ctx-1-n_ctx/2) righe da nv = 2*((n_vocab+1)/2)+4 uint16:
// [scala f32][minimo f32] + log-probabilità quantizzate (log p = scala*u + minimo).
// Le misure sono le stesse di llama-perplexity --kl-divergence: perplessità, KL, Δp, stesso token.
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;

static class Confronta
{
    static readonly CultureInfo IC = CultureInfo.InvariantCulture;

    /// --salva nostro.kld: scrive anche i NOSTRI logit nel formato di llama.cpp (stessi token), per confrontare due versioni del motore
    /// tra loro (--confronta nostro.kld) o per darli a llama-perplexity --kl-divergence.
    public static string? Salva;

    /// logitPezzo(token, da): azzera la memoria, calcola tutto il pezzo e ridà i logit delle posizioni da..fine.
    /// Se il file non è di llama.cpp lo prende come testo e misura solo la perplessità (pezzi da 512 come llama-perplexity).
    public static int Esegui(string file, int maxPezzi, int ctxModello, Func<string, List<int>> codifica, Func<int, bool> controllo, Func<int[], int, List<float[]>> logitPezzo)
    {
        if (!File.Exists(file)) { Console.WriteLine("File non trovato: " + Path.GetFullPath(file)); return 1; }
        using var br = new BinaryReader(new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20));
        if (br.BaseStream.Length < 8 || Encoding.ASCII.GetString(br.ReadBytes(8)) != "_logits_")
        { br.Dispose(); return SoloTesto(file, maxPezzi, ctxModello, codifica, logitPezzo); }
        int nCtx = br.ReadInt32(), nVocab = br.ReadInt32(), nPezzi = br.ReadInt32();
        var tokens = MemoryMarshal.Cast<byte, int>(br.ReadBytes(checked(nCtx * nPezzi * 4))).ToArray();
        if (maxPezzi > 0) nPezzi = Math.Min(nPezzi, maxPezzi);
        int primo = nCtx / 2, righe = nCtx - 1 - primo, nv = 2 * ((nVocab + 1) / 2) + 4;
        if (ctxModello < nCtx) { Console.WriteLine($"Il riferimento usa pezzi da {nCtx} token: avvia con --ctx {nCtx} o più."); return 1; }

        // llama.cpp mette il BOS al posto del primo token di ogni pezzo solo se il modello lo chiede: allora è anche il token 0 del testo.
        bool bos = controllo(tokens[0]);
        BinaryWriter? bw = null;
        if (Salva != null)
        {
            bw = new BinaryWriter(new FileStream(Salva, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20));
            bw.Write(Encoding.ASCII.GetBytes("_logits_")); bw.Write(nCtx); bw.Write(nVocab); bw.Write(nPezzi);
            bw.Write(MemoryMarshal.AsBytes(tokens.AsSpan(0, nCtx * nPezzi)));
            Console.WriteLine("Salvo i nostri logit in " + Path.GetFullPath(Salva));
        }
        var nostri = new ushort[(long)righe * nv];
        Console.WriteLine($"Confronto con il riferimento ({Path.GetFileName(file)}): {nPezzi} pezzi da {nCtx} token, si misurano gli ultimi {righe} di ogni pezzo" +
                          $" ({(long)nPezzi * righe} token).  BOS: {(bos ? "sì (" + tokens[0] + ")" : "no")}.  Vocabolario: {nVocab}.");

        var baseU = new ushort[(long)righe * nv];
        var nll = new double[righe]; var nllB = new double[righe]; var kld = new double[righe]; var pd = new double[righe]; var stesso = new bool[righe];
        var tuttiKld = new List<float>(); var tuttiPd = new List<float>();
        double sN = 0, sN2 = 0, sB = 0, sB2 = 0, sNB = 0, sK = 0, sK2 = 0, sP2 = 0, sP4 = 0; long cont = 0, nStesso = 0;
        bool avvisoVocab = false;
        var swTot = Stopwatch.StartNew();

        Console.WriteLine();
        Console.WriteLine("pezzo   PPL nostra   PPL riferim.        KL      Δp RMS   stesso token   secondi");
        for (int c = 0; c < nPezzi; c++)
        {
            var sw = Stopwatch.StartNew();
            var toks = tokens.AsSpan(c * nCtx, nCtx).ToArray();
            if (bos) toks[0] = tokens[0];
            var lg = logitPezzo(toks, primo);
            if (lg.Count < righe) { Console.WriteLine($"ERRORE: il motore ha dato {lg.Count} righe di logit invece di {righe}."); return 2; }
            br.BaseStream.ReadExactly(MemoryMarshal.AsBytes(baseU.AsSpan()));
            int n = Math.Min(nVocab, lg[0].Length);
            if (bw != null)
            {
                Array.Clear(nostri);
                Parallel.For(0, righe, i => Quantizza(lg[i], n, nostri.AsSpan((int)((long)i * nv), nv)));
                bw.Write(MemoryMarshal.AsBytes(nostri.AsSpan()));
            }
            if (lg[0].Length != nVocab && !avvisoVocab) { avvisoVocab = true; Console.WriteLine($"(attenzione: il motore ha {lg[0].Length} logit, il riferimento {nVocab}: confronto i primi {n})"); }

            Parallel.For(0, righe, i =>
            {
                var l = lg[i]; var b = baseU.AsSpan((int)((long)i * nv), nv);
                float scala = BitConverter.Int32BitsToSingle(b[0] | (b[1] << 16)), minimo = BitConverter.Int32BitsToSingle(b[2] | (b[3] << 16));
                var q = b.Slice(4);
                int tok = tokens[c * nCtx + primo + i + 1];
                float mx = l[0]; int imax = 0;
                for (int j = 1; j < n; j++) if (l[j] > mx) { mx = l[j]; imax = j; }
                double se = 0; for (int j = 0; j < n; j++) se += MathF.Exp(l[j] - mx);
                float lse = (float)Math.Log(se), mxl = mx + lse;
                float v = mxl - l[tok], vb = -(scala * q[tok] + minimo);
                double k = 0; float pbMax = 0; int imaxB = -1;
                for (int j = 0; j < n; j++)
                {
                    float lpb = scala * q[j] + minimo;
                    if (j == 0 || lpb > pbMax) { pbMax = lpb; imaxB = j; }
                    if (lpb > -16f) k += MathF.Exp(lpb) * (lpb - l[j] + mxl);
                }
                nll[i] = v; nllB[i] = vb; kld[i] = k; stesso[i] = imax == imaxB; pd[i] = MathF.Exp(-v) - MathF.Exp(-vb);
            });
            for (int i = 0; i < righe; i++)
            {
                sN += nll[i]; sN2 += nll[i] * nll[i]; sB += nllB[i]; sB2 += nllB[i] * nllB[i]; sNB += nll[i] * nllB[i];
                sK += kld[i]; sK2 += kld[i] * kld[i]; sP2 += pd[i] * pd[i]; sP4 += pd[i] * pd[i] * pd[i] * pd[i];
                if (stesso[i]) nStesso++;
                tuttiKld.Add((float)kld[i]); tuttiPd.Add((float)pd[i]);
            }
            cont += righe;
            Console.WriteLine(string.Format(IC, "{0,5}   {1,10:F4}   {2,13:F4}   {3,8:F5}   {4,6:F3}%   {5,10:F3}%   {6,7:F1}",
                c + 1, Math.Exp(sN / cont), Math.Exp(sB / cont), sK / cont, 100 * Math.Sqrt(sP2 / cont), 100.0 * nStesso / cont, sw.Elapsed.TotalSeconds));
            if (c == 0 && nPezzi > 1) Console.WriteLine($"        (tempo previsto: circa {sw.Elapsed.TotalMinutes * nPezzi:N0} minuti)");
        }

        bw?.Dispose();
        var (ln, lnE) = Media(sN, sN2, cont); var (lb, lbE) = Media(sB, sB2, cont);
        double cov = cont < 10 ? 0 : (sNB / cont - (sN / cont) * (sB / cont)) / (cont - 1);
        double rap = ln - lb, rapE = Math.Sqrt(Math.Max(0, lnE * lnE + lbE * lbE - 2 * cov));
        var (km, kmE) = Media(sK, sK2, cont);
        double st = (double)nStesso / cont, stE = Math.Sqrt(st * (1 - st) / Math.Max(1, cont - 1));
        tuttiKld.Sort(); tuttiPd.Sort();
        var r = new StringBuilder();
        r.AppendLine();
        r.AppendLine($"====== Risultato: {cont} token confrontati in {swTot.Elapsed.TotalMinutes:N1} minuti ======");
        r.AppendLine(string.Format(IC, "Perplessità nostra       : {0,10:F4} ± {1:F4}", Math.Exp(ln), Math.Exp(ln) * lnE));
        r.AppendLine(string.Format(IC, "Perplessità riferimento : {0,10:F4} ± {1:F4}", Math.Exp(lb), Math.Exp(lb) * lbE));
        r.AppendLine(string.Format(IC, "Rapporto (1 = uguale)    : {0,10:F6} ± {1:F6}", Math.Exp(rap), Math.Exp(rap) * rapE));
        r.AppendLine(string.Format(IC, "KL media (0 = uguale)    : {0,10:F6} ± {1:F6}", km, kmE));
        r.AppendLine(string.Format(IC, "KL al 99% / massima      : {0,10:F6} / {1:F6}", Perc(tuttiKld, 0.99), tuttiKld[^1]));
        r.AppendLine(string.Format(IC, "Δp RMS                   : {0,9:F3}%", 100 * Math.Sqrt(sP2 / cont)));
        r.AppendLine(string.Format(IC, "Δp minimo / massimo      : {0,9:F3}% / {1:F3}%", 100 * tuttiPd[0], 100 * tuttiPd[^1]));
        r.AppendLine(string.Format(IC, "Stesso token             : {0,9:F3}% ± {1:F3}%   (diversi: {2} su {3})", 100 * st, 100 * stE, cont - nStesso, cont));
        r.AppendLine();
        r.AppendLine("Come leggerlo: stesso token = quante volte il motore sceglie la stessa parola del riferimento (llama.cpp o un nostro --salva);");
        r.AppendLine("KL = quanto sono diverse le probabilità. Qwen4-35B BF16: il solo arrotondamento BF16 degli ingressi dà già KL 0.018 (95% stesso token).");
        Console.Write(r.ToString());
        return 0;
    }

    /// Solo perplessità su un file di testo: stessi pezzi di llama-perplexity -f testo.txt (512 token, misura la seconda metà, senza BOS).
    static int SoloTesto(string file, int maxPezzi, int ctxModello, Func<string, List<int>> codifica, Func<int[], int, List<float[]>> logitPezzo)
    {
        const int nCtx = 512; int primo = nCtx / 2, righe = nCtx - 1 - primo;
        if (ctxModello < nCtx) { Console.WriteLine($"Servono pezzi da {nCtx} token: avvia con --ctx {nCtx} o più."); return 1; }
        var tokens = codifica(File.ReadAllText(file, Encoding.UTF8));
        int nPezzi = tokens.Count / nCtx;
        if (nPezzi < 1) { Console.WriteLine($"Testo troppo corto: {tokens.Count} token, ne servono almeno {nCtx}."); return 1; }
        if (maxPezzi > 0) nPezzi = Math.Min(nPezzi, maxPezzi);
        Console.WriteLine($"Perplessità sul testo: {tokens.Count} token, {nPezzi} pezzi da {nCtx} (llama.cpp: llama-perplexity -m modello -f testo.txt).");
        double sN = 0, sN2 = 0; long cont = 0; var sw = Stopwatch.StartNew();
        var nll = new double[righe];
        BinaryWriter? bw = null; ushort[] nostri = Array.Empty<ushort>(); int nv = 0;
        for (int c = 0; c < nPezzi; c++)
        {
            var toks = tokens.GetRange(c * nCtx, nCtx).ToArray();
            var lg = logitPezzo(toks, primo);
            if (Salva != null)   // logit di riferimento nel formato di llama.cpp (--kl-divergence-base), stessi pezzi
            {
                int nVocab = lg[0].Length;
                if (bw == null)
                {
                    bw = new BinaryWriter(new FileStream(Salva, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20));
                    bw.Write(Encoding.ASCII.GetBytes("_logits_")); bw.Write(nCtx); bw.Write(nVocab); bw.Write(nPezzi);
                    bw.Write(MemoryMarshal.AsBytes(tokens.GetRange(0, nCtx * nPezzi).ToArray().AsSpan()));
                    nv = 2 * ((nVocab + 1) / 2) + 4; nostri = new ushort[(long)righe * nv];
                    Console.WriteLine("Salvo i logit di riferimento in " + Path.GetFullPath(Salva));
                }
                Array.Clear(nostri);
                Parallel.For(0, righe, i => Quantizza(lg[i], nVocab, nostri.AsSpan((int)((long)i * nv), nv)));
                bw.Write(MemoryMarshal.AsBytes(nostri.AsSpan()));
            }
            Parallel.For(0, righe, i =>
            {
                var l = lg[i]; float mx = l.Max(); double se = 0;
                for (int j = 0; j < l.Length; j++) se += MathF.Exp(l[j] - mx);
                nll[i] = mx + Math.Log(se) - l[toks[primo + i + 1]];
            });
            foreach (var v in nll) { sN += v; sN2 += v * v; }
            cont += righe;
            Console.WriteLine(string.Format(IC, "[{0}/{1}] PPL {2:F4}", c + 1, nPezzi, Math.Exp(sN / cont)));
        }
        bw?.Dispose();
        var (ln, lnE) = Media(sN, sN2, cont);
        Console.WriteLine(string.Format(IC, "\nPerplessità: {0:F4} ± {1:F4}  ({2} token in {3:N1} minuti)", Math.Exp(ln), Math.Exp(ln) * lnE, cont, sw.Elapsed.TotalMinutes));
        if (Salva != null) Console.WriteLine($"Riferimento salvato: ora con un altro modello  --confronta {Path.GetFileName(Salva)}  (KL, stesso token %).");
        return 0;
    }

    /// Come log_softmax di llama-perplexity: [scala f32][minimo f32] + log-probabilità in uint16 (solo le ultime 16 unità sotto il massimo).
    static void Quantizza(float[] l, int n, Span<ushort> d)
    {
        float mx = l[0], mn = l[0];
        for (int i = 1; i < n; i++) { mx = Math.Max(mx, l[i]); mn = Math.Min(mn, l[i]); }
        mn = Math.Max(mn, mx - 16);
        double se = 0; for (int i = 0; i < n; i++) se += MathF.Exp(l[i] - mx);
        float lse = (float)Math.Log(se), minLp = mn - mx - lse, scala = (mx - mn) / 65535f;
        int sb = BitConverter.SingleToInt32Bits(scala), mb = BitConverter.SingleToInt32Bits(minLp);
        d[0] = (ushort)sb; d[1] = (ushort)(sb >> 16); d[2] = (ushort)mb; d[3] = (ushort)(mb >> 16);
        if (scala == 0) return;
        float inv = 1 / scala;
        for (int i = 0; i < n; i++) d[4 + i] = l[i] > mn ? (ushort)MathF.Round(inv * (l[i] - mn)) : (ushort)0;
    }

    static (double, double) Media(double s, double s2, long n)
    {
        if (n < 1) return (0, 0);
        double f = s / n, d = s2 / n - f * f;
        return (f, d > 0 && n > 10 ? Math.Sqrt(d / (n - 1)) : 0);
    }

    static double Perc(List<float> v, double fr)
    {
        double p = fr * (v.Count - 1); int i = (int)p; p -= i;
        return (1 - p) * v[i] + p * v[Math.Min(i + 1, v.Count - 1)];
    }
}
