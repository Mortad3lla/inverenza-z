// Modello35Gpu.cs (GgufChat35GPU) — il token intero TUTTO sulla GPU: le attivazioni restano in VRAM dall'inizio alla fine,
// la CPU manda le parole e riceve i logit. Le operazioni sono in TuttoGpu.cs (kernel PTX/Metal, o --gpufinta sulla CPU).
// Il calcolo di prima (Avanti in Modello35.cs) resta com'era: si usa con --misto, se qualcosa non sta in VRAM,
// e fa da riferimento per --controlla (ControllaTutto confronta i due).
sealed partial class Modello35
{
    public static bool Finta;   // --gpufinta: stesso percorso, ma le operazioni le fa la CPU (prova senza GPU)
    public bool TuttoGpu;
    Disp dg = null!;
    int sTok;                   // token per chiamata dell'attenzione (la tabella dei punteggi è sTok × teste × contesto)
    ulong tX, tXb, tO, tG, tU, tA, tK, tV, tZ, tBe, tAl, tQ, tGate, tAtt, tS, tY, tUsc, tDec, tBet, tL, tRope, gOutNorm;
    ulong[] gAN = null!, gPN = null!, gQN = null!, gKN = null!, gKC = null!, gVC = null!;
    ulong[] gConv = null!, gDt = null!, gA = null!, gSN = null!, gCS = null!, gSt = null!;
    float[] hX = Array.Empty<float>();
    const int BloccoGpu = 32;

    static IEnumerable<Matrice?> MatriciStrato(Strato35 s) => s.Lineare
        ? new Matrice?[] { s.Gate, s.Up, s.Down, s.SsmOut, s.LinQkvz ?? s.LinQkv, s.LinQkvz == null ? s.LinZ : null, s.BetaAlpha ?? s.Beta, s.BetaAlpha == null ? s.Alpha : null }
        : new Matrice?[] { s.Gate, s.Up, s.Down, s.Wo, s.Wqkv ?? s.Wq, s.Wqkv == null ? s.Wk : null, s.Wqkv == null ? s.Wv : null };

    /// Se tutto sta in VRAM prepara il calcolo tutto sulla GPU (memoria di lavoro, cache K/V, stati DeltaNet).
    /// Contesto automatico: se quello scelto non ci sta, il massimo che sta nella VRAM (almeno ContestoGpu.Minimo token).
    void PreparaTutto(Gpu? gpu, int chiesto)
    {
        if (Gpu.Misto || (gpu == null && !Finta)) return;
        string? no = null;
        if (DimTesta > 256 || DState > 256 || NRot > 256 || NRot % 2 != 0) no = "teste più larghe di 256 valori";
        else if (!Finta && (Out.Gpu == null || S.Any(s => MatriciStrato(s).Any(m => m != null && m.Gpu == null)))) no = "non tutte le matrici stanno in VRAM";
        if (no == null && !Finta) no = gpu!.CaricaTutto();
        if (no != null) { Console.WriteLine($"  calcolo tutto sulla GPU non attivo ({no}): modo misto come prima"); return; }
        dg = Finta ? new GpuFinta() : new Gpu.Vera(gpu!);
        if (Finta && Ctx > 4096) { Ctx = 4096; Console.WriteLine("  --gpufinta: contesto limitato a 4096 token"); }

        int qDim = NTeste * DimTesta, kvDim = NTesteKV * DimTesta, R = BloccoGpu + 4, NV = NTesteV;
        int nAtt = S.Count(s => !s.Lineare), nLin = NStrati - nAtt;
        int larA = Math.Max(2 * qDim + 2 * kvDim, ConvDim + DInner);
        long fisso = 4L * (R * (3L * D + 2L * Ffn + larA + 2L * kvDim + 2L * DInner + 4L * NV + 3L * qDim + ConvDim) + 4L * Vocab)
                   + 4L * nLin * ((KConv - 1L) * ConvDim + (long)NV * DState * DState + ConvDim * (long)KConv + 2 * NV + DState)
                   + 4L * NStrati * 2 * D + (64L << 20);
        long perTok = nAtt * 2L * kvDim * 2 + NRot * 4L + NTeste * 4L;
        long lib = dg.LiberaByte() - (256L << 20);
        if (fisso + Ctx * perTok > lib)
        {
            long c = Math.Min(Ctx, (lib - fisso) / perTok);
            if (chiesto > 0 || c < Math.Min(ContestoGpu.Minimo, CtxModello))
            {
                Console.WriteLine($"  calcolo tutto sulla GPU non attivo: in VRAM ci stanno {Math.Max(0, c):N0} token di contesto, " +
                                  (chiesto > 0 ? $"chiesti {Ctx:N0} (prova un --ctx più piccolo)" : "troppo pochi") + ": modo misto come prima");
                dg = null!; return;
            }
            int lungo = Ctx;
            Ctx = (int)c;
            Console.WriteLine($"  contesto {Ctx:N0} token (automatico: il massimo che sta nella VRAM col calcolo tutto sulla GPU)");
            Console.WriteLine($"  per un contesto più lungo, in modo misto (più lento): --ctx {lungo}");
        }

        ulong A(long nf) => dg.Alloca(Math.Max(1, nf) * 4);
        tX = A(R * D); tXb = A(R * D); tO = A(R * D); tG = A((long)R * Ffn); tU = A((long)R * Ffn);
        tA = A((long)R * larA); tK = A((long)R * kvDim); tV = A((long)R * kvDim); tZ = A((long)R * DInner);
        tBe = A(R * 2L * NV); tAl = A((long)R * NV); tDec = A((long)R * NV); tBet = A((long)R * NV);
        tQ = A((long)R * qDim); tGate = A((long)R * qDim); tAtt = A((long)R * qDim);
        tY = A((long)R * ConvDim); tUsc = A((long)R * DInner); tL = A(4L * Vocab);
        sTok = (int)Math.Clamp((64L << 20) / Math.Max(1L, (long)NTeste * Ctx * 4), 1, BloccoGpu);
        tS = A((long)sTok * NTeste * Ctx);
        tRope = dg.TabellaRope(Ctx, NRot, (p, i) => p * invFreq[i]);
        gOutNorm = dg.Carica(OutNorm);
        int L = NStrati;
        gAN = new ulong[L]; gPN = new ulong[L]; gQN = new ulong[L]; gKN = new ulong[L]; gKC = new ulong[L]; gVC = new ulong[L];
        gConv = new ulong[L]; gDt = new ulong[L]; gA = new ulong[L]; gSN = new ulong[L]; gCS = new ulong[L]; gSt = new ulong[L];
        for (int l = 0; l < L; l++)
        {
            var st = S[l];
            gAN[l] = dg.Carica(st.AttnNorm); gPN[l] = dg.Carica(st.PostNorm);
            if (!st.Lineare)
            {
                gQN[l] = dg.Carica(st.QNorm); gKN[l] = dg.Carica(st.KNorm);
                gKC[l] = dg.Alloca((long)Ctx * kvDim * 2); gVC[l] = dg.Alloca((long)Ctx * kvDim * 2);
            }
            else
            {
                gConv[l] = dg.Carica(st.Conv); gDt[l] = dg.Carica(st.DtBias); gA[l] = dg.Carica(st.A); gSN[l] = dg.Carica(st.SsmNorm);
                gCS[l] = A((KConv - 1L) * ConvDim); gSt[l] = A((long)NV * DState * DState);
            }
        }
        TuttoGpu = true; Blocco = BloccoGpu;
        AzzeraGpu();
        Console.WriteLine("  calcolo del token TUTTO sulla GPU (norme, convoluzioni, DeltaNet, attenzione, somme: niente copie tra una matrice e l'altra)" +
                          (Finta ? " — GPU FINTA (--gpufinta): le stesse operazioni sulla CPU, solo per prova" : ""));
    }

    void AzzeraGpu()
    {
        if (dg == null) return;
        for (int l = 0; l < NStrati; l++)
            if (S[l].Lineare) { dg.Zero(gCS[l], Math.Max(1, (KConv - 1L) * ConvDim)); dg.Zero(gSt[l], (long)NTesteV * DState * DState); }
    }

    void MM(Matrice W, ulong x, ulong y, int B) => dg.MatMul(W.Gpu, (xs, ys) => MatMulCpu(W, xs, ys), W.Righe, W.Colonne, x, y, B);

    float[] AvantiGpu(int[] toks, int pos0)
    {
        int B = toks.Length;
        if (B > BloccoGpu)   // più token di un blocco: a pezzi (lo stato va avanti uguale)
        {
            float[] r = Array.Empty<float>();
            for (int i = 0; i < B; i += BloccoGpu) r = AvantiGpu(toks[i..Math.Min(B, i + BloccoGpu)], pos0 + i);
            return r;
        }
        if (pos0 + B > Ctx) throw new Exception($"contesto pieno: {pos0 + B} token, la memoria della GPU ne tiene {Ctx} (usa --ctx)");
        long t = Tempi.Ora();
        if (hX.Length < B * D) hX = new float[B * D];
        var riga = new float[D];
        for (int b = 0; b < B; b++) { Emb.Riga(toks[b], riga); Array.Copy(riga, 0, hX, b * D, D); }
        dg.Scrivi(tX, hX, (long)B * D);
        for (int l = 0; l < NStrati; l++)
        {
            var st = S[l];
            dg.Norm(tX, gAN[l], tXb, D, 1, B, 0, D, 0, 0, Eps, 0);
            if (st.Lineare) DeltaNetGpu(l, st, B); else AttenzioneGpu(l, st, B, pos0);
            dg.Somma(tX, tO, (long)B * D);
            dg.Norm(tX, gPN[l], tXb, D, 1, B, 0, D, 0, 0, Eps, 0);
            MM(st.Gate, tXb, tG, B); MM(st.Up, tXb, tU, B);
            dg.Silu(tG, tU, (long)B * Ffn);
            MM(st.Down, tG, tO, B);
            dg.Somma(tX, tO, (long)B * D);
        }
        dg.Norm(tX, gOutNorm, tXb, D, 1, 1, 0, D, 0, (B - 1) * D, Eps, 0);
        MM(Out, Disp.Piu(tXb, (long)(B - 1) * D), tL, 1);
        var logits = new float[Vocab];
        dg.Leggi(tL, logits, Vocab);
        if (LogitDa < pos0 + B)   // prova --confronta: logit anche dei token prima dell'ultimo
        {
            int r0 = Math.Max(0, LogitDa - pos0);
            dg.Norm(tX, gOutNorm, tXb, D, 1, B, 0, D, 0, 0, Eps, 0);
            var buf = new float[4L * Vocab];
            for (int r = r0; r < B; r += 4)
            {
                int n = Math.Min(4, B - r);
                MM(Out, Disp.Piu(tXb, (long)r * D), tL, n); dg.Leggi(tL, buf, (long)n * Vocab);
                for (int i = 0; i < n; i++) LogitRighe.Add(buf.AsSpan(i * Vocab, Vocab).ToArray());
            }
        }
        Tempi.Segna("token tutto sulla GPU", t);
        return logits;
    }

    void AttenzioneGpu(int l, Strato35 st, int B, int pos0)
    {
        int hd = DimTesta, qDim = NTeste * hd, qf = 2 * qDim, kvDim = NTesteKV * hd, grp = NTeste / NTesteKV;
        ulong k, v; int rq, rk, rv, ok, ov;
        if (st.Wqkv != null) { MM(st.Wqkv, tXb, tA, B); rq = rk = rv = qf + 2 * kvDim; k = v = tA; ok = qf; ov = qf + kvDim; }
        else { MM(st.Wq!, tXb, tA, B); MM(st.Wk!, tXb, tK, B); MM(st.Wv!, tXb, tV, B); rq = qf; rk = rv = kvDim; k = tK; v = tV; ok = ov = 0; }
        // per testa [q | cancello]
        dg.Copia(tA, tQ, B, hd, NTeste, 2 * hd, hd, rq, qDim, 0);
        dg.Copia(tA, tGate, B, hd, NTeste, 2 * hd, hd, rq, qDim, hd);
        dg.Norm(tQ, gQN[l], tQ, hd, NTeste, B, hd, qDim, 0, 0, Eps, 0);
        dg.Rope(tQ, tRope, NTeste, B, pos0, qDim, hd, 0, NRot);
        dg.Norm(k, gKN[l], k, hd, NTesteKV, B, hd, rk, 0, ok, Eps, 0);
        dg.Rope(k, tRope, NTesteKV, B, pos0, rk, hd, ok, NRot);
        dg.Kvs(k, v, gKC[l], gVC[l], B, rk, rv, ok, ov, kvDim, pos0);
        float scala = 1f / MathF.Sqrt(hd);
        for (int b0 = 0; b0 < B; b0 += sTok)
        {
            int n = Math.Min(sTok, B - b0);
            dg.Att(Disp.Piu(tQ, (long)b0 * qDim), gKC[l], gVC[l], tS, Disp.Piu(tAtt, (long)b0 * qDim), 0, 0, n, pos0 + b0, NTeste, grp, kvDim, Ctx, hd, false, scala);
        }
        dg.Sig(tAtt, tGate, (long)B * qDim, 0);
        MM(st.Wo, tAtt, tO, B);
    }

    void DeltaNetGpu(int l, Strato35 st, int B)
    {
        int hk = DState, nk = NTesteK * hk, NV = NTesteV;
        int rsm;
        if (st.LinQkvz != null)
        {
            MM(st.LinQkvz, tXb, tA, B); rsm = ConvDim + DInner;
            dg.Copia(tA, tZ, B, DInner, 1, 0, 0, rsm, DInner, ConvDim);
        }
        else { MM(st.LinQkv, tXb, tA, B); MM(st.LinZ, tXb, tZ, B); rsm = ConvDim; }
        ulong al; int rsa, rsb, oa;
        if (st.BetaAlpha != null) { MM(st.BetaAlpha, tXb, tBe, B); al = tBe; rsa = rsb = 2 * NV; oa = NV; }
        else { MM(st.Beta, tXb, tBe, B); MM(st.Alpha, tXb, tAl, B); al = tAl; rsa = rsb = NV; oa = 0; }
        dg.Conv(tA, gConv[l], gCS[l], tY, rsm, ConvDim, KConv, B);
        dg.Norm(tY, 0, tY, hk, NTesteK, B, hk, ConvDim, 0, 0, Eps, 1);    // q: L2 per testa
        dg.Norm(tY, 0, tY, hk, NTesteK, B, hk, ConvDim, 0, nk, Eps, 1);   // k
        dg.DecBeta(al, tBe, gDt[l], gA[l], tDec, tBet, rsa, rsb, oa, 0, NV, B);
        dg.Delta(tY, tDec, tBet, gSt[l], tUsc, ConvDim, NTesteK, NV, hk, B, DInner, 1f / MathF.Sqrt(hk));
        dg.Norm(tUsc, gSN[l], tUsc, hk, NV, B, hk, DInner, 0, 0, Eps, 0);
        dg.Sig(tUsc, tZ, (long)B * DInner, 1);   // · SiLU(z)
        MM(st.SsmOut, tUsc, tO, B);
    }

    /// --controlla: lo stesso testo col calcolo di prima e con quello tutto sulla GPU (30 token, 3, poi uno alla volta).
    public bool ControllaTutto()
    {
        if (!TuttoGpu) { Console.WriteLine("(calcolo tutto sulla GPU non attivo: niente da confrontare)"); return true; }
        int n = Math.Min(41, Ctx - 1);
        var toks = Enumerable.Range(0, n).Select(i => (int)((i * 7919L + 13) % Vocab)).ToArray();
        float[][] Giro(bool tutto)
        {
            Azzera(); TuttoGpu = tutto; var r = new List<float[]>();
            int n0 = Math.Min(n - 8, 30);
            r.Add(Avanti(toks[..n0], 0)); r.Add(Avanti(toks[n0..(n0 + 3)], n0));
            for (int i = n0 + 3; i < n; i++) r.Add(Avanti(new[] { toks[i] }, i));
            return r.ToArray();
        }
        var a = Giro(false); var b = Giro(true);
        TuttoGpu = true; Azzera();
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
}
