// Modello4Gpu.cs (GgufChatQwen4GPU) — il token intero TUTTO sulla GPU, solo se TUTTI i pesi (esperti compresi) sono in VRAM.
// Le attivazioni restano in VRAM; la CPU manda le parole e riceve i logit, più pochi numeri dove serve una scelta:
//  - MoE: i logit del router tornano alla CPU, che sceglie gli esperti esattamente come prima; i conti degli esperti restano sulla GPU;
//  - attenzione sparsa QSA: l'indicizzatore lavora sulla CPU come prima e manda alla GPU le celle da guardare;
//  - n-grammi (PLE): le righe della tabella (dal disco) le legge la CPU, il resto la GPU.
// Le operazioni sono in TuttoGpu.cs. Il calcolo di prima (Avanti in Modello4.cs) resta com'era: --misto, VRAM che non basta,
// riferimento per --controlla.
unsafe sealed partial class Modello4
{
    public static bool Finta;   // --gpufinta: stesso percorso, ma le operazioni le fa la CPU (prova senza GPU)
    public bool TuttoGpu;
    Disp dg = null!;
    const int BloccoGpu = 32;
    int sTok, RE, larF;
    ulong tRes, tXn, tG2, tLi, tLo, tInj, tMix, tO, tA, tK, tV, tZ, tBe, tAl, tDec, tBet, tQ, tGate, tAtt, tS, tY, tUsc;
    ulong tG, tU, tLg, tXe, tGe, tUe, tDe, tIdx, tW, tIdB, tUno, tSg, tDs, tL, tRope;
    ulong tEmb, tKey, tVal, tQn, tGt, tGated, tNrm, gPleHist, gPleNK, gPleNQ, gPleNC, gPleConv;
    ulong tC, tCO; long capC;
    readonly Dictionary<Hc, ulong> gHc = new();
    ulong[] gQN = null!, gKN = null!, gKC = null!, gVC = null!, gConv = null!, gDt = null!, gA = null!, gSN = null!, gCS = null!, gSt = null!, gGis = null!;
    float[] hX = Array.Empty<float>();

    /// Se tutti i pesi sono in VRAM prepara il calcolo tutto sulla GPU. Contesto automatico: se quello scelto non ci sta,
    /// il massimo che sta nella VRAM (almeno ContestoGpu.Minimo token).
    void PreparaTutto(Gpu? gpu, int chiesto)
    {
        if (Gpu.Misto || (gpu == null && !Finta)) return;
        string? no = null;
        if (DimTesta > 256 || DState > 256 || NRot > 256 || NRot % 2 != 0) no = "teste più larghe di 256 valori";
        else if (!Finta && Pesi().Any(w => w.peso.Gpu == null))
            no = $"non tutti i pesi stanno in VRAM: {Pesi().Count(w => w.peso.Gpu == null)} matrici sulla CPU";
        if (no == null && !Finta) no = gpu!.CaricaTutto();
        if (no != null) { Console.WriteLine($"  calcolo tutto sulla GPU non attivo ({no}): modo misto come prima"); return; }
        dg = Finta ? new GpuFinta() : new Gpu.Vera(gpu!);
        if (Finta && Ctx > 4096) { Ctx = 4096; Console.WriteLine("  --gpufinta: contesto limitato a 4096 token"); }

        int HD = Hcn * D, qDim = NTeste * DimTesta, kvDim = NTesteKV * DimTesta, R = BloccoGpu + 4, NV = NTesteV;
        int nAtt = S.Count(s => !s.Lineare);
        larF = Math.Max(1, Math.Max(FfS, S.Max(s => s.Gate != null ? (int)s.Gate.Righe : 0)));
        int nu = Math.Max(1, NUsati);
        RE = BloccoGpu * nu + 4 * Math.Min(Math.Max(1, NEsperti), BloccoGpu * nu) + 4;
        int larA = Math.Max(2 * qDim + 2 * kvDim, ConvDim + DInner);
        long conta = 0; bool vero = false;
        ulong A(long nf) { long b = Math.Max(1, nf) * 4; if (!vero) { conta += b; return 0; } return dg.Alloca(b); }
        void Buffer()
        {
            tRes = A((long)R * HD); tXn = A((long)R * HD); tG2 = A((long)R * HD); tLi = A((long)R * (HcLr + Hcn)); tLo = A((long)R * HcLr);
            tInj = A((long)R * Hcn); tMix = A((long)R * D); tO = A((long)R * D);
            tA = A((long)R * larA); tK = A((long)R * kvDim); tV = A((long)R * kvDim); tZ = A((long)R * DInner);
            tBe = A(R * 2L * NV); tAl = A((long)R * NV); tDec = A((long)R * NV); tBet = A((long)R * NV);
            tQ = A((long)R * qDim); tGate = A((long)R * qDim); tAtt = A((long)R * qDim);
            tY = A((long)R * ConvDim); tUsc = A((long)R * DInner);
            tG = A((long)R * larF); tU = A((long)R * larF); tDs = A((long)R * D); tSg = A(R); tIdB = A(R); tUno = A(R);
            tLg = A((long)R * Math.Max(1, NEsperti)); tXe = A((long)RE * D); tGe = A((long)RE * Math.Max(1, FfE)); tUe = A((long)RE * Math.Max(1, FfE));
            tDe = A((long)RE * D); tIdx = A(RE); tW = A(RE);
            tL = A(4L * Vocab);
            if (PleStrato >= 0)
            {
                tEmb = A((long)R * D); tKey = A((long)R * HD); tVal = A((long)R * D); tQn = A((long)R * HD); tGt = A((long)R * Hcn);
                tGated = A((long)R * HD); tNrm = A((long)R * HD); gPleHist = A((PleK - 1L) * PleN * HD);
            }
        }
        Buffer();
        long fisso = conta + 4L * NStrati * ((KConv - 1L) * ConvDim + (long)NV * DState * DState + ConvDim * (long)KConv + 6L * HD) + (64L << 20) + (64L << 20);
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
        vero = true; Buffer();
        sTok = (int)Math.Clamp((64L << 20) / Math.Max(1L, (long)NTeste * Ctx * 4), 1, BloccoGpu);
        tS = A((long)sTok * NTeste * Ctx);
        int sect = Sezioni[0] + Sezioni[1] + Sezioni[2] + Sezioni[3];
        tRope = dg.TabellaRope(Ctx, NRot, (p, i) =>
        {
            double pos = p;
            if (sect > 0)
            {
                int s = i % sect;
                bool txt = (s % 3 == 1 && s < 3 * Sezioni[1]) || (s % 3 == 2 && s < 3 * Sezioni[2]) || (s % 3 == 0 && s < 3 * Sezioni[0]);
                if (!txt) pos = 0;
            }
            return pos * invFreq[i];
        });
        dg.ScriviI(tIdB, Enumerable.Range(0, R).ToArray(), R);
        dg.Scrivi(tUno, Enumerable.Repeat(1f, R).ToArray(), R);
        void CaricaHc(Hc h) { if (!gHc.ContainsKey(h)) gHc[h] = dg.Carica(h.Norm); }
        CaricaHc(HcTesta);
        int L = NStrati;
        gQN = new ulong[L]; gKN = new ulong[L]; gKC = new ulong[L]; gVC = new ulong[L]; gConv = new ulong[L]; gDt = new ulong[L];
        gA = new ulong[L]; gSN = new ulong[L]; gCS = new ulong[L]; gSt = new ulong[L]; gGis = new ulong[L];
        for (int l = 0; l < L; l++)
        {
            var st = S[l];
            CaricaHc(st.HcAttn); CaricaHc(st.HcFfn);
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
            if (st.GateInpS != null) gGis[l] = dg.Carica(st.GateInpS);
            if (l == PleStrato)
            {
                gPleNK = dg.Carica(st.PleNormKey!); gPleNQ = dg.Carica(st.PleNormQuery!); gPleNC = dg.Carica(st.PleNormConv!); gPleConv = dg.Carica(st.PleConv!);
            }
        }
        TuttoGpu = true; Blocco = BloccoGpu;
        AzzeraGpu();
        Console.WriteLine("  calcolo del token TUTTO sulla GPU (hyper-connection, DeltaNet, attenzione, esperti, somme: niente copie tra una matrice e l'altra)" +
                          (Finta ? " — GPU FINTA (--gpufinta): le stesse operazioni sulla CPU, solo per prova" : ""));
    }

    void AzzeraGpu()
    {
        if (dg == null) return;
        for (int l = 0; l < NStrati; l++)
            if (S[l].Lineare) { dg.Zero(gCS[l], Math.Max(1, (KConv - 1L) * ConvDim)); dg.Zero(gSt[l], (long)NTesteV * DState * DState); }
        if (PleStrato >= 0) dg.Zero(gPleHist, Math.Max(1, (PleK - 1L) * PleN * Hcn * D));
    }

    /// Y = righe r0..r0+nr di W · X (X, Y nella memoria della GPU).
    void MM(Peso W, long r0, int nr, ulong x, ulong y, int B) =>
        dg.MatMul(W.Gpu == null ? null : r0 == 0 && nr == W.Righe ? W.Gpu : Gpu.Vista(W.Gpu, r0, nr), (xs, ys) => MatMulCpu(W, r0, nr, xs, ys), nr, W.Col, x, y, B);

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
        int HD = Hcn * D;
        if (storia.Count > pos0) storia.RemoveRange(pos0, storia.Count - pos0);
        storia.AddRange(toks);
        if (hX.Length < B * HD) hX = new float[B * HD];
        var e = new float[D];
        for (int b = 0; b < B; b++) { Emb.Riga(toks[b], e); for (int c = 0; c < Hcn; c++) e.CopyTo(hX, b * HD + c * D); }
        dg.Scrivi(tRes, hX, (long)B * HD);
        for (int l = 0; l < NStrati; l++)
        {
            var st = S[l];
            Arena.Reset();
            if (l == PleStrato) PleGpu(st, B, pos0);
            MixGpu(st.HcAttn, tRes, B);
            if (st.Lineare) DeltaNetGpu(l, st, B); else AttenzioneGpu(l, st, B, pos0);
            dg.HcComb(tRes, tO, tInj, B, Hcn, D, Hcn);
            MixGpu(st.HcFfn, tRes, B);
            FfnGpu(l, st, B);
            dg.HcComb(tRes, tO, tInj, B, Hcn, D, Hcn);
        }
        MixGpu(HcTesta, Disp.Piu(tRes, (long)(B - 1) * HD), 1);
        MM(Out, 0, Vocab, tMix, tL, 1);
        var logits = new float[Vocab];
        dg.Leggi(tL, logits, Vocab);
        if (LogitDa < pos0 + B)   // prova --confronta: logit anche dei token prima dell'ultimo
        {
            int r0 = Math.Max(0, LogitDa - pos0);
            MixGpu(HcTesta, tRes, B);
            var buf = new float[4L * Vocab];
            for (int r = r0; r < B; r += 4)
            {
                int n = Math.Min(4, B - r);
                MM(Out, 0, Vocab, Disp.Piu(tMix, (long)r * D), tL, n); dg.Leggi(tL, buf, (long)n * Vocab);
                for (int i = 0; i < n; i++) LogitRighe.Add(buf.AsSpan(i * Vocab, Vocab).ToArray());
            }
        }
        Tempi.Segna("token tutto sulla GPU", t);
        return logits;
    }

    /// build_hc_mix sulla GPU: tMix = media pesata dei flussi; tInj = pesi di riscrittura (se il blocco li ha).
    void MixGpu(Hc w, ulong res, int B)
    {
        int HD = Hcn * D; float k = 1f / Hcn;
        dg.Norm(res, gHc[w], tXn, D, Hcn, B, D, HD, D, 0, Eps, 0);
        if (w.DownInject != null)
        {
            int r = HcLr + Hcn; MM(w.DownInject, 0, r, tXn, tLi, B);
            dg.Lin(tLi, tLo, B, r, 0, HcLr, HcLr, 1, k);
            dg.Lin(tLi, tInj, B, r, HcLr, Hcn, Hcn, 0, k);
        }
        else
        {
            MM(w.Down!, 0, HcLr, tXn, tLo, B);
            dg.Lin(tLo, tLo, B, HcLr, 0, HcLr, HcLr, 1, k);
            if (w.Inject != null) { MM(w.Inject, 0, Hcn, tXn, tInj, B); dg.Lin(tInj, tInj, B, Hcn, 0, Hcn, Hcn, 0, k); }
        }
        MM(w.Up, 0, HD, tLo, tG2, B);
        dg.HcMix(tXn, tG2, tMix, B, D, Hcn, k);
    }

    /// Embedding a n-grammi: le righe della tabella le sceglie e legge la CPU (come prima), il resto sulla GPU.
    void PleGpu(Strato4 st, int B, int pos0)
    {
        int HD = Hcn * D;
        var emb = new float[B * D];
        PerB(B, b =>
        {
            var ctxT = new long[PleN];
            int p = pos0 + b;
            ctxT[0] = storia[p]; bool cut = false;
            for (int s = 1; s < PleN; s++)
            {
                long tk = cut || p - s < 0 ? -1 : storia[p - s];
                cut = cut || tk < 0 || tk == PleEos;
                ctxT[s] = cut ? PleEos : tk;
            }
            var eb = emb.AsSpan(b * D, D);
            for (int n = 2; n <= PleN; n++)
            {
                ulong mixed = (ulong)ctxT[0] * PleMolt[0];
                for (int j = 1; j < n; j++) mixed ^= (ulong)ctxT[j] * PleMolt[j];
                for (int g = 0; g < PlePerN; g++)
                {
                    int h = (n - 2) * PlePerN + g;
                    long riga = (int)(mixed % PleVoc[h] + PleOff[h]);
                    PleTab!.Riga(riga, emb.AsSpan(b * D + h * PleDim, PleDim));
                }
            }
            if (PleScala != 1f) for (int i = 0; i < D; i++) eb[i] *= PleScala;
        });
        dg.Scrivi(tEmb, emb, (long)B * D);
        MM(st.PleKey!, 0, HD, tEmb, tKey, B); MM(st.PleValue!, 0, D, tEmb, tVal, B);
        dg.Norm(tKey, gPleNK, tKey, D, Hcn, B, D, HD, D, 0, Eps, 0);
        dg.Norm(tRes, gPleNQ, tQn, D, Hcn, B, D, HD, D, 0, Eps, 0);
        dg.PleDot(tKey, tQn, tGt, B, D, Hcn);
        dg.PleGate(tVal, tGt, tGated, B, D, Hcn);
        dg.Norm(tGated, gPleNC, tNrm, D, Hcn, B, D, HD, D, 0, Eps, 0);
        dg.PleConv(tRes, tGated, tNrm, gPleConv, gPleHist, B, HD, PleK, PleN);
    }

    void AttenzioneGpu(int l, Strato4 st, int B, int pos0)
    {
        int hd = DimTesta, qDim = NTeste * hd, qf = 2 * qDim, kvDim = NTesteKV * hd, grp = NTeste / NTesteKV;
        int[]?[]? scelti = null;
        if (st.IdxK != null)
        {
            // QSA: l'indicizzatore resta sulla CPU (come prima); servono gli ingressi dello strato
            CresciIdx(st, pos0 + B);
            var h = new float[B * D]; dg.Leggi(tMix, h, (long)B * D);
            var xb = Alloc(B, D); for (int b = 0; b < B; b++) h.AsSpan(b * D, D).CopyTo(xb[b]);
            scelti = Qsa(st, xb, pos0);
            if (scelti.All(c => c == null)) scelti = null;
        }
        ulong k, v; int rq, rk, rv, ok, ov;
        if (st.Wqkv != null) { MM(st.Wqkv, 0, qf + 2 * kvDim, tMix, tA, B); rq = rk = rv = qf + 2 * kvDim; k = v = tA; ok = qf; ov = qf + kvDim; }
        else { MM(st.Wq!, 0, qf, tMix, tA, B); MM(st.Wk!, 0, kvDim, tMix, tK, B); MM(st.Wv!, 0, kvDim, tMix, tV, B); rq = qf; rk = rv = kvDim; k = tK; v = tV; ok = ov = 0; }
        dg.Copia(tA, tQ, B, hd, NTeste, 2 * hd, hd, rq, qDim, 0);
        dg.Copia(tA, tGate, B, hd, NTeste, 2 * hd, hd, rq, qDim, hd);
        dg.Norm(tQ, gQN[l], tQ, hd, NTeste, B, hd, qDim, 0, 0, Eps, 0);
        dg.Rope(tQ, tRope, NTeste, B, pos0, qDim, hd, 0, NRot);
        dg.Norm(k, gKN[l], k, hd, NTesteKV, B, hd, rk, 0, ok, Eps, 0);
        dg.Rope(k, tRope, NTesteKV, B, pos0, rk, hd, ok, NRot);
        dg.Kvs(k, v, gKC[l], gVC[l], B, rk, rv, ok, ov, kvDim, pos0);
        if (scelti != null)
        {
            // celle di ogni token (null = tutte da 0 a p) in un solo elenco + inizio di ogni token
            var co = new int[B + 1]; long tot = 0;
            for (int b = 0; b < B; b++) { co[b] = (int)tot; tot += scelti[b]?.Length ?? pos0 + b + 1; }
            co[B] = (int)tot;
            var cel = new int[tot];
            for (int b = 0; b < B; b++)
                if (scelti[b] is int[] c) c.CopyTo(cel, co[b]); else for (int i = 0; i <= pos0 + b; i++) cel[co[b] + i] = i;
            if (tot > capC)
            {
                if (tC != 0) { dg.Libera(tC); dg.Libera(tCO); }
                capC = Math.Max(tot, 2 * capC); tC = dg.Alloca(capC * 4); tCO = dg.Alloca((BloccoGpu + 2) * 4L);
            }
            dg.ScriviI(tC, cel, (int)tot); dg.ScriviI(tCO, co, B + 1);
        }
        for (int b0 = 0; b0 < B; b0 += sTok)
        {
            int n = Math.Min(sTok, B - b0);
            dg.Att(Disp.Piu(tQ, (long)b0 * qDim), gKC[l], gVC[l], tS, Disp.Piu(tAtt, (long)b0 * qDim), tC, scelti != null ? Disp.Piu(tCO, b0) : 0,
                   n, pos0 + b0, NTeste, grp, kvDim, Ctx, hd, scelti != null, ScalaAtt);
        }
        dg.Sig(tAtt, tGate, (long)B * qDim, 0);
        MM(st.Wo, 0, D, tAtt, tO, B);
    }

    /// Le memorie dell'indicizzatore QSA (sulla CPU) per `servono` token; la cache K/V della CPU qui non serve.
    void CresciIdx(Strato4 st, int servono)
    {
        if ((st.IdxRaw?.Length ?? 0) >= (long)servono * IdxDim && (st.IdxPool?.Length ?? 0) >= (servono / KPool + 1) * IdxDim) return;
        int nuova = (int)Math.Min(Math.Max((long)servono, Math.Max(1024L, 2L * ((st.IdxRaw?.Length ?? 0) / IdxDim))), Math.Max(servono, Ctx));
        Array.Resize(ref st.IdxRaw, nuova * IdxDim); Array.Resize(ref st.IdxPool, (nuova / KPool + 1) * IdxDim);
    }

    /// Gated DeltaNet (uscita · sigmoid(z)).
    void DeltaNetGpu(int l, Strato4 st, int B)
    {
        int hk = DState, nk = NTesteK * hk, NV = NTesteV, rsm;
        if (st.LinQkvz != null)
        {
            MM(st.LinQkvz, 0, ConvDim + DInner, tMix, tA, B); rsm = ConvDim + DInner;
            dg.Copia(tA, tZ, B, DInner, 1, 0, 0, rsm, DInner, ConvDim);
        }
        else { MM(st.LinQkv!, 0, ConvDim, tMix, tA, B); MM(st.LinZ!, 0, DInner, tMix, tZ, B); rsm = ConvDim; }
        MM(st.Beta, 0, NV, tMix, tBe, B); MM(st.Alpha, st.AlphaR0, NV, tMix, tAl, B);
        dg.Conv(tA, gConv[l], gCS[l], tY, rsm, ConvDim, KConv, B);
        dg.Norm(tY, 0, tY, hk, NTesteK, B, hk, ConvDim, 0, 0, Eps, 1);
        dg.Norm(tY, 0, tY, hk, NTesteK, B, hk, ConvDim, 0, nk, Eps, 1);
        dg.DecBeta(tAl, tBe, gDt[l], gA[l], tDec, tBet, NV, NV, 0, 0, NV, B);
        dg.Delta(tY, tDec, tBet, gSt[l], tUsc, ConvDim, NTesteK, NV, hk, B, DInner, 1f / MathF.Sqrt(hk));
        dg.Norm(tUsc, gSN[l], tUsc, hk, NV, B, hk, DInner, 0, 0, Eps, 0);
        dg.Sig(tUsc, tZ, (long)B * DInner, 0);
        MM(st.SsmOut, 0, D, tUsc, tO, B);
    }

    /// FFN: densa, oppure MoE (router sulla GPU, scelta degli esperti sulla CPU come prima, esperti sulla GPU).
    void FfnGpu(int l, Strato4 st, int B)
    {
        if (st.Router == null)
        {
            int f = (int)st.Gate!.Righe;
            MM(st.Gate, 0, f, tMix, tG, B); MM(st.Up!, 0, f, tMix, tU, B);
            dg.Silu(tG, tU, (long)B * f);
            MM(st.Down!, 0, D, tG, tO, B);
            return;
        }
        MM(st.Router, 0, NEsperti, tMix, tLg, B);
        var lg = new float[B * NEsperti]; dg.Leggi(tLg, lg, (long)B * NEsperti);
        var tops = new int[B][]; var pesi = new float[B][];
        PerB(B, b =>
        {
            var p = lg.AsSpan(b * NEsperti, NEsperti).ToArray(); float mx = p.Max(); float sum = 0;
            for (int i = 0; i < NEsperti; i++) { p[i] = MathF.Exp(p[i] - mx); sum += p[i]; }
            for (int i = 0; i < NEsperti; i++) p[i] /= sum;
            var top = Enumerable.Range(0, NEsperti).OrderByDescending(i => p[i]).Take(NUsati).ToArray();
            float s = MathF.Max(top.Sum(i => p[i]), 6.103515625e-5f);
            tops[b] = top; pesi[b] = top.Select(e => p[e] / s * ScalaEsperti).ToArray();
        });
        var perEsperto = new Dictionary<int, List<(int b, float w)>>();
        for (int b = 0; b < B; b++)
            for (int t = 0; t < tops[b].Length; t++)
            {
                int e = tops[b][t];
                if (!perEsperto.TryGetValue(e, out var lst)) perEsperto[e] = lst = new();
                lst.Add((b, pesi[b][t]));
            }
        // ogni esperto ha i suoi token in un tratto di righe (che parte da un multiplo di 4: i kernel scrivono a gruppi di 4)
        var lista = perEsperto.ToArray(); var off = new int[lista.Length]; int tot = 0;
        for (int k = 0; k < lista.Length; k++) { off[k] = tot; tot += (lista[k].Value.Count + 3) / 4 * 4; }
        var idx = new int[tot]; var w = new float[tot];
        for (int k = 0; k < lista.Length; k++)
            for (int i = 0; i < lista[k].Value.Count; i++) { idx[off[k] + i] = lista[k].Value[i].b; w[off[k] + i] = lista[k].Value[i].w; }
        dg.ScriviI(tIdx, idx, tot); dg.Scrivi(tW, w, tot);
        int ff = FfE;
        for (int k = 0; k < lista.Length; k++)
        {
            int e = lista[k].Key, n = lista[k].Value.Count; long o = off[k];
            dg.Racc(tMix, Disp.Piu(tXe, o * D), Disp.Piu(tIdx, o), n, D);
            ulong xe = Disp.Piu(tXe, o * D), ge = Disp.Piu(tGe, o * ff), ue = Disp.Piu(tUe, o * ff);
            if (st.GateUpE != null) { MM(st.GateUpE, (long)e * 2 * ff, ff, xe, ge, n); MM(st.GateUpE, (long)e * 2 * ff + ff, ff, xe, ue, n); }
            else { MM(st.GateE!, (long)e * ff, ff, xe, ge, n); MM(st.UpE!, (long)e * ff, ff, xe, ue, n); }
        }
        int fs = FfS;
        if (st.GateS != null) { MM(st.GateS, 0, fs, tMix, tG, B); MM(st.UpS!, 0, fs, tMix, tU, B); }
        dg.Silu(tGe, tUe, (long)tot * ff);
        if (st.GateS != null) dg.Silu(tG, tU, (long)B * fs);
        for (int k = 0; k < lista.Length; k++)
        {
            int e = lista[k].Key, n = lista[k].Value.Count; long o = off[k];
            MM(st.DownE!, (long)e * D, D, Disp.Piu(tGe, o * ff), Disp.Piu(tDe, o * D), n);
        }
        if (st.GateS != null) MM(st.DownS!, 0, D, tG, tDs, B);
        // somma pesata, esperto dopo esperto nello stesso ordine della CPU (ogni esperto ha token diversi: niente conflitti)
        dg.Zero(tO, (long)B * D);
        for (int k = 0; k < lista.Length; k++)
        {
            long o = off[k];
            dg.MadIdx(tO, Disp.Piu(tDe, o * D), Disp.Piu(tIdx, o), Disp.Piu(tW, o), lista[k].Value.Count, D);
        }
        if (st.GateS != null)
        {
            ulong pw = tUno;
            if (st.GateInpS != null) { dg.DotSig(tMix, gGis[l], tSg, B, D); pw = tSg; }
            dg.MadIdx(tO, tDs, tIdB, pw, B, D);
        }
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
