// DecodZ.cs — decompressione su CPU dei pesi .ggufz (parte di MatriceZ).
// Una sola copia, collegata da tutti i motori che leggono .ggufz: un cambiamento qui vale per tutti.
// Il formato del file NON cambia (esponenti in codice Huffman, segno+mantissa 1 byte per peso) e la GPU non è toccata.
// Per andare veloce su qualsiasi CPU (con o senza AVX2/AVX-512, anche ARM):
//  - ogni riga è divisa in 4 tratti con il loro bit di partenza (calcolato al caricamento): 4 catene di
//    decodifica indipendenti nello stesso ciclo, che il processore porta avanti in parallelo;
//  - la tabella multi-simbolo scrive fino a 4 esponenti con una sola scrittura, senza salti condizionati;
//  - esponenti e segno+mantissa diventano float 16 alla volta con Vector128 (SSE2, AVX, NEON).
using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

sealed partial class MatriceZ
{
    const int TR = 4;   // tratti per riga
    int[] rc = Array.Empty<int>(), rbit = Array.Empty<int>(), rsm = Array.Empty<int>();
    int[] rtr = Array.Empty<int>();   // per riga: bit di partenza dei tratti 1..3 (-1 = riga a cavallo di due blocchi)

    int InizioTratto(int j) => j * Colonne / TR;

    /// Indice: per ogni riga in che blocco e a che bit inizia, e dove iniziano i suoi tratti (una volta al caricamento).
    public void Indicizza()
    {
        rc = new int[Righe]; rbit = new int[Righe]; rsm = new int[Righe];
        bool tratti = Colonne >= 64;
        rtr = tratti ? new int[(long)Righe * (TR - 1)] : Array.Empty<int>();
        int nb = tratti ? TR : 1;
        var off = new int[nb];
        for (int j = 0; j < nb; j++) off[j] = InizioTratto(j);
        var inizio = new long[Sm.Length];
        for (int c = 1; c < Sm.Length; c++) inizio[c] = inizio[c - 1] + Sm[c - 1].Length;
        Parallel.For(0, Sm.Length, c =>
        {
            byte[] e = Ex[c]; int n = Sm[c].Length; long g = inizio[c];
            long r = g / Colonne; int j = 0;   // primo confine (inizio di riga o di tratto) dentro questo blocco
            while (r * Colonne + off[j] < g) { if (++j == nb) { j = 0; r++; } }
            long prossima = r * Colonne + off[j];
            int bit = 0;
            for (int i = 0; i < n; i++)
            {
                if (g + i == prossima)
                {
                    if (j == 0) { rc[r] = c; rbit[r] = bit; rsm[r] = i; }
                    else rtr[r * (TR - 1) + j - 1] = bit;
                    if (++j == nb) { j = 0; r++; }
                    prossima = r * Colonne + off[j];
                }
                ulong v = BinaryPrimitives.ReverseEndianness(Unsafe.ReadUnaligned<ulong>(ref e[bit >> 3])) << (bit & 7);
                bit += Tab[(int)(v >> 48)] & 0xFF;
            }
        });
        if (tratti)
            for (int r = 0; r < Righe; r++)
                if ((long)rsm[r] + Colonne > Sm[rc[r]].Length) rtr[(long)r * (TR - 1)] = -1;
    }

    // Tabella "multi-simbolo": con 12 bit letti decodifica fino a 4 esponenti in un colpo solo.
    // Voce: 4 esponenti da 8 bit (bit 0-31) | (bit usati | n simboli << 16) << 32 ; parte alta 0 → codice lungo, usa Tab.
    const int MB = 12;
    ulong[] multi = Array.Empty<ulong>();

    public void CreaMulti()
    {
        multi = new ulong[1 << MB];
        for (int idx = 0; idx < multi.Length; idx++)
        {
            int usati = 0, n = 0; ulong v = 0;
            while (n < 4)
            {
                int ent = Tab[((idx << usati) & ((1 << MB) - 1)) << (16 - MB)];
                int l = ent & 0xFF;
                if (l == 0 || usati + l > MB) break;
                v |= (ulong)((ent >> 8) & 0xFF) << (8 * n);
                usati += l; n++;
            }
            multi[idx] = v | ((ulong)(usati | (n << 16)) << 32);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static float F(int sv, int esp) =>
        BitConverter.UInt32BitsToSingle((uint)(((sv & 0x80) << 24) | (esp << 23) | ((sv & 0x7F) << 16)));

    /// Un passo: scrive in o fino a 4 esponenti. Ritorna (esponenti scritti << 16) | bit consumati.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static int Passo(ref byte e0, ref ulong m0, ref ushort t0, int bit, ref byte o)
    {
        ulong v = BinaryPrimitives.ReverseEndianness(Unsafe.ReadUnaligned<ulong>(ref Unsafe.Add(ref e0, bit >> 3))) << (bit & 7);
        ulong m = Unsafe.Add(ref m0, (int)(v >> (64 - MB)));
        if ((m >> 32) == 0)
        {
            int ent = Unsafe.Add(ref t0, (int)(v >> 48));
            o = (byte)(ent >> 8);
            return (1 << 16) | (ent & 0xFF);
        }
        Unsafe.WriteUnaligned(ref o, (uint)m);
        return (int)(m >> 32);
    }

    /// Decodifica gli esponenti da k a fine (esclusa) partendo dal bit dato.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Tratto(ref byte e0, ref ulong m0, ref ushort t0, int bit, ref byte x0, int k, int fine)
    {
        while (k <= fine - 4)
        {
            int p = Passo(ref e0, ref m0, ref t0, bit, ref Unsafe.Add(ref x0, k));
            k += p >> 16; bit += p & 0xFFFF;
        }
        while (k < fine)
        {
            ulong v = BinaryPrimitives.ReverseEndianness(Unsafe.ReadUnaligned<ulong>(ref Unsafe.Add(ref e0, bit >> 3))) << (bit & 7);
            int ent = Unsafe.Add(ref t0, (int)(v >> 48));
            Unsafe.Add(ref x0, k++) = (byte)(ent >> 8);
            bit += ent & 0xFF;
        }
    }

    /// d[j] = float da segno+mantissa s[j] ed esponente x[j], per n pesi.
    static void Unisci(ref byte s0, ref byte x0, ref float d0, int n)
    {
        int j = 0;
        if (Vector128.IsHardwareAccelerated)
            for (; j <= n - 16; j += 16)
            {
                var (s1, s2) = Vector128.Widen(Vector128.LoadUnsafe(ref s0, (nuint)j));
                var (x1, x2) = Vector128.Widen(Vector128.LoadUnsafe(ref x0, (nuint)j));
                Otto(s1, x1, ref Unsafe.Add(ref d0, j));
                Otto(s2, x2, ref Unsafe.Add(ref d0, j + 8));
            }
        for (; j < n; j++) Unsafe.Add(ref d0, j) = F(Unsafe.Add(ref s0, j), Unsafe.Add(ref x0, j));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Otto(Vector128<ushort> s, Vector128<ushort> x, ref float d)
    {
        var (sa, sb) = Vector128.Widen(s);
        var (xa, xb) = Vector128.Widen(x);
        Vector128.As<uint, float>(Bit(sa, xa)).StoreUnsafe(ref d);
        Vector128.As<uint, float>(Bit(sb, xb)).StoreUnsafe(ref d, 4);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<uint> Bit(Vector128<uint> s, Vector128<uint> x) =>
        ((s << 24) & Vector128.Create(0x80000000u)) | (x << 23) | ((s << 16) & Vector128.Create(0x007F0000u));

    [ThreadStatic] static byte[]? espBuf;

    public override void Riga(int r, float[] dst)
    {
        var x = espBuf;
        if (x == null || x.Length < Colonne + 8) espBuf = x = new byte[Colonne + 8];
        ref byte x0 = ref MemoryMarshal.GetArrayDataReference(x);
        ref float d0 = ref MemoryMarshal.GetArrayDataReference(dst);
        ref ulong m0 = ref MemoryMarshal.GetArrayDataReference(multi);
        ref ushort t0 = ref MemoryMarshal.GetArrayDataReference(Tab);
        int c = rc[r], bit = rbit[r], si = rsm[r];
        long bt = (long)r * (TR - 1);
        if (rtr.Length != 0 && rtr[bt] >= 0)
        {
            // riga dentro un blocco solo: 4 tratti decodificati insieme
            ref byte e0 = ref MemoryMarshal.GetArrayDataReference(Ex[c]);
            int q1 = InizioTratto(1), q2 = InizioTratto(2), q3 = InizioTratto(3), q4 = Colonne;
            int b0 = bit, b1 = rtr[bt], b2 = rtr[bt + 1], b3 = rtr[bt + 2];
            int k0 = 0, k1 = q1, k2 = q2, k3 = q3;
            while (k0 <= q1 - 4 && k1 <= q2 - 4 && k2 <= q3 - 4 && k3 <= q4 - 4)
            {
                int p0 = Passo(ref e0, ref m0, ref t0, b0, ref Unsafe.Add(ref x0, k0));
                int p1 = Passo(ref e0, ref m0, ref t0, b1, ref Unsafe.Add(ref x0, k1));
                int p2 = Passo(ref e0, ref m0, ref t0, b2, ref Unsafe.Add(ref x0, k2));
                int p3 = Passo(ref e0, ref m0, ref t0, b3, ref Unsafe.Add(ref x0, k3));
                k0 += p0 >> 16; b0 += p0 & 0xFFFF;
                k1 += p1 >> 16; b1 += p1 & 0xFFFF;
                k2 += p2 >> 16; b2 += p2 & 0xFFFF;
                k3 += p3 >> 16; b3 += p3 & 0xFFFF;
            }
            Tratto(ref e0, ref m0, ref t0, b0, ref x0, k0, q1);
            Tratto(ref e0, ref m0, ref t0, b1, ref x0, k1, q2);
            Tratto(ref e0, ref m0, ref t0, b2, ref x0, k2, q3);
            Tratto(ref e0, ref m0, ref t0, b3, ref x0, k3, q4);
            Unisci(ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(Sm[c]), si), ref x0, ref d0, Colonne);
            return;
        }
        // riga a cavallo di due blocchi (o righe molto corte): un flusso solo, blocco per blocco
        int k = 0;
        while (k < Colonne)
        {
            byte[] s = Sm[c];
            if (si == s.Length) { c++; bit = 0; si = 0; continue; }
            int fine = k + Math.Min(Colonne - k, s.Length - si);
            Tratto(ref MemoryMarshal.GetArrayDataReference(Ex[c]), ref m0, ref t0, bit, ref x0, k, fine);
            Unisci(ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(s), si), ref Unsafe.Add(ref x0, k), ref Unsafe.Add(ref d0, k), fine - k);
            si += fine - k; k = fine;
        }
    }
}
