// Qwen35.cs — pezzi uguali di GgufChat35 e GgufChat35GPU: matrice quantizzata (con Q4_0), strato, file del modello.
// Prima c'era una copia identica in ognuno dei due motori.
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.Win32.SafeHandles;

/// Pesi QUANTIZZATI a blocchi (formati di llama.cpp): ogni riga viene riconvertita in float al momento del calcolo.
sealed class MatriceQ : Matrice
{
    public override int Costo => 3;
    public byte[] D = Array.Empty<byte>();
    public uint Tipo; public int BytePerRiga;
    public override long Byte => D.LongLength;

    // tipo → (valori per blocco, byte per blocco)
    public static readonly Dictionary<uint, (string nome, int qk, int sz)> Tipi = new()
    {
        [2] = ("Q4_0", 32, 18), [8] = ("Q8_0", 32, 34), [12] = ("Q4_K", 256, 144), [13] = ("Q5_K", 256, 176), [14] = ("Q6_K", 256, 210),
    };

    static float H(byte[] x, int o) => (float)BitConverter.ToHalf(x, o);

    static void ScaleMin(byte[] x, int q, int j, out int d, out int m)
    {
        if (j < 4) { d = x[q + j] & 63; m = x[q + j + 4] & 63; }
        else { d = (x[q + j + 4] & 0xF) | ((x[q + j - 4] >> 6) << 4); m = (x[q + j + 4] >> 4) | ((x[q + j] >> 6) << 4); }
    }

    public override void Riga(int r, float[] y)
    {
        byte[] x = D; int o0 = r * BytePerRiga; // le matrici quantizzate stanno sotto i 2 GB
        switch (Tipo)
        {
            case 2: // Q4_0: half d, qs[16] (4 bit, -8)
                for (int b = 0; b < Colonne / 32; b++)
                {
                    int o = o0 + b * 18; float d = H(x, o);
                    for (int l = 0; l < 16; l++)
                    {
                        y[b * 32 + l] = d * ((x[o + 2 + l] & 0xF) - 8);
                        y[b * 32 + l + 16] = d * ((x[o + 2 + l] >> 4) - 8);
                    }
                }
                break;
            case 8: // Q8_0: half d, int8 qs[32]
                for (int b = 0; b < Colonne / 32; b++)
                {
                    int o = o0 + b * 34; float d = H(x, o);
                    for (int l = 0; l < 32; l++) y[b * 32 + l] = d * (sbyte)x[o + 2 + l];
                }
                break;
            case 12: // Q4_K: half d, half dmin, scales[12], qs[128]
                for (int b = 0; b < Colonne / 256; b++)
                {
                    int o = o0 + b * 144; float d = H(x, o), dmin = H(x, o + 2);
                    int q = o + 16, yi = b * 256, iss = 0;
                    for (int j = 0; j < 256; j += 64)
                    {
                        ScaleMin(x, o + 4, iss, out int s1, out int m1); ScaleMin(x, o + 4, iss + 1, out int s2, out int m2);
                        float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
                        for (int l = 0; l < 32; l++) y[yi++] = d1 * (x[q + l] & 0xF) - mm1;
                        for (int l = 0; l < 32; l++) y[yi++] = d2 * (x[q + l] >> 4) - mm2;
                        q += 32; iss += 2;
                    }
                }
                break;
            case 13: // Q5_K: half d, half dmin, scales[12], qh[32], qs[128]
                for (int b = 0; b < Colonne / 256; b++)
                {
                    int o = o0 + b * 176; float d = H(x, o), dmin = H(x, o + 2);
                    int qh = o + 16, ql = o + 48, yi = b * 256, iss = 0, u1 = 1, u2 = 2;
                    for (int j = 0; j < 256; j += 64)
                    {
                        ScaleMin(x, o + 4, iss, out int s1, out int m1); ScaleMin(x, o + 4, iss + 1, out int s2, out int m2);
                        float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
                        for (int l = 0; l < 32; l++) y[yi++] = d1 * ((x[ql + l] & 0xF) + ((x[qh + l] & u1) != 0 ? 16 : 0)) - mm1;
                        for (int l = 0; l < 32; l++) y[yi++] = d2 * ((x[ql + l] >> 4) + ((x[qh + l] & u2) != 0 ? 16 : 0)) - mm2;
                        ql += 32; iss += 2; u1 <<= 2; u2 <<= 2;
                    }
                }
                break;
            case 14: // Q6_K: ql[128], qh[64], int8 scales[16], half d
                for (int b = 0; b < Colonne / 256; b++)
                {
                    int o = o0 + b * 210; int ql = o, qh = o + 128, sc = o + 192; float d = H(x, o + 208);
                    int yi = b * 256;
                    for (int n = 0; n < 256; n += 128)
                    {
                        for (int l = 0; l < 32; l++)
                        {
                            int iss = l / 16;
                            int q1 = ((x[ql + l] & 0xF) | (((x[qh + l] >> 0) & 3) << 4)) - 32;
                            int q2 = ((x[ql + l + 32] & 0xF) | (((x[qh + l] >> 2) & 3) << 4)) - 32;
                            int q3 = ((x[ql + l] >> 4) | (((x[qh + l] >> 4) & 3) << 4)) - 32;
                            int q4 = ((x[ql + l + 32] >> 4) | (((x[qh + l] >> 6) & 3) << 4)) - 32;
                            y[yi + l] = d * (sbyte)x[sc + iss] * q1;
                            y[yi + l + 32] = d * (sbyte)x[sc + iss + 2] * q2;
                            y[yi + l + 64] = d * (sbyte)x[sc + iss + 4] * q3;
                            y[yi + l + 96] = d * (sbyte)x[sc + iss + 6] * q4;
                        }
                        yi += 128; ql += 64; qh += 32; sc += 8;
                    }
                }
                break;
        }
    }
}

sealed class Strato35
{
    public bool Lineare;
    public float[] AttnNorm = null!, PostNorm = null!;
    public Matrice Gate = null!, Up = null!, Down = null!;
    // attenzione con cancello
    public Matrice? Wqkv, Wq, Wk, Wv; public Matrice Wo = null!; public float[] QNorm = null!, KNorm = null!;
    public ushort[] KC = Array.Empty<ushort>(), VC = Array.Empty<ushort>(); public int Cap;   // cache K/V in FP16
    // Gated DeltaNet
    public Matrice LinQkv = null!, LinZ = null!, Beta = null!, Alpha = null!; public Matrice? LinQkvz, BetaAlpha;
    public float[] DtBias = null!, A = null!, Conv = null!, SsmNorm = null!; public Matrice SsmOut = null!;
    public float[] ConvStato = null!, Stato = null!;
}

/// Un file del modello (.gguf o .ggufz di GgufZip). I modelli grandi sono divisi: -00001-of-00002, -00002-of-00002...
sealed class FileModello
{
    public string Percorso = "";
    public bool Z;
    public SafeFileHandle? H;                                  // .gguf normale
    public FileStream? Fs; public BinaryReader? Br;            // .ggufz
    public List<(long off, byte[] d)> Raw = new();             // .ggufz: regioni grezze (intestazione, F32, ...)
    public Dictionary<long, long> BfPos = new();               // .ggufz: dove inizia ogni tensore BF16 compresso
    public long Ds;                                            // inizio dei dati dei tensori
    public Dictionary<string, object?> Meta = new();
    public List<TInfo> Tensori = new();
}
