// MatriceQ.cs — matrice di pesi quantizzati di GgufChatQ e GgufChatQGPU (Q8_0, Q4_K, Q5_K, Q6_K).
// GgufChat35 e GgufChat35GPU hanno la loro versione (con Q4_0) in comune/Qwen35.cs: unirle vuol dire far arrivare
// Q4_0 alla GPU di GgufChatQGPU, che non ha il kernel per quel formato (prima va provato sulla scheda vera).
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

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
        [8] = ("Q8_0", 32, 34), [12] = ("Q4_K", 256, 144), [13] = ("Q5_K", 256, 176), [14] = ("Q6_K", 256, 210),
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
