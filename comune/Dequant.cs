// Dequant.cs — pesi quantizzati (Q8_0, Q4_K, ...) riportati in float per Qwen4: GgufChatQwen4 e GgufChatQwen4GPU.
// Prima c'era una copia identica in ognuno dei due motori.
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

/// Decodifica di una riga nei formati di llama.cpp.
static unsafe class Dequant
{
    static readonly Dictionary<uint, (string nome, int qk, int sz)> Tipi = new()
    {
        [0] = ("F32", 1, 4), [1] = ("F16", 1, 2), [30] = ("BF16", 1, 2),
        [2] = ("Q4_0", 32, 18), [3] = ("Q4_1", 32, 20), [6] = ("Q5_0", 32, 22), [7] = ("Q5_1", 32, 24), [8] = ("Q8_0", 32, 34),
        [20] = ("IQ4_NL", 32, 18), [12] = ("Q4_K", 256, 144), [13] = ("Q5_K", 256, 176), [14] = ("Q6_K", 256, 210),
    };
    static readonly sbyte[] KvIq4 = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

    public static string Nome(uint t) => Tipi.TryGetValue(t, out var x) ? x.nome : "tipo " + t;

    public static long ByteRiga(uint tipo, int cols, string nome)
    {
        if (!Tipi.TryGetValue(tipo, out var x))
            throw new Exception($"tensore {nome}: formato {tipo} non supportato (supportati: {string.Join(", ", Tipi.Values.Select(v => v.nome))}). Usa la versione Q8_0 o BF16.");
        if (cols % x.qk != 0) throw new Exception($"tensore {nome}: {cols} colonne non multiple di {x.qk}");
        return (long)cols / x.qk * x.sz;
    }

    static float H(byte* p) => (float)BitConverter.UInt16BitsToHalf(*(ushort*)p);

    static void ScaleMin(byte* q, int j, out int d, out int m)
    {
        if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
        else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
    }

    public static void Riga(uint tipo, byte* x, Span<float> y, int n)
    {
        switch (tipo)
        {
            case 0: new ReadOnlySpan<float>(x, n).CopyTo(y); break;
            case 1: MatCpu.DaF16(new ReadOnlySpan<ushort>(x, n), y); break;
            case 30: MatCpu.DaBf16(new ReadOnlySpan<ushort>(x, n), y); break;
            case 2:
                for (int b = 0; b < n / 32; b++, x += 18)
                {
                    float d = H(x);
                    for (int l = 0; l < 16; l++) { y[b * 32 + l] = d * ((x[2 + l] & 0xF) - 8); y[b * 32 + l + 16] = d * ((x[2 + l] >> 4) - 8); }
                }
                break;
            case 3:
                for (int b = 0; b < n / 32; b++, x += 20)
                {
                    float d = H(x), m = H(x + 2);
                    for (int l = 0; l < 16; l++) { y[b * 32 + l] = d * (x[4 + l] & 0xF) + m; y[b * 32 + l + 16] = d * (x[4 + l] >> 4) + m; }
                }
                break;
            case 6:
            case 7:
                {
                    bool uno = tipo == 7; int sz = uno ? 24 : 22;
                    for (int b = 0; b < n / 32; b++, x += sz)
                    {
                        float d = H(x), m = uno ? H(x + 2) : 0f; byte* q = x + (uno ? 4 : 2);
                        uint qh = *(uint*)q; byte* qs = q + 4;
                        for (int j = 0; j < 16; j++)
                        {
                            int h0 = (int)(((qh >> j) << 4) & 0x10), h1 = (int)((qh >> (j + 12)) & 0x10);
                            int x0 = (qs[j] & 0xF) | h0, x1 = (qs[j] >> 4) | h1;
                            if (uno) { y[b * 32 + j] = x0 * d + m; y[b * 32 + j + 16] = x1 * d + m; }
                            else { y[b * 32 + j] = (x0 - 16) * d; y[b * 32 + j + 16] = (x1 - 16) * d; }
                        }
                    }
                }
                break;
            case 8:
                for (int b = 0; b < n / 32; b++, x += 34)
                {
                    float d = H(x);
                    for (int l = 0; l < 32; l++) y[b * 32 + l] = d * (sbyte)x[2 + l];
                }
                break;
            case 20:
                for (int b = 0; b < n / 32; b++, x += 18)
                {
                    float d = H(x);
                    for (int l = 0; l < 16; l++) { y[b * 32 + l] = d * KvIq4[x[2 + l] & 0xF]; y[b * 32 + l + 16] = d * KvIq4[x[2 + l] >> 4]; }
                }
                break;
            case 12:
                for (int b = 0; b < n / 256; b++, x += 144)
                {
                    float d = H(x), dmin = H(x + 2); byte* q = x + 16; int yi = b * 256, iss = 0;
                    for (int j = 0; j < 256; j += 64)
                    {
                        ScaleMin(x + 4, iss, out int s1, out int m1); ScaleMin(x + 4, iss + 1, out int s2, out int m2);
                        float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
                        for (int l = 0; l < 32; l++) y[yi++] = d1 * (q[l] & 0xF) - mm1;
                        for (int l = 0; l < 32; l++) y[yi++] = d2 * (q[l] >> 4) - mm2;
                        q += 32; iss += 2;
                    }
                }
                break;
            case 13:
                for (int b = 0; b < n / 256; b++, x += 176)
                {
                    float d = H(x), dmin = H(x + 2); byte* qh = x + 16; byte* ql = x + 48; int yi = b * 256, iss = 0, u1 = 1, u2 = 2;
                    for (int j = 0; j < 256; j += 64)
                    {
                        ScaleMin(x + 4, iss, out int s1, out int m1); ScaleMin(x + 4, iss + 1, out int s2, out int m2);
                        float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
                        for (int l = 0; l < 32; l++) y[yi++] = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) != 0 ? 16 : 0)) - mm1;
                        for (int l = 0; l < 32; l++) y[yi++] = d2 * ((ql[l] >> 4) + ((qh[l] & u2) != 0 ? 16 : 0)) - mm2;
                        ql += 32; iss += 2; u1 <<= 2; u2 <<= 2;
                    }
                }
                break;
            case 14:
                for (int b = 0; b < n / 256; b++, x += 210)
                {
                    byte* ql = x; byte* qh = x + 128; sbyte* sc = (sbyte*)(x + 192); float d = H(x + 208); int yi = b * 256;
                    for (int nn = 0; nn < 256; nn += 128)
                    {
                        for (int l = 0; l < 32; l++)
                        {
                            int iss = l / 16;
                            int q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) - 32;
                            int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                            int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                            int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                            y[yi + l] = d * sc[iss] * q1; y[yi + l + 32] = d * sc[iss + 2] * q2;
                            y[yi + l + 64] = d * sc[iss + 4] * q3; y[yi + l + 96] = d * sc[iss + 6] * q4;
                        }
                        yi += 128; ql += 64; qh += 32; sc += 8;
                    }
                }
                break;
            default: throw new Exception("formato " + tipo + " non supportato");
        }
    }
}
