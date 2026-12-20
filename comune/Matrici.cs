// Matrici.cs — i pesi di una matrice nei motori: classe base e formati semplici (BF16, F16, F32), più GpuMatrice
// (dove sta la copia nella VRAM). Una sola copia per tutti i motori: prima erano ripetute in 7 programmi.
// Le versioni unite sono le più complete: i campi in più (Gpu, Q, Bpr) restano vuoti nei motori che non li usano.
// MatriceQ (quantizzati) e MatriceZ (compressi .ggufz) restano nei motori: cambiano da un motore all'altro.

// =====================================================================================================
abstract class Matrice
{
    public int Righe, Colonne;
    public abstract void Riga(int r, float[] dst);
    MatCpu.Riga? leggi;
    public MatCpu.Riga L => leggi ??= (r, d) => Riga((int)r, d);   // per MatCpu
    public virtual int Costo => 1;   // costo di decodifica di un peso per MatCpu (BF16/F16/F32 1)
    public abstract long Byte { get; }
    public GpuMatrice? Gpu;   // copia nella VRAM (null = si calcola sulla CPU)
}

/// Pesi BF16 normali (non compressi): solo per confronto.
sealed class MatriceBF16 : Matrice
{
    public ushort[] D = Array.Empty<ushort>();
    public override long Byte => (long)D.Length * 2;
    public override void Riga(int r, float[] dst)
    {
        long b = (long)r * Colonne;
        MatCpu.DaBf16(D.AsSpan((int)b, Colonne), dst);
    }
}

/// Pesi F16 normali.
sealed class MatriceF16 : Matrice
{
    public ushort[] D = Array.Empty<ushort>();
    public override long Byte => (long)D.Length * 2;
    public override void Riga(int r, float[] dst)
    {
        long b = (long)r * Colonne;
        MatCpu.DaF16(D.AsSpan((int)b, Colonne), dst);
    }
}

/// Pesi F32 (di solito norme e vettori piccoli).
sealed class MatriceF32 : Matrice
{
    public float[] D = Array.Empty<float>();
    public override long Byte => D.LongLength * 4;
    public override void Riga(int r, float[] dst) => Array.Copy(D, (long)r * Colonne, dst, 0, Colonne);
}

/// Una matrice di pesi già copiata nella VRAM.
sealed class GpuMatrice
{
    public bool Z; public int Righe, Colonne;
    public ulong W;                                     // BF16: pesi grezzi
    public ulong Tab, Ex, Sm, Start, Split, After;      // compressa: tabella Huffman, esponenti, segno+mantissa, indice righe
    public bool V; public ulong T12, Ew, RowW;          // compressa formato "veloce" (warp per riga)
    public uint Q, Bpr;                                 // quantizzata o F16: tipo GGUF (1 F16, 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K)
                                                        // e byte per riga (i blocchi così come sono nel file, in W); 0 = BF16 o compressa
}
