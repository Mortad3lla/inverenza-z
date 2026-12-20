// Strato.cs — uno strato di Qwen3 (attenzione + FFN): una sola copia per i 4 motori GgufChat, GgufChatQ, GgufChatGPU, GgufChatQGPU.

sealed class Strato
{
    public float[] AttnNorm = null!, QNorm = null!, KNorm = null!, FfnNorm = null!;
    public Matrice Wq = null!, Wk = null!, Wv = null!, Wo = null!, Gate = null!, Up = null!, Down = null!;
}
