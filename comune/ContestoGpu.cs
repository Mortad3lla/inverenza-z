// ContestoGpu.cs — regola comune ai 4 motori GPU (GgufChatGPU, GgufChatQGPU, GgufChat35GPU, GgufChatQwen4GPU) per il contesto
// automatico. Una sola copia, collegata dai quattro progetti.
static class ContestoGpu
{
    /// Senza --ctx, se la memoria della conversazione non sta tutta nella VRAM, si prende il contesto più lungo che ci sta:
    /// tutto resta sulla GPU, molto più veloce. Solo se ci stanno meno di questi token si passa alla RAM (o al modo misto).
    /// Con --ctx si fa sempre quello chiesto. Prima era 4096: con l'8B compresso sulla 3060 (3.328 token in VRAM) si finiva
    /// sulla strada lenta (0,09 s/token invece di 0,04).
    public const int Minimo = 1024;
}
