// PerServer.cs — GgufChatQwen4GPU visto da fuori (GgufServer, inverenza-z chat): implementa le interfacce di comune/contratto/IMotore.cs.
// Il programma da solo non lo usa: qui ci sono solo dei rimandi a quello che c'è già.
using InverenzaZ;

unsafe sealed partial class Modello4 : IMotore
{
    int IMotore.Ctx => Ctx;
    int IMotore.Blocco => Blocco;
    IReadOnlySet<int> IMotore.Fine => Fine;
    List<int> IMotore.Codifica(string testo) => Tok.Codifica(testo);
    string IMotore.Decodifica(int id) => Tok.Decodifica(id);
    void IMotore.AzzeraTokenizer() => Tok.Reset();
    IReadOnlyList<float[]> IMotore.StatoRicorrente => new List<float[]>(S.SelectMany(st => new[] { st.ConvStato, st.Stato, st.PleStorico }).Where(a => a != null).Select(a => a!));
}

sealed class FabbricaMotore : IFabbricaMotore
{
    Gpu? gpu;
    public long? ApriGpu(out string? motivo)
    {
        try { gpu = new Gpu(); motivo = null; return gpu.Libera; }
        catch (Exception ex) { while (ex.InnerException != null) ex = ex.InnerException; motivo = ex.Message; return null; }
    }
    public IMotore Carica(string file, int ctx, List<string> extra, double vramMaxGB) => Modello4.Carica(file, ctx, extra, gpu, vramMaxGB, false);
}
