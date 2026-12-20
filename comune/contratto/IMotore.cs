// IMotore.cs — il "contratto" tra i motori GgufChat* e chi li usa da programma (GgufServer, inverenza-z).
// È l'unico file di inverenza-z compilato come libreria a parte (InverenzaZ.Contratto.dll): le interfacce devono essere
// LO STESSO tipo per il server e per la .dll del motore caricata a parte, quindi non possono essere copiate in ogni programma.
// Ogni motore ha una classe FabbricaMotore (file PerServer.cs) e il suo modello implementa IMotore.
namespace InverenzaZ;

/// Un motore caricato: quello che serve per generare testo.
public interface IMotore
{
    /// Contesto in token deciso dal motore (0 = quello chiesto).
    int Ctx { get; }
    /// Token del prompt da elaborare in una passata.
    int Blocco { get; }
    /// Token che chiudono la risposta.
    IReadOnlySet<int> Fine { get; }
    List<int> Codifica(string testo);
    /// Testo di un token (i caratteri UTF-8 spezzati su più token escono quando sono completi).
    string Decodifica(int id);
    /// Azzera la decodifica UTF-8 in corso (nuova risposta).
    void AzzeraTokenizer();
    /// Elabora i token a partire dalla posizione pos; torna i logit dopo l'ultimo.
    float[] Avanti(int[] token, int pos);
    /// Stato che non si può riavvolgere (DeltaNet di Qwen3.5/Qwen4): vuoto per Qwen3.
    IReadOnlyList<float[]> StatoRicorrente { get; }
}

/// Punto d'ingresso di un motore: chi lo usa cerca nella .dll la classe che implementa questa interfaccia.
public interface IFabbricaMotore
{
    /// Prova ad aprire la GPU: torna la memoria libera in byte, oppure null con il motivo. Solo per i motori GPU.
    long? ApriGpu(out string? motivo);
    /// Carica il modello (sulla GPU se ApriGpu è riuscito prima, altrimenti sulla CPU).
    IMotore Carica(string file, int ctx, List<string> extra, double vramMaxGB);
}
