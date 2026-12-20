// Ripetizioni — blocco delle chiamate agli strumenti ripetute (opzione --maxripeti N, spenta di base).
//
// Alcuni modelli piccoli si "incastrano": rifanno la stessa identica chiamata a uno strumento a ogni giro (per esempio
// uno script che non stampa niente, il programma risponde "(no output)" e il modello riprova all'infinito).
// Il server guarda la conversazione che riceve: se la nuova chiamata è uguale (stesso strumento, stessi argomenti)
// a quelle delle ultime N-1 risposte dell'assistente, di fila e senza nuovi messaggi dell'utente in mezzo, non la passa
// al programma che chiama e risponde invece con un testo: il programma (pi, Open WebUI...) si ferma e l'utente decide.
// Non serve memoria nel server: tutto si ricava dai "messages" della richiesta.
using System.Text.Json.Nodes;

static class Ripetizioni
{
    /// Quante volte di fila, subito prima, l'assistente ha già fatto esattamente le chiamate "nuove".
    public static int Precedenti(JsonArray messaggi, JsonArray nuove)
    {
        string firma = Firma(nuove);
        int n = 0;
        for (int i = messaggi.Count - 1; i >= 0; i--)
        {
            var m = messaggi[i] as JsonObject;
            string ruolo = m?["role"]?.ToString() ?? "";
            if (ruolo is "tool" or "function") continue;                       // i risultati degli strumenti non interrompono la serie
            if (ruolo != "assistant") break;                                   // un messaggio dell'utente (o di sistema) la interrompe
            if (m!["tool_calls"] is not JsonArray tc || tc.Count == 0) break;  // una risposta normale la interrompe
            if (Firma(tc) != firma) break;
            n++;
        }
        return n;
    }

    /// true se, con il limite maxRipeti (0 = spento), le chiamate nuove vanno bloccate.
    public static bool DaBloccare(JsonArray? messaggi, JsonArray nuove, int maxRipeti) =>
        maxRipeti > 0 && messaggi != null && Precedenti(messaggi, nuove) + 1 >= maxRipeti;

    /// Testo mandato al posto delle chiamate bloccate.
    public static string Avviso(JsonArray nuove, int maxRipeti)
    {
        string nomi = string.Join(", ", nuove.Select(c => c?["function"]?["name"]?.ToString() ?? "?").Distinct());
        return $"Mi fermo: stavo per ripetere per la {maxRipeti}ª volta di fila la stessa chiamata ({nomi}) con gli stessi argomenti, " +
               "e il risultato non cambierebbe. Controlla il risultato precedente o dimmi come continuare.";
    }

    // firma di un gruppo di chiamate: nome + argomenti normalizzati (lo stesso JSON scritto in modo diverso è uguale)
    static string Firma(JsonArray calls) =>
        string.Join("\n", calls.Select(c => (c?["function"]?["name"]?.ToString() ?? "") + "\u0001" + Argomenti(c?["function"]?["arguments"])));

    static string Argomenti(JsonNode? a)
    {
        if (a == null) return "";
        if (a is JsonValue v && v.TryGetValue<string>(out var s))
        {
            try { return Normale(JsonNode.Parse(s)); } catch { return s.Trim(); }
        }
        return Normale(a);
    }

    static string Normale(JsonNode? n) => n switch
    {
        null => "null",
        JsonObject o => "{" + string.Join(",", o.OrderBy(p => p.Key, StringComparer.Ordinal).Select(p => System.Text.Json.JsonSerializer.Serialize(p.Key) + ":" + Normale(p.Value))) + "}",
        JsonArray arr => "[" + string.Join(",", arr.Select(Normale)) + "]",
        _ => n.ToJsonString(),
    };
}
