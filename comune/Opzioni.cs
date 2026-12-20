// Opzioni.cs — lettura delle opzioni da riga di comando, uguale per gli 8 motori, GgufServer e GgufWeb.
// Ogni programma tiene il suo elenco di opzioni (switch); qui c'è solo il modo di leggerle:
//   - manca il valore (--max alla fine) o il numero è sbagliato (--max dieci): messaggio chiaro e uscita con codice 1,
//     invece di un'eccezione con lo stack;
//   - i decimali vanno sia con il punto sia con la virgola (--temp 0,7 = 0.7; prima nei motori diventava 7);
//   - un'opzione che il programma non conosce si segnala e si salta (prima finiva al posto del nome del modello).
using System.Diagnostics.CodeAnalysis;
using System.Globalization;

sealed class Opzioni
{
    readonly string[] a; readonly string prog; int i = -1;
    public Opzioni(string[] args, string programma) { a = args; prog = programma; }

    /// L'argomento corrente (dopo Prossima).
    public string Nome { get; private set; } = "";
    public bool Prossima() { if (++i >= a.Length) return false; Nome = a[i]; return true; }

    /// Il valore dopo l'opzione corrente.
    public string Testo() { if (i + 1 >= a.Length) Errore($"dopo {Nome} serve un valore"); return a[++i]; }

    public int Intero()
    {
        string v = Testo();
        if (!int.TryParse(v, NumberStyles.Integer, CultureInfo.InvariantCulture, out int n)) Errore($"dopo {Nome} serve un numero intero, non \"{v}\"");
        return n;
    }

    public float Decimale()
    {
        string v = Testo();
        if (!float.TryParse(v.Replace(',', '.'), NumberStyles.Float, CultureInfo.InvariantCulture, out float f)) Errore($"dopo {Nome} serve un numero, non \"{v}\"");
        return f;
    }

    public double DecimaleDoppio()
    {
        string v = Testo();
        if (!double.TryParse(v.Replace(',', '.'), NumberStyles.Float, CultureInfo.InvariantCulture, out double d)) Errore($"dopo {Nome} serve un numero, non \"{v}\"");
        return d;
    }

    /// Per il caso "default" dello switch: true se l'argomento è un nome di file (o altro valore libero),
    /// false (con un avviso) se è un'opzione --... che questo programma non conosce.
    public bool Posizionale()
    {
        if (!Nome.StartsWith("--")) return true;
        Console.WriteLine($"Opzione {Nome} sconosciuta per {prog}: la ignoro.");
        return false;
    }

    [DoesNotReturn]
    void Errore(string messaggio)
    {
        Console.WriteLine($"{prog}: {messaggio}.");
        Environment.Exit(1);
        throw new InvalidOperationException();   // non si arriva qui
    }
}
