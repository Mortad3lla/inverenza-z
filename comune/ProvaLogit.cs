// ProvaLogit — opzione di prova --logit / --logit1 (usata dai test automatici in test/).
// Calcola i logit dell'ultimo token di una sequenza di id e li stampa su una riga "LOGIT v1 v2 ...",
// per confrontarli con il riferimento calcolato da numpy (test/genera/*.py).
using System.Globalization;

static class ProvaLogit
{
    public static string? Ids;               // --logit 1,2,3 (a blocchi) oppure --logit1 1,2,3 (un token alla volta)
    public static bool UnoAllaVolta;

    public static int Esegui(Func<int[], int, float[]> avanti, int blocco)
    {
        var ids = Ids!.Split(',').Select(int.Parse).ToArray();
        float[] lg = Array.Empty<float>();
        int passo = UnoAllaVolta ? 1 : Math.Max(1, blocco);
        for (int i = 0; i < ids.Length; i += passo) lg = avanti(ids.Skip(i).Take(passo).ToArray(), i);
        Console.WriteLine("LOGIT " + string.Join(" ", lg.Select(v => v.ToString("R", CultureInfo.InvariantCulture))));
        return 0;
    }
}
