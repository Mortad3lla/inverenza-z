// Versione — opzione --version comune a tutti i programmi. Il numero sta in un solo posto: Directory.Build.props.
using System.Reflection;

static class Versione
{
    public static string Numero =>
        typeof(Versione).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion.Split('+')[0] ?? "?";

    /// Se l'unico argomento è --version (o -v), stampa nome e versione ed esce.
    public static void Controlla(string[] args)
    {
        if (args.Length == 1 && args[0] is "--version" or "-v")
        {
            Console.WriteLine($"{typeof(Versione).Assembly.GetName().Name} {Numero} (inverenza-z)");
            Environment.Exit(0);
        }
    }
}
