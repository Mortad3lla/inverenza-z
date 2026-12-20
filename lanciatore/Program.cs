// inverenza-z — un solo eseguibile per tutti i programmi di inverenza-z.
//
//   inverenza-z chat    modello.gguf|.ggufz [opzioni]   sceglie da solo il motore (come GgufServer), poi la chat
//   inverenza-z server  modello [opzioni]                GgufServer (API OpenAI)
//   inverenza-z web     [opzioni]                        GgufWeb (pagina nel browser)
//   inverenza-z zip     comprimi|decomprimi|verifica ... GgufZip (anche tensori oltre 2 GB)
//   inverenza-z analisi modello.gguf                     GgufCompressione
//   inverenza-z <Programma> [opzioni]                    qualsiasi programma per nome (GgufChat35GPU, GgufZip, ...)
//
// I programmi NON sono copiati qui dentro e non cambiano: il lanciatore carica la loro .dll (cartelle <Nome>_linux,
// le stesse che usa GgufServer) in un contesto separato e chiama il loro Main con gli stessi argomenti.
// Così nella release per Windows basta UN .exe con .NET dentro (invece di 13 da 35 MB l'uno) più le .dll.
using System.Diagnostics;
using System.Reflection;
using System.Runtime;
using System.Runtime.Loader;
using System.Text;
using System.Text.Json.Nodes;

static class Lanciatore
{
    static readonly string[] Programmi = { "GgufChat", "GgufChatQ", "GgufChatGPU", "GgufChatQGPU", "GgufChat35", "GgufChat35GPU",
                                           "GgufChatQwen4", "GgufChatQwen4GPU", "GgufZip", "GgufCompressione",
                                           "GgufServer", "GgufWeb" };
    static readonly Dictionary<string, string> Comandi = new(StringComparer.OrdinalIgnoreCase)
    { ["server"] = "GgufServer", ["web"] = "GgufWeb", ["zip"] = "GgufZip", ["analisi"] = "GgufCompressione" };

    static int Main(string[] args)
    {
        Console.OutputEncoding = Encoding.UTF8;
        Versione.Controlla(args);
        if (args.Length == 0 || args[0] is "-h" or "--help" or "aiuto" or "help") { Uso(); return args.Length == 0 ? 1 : 0; }
        try
        {
            if (args[0] == "--sonda-gpu") return SondaGpu(args[1]);   // uso interno: chat → c'è la GPU? quanta VRAM libera?
            string cmd = args[0]; var resto = args.Skip(1).ToList();
            string prog;
            if (cmd.Equals("chat", StringComparison.OrdinalIgnoreCase)) prog = ScegliChat(resto);
            else if (Comandi.TryGetValue(cmd, out var p)) prog = p;
            else prog = Programmi.FirstOrDefault(x => x.Equals(cmd, StringComparison.OrdinalIgnoreCase))
                        ?? throw new Errore($"comando '{cmd}' sconosciuto. Scrivi  inverenza-z --help");
            return Esegui(prog, resto.ToArray());
        }
        catch (Errore e) { Console.Error.WriteLine("ERRORE: " + e.Message); return 1; }
    }

    sealed class Errore(string m) : Exception(m);

    static void Uso()
    {
        Console.WriteLine($"inverenza-z {Versione.Numero} — tutti i programmi in un solo eseguibile");
        Console.WriteLine();
        Console.WriteLine("  inverenza-z chat    modello.ggufz [--max 300] [--temp 0.7] [--ctx N] [--pensa] [--cpu] [--motore Nome]");
        Console.WriteLine("                      sceglie da solo il motore giusto (Qwen3, Qwen3.5-3.8, Qwen4; GPU se c'è e se il modello ci sta)");
        Console.WriteLine("  inverenza-z server  modello.ggufz --porta 8081 [--rete --chiave SEGRETO] [--maxripeti 3] ...");
        Console.WriteLine("  inverenza-z web     [--porta 8080]                 pagina nel browser per usare tutti i programmi");
        Console.WriteLine("  inverenza-z zip     comprimi   modello.gguf  [uscita.ggufz]");
        Console.WriteLine("                      decomprimi modello.ggufz [uscita.gguf]");
        Console.WriteLine("                      verifica   modello.ggufz originale.gguf");
        Console.WriteLine("  inverenza-z analisi modello.gguf                   quanto si comprime senza perdita");
        Console.WriteLine("  inverenza-z <Programma> ...                        un programma preciso: " + string.Join(", ", Programmi));
        Console.WriteLine("  inverenza-z --version");
        Console.WriteLine();
        Console.WriteLine("Le opzioni di ogni programma sono quelle di sempre: per vederle lancialo senza argomenti (es. inverenza-z GgufChat).");
    }

    // ========================================================================================== scelta del motore (chat)
    // Stesse regole di GgufServer (server/Motore.cs → Apri), così chat e server usano lo stesso motore.
    static string ScegliChat(List<string> a)
    {
        int im = a.IndexOf("--motore");
        if (im >= 0)
        {
            if (im + 1 >= a.Count) throw new Errore("dopo --motore serve il nome del motore");
            string scelto = Programmi.Take(8).FirstOrDefault(x => x.Equals(a[im + 1], StringComparison.OrdinalIgnoreCase))
                            ?? throw new Errore($"motore '{a[im + 1]}' sconosciuto. Possibili: {string.Join(", ", Programmi.Take(8))}");
            a.RemoveRange(im, 2);
            return scelto;
        }
        string? modello = a.FirstOrDefault(x => !x.StartsWith("--"));
        if (modello == null) throw new Errore("manca il modello:  inverenza-z chat modello.ggufz");
        if (!File.Exists(modello)) throw new Errore("File non trovato: " + Path.GetFullPath(modello));
        bool cpu = a.Contains("--cpu");
        var info = Gguf.Info(modello);
        Console.WriteLine($"Modello: {Path.GetFileName(modello)} · architettura {info.Arch} · {info.GB:N1} GB" +
                          (info.Parti > 1 ? $" in {info.Parti} parti" : "") + (info.Compresso ? " · compresso .ggufz" : "") + (info.Bf16 ? " · BF16" : ""));
        string nome;
        switch (info.Arch)
        {
            case "qwen3":
                nome = "GgufChatQ";
                if (!cpu && info.Parti == 1)
                {
                    string? ng = (info.Bf16 || info.Compresso) && Dll("GgufChatGPU") != null ? "GgufChatGPU" : Dll("GgufChatQGPU") != null ? "GgufChatQGPU" : null;
                    if (ng != null && VramLibera(ng) is long libera)
                    {
                        long serve = new FileInfo(modello).Length * 9 / 10;
                        if (libera >= serve) nome = ng;
                        else Console.WriteLine($"VRAM libera {libera / 1073741824.0:N1} GB: non basta per tenere tutto il modello sulla GPU → uso la CPU (GgufChatQ).");
                    }
                }
                break;
            case "qwen35":
                nome = !cpu && Dll("GgufChat35GPU") != null && VramLibera("GgufChat35GPU") != null ? "GgufChat35GPU" : "GgufChat35";
                break;
            case "qwen4exp":
                // GgufChatQwen4 legge solo i .gguf; GgufChatQwen4GPU legge anche le parti .ggufz e senza GPU va sulla CPU
                nome = info.ParteZ || !cpu ? "GgufChatQwen4GPU" : "GgufChatQwen4";
                if (nome == "GgufChatQwen4GPU" && !info.ParteZ && (Dll(nome) == null || (Dll("GgufChatQwen4") != null && VramLibera(nome) == null)))
                    nome = "GgufChatQwen4";
                break;
            default:
                throw new Errore($"architettura '{info.Arch}' non supportata: vanno qwen3 (Qwen3), qwen35 (Qwen3.5/3.6/3.8), qwen4exp (Qwen4-35B-A3B)");
        }
        if (!nome.EndsWith("GPU")) a.Remove("--cpu");   // i motori solo CPU non conoscono --cpu
        Console.WriteLine($"Motore: {nome}");
        return nome;
    }

    // la GPU si prova in un processo a parte: così il motore vero parte con la scheda libera (niente contesto GPU in più)
    static long? VramLibera(string motore)
    {
        try
        {
            var psi = Riavvio(new[] { "--sonda-gpu", motore });
            psi.RedirectStandardOutput = true; psi.RedirectStandardError = true;
            using var p = Process.Start(psi)!;
            var err = p.StandardError.ReadToEndAsync();
            string o = p.StandardOutput.ReadToEnd();
            if (!p.WaitForExit(120_000)) { p.Kill(true); return null; }
            var riga = o.Split('\n').Select(r => r.Trim()).LastOrDefault(r => r.StartsWith("LIBERA "));
            if (riga != null) return long.Parse(riga[7..]);
            var motivo = o.Split('\n').Select(r => r.Trim()).LastOrDefault(r => r.StartsWith("NESSUNA "));
            Console.WriteLine("GPU non disponibile" + (motivo != null ? " (" + motivo[8..] + ")" : "") + " → uso la CPU.");
        }
        catch (Exception ex) { Console.WriteLine("GPU non disponibile (" + ex.Message + ") → uso la CPU."); }
        return null;
    }

    static int SondaGpu(string motore)
    {
        string dll = Dll(motore) ?? throw new Errore(motore + " non trovato");
        var a = new AssemblyLoadContext(motore).LoadFromAssemblyPath(dll);
        // la classe FabbricaMotore del motore (comune/contratto/IMotore.cs)
        var t = a.GetTypes().FirstOrDefault(t => typeof(InverenzaZ.IFabbricaMotore).IsAssignableFrom(t) && !t.IsAbstract);
        if (t == null) { Console.WriteLine("NESSUNA " + motore + ".dll è di una versione vecchia: ricompila tutto"); return 0; }
        var f = (InverenzaZ.IFabbricaMotore)Activator.CreateInstance(t)!;
        var muto = Console.Out; Console.SetOut(TextWriter.Null);
        long? libera; string? motivo;
        try { libera = f.ApriGpu(out motivo); } finally { Console.SetOut(muto); }
        Console.WriteLine(libera is long l ? "LIBERA " + l : "NESSUNA " + (motivo ?? "").Split('\n')[0]);
        return 0;
    }

    // ========================================================================================== esecuzione di un programma
    static int Esegui(string prog, string[] args)
    {
        string dll = Dll(prog) ?? throw new Errore($"{prog} non trovato: serve la cartella {prog}_linux con {prog}.dll vicino a inverenza-z");

        // il GC si sceglie solo all'avvio: se il programma ne vuole un altro (i motori GPU e GgufWeb), il lanciatore si riavvia
        // una volta con quello giusto (pochi decimi di secondo); il figlio eredita la console, quindi per chi usa non cambia niente
        var (server, concorrente) = GcVoluto(dll);
        bool ora = GCSettings.IsServerGC, oraConc = GCSettings.LatencyMode != GCLatencyMode.Batch;
        if ((server != ora || concorrente != oraConc) && Environment.GetEnvironmentVariable("INVERENZA_Z_FIGLIO") == null)
        {
            var psi = Riavvio(new[] { prog }.Concat(args));
            psi.Environment["DOTNET_gcServer"] = server ? "1" : "0";
            psi.Environment["DOTNET_gcConcurrent"] = concorrente ? "1" : "0";
            psi.Environment["INVERENZA_Z_FIGLIO"] = "1";
            psi.Environment["INVERENZA_Z_PADRE"] = Environment.ProcessId.ToString();   // se questo processo viene chiuso a forza, il figlio se ne accorge
            Console.CancelKeyPress += (_, e) => e.Cancel = true;   // Ctrl+C lo riceve il figlio (stessa console): qui si aspetta e basta
            using var p = Process.Start(psi)!;
            p.WaitForExit();
            return p.ExitCode;
        }

        // figlio del riavvio: se il processo padre sparisce (chiuso a forza, non con Ctrl+C o chiudendo la finestra) ci si chiude anche qui
        if (int.TryParse(Environment.GetEnvironmentVariable("INVERENZA_Z_PADRE"), out int padre))
            new Thread(() => { while (true) { Thread.Sleep(1000); if (!Vivo(padre)) Process.GetCurrentProcess().Kill(); } }) { IsBackground = true, Name = "padre" }.Start();
        // le scelte del GC valgono solo per questo processo: i programmi lanciati da qui (GgufWeb) decidono da soli
        foreach (var v in new[] { "INVERENZA_Z_FIGLIO", "INVERENZA_Z_PADRE", "DOTNET_gcServer", "DOTNET_gcConcurrent" }) Environment.SetEnvironmentVariable(v, null);

        // GgufWeb lancia gli altri programmi: gli si dice di passare da qui (nella release non ci sono i 13 .exe)
        Environment.SetEnvironmentVariable("INVERENZA_Z_EXE", Environment.ProcessPath);
        Environment.SetEnvironmentVariable("INVERENZA_Z_DLL", SottoDotnet ? typeof(Lanciatore).Assembly.Location : null);
        Environment.SetEnvironmentVariable("INVERENZA_Z_RADICE", Radice());

        var asm = new AssemblyLoadContext(prog).LoadFromAssemblyPath(dll);
        var main = asm.EntryPoint ?? throw new Errore(prog + ".dll non ha un Main");
        object? r;
        try { r = main.Invoke(null, main.GetParameters().Length == 0 ? null : new object[] { args }); }
        catch (TargetInvocationException tie) when (tie.InnerException != null)
        {
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(tie.InnerException).Throw();
            throw;
        }
        return r is int c ? c : 0;
    }

    static (bool server, bool concorrente) GcVoluto(string dll)
    {
        bool server = false, conc = true;   // valori di .NET se il programma non dice niente
        try
        {
            string rc = Path.ChangeExtension(dll, ".runtimeconfig.json");
            if (File.Exists(rc) && JsonNode.Parse(File.ReadAllText(rc))?["runtimeOptions"]?["configProperties"] is JsonObject cp)
            {
                if (cp["System.GC.Server"] is JsonValue s) server = s.GetValue<bool>();
                if (cp["System.GC.Concurrent"] is JsonValue c) conc = c.GetValue<bool>();
            }
        }
        catch { }
        return (server, conc);
    }

    static bool Vivo(int pid)
    {
        try { using var p = Process.GetProcessById(pid); try { return !p.HasExited; } catch { return true; } }
        catch { return false; }   // non esiste più
    }

    static bool SottoDotnet => Path.GetFileNameWithoutExtension(Environment.ProcessPath ?? "").Equals("dotnet", StringComparison.OrdinalIgnoreCase);

    // per rilanciare sé stesso: l'.exe unico, oppure "dotnet inverenza-z.dll" su Linux/Mac
    static ProcessStartInfo Riavvio(IEnumerable<string> args)
    {
        var psi = new ProcessStartInfo(Environment.ProcessPath!) { UseShellExecute = false };
        if (SottoDotnet) psi.ArgumentList.Add(typeof(Lanciatore).Assembly.Location);
        foreach (var x in args) psi.ArgumentList.Add(x);
        return psi;
    }

    // ========================================================================================== dove sono i programmi
    // come GgufServer: cartelle <Nome>_linux con <Nome>.dll, cercando fino a 5 cartelle sopra il lanciatore e 3 sotto
    static readonly Dictionary<string, string?> trovati = new();
    static string? Dll(string nome)
    {
        if (trovati.TryGetValue(nome, out var f)) return f;
        var d = new DirectoryInfo(AppContext.BaseDirectory);
        for (int su = 0; su < 5 && d != null; su++, d = d.Parent)
            foreach (var c in Cartelle(d.FullName, 3))
                if (Path.GetFileName(c) == nome + "_linux" && File.Exists(Path.Combine(c, nome + ".dll"))) return trovati[nome] = Path.Combine(c, nome + ".dll");
        return trovati[nome] = null;
    }

    // la radice di inverenza-z (dove GgufWeb cerca programmi e modelli): la cartella sopra quella di GgufWeb_linux
    static string Radice()
    {
        string? web = Dll("GgufWeb");
        if (web != null) return Path.GetFullPath(Path.Combine(Path.GetDirectoryName(web)!, "..", ".."));
        return AppContext.BaseDirectory;
    }

    static IEnumerable<string> Cartelle(string dir, int prof)
    {
        yield return dir;
        if (prof == 0) yield break;
        string[] sub;
        try { sub = Directory.GetDirectories(dir); } catch { yield break; }
        foreach (var s in sub)
        {
            string n = Path.GetFileName(s);
            if (n is "bin" or "obj" or "modelli" || n.StartsWith('.')) continue;
            foreach (var x in Cartelle(s, prof - 1)) yield return x;
        }
    }
}
