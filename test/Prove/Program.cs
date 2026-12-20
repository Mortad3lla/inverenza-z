// Prove — test automatici di inverenza-z, senza librerie esterne.
//
// Prima si compilano i programmi (build.bat / build.sh: cartelle <Nome>_linux), poi:
//     dotnet run --project test/Prove                  (dalla cartella principale)
//     dotnet run --project test/Prove -- --gpu         (prova anche i motori GPU sulla scheda vera, se c'è)
//
// Cosa controlla:
//   1. GgufZip: comprimi → verifica → decomprimi danno un file IDENTICO byte per byte, e il .ggufz è quello di sempre.
//   2. Tutti gli 8 motori: i logit su modelli finti (BF16, Q8_0, IQ4_NL, .ggufz, divisi in parti) confrontati con il
//      riferimento calcolato da numpy in modo indipendente (test/genera/*.py), a blocchi e un token alla volta.
//   3. Il .ggufz dà ESATTAMENTE gli stessi logit del .gguf da cui è stato compresso.
//   4. GgufServer risponde alle API OpenAI (anche presence_penalty), GgufWeb serve la pagina, GgufCompressione analizza un file.
//   5. GgufServer --maxripeti: riconosce le chiamate agli strumenti ripetute uguali di fila.
//   6. L'eseguibile unico inverenza-z: scelta automatica del motore, stessi logit, riavvio per il GC, zip, pagina web;
//      opzioni sbagliate o sconosciute (messaggio chiaro, codice 1).
//   7. Modelli veri (Qwen3-0.6B, Qwen3.5-0.8B) se sono in modelli/: compressione identica, " Paris" come parola
//      successiva, logit CPU identici bit per bit tra tutti i motori, stessa risposta a temperatura 0.
//      Con --senza-veri si saltano (i test tornano a durare pochi secondi).
using System.Diagnostics;
using System.Globalization;
using System.Net.Sockets;
using System.Text;

Console.OutputEncoding = Encoding.UTF8;
bool conGpu = args.Contains("--gpu");
string radice = TrovaRadice();
string dati = Path.Combine(radice, "test", "dati");
string tmp = Path.Combine(Path.GetTempPath(), "inverenza-z-prove-" + Environment.ProcessId);
Directory.CreateDirectory(tmp);
int ok = 0, falliti = 0; var errori = new List<string>();
var swTot = Stopwatch.StartNew();

void Esito(string nome, bool riuscito, string dettaglio = "")
{
    if (riuscito) ok++; else { falliti++; errori.Add(nome + (dettaglio == "" ? "" : ": " + dettaglio)); }
    Console.WriteLine($"  {(riuscito ? "OK     " : "FALLITO")} {nome}{(dettaglio == "" ? "" : "  (" + dettaglio + ")")}");
}

try
{
    // ---------------------------------------------------------------- 1. compressione senza perdita
    Console.WriteLine("1. Compressione .ggufz senza perdita");
    var daComprimere = new[] { "qwen3/finto3_bf16.gguf", "qwen35/finto35-00001-of-00002.gguf", "qwen35/finto35-00002-of-00002.gguf",
                               "qwen4_bf16/finto4-00001-of-00002.gguf", "qwen4_bf16/finto4-00002-of-00002.gguf" };
    // sha256 dei .ggufz fatti con GgufZip prima dell'unione con GgufZipGrande (19/12/2026): il formato non deve cambiare
    var ggufzAtteso = new Dictionary<string, string>
    {
        ["qwen3/finto3_bf16.gguf"] = "c1d21febf3ee7dbef5893b83a9a37ed7342f484300e678e3757fbe4e07918167",
        ["qwen35/finto35-00001-of-00002.gguf"] = "a312367f3c9273fed92bf8e1a300c394d2d1fcb794804905598c43a93b0f2f0e",
        ["qwen35/finto35-00002-of-00002.gguf"] = "322307694a088c9a121392a970d00fa6aabadc513aeb54fb7301a9b9f4e5ea30",
        ["qwen4_bf16/finto4-00001-of-00002.gguf"] = "39fafdf7a746406478a66df0dccfbb5e108312b1ab6ecf789fef0d0b9858bb64",
        ["qwen4_bf16/finto4-00002-of-00002.gguf"] = "dab94fcd4908687796c8c8ef1f84ac79cd471d00c9eeefab64dcccdab8a6473f",
    };
    const string zip = "GgufZip";
    foreach (var rel in daComprimere)
    {
        string orig = Path.Combine(dati, rel), z = Path.Combine(tmp, zip, rel + "z"), ric = Path.Combine(tmp, zip, rel + ".ric");
        Directory.CreateDirectory(Path.GetDirectoryName(z)!);
        var c = Esegui(zip, "comprimi", orig, z);
        var v = Esegui(zip, "verifica", z, orig);
        var d = Esegui(zip, "decomprimi", z, ric);
        bool uguale = d.codice == 0 && File.ReadAllBytes(ric).AsSpan().SequenceEqual(File.ReadAllBytes(orig));
        Esito($"{zip} {rel}", c.codice == 0 && v.codice == 0 && uguale,
              c.codice != 0 ? "comprimi: " + Coda(c.uscita) : v.codice != 0 ? "verifica: " + Coda(v.uscita) : uguale ? "" : "file ricostruito diverso");
        if (c.codice == 0)
        {
            string h = Sha256(z);
            Esito($"{zip} {rel} → stesso .ggufz di sempre", h == ggufzAtteso[rel], "sha256 " + h);
        }
    }

    // modelli compressi usati dai motori (le parti .ggufz accanto al file engram .gguf, come nei modelli veri)
    string z3 = Path.Combine(tmp, "GgufZip", "qwen3", "finto3_bf16.ggufz");
    string z35 = Path.Combine(tmp, "GgufZip", "qwen35", "finto35-00001-of-00002.ggufz");
    string z4dir = Path.Combine(tmp, "GgufZip", "qwen4_bf16");
    File.Copy(Path.Combine(dati, "qwen4_bf16", "finto4-engram.gguf"), Path.Combine(z4dir, "finto4-engram.gguf"), true);
    string z4 = Path.Combine(z4dir, "finto4-00001-of-00002.ggufz");

    // ---------------------------------------------------------------- 2./3. logit contro numpy
    Console.WriteLine("2. Logit dei motori contro il riferimento numpy (differenza relativa massima < 1e-4)");
    string q3b = Path.Combine(dati, "qwen3", "finto3_bf16.gguf"), q3q = Path.Combine(dati, "qwen3", "finto3_q8.gguf");
    string q35 = Path.Combine(dati, "qwen35", "finto35-00001-of-00002.gguf");
    string q4 = Path.Combine(dati, "qwen4", "finto4-00001-of-00002.gguf"), q4b = Path.Combine(dati, "qwen4_bf16", "finto4-00001-of-00002.gguf");
    string[] eng4 = { "--engram", Path.Combine(dati, "qwen4", "finto4-engram.gguf") }, eng4b = { "--engram", Path.Combine(dati, "qwen4_bf16", "finto4-engram.gguf") };
    string[] Con(string[] a, params string[] b) => a.Concat(b).ToArray();
    var rif3b = Rif("qwen3/rif_bf16.txt"); var rif3q = Rif("qwen3/rif_q8.txt");
    var rif35 = Rif("qwen35/rif.txt"); var rif4 = Rif("qwen4/rif.txt"); var rif4b = Rif("qwen4_bf16/rif.txt");
    string ids3 = Ids("qwen3"), ids35 = Ids("qwen35"), ids4 = Ids("qwen4");

    var prove = new List<(string prog, string modello, string ids, double[] rif, string[] extra, string nome)>
    {
        ("GgufChat", q3b, ids3, rif3b, new string[0], "BF16"), ("GgufChat", z3, ids3, rif3b, new string[0], ".ggufz"),
        ("GgufChatQ", q3b, ids3, rif3b, new string[0], "BF16"), ("GgufChatQ", q3q, ids3, rif3q, new string[0], "Q8_0"),
        ("GgufChatQ", z3, ids3, rif3b, new string[0], ".ggufz"),
        ("GgufChatGPU", q3b, ids3, rif3b, new[] { "--cpu" }, "BF16 --cpu"), ("GgufChatGPU", z3, ids3, rif3b, new[] { "--cpu" }, ".ggufz --cpu"),
        ("GgufChatQGPU", q3b, ids3, rif3b, new[] { "--cpu" }, "BF16 --cpu"), ("GgufChatQGPU", q3q, ids3, rif3q, new[] { "--cpu" }, "Q8_0 --cpu"),
        ("GgufChatQGPU", z3, ids3, rif3b, new[] { "--cpu" }, ".ggufz --cpu"),
        ("GgufChat35", q35, ids35, rif35, new string[0], "BF16 2 parti"), ("GgufChat35", z35, ids35, rif35, new string[0], ".ggufz 2 parti"),
        ("GgufChat35GPU", q35, ids35, rif35, new[] { "--cpu" }, "BF16 --cpu"), ("GgufChat35GPU", z35, ids35, rif35, new[] { "--cpu" }, ".ggufz --cpu"),
        ("GgufChat35GPU", q35, ids35, rif35, new[] { "--gpufinta" }, "BF16 --gpufinta"),
        ("GgufChatQwen4", q4, ids4, rif4, eng4, "Q8_0/IQ4_NL + engram"), ("GgufChatQwen4", q4b, ids4, rif4b, eng4b, "BF16 + engram"),
        ("GgufChatQwen4GPU", q4, ids4, rif4, Con(eng4, "--cpu"), "Q8_0/IQ4_NL --cpu"),
        ("GgufChatQwen4GPU", z4, ids4, rif4b, Con(eng4b, "--cpu"), ".ggufz --cpu"),
        ("GgufChatQwen4GPU", q4b, ids4, rif4b, Con(eng4b, "--gpufinta"), "BF16 --gpufinta"),
    };
    if (conGpu)
        foreach (var p in prove.Where(p => p.extra.Contains("--cpu")).ToList())
            prove.Add((p.prog, p.modello, p.ids, p.rif, p.extra.Where(x => x != "--cpu").ToArray(), p.nome.Replace("--cpu", "GPU")));

    var logitDi = new Dictionary<string, string>();
    foreach (var (prog, modello, ids, rif, extra, nome) in prove)
        foreach (var opz in new[] { "--logit", "--logit1" })
        {
            var r = Esegui(prog, new[] { modello, opz, ids, "--ctx", "256" }.Concat(extra).ToArray());
            var riga = r.uscita.Split('\n').FirstOrDefault(x => x.StartsWith("LOGIT "));
            string titolo = $"{prog} {nome} {opz}";
            if (r.codice != 0 || riga == null) { Esito(titolo, false, Coda(r.uscita)); continue; }
            var lg = riga.Substring(6).Trim().Split(' ').Select(x => double.Parse(x, CultureInfo.InvariantCulture)).ToArray();
            logitDi[$"{prog}|{string.Join(" ", extra.Where(x => x.StartsWith("--") && x != "--engram"))}|{opz}|{Path.GetFileName(modello)}"] = riga;
            if (lg.Length != rif.Length) { Esito(titolo, false, $"{lg.Length} logit invece di {rif.Length}"); continue; }
            double max = rif.Max(Math.Abs), diff = lg.Zip(rif, (a, b) => Math.Abs(a - b)).Max() / max;
            bool stesso = Array.IndexOf(lg, lg.Max()) == Array.IndexOf(rif, rif.Max());
            Esito(titolo, diff < 1e-4 && stesso, $"diff {diff:0.0e0}{(stesso ? "" : ", token diverso")}");
        }

    Console.WriteLine("3. Il .ggufz dà gli stessi identici logit del .gguf da cui viene");
    foreach (var (prog, extra) in new[] { ("GgufChat", ""), ("GgufChatQ", ""), ("GgufChatGPU", "--cpu"), ("GgufChatQGPU", "--cpu"), ("GgufChat35", ""), ("GgufChat35GPU", "--cpu") })
    {
        bool tre = prog.StartsWith("GgufChat3") ? false : true;
        string a = tre ? "finto3_bf16.gguf" : "finto35-00001-of-00002.gguf";
        logitDi.TryGetValue($"{prog}|{extra}|--logit|{a}", out var la);
        logitDi.TryGetValue($"{prog}|{extra}|--logit|{a}z", out var lb);
        Esito($"{prog} {extra} .gguf = .ggufz", la != null && la == lb, la == null || lb == null ? "manca un risultato" : la == lb ? "" : "logit diversi");
    }

    // ---------------------------------------------------------------- 4. server, pagina web, analisi
    Console.WriteLine("4. Server API, pagina web, analisi della compressione");
    var an = Esegui("GgufCompressione", q3b);
    Esito("GgufCompressione finto3_bf16.gguf", an.codice == 0, an.codice == 0 ? "" : Coda(an.uscita));
    ProvaServer(q3b);
    ProvaRipetizioni();
    ProvaWeb();

    // ---------------------------------------------------------------- 6. eseguibile unico
    Console.WriteLine("6. Eseguibile unico inverenza-z (lancia i programmi dalle loro .dll)");
    void Logit(string titolo, (int codice, string uscita) r, double[] rif)
    {
        var riga = r.uscita.Split('\n').FirstOrDefault(x => x.StartsWith("LOGIT "));
        if (r.codice != 0 || riga == null) { Esito(titolo, false, Coda(r.uscita)); return; }
        var lg = riga.Substring(6).Trim().Split(' ').Select(x => double.Parse(x, CultureInfo.InvariantCulture)).ToArray();
        if (lg.Length != rif.Length) { Esito(titolo, false, $"{lg.Length} logit invece di {rif.Length}"); return; }
        double diff = lg.Zip(rif, (x, y) => Math.Abs(x - y)).Max() / rif.Max(Math.Abs);
        bool stesso = Array.IndexOf(lg, lg.Max()) == Array.IndexOf(rif, rif.Max());
        string mot = r.uscita.Split('\n').FirstOrDefault(x => x.StartsWith("Motore: "))?.Trim() ?? "";
        Esito(titolo, diff < 1e-4 && stesso, $"diff {diff:0.0e0}{(stesso ? "" : ", token diverso")}{(mot != "" ? " · " + mot : "")}");
    }
    var ver = Esegui("inverenza-z", "--version");
    Esito("inverenza-z --version", ver.codice == 0 && ver.uscita.StartsWith("inverenza-z "), ver.uscita.Trim());
    // opzioni (comune/Opzioni.cs): numero sbagliato → messaggio chiaro e codice 1; opzione sconosciuta → si salta
    var sb = Esegui("GgufChat", q3b, "--max", "dieci");
    Esito("opzione con un numero sbagliato (--max dieci)", sb.codice == 1 && sb.uscita.Contains("--max serve un numero intero"), sb.uscita.Trim());
    var mv = Esegui("GgufServer", q3b, "--porta");
    Esito("opzione senza valore (GgufServer --porta)", mv.codice == 1 && mv.uscita.Contains("--porta serve un valore"), mv.uscita.Trim());
    Logit("opzione sconosciuta dopo il modello (si salta)", Esegui("GgufChat", q3b, "--logit", ids3, "--ctx", "256", "--sconosciuta"), rif3b);
    Logit("chat (scelta automatica) Qwen3 BF16", Esegui("inverenza-z", "chat", q3b, "--logit", ids3, "--ctx", "256"), rif3b);
    Logit("chat (scelta automatica) Qwen3 .ggufz", Esegui("inverenza-z", "chat", z3, "--logit", ids3, "--ctx", "256"), rif3b);
    Logit("chat (scelta automatica) Qwen3 Q8_0", Esegui("inverenza-z", "chat", q3q, "--logit", ids3, "--ctx", "256"), rif3q);
    Logit("chat --cpu Qwen3.5 .ggufz", Esegui("inverenza-z", "chat", z35, "--logit", ids35, "--ctx", "256", "--cpu"), rif35);
    Logit("chat (scelta automatica) Qwen4", Esegui("inverenza-z", new[] { "chat", q4, "--logit", ids4, "--ctx", "256" }.Concat(eng4).ToArray()), rif4);
    Logit("GgufChat35GPU --gpufinta (si riavvia con il GC del motore GPU)", Esegui("inverenza-z", "GgufChat35GPU", q35, "--logit", ids35, "--ctx", "256", "--gpufinta"), rif35);
    var zv = Esegui("inverenza-z", "zip", "verifica", z3, q3b);
    Esito("zip verifica .ggufz", zv.codice == 0 && zv.uscita.Contains("IDENTIC", StringComparison.OrdinalIgnoreCase), Coda(zv.uscita));
    var sc = Esegui("inverenza-z", "sconosciuto");
    Esito("comando sconosciuto → errore chiaro", sc.codice == 1 && sc.uscita.Contains("--help"));
    ProvaWebUnico(q3b);
    string exeUnico = Path.Combine(radice, "lanciatore", "inverenza-z_exe", "inverenza-z.exe");
    if (OperatingSystem.IsWindows() && File.Exists(exeUnico))
    {
        var psi = new ProcessStartInfo(exeUnico) { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, StandardOutputEncoding = Encoding.UTF8, WorkingDirectory = tmp };
        foreach (var x in new[] { "chat", q3b, "--logit", ids3, "--ctx", "256" }) psi.ArgumentList.Add(x);
        using var pe = Process.Start(psi)!; var ee = pe.StandardError.ReadToEndAsync(); string oe = pe.StandardOutput.ReadToEnd(); pe.WaitForExit();
        Logit("inverenza-z.exe (con .NET dentro) chat Qwen3 BF16", (pe.ExitCode, oe + ee.Result), rif3b);
    }

    // ---------------------------------------------------------------- 7. modelli veri
    if (args.Contains("--senza-veri")) Console.WriteLine("7. Modelli veri: saltati (--senza-veri)");
    else ProvaModelliVeri();
}
catch (Exception ex) { Esito("errore inatteso", false, ex.Message); }
finally { try { Directory.Delete(tmp, true); } catch { } }

Console.WriteLine();
Console.WriteLine($"Risultato: {ok} riusciti, {falliti} falliti  ({swTot.Elapsed.TotalSeconds:N0} s)");
foreach (var e in errori) Console.WriteLine("  - " + e);
return falliti == 0 ? 0 : 1;

// ==================================================================================================
// 7. Modelli veri (test/dati/veri/*.txt): se il file è in modelli/ (o nella cartella di INVERENZA_Z_MODELLI), controlla
//    - compressione: .ggufz identico all'originale (GgufZip);
//    - logit: la frase "The capital of Italy is Rome. The capital of France is" continua con " Paris" in tutti i motori;
//      sulla CPU tutti i motori e il .ggufz danno logit IDENTICI bit per bit al motore di riferimento (stessa macchina);
//      i 10 logit più alti coincidono con quelli salvati (entro 1e-4; la GPU, vera o finta, entro 1e-3);
//    - risposta: alla domanda salvata, con temperatura 0, tutti i motori rispondono con la stessa frase salvata.
//    Se il modello non c'è la prova si salta (non è un errore): i link per scaricarlo sono nel file di riferimento.
void ProvaModelliVeri()
{
    Console.WriteLine("7. Modelli veri (Qwen3-0.6B e Qwen3.5-0.8B di ggml-org, se sono in modelli/)");
    string cartella = Environment.GetEnvironmentVariable("INVERENZA_Z_MODELLI") is { Length: > 0 } e ? e : Path.Combine(radice, "modelli");
    var motori = new Dictionary<string, (string prog, string[] extra, bool gpu)[]>
    {
        ["qwen3"] = new[] { ("GgufChat", new string[0], false), ("GgufChatQ", new string[0], false),
                            ("GgufChatGPU", new[] { "--cpu" }, false), ("GgufChatQGPU", new[] { "--cpu" }, false) },
        ["qwen35"] = new[] { ("GgufChat35", new string[0], false), ("GgufChat35GPU", new[] { "--cpu" }, false),
                             ("GgufChat35GPU", new[] { "--gpufinta" }, true) },
    };
    foreach (var rifFile in Directory.GetFiles(Path.Combine(dati, "veri"), "*.txt").OrderBy(x => x))
    {
        var r = File.ReadAllLines(rifFile).Where(l => l.Length > 0 && l[0] != '#')
                    .ToDictionary(l => l.Split(' ', 2)[0], l => l.Split(' ', 2)[1].Trim());
        string modello = Path.Combine(cartella, r["file"]);
        if (!File.Exists(modello)) { Console.WriteLine($"  saltato {r["file"]}: non è in {cartella} (si scarica da {r["url"]})"); continue; }
        if (new FileInfo(modello).Length != long.Parse(r["dimensione"]) || Sha256(modello) != r["sha256"])
        { Console.WriteLine($"  saltato {r["file"]}: il file in {cartella} non è quello di riferimento (dimensione o sha256 diversi)"); continue; }

        // compressione
        string z = Path.Combine(tmp, "veri", Path.ChangeExtension(r["file"], ".ggufz"));
        Directory.CreateDirectory(Path.GetDirectoryName(z)!);
        foreach (var zip in new[] { "GgufZip" })   // il .ggufz serve poi ai motori
        {
            var c = Esegui(zip, "comprimi", modello, z);
            var v = Esegui(zip, "verifica", z, modello);
            Esito($"{zip} {r["file"]} → .ggufz identico", c.codice == 0 && v.codice == 0 && v.uscita.Contains("IDENTIC", StringComparison.OrdinalIgnoreCase),
                  c.codice != 0 ? "comprimi: " + Coda(c.uscita) : Coda(v.uscita));
        }

        // logit
        var top = r["top"].Split(' ').Select(x => x.Split(':')).Select(x => (id: int.Parse(x[0]), v: double.Parse(x[1], CultureInfo.InvariantCulture))).ToArray();
        int atteso = int.Parse(r["atteso"]);
        var lista = motori[r["arch"]].ToList();
        if (conGpu) lista.AddRange(lista.Where(m => m.extra.Contains("--cpu")).Select(m => (m.prog, new string[0], true)).ToList());
        var esatti = new Dictionary<string, string>();   // logit CPU di riferimento, per --logit e --logit1
        void ControllaLogit(string titolo, (int codice, string uscita) ris, bool gpu, string opz)
        {
            var riga = ris.uscita.Split('\n').FirstOrDefault(x => x.StartsWith("LOGIT "))?.TrimEnd('\r');
            if (ris.codice != 0 || riga == null) { Esito(titolo, false, Coda(ris.uscita)); return; }
            var lg = riga.Substring(6).Trim().Split(' ').Select(x => double.Parse(x, CultureInfo.InvariantCulture)).ToArray();
            int am = Array.IndexOf(lg, lg.Max());
            double diff = top.Max(t => Math.Abs(lg[t.id] - t.v)) / Math.Abs(top[0].v);
            bool esatto = true; string nota = $"diff {diff:0.0e0}";
            if (!gpu)
            {
                if (!esatti.TryGetValue(opz, out var primo)) esatti[opz] = riga;
                else { esatto = primo == riga; nota += esatto ? ", identici al riferimento" : ", NON identici al riferimento CPU"; }
            }
            Esito(titolo, am == atteso && diff < (gpu ? 1e-3 : 1e-4) && esatto, nota + (am == atteso ? "" : $", token {am} invece di {atteso}"));
        }
        foreach (var (prog, extra, gpu) in lista)
        {
            string nome = $"{prog}{(extra.Length > 0 ? " " + string.Join(" ", extra) : gpu ? " GPU" : "")}";
            foreach (var (file, opzioni) in new[] { (modello, new[] { "--logit", "--logit1" }), (z, new[] { "--logit" }) })
                foreach (var opz in opzioni)
                    ControllaLogit($"{nome} {Path.GetFileName(file)} {opz}", Esegui(prog, new[] { file, opz, r["ids"], "--ctx", "256" }.Concat(extra).ToArray()), gpu, opz);
        }
        ControllaLogit($"inverenza-z chat (scelta automatica) {Path.GetFileName(z)}",
                       Esegui("inverenza-z", "chat", z, "--logit", r["ids"], "--ctx", "256"), conGpu, "--logit");

        // risposta a temperatura 0
        void ControllaRisposta(string titolo, (int codice, string uscita) ris)
        {
            string risp = ris.uscita.Split('\n').FirstOrDefault(x => x.StartsWith("Qwen:"))?.Substring(5).Trim() ?? "";
            Esito(titolo, ris.codice == 0 && risp == r["risposta"], risp == r["risposta"] ? risp : $"\"{risp}\" invece di \"{r["risposta"]}\" {Coda(ris.uscita)}");
        }
        string[] dom = { "--prompt", r["prompt"], "--max", "24", "--temp", "0", "--ctx", "512" };
        foreach (var (prog, extra, gpu) in lista)
            ControllaRisposta($"{prog}{(extra.Length > 0 ? " " + string.Join(" ", extra) : gpu ? " GPU" : "")} risposta", Esegui(prog, new[] { modello }.Concat(dom).Concat(extra).ToArray()));
        ControllaRisposta("inverenza-z chat .ggufz risposta", Esegui("inverenza-z", new[] { "chat", z }.Concat(dom).ToArray()));
        try { File.Delete(z); } catch { }
    }
}

static string Sha256(string file)
{
    using var f = File.OpenRead(file);
    return Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(f)).ToLowerInvariant();
}

void ProvaServer(string modello)
{
    int porta = PortaLibera();
    var p = Avvia("GgufServer", modello, "--porta", porta.ToString(), "--ctx", "256", "--cpu");
    try
    {
        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(60) };
        string url = $"http://127.0.0.1:{porta}";
        bool pronto = Attendi(() => http.GetAsync(url + "/health").Result.IsSuccessStatusCode, 120);
        Esito("GgufServer /health", pronto, pronto ? "" : "non risponde");
        if (!pronto) return;
        var m = http.GetAsync(url + "/v1/models").Result;
        Esito("GgufServer /v1/models", m.IsSuccessStatusCode && m.Content.ReadAsStringAsync().Result.Contains("\"data\""));
        string corpo = "{\"messages\":[{\"role\":\"user\",\"content\":\"ciao\"}],\"temperature\":0,\"max_tokens\":4}";
        var r = http.PostAsync(url + "/v1/chat/completions", new StringContent(corpo, Encoding.UTF8, "application/json")).Result;
        string t = r.Content.ReadAsStringAsync().Result;
        Esito("GgufServer /v1/chat/completions", r.IsSuccessStatusCode && t.Contains("\"choices\"") && t.Contains("\"assistant\""), r.IsSuccessStatusCode ? "" : $"HTTP {(int)r.StatusCode}");
        // presence_penalty: 0 (o assente) = risposta di sempre; alta = risposta diversa (nessun token ripetuto)
        string Risposta(string extra)
        {
            string c = "{\"messages\":[{\"role\":\"user\",\"content\":\"ciao\"}],\"temperature\":0,\"max_tokens\":24" + extra + "}";
            var rr = http.PostAsync(url + "/v1/chat/completions", new StringContent(c, Encoding.UTF8, "application/json")).Result;
            return System.Text.Json.Nodes.JsonNode.Parse(rr.Content.ReadAsStringAsync().Result)?["choices"]?[0]?["message"]?["content"]?.ToString() ?? "?";
        }
        string base0 = Risposta(""), pres0 = Risposta(",\"presence_penalty\":0"), pres50 = Risposta(",\"presence_penalty\":50");
        Esito("GgufServer presence_penalty 0 = risposta di sempre", base0 == pres0 && base0 != "?");
        Esito("GgufServer presence_penalty 50 cambia la risposta", pres50 != base0 && pres50 != "?");
        var e = http.PostAsync(url + "/v1/chat/completions", new StringContent("{non json", Encoding.UTF8, "application/json")).Result;
        Esito("GgufServer richiesta sbagliata → 400", (int)e.StatusCode == 400, $"HTTP {(int)e.StatusCode}");
    }
    finally { Ferma(p); }
}

void ProvaRipetizioni()
{
    Console.WriteLine("5. Blocco delle chiamate ripetute (--maxripeti)");
    System.Text.Json.Nodes.JsonArray J(string t) => System.Text.Json.Nodes.JsonNode.Parse(t)!.AsArray();
    string Chiamata(string arg) => $"{{\"type\":\"function\",\"function\":{{\"name\":\"bash\",\"arguments\":{System.Text.Json.JsonSerializer.Serialize(arg)}}}}}";
    string Ass(string arg) => $"{{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{Chiamata(arg)}]}}";
    const string Tool = "{\"role\":\"tool\",\"content\":\"(no output)\"}";
    const string User = "{\"role\":\"user\",\"content\":\"scrivi il file\"}";
    var nuova = J($"[{Chiamata("{\"command\":\"python a.py\"}")}]");
    // stessi argomenti scritti in modo diverso (spazi, ordine delle chiavi) contano come uguali
    var due = J($"[{User},{Ass("{\"command\": \"python a.py\"}")},{Tool},{Ass("{\"command\":\"python a.py\"}")},{Tool}]");
    Esito("2 uguali prima → la 3ª si blocca con --maxripeti 3", Ripetizioni.DaBloccare(due, nuova, 3), $"precedenti {Ripetizioni.Precedenti(due, nuova)}");
    Esito("senza --maxripeti (0) non si blocca mai", !Ripetizioni.DaBloccare(due, nuova, 0));
    Esito("con --maxripeti 4 la 3ª passa", !Ripetizioni.DaBloccare(due, nuova, 4));
    var diversa = J($"[{User},{Ass("{\"command\":\"python b.py\"}")},{Tool},{Ass("{\"command\":\"python a.py\"}")},{Tool}]");
    Esito("argomenti diversi interrompono la serie", Ripetizioni.Precedenti(diversa, nuova) == 1 && !Ripetizioni.DaBloccare(diversa, nuova, 3));
    var conUtente = J($"[{Ass("{\"command\":\"python a.py\"}")},{Tool},{User},{Ass("{\"command\":\"python a.py\"}")},{Tool}]");
    Esito("un messaggio dell'utente in mezzo interrompe la serie", Ripetizioni.Precedenti(conUtente, nuova) == 1);
    var tre = J($"[{Ass("{\"command\":\"python a.py\"}")},{Tool},{Ass("{\"command\":\"python a.py\"}")},{Tool},{Ass("{\"command\":\"python a.py\"}")},{Tool}]");
    Esito("conta tutte quelle di fila", Ripetizioni.Precedenti(tre, nuova) == 3);
    Esito("l'avviso nomina lo strumento", Ripetizioni.Avviso(nuova, 3).Contains("bash"));
}

void ProvaWeb()
{
    int porta = PortaLibera();
    var p = Avvia("GgufWeb", "--porta", porta.ToString(), "--noapri");
    try
    {
        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(30) };
        string pagina = "";
        bool pronto = Attendi(() => { pagina = http.GetStringAsync($"http://127.0.0.1:{porta}/").Result; return true; }, 60);
        Esito("GgufWeb pagina principale", pronto && pagina.Contains("<html", StringComparison.OrdinalIgnoreCase), pronto ? "" : "non risponde");
    }
    finally { Ferma(p); }
}

// la pagina web lanciata da inverenza-z deve trovare tutti i programmi e avviarli passando dal lanciatore
void ProvaWebUnico(string modello)
{
    int porta = PortaLibera();
    var psi = Info("inverenza-z", new[] { "web", "--porta", porta.ToString(), "--noapri" });
    var p = Process.Start(psi)!; var uscita = new StringBuilder();
    p.OutputDataReceived += (_, e) => { lock (uscita) uscita.AppendLine(e.Data); }; p.ErrorDataReceived += (_, _) => { };
    p.BeginOutputReadLine(); p.BeginErrorReadLine();
    try
    {
        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(30) };
        string pagina = "";
        bool pronto = Attendi(() => { pagina = http.GetStringAsync($"http://127.0.0.1:{porta}/").Result; return true; }, 60);
        string tutti; lock (uscita) tutti = uscita.ToString();
        var m = System.Text.RegularExpressions.Regex.Match(tutti, @"Programmi trovati: (\d+) su (\d+)");
        Esito("web dal lanciatore trova tutti i programmi", pronto && m.Success && m.Groups[1].Value == m.Groups[2].Value, m.Success ? m.Value : "non risponde");
        var tok = System.Text.RegularExpressions.Regex.Match(pagina, "const TOKEN = \"([0-9A-F]+)\"").Groups[1].Value;
        http.DefaultRequestHeaders.Add("X-Token", tok);
        var corpo = new StringContent("{\"prog\":\"GgufCompressione\",\"file\":" + System.Text.Json.JsonSerializer.Serialize(modello) + "}", Encoding.UTF8, "application/json");
        var ra = http.PostAsync($"http://127.0.0.1:{porta}/api/avvia", corpo).Result;
        int id = (int)System.Text.Json.Nodes.JsonNode.Parse(ra.Content.ReadAsStringAsync().Result)!["id"]!;
        System.Text.Json.Nodes.JsonNode? stato = null;
        bool finito = Attendi(() => { stato = System.Text.Json.Nodes.JsonNode.Parse(http.GetStringAsync($"http://127.0.0.1:{porta}/api/uscita?id={id}").Result); return (bool)stato!["finito"]!; }, 120);
        Esito("web dal lanciatore avvia un programma (GgufCompressione)", finito && (int?)stato?["codice"] == 0, finito ? Coda(stato?["testo"]?.ToString() ?? "") : "non finisce");
    }
    catch (Exception ex) { Esito("web dal lanciatore", false, ex.Message); }
    finally { Ferma(p); }
}

string Dll(string nome)
{
    foreach (var d in Directory.GetDirectories(radice))
    {
        string f = Path.Combine(d, nome + "_linux", nome + ".dll");
        if (File.Exists(f)) return f;
    }
    throw new Exception($"{nome}_linux/{nome}.dll non trovato: compila prima con build.bat o build.sh");
}

ProcessStartInfo Info(string prog, string[] a)
{
    var psi = new ProcessStartInfo("dotnet") { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false,
                                                StandardOutputEncoding = Encoding.UTF8, WorkingDirectory = tmp };
    psi.ArgumentList.Add(Dll(prog));
    foreach (var x in a) psi.ArgumentList.Add(x);
    return psi;
}

(int codice, string uscita) Esegui(string prog, params string[] a)
{
    using var p = Process.Start(Info(prog, a))!;
    var err = p.StandardError.ReadToEndAsync();
    string o = p.StandardOutput.ReadToEnd();
    if (!p.WaitForExit(600_000)) { p.Kill(true); return (-1, "tempo scaduto"); }
    return (p.ExitCode, o + err.Result);
}

Process Avvia(string prog, params string[] a)
{
    var p = Process.Start(Info(prog, a))!;
    p.OutputDataReceived += (_, _) => { }; p.ErrorDataReceived += (_, _) => { };
    p.BeginOutputReadLine(); p.BeginErrorReadLine();
    return p;
}

static void Ferma(Process p) { try { if (!p.HasExited) p.Kill(true); p.WaitForExit(10_000); } catch { } p.Dispose(); }

static bool Attendi(Func<bool> prova, int secondi)
{
    var sw = Stopwatch.StartNew();
    while (sw.Elapsed.TotalSeconds < secondi) { try { if (prova()) return true; } catch { } Thread.Sleep(300); }
    return false;
}

static int PortaLibera() { var l = new TcpListener(System.Net.IPAddress.Loopback, 0); l.Start(); int p = ((System.Net.IPEndPoint)l.LocalEndpoint).Port; l.Stop(); return p; }

double[] Rif(string rel) => File.ReadAllLines(Path.Combine(dati, rel)).Where(l => l.Trim() != "")
                                .Select(l => double.Parse(l, CultureInfo.InvariantCulture)).ToArray();
string Ids(string dir) => File.ReadAllText(Path.Combine(dati, dir, "ids.txt")).Trim();

static string Coda(string s) { var r = s.Trim().Split('\n'); return string.Join(" | ", r.TakeLast(2)).Trim(); }

static string TrovaRadice()
{
    for (var d = new DirectoryInfo(Directory.GetCurrentDirectory()); d != null; d = d.Parent)
        if (File.Exists(Path.Combine(d.FullName, "inverenza-z.sln"))) return d.FullName;
    for (var d = new DirectoryInfo(AppContext.BaseDirectory); d != null; d = d.Parent)
        if (File.Exists(Path.Combine(d.FullName, "inverenza-z.sln"))) return d.FullName;
    throw new Exception("cartella di inverenza-z non trovata (manca inverenza-z.sln)");
}
