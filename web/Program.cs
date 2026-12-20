// GgufWeb — pagina web per usare tutti i programmi di inverenza-z (chat, compressione, analisi) dal browser.
// Server minimo con HttpListener (già dentro .NET, niente da installare), solo su questo PC: http://localhost:8080
// Cerca da solo i programmi (cartelle *_exe su Windows, *_linux su Ubuntu) e i modelli (.gguf / .ggufz) nella cartella radice.
//
// Uso:  GgufWeb [--radice <cartella inverenza>] [--porta 8080] [--noapri]
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

Versione.Controlla(args);
Console.OutputEncoding = Encoding.UTF8;
string radice = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", ".."));
// lanciato da inverenza-z (eseguibile unico): i programmi si avviano passando da lui, la radice la dice lui
string? unicoExe = Environment.GetEnvironmentVariable("INVERENZA_Z_EXE"), unicoDll = Environment.GetEnvironmentVariable("INVERENZA_Z_DLL");
if (Environment.GetEnvironmentVariable("INVERENZA_Z_RADICE") is { Length: > 0 } ru) radice = Path.GetFullPath(ru);
int porta = 8080; bool apri = true;
var op = new Opzioni(args, "GgufWeb");
while (op.Prossima())
    switch (op.Nome)
    {
        case "--radice": radice = Path.GetFullPath(op.Testo()); break;
        case "--porta": porta = op.Intero(); break;
        case "--noapri": apri = false; break;
        default: op.Posizionale(); break;
    }
if (!Directory.Exists(radice)) { Console.WriteLine("Cartella non trovata: " + radice); return 1; }

string token = Convert.ToHexString(RandomNumberGenerator.GetBytes(16));
var http = new HttpClient { Timeout = TimeSpan.FromSeconds(2) };
var lavori = new ConcurrentDictionary<int, Lavoro>();
int prossimoId = 0;
var json = new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };

var ascolta = new HttpListener();
ascolta.Prefixes.Add($"http://localhost:{porta}/");
ascolta.Prefixes.Add($"http://127.0.0.1:{porta}/");
try { ascolta.Start(); }
catch (Exception ex) { Console.WriteLine($"Non riesco ad aprire la porta {porta}: {ex.Message}\nProva con --porta 8090"); return 1; }

string url = $"http://localhost:{porta}/";
Console.WriteLine("GgufWeb pronto.");
Console.WriteLine($"  Apri nel browser: {url}");
Console.WriteLine($"  Cartella dei programmi e dei modelli: {radice}");
Console.WriteLine("  (chiudi questa finestra o premi Ctrl+C per fermarlo; i programmi avviati dalla pagina si fermano con lui)");
var trovati = Catalogo.Tutti.Count(p => Cerca(p.Id) != null);
Console.WriteLine($"  Programmi trovati: {trovati} su {Catalogo.Tutti.Length}");
if (apri)
    try
    {
        if (OperatingSystem.IsWindows()) Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
        else if (OperatingSystem.IsMacOS()) Process.Start(new ProcessStartInfo("open", url) { UseShellExecute = false });
        else if (Environment.GetEnvironmentVariable("DISPLAY") != null || Environment.GetEnvironmentVariable("WAYLAND_DISPLAY") != null)
            Process.Start(new ProcessStartInfo("xdg-open", url) { UseShellExecute = false, RedirectStandardError = true, RedirectStandardOutput = true });
    }
    catch { }
Console.CancelKeyPress += (_, e) => { foreach (var l in lavori.Values) l.Ferma(); };
AppDomain.CurrentDomain.ProcessExit += (_, _) => { foreach (var l in lavori.Values) l.Ferma(); };

while (true)
{
    var c = await ascolta.GetContextAsync();
    _ = Task.Run(async () =>
    {
        try { await Gestisci(c); }
        catch (Exception ex)
        {
            try { await Rispondi(c, 500, new { errore = ex.Message }); } catch { }
        }
    });
}

// ===================================================================================================== richieste
async Task Gestisci(HttpListenerContext c)
{
    var rq = c.Request; string path = rq.Url!.AbsolutePath;
    if (path == "/" || path == "/index.html")
    {
        var b = Encoding.UTF8.GetBytes(Pagina.Html.Replace("__TOKEN__", token));
        c.Response.ContentType = "text/html; charset=utf-8";
        c.Response.Headers["Cache-Control"] = "no-store";
        await c.Response.OutputStream.WriteAsync(b);
        c.Response.Close();
        return;
    }
    // le API rispondono solo alla pagina servita da qui (gettone segreto: un altro sito non può comandare i programmi)
    if (rq.Headers["X-Token"] != token) { await Rispondi(c, 403, new { errore = "accesso negato" }); return; }
    JsonNode? corpo = null;
    if (rq.HttpMethod == "POST") { using var sr = new StreamReader(rq.InputStream, Encoding.UTF8); corpo = JsonNode.Parse(await sr.ReadToEndAsync()); }
    string Q(string k) => rq.QueryString[k] ?? "";

    switch (path)
    {
        case "/api/sistema":
            await Rispondi(c, 200, new
            {
                radice, so = RuntimeSo(), cpu = Environment.ProcessorCount,
                ramGB = Math.Round(GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / 1073741824.0, 1),
                gpu = HaNvidia() || OperatingSystem.IsMacOS(),   // sul Mac i programmi GPU usano Metal
                gpuNome = OperatingSystem.IsMacOS() ? "GPU Apple (Metal)" : "GPU NVIDIA",
                versione = Versione.Numero,
            });
            break;
        case "/api/uso":
            await Rispondi(c, 200, Uso.Leggi());
            break;
        case "/api/monitor":
            await Rispondi(c, 200, Cruscotto.Leggi());
            break;
        case "/api/server":
            {
                // numeri in diretta di un GgufServer su questo PC (porta indicata dalla pagina)
                int porta = int.TryParse(Q("porta"), out var pp) ? pp : 8081;
                try
                {
                    var t = await http.GetStringAsync($"http://127.0.0.1:{porta}/stato");
                    var b = Encoding.UTF8.GetBytes(t);
                    c.Response.StatusCode = 200; c.Response.ContentType = "application/json; charset=utf-8";
                    await c.Response.OutputStream.WriteAsync(b); c.Response.Close();
                }
                catch { await Rispondi(c, 200, new { errore = $"nessun GgufServer sulla porta {porta} (o è una versione vecchia senza /stato)" }); }
                break;
            }
        case "/api/programmi":
            await Rispondi(c, 200, Catalogo.Tutti.Select(p => new
            {
                p.Id, p.Nome, p.Gruppo, p.Descr, p.Chat, p.Arch, p.SoloBf16, p.NoQuant, p.Ggufz, p.Opzioni, trovato = Cerca(p.Id) != null,
            }));
            break;
        case "/api/modelli":
            await Rispondi(c, 200, Modelli());
            break;
        case "/api/info":
            await Rispondi(c, 200, InfoModello(Q("file")));
            break;
        case "/api/avvia":
            {
                var (ok, msg, id) = Avvia(corpo!);
                await Rispondi(c, ok ? 200 : 400, ok ? new { id } : new { errore = msg });
                break;
            }
        case "/api/lavori":
            await Rispondi(c, 200, lavori.Values.OrderBy(l => l.Id).Select(l => new { l.Id, l.Titolo, l.Chat, finito = l.Finito, l.Codice, l.Porta }));
            break;
        case "/api/uscita":
            {
                if (!lavori.TryGetValue(int.Parse(Q("id")), out var l)) { await Rispondi(c, 404, new { errore = "lavoro non trovato" }); break; }
                int da = int.TryParse(Q("da"), out var d) ? d : 0;
                var (testo, lung) = l.Leggi(da);
                await Rispondi(c, 200, new { testo, lung, finito = l.Finito, codice = l.Codice });
                break;
            }
        case "/api/scrivi":
            {
                if (!lavori.TryGetValue((int)corpo!["id"]!, out var l)) { await Rispondi(c, 404, new { errore = "lavoro non trovato" }); break; }
                l.Scrivi(corpo["testo"]?.ToString() ?? "");
                await Rispondi(c, 200, new { ok = true });
                break;
            }
        case "/api/ferma":
            {
                if (lavori.TryGetValue((int)corpo!["id"]!, out var l)) l.Ferma();
                await Rispondi(c, 200, new { ok = true });
                break;
            }
        case "/api/chiudi":
            {
                if (lavori.TryRemove((int)corpo!["id"]!, out var l)) l.Ferma();
                await Rispondi(c, 200, new { ok = true });
                break;
            }
        default:
            await Rispondi(c, 404, new { errore = "non trovato" });
            break;
    }
}

async Task Rispondi(HttpListenerContext c, int stato, object o)
{
    var b = JsonSerializer.SerializeToUtf8Bytes(o, json);
    c.Response.StatusCode = stato;
    c.Response.ContentType = "application/json; charset=utf-8";
    c.Response.Headers["Cache-Control"] = "no-store";
    await c.Response.OutputStream.WriteAsync(b);
    c.Response.Close();
}

// ===================================================================================================== programmi e modelli
string? Cerca(string nome)
{
    bool win = OperatingSystem.IsWindows() && unicoExe == null;   // con inverenza-z si usano le .dll delle cartelle _linux
    string file = win ? nome + ".exe" : nome + ".dll", cartella = nome + (win ? "_exe" : "_linux");
    foreach (var d in Cartelle(radice, 3))
        if (Path.GetFileName(d) == cartella && File.Exists(Path.Combine(d, file))) return Path.Combine(d, file);
    return null;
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
        if (n is "bin" or "obj" or ".git" || n.StartsWith('.')) continue;
        foreach (var x in Cartelle(s, prof - 1)) yield return x;
    }
}

object Modelli()
{
    var l = new List<object>();
    var parte = new Regex(@"-(\d{5})-of-(\d{5})");
    foreach (var d in Cartelle(radice, 4))
    {
        string[] fs;
        try { fs = Directory.GetFiles(d); } catch { continue; }
        foreach (var f in fs.Where(f => f.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".ggufz", StringComparison.OrdinalIgnoreCase)))
        {
            var m = parte.Match(Path.GetFileName(f));
            if (m.Success && m.Groups[1].Value != "00001") continue;   // dei modelli divisi si mostra solo la prima parte
            long dim = new FileInfo(f).Length;
            l.Add(new { file = f, nome = Path.GetFileName(f), cartella = Path.GetDirectoryName(f), gb = Math.Round(dim / 1073741824.0, 2), parti = m.Success ? int.Parse(m.Groups[2].Value) : 1 });
        }
    }
    return l;
}

object InfoModello(string f)
{
    if (!File.Exists(f)) return new { errore = "file non trovato: " + f };
    try
    {
        using var fs = new FileStream(f, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
        Stream s = LettoreGguf.Intestazione(fs, out bool z);   // comune/LettoreGguf.cs
        var (meta, tens, _) = LettoreGguf.Leggi(s, elenchi: false);
        var tipi = LettoreGguf.PesiPerTipo(tens);
        string arch = meta.GetValueOrDefault("general.architecture")?.ToString() ?? "?";
        var nomiTipo = new Dictionary<uint, string> { [0] = "F32", [1] = "F16", [30] = "BF16", [2] = "Q4_0", [3] = "Q4_1", [6] = "Q5_0", [7] = "Q5_1", [8] = "Q8_0",
            [10] = "Q2_K", [11] = "Q3_K", [12] = "Q4_K", [13] = "Q5_K", [14] = "Q6_K", [20] = "IQ4_NL" };
        var formato = tipi.Where(t => t.Key != 0).OrderByDescending(t => t.Value).Select(t => nomiTipo.GetValueOrDefault(t.Key, "tipo " + t.Key)).ToList();
        int parti = meta.TryGetValue("split.count", out var sc) && sc != null ? Convert.ToInt32(sc) : 1;
        long tot = new FileInfo(f).Length;
        var m = Regex.Match(Path.GetFileName(f), @"-(\d{5})-of-(\d{5})");
        var mancanti = new List<string>();
        if (parti > 1 && m.Success)
        {
            string dir = Path.GetDirectoryName(f)!, nome = Path.GetFileNameWithoutExtension(f);
            for (int i = 2; i <= parti; i++)
            {
                string b = Path.Combine(dir, nome.Replace(m.Value, $"-{i:D5}-of-{parti:D5}"));
                string? p = new[] { b + ".ggufz", b + ".gguf" }.FirstOrDefault(File.Exists);
                if (p == null) mancanti.Add(Path.GetFileName(b) + ".gguf(z)"); else tot += new FileInfo(p).Length;
            }
        }
        return new
        {
            arch, nome = meta.GetValueOrDefault("general.name")?.ToString() ?? "", compresso = z, formato, parti, mancanti,
            gbTotali = Math.Round(tot / 1073741824.0, 2),
            strati = meta.TryGetValue(arch + ".block_count", out var bc) ? Convert.ToInt32(bc) : 0,
        };
    }
    catch (Exception ex) { return new { errore = ex.Message }; }
}

static string RuntimeSo() => OperatingSystem.IsWindows() ? "Windows" : OperatingSystem.IsLinux() ? "Linux" : OperatingSystem.IsMacOS() ? "macOS" : "altro";

// la scheda deve esserci davvero: il solo file del driver (nvcuda.dll) può restare anche su un PC senza scheda
static bool HaNvidia() =>
    (OperatingSystem.IsWindows() ? File.Exists(Path.Combine(Environment.SystemDirectory, "nvcuda.dll"))
                                 : File.Exists("/proc/driver/nvidia/version"))
    && Uso.Gpu() != null;

// ===================================================================================================== avvio
(bool, string, int) Avvia(JsonNode c)
{
    string id = c["prog"]?.ToString() ?? "";
    var p = Catalogo.Tutti.FirstOrDefault(x => x.Id == id);
    if (p == null) return (false, "programma sconosciuto", 0);
    string? exe = Cerca(p.Id);
    if (exe == null) return (false, $"{p.Nome} non trovato: copia la cartella {p.Id}_{(OperatingSystem.IsWindows() ? "exe" : "linux")} dentro {radice}", 0);
    var o = c["opzioni"] as JsonObject ?? new JsonObject();
    string V(string k) => o[k]?.ToString().Trim() ?? "";
    bool F(string k) => o[k] is JsonValue v && v.TryGetValue<bool>(out var b) && b;
    var a = new List<string>();
    string file = c["file"]?.ToString().Trim().Trim('"') ?? "";
    string titolo = p.Nome;

    bool senzaModello = p.Id is "GgufChatGPU" or "GgufChatQGPU" && F("provagpu");
    if (!senzaModello)
    {
        if (file == "") return (false, "scegli prima un modello", 0);
        if (!File.Exists(file)) return (false, "file non trovato: " + file, 0);
        titolo += " · " + Path.GetFileName(file);
    }
    if (p.Id == "GgufZip")
    {
        string az = V("azione"); if (az == "") az = "comprimi";
        a.Add(az); a.Add(file);
        if (az == "verifica")
        {
            string orig = V("originale").Trim('"');
            if (!File.Exists(orig)) return (false, "per la verifica indica il file .gguf originale (non trovato: " + orig + ")", 0);
            a.Add(orig);
        }
        titolo = p.Nome + " " + az + " · " + Path.GetFileName(file);
    }
    else if (p.Id == "GgufCompressione") a.Add(file);
    else
    {
        if (senzaModello) { a.Add("--provagpu"); titolo += " · prova GPU"; }
        else a.Add(file);
        foreach (var op in p.Opzioni)
        {
            if (op.Tipo == "flag") { if (F(op.Id) && op.Id != "provagpu") a.Add(op.Arg!); }
            else if (op.Tipo == "num")
            {
                string v = V(op.Id).Replace(',', '.');
                if (v == "") continue;
                if (!double.TryParse(v, NumberStyles.Float, CultureInfo.InvariantCulture, out _)) return (false, $"{op.Etichetta}: '{v}' non è un numero", 0);
                a.Add(op.Arg!); a.Add(v);
            }
            else if (op.Tipo is "testo" or "chiave")
            {
                string v = V(op.Id).Trim();
                if (v != "") { a.Add(op.Arg!); a.Add(v); }
            }
            else if (op.Tipo == "file")
            {
                string v = V(op.Id).Trim('"');
                if (v == "") continue;
                if (!File.Exists(v)) return (false, $"{op.Etichetta}: file non trovato: {v}", 0);
                a.Add(op.Arg!); a.Add(v);
            }
        }
    }

    var psi = new ProcessStartInfo
    {
        UseShellExecute = false, RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
        StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8, StandardInputEncoding = new UTF8Encoding(false),
        WorkingDirectory = Path.GetDirectoryName(exe)!, CreateNoWindow = true,
    };
    if (unicoExe != null)
    {
        psi.FileName = unicoExe;
        if (!string.IsNullOrEmpty(unicoDll)) psi.ArgumentList.Add(unicoDll);
        psi.ArgumentList.Add(Path.GetFileNameWithoutExtension(exe));
    }
    else if (OperatingSystem.IsWindows()) psi.FileName = exe; else { psi.FileName = "dotnet"; psi.ArgumentList.Add(exe); }
    foreach (var x in a) psi.ArgumentList.Add(x);
    int nid = Interlocked.Increment(ref prossimoId);
    var l = new Lavoro(nid, titolo, p.Chat && !senzaModello && !F("controlla") && !F("bench"));
    if (p.Id == "GgufServer") l.Porta = int.TryParse(V("porta"), out var lp) ? lp : 8081;
    l.Aggiungi("$ " + Path.GetFileName(exe) + " " + string.Join(" ", a.Select(x => x.Contains(' ') ? "\"" + x + "\"" : x)) + "\n\n");
    try { l.Avvia(psi); }
    catch (Exception ex) { return (false, "non riesco ad avviare il programma: " + ex.Message + (OperatingSystem.IsWindows() ? "" : " (dotnet è installato?)"), 0); }
    lavori[nid] = l;
    return (true, "", nid);
}

// ===================================================================================================== lavoro in corso
sealed class Lavoro
{
    public int Id; public string Titolo; public bool Chat; public bool Finito; public int? Codice; public int Porta;   // Porta: solo per GgufServer
    readonly StringBuilder testo = new(); readonly object lk = new();
    Process? p;
    const int Massimo = 4_000_000;   // caratteri tenuti in memoria per lavoro
    int tagliati;

    public Lavoro(int id, string titolo, bool chat) { Id = id; Titolo = titolo; Chat = chat; }

    public void Aggiungi(string s)
    {
        lock (lk)
        {
            testo.Append(s);
            if (testo.Length > Massimo) { int via = testo.Length - Massimo / 2; testo.Remove(0, via); tagliati += via; }
        }
    }

    public (string, int) Leggi(int da)
    {
        lock (lk)
        {
            int fine = tagliati + testo.Length;
            int inizio = Math.Max(da, tagliati);
            if (inizio > fine) inizio = fine;
            return (testo.ToString(inizio - tagliati, fine - inizio), fine);
        }
    }

    public void Avvia(ProcessStartInfo psi)
    {
        p = Process.Start(psi)!;
        var t1 = Task.Run(() => Pompa(p.StandardOutput));
        var t2 = Task.Run(() => Pompa(p.StandardError));
        Task.Run(async () =>
        {
            await p.WaitForExitAsync(); await Task.WhenAll(t1, t2);
            Codice = p.ExitCode; Finito = true;
            Aggiungi($"\n\n[programma terminato, codice {p.ExitCode}]\n");
        });
    }

    void Pompa(StreamReader r)
    {
        var buf = new char[4096]; int n;
        try { while ((n = r.Read(buf, 0, buf.Length)) > 0) Aggiungi(new string(buf, 0, n)); } catch { }
    }

    public void Scrivi(string s)
    {
        if (p == null || Finito) return;
        Aggiungi(s + "\n");
        try { p.StandardInput.WriteLine(s); p.StandardInput.Flush(); } catch { }
    }

    public void Ferma()
    {
        try { if (p != null && !p.HasExited) p.Kill(true); } catch { }
    }
}

// ===================================================================================================== catalogo
record Opz(string Id, string Etichetta, string Tipo, string? Arg = null, string? Def = null, string? Aiuto = null);
record Prog(string Id, string Nome, string Gruppo, string Descr, bool Chat, string[] Arch, bool SoloBf16, bool NoQuant, bool Ggufz, Opz[] Opzioni);

static class Catalogo
{
    static readonly Opz Max = new("max", "Token massimi della risposta", "num", "--max", "3000");
    static readonly Opz Temp = new("temp", "Temperatura (0 = sempre uguale)", "num", "--temp", "0.7");
    static readonly Opz Ctx = new("ctx", "Contesto (token, vuoto = automatico in base alla memoria del PC)", "num", "--ctx", "");
    static readonly Opz Pensa = new("pensa", "Ragionamento (pensa prima di rispondere)", "flag", "--pensa");
    static readonly Opz Bench = new("bench", "Misura velocità (--bench) ed esci", "flag", "--bench");
    static readonly Opz Cpu = new("cpu", "Solo CPU (non usare la GPU)", "flag", "--cpu");
    static readonly Opz Vram = new("vram", "VRAM massima da usare (GB, vuoto = tutta)", "num", "--vram");
    static readonly Opz Contr = new("controlla", "Controlla GPU contro CPU ed esci", "flag", "--controlla");
    static readonly Opz Forza = new("forza", "Prova anche se la RAM sembra poca", "flag", "--forza");
    static readonly Opz Misto = new("misto", "Modo misto (non tutto sulla GPU, come prima)", "flag", "--misto");
    static readonly Opz Engram = new("engram", "File tabella n-grammi a parte (solo se richiesto)", "file", "--engram");

    public static readonly Prog[] Tutti =
    {
        new("GgufChat", "GgufChat", "Chat su CPU", "Qwen3 in BF16 o compresso .ggufz.", true, new[] { "qwen3" }, true, true, true,
            new[] { Max, Temp, Ctx, Pensa, Bench }),
        new("GgufChatQ", "GgufChatQ", "Chat su CPU", "Qwen3 anche quantizzato (Q4_K, Q5_K, Q6_K, Q8_0, F16), BF16 e .ggufz.", true, new[] { "qwen3" }, false, false, true,
            new[] { Max, Temp, Ctx, Pensa, Bench }),
        new("GgufChat35", "GgufChat35", "Chat su CPU", "Qwen3.5 / 3.6 / 3.8 (anche divisi in parti), BF16, .ggufz, quantizzati.", true, new[] { "qwen35" }, false, false, true,
            new[] { Max, Temp, Ctx, Pensa, Forza }),
        new("GgufChatQwen4", "GgufChatQwen4", "Chat su CPU", "Qwen4-35B-A3B in .gguf (Q8_0, BF16...): legge dal disco solo quello che serve. Non legge i .ggufz.", true, new[] { "qwen4exp" }, false, false, false,
            new[] { Max, Temp, Ctx, Pensa, Engram }),
        new("GgufChatGPU", "GgufChatGPU", "Chat su GPU", "Qwen3 BF16 o .ggufz tutto in VRAM (NVIDIA).", true, new[] { "qwen3" }, true, true, true,
            new[] { Max, Temp, Ctx, Pensa, Bench, Cpu, Contr, new Opz("provagpu", "Prova i kernel GPU senza modello (--provagpu)", "flag", "--provagpu"),
                    new Opz("attcpu", "Attenzione sulla CPU", "flag", "--attcpu"), Misto }),
        new("GgufChatQGPU", "GgufChatQGPU", "Chat su GPU", "Qwen3 quantizzato (Q4_K, Q5_K, Q6_K, Q8_0, F16), BF16 o .ggufz tutto in VRAM (NVIDIA o Mac).", true, new[] { "qwen3" }, false, false, true,
            new[] { Max, Temp, Ctx, Pensa, Bench, Cpu, Contr, new Opz("provagpu", "Prova i kernel GPU senza modello (--provagpu)", "flag", "--provagpu"),
                    new Opz("attcpu", "Attenzione sulla CPU", "flag", "--attcpu"), Misto }),
        new("GgufChat35GPU", "GgufChat35GPU", "Chat su GPU", "Qwen3.5 / 3.6 / 3.8: pesi in VRAM finché c'è posto, il resto sulla CPU.", true, new[] { "qwen35" }, false, false, true,
            new[] { Max, Temp, Ctx, Pensa, Cpu, Vram, Contr, Forza, Misto }),
        new("GgufChatQwen4GPU", "GgufChatQwen4GPU", "Chat su GPU", "Qwen4-35B-A3B con parti .ggufz: GPU + esperti in RAM + n-grammi dal disco. Senza GPU va su CPU da solo.", true, new[] { "qwen4exp" }, false, false, true,
            new[] { Max, Temp, Ctx, Pensa, Cpu, Vram, Contr, Engram, Misto }),
        new("GgufServer", "GgufServer", "Server API", "Server compatibile OpenAI / llama-server: altri programmi usano il modello su http://127.0.0.1:PORTA/v1. Sceglie da solo il motore (Qwen3, Qwen3.5-3.8, Qwen4; GPU se c'è).", false,
            new[] { "qwen3", "qwen35", "qwen4exp" }, false, false, true,
            new[] { new Opz("porta", "Porta", "num", "--porta", "8081"), new Opz("rete", "Accetta anche dagli altri PC della rete (--rete)", "flag", "--rete"),
                    new Opz("chiave", "Chiave API (vuoto = nessuna)", "chiave", "--chiave"), new Opz("ctx", "Contesto (token, vuoto = automatico in base alla memoria del PC)", "num", "--ctx", ""),
                    new Opz("max", "Token massimi di default per risposta", "num", "--max", "2048"), new Opz("temp", "Temperatura di default", "num", "--temp", "0.7"),
                    new Opz("presence", "Contro le ripetizioni: presence_penalty (vuoto = 0, spenta; Qwen consiglia 1.5)", "num", "--presence", ""),
                    new Opz("maxripeti", "Blocca la chiamata a uno strumento ripetuta uguale per N volte di fila (vuoto = spento; per esempio 3)", "num", "--maxripeti", ""),
                    Pensa, Cpu, Vram, Engram }),
        new("GgufZip", "GgufZip", "Strumenti", "Comprime senza perdita un .gguf BF16 in .ggufz (anche tensori oltre 2 GB: Qwen3.8, Qwen4), decomprime, verifica.", false, Array.Empty<string>(), true, true, true,
            new[] { new Opz("azione", "Azione", "scelta", null, "comprimi"), new Opz("originale", "File originale .gguf (solo per verifica)", "file") }),
        new("GgufCompressione", "GgufCompressione", "Strumenti", "Analisi: quanto si comprime senza perdita un .gguf BF16.", false, Array.Empty<string>(), true, true, false,
            Array.Empty<Opz>()),
    };
}
