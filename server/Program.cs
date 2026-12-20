// GgufServer — server API compatibile OpenAI / llama-server per i modelli di inverenza-z.
// Altri programmi (app di chat, script, Open WebUI, ecc.) usano il modello con:
//     POST http://127.0.0.1:<porta>/v1/chat/completions      (anche "stream": true)
//     POST http://127.0.0.1:<porta>/v1/completions
//     GET  http://127.0.0.1:<porta>/v1/models      GET /health
// I motori NON sono copiati: carica le .dll già compilate dei programmi GgufChat* (cartelle *_linux), senza modificarli.
// Sceglie da solo il motore giusto in base al modello (qwen3 / qwen35 / qwen4exp) e alla GPU.
//
// Uso:  GgufServer <modello.gguf|.ggufz> [--porta 8081] [--rete] [--chiave SEGRETO] [--ctx N (senza: automatico)] [--max 2048]
//                  [--temp 0.7] [--pensa] [--cpu] [--vram GB] [--engram file.gguf] [--motore Nome] [--nome nome-modello]
using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

Versione.Controlla(args);
Console.OutputEncoding = Encoding.UTF8;
CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture;
string? percorso = null, chiave = null, motoreScelto = null, nomeModello = null;
int porta = 8081, ctx = 0, maxDef = 2048; float tempDef = 0.7f; bool rete = false, pensa = false, soloCpu = false; double vram = 1e9;
float presenzaDef = 0; int maxRipeti = 0;   // --presence e --maxripeti: spenti di base (server come prima)
var extra = new List<string>();
var op = new Opzioni(args, "GgufServer");
while (op.Prossima())
    switch (op.Nome)
    {
        case "--porta": porta = op.Intero(); break;
        case "--rete": rete = true; break;
        case "--chiave": chiave = op.Testo(); break;
        case "--ctx": ctx = op.Intero(); break;
        case "--max": maxDef = op.Intero(); break;
        case "--temp": tempDef = op.Decimale(); break;
        case "--pensa": pensa = true; break;
        case "--cpu": soloCpu = true; break;
        case "--vram": vram = op.DecimaleDoppio(); break;
        case "--engram": extra.Add(op.Testo()); break;
        case "--motore": motoreScelto = op.Testo(); break;
        case "--nome": nomeModello = op.Testo(); break;
        case "--presence": presenzaDef = op.Decimale(); break;   // presence_penalty di default
        case "--maxripeti": maxRipeti = op.Intero(); break;                                                 // blocca la N-esima chiamata uguale di fila
        default: if (op.Posizionale()) percorso = op.Nome; break;
    }
if (percorso == null)
{
    Console.WriteLine("Uso: GgufServer <modello.gguf|.ggufz> [--porta 8081] [--rete] [--chiave SEGRETO] [--ctx N (senza: automatico)] [--max 2048] [--temp 0.7]");
    Console.WriteLine("                 [--pensa] [--cpu] [--vram GB] [--engram file.gguf] [--motore Nome] [--nome nome-modello]");
    Console.WriteLine("                 [--presence 1.5] [--maxripeti 3]");
    Console.WriteLine("  --rete     accetta richieste anche dagli altri PC della rete (senza: solo da questo PC)");
    Console.WriteLine("  --chiave   chi chiama deve mandare  Authorization: Bearer SEGRETO");
    Console.WriteLine("  --presence    presence_penalty di default contro le ripetizioni (0 = spenta; Qwen consiglia 1.5)");
    Console.WriteLine("  --maxripeti   blocca la N-esima chiamata a uno strumento uguale di fila (0 = spento; per esempio 3)");
    Console.WriteLine("  per i modelli divisi indica la prima parte (...-00001-of-0000N.gguf)");
    return 1;
}
foreach (var f in extra.Prepend(percorso))
    if (!File.Exists(f)) { Console.WriteLine("File non trovato: " + Path.GetFullPath(f)); Console.WriteLine("Controlla il percorso (maiuscole/minuscole contano su Ubuntu)."); return 1; }
percorso = Path.GetFullPath(percorso);
nomeModello ??= System.Text.RegularExpressions.Regex.Replace(Path.GetFileNameWithoutExtension(percorso), @"-\d{5}-of-\d{5}$", "");

// ---------------------------------------------------------------- avvio: prima apro la porta (se è occupata lo dico subito, prima di caricare GB di pesi)
var ascoltatori = new List<TcpListener>();
try
{
    if (rete)
    {
        var l = new TcpListener(IPAddress.IPv6Any, porta); l.Server.DualMode = true; l.Start(); ascoltatori.Add(l);
    }
    else
    {
        var l4 = new TcpListener(IPAddress.Loopback, porta); l4.Start(); ascoltatori.Add(l4);
        try { var l6 = new TcpListener(IPAddress.IPv6Loopback, porta); l6.Start(); ascoltatori.Add(l6); } catch { }
    }
}
catch (SocketException ex)
{
    Console.WriteLine($"Non riesco ad aprire la porta {porta}: {ex.Message}");
    Console.WriteLine("Forse è già usata da un altro programma (un altro GgufServer?). Prova con un'altra, per esempio  --porta 8082");
    return 1;
}

Motore mot;
try { mot = Motore.Apri(percorso, ctx, extra, soloCpu, vram, motoreScelto); }
catch (Exception ex)
{
    while (ex is System.Reflection.TargetInvocationException && ex.InnerException != null) ex = ex.InnerException;
    Console.WriteLine(); Console.WriteLine("ERRORE: " + ex.Message);
    return 1;
}
ctx = mot.Ctx;
var srv = new Server(mot, nomeModello, chiave, maxDef, tempDef, pensa, presenzaDef, maxRipeti);

Console.WriteLine();
Console.WriteLine($"GgufServer pronto · motore {mot.Nome} · modello \"{nomeModello}\" · contesto {ctx} token" + (pensa ? " · ragionamento acceso" : ""));
Console.WriteLine($"  Questo PC:   http://127.0.0.1:{porta}/v1");
if (rete)
    foreach (var ip in IndirizziRete()) Console.WriteLine($"  Dalla rete:  http://{ip}:{porta}/v1");
else Console.WriteLine("  (solo da questo PC: per gli altri PC della rete riavvia con --rete)");
Console.WriteLine(chiave != null ? "  Chiave API richiesta (Authorization: Bearer ...)" : "  Chiave API: nessuna (qualsiasi valore va bene)");
if (presenzaDef != 0) Console.WriteLine($"  presence_penalty di default: {presenzaDef:0.##} (la richiesta può cambiarla)");
if (maxRipeti > 0) Console.WriteLine($"  Chiamate agli strumenti: blocco alla {maxRipeti}ª uguale di fila");
Console.WriteLine("  Chiudi la finestra o premi Ctrl+C per fermarlo.");
Console.WriteLine();

var compiti = ascoltatori.Select(l => Task.Run(async () =>
{
    while (true)
    {
        var c = await l.AcceptTcpClientAsync();
        _ = Task.Run(() => srv.Cliente(c));
    }
})).ToArray();
await Task.WhenAny(compiti);
return 0;

static IEnumerable<string> IndirizziRete()
{
    var l = new List<string>();
    try
    {
        foreach (var ni in System.Net.NetworkInformation.NetworkInterface.GetAllNetworkInterfaces())
        {
            if (ni.OperationalStatus != System.Net.NetworkInformation.OperationalStatus.Up) continue;
            foreach (var a in ni.GetIPProperties().UnicastAddresses)
                if (a.Address.AddressFamily == AddressFamily.InterNetwork && !IPAddress.IsLoopback(a.Address)) l.Add(a.Address.ToString());
        }
    }
    catch { }
    return l.Count > 0 ? l : new List<string> { "<IP di questo PC>" };
}

// ===================================================================================================== server HTTP
sealed class ErroreRichiesta : Exception { public int Codice; public ErroreRichiesta(int c, string m) : base(m) { Codice = c; } }

/// Una richiesta nel registro del monitor.
sealed class Voce
{
    public DateTime Ora = DateTime.Now; public string Stato = "in coda";
    public int Prompt, Riusati, Uscita, Strumenti; public double SecLettura, SecScrittura;
}

sealed class Server
{
    readonly Motore mot; readonly string nome; readonly string? chiave; readonly int maxDef; readonly float tempDef; readonly bool pensaDef;
    readonly float presenzaDef; readonly int maxRipeti;
    readonly SemaphoreSlim turno = new(1, 1);
    readonly long creato = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
    int inCoda;
    readonly List<Voce> registro = new(); readonly object lkReg = new(); Voce? attuale;
    readonly DateTime avvio = DateTime.Now;

    public Server(Motore m, string nome, string? chiave, int maxDef, float tempDef, bool pensa, float presenzaDef = 0, int maxRipeti = 0)
    { mot = m; this.nome = nome; this.chiave = chiave; this.maxDef = maxDef; this.tempDef = tempDef; pensaDef = pensa; this.presenzaDef = presenzaDef; this.maxRipeti = maxRipeti; }

    public async Task Cliente(TcpClient c)
    {
        using var _ = c;
        c.NoDelay = true;
        var s = c.GetStream();
        string metodo = "", path = "";
        try
        {
            // ---- intestazione
            var buf = new byte[65536]; int n = 0, fine = -1;
            while (fine < 0)
            {
                if (n == buf.Length) throw new ErroreRichiesta(431, "intestazione troppo lunga");
                int r = await s.ReadAsync(buf.AsMemory(n));
                if (r == 0) return;
                n += r;
                for (int i = Math.Max(0, n - r - 3); i + 3 < n; i++)
                    if (buf[i] == '\r' && buf[i + 1] == '\n' && buf[i + 2] == '\r' && buf[i + 3] == '\n') { fine = i; break; }
            }
            var righe = Encoding.ASCII.GetString(buf, 0, fine).Split("\r\n");
            var prima = righe[0].Split(' ');
            if (prima.Length < 2) throw new ErroreRichiesta(400, "richiesta non valida");
            metodo = prima[0]; path = prima[1].Split('?')[0];
            var h = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            foreach (var r in righe.Skip(1)) { int p = r.IndexOf(':'); if (p > 0) h[r[..p].Trim()] = r[(p + 1)..].Trim(); }

            // ---- corpo
            byte[] corpo = Array.Empty<byte>();
            if (h.TryGetValue("Content-Length", out var cl))
            {
                long len = long.Parse(cl);
                if (len > 64 << 20) throw new ErroreRichiesta(413, "richiesta troppo grande");
                corpo = new byte[len];
                int gia = Math.Min(n - fine - 4, (int)len);
                Array.Copy(buf, fine + 4, corpo, 0, gia);
                while (gia < len) { int r = await s.ReadAsync(corpo.AsMemory(gia)); if (r == 0) return; gia += r; }
            }
            else if (h.TryGetValue("Transfer-Encoding", out var te) && te.Contains("chunked", StringComparison.OrdinalIgnoreCase))
                corpo = await LeggiChunked(s, buf.AsSpan(fine + 4, n - fine - 4).ToArray());

            if (metodo == "OPTIONS") { await Invia(s, 204, "text/plain", Array.Empty<byte>()); return; }
            if (path is "/" or "") { await Invia(s, 200, "text/plain; charset=utf-8", Encoding.UTF8.GetBytes(Aiuto())); return; }
            if (path == "/health") { await Json(s, 200, new JsonObject { ["status"] = "ok" }); return; }
            if (path is "/stato" or "/v1/stato") { await Json(s, 200, Stato()); return; }   // per il monitor di GgufWeb: solo numeri, niente testi

            if (chiave != null)
            {
                string a = h.GetValueOrDefault("Authorization") ?? "";
                string k = a.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase) ? a[7..].Trim() : h.GetValueOrDefault("x-api-key") ?? "";
                if (k != chiave) throw new ErroreRichiesta(401, "chiave API mancante o sbagliata");
            }

            switch (path)
            {
                case "/v1/models": case "/models":
                    await Json(s, 200, new JsonObject
                    {
                        ["object"] = "list",
                        ["data"] = new JsonArray(new JsonObject { ["id"] = nome, ["object"] = "model", ["created"] = creato, ["owned_by"] = "inverenza-z", ["meta"] = new JsonObject { ["n_ctx"] = mot.Ctx, ["motore"] = mot.Nome } }),
                    });
                    break;
                case "/v1/chat/completions": case "/chat/completions":
                case "/v1/completions": case "/completions":
                    if (metodo != "POST") throw new ErroreRichiesta(405, "usa POST");
                    JsonNode? j;
                    try { j = JsonNode.Parse(corpo); } catch (Exception ex) { throw new ErroreRichiesta(400, "JSON non valido: " + ex.Message); }
                    if (j is not JsonObject jo) throw new ErroreRichiesta(400, "serve un oggetto JSON");
                    await Completa(s, jo, path.EndsWith("chat/completions"));
                    break;
                default:
                    throw new ErroreRichiesta(404, "indirizzo sconosciuto: " + path + "  (usa /v1/chat/completions, /v1/completions, /v1/models)");
            }
        }
        catch (ErroreRichiesta ex)
        {
            Log($"{metodo} {path} → {ex.Codice} {ex.Message}");
            try { await Json(s, ex.Codice, Errore(ex.Message, ex.Codice)); } catch { }
        }
        catch (IOException) { }
        catch (Exception ex)
        {
            Log($"{metodo} {path} → errore: {ex.Message}");
            try { await Json(s, 500, Errore(ex.Message, 500)); } catch { }
        }
    }

    static async Task<byte[]> LeggiChunked(NetworkStream s, byte[] inizio)
    {
        var tutto = new MemoryStream(); tutto.Write(inizio);
        var b = new byte[65536];
        while (true)
        {
            var d = tutto.ToArray();
            var o = new MemoryStream(); int i = 0; bool completo = false;
            while (true)
            {
                int cr = IndexOf(d, i); if (cr < 0) break;
                int len = int.Parse(Encoding.ASCII.GetString(d, i, cr - i).Split(';')[0].Trim(), NumberStyles.HexNumber);
                if (len == 0) { completo = true; break; }
                if (cr + 2 + len + 2 > d.Length) break;
                o.Write(d, cr + 2, len); i = cr + 2 + len + 2;
            }
            if (completo) return o.ToArray();
            if (tutto.Length > 64 << 20) throw new ErroreRichiesta(413, "richiesta troppo grande");
            int r = await s.ReadAsync(b); if (r == 0) throw new IOException();
            tutto.Write(b, 0, r);
        }
        static int IndexOf(byte[] d, int da) { for (int i = da; i + 1 < d.Length; i++) if (d[i] == '\r' && d[i + 1] == '\n') return i; return -1; }
    }

    static JsonObject Errore(string msg, int codice) => new()
    {
        ["error"] = new JsonObject { ["message"] = msg, ["type"] = codice == 401 ? "authentication_error" : codice >= 500 ? "server_error" : "invalid_request_error", ["code"] = codice },
    };

    static string Motivo(int c) => c switch
    {
        200 => "OK", 204 => "No Content", 400 => "Bad Request", 401 => "Unauthorized", 404 => "Not Found", 405 => "Method Not Allowed",
        413 => "Payload Too Large", 431 => "Request Header Fields Too Large", _ => "Internal Server Error",
    };

    static string Cors => "Access-Control-Allow-Headers: Authorization, Content-Type, x-api-key\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n";

    static async Task Invia(NetworkStream s, int codice, string tipo, byte[] corpo)
    {
        var testa = $"HTTP/1.1 {codice} {Motivo(codice)}\r\nContent-Type: {tipo}\r\nContent-Length: {corpo.Length}\r\n{Cors}Connection: close\r\n\r\n";
        await s.WriteAsync(Encoding.ASCII.GetBytes(testa));
        await s.WriteAsync(corpo);
        await s.FlushAsync();
    }

    static Task Json(NetworkStream s, int codice, JsonNode j) => Invia(s, codice, "application/json; charset=utf-8", Encoding.UTF8.GetBytes(j.ToJsonString()));

    string Aiuto() =>
        $"GgufServer · modello \"{nome}\" · motore {mot.Nome} · contesto {mot.Ctx} token\n\n" +
        "API compatibile OpenAI:\n  POST /v1/chat/completions   (messages, max_tokens, temperature, top_p, top_k, presence_penalty, frequency_penalty, seed, stop, stream, tools)\n" +
        "  POST /v1/completions        (prompt senza modello di chat)\n  GET  /v1/models\n  GET  /health\n\n" +
        "Esempio:\n  curl http://127.0.0.1:PORTA/v1/chat/completions -H \"Content-Type: application/json\" -d \"{\\\"messages\\\":[{\\\"role\\\":\\\"user\\\",\\\"content\\\":\\\"Ciao\\\"}]}\"\n";

    static void Log(string s) => Console.WriteLine($"[{DateTime.Now:HH:mm:ss}] {s}");

    // ---------------------------------------------------------------- completamento (chat o testo libero)
    async Task Completa(NetworkStream s, JsonObject j, bool chat)
    {
        int maxTok = Intero(j, "max_completion_tokens") ?? Intero(j, "max_tokens") ?? Intero(j, "n_predict") ?? maxDef;
        if (maxTok <= 0) maxTok = maxDef;
        float temp = Numero(j, "temperature") ?? tempDef;
        float topP = Numero(j, "top_p") ?? 0.8f; int topK = Intero(j, "top_k") ?? 20;
        int? seme = Intero(j, "seed");
        float presenza = Numero(j, "presence_penalty") ?? presenzaDef, frequenza = Numero(j, "frequency_penalty") ?? 0;
        bool stream = j["stream"] is JsonValue sv && sv.TryGetValue<bool>(out var sb) && sb;
        bool usoNelloStream = j["stream_options"]?["include_usage"] is JsonValue iu && iu.TryGetValue<bool>(out var ib) && ib;
        var stop = new List<string>();
        if (j["stop"] is JsonValue st1 && st1.TryGetValue<string>(out var s1) && s1 != "") stop.Add(s1);
        else if (j["stop"] is JsonArray sa) foreach (var x in sa) if (x?.ToString() is { Length: > 0 } t) stop.Add(t);
        bool pensa = pensaDef;
        if (j["chat_template_kwargs"]?["enable_thinking"] is JsonValue et && et.TryGetValue<bool>(out var eb)) pensa = eb;
        if (j["enable_thinking"] is JsonValue et2 && et2.TryGetValue<bool>(out var eb2)) pensa = eb2;

        string testo, inizioRisposta = "";
        // strumenti (tools): si passano al modello, salvo "tool_choice": "none"
        JsonArray? tools = chat && j["tools"] is JsonArray ta0 && ta0.Count > 0 && j["tool_choice"]?.ToString() != "none" ? ta0 : null;
        if (chat)
        {
            if (j["messages"] is not JsonArray msgs || msgs.Count == 0) throw new ErroreRichiesta(400, "manca 'messages'");
            (testo, inizioRisposta) = Modello(msgs, pensa, tools);
        }
        else
        {
            var p = j["prompt"];
            testo = p is JsonArray pa ? string.Concat(pa.Select(x => x?.ToString())) : p?.ToString() ?? throw new ErroreRichiesta(400, "manca 'prompt'");
        }

        int nStrumenti = j["tools"] is JsonArray ta ? ta.Count : 0;
        Log($"richiesta: {(chat ? $"{(j["messages"] as JsonArray)?.Count} messaggi" : "testo libero")} · max_tokens {maxTok} · temperatura {temp:0.##}" +
            (stream ? " · stream" : "") + (pensa ? " · ragionamento" : "") +
            (presenza != 0 ? $" · presence {presenza:0.##}" : "") + (frequenza != 0 ? $" · frequency {frequenza:0.##}" : "") +
            (nStrumenti > 0 ? $" · {nStrumenti} strumenti" + (tools == null ? " (tool_choice none)" : "") : ""));
        string id = (chat ? "chatcmpl-" : "cmpl-") + Guid.NewGuid().ToString("N")[..24];
        long ora = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        string oggetto = chat ? "chat.completion" : "text_completion";

        var voce = new Voce();
        lock (lkReg) { registro.Add(voce); if (registro.Count > 100) registro.RemoveAt(0); }
        Interlocked.Increment(ref inCoda);
        if (turno.CurrentCount == 0) Log($"richiesta in attesa (il modello sta rispondendo a un'altra; in coda {inCoda - 1})");
        await turno.WaitAsync();
        Interlocked.Decrement(ref inCoda);
        voce.Stato = "in corso"; attuale = voce;
        // mentre il modello legge la domanda (può durare minuti) mando ogni 10 s un segnale "sono vivo":
        // altrimenti i programmi che chiamano (pi, Open WebUI...) chiudono per timeout
        var lk = new object(); bool finito = false, testaInviata = false, chiuso = false;
        void Scrivi(string t) { lock (lk) { if (chiuso) throw new IOException("chiuso"); var b = Encoding.UTF8.GetBytes(t); s.Write(b); s.Flush(); } }
        void Testa(string tipo) { Scrivi($"HTTP/1.1 200 OK\r\nContent-Type: {tipo}\r\nCache-Control: no-cache\r\n{Cors}Connection: close\r\n\r\n"); testaInviata = true; }
        var vivo = Task.Run(async () =>
        {
            while (true)
            {
                await Task.Delay(10_000);
                lock (lk)
                {
                    if (finito) return;
                    try
                    {
                        if (stream) Scrivi(": attendi, il modello sta lavorando\n\n");
                        else { if (!testaInviata) Testa("application/json; charset=utf-8"); Scrivi(" "); }   // spazi prima del JSON: sono validi
                    }
                    catch { chiuso = true; return; }
                }
            }
        });
        try
        {
            if (stream)
            {
                Testa("text/event-stream; charset=utf-8");
                if (chat) Scrivi(Ev(Pezzo(id, ora, chat, new JsonObject { ["role"] = "assistant", ["content"] = "" }, null)));
                if (!chat && inizioRisposta != "") Scrivi(Ev(Pezzo(id, ora, chat, null, null, inizioRisposta)));
                Risultato r;
                // con gli strumenti il testo si manda subito solo finché non comincia una chiamata (<tool_call>): quella si manda intera alla fine
                var tutto = new StringBuilder(); int mandati = 0, mandatiRag = 0; bool fermo = false;
                // chat: il ragionamento (<think>...</think>) va in "reasoning_content", la risposta in "content" (come llama.cpp)
                string Separa(string u, bool finito)
                {
                    if (!chat) return u;
                    var (rag, cont) = Dividi(u, inizioRisposta != "", finito);
                    if (rag.Length > mandatiRag)
                    {
                        Scrivi(Ev(Pezzo(id, ora, chat, new JsonObject { ["reasoning_content"] = rag[mandatiRag..] }, null)));
                        mandatiRag = rag.Length;
                    }
                    return cont;
                }
                void Manda(string pezzo)
                {
                    var t = chat ? Pezzo(id, ora, chat, new JsonObject { ["content"] = pezzo }, null) : Pezzo(id, ora, chat, null, null, pezzo);
                    Scrivi(Ev(t));   // se chi chiama ha chiuso, qui esce un errore e la generazione si ferma
                }
                try
                {
                    r = await Task.Run(() => mot.Genera(testo, maxTok, temp, topP, topK, seme, stop, pezzo =>
                    {
                        tutto.Append(pezzo);
                        string u = Separa(tutto.ToString(), false);
                        if (tools == null) { if (u.Length > mandati) { Manda(u[mandati..]); mandati = u.Length; } return; }
                        if (fermo) return;
                        int k = Strumenti.Inizio(u), lim = u.Length;
                        if (k >= 0) { lim = k; fermo = true; }
                        else
                        {
                            int lt = u.LastIndexOf('<');   // forse è l'inizio di "<tool_call>": aspetto il resto
                            if (lt >= mandati && Strumenti.Segni.Any(x => x.StartsWith(u[lt..], StringComparison.Ordinal))) lim = lt;
                        }
                        if (lim > mandati) { Manda(u[mandati..lim]); mandati = lim; }
                    }, () => chiuso, presenza, frequenza));
                }
                catch (ErroreRichiesta ex)
                {
                    Log($"POST errore: {ex.Message}"); voce.Stato = "errore";
                    Scrivi(Ev(Errore(ex.Message, ex.Codice))); Scrivi("data: [DONE]\n\n");
                    return;
                }
                string fineS = r.Fine;
                string finale = Separa(r.Testo, true);
                if (tools == null) { if (finale.Length > mandati) Manda(finale[mandati..]); }
                else
                {
                    var (cont, calls) = Strumenti.Estrai(finale, tools);
                    string resto = calls == null ? finale : cont;
                    if (calls != null && Ripetizioni.DaBloccare(j["messages"] as JsonArray, calls, maxRipeti))
                    {
                        Log($"chiamata bloccata: era la {maxRipeti}ª uguale di fila: " + string.Join(", ", calls.Select(c => $"{c?["function"]?["name"]}({Corto(c?["function"]?["arguments"]?.ToString() ?? "")})")));
                        resto = (resto.Length > 0 ? resto + "\n\n" : "") + Ripetizioni.Avviso(calls, maxRipeti); calls = null; fineS = "stop";
                    }
                    if (resto.Length > mandati) Manda(resto[mandati..]);
                    if (calls != null)
                    {
                        for (int i = 0; i < calls.Count; i++) calls[i]!["index"] = i;
                        Scrivi(Ev(Pezzo(id, ora, chat, new JsonObject { ["tool_calls"] = calls }, null)));
                        fineS = "tool_calls"; Chiamate(calls);
                    }
                }
                Scrivi(Ev(Pezzo(id, ora, chat, chat ? new JsonObject() : null, fineS)));
                if (usoNelloStream)
                    Scrivi(Ev(new JsonObject { ["id"] = id, ["object"] = oggetto + ".chunk", ["created"] = ora, ["model"] = nome, ["choices"] = new JsonArray(), ["usage"] = Uso(r) }));
                Scrivi("data: [DONE]\n\n");
                Fatto(r);
            }
            else
            {
                Risultato r;
                try { r = await Task.Run(() => mot.Genera(testo, maxTok, temp, topP, topK, seme, stop, null, () => chiuso, presenza, frequenza)); }
                catch (ErroreRichiesta ex)
                {
                    lock (lk) finito = true; voce.Stato = "errore";
                    if (!testaInviata) throw;
                    Log($"POST errore: {ex.Message}");
                    Scrivi(Errore(ex.Message, ex.Codice).ToJsonString());
                    return;
                }
                JsonObject scelta;
                if (chat)
                {
                    var (rag, testoR) = Dividi(r.Testo, inizioRisposta != "", true);
                    var (cont, calls) = tools != null ? Strumenti.Estrai(testoR, tools) : (testoR, null);
                    if (calls != null && Ripetizioni.DaBloccare(j["messages"] as JsonArray, calls, maxRipeti))
                    {
                        Log($"chiamata bloccata: era la {maxRipeti}ª uguale di fila: " + string.Join(", ", calls.Select(c => $"{c?["function"]?["name"]}({Corto(c?["function"]?["arguments"]?.ToString() ?? "")})")));
                        cont = (cont.Length > 0 ? cont + "\n\n" : "") + Ripetizioni.Avviso(calls, maxRipeti); calls = null;
                    }
                    var msg = new JsonObject { ["role"] = "assistant", ["content"] = calls != null && cont == "" ? null : cont };
                    if (rag != "") msg["reasoning_content"] = rag;
                    if (calls != null) { msg["tool_calls"] = calls; Chiamate(calls); }
                    scelta = new JsonObject { ["index"] = 0, ["message"] = msg, ["finish_reason"] = calls != null ? "tool_calls" : r.Fine };
                }
                else scelta = new JsonObject { ["index"] = 0, ["text"] = r.Testo, ["finish_reason"] = r.Fine };
                var risposta = new JsonObject
                {
                    ["id"] = id, ["object"] = oggetto, ["created"] = ora, ["model"] = nome,
                    ["choices"] = new JsonArray(scelta), ["usage"] = Uso(r),
                };
                lock (lk)
                {
                    finito = true;
                    if (testaInviata) Scrivi(risposta.ToJsonString());
                }
                if (!testaInviata) await Json(s, 200, risposta);
                Fatto(r);
            }
        }
        catch (ErroreRichiesta) { voce.Stato = "errore"; throw; }
        catch (Exception ex) when (ex is IOException || ex.InnerException is IOException || ex is ObjectDisposedException)
        {
            Log("chi chiamava ha chiuso la connessione: risposta interrotta");
        }
        finally
        {
            lock (lk) finito = true;
            if (voce.Stato == "in corso") voce.Stato = "interrotta";
            attuale = null; turno.Release();
        }
    }

    static string Ev(JsonNode j) => "data: " + j.ToJsonString() + "\n\n";

    JsonObject Pezzo(string id, long ora, bool chat, JsonObject? delta, string? fine, string? testo = null)
    {
        var c = new JsonObject { ["index"] = 0 };
        if (chat) c["delta"] = delta ?? new JsonObject(); else c["text"] = testo ?? "";
        c["finish_reason"] = fine;
        return new JsonObject { ["id"] = id, ["object"] = chat ? "chat.completion.chunk" : "text_completion", ["created"] = ora, ["model"] = nome, ["choices"] = new JsonArray(c) };
    }

    static async Task Evento(NetworkStream s, JsonNode j)
    {
        await s.WriteAsync(Encoding.UTF8.GetBytes("data: " + j.ToJsonString() + "\n\n"));
        await s.FlushAsync();
    }

    void Chiamate(JsonArray calls)
    {
        if (attuale != null) attuale.Strumenti = calls.Count;
        Log("chiamate agli strumenti: " + string.Join(", ", calls.Select(c => $"{c?["function"]?["name"]}({Corto(c?["function"]?["arguments"]?.ToString() ?? "")})")));
    }

    static string Corto(string s) { s = s.Replace("\n", " ").Replace('\n', ' '); return s.Length > 80 ? s[..80] + "…" : s; }

    static JsonObject Uso(Risultato r) => new() { ["prompt_tokens"] = r.TokPrompt, ["completion_tokens"] = r.TokGen, ["total_tokens"] = r.TokPrompt + r.TokGen };

    void Fatto(Risultato r)
    {
        if (attuale is Voce v)
        {
            v.Prompt = r.TokPrompt; v.Riusati = r.TokRiusati; v.Uscita = r.TokGen; v.SecLettura = r.SecPrompt; v.SecScrittura = r.SecGen;
            v.Stato = v.Strumenti > 0 ? "strumenti" : "fatta";
        }
        int nuovi = r.TokPrompt - r.TokRiusati;   // la velocità del prompt conta solo i token letti davvero
        Log($"prompt {r.TokPrompt} token ({r.TokRiusati} già in memoria) in {r.SecPrompt:N1} s" +
            (nuovi > 0 && r.SecPrompt > 0 ? $" ({nuovi / r.SecPrompt:N1} token/s)" : "") + $" · risposta {r.TokGen} token in {r.SecGen:N1} s" +
            (r.TokGen > 0 && r.SecGen > 0 ? $" = {r.SecGen / r.TokGen:N2} s/token ({r.TokGen / r.SecGen:N1} token/s)" : "") + $" · fine: {r.Fine}");
    }

    /// Numeri per il monitor: modello, contesto occupato, fase in corso, medie e ultime richieste.
    JsonObject Stato()
    {
        Voce[] tutte; lock (lkReg) tutte = registro.ToArray();
        var fatte = tutte.Where(v => v.Stato is "fatta" or "strumenti").ToArray();
        double Tps(int n, double sec) => sec > 0 && n > 0 ? Math.Round(n / sec, 1) : 0;
        var scr = fatte.Where(v => v.Uscita > 1 && v.SecScrittura > 0).Select(v => v.Uscita / v.SecScrittura).ToArray();
        var let = fatte.Where(v => v.Prompt - v.Riusati > 0 && v.SecLettura > 0).Select(v => (v.Prompt - v.Riusati) / v.SecLettura).ToArray();
        long sp = fatte.Sum(v => (long)v.Prompt), sr = fatte.Sum(v => (long)v.Riusati);
        var o = new JsonObject
        {
            ["modello"] = nome, ["motore"] = mot.Nome, ["arch"] = mot.Arch, ["ctx"] = mot.Ctx, ["occupati"] = mot.Occupati,
            ["fase"] = mot.Fase, ["inCoda"] = inCoda,
            ["lettura"] = new JsonObject { ["fatti"] = mot.LetturaFatti, ["tot"] = mot.LetturaTot, ["tps"] = Tps(mot.LetturaFatti, mot.SecLettura) },
            ["scrittura"] = new JsonObject { ["fatti"] = mot.Scritti, ["tps"] = Tps(mot.Scritti, mot.SecScrittura) },
            ["avvio"] = avvio.ToString("HH:mm"), ["richieste"] = tutte.Length,
            ["mediaScrittura"] = Tps((int)fatte.Sum(v => (long)v.Uscita), fatte.Sum(v => v.SecScrittura)),
            ["mediaLettura"] = Tps((int)fatte.Sum(v => (long)(v.Prompt - v.Riusati)), fatte.Sum(v => v.SecLettura)),
            ["minScrittura"] = scr.Length > 0 ? Math.Round(scr.Min(), 1) : 0, ["maxScrittura"] = scr.Length > 0 ? Math.Round(scr.Max(), 1) : 0,
            ["minLettura"] = let.Length > 0 ? Math.Round(let.Min(), 1) : 0, ["maxLettura"] = let.Length > 0 ? Math.Round(let.Max(), 1) : 0,
            ["mediaIn"] = fatte.Length > 0 ? Math.Round(fatte.Average(v => v.Prompt), 0) : 0,
            ["mediaOut"] = fatte.Length > 0 ? Math.Round(fatte.Average(v => v.Uscita), 0) : 0,
            ["riuso"] = sp > 0 ? Math.Round(100.0 * sr / sp, 0) : 0,
        };
        var u = new JsonArray();
        foreach (var v in tutte.Reverse().Take(20))
            u.Add(new JsonObject
            {
                ["ora"] = v.Ora.ToString("HH:mm:ss"), ["stato"] = v.Stato, ["prompt"] = v.Prompt, ["riusati"] = v.Riusati, ["uscita"] = v.Uscita,
                ["strumenti"] = v.Strumenti, ["lettura"] = Tps(v.Prompt - v.Riusati, v.SecLettura), ["scrittura"] = Tps(v.Uscita, v.SecScrittura),
                ["secondi"] = Math.Round(v.SecLettura + v.SecScrittura, 1),
            });
        o["ultime"] = u;
        return o;
    }

    // trasforma i messaggi nel formato di chat di Qwen (<|im_start|>ruolo ... <|im_end|>)
    (string, string) Modello(JsonArray msgs, bool pensa, JsonArray? tools)
    {
        var sb = new StringBuilder();
        string senza = mot.SuffissoRisposta(false), con = mot.SuffissoRisposta(true);
        int da = 0;
        if (tools != null)
        {
            // gli strumenti vanno nel messaggio di sistema (insieme a quello del programma che chiama, se c'è)
            string? sys = null;
            if (msgs[0]?["role"]?.ToString() is "system" or "developer") { sys = Contenuto(msgs[0]?["content"]); da = 1; }
            sb.Append("<|im_start|>system\n").Append(Strumenti.Sistema(tools, sys, mot.StrumentiXml)).Append("<|im_end|>\n");
        }
        bool inRisposte = false;   // i risultati degli strumenti uno dopo l'altro stanno in un solo blocco "user"
        for (int i = da; i < msgs.Count; i++)
        {
            var m = msgs[i];
            string ruolo = m?["role"]?.ToString() ?? "user";
            string c = Contenuto(m?["content"]);
            if (ruolo == "tool" || ruolo == "function")
            {
                sb.Append(inRisposte ? "\n" : "<|im_start|>user\n").Append("<tool_response>\n").Append(c).Append("\n</tool_response>");
                inRisposte = true; continue;
            }
            if (inRisposte) { sb.Append("<|im_end|>\n"); inRisposte = false; }
            if (ruolo == "developer") ruolo = "system";
            if (ruolo is not ("system" or "user" or "assistant")) ruolo = "user";
            if (ruolo == "assistant")
            {
                if (m?["tool_calls"] is JsonArray tc && tc.Count > 0) c = Strumenti.Chiamate(c, tc, mot.StrumentiXml);
                // ragionamento rimandato da chi chiama (reasoning_content): si rimette com'era, così la memoria si riusa
                if (m?["reasoning_content"] is JsonValue rv && rv.TryGetValue<string>(out var rc) && rc != "" && !c.StartsWith("<think>"))
                    c = (con.StartsWith("<think>") ? con : "<think>") + rc + "</think>" + c;
                // le risposte precedenti si rimettono come le aveva scritte il modello, così la memoria si riusa
                string pre = c.StartsWith("<think>") ? "" : senza;
                sb.Append("<|im_start|>assistant\n").Append(pre).Append(c).Append("<|im_end|>\n");
            }
            else sb.Append("<|im_start|>").Append(ruolo).Append('\n').Append(c).Append("<|im_end|>\n");
        }
        if (inRisposte) sb.Append("<|im_end|>\n");
        string suff = pensa ? con : senza;
        sb.Append("<|im_start|>assistant\n").Append(suff);
        // con il ragionamento acceso la risposta parte già dentro <think>: lo rimando a chi chiama così vede il blocco completo
        string inizio = pensa && suff.StartsWith("<think>") ? suff : "";
        return (sb.ToString(), inizio);
    }

    /// Divide il testo scritto dal modello in ragionamento e risposta. aperto: la risposta parte già dentro <think>.
    /// Se non è finito tiene indietro la coda che potrebbe essere l'inizio di un tag.
    static (string rag, string cont) Dividi(string u, bool aperto, bool finito)
    {
        int da = 0;
        if (!aperto)
        {
            int s = 0; while (s < u.Length && char.IsWhiteSpace(u[s])) s++;
            string resto = u[s..];
            if (resto.StartsWith("<think>", StringComparison.Ordinal)) da = s + 7;
            else if (!finito && "<think>".StartsWith(resto, StringComparison.Ordinal)) return ("", "");
            else return ("", u);
        }
        int k = u.IndexOf("</think>", da, StringComparison.Ordinal);
        if (k >= 0) return (u[da..k], u[(k + 8)..]);
        string r = u[da..];
        if (!finito)
            for (int n = Math.Min(7, r.Length); n > 0; n--)
                if (r.EndsWith("</think>"[..n], StringComparison.Ordinal)) { r = r[..^n]; break; }
        return (r, "");
    }

    static string Contenuto(JsonNode? c)
    {
        if (c == null) return "";
        if (c is JsonArray a)
            return string.Join("\n", a.Select(p => p is JsonObject po ? (po["text"]?.ToString() ?? "") : p?.ToString() ?? "").Where(t => t != ""));
        return c.ToString();
    }

    static int? Intero(JsonObject j, string k) => j[k] is JsonValue v && v.TryGetValue<double>(out var d) ? (int)d : null;
    static float? Numero(JsonObject j, string k) => j[k] is JsonValue v && v.TryGetValue<double>(out var d) ? (float)d : null;
}
