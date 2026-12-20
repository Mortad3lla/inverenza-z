// Motore.cs — carica il motore giusto (le .dll già compilate di GgufChat*) e genera il testo.
// La .dll del motore si apre in un contesto separato (i motori hanno classi con lo stesso nome); da lì in poi si parla
// con il motore solo attraverso le interfacce di comune/contratto/IMotore.cs (IFabbricaMotore, IMotore).
// Memoria tra le richieste: i token già calcolati restano; se la nuova richiesta comincia allo stesso modo
// (la solita conversazione che si allunga) si calcola solo la parte nuova.
using System.Diagnostics;
using System.Reflection;
using InverenzaZ;
using System.Runtime.Loader;
using System.Text;
using System.Text.RegularExpressions;

record Risultato(string Testo, string Fine, int TokPrompt, int TokRiusati, int TokGen, double SecPrompt, double SecGen);

sealed class Motore
{
    public string Nome = "", Arch = "";
    public bool StrumentiXml;
    // stato in diretta per il monitor (/stato): fase, avanzamento della lettura e della scrittura
    public volatile string Fase = "pronto";
    public volatile int LetturaTot, LetturaFatti, Scritti;
    public double SecLettura, SecScrittura;
    public int Occupati => cache.Count;   // chiamate agli strumenti in formato XML (<function=...>, Qwen3.5/Coder) invece di JSON (Qwen3)
    public int Ctx;
    IMotore m = null!;
    int idPensaInizio = -1, idPensaFine = -1;   // token <think> e </think>: si scrivono sempre come testo (se sono "di controllo" il motore li scriverebbe vuoti)
    readonly List<float[]> statoRicorrente = new();     // DeltaNet: stato che non si può "riavvolgere", si azzera e si ricalcola
    bool Ricorrente => statoRicorrente.Count > 0;
    readonly List<int> cache = new();                   // token già passati nel modello (posizioni 0..n-1)
    float[]? logitsFine;                                 // previsione dopo l'ultimo token della cache
    // fotografia dello stato DeltaNet alla fine dell'ultima domanda: "rigenera" o risposte riscritte non ricalcolano tutto
    List<int>? fotoTok; float[][]? fotoStato; float[]? fotoLogits;
    readonly Random rnd = new();

    static readonly string[] Tutti = { "GgufChat", "GgufChatQ", "GgufChatGPU", "GgufChatQGPU", "GgufChat35", "GgufChat35GPU", "GgufChatQwen4", "GgufChatQwen4GPU" };

    // ================================================================= scelta e caricamento
    public static Motore Apri(string path, int ctx, List<string> extra, bool soloCpu, double vram, string? scelto)
    {
        var info = Gguf.Info(path);
        Console.WriteLine($"Modello: {Path.GetFileName(path)} · architettura {info.Arch} · {info.GB:N1} GB" +
                          (info.Parti > 1 ? $" in {info.Parti} parti" : "") + (info.Compresso ? " · compresso .ggufz" : "") + (info.Bf16 ? " · BF16" : ""));
        var mot = new Motore { Arch = info.Arch, StrumentiXml = info.Template.Contains("<function=") || (info.Template == "" && info.Arch != "qwen3") };
        IFabbricaMotore? f = null; bool gpu = false; string nome;

        if (scelto != null)
        {
            nome = Tutti.FirstOrDefault(x => x.Equals(scelto, StringComparison.OrdinalIgnoreCase))
                   ?? throw new Exception($"motore '{scelto}' sconosciuto. Possibili: {string.Join(", ", Tutti)}");
            f = Fabbrica(nome);
            if (nome.EndsWith("GPU") && !soloCpu) gpu = ApriGpu(f) != null;
        }
        else
        {
            switch (info.Arch)
            {
                case "qwen3":
                    nome = "GgufChatQ";
                    if (!soloCpu && info.Parti == 1)
                    {
                        // BF16 e .ggufz → GgufChatGPU (come prima); quantizzati → GgufChatQGPU; se GgufChatGPU manca anche BF16/.ggufz vanno a GgufChatQGPU
                        string? ng = (info.Bf16 || info.Compresso) && Trova("GgufChatGPU") != null ? "GgufChatGPU"
                                   : Trova("GgufChatQGPU") != null ? "GgufChatQGPU" : null;
                        if (ng != null)
                        {
                            var fg = Fabbrica(ng);
                            if (ApriGpu(fg) is long libera)
                            {
                                long serve = new FileInfo(path).Length * 9 / 10;
                                if (libera >= serve) { nome = ng; f = fg; gpu = true; }
                                else Console.WriteLine($"VRAM libera {libera / 1073741824.0:N1} GB: non basta per tenere tutto il modello sulla GPU → uso la CPU (GgufChatQ).");
                            }
                        }
                    }
                    break;
                case "qwen35":
                    nome = "GgufChat35";
                    if (!soloCpu && Trova("GgufChat35GPU") != null)
                    {
                        var fg = Fabbrica("GgufChat35GPU");
                        if (ApriGpu(fg) != null) { nome = "GgufChat35GPU"; f = fg; gpu = true; }
                    }
                    break;
                case "qwen4exp":
                    // GgufChatQwen4 legge solo i .gguf; GgufChatQwen4GPU legge anche i .ggufz e senza GPU va sulla CPU
                    nome = info.ParteZ || !soloCpu ? "GgufChatQwen4GPU" : "GgufChatQwen4";
                    if (nome == "GgufChatQwen4GPU" && Trova(nome) == null && !info.ParteZ) nome = "GgufChatQwen4";
                    if (nome == "GgufChatQwen4GPU")
                    {
                        f = Fabbrica(nome);
                        if (!soloCpu) gpu = ApriGpu(f) != null;
                        if (!gpu && !info.ParteZ && Trova("GgufChatQwen4") != null) { nome = "GgufChatQwen4"; f = null; }
                    }
                    break;
                default:
                    throw new Exception($"architettura '{info.Arch}' non supportata: vanno qwen3 (Qwen3), qwen35 (Qwen3.5/3.6/3.8), qwen4exp (Qwen4-35B-A3B)");
            }
            f ??= Fabbrica(nome);
        }
        mot.Nome = nome + (gpu ? " (GPU + CPU)" : nome.EndsWith("GPU") ? " (solo CPU)" : "");
        if (extra.Count > 0 && !nome.StartsWith("GgufChatQwen4")) Console.WriteLine("--engram vale solo per Qwen4: lo ignoro.");
        Console.WriteLine($"Motore: {mot.Nome} · chiamate agli strumenti in formato {(mot.StrumentiXml ? "XML <function=...>" : "JSON")}");

        var sw = Stopwatch.StartNew();
        mot.m = f.Carica(path, ctx, extra, vram);
        Console.WriteLine($"Caricato in {sw.Elapsed.TotalSeconds:N0} s.");
        mot.Ctx = mot.m.Ctx > 0 ? mot.m.Ctx : ctx;
        if (mot.m.Codifica("<think>") is { Count: 1 } ti) mot.idPensaInizio = ti[0];
        if (mot.m.Codifica("</think>") is { Count: 1 } tf) mot.idPensaFine = tf[0];
        mot.statoRicorrente.AddRange(mot.m.StatoRicorrente);
        return mot;
    }

    static string? Trova(string nome)
    {
        // le .dll dei motori stanno nelle cartelle <Nome>_linux (vanno bene sia su Windows sia su Ubuntu)
        var d = new DirectoryInfo(AppContext.BaseDirectory);
        for (int su = 0; su < 5 && d != null; su++, d = d.Parent)
            foreach (var c in Cartelle(d.FullName, 3))
                if (Path.GetFileName(c) == nome + "_linux" && File.Exists(Path.Combine(c, nome + ".dll"))) return Path.Combine(c, nome + ".dll");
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
            if (n is "bin" or "obj" || n.StartsWith('.')) continue;
            foreach (var x in Cartelle(s, prof - 1)) yield return x;
        }
    }

    static readonly Dictionary<string, Assembly> caricati = new();
    static Assembly CaricaDll(string nome)
    {
        if (caricati.TryGetValue(nome, out var a)) return a;
        string dll = Trova(nome) ?? throw new Exception($"motore {nome} non trovato: serve la cartella {nome}_linux (con {nome}.dll) vicino a GgufServer, dentro inverenza-z");
        a = new AssemblyLoadContext(nome).LoadFromAssemblyPath(dll);
        return caricati[nome] = a;
    }

    /// La classe FabbricaMotore della .dll del motore (file PerServer.cs di ogni motore).
    static IFabbricaMotore Fabbrica(string nome)
    {
        var t = CaricaDll(nome).GetTypes().FirstOrDefault(t => typeof(IFabbricaMotore).IsAssignableFrom(t) && !t.IsAbstract)
                ?? throw new Exception($"{nome}.dll è di una versione vecchia (manca FabbricaMotore): ricompila tutto con build.bat o build.sh");
        return (IFabbricaMotore)Activator.CreateInstance(t)!;
    }

    static long? ApriGpu(IFabbricaMotore f)
    {
        long? libera = f.ApriGpu(out string? motivo);
        if (libera == null) Console.WriteLine("GPU NVIDIA non disponibile (" + motivo + ") → uso la CPU.");
        return libera;
    }

    // ================================================================= generazione
    public string SuffissoRisposta(bool pensa) => Arch switch
    {
        "qwen35" => pensa ? "<think>\n" : "<think>\n\n</think>\n\n",
        "qwen4exp" => pensa ? "<think>" : "<think></think>",
        _ => pensa ? "" : "<think>\n\n</think>\n\n",
    };

    /// Token del prompt per passata: lo dice il motore.
    int Blocco() => m.Blocco > 0 ? m.Blocco : 32;

    float[] Avanti(int[] t, int pos) => m.Avanti(t, pos);

    void Azzera() { foreach (var a in statoRicorrente) Array.Clear(a); cache.Clear(); logitsFine = null; }

    void Fotografa(List<int> toks, float[] logits)
    {
        fotoStato ??= statoRicorrente.Select(a => new float[a.Length]).ToArray();
        for (int i = 0; i < statoRicorrente.Count; i++) Array.Copy(statoRicorrente[i], fotoStato[i], statoRicorrente[i].Length);
        fotoTok = new List<int>(toks); fotoLogits = (float[])logits.Clone();
    }

    bool Ripristina(List<int> toks)
    {
        if (fotoTok == null || fotoStato == null || fotoLogits == null || fotoTok.Count > toks.Count) return false;
        for (int i = 0; i < fotoTok.Count; i++) if (fotoTok[i] != toks[i]) return false;
        for (int i = 0; i < statoRicorrente.Count; i++) Array.Copy(fotoStato[i], statoRicorrente[i], fotoStato[i].Length);
        cache.Clear(); cache.AddRange(fotoTok); logitsFine = (float[])fotoLogits.Clone();
        return true;
    }

    public Risultato Genera(string testo, int maxTok, float temp, float topP, int topK, int? seme, List<string> stop, Action<string>? emetti, Func<bool>? annullata = null,
                            float presenza = 0, float frequenza = 0)
    {
        var toks = m.Codifica(testo);
        if (toks.Count == 0) throw new ErroreRichiesta(400, "testo vuoto");
        if (toks.Count >= Ctx) throw new ErroreRichiesta(400, $"testo troppo lungo: {toks.Count} token, il contesto è {Ctx}. Accorcia la conversazione o riavvia il server con --ctx più grande.");
        var r = seme is int s ? new Random(s) : rnd;
        var sw = Stopwatch.StartNew();
        try {

        // quanto della richiesta è già nella memoria del modello
        int comune = 0;
        while (comune < cache.Count && comune < toks.Count && cache[comune] == toks[comune]) comune++;
        if (Ricorrente && comune < cache.Count)
        {
            // DeltaNet non si può riavvolgere: riparto dalla fotografia se la richiesta la contiene, altrimenti da zero
            if (Ripristina(toks)) comune = cache.Count; else { Azzera(); comune = 0; }
        }
        if (comune == toks.Count && !(comune == cache.Count && logitsFine != null))
        {
            if (Ricorrente) { Azzera(); comune = 0; } else comune--;   // serve almeno un token per avere la previsione
        }
        cache.RemoveRange(comune, cache.Count - comune);
        int riusati = comune;

        float[] logits = comune == toks.Count ? logitsFine! : Array.Empty<float>();
        Fase = "lettura"; LetturaTot = toks.Count - comune; LetturaFatti = 0; Scritti = 0; SecLettura = 0; SecScrittura = 0;
        try
        {
            var ultimoAvviso = Stopwatch.StartNew();
            if (toks.Count - comune > 64)
                Console.WriteLine($"[{DateTime.Now:HH:mm:ss}] leggo la domanda: {toks.Count - comune} token nuovi ({comune} già in memoria)...");
            int blocco = Blocco();
            for (int i = comune; i < toks.Count; i += blocco)
            {
                if (annullata?.Invoke() == true) throw new IOException("chi chiamava ha chiuso");
                var parte = toks.GetRange(i, Math.Min(blocco, toks.Count - i)).ToArray();
                logits = Avanti(parte, cache.Count); cache.AddRange(parte); logitsFine = logits;
                LetturaFatti = i + parte.Length - comune; SecLettura = sw.Elapsed.TotalSeconds;
                if (ultimoAvviso.Elapsed.TotalSeconds >= 15)
                {
                    int fatti = i + parte.Length - comune, tot = toks.Count - comune;
                    double vel = fatti / sw.Elapsed.TotalSeconds;
                    Console.WriteLine($"[{DateTime.Now:HH:mm:ss}]   {fatti}/{tot} token · {vel:N1} token/s · mancano circa {(tot - fatti) / Math.Max(vel, 0.01):N0} s");
                    ultimoAvviso.Restart();
                }
            }
        }
        catch (Exception ex) when (ex is not IOException) { if (Ricorrente) Azzera(); else { cache.Clear(); logitsFine = null; } throw; }
        if (Ricorrente) Fotografa(toks, logits);
        double secPrompt = sw.Elapsed.TotalSeconds;

        sw.Restart();
        Fase = "scrittura";
        m.AzzeraTokenizer();
        var uscita = new StringBuilder(); int inviato = 0, gen = 0; string motivo = "length";
        var usati = new Dictionary<int, int>();   // token già scritti in questa risposta, per presence/frequency_penalty
        int lungStop = stop.Count == 0 ? 0 : stop.Max(x => x.Length);
        try
        {
            while (true)
            {
                if (gen >= maxTok) { motivo = "length"; break; }
                if (annullata?.Invoke() == true) throw new IOException("chi chiamava ha chiuso");
                int id = Campiona(Penalita(logits, usati, presenza, frequenza), temp, topP, topK, r);
                usati[id] = usati.GetValueOrDefault(id) + 1;
                if (m.Fine.Contains(id)) { motivo = "stop"; break; }
                uscita.Append(id == idPensaInizio ? "<think>" : id == idPensaFine ? "</think>" : m.Decodifica(id));
                gen++;
                if (lungStop > 0)
                {
                    string u = uscita.ToString(); int trovato = -1;
                    foreach (var x in stop) { int k = u.IndexOf(x, Math.Max(0, inviato - x.Length), StringComparison.Ordinal); if (k >= 0 && (trovato < 0 || k < trovato)) trovato = k; }
                    if (trovato >= 0) { uscita.Length = trovato; motivo = "stop"; break; }
                    int puoi = uscita.Length - (lungStop - 1);
                    if (puoi > inviato) { emetti?.Invoke(uscita.ToString(inviato, puoi - inviato)); inviato = puoi; }
                }
                else if (uscita.Length > inviato) { emetti?.Invoke(uscita.ToString(inviato, uscita.Length - inviato)); inviato = uscita.Length; }
                if (cache.Count >= Ctx) { motivo = "length"; break; }
                if (gen >= maxTok) { motivo = "length"; break; }
                logits = Avanti(new[] { id }, cache.Count); cache.Add(id); logitsFine = logits;
                Scritti = gen; SecScrittura = sw.Elapsed.TotalSeconds;
            }
        }
        catch (Exception ex) when (ex is not ErroreRichiesta)
        {
            // chi chiamava ha chiuso o il motore ha dato errore: la memoria fin qui è valida solo se l'ultimo passo è finito
            if (ex is not IOException && ex.InnerException is not IOException) { if (Ricorrente) Azzera(); else { cache.Clear(); logitsFine = null; } }
            throw;
        }
        if (uscita.Length > inviato) emetti?.Invoke(uscita.ToString(inviato, uscita.Length - inviato));
        return new Risultato(uscita.ToString(), motivo, toks.Count, riusati, gen, secPrompt, sw.Elapsed.TotalSeconds);
        }
        finally { Fase = "pronto"; }
    }

    /// presence_penalty / frequency_penalty come le API OpenAI: a ogni token già scritto in questa risposta si toglie
    /// presenza (una volta) + frequenza × volte. Senza penalità (0, il default) i logit restano quelli del modello.
    static float[] Penalita(float[] lg, Dictionary<int, int> usati, float presenza, float frequenza)
    {
        if ((presenza == 0 && frequenza == 0) || usati.Count == 0) return lg;
        var c = (float[])lg.Clone();   // copia: i logit del modello restano intatti (servono per riusare la memoria)
        foreach (var (t, n) in usati) if ((uint)t < (uint)c.Length) c[t] -= presenza + frequenza * n;
        return c;
    }

    static int Campiona(float[] lg, float temp, float topP, int topK, Random rnd)
    {
        if (temp <= 0) { int b = 0; for (int i = 1; i < lg.Length; i++) if (lg[i] > lg[b]) b = i; return b; }
        int K = Math.Clamp(topK <= 0 ? 100 : topK, 1, lg.Length);
        if (topP <= 0 || topP > 1) topP = 1;
        var idx = new int[K]; var val = new float[K]; Array.Fill(val, float.NegativeInfinity);
        for (int i = 0; i < lg.Length; i++)
        {
            float v = lg[i]; if (v <= val[K - 1]) continue;
            int j = K - 1; while (j > 0 && val[j - 1] < v) { val[j] = val[j - 1]; idx[j] = idx[j - 1]; j--; }
            val[j] = v; idx[j] = i;
        }
        var p = new double[K]; double sum = 0;
        for (int i = 0; i < K; i++) { p[i] = Math.Exp((val[i] - val[0]) / temp); sum += p[i]; }
        int n = 0; double cum = 0;
        while (n < K) { cum += p[n] / sum; n++; if (cum >= topP) break; }
        double x = rnd.NextDouble() * cum, acc = 0;
        for (int i = 0; i < n; i++) { acc += p[i] / sum; if (x <= acc) return idx[i]; }
        return idx[n - 1];
    }
}
