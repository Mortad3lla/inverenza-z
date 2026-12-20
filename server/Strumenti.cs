// Strumenti.cs — chiamate agli strumenti (tools / function calling) nel formato dei modelli Qwen.
// Qwen3: dentro <tool_call> c'è un JSON {"name": ..., "arguments": {...}}.
// Qwen3.5 / Coder: dentro <tool_call> c'è <function=nome> con un <parameter=chiave>valore</parameter> per argomento.
// Il formato da insegnare al modello lo sceglie Motore dal chat_template del GGUF; in lettura si accettano tutti e due.
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

static class Strumenti
{
    public static readonly string[] Segni = { "<tool_call>", "<function=" };

    static readonly JsonSerializerOptions Opz = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };
    static string J(JsonNode? n) => n?.ToJsonString(Opz) ?? "null";

    /// Testo del messaggio di sistema: istruzioni del programma che chiama + elenco degli strumenti.
    public static string Sistema(JsonArray tools, string? sys, bool xml)
    {
        var sb = new StringBuilder();
        if (!string.IsNullOrWhiteSpace(sys)) sb.Append(sys.TrimEnd()).Append("\n\n");
        if (!xml)
        {
            sb.Append("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n")
              .Append("You are provided with function signatures within <tools></tools> XML tags:\n<tools>");
            foreach (var t in tools) sb.Append('\n').Append(J(t));
            sb.Append("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n")
              .Append("<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
        }
        else
        {
            sb.Append("# Tools\n\nYou have access to the following functions:\n\n<tools>");
            foreach (var t in tools) sb.Append('\n').Append(J(t));
            sb.Append("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n")
              .Append("<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n")
              .Append("<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n")
              .Append("<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n")
              .Append("- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n")
              .Append("- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
        }
        return sb.ToString();
    }

    /// Le chiamate di una risposta precedente, riscritte come le avrebbe scritte il modello.
    public static string Chiamate(string contenuto, JsonArray calls, bool xml)
    {
        var sb = new StringBuilder(contenuto.TrimEnd());
        bool primo = true;
        foreach (var c in calls)
        {
            var f = c?["function"] ?? c;
            string nome = f?["name"]?.ToString() ?? "";
            JsonNode? args = f?["arguments"];
            if (args is JsonValue av && av.TryGetValue<string>(out var astr))
                try { args = JsonNode.Parse(astr); } catch { args = new JsonObject(); }
            args ??= new JsonObject();
            if (sb.Length > 0) sb.Append(xml ? (primo ? "\n\n" : "\n") : "\n");
            primo = false;
            if (!xml) sb.Append("<tool_call>\n{\"name\": ").Append(J(JsonValue.Create(nome))).Append(", \"arguments\": ").Append(J(args)).Append("}\n</tool_call>");
            else
            {
                sb.Append("<tool_call>\n<function=").Append(nome).Append(">\n");
                if (args is JsonObject ao)
                    foreach (var kv in ao)
                        sb.Append("<parameter=").Append(kv.Key).Append(">\n")
                          .Append(kv.Value is JsonValue v && v.TryGetValue<string>(out var vs) ? vs : J(kv.Value)).Append("\n</parameter>\n");
                sb.Append("</function>\n</tool_call>");
            }
        }
        return sb.ToString();
    }

    /// Dove comincia la prima chiamata nel testo generato (dopo l'eventuale ragionamento), -1 se non c'è.
    public static int Inizio(string t)
    {
        int da = t.LastIndexOf("</think>", StringComparison.Ordinal);
        da = da < 0 ? 0 : da + 8;
        int k = -1;
        foreach (var s in Segni) { int i = t.IndexOf(s, da, StringComparison.Ordinal); if (i >= 0 && (k < 0 || i < k)) k = i; }
        return k;
    }

    /// Separa il testo normale dalle chiamate. Se nessuna chiamata si legge bene restituisce null e il testo resta com'è.
    public static (string contenuto, JsonArray? chiamate) Estrai(string t, JsonArray tools)
    {
        int k = Inizio(t);
        if (k < 0) return (t, null);
        string coda = t[k..];
        var blocchi = new List<string>();
        if (coda.StartsWith("<tool_call>"))
            foreach (Match m in Regex.Matches(coda, @"<tool_call>(.*?)(?:</tool_call>|$)", RegexOptions.Singleline)) blocchi.Add(m.Groups[1].Value.Trim());
        else blocchi.Add(coda.Trim());   // <function=...> senza <tool_call> intorno
        var res = new JsonArray();
        foreach (var b in blocchi)
        {
            JsonObject? chiamata = null;
            if (b.StartsWith('{'))
            {
                try
                {
                    var o = JsonNode.Parse(b) as JsonObject;
                    string? nome = o?["name"]?.ToString();
                    if (nome != null)
                    {
                        var a = o!["arguments"] ?? o["parameters"];
                        string args = a is JsonValue av && av.TryGetValue<string>(out var s) ? s : J(a ?? new JsonObject());
                        chiamata = Nuova(nome, args);
                    }
                }
                catch { }
            }
            else
            {
                foreach (Match f in Regex.Matches(b, @"<function=([^>\n]+)>(.*?)(?:</function>|$)", RegexOptions.Singleline))
                {
                    string nome = f.Groups[1].Value.Trim();
                    var args = new JsonObject();
                    foreach (Match p in Regex.Matches(f.Groups[2].Value, @"<parameter=([^>\n]+)>\n?(.*?)\n?(?:</parameter>|(?=<parameter=)|$)", RegexOptions.Singleline))
                        args[p.Groups[1].Value.Trim()] = Valore(p.Groups[2].Value, Tipo(tools, nome, p.Groups[1].Value.Trim()));
                    res.Add(Nuova(nome, J(args)));
                }
                continue;
            }
            if (chiamata != null) res.Add(chiamata);
        }
        if (res.Count == 0) return (t, null);
        return (t[..k].TrimEnd(), res);
    }

    static JsonObject Nuova(string nome, string args) => new()
    {
        ["id"] = "call_" + Guid.NewGuid().ToString("N")[..24], ["type"] = "function",
        ["function"] = new JsonObject { ["name"] = nome, ["arguments"] = args },
    };

    static string? Tipo(JsonArray tools, string nome, string par)
    {
        foreach (var t in tools)
        {
            var f = t?["function"] ?? t;
            if (f?["name"]?.ToString() != nome) continue;
            var ty = f?["parameters"]?["properties"]?[par]?["type"];
            return ty is JsonArray ta ? ta.FirstOrDefault(x => x?.ToString() != "null")?.ToString() : ty?.ToString();
        }
        return null;
    }

    static JsonNode? Valore(string v, string? tipo)
    {
        if (tipo == "string") return JsonValue.Create(v);
        string s = v.Trim();
        if (tipo != null || s.StartsWith('{') || s.StartsWith('[') || s is "true" or "false" or "null" || double.TryParse(s, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out _))
            try { return JsonNode.Parse(s); } catch { }
        return JsonValue.Create(v);
    }
}
