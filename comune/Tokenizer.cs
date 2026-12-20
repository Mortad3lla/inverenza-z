// Tokenizer.cs — tokenizer BPE di Qwen (byte-level, come llama.cpp) per tutti i motori.
// Una sola copia: prima ce n'erano 8 in 3 versioni. Questa è quella di Qwen4, che le contiene tutte:
//   preTipo "qwen2"  (Qwen3)          → regex di Qwen2, merges dal file;
//   preTipo "qwen35" (Qwen3.5/3.6/3.8) → regex di Qwen3.5, merges dal file;
//   preTipo "qwen4"  (Qwen4)          → regex di Qwen3.5 + ignore_merges; senza merges nel file vale la regola di tiktoken.
using System.Text;
using System.Text.RegularExpressions;

// =====================================================================================================
sealed class Tokenizer
{
    readonly string[] toks; readonly int[] tipi;
    public bool Controllo(int id) => id >= 0 && id < tipi.Length && tipi[id] == 3;   // token di controllo (BOS, <|im_start|>...)
    readonly Dictionary<string, int> vocab = new(StringComparer.Ordinal), rank = new(StringComparer.Ordinal);
    readonly char[] b2u = new char[256]; readonly Dictionary<char, byte> u2b = new();
    readonly List<string> speciali;
    readonly Dictionary<string, int[]> cache = new(StringComparer.Ordinal);
    readonly Regex pre;
    const string RegexQwen2 = @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const string RegexQwen35 = @"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    Decoder dec = Encoding.UTF8.GetDecoder();

    readonly bool ignoraMerges, senzaMerges;

    /// preTipo "qwen4": stessa regex di Qwen3.5 e "ignore_merges" (se il pezzo intero è nel vocabolario si prende così).
    /// Senza merges nel file si usa la regola di tiktoken: la fusione con il token risultante più basso vince.
    /// Qwen3 (pre-tokenizer "qwen2"): come prima, quando ogni motore aveva la sua copia.
    public Tokenizer(string[] tokens, int[] tipi, string[] merges) : this(tokens, tipi, merges, "qwen2") { }

    public Tokenizer(string[] tokens, int[] tipi, string[]? merges, string preTipo)
    {
        pre = new Regex(preTipo == "qwen2" ? RegexQwen2 : RegexQwen35, RegexOptions.Compiled);
        ignoraMerges = preTipo == "qwen4"; senzaMerges = merges == null || merges.Length == 0;
        toks = tokens; this.tipi = tipi;
        for (int i = 0; i < tokens.Length; i++) vocab.TryAdd(tokens[i], i);
        if (merges != null) for (int i = 0; i < merges.Length; i++) rank.TryAdd(merges[i], i);
        var bs = new List<int>();
        for (int b = 33; b <= 126; b++) bs.Add(b);
        for (int b = 161; b <= 172; b++) bs.Add(b);
        for (int b = 174; b <= 255; b++) bs.Add(b);
        var cs = new List<int>(bs); int n = 0;
        for (int b = 0; b < 256; b++) if (!bs.Contains(b)) { bs.Add(b); cs.Add(256 + n++); }
        for (int i = 0; i < 256; i++) { b2u[bs[i]] = (char)cs[i]; u2b[(char)cs[i]] = (byte)bs[i]; }
        speciali = Enumerable.Range(0, tokens.Length).Where(i => tipi[i] == 3 || tipi[i] == 4)
                             .Select(i => tokens[i]).OrderByDescending(s => s.Length).ToList();
    }

    public int? Id(string s) => vocab.TryGetValue(s, out int i) ? i : null;
    public void Reset() => dec = Encoding.UTF8.GetDecoder();

    public List<int> Codifica(string testo)
    {
        var res = new List<int>(); int i = 0;
        while (i < testo.Length)
        {
            int best = -1; string? bs = null;
            foreach (var sp in speciali)
            {
                int j = testo.IndexOf(sp, i, StringComparison.Ordinal);
                if (j >= 0 && (best < 0 || j < best)) { best = j; bs = sp; }
            }
            int fine = best < 0 ? testo.Length : best;
            if (fine > i) Normale(testo[i..fine], res);
            if (best < 0) break;
            res.Add(vocab[bs!]); i = best + bs!.Length;
        }
        return res;
    }

    void Normale(string s, List<int> res)
    {
        foreach (Match m in pre.Matches(s))
        {
            if (!cache.TryGetValue(m.Value, out var ids))
            {
                var map = new string(Encoding.UTF8.GetBytes(m.Value).Select(b => b2u[b]).ToArray());
                if (ignoraMerges && vocab.TryGetValue(map, out int intero)) { ids = new[] { intero }; cache[m.Value] = ids; res.AddRange(ids); continue; }
                var w = map.Select(c => c.ToString()).ToList();
                while (w.Count > 1)
                {
                    int bestR = int.MaxValue, bi = -1;
                    for (int j = 0; j < w.Count - 1; j++)
                        if ((senzaMerges ? vocab.TryGetValue(w[j] + w[j + 1], out int r) : rank.TryGetValue(w[j] + " " + w[j + 1], out r)) && r < bestR) { bestR = r; bi = j; }
                    if (bi < 0) break;
                    string a = w[bi], b = w[bi + 1]; var nw = new List<string>(w.Count);
                    for (int j = 0; j < w.Count;)
                        if (j < w.Count - 1 && w[j] == a && w[j + 1] == b) { nw.Add(a + b); j += 2; }
                        else nw.Add(w[j++]);
                    w = nw;
                }
                var lst = new List<int>();
                foreach (var p in w)
                    if (vocab.TryGetValue(p, out int id)) lst.Add(id);
                    else foreach (char c in p) lst.Add(vocab[c.ToString()]);
                ids = lst.ToArray(); cache[m.Value] = ids;
            }
            res.AddRange(ids);
        }
    }

    public string Decodifica(int id)
    {
        if (tipi[id] == 3) return "";
        string t = toks[id];
        if (tipi[id] == 4) return t;
        var bytes = new byte[t.Length];
        for (int i = 0; i < t.Length; i++) bytes[i] = u2b.TryGetValue(t[i], out var b) ? b : (byte)'?';
        var ch = new char[bytes.Length + 4];
        int n = dec.GetChars(bytes, 0, bytes.Length, ch, 0, false);
        return new string(ch, 0, n);
    }
}
