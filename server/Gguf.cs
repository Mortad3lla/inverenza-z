// Gguf — legge l'intestazione di un .gguf / .ggufz (architettura, BF16, compresso, parti, chat template).
// Usato da GgufServer per scegliere il motore e, collegato, dal lanciatore inverenza-z.
using System.Text;
using System.Text.RegularExpressions;

// ===================================================================================================== lettura intestazione GGUF
record InfoGguf(string Arch, bool Compresso, bool Bf16, int Parti, bool ParteZ, double GB, string Template);

static class Gguf
{
    public static InfoGguf Info(string f)
    {
        using var fs = new FileStream(f, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
        Stream s = LettoreGguf.Intestazione(fs, out bool z);   // comune/LettoreGguf.cs
        var (meta, tens, _) = LettoreGguf.Leggi(s, elenchi: false);
        var tipi = LettoreGguf.PesiPerTipo(tens);
        string arch = meta.GetValueOrDefault("general.architecture")?.ToString() ?? "?";
        uint princ = tipi.Where(t => t.Key != 0).OrderByDescending(t => t.Value).Select(t => t.Key).FirstOrDefault();
        int parti = meta.TryGetValue("split.count", out var sc) && sc != null ? Convert.ToInt32(sc) : 1;
        long tot = new FileInfo(f).Length; bool parteZ = z;
        var mm = Regex.Match(Path.GetFileName(f), @"-(\d{5})-of-(\d{5})");
        if (parti > 1 && mm.Success)
        {
            string dir = Path.GetDirectoryName(f)!, nome = Path.GetFileNameWithoutExtension(f);
            for (int i = 2; i <= parti; i++)
            {
                string b = Path.Combine(dir, nome.Replace(mm.Value, $"-{i:D5}-of-{parti:D5}"));
                if (File.Exists(b + ".ggufz")) { parteZ = true; tot += new FileInfo(b + ".ggufz").Length; }
                else if (File.Exists(b + ".gguf")) tot += new FileInfo(b + ".gguf").Length;
            }
        }
        return new InfoGguf(arch, z, princ == 30, parti, parteZ, tot / 1073741824.0, meta.GetValueOrDefault("tokenizer.chat_template") as string ?? "");
    }
}
