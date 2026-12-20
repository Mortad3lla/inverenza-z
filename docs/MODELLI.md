# inverenza-z — modelli usati

I modelli **non sono nel repository** (sono grandi gigabyte): si scaricano a parte in formato GGUF, in genere da Hugging Face
(i BF16 usati qui sono quelli di **unsloth**), e si mettono nella cartella `modelli\`.

Come si usano i programmi: [USO.md](USO.md).

## Formati letti

| Formato | Chi lo legge | Note |
|---|---|---|
| GGUF **BF16** | tutti i motori | unico formato che si può comprimere in `.ggufz` |
| `.ggufz` (BF16 compresso senza perdita) | GgufChat, GgufChatQ, GgufChatGPU, GgufChat35, GgufChat35GPU, GgufChatQwen4GPU | pesi compressi anche in RAM/VRAM, decompressi al volo |
| Quantizzati Qwen3 | GgufChatQ | Q4_K, Q5_K, Q6_K, Q8_0, F16 |
| Quantizzati Qwen3.5 / 3.8 | GgufChat35, GgufChat35GPU | F16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K |
| Quantizzati Qwen4 | GgufChatQwen4, GgufChatQwen4GPU | F16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, Q4_K, Q5_K, Q6_K; i file "UD-IQ*" non sono supportati |

## Modelli veri provati

| Modello | Architettura | File | Originale | `.ggufz` | Programma | Dove | Risultato |
|---|---|---|---|---|---|---|---|
| **Qwen3-0.6B** Q4_K_M | qwen3 | `te.gguf` | 0,36 GB | — | GgufChatQ | PC 6 thread, 16 GB | "La capitale d'Italia è Roma.", 0,22 s/token |
| **Qwen3-4B** BF16 (unsloth) | qwen3 | `Qwen3-4B-BF16.gguf` | 7,50 GB | 5,00 GB (−33%) | GgufChat, GgufChatQ, GgufChatGPU | PC 6 thread, 16 GB | BF16 0,37 s/token; `.ggufz` 1,11 s/token; tutti i 4,02 miliardi di pesi decompressi identici |
| **Qwen3-8B** BF16 | qwen3 | `Qwen3-8B-BF16.gguf` | 16,4 GB | 10,2 GB | GgufChatGPU, GgufServer | Ubuntu, RTX 3060 12 GB | compresso tutto in VRAM (l'originale non ci starebbe), 0,09 s/token; Mac mini M4 16 GB (Metal) 0,26 s/token |
| **Qwen3.5-4B** BF16 | qwen35 | `Qwen3.5-4B-BF16.gguf` | — | analisi: 5,22 GB (−33,5%) | GgufChat35, GgufChat35GPU | Ubuntu | compressione e prova GPU ancora da fare |
| **Qwen3.8-27B** BF16 (unsloth) | qwen35 (come Qwen3.5) | diviso in parti | — | — | GgufChat35, GgufChat35GPU, GgufZip | — | supportato (tensori da 2,54 GB: GgufZip li legge a pezzi); non misurato qui |
| **Qwen4-35B-A3B** BF16 (unsloth) | qwen4exp | `Qwen4-35B-A3B-BF16-0000N-of-00003` | circa 105 GB in 3 parti | parti 1-2: da 33,6 a 22,3 GB e da 33,3 a 22,1 GB; parte 3 resta `.gguf` → 82,6 GB in tutto | GgufChatQwen4, GgufChatQwen4GPU, GgufServer | PC Windows 90 GB, 50 thread, solo CPU | vedi sotto |

### Qwen4-35B-A3B nel dettaglio

- MoE: 256 esperti, 8 per token, più un esperto condiviso; 40 strati (30 DeltaNet + 10 di attenzione con QSA sparsa);
  hyper-connection a 4 flussi; tabella n-grammi (PLE) da 160 milioni di righe, letta dal disco. Contesto fino a 1.048.576 token.
- La tabella n-grammi sta nella parte 3. Se si scarica un modello dove è in un file "engram" a parte, si aggiunge `--engram file.gguf`.
- Alternativa più piccola consigliata (non provata qui): ggml-org Qwen4-35B-A3B-GGUF in Q8_0, 3 parti per 49 GB.

Velocità sul PC da 90 GB (solo CPU, 50 thread, AVX2), secondo giro:

| Versione | RAM dei pesi | Lettura prompt | Scrittura |
|---|---|---|---|
| llama.cpp b13077, BF16 (confronto) | — | 38,8 token/s | 0,55 s/token |
| inverenza-z, BF16 `.gguf` | circa 72 GB | 46 token/s | 0,37 s/token |
| inverenza-z, `.ggufz` (via GgufServer da pi, 5306 token) | 43,8 GB | 37 token/s | 0,61 s/token |

Caricamento del `.ggufz`: circa 250 s (38 GB letti dal disco). Domanda di prova a temperatura 0: risposta uguale tra `.gguf` e `.ggufz`.

## Modelli finti (solo per le prove)

Piccoli modelli con pesi casuali creati con script Python, uno per architettura (qwen3, qwen35, qwen4exp, anche in versione
compressa `.ggufz` e quantizzata). Servono a confrontare i logit dei motori con un'implementazione indipendente in numpy:

| Prova | Differenza relativa |
|---|---|
| Qwen4 finto `.ggufz` (CPU e GPU `--cpu`) | 3,7e-5 |
| Qwen3.5 finto `.gguf` e `.ggufz` (CPU e GPU `--cpu`) | 1,7e-5 |
| QSA (attenzione sparsa) su Qwen4 finto | 8,5e-7 |

Le differenze vengono soprattutto dalla memoria della conversazione in FP16; con float32 si scende a 1e-7 – 3e-6.
