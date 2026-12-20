# inverenza-z

**Italiano** · [English](README.md)

**Motori di inferenza per modelli linguistici GGUF scritti da zero in C# .NET 8**, più un formato di compressione
**senza perdita** (`.ggufz`) che riduce i modelli BF16 di circa un terzo e li fa girare *direttamente compressi*.

- Niente llama.cpp, niente librerie esterne, niente Python, niente CUDA Toolkit.
- GPU NVIDIA usata direttamente tramite il driver (kernel PTX scritti a mano), **GPU Apple dei Mac M1–M4 con Metal**
  (kernel Metal scritti a mano, memoria unificata), oppure solo CPU.
- Windows (programmi autonomi `.exe`), Linux e macOS (.NET 8; sul Mac anche senza installare niente, vedi sotto).
- Server API compatibile OpenAI, con chiamate agli strumenti: si può usare con agenti di programmazione (pi, Open WebUI, script...).

## Video

Come funziona, in un'animazione 3D di 2 minuti (in inglese):

[![inverenza-z spiegato in 3D su YouTube](docs/immagini/video.jpg)](https://youtu.be/707sEYCXDk4)

**[▶ inverenza-z spiegato in 3D su YouTube](https://youtu.be/707sEYCXDk4)**

**[▶ Come usare la pagina web di inverenza-z (GgufWeb)](https://youtu.be/qd4TQSztrNI)**

---

## Cosa fa

| | |
|---|---|
| **Chat locale** | Qwen3, Qwen3.5 / 3.6 / 3.8, Qwen4-35B-A3B (MoE) da riga di comando |
| **Compressione `.ggufz`** | pesi BF16 compressi senza perdita (esponenti con Huffman, come DFloat11): file ricostruito identico byte per byte |
| **Inferenza dal compresso** | i pesi restano compressi anche in RAM/VRAM e si decomprimono al volo: un modello che non ci starebbe, ci sta |
| **Server API** | `/v1/chat/completions` (anche streaming), `/v1/completions`, `/v1/models`, tool calling, ragionamento in `reasoning_content` |
| **Pagina web** | tutti i programmi dal browser, con monitor di CPU/RAM/VRAM/GPU |
| **Confronto con llama.cpp** | perplessità, divergenza KL e "stesso token %" sullo stesso testo |

## Risultati

| Modello | Originale | `.ggufz` | Note |
|---|---|---|---|
| Qwen3-4B BF16 | 7,50 GB | 5,00 GB (−33%) | tutti i 4,02 miliardi di pesi decompressi identici |
| Qwen3-8B BF16 | 16,4 GB | 10,2 GB | compresso entra tutto in una RTX 3060 da 12 GB (l'originale no), 0,09 s/token; e in un **Mac mini M4 da 16 GB**, tutto sulla GPU, 0,17 s/token |
| Qwen4-35B-A3B BF16 | ~105 GB | 82,6 GB (43,8 GB di pesi in RAM) | gira su un PC da 90 GB solo CPU |

Qwen4-35B-A3B su CPU (50 thread, AVX2), stesso PC:

| | Lettura prompt | Scrittura |
|---|---|---|
| llama.cpp b13077, BF16 | 38,8 token/s | 0,55 s/token |
| **inverenza-z, BF16** | **46 token/s** | **0,37 s/token** |
| inverenza-z, `.ggufz` | 37 token/s | 0,61 s/token |

Precisione contro llama.cpp (Qwen4-35B-A3B, `--confronta`): perplessità 4,559 contro 4,537, KL 0,016, 95% stesso token.
È lo stesso scarto che il motore ha con sé stesso cambiando solo l'arrotondamento: rumore numerico di un MoE, non errori.

Qwen3-8B `.ggufz` (10,2 GB) con GgufChatGPU:

| | Memoria GPU | Contesto | Scrittura |
|---|---|---|---|
| RTX 3060 12 GB (Ubuntu, CUDA) | 9,7 GB di VRAM | 40.960 token (memoria della conversazione in RAM) | 0,09 s/token |
| Mac mini M4 16 GB (macOS, Metal) | 9,7 GB di memoria unificata | 6.144 token | 0,17 s/token (prima 0,26) |

Qwen3-4B sulla RTX 3060, quantizzati con GgufChatQGPU e `.ggufz` con GgufChatGPU. Qualità su wikitext (5.100 token,
contro il BF16 originale, perplessità 15,606):

| Modello | VRAM dei pesi | Perplessità | KL | Stesso token | Scrittura RTX 3060 | Scrittura Mac mini M4 |
|---|---|---|---|---|---|---|
| `.ggufz` (senza perdita) | 5,24 GB | 15,606 | 0 | 100% | 0,04 s/token | |
| Q8_0 | 3,98 GB | 15,669 | 0,0007 | 98,9% | | |
| Q6_K | 3,07 GB | 15,732 | 0,005 | 97,2% | | |
| Q4_K_M | 2,32 GB | 16,297 | 0,044 | 91,0% | **0,01 s/token** | **0,03 s/token** |

![Qwen3-4B: memoria dei pesi contro qualità, .ggufz e quantizzati](docs/immagini/confronto_quantizzati.svg)

Il `.ggufz` non perde niente (stessa parola il 100% delle volte); i quantizzati occupano meno ma si allontanano
dall'originale, tanto più quanti più bit tolgono. Versione interattiva con tabella e spiegazioni:
[docs/confronto_quantizzati.html](docs/confronto_quantizzati.html) (si scarica e si apre nel browser, funziona senza internet).

Con la GPU il token si calcola **tutto sulla GPU** (norme, rope, attenzione, somme): la CPU manda solo le parole e
riceve solo il risultato. Per farlo la memoria della conversazione deve stare in VRAM, quindi il contesto automatico
è il massimo che ci sta (con il `.ggufz` del 4B sulla 3060: 37.120 token; con quello dell'8B: 3.328 token, 0,04 s/token).
Solo se ci stanno meno di 1.024 token la conversazione va in RAM. Per un contesto più lungo, più lento, si dà `--ctx N`;
`--misto` torna al modo di prima.

| Tutto sulla GPU contro `--misto` | `--misto` (come prima) | Tutto sulla GPU |
|---|---|---|
| Qwen3-4B Q4_K_M, RTX 3060 | 0,03 s/token | **0,01 s/token** |
| Qwen3-4B Q4_K_M, Mac mini M4 | 0,09 s/token | **0,03 s/token** |
| Qwen3-4B `.ggufz`, RTX 3060 | 0,05 s/token | **0,04 s/token** |
| Qwen3-8B `.ggufz`, Mac mini M4 | 0,25 s/token | **0,17 s/token** |

Lo stesso vale per **GgufChat35GPU** (Qwen3.5/3.6/3.8: anche DeltaNet e convoluzioni sulla GPU) e **GgufChatQwen4GPU**
(anche hyper-connection, esperti MoE, n-grammi e attenzione sparsa QSA; la CPU sceglie solo gli esperti e le celle
da guardare, con lo stesso codice di prima). Si accende solo se **tutti** i pesi stanno in VRAM: un Qwen3.5 piccolo
sì, il vero Qwen4-35B (circa 44 GB compresso) no, e resta nel modo misto. Provati sulla RTX 3060 e sul Mac M4
con `--controlla`: stessi logit del modo di prima (differenza 1e-5), stessa parola.

### Solo misure: Mistral 5 Flash (422B)

Nessun nostro motore legge questo modello: abbiamo solo misurato quanto si ridurrebbero i file originali con lo stesso
metodo (Huffman per tensore, senza perdita), su campioni casuali dei file veri. Quasi tutto il peso sta negli esperti,
già salvati in MXFP4, quindi si guadagna meno che sui modelli BF16. Pagina con grafici interattivi: [docs/confronto_mistral5.html](docs/confronto_mistral5.html).

![Mistral 5 Flash: originale contro il nostro metodo](docs/img/mistral5_it.svg)

Dettagli: [docs/MODELLI.md](docs/MODELLI.md).

---

## Programmi

| Cartella | Programma | Cosa fa |
|---|---|---|
| `chat` | GgufChat | chat Qwen3 su CPU (`.gguf` BF16 o `.ggufz`) |
| `chat_quant` | GgufChatQ | come GgufChat, in più i quantizzati Q4_K, Q5_K, Q6_K, Q8_0, F16 |
| `chat_gpu` | GgufChatGPU | chat Qwen3 su GPU NVIDIA o Apple (Metal) |
| `chat_quant_gpu` | GgufChatQGPU | chat Qwen3 quantizzati (Q4_K, Q5_K, Q6_K, Q8_0, F16) su GPU NVIDIA o Apple, i blocchi decodificati dentro il kernel |
| `chat_q35` | GgufChat35 | Qwen3.5 / 3.6 / 3.8 su CPU (Gated DeltaNet + attenzione) |
| `chat_q35_gpu` | GgufChat35GPU | Qwen3.5 / 3.6 / 3.8 su GPU (NVIDIA o Apple), quello che non ci sta su CPU |
| `chat_qwen4` | GgufChatQwen4 | Qwen4-35B-A3B su CPU (`.gguf`) |
| `chat_qwen4_gpu` | GgufChatQwen4GPU | Qwen4-35B-A3B `.gguf` / `.ggufz`, GPU (NVIDIA o Apple) + CPU |
| `zip` | GgufZip | comprimi / decomprimi / verifica `.ggufz` (anche tensori oltre 2 GB) |
| `compressione` | GgufCompressione | analisi: quanto si comprime un GGUF BF16 |
| `server` | GgufServer | server API compatibile OpenAI, sceglie da solo il motore |
| `web` | GgufWeb | pagina web locale per usare tutti i programmi |
| `lanciatore` | **inverenza-z** | **un solo eseguibile per tutti**: `inverenza-z chat / server / web / zip / analisi` |

---

## Avvio rapido

### 0. Programmi già pronti (senza compilare)

Nella pagina **Releases** del repository ci sono gli zip già compilati:

| File | Per chi |
|---|---|
| `inverenza-z-<versione>-windows-x64.zip` | Windows 10/11: **un solo `inverenza-z.exe`** (con .NET dentro, non serve installare niente) più le `.dll` dei programmi, circa 30 MB |
| `inverenza-z-<versione>-linux-mac.tar.gz` | Linux e Mac: `inverenza-z.sh` più le cartelle `<Nome>_linux`, serve il runtime .NET 8 (sul Mac anche senza installarlo, vedi sotto) |

Si estrae lo zip, si mettono i modelli in `modelli\` e si passa al punto 2. Ogni programma dice la sua versione con `--version`.

**Un solo eseguibile.** `inverenza-z` lancia tutti i programmi; `chat` sceglie da solo il motore giusto, come il server:

```
inverenza-z chat    modelli\Qwen3-4B-BF16.ggufz            (Qwen3, Qwen3.5-3.8 o Qwen4; GPU se c'è e se il modello ci sta)
inverenza-z server  modelli\Qwen3-4B-BF16.ggufz --porta 8081
inverenza-z web
inverenza-z zip     comprimi modelli\Qwen3-4B-BF16.gguf
inverenza-z analisi modelli\Qwen3-4B-BF16.gguf
inverenza-z GgufChat35GPU modelli\...                      (qualsiasi programma per nome, con le sue opzioni di sempre)
```

Su Linux e Mac: `sh inverenza-z.sh chat modelli/Qwen3-4B-BF16.ggufz`. I motori non sono copiati dentro: carica le stesse
`.dll` che usa il server, quindi un modello risponde esattamente come col programma singolo. Tutti i `.bat` usano
`inverenza-z.exe` quando c'è (anche in `lanciatore\inverenza-z_exe\` dopo `build.bat`). Gli esempi qui sotto usano i programmi singoli; con la release si scrive
`inverenza-z GgufChat ...` invece di `GgufChat.exe ...`.

### 1. Compilare

Il repository contiene solo i sorgenti. Serve il [.NET 8 SDK](https://dotnet.microsoft.com/download/dotnet/8.0)
(Ubuntu: `sudo apt install dotnet-sdk-8.0`). Poi, nella cartella `inverenza-z`, un solo comando compila tutti i 12 programmi e l'eseguibile unico:

| Sistema | Comando | Cosa crea |
|---|---|---|
| Windows | doppio clic su **`build.bat`** | `<Nome>_exe\<Nome>.exe` (programmi autonomi) e `<Nome>_linux\` (per il server) |
| Linux / Mac | **`sh build.sh`** | `<Nome>_linux/`, da avviare con `sh <Nome>_linux/avvia.sh` |

Alla fine deve dire **TUTTO COMPILATO**. Ci vogliono pochi minuti. Accanto a `build.bat` c'è **`web.bat`**
(`sh web.sh` su Linux e Mac): apre la pagina web, da cui si usano tutti i programmi. Con Visual Studio, Rider o VS Code si apre
**`inverenza-z.sln`** (tutti i programmi più i test). I file uguali in più programmi stanno una volta sola in `comune/`.

**I `.bat` già pronti (Windows).** Nella cartella `avvio\` ci sono scorciatoie numerate (`4 Chat - modello trascinato.bat`,
`5 Comprimi (trascina un gguf BF16).bat`, `11 Pagina web (tutti i programmi).bat`...) e in ogni cartella un
`Avvia <Nome>.bat`. Funzionano dopo `build.bat`: doppio clic, oppure si trascina un modello sopra.
`6 Verifica 4B compresso.bat` cerca `modelli\Qwen3-4B-BF16.gguf` e `.ggufz`.

Compilare un solo programma a mano: [docs/USO.md](docs/USO.md).

### 2. Scaricare un modello

I modelli **non** sono nel repository e questo progetto non li ridistribuisce: si scaricano da soli dalle pagine
ufficiali. Il nostro metodo comprime i GGUF **BF16**. Questi sono i file BF16 ufficiali dei modelli che i programmi
leggono, pubblicati da **ggml-org** (il gruppo che sviluppa llama.cpp e il formato GGUF) partendo dai modelli
originali **Qwen**. Sono tutti sotto **[licenza Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)** (come scritto nelle loro pagine, controllato
il 19 dicembre 2026; ricontrollare la pagina prima dell'uso: vale la licenza indicata lì). Il file va nella cartella `modelli\`.

| Modello | File BF16 (scarica) | Peso | Modello originale e licenza | Programmi | Cosa prova |
|---|---|---|---|---|---|
| Qwen3-0.6B | [Qwen3-0.6B-BF16.gguf](https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-BF16.gguf) ([pagina](https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF)) | 1,5 GB | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | GgufChat / GgufZip | prova veloce |
| Qwen3.5-0.8B | [Qwen3.5-0.8B-BF16.gguf](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-BF16.gguf) ([pagina](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF)) | 1,6 GB | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | GgufChat35 / GgufZip | il qwen35 più piccolo |
| Qwen3.5-0.8B-Base | [Qwen3.5-0.8B-Base-BF16.gguf](https://huggingface.co/ggml-org/Qwen3.5-0.8B-Base-GGUF/resolve/main/Qwen3.5-0.8B-Base-BF16.gguf) ([pagina](https://huggingface.co/ggml-org/Qwen3.5-0.8B-Base-GGUF)) | 1,6 GB | [Qwen/Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) | GgufChat35 / GgufZip | modello base (completa il testo) |
| Qwen3.5-4B | [Qwen3.5-4B-BF16.gguf](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-BF16.gguf) ([pagina](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF)) | 8,4 GB | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | GgufChat35(GPU) / GgufZip | prova seria qwen35 |
| Qwen3-8B | [Qwen3-8B-BF16.gguf](https://huggingface.co/ggml-org/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-BF16.gguf) ([pagina](https://huggingface.co/ggml-org/Qwen3-8B-GGUF)) | 16,4 GB | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | GgufChat(GPU) / GgufZip | il modello della nostra tabella dei risultati |
| Qwen3.6-27B | [Qwen3.6-27B-BF16.gguf](https://huggingface.co/ggml-org/Qwen3.6-27B-GGUF/resolve/main/Qwen3.6-27B-BF16.gguf) ([pagina](https://huggingface.co/ggml-org/Qwen3.6-27B-GGUF)) | 53,8 GB | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | GgufChat35(GPU) / GgufZip | tensori oltre 2 GB |
| Qwen3.8-27B | [Qwen3.8-27B-BF16.gguf](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-BF16.gguf) ([pagina](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF)) | 53,8 GB | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | GgufChat35(GPU) / GgufZip | tensori oltre 2 GB |
| Qwen3.6-35B-A3B | [Qwen3.6-35B-A3B-BF16.gguf](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-BF16.gguf) ([pagina](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF)) | 69,4 GB | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | GgufZip, GgufCompressione | solo compressione: è un modello a esperti (MoE), i motori di chat non lo leggono ancora |

Per cominciare bastano i più piccoli: **Qwen3-0.6B** e **Qwen3.5-0.8B** (circa 1,5 GB l'uno) per provare compressione e chat.
I repository ufficiali di Qwen hanno solo file già ridotti (Q4_K_M … Q8_0): i programmi di chat li leggono
(GgufChatQ / GgufChatQGPU), ma non c'è niente da comprimere.

**Note legali**
- inverenza-z non è collegato ad Alibaba / al gruppo Qwen né a ggml-org, e non è approvato da loro. I nomi dei modelli e i marchi appartengono ai proprietari e qui servono solo a dire quali file funzionano.
- Ogni modello resta sotto la sua licenza, non sotto la licenza MIT di questo codice.
- Un `.ggufz` è lo stesso modello salvato in un altro modo (senza perdita). Se si condivide un `.ggufz`, la Apache 2.0
  chiede di allegare una copia della licenza, lasciare gli avvisi originali e dire che il file è stato modificato (convertito in `.ggufz`).
- **Se condividi modelli compressi con inverenza-z, usa sempre l'estensione `.ggufz`** (stesso nome dell'originale,
  cambia solo l'estensione), come chiede la [specifica del formato](docs/GGUFZ_FORMAT.md#file-naming): così tutti
  sanno che è una copia senza perdita dell'originale.
- Le risposte dei modelli possono essere sbagliate: i modelli sono senza garanzia, come scritto nella loro licenza.

### 3. Comprimere (facoltativo)

```
GgufZip.exe comprimi modelli\Qwen3-4B-BF16.gguf                                   → Qwen3-4B-BF16.ggufz
GgufZip.exe verifica modelli\Qwen3-4B-BF16.ggufz modelli\Qwen3-4B-BF16.gguf       → identico?
```

### 4. Chattare

```
GgufChat.exe modelli\Qwen3-4B-BF16.ggufz
GgufChat.exe modelli\Qwen3-4B-BF16.ggufz --temp 0 --prompt "Qual è la capitale d'Italia?"
GgufChatQwen4GPU.exe modelli\Qwen4-35B-A3B-BF16-00001-of-00003.ggufz --cpu
```

Per i modelli divisi in parti si indica la prima: le altre si trovano da sole.
Il contesto, se non si mette `--ctx`, si calcola da solo dalla RAM/VRAM libera.

### 5. Server API

```
GgufServer.exe modelli\Qwen4-35B-A3B-BF16-00001-of-00003.ggufz --porta 8090
```

```
curl http://127.0.0.1:8090/v1/chat/completions -H "Content-Type: application/json" ^
     -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Ciao\"}], \"max_tokens\": 512}"
```

- Sceglie da solo il motore: per Qwen3 BF16/`.ggufz` GgufChatGPU, per Qwen3 quantizzato GgufChatQGPU (se il modello sta tutto in VRAM, altrimenti GgufChatQ su CPU); `--motore Nome` per forzarlo.
- Senza `--rete` risponde solo allo stesso PC. **Con `--rete` usare sempre anche `--chiave SEGRETO`.** Nella pagina web il bottone **Crea chiave** ne crea una casuale e **Copia** la copia.
- Riusa la memoria tra una richiesta e l'altra: ricalcola solo la parte nuova della conversazione.
- `max_tokens` e `temperature` si mandano nella richiesta; `--max` e `--temp` sono solo i valori di default.
- **Chiamate agli strumenti in loop** (un modello piccolo che rifà all'infinito la stessa chiamata, per esempio uno script
  che non stampa niente): `--maxripeti 3` ferma la 3ª chiamata uguale di fila e al suo posto risponde con un messaggio, così
  l'agente si ferma. `--presence 1.5` (oppure `presence_penalty` / `frequency_penalty` nella richiesta) combatte le ripetizioni
  *dentro* una risposta. Tutte e due spente di base.

**Con pi** (`~/.pi/agent/models.json`):

```json
"inverenza": {
  "baseUrl": "http://127.0.0.1:8090/v1",
  "api": "openai-completions",
  "apiKey": "sk-no-key-required",
  "models": [{
    "id": "Qwen4-35B-A3B-BF16",
    "contextWindow": 124000,
    "maxTokens": 16384,
    "compat": { "maxTokensField": "max_tokens" }
  }]
}
```

`contextWindow` = il numero `contesto N token` stampato dal server all'avvio. `maxTokens` va tenuto alto:
pi lo usa anche per il riassunto della compattazione, e con 2048 il riassunto si tronca.

### 6. Pagina web

```
GgufWeb.exe          → si apre il browser su http://127.0.0.1:8080
```

Come si usa, passo per passo: [video su YouTube](https://youtu.be/qd4TQSztrNI).
Ci sono tutti i programmi, compreso GgufChatQGPU; per i motori GPU c'è anche la casella `--misto`.
Tema chiaro e scuro (pulsante luna/sole), italiano o inglese (pulsante EN/IT; la prima volta segue la lingua del browser); `http://127.0.0.1:8080/#monitor` apre direttamente il Monitor. Con la release: `inverenza-z web`.

### 7. Mac (Apple M1 / M2 / M3 / M4)

I programmi GPU usano la GPU del Mac con **Metal**, i motori CPU girano come su Linux. Sul Mac si usano le cartelle
`<Nome>_linux` con il loro `avvia.sh`.

**Preparare (una volta).** Si compila con `build.bat` su un PC Windows (poi si copia la cartella sul Mac) oppure,
se sul Mac c'è il .NET 8 SDK, con `sh build.sh` sul Mac stesso: le cartelle `_linux` vanno bene per entrambi.

Poi sul Mac serve il runtime .NET 8. Ci sono due modi:

- **senza installare niente:** si scarica da Microsoft l'archivio *.NET 8 Runtime, macOS Arm64, Binaries*
  (`dotnet-runtime-8.0.x-osx-arm64.tar.gz`) e lo si mette, così com'è, nella cartella `dotnet_mac/` del progetto.
  La prima volta `avvia.sh` lo estrae da solo lì dentro (con `dotnet_mac/prepara.sh`) e lo usa: niente nel sistema;
- oppure si installa il runtime .NET 8 per macOS Arm64 dal sito Microsoft.

**Usare.** Si copia sul Mac la cartella del progetto (con `dotnet_mac/` e `modelli/`) e dal Terminale:

```
cd inverenza-z/chat_gpu/GgufChatGPU_linux
sh avvia.sh --provagpu                                    → prova i kernel Metal contro la CPU: deve dire TUTTO OK
sh avvia.sh ../../modelli/Qwen3-8B-BF16.ggufz             → chat, tutto sulla GPU del Mac
sh avvia.sh ../../modelli/Qwen3-8B-BF16.ggufz --bench     → velocità delle moltiplicazioni
cd ../../chat_quant_gpu/GgufChatQGPU_linux
sh avvia.sh ../../modelli/Qwen3-4B-Q4_K_M.gguf            → quantizzati sulla GPU del Mac (Q4_K_M: 0,03 s/token)
cd ../../chat_gpu/GgufChatGPU_linux
sh ../../web/GgufWeb_linux/avvia.sh                  → pagina web (si apre il browser)
```

Comprimere sul Mac: `sh inverenza-z/zip/GgufZip_linux/avvia.sh comprimi modello.gguf`.

Cosa sapere:

- **Memoria unificata:** la GPU usa la stessa RAM del Mac; macOS gliene lascia circa il 70-75% (11,8 GB su un Mac da
  16 GB). Ci stanno il Qwen3-4B (BF16 o `.ggufz`) e il Qwen3-8B solo compresso (10,2 GB): l'8B BF16 da 16,4 GB no.
- La memoria del modello viene **bloccata in RAM**: macOS non la comprime e non la manda su disco anche se il browser
  è aperto (senza blocco la chat passava da 0,26 a 1,7 s/token). Se serve spazio, macOS stringe gli altri programmi.
- Il contesto automatico usa la memoria che resta davvero (con 1 GB lasciato a macOS): con il browser chiuso è più lungo.
- Per la GPU serve un Mac con chip Apple (M1 o successivo). Provato su Mac mini M4 (16 GB).
- Sul Mac `--bench` conta anche l'attesa dopo ogni moltiplicazione (circa 0,16 ms l'una): la velocità vera è quella della chat.
- Appena finito un download grosso macOS può lasciare poca memoria libera per qualche minuto: se il programma dice che
  non basta, si aspetta un po' e si riprova.

---

## Come è verificato

- **Test automatici:** `dotnet run --project test/Prove` (dopo la compilazione) prova in meno di un minuto la compressione
  (file identico), tutti gli 8 motori su modelli finti contro numpy, che il `.ggufz` dia gli stessi identici logit del `.gguf`,
  server, pagina web e l'eseguibile unico (stessi risultati). Se in `modelli/` ci sono **Qwen3-0.6B** e **Qwen3.5-0.8B**
  (i BF16 della sezione *2. Scaricare un modello*) prova anche questi modelli veri (circa 3 minuti): file compresso identico,
  "la capitale della Francia è" → " Paris" in tutti i motori, logit CPU **identici bit per bit** tra tutti i motori e il `.ggufz`,
  stessa risposta a temperatura 0. Con `-- --senza-veri` si saltano. Su GitHub partono da soli a ogni push e pull request (senza i modelli veri e senza GPU). Dettagli in [docs/USO.md](docs/USO.md#9-come-è-verificato).
- Ogni architettura è provata su **modelli finti** (pesi casuali) contro un'implementazione indipendente in numpy:
  differenze tra 1e-7 e 1e-4.
- I `.ggufz` sono verificati byte per byte (`GgufZip verifica`) e peso per peso (`GgufChat --controlla`).
- Sui modelli veri: confronto con llama.cpp con `--confronta` (perplessità, KL, stesso token %).
- GPU: `--provagpu` prova ogni kernel (BF16, compresso, attenzione) contro la CPU, sia su NVIDIA sia su Apple (Metal);
  `--controlla` confronta GPU e CPU su ogni matrice del modello caricato e, con il calcolo tutto sulla GPU, un pezzo
  di testo intero contro il modo di prima (stessi logit a meno di arrotondamenti, stessa parola).
- GgufChat35GPU e GgufChatQwen4GPU: `--gpufinta` fa lo stesso percorso "tutto sulla GPU" con le operazioni sulla CPU
  (le stesse dei kernel), così si prova anche senza GPU; poi `--controlla` lo prova sulla GPU vera.
- Quantizzati su GPU: `--provagpu` simula anche i kernel veloci thread per thread sulla CPU, prima di provarli sulla GPU.

## Documentazione

- [docs/USO.md](docs/USO.md) — tutti i programmi e tutte le opzioni
- [docs/MODELLI.md](docs/MODELLI.md) — formati letti, modelli provati, velocità
- [docs/GGUFZ_FORMAT.md](docs/GGUFZ_FORMAT.md) — specifica del formato `.ggufz` (in inglese)
- [docs/confronto_mistral5.html](docs/confronto_mistral5.html) — solo misure: quanto peserebbe Mistral 5 Flash (422B) col nostro metodo, parte per parte (pagina con grafici: scaricarla e aprirla nel browser; nessun nostro motore legge quel modello)
- [CHANGELOG.md](CHANGELOG.md) — cosa cambia in ogni versione
- [CONTRIBUTING.md](CONTRIBUTING.md) e [SECURITY.md](SECURITY.md) — come contribuire e come segnalare un problema di sicurezza
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — codice e idee di altri progetti (llama.cpp/ggml, Qwen, DFloat11)

## Licenza

MIT — vedi [LICENSE](LICENSE). I modelli hanno ciascuno la propria licenza (quelli elencati in *2. Scaricare un modello* sono Apache 2.0).

## Nota dell'autore

Ps: non sono un programmatore: se non avessi avuto Ai o Si non ci sarei riuscito a fare questo progetto. Ho solo avuto una piccola idea, ho avuto la fortuna di seguire su YouTube veri programmatori italiani che mi hanno invogliato a lavorare con Ai o Si. Ho macchine troppo piccole per fare test seri! Quindi, se fossi in te, farei esperimenti: basta chiedere ad Ai o Si se il modello può essere compresso e se ne vale la pena. Gioca, studia e non mollare: quando uno ha un'idea deve provare a farla, non importa se poi non funziona, l'importante è provarci. Alle volte si perde, alle volte si vince, ma se non sai perdere non saprai mai vincere!

Ho creato questo progetto perché ho una fissa: mi piace sempre il meglio, anche se devo aspettare. L'hardware che posso usare è molto piccolo, ma a me piace andare al massimo, quindi il più vicino all'originale!!

Devo anche chiedere scusa a Salvatore: è proprio lui che mi ha fatto venire voglia di lavorare con Ai o Si, e mi scuso se mi sono permesso di contattarlo: "Scusa".
