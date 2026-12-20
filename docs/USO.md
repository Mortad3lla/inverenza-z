# inverenza-z — come si usa

Programmi in C# .NET 8 per far girare in locale modelli linguistici GGUF (Qwen3, Qwen3.5/3.6/3.8, Qwen4-35B-A3B)
e per comprimerli **senza perdita** nel formato `.ggufz`. Niente llama.cpp, niente librerie esterne, niente CUDA Toolkit:
la GPU NVIDIA si usa direttamente tramite il driver.

I modelli usati e i risultati sono in [MODELLI.md](MODELLI.md).
---

## 1. Cosa serve

| Sistema | Cosa serve |
|---|---|
| Windows 10/11 x64 | niente: i programmi `*_exe` sono autonomi (contengono .NET) |
| Linux x64 (es. Ubuntu) | .NET 8 runtime (`sudo apt install dotnet-runtime-8.0`) e le cartelle `*_linux` |
| GPU (facoltativa) | scheda NVIDIA con il suo driver; nessun CUDA Toolkit |
| Per compilare | .NET 8 SDK |

Chi non vuole compilare può scaricare i programmi già pronti dalla pagina **Releases** del repository
(uno zip per Windows e uno per Linux/Mac), estrarli e usarli subito.

Nella release c'è **un solo eseguibile, `inverenza-z`** (Windows: `inverenza-z.exe` con .NET dentro; Linux/Mac: `sh inverenza-z.sh`):

| Comando | Cosa lancia |
|---|---|
| `inverenza-z chat modello [opzioni]` | la chat col motore scelto da solo, con le stesse regole di GgufServer (`--motore Nome` per forzarlo, `--cpu` solo CPU) |
| `inverenza-z server modello [opzioni]` | GgufServer |
| `inverenza-z web [--porta N]` | GgufWeb |
| `inverenza-z zip comprimi\|decomprimi\|verifica ...` | GgufZip |
| `inverenza-z analisi modello` | GgufCompressione |
| `inverenza-z <Programma> [opzioni]` | qualsiasi programma per nome (GgufChat, GgufChat35GPU, GgufZip...) |

Le opzioni sono quelle di sempre di ogni programma. I motori non sono copiati: `inverenza-z` carica le `.dll` delle
cartelle `<Nome>_linux` (le stesse di GgufServer), quindi i risultati sono identici. Si compila con gli altri
(`build.bat` → `lanciatore\inverenza-z_exe\inverenza-z.exe`).

RAM: i pesi compressi `.ggufz` occupano circa 2/3 del BF16 originale. Il Qwen4-35B-A3B compresso usa 43,8 GB.

## 2. Compilare (il repository contiene solo i sorgenti)

Tutti i programmi insieme, dalla cartella `inverenza-z`: **`build.bat`** su Windows (crea `_exe` e `_linux`),
**`sh build.sh`** su Linux e Mac (crea `_linux`). Alla fine deve dire `TUTTO COMPILATO`.
Accanto c'è **`web.bat`** (`sh web.sh` su Linux e Mac), che apre la pagina web con tutti i programmi.

Con Visual Studio, Rider o VS Code si apre **`inverenza-z.sln`**: contiene tutti i 12 programmi, l'eseguibile unico `inverenza-z` e il progetto dei test.
I file uguali in più programmi (moltiplicazioni e attenzione su CPU, decompressione `.ggufz`, lettura dell'intestazione GGUF, tokenizer, matrici dei pesi,
RAM del PC, kernel Metal, kernel PTX di Qwen3.5/Qwen4, ...) stanno
una volta sola nella cartella **`comune/`** e ogni progetto li collega da lì: si cambiano in un posto solo.
Fa eccezione `comune/contratto/`: è una piccola libreria (`InverenzaZ.Contratto.dll`, finisce da sola in ogni cartella `_linux`)
con le interfacce `IMotore` e `IFabbricaMotore`. Ogni motore le implementa nel suo `PerServer.cs`, e GgufServer e `inverenza-z`
usano i motori solo attraverso di esse.

Un solo programma a mano, da una cartella del progetto, per esempio `chat`:

```
:: Windows, programma autonomo
dotnet publish GgufChat.csproj -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:EnableCompressionInSingleFile=true -p:DebugType=none -o GgufChat_exe

:: Linux (e anche Windows con .NET 8): dll
dotnet publish GgufChat.csproj -c Release -p:UseAppHost=false -o GgufChat_linux
```

Stessa cosa per ogni cartella, cambiando il nome:

| Cartella | Nome | Cosa fa |
|---|---|---|
| `chat` | GgufChat | chat Qwen3 su CPU (`.gguf` BF16 o `.ggufz`) |
| `chat_quant` | GgufChatQ | come GgufChat, in più legge i quantizzati Q4_K, Q5_K, Q6_K, Q8_0, F16 |
| `chat_gpu` | GgufChatGPU | chat Qwen3 su GPU NVIDIA (o CPU con `--cpu`) |
| `chat_quant_gpu` | GgufChatQGPU | chat Qwen3 quantizzati (Q4_K, Q5_K, Q6_K, Q8_0, F16) su GPU NVIDIA o Apple |
| `chat_q35` | GgufChat35 | Qwen3.5 / 3.6 / 3.8 su CPU (DeltaNet + attenzione) |
| `chat_q35_gpu` | GgufChat35GPU | Qwen3.5 / 3.6 / 3.8 su GPU, il resto su CPU |
| `chat_qwen4` | GgufChatQwen4 | Qwen4-35B-A3B su CPU (solo `.gguf`) |
| `chat_qwen4_gpu` | GgufChatQwen4GPU | Qwen4-35B-A3B `.gguf` o `.ggufz`, GPU + CPU (o solo CPU con `--cpu`) |
| `zip` | GgufZip | comprime / decomprime / verifica `.ggufz` |
| `compressione` | GgufCompressione | analisi: quanto si può comprimere un GGUF BF16 |
| `server` | GgufServer | server API compatibile OpenAI, sceglie da solo il motore |
| `web` | GgufWeb | pagina web locale per usare tutti i programmi |

GgufServer carica le `.dll` dei motori dalle cartelle `*_linux`: vanno pubblicate anche su Windows se si usa il server.
Gli `avvia.sh` nelle cartelle `*_linux` sono scritti a mano e la pubblicazione non li cancella.

## 3. Cartella di lavoro

```
inverenza-z\
  modelli\                 ← qui i file .gguf / .ggufz (non sono nel repository)
  chat\GgufChat_exe\  ← dopo la compilazione
  ...
  avvio\4 Chat - modello trascinato.bat   ← scorciatoie numerate (si possono trascinare i modelli sopra)
```

I `.bat` numerati stanno nella cartella `avvio\` e usano percorsi relativi alla cartella `inverenza-z`.

## 4. Comprimere un modello (senza perdita)

Funziona solo con modelli **BF16**. Gli esponenti dei pesi sono codificati con Huffman; segno e mantissa restano uguali.
Il file ricostruito è identico byte per byte.

```
GgufZip.exe comprimi   modelli\Qwen3-4B-BF16.gguf            → crea modelli\Qwen3-4B-BF16.ggufz
GgufZip.exe verifica   modelli\Qwen3-4B-BF16.ggufz modelli\Qwen3-4B-BF16.gguf
GgufZip.exe decomprimi modelli\Qwen3-4B-BF16.ggufz           → crea ..._ricostruito.gguf
```

I tensori si leggono a pezzi da 512 MB: va bene anche per i modelli con tensori oltre i 2 GB (Qwen3.8-27B, Qwen4).
Nei modelli divisi in parti si comprime ogni parte; le parti `.ggufz` e `.gguf` si possono mescolare.

Prima di comprimere si può vedere quanto si guadagna: `GgufCompressione.exe modello.gguf`.

## 5. Chat da riga di comando

```
GgufChat.exe modelli\Qwen3-4B-BF16.ggufz
GgufChat.exe modelli\Qwen3-4B-BF16.ggufz --temp 0 --max 50 --prompt "Qual è la capitale d'Italia?"
GgufChat35GPU.exe modelli\Qwen3.5-4B-BF16.ggufz --vram 10
GgufChatQwen4GPU.exe modelli\Qwen4-35B-A3B-BF16-00001-of-00003.ggufz --cpu
```

- Per i modelli divisi si indica **la prima parte** (`...-00001-of-0000N`): le altre si trovano da sole.
- Nei modelli divisi, se di una parte esistono sia il `.gguf` sia il `.ggufz`, si usa il `.ggufz`.

| Opzione | Significato |
|---|---|
| `--prompt "testo"` | una sola domanda e poi esce (senza: chat interattiva) |
| `--max N` | token massimi della risposta (512) |
| `--temp T` | temperatura (0.7; `0` = sempre la stessa risposta) |
| `--ctx N` | contesto in token (senza: automatico in base alla RAM/VRAM libera; motori GPU: il massimo che sta in VRAM, se sono almeno 1.024 token; un `--ctx` più grande va in RAM o in modo misto, più lento) |
| `--pensa` | ragionamento acceso (`<think>`) |
| `--cpu` | motori GPU: usa solo la CPU |
| `--vram GB` | motori GPU: VRAM massima da usare |
| `--engram file.gguf` | Qwen4: tabella n-grammi in un file a parte (serve solo se non è dentro le parti del modello) |
| `--forza` | Qwen3.5: parte lo stesso anche se il modello sembra più grande della RAM |
| `--version` | stampa nome e versione del programma ed esce (tutti i 12 programmi e `inverenza-z`) |

I numeri decimali vanno sia con il punto sia con la virgola (`--temp 0,7` = `--temp 0.7`). Se manca il valore o il numero è
sbagliato il programma lo dice ed esce con codice 1; un'opzione che quel programma non conosce viene segnalata e saltata
(«Opzione --cpu sconosciuta per GgufChat: la ignoro.»). Le regole sono le stesse per tutti i motori, GgufServer e GgufWeb
(`comune/Opzioni.cs`).

Opzioni di prova (tutti i motori):

| Opzione | Significato |
|---|---|
| `--tempi` | tabella del tempo di ogni parte del calcolo, memoria, CPU |
| `--ripeti N` | lo stesso `--prompt` N volte nello stesso processo (dal secondo giro: velocità vera) |
| `--noarena` | senza riuso degli array di lavoro, per confronto |
| `--controlla` | motori GPU: confronta ogni matrice GPU con la CPU e, se attivo, il token intero tutto sulla GPU col modo di prima |
| `--misto` | motori GPU: solo le matrici sulla GPU, norme, attenzione, DeltaNet e somme sulla CPU come prima, per confronto |
| `--gpufinta` | GgufChat35GPU / GgufChatQwen4GPU: il percorso tutto sulla GPU fatto dalla CPU (prova senza GPU) |
| `--provagpu` | motori GPU: prova i kernel contro la CPU senza modello |
| `--controlla originale.gguf` | GgufChat: confronta ogni peso decompresso con l'originale |
| `--bench` | GgufChat / GgufChatGPU: velocità della sola decompressione |
| `--confronta base.kld` | confronto con llama.cpp sullo stesso testo: perplessità, KL, stesso token % (vedi sotto) |
| `--confronta testo.txt` | solo perplessità su un testo (pezzi da 512 token, come `llama-perplexity -f`) |
| `--pezzi N` | con `--confronta`: usa solo i primi N pezzi (prova più corta) |
| `--salva nostro.kld` | con `--confronta`: scrive anche i nostri logit nel formato di llama.cpp (per confrontare due versioni del motore); con `--confronta testo.txt` crea un riferimento senza llama.cpp (per esempio dal BF16, poi `--confronta nostro.kld` con il quantizzato) |
| `--logit 1,2,3` / `--logit1 1,2,3` | stampa i logit dell'ultimo token di una sequenza di id (a blocchi / un token alla volta): lo usano i test automatici |
| `--comellama` | Qwen4: arrotonda in BF16 gli ingressi delle matrici BF16 come llama.cpp sulla CPU (solo per prova) |

**Confronto con llama.cpp** (quanto il motore si avvicina all'originale):

```
1) llama.cpp:  llama-perplexity -m modello.gguf -f testo.txt --kl-divergence-base base.kld
2) motore:     GgufChatQwen4.exe modello.gguf --confronta base.kld [--pezzi 20]
```

Il file `base.kld` contiene i token del testo e le probabilità di llama.cpp: il motore ricalcola gli stessi pezzi e stampa
perplessità nostra e di llama.cpp, **KL** (0 = uguale; sotto 0,001 praticamente identico) e **stesso token %**
(quante volte sceglie la stessa parola di llama.cpp; i diversi sono gli "errori"). Va bene qualsiasi testo lungo
(almeno 1024 token); con i motori `.ggufz` si può usare il `.ggufz` contro il `.gguf` dato a llama.cpp.

Risultato su Qwen4-35B-A3B BF16 (testo di prova da 2550 token misurati): contro llama.cpp KL 0,016 e 95% stesso token,
perplessità 4,559 contro 4,537. È lo stesso livello che si ottiene confrontando il motore con sé stesso con i soli ingressi
arrotondati in BF16 (`--comellama`: KL 0,018): questo modello MoE è molto sensibile agli arrotondamenti, la differenza è rumore numerico.

## 6. Server API (per pi, Open WebUI, script...)

```
GgufServer.exe modelli\Qwen4-35B-A3B-BF16-00001-of-00003.ggufz --porta 8090
```

- Indirizzo: `http://127.0.0.1:8090/v1` — `POST /v1/chat/completions` (anche `"stream": true`), `/v1/completions`, `GET /v1/models`, `/health`, `/stato`.
- Sceglie da solo il motore giusto (Qwen3, Qwen3.5-3.8, Qwen4; GPU se c'è, altrimenti CPU). Qwen3 BF16/`.ggufz` → GgufChatGPU, Qwen3 quantizzato → GgufChatQGPU, se il modello sta tutto in VRAM; altrimenti GgufChatQ su CPU.
- Chiamate agli strumenti (tool calling) nel formato di Qwen: va bene come motore per un agente di programmazione.
- Il ragionamento arriva in `reasoning_content`, la risposta in `content` (come llama.cpp).
- Riusa la memoria tra una richiesta e l'altra: ricalcola solo la parte nuova della conversazione.
- In pi: `baseUrl` = l'indirizzo sopra, `contextWindow` = il numero `contesto N token` stampato all'avvio.
- **Se il modello va in loop con gli strumenti** (rifà sempre la stessa chiamata, tipico quando lo strumento risponde "(no output)"):
  avviare il server con `--maxripeti 3`. La sola `--presence` non basta per questo caso: penalizza le ripetizioni dentro una risposta,
  non la stessa chiamata rifatta nella risposta dopo. Aiuta anche chiedere nel prompt di stampare una conferma alla fine.

| Opzione | Significato |
|---|---|
| `--porta N` | porta (8081) |
| `--rete` | accetta richieste dagli altri PC della rete (senza: solo da questo PC) |
| `--chiave SEGRETO` | chi chiama deve mandare `Authorization: Bearer SEGRETO` |
| `--ctx`, `--max`, `--temp`, `--pensa`, `--cpu`, `--vram`, `--engram` | come per la chat |
| `--motore Nome` / `--nome nome` | forza il motore / il nome del modello mostrato ai client |
| `--presence X` | `presence_penalty` di default (0 = spenta; Qwen consiglia 1.5): toglie X a ogni token già scritto nella risposta, contro le ripetizioni dentro una risposta. La richiesta può mandare `presence_penalty` e `frequency_penalty` |
| `--maxripeti N` | se il modello fa per la N-esima volta di fila la stessa chiamata a uno strumento (stessi argomenti), il server non la passa e risponde con un messaggio: l'agente si ferma (0 = spento; consigliato 3) |

> **Sicurezza:** con `--rete` usare sempre anche `--chiave`, altrimenti chiunque nella rete può usare il modello. Nella pagina web, accanto a "Chiave API", il bottone **Crea chiave** ne genera una casuale (`sk-` + 48 caratteri esadecimali, dal generatore crittografico del browser) e **Copia** la mette negli appunti: la stessa chiave va data al programma che usa il server (per esempio pi, come `apiKey`).

Prova veloce:
```
curl http://127.0.0.1:8090/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Ciao\"}]}"
```

## 7. Pagina web

```
GgufWeb.exe                       (Windows: si apre il browser su http://127.0.0.1:8080)
sh web/GgufWeb_linux/avvia.sh   (Linux)
```

- In italiano o in inglese: pulsante EN/IT in alto (la prima volta segue la lingua del browser; quello che scrivono i programmi resta in italiano).
- Lancia chat (compreso GgufChatQGPU), compressione, analisi e server dal browser; per i motori GPU anche `--misto`; barre di consumo CPU/RAM/VRAM/GPU; scheda **Monitor** con i numeri del server (indirizzo `.../#monitor` per aprirla subito); tema chiaro e scuro (pulsante luna/sole, si ricorda la scelta).
- Ascolta solo sullo stesso PC; le API rispondono solo alla pagina (gettone casuale a ogni avvio). Da un altro PC: tunnel `ssh -L 8080:localhost:8080 ...`.
- Opzioni: `--radice <cartella inverenza-z>`, `--porta 8080`, `--noapri`.

## 8. Linux

```
cd ~/inferenza
dotnet chat_gpu/GgufChatGPU_linux/GgufChatGPU.dll modelli/Qwen3-8B-BF16.ggufz
sh server/GgufServer_linux/avvia.sh ~/inferenza/modelli/Qwen3-8B-BF16.ggufz --porta 8081
```

Per aggiornare da Windows si copiano le cartelle `*_linux` (es. con `scp -r`).

## 9. Come è verificato

**Test automatici** (dopo `build.bat` o `build.sh`, dalla cartella `inverenza-z`):

```
dotnet run --project test/Prove            (aggiungere -- --gpu per provare anche la scheda vera)
```

In meno di un minuto controllano: GgufZip (comprimi → verifica → decomprimi, file identico, `.ggufz` uguale a quello di sempre), tutti gli
8 motori su modelli finti BF16, Q8_0, IQ4_NL, `.ggufz` e divisi in parti contro il riferimento numpy (a blocchi e un
token alla volta), che il `.ggufz` dia **gli stessi identici logit** del `.gguf`, e che GgufServer, GgufWeb e
GgufCompressione rispondano.

**Modelli veri.** Se in `modelli/` (o nella cartella indicata da `INVERENZA_Z_MODELLI`) ci sono `Qwen3-0.6B-BF16.gguf` e
`Qwen3.5-0.8B-BF16.gguf` di ggml-org (link e impronte in `test/dati/veri/`), i test provano anche questi (circa 3 minuti in più):
compressione identica con GgufZip; la frase "The capital of Italy is Rome. The capital of France is" deve continuare
con " Paris" in tutti i motori; sulla CPU tutti i motori e il `.ggufz` devono dare logit **identici bit per bit**; i 10 logit più
alti devono coincidere con quelli salvati (GPU, vera o finta, entro 1e-3); a temperatura 0 tutti devono dare la stessa risposta.
Se un modello manca la prova si salta; con `-- --senza-veri` si saltano sempre.

Su GitHub partono da soli a ogni push e pull request, su Windows e Linux, senza i modelli veri e senza GPU (si possono lanciare anche a mano: pagina Actions → Prove → Run workflow).
I modelli finti e i riferimenti si rigenerano con gli script in `test/genera/` (servono Python e numpy).

- Ogni architettura è controllata con **modelli finti** piccoli (pesi casuali) contro un'implementazione indipendente in numpy: differenze tra 1e-7 e circa 1e-4 (memoria della conversazione in FP16).
- Sui modelli veri si confrontano le risposte con temperatura 0 tra versione vecchia e nuova.
- Sui modelli veri, contro llama.cpp: `--confronta` (perplessità, KL, stesso token %).
- Per i `.ggufz`: `GgufZip verifica` (file identico) e `GgufChat --controlla` (ogni peso decompresso identico all'originale).
