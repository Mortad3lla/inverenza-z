# inverenza-z

[Italiano](README.it.md) · **English**

**Inference engines for GGUF language models, written from scratch in C# .NET 8**, plus a **lossless** compression
format (`.ggufz`) that shrinks BF16 models by about a third and runs them *directly while compressed*.

- No llama.cpp, no external libraries, no Python, no CUDA Toolkit.
- NVIDIA GPUs driven directly through the driver (hand-written PTX kernels), **Apple GPUs on M1–M4 Macs with Metal**
  (hand-written Metal kernels, unified memory), or CPU only.
- Windows (self-contained `.exe` programs), Linux and macOS (.NET 8; on the Mac even without installing anything, see below).
- OpenAI-compatible API server with tool calling: works with coding agents (pi, Open WebUI, scripts...).

## Video

How it works, in a 2-minute 3D animation:

[![inverenza-z explained in 3D on YouTube](docs/immagini/video.jpg)](https://youtu.be/707sEYCXDk4)

**[▶ inverenza-z explained in 3D on YouTube](https://youtu.be/707sEYCXDk4)**

**[▶ How to use the inverenza-z web page (GgufWeb)](https://youtu.be/qd4TQSztrNI)**

---

## What it does

| | |
|---|---|
| **Local chat** | Qwen3, Qwen3.5 / 3.6 / 3.8, Qwen4-35B-A3B (MoE) from the command line |
| **`.ggufz` compression** | BF16 weights compressed losslessly (Huffman-coded exponents, like DFloat11): the rebuilt file is identical byte for byte |
| **Inference from the compressed file** | weights stay compressed in RAM/VRAM and are decoded on the fly: a model that would not fit, fits |
| **API server** | `/v1/chat/completions` (streaming too), `/v1/completions`, `/v1/models`, tool calling, reasoning in `reasoning_content` |
| **Web page** | every program from the browser, with CPU/RAM/VRAM/GPU monitor |
| **Comparison with llama.cpp** | perplexity, KL divergence and "same token %" on the same text |

## Results

| Model | Original | `.ggufz` | Notes |
|---|---|---|---|
| Qwen3-4B BF16 | 7.50 GB | 5.00 GB (−33%) | all 4.02 billion decoded weights identical |
| Qwen3-8B BF16 | 16.4 GB | 10.2 GB | compressed it fits entirely in a 12 GB RTX 3060 (the original does not), 0.09 s/token; and in a **16 GB Mac mini M4**, all on the GPU, 0.17 s/token |
| Qwen4-35B-A3B BF16 | ~105 GB | 82.6 GB (43.8 GB of weights in RAM) | runs on a 90 GB PC, CPU only |

Qwen4-35B-A3B on CPU (50 threads, AVX2), same PC:

| | Prompt processing | Generation |
|---|---|---|
| llama.cpp b13077, BF16 | 38.8 tokens/s | 0.55 s/token |
| **inverenza-z, BF16** | **46 tokens/s** | **0.37 s/token** |
| inverenza-z, `.ggufz` | 37 tokens/s | 0.61 s/token |

Accuracy against llama.cpp (Qwen4-35B-A3B, `--confronta`): perplexity 4.559 vs 4.537, KL 0.016, 95% same token.
It is the same gap the engine has with itself when only the rounding changes: numerical noise of a MoE, not errors.

Qwen3-8B `.ggufz` (10.2 GB) with GgufChatGPU:

| | GPU memory | Context | Generation |
|---|---|---|---|
| RTX 3060 12 GB (Ubuntu, CUDA) | 9.7 GB VRAM | 40,960 tokens (conversation memory in RAM) | 0.09 s/token |
| Mac mini M4 16 GB (macOS, Metal) | 9.7 GB unified memory | 6,144 tokens | 0.17 s/token (before 0.26) |

Qwen3-4B on the RTX 3060, quantized with GgufChatQGPU and `.ggufz` with GgufChatGPU. Quality on wikitext (5,100 tokens,
against the original BF16, perplexity 15.606):

| Model | Weights VRAM | Perplexity | KL | Same token | RTX 3060 | Mac mini M4 |
|---|---|---|---|---|---|---|
| `.ggufz` (lossless) | 5.24 GB | 15.606 | 0 | 100% | 0.04 s/token | |
| Q8_0 | 3.98 GB | 15.669 | 0.0007 | 98.9% | | |
| Q6_K | 3.07 GB | 15.732 | 0.005 | 97.2% | | |
| Q4_K_M | 2.32 GB | 16.297 | 0.044 | 91.0% | **0.01 s/token** | **0.03 s/token** |

![Qwen3-4B: weight memory vs quality, .ggufz and quantized](docs/immagini/confronto_quantizzati.svg)

`.ggufz` loses nothing (same word 100% of the time); quantized models are smaller but drift away from the original,
the more bits they remove. Interactive version with table and explanations (Italian):
[docs/confronto_quantizzati.html](docs/confronto_quantizzati.html) (download and open it in a browser, works offline).

With a GPU the whole token is computed **on the GPU** (norms, RoPE, attention, sums): the CPU only sends the tokens and
reads back the logits. The conversation memory must then live in VRAM, so the automatic context is the most that fits
(with the 4B `.ggufz` on the 3060: 37,120 tokens; with the 8B one: 3,328 tokens, 0.04 s/token). Only below 1,024
tokens does the conversation go to RAM. For a longer, slower context give `--ctx N`; `--misto` goes back to the previous mode.

| All on GPU vs `--misto` | `--misto` (previous) | All on GPU |
|---|---|---|
| Qwen3-4B Q4_K_M, RTX 3060 | 0.03 s/token | **0.01 s/token** |
| Qwen3-4B Q4_K_M, Mac mini M4 | 0.09 s/token | **0.03 s/token** |
| Qwen3-4B `.ggufz`, RTX 3060 | 0.05 s/token | **0.04 s/token** |
| Qwen3-8B `.ggufz`, Mac mini M4 | 0.25 s/token | **0.17 s/token** |

The same holds for **GgufChat35GPU** (Qwen3.5/3.6/3.8: DeltaNet and convolutions on the GPU too) and **GgufChatQwen4GPU**
(hyper-connections, MoE experts, n-grams and QSA sparse attention too; the CPU only picks the experts and the cells to
look at, with the same code as before). It turns on only if **all** weights fit in VRAM: a small Qwen3.5 does, the real
Qwen4-35B (about 44 GB compressed) does not and stays in mixed mode. Tested on the RTX 3060 and the Mac M4 with
`--controlla`: same logits as the previous mode (difference 1e-5), same word.

### Measured only: Mistral 5 Flash (422B)

None of our engines reads this model: we only measured how much the original files would shrink with the same
method (Huffman per tensor, lossless), on random samples of the real files. Most of the weight is in experts already
stored as MXFP4, so the gain is smaller than on BF16 models. Interactive page: [docs/confronto_mistral5.html](docs/confronto_mistral5.html).

![Mistral 5 Flash: original against our method](docs/img/mistral5_en.svg)

Details (Italian): [docs/MODELLI.md](docs/MODELLI.md).

---

## Programs

| Folder | Program | What it does |
|---|---|---|
| `chat` | GgufChat | Qwen3 chat on CPU (BF16 `.gguf` or `.ggufz`) |
| `chat_quant` | GgufChatQ | like GgufChat, plus quantized Q4_K, Q5_K, Q6_K, Q8_0, F16 |
| `chat_gpu` | GgufChatGPU | Qwen3 chat on NVIDIA or Apple (Metal) GPUs |
| `chat_quant_gpu` | GgufChatQGPU | quantized Qwen3 (Q4_K, Q5_K, Q6_K, Q8_0, F16) on NVIDIA or Apple GPUs, blocks decoded inside the kernel |
| `chat_q35` | GgufChat35 | Qwen3.5 / 3.6 / 3.8 on CPU (Gated DeltaNet + attention) |
| `chat_q35_gpu` | GgufChat35GPU | Qwen3.5 / 3.6 / 3.8 on GPU (NVIDIA or Apple), what does not fit on CPU |
| `chat_qwen4` | GgufChatQwen4 | Qwen4-35B-A3B on CPU (`.gguf`) |
| `chat_qwen4_gpu` | GgufChatQwen4GPU | Qwen4-35B-A3B `.gguf` / `.ggufz`, GPU (NVIDIA or Apple) + CPU |
| `zip` | GgufZip | compress / decompress / verify `.ggufz` (also tensors over 2 GB) |
| `compressione` | GgufCompressione | analysis: how much a BF16 GGUF compresses |
| `server` | GgufServer | OpenAI-compatible API server, picks the engine by itself |
| `web` | GgufWeb | local web page to use every program |
| `lanciatore` | **inverenza-z** | **one executable for all of them**: `inverenza-z chat / server / web / zip / analisi` |

Files shared by several programs live once in `comune/`. Every program prints its version with `--version`.
The command-line options and messages are in Italian; all options are listed in [docs/USO.md](docs/USO.md).

---

## Quick start

### 0. Ready-made programs (no build)

The repository's **Releases** page has pre-built archives:

| File | For |
|---|---|
| `inverenza-z-<version>-windows-x64.zip` | Windows 10/11: **one `inverenza-z.exe`** (with .NET inside, nothing to install) plus the programs' `.dll` files, about 30 MB |
| `inverenza-z-<version>-linux-mac.tar.gz` | Linux and Mac: `inverenza-z.sh` plus the `<Name>_linux` folders, needs the .NET 8 runtime (on the Mac even without installing it, see below) |

Extract it, put the models in `modelli/` and go to step 2.

**One executable.** `inverenza-z` runs every program; `chat` picks the right engine by itself, like the server:

```
inverenza-z chat    modelli\Qwen3-4B-BF16.ggufz            (Qwen3, Qwen3.5-3.8 or Qwen4; GPU if there is one and the model fits)
inverenza-z server  modelli\Qwen3-4B-BF16.ggufz --porta 8081
inverenza-z web
inverenza-z zip     comprimi modelli\Qwen3-4B-BF16.gguf
inverenza-z analisi modelli\Qwen3-4B-BF16.gguf
inverenza-z GgufChat35GPU modelli\...                      (any program by name, with its usual options)
```

On Linux and Mac: `sh inverenza-z.sh chat modelli/Qwen3-4B-BF16.ggufz`. The engines are not copied into it: it loads the
same `.dll` files the server uses, so a model gives exactly the same answers as with the single program. All `.bat`
files use `inverenza-z.exe` when it is there (also `lanciatore\inverenza-z_exe\` after `build.bat`). The examples below use the single programs; with the
release, write `inverenza-z GgufChat ...` instead of `GgufChat.exe ...`.

### 1. Build

You need the [.NET 8 SDK](https://dotnet.microsoft.com/download/dotnet/8.0) (Ubuntu: `sudo apt install dotnet-sdk-8.0`).
Then, in the `inverenza-z` folder, one command builds all 12 programs and the single executable:

| System | Command | Output |
|---|---|---|
| Windows | double-click **`build.bat`** | `<Name>_exe\<Name>.exe` (self-contained) and `<Name>_linux\` (for the server) |
| Linux / Mac | **`sh build.sh`** | `<Name>_linux/`, started with `sh <Name>_linux/avvia.sh` |

It ends with **TUTTO COMPILATO** ("all built"). It takes a few minutes. Next to `build.bat` there is **`web.bat`**
(`sh web.sh` on Linux and Mac): it opens the web page, from which you can use every program. In Visual Studio, Rider or VS Code open
**`inverenza-z.sln`** (all programs plus the tests).

**Ready-made `.bat` files (Windows).** The `avvio\` folder has numbered shortcuts (`4 Chat - modello trascinato.bat`,
`5 Comprimi (trascina un gguf BF16).bat`, `11 Pagina web (tutti i programmi).bat`...) and every program folder has an
`Avvia <Name>.bat`. They work after `build.bat`: double-click, or drag a model onto them.

### 2. Get a model

Models are **not** in the repository and are not redistributed by this project: you download them yourself from
the official pages. Our method compresses **BF16** GGUF files. These are the official BF16 files for the models
the programs support, published by **ggml-org** (the team behind llama.cpp and the GGUF format) from the original
**Qwen** models. All of them are released under the **[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)** (as stated on their pages,
checked on 19 December 2026; check the page again before use, the license is the one on the page). Put the file in `modelli/`.

| Model | BF16 file (download) | Size | Original model and license | Programs | What it tests |
|---|---|---|---|---|---|
| Qwen3-0.6B | [Qwen3-0.6B-BF16.gguf](https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-BF16.gguf) ([page](https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF)) | 1.5 GB | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | GgufChat / GgufZip | quick first test |
| Qwen3.5-0.8B | [Qwen3.5-0.8B-BF16.gguf](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-BF16.gguf) ([page](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF)) | 1.6 GB | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | GgufChat35 / GgufZip | smallest qwen35 |
| Qwen3.5-0.8B-Base | [Qwen3.5-0.8B-Base-BF16.gguf](https://huggingface.co/ggml-org/Qwen3.5-0.8B-Base-GGUF/resolve/main/Qwen3.5-0.8B-Base-BF16.gguf) ([page](https://huggingface.co/ggml-org/Qwen3.5-0.8B-Base-GGUF)) | 1.6 GB | [Qwen/Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) | GgufChat35 / GgufZip | base model (text completion) |
| Qwen3.5-4B | [Qwen3.5-4B-BF16.gguf](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-BF16.gguf) ([page](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF)) | 8.4 GB | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | GgufChat35(GPU) / GgufZip | real qwen35 test |
| Qwen3-8B | [Qwen3-8B-BF16.gguf](https://huggingface.co/ggml-org/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-BF16.gguf) ([page](https://huggingface.co/ggml-org/Qwen3-8B-GGUF)) | 16.4 GB | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | GgufChat(GPU) / GgufZip | the model of our results table |
| Qwen3.6-27B | [Qwen3.6-27B-BF16.gguf](https://huggingface.co/ggml-org/Qwen3.6-27B-GGUF/resolve/main/Qwen3.6-27B-BF16.gguf) ([page](https://huggingface.co/ggml-org/Qwen3.6-27B-GGUF)) | 53.8 GB | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | GgufChat35(GPU) / GgufZip | tensors over 2 GB |
| Qwen3.8-27B | [Qwen3.8-27B-BF16.gguf](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-BF16.gguf) ([page](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF)) | 53.8 GB | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | GgufChat35(GPU) / GgufZip | tensors over 2 GB |
| Qwen3.6-35B-A3B | [Qwen3.6-35B-A3B-BF16.gguf](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-BF16.gguf) ([page](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF)) | 69.4 GB | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | GgufZip, GgufCompressione | compression only: it is a MoE model, the chat engines do not read it yet |

Smallest first: **Qwen3-0.6B** and **Qwen3.5-0.8B** (about 1.5 GB each) are enough to try compression and chat.
The official Qwen repositories only have already-reduced files (Q4_K_M … Q8_0): the chat programs
read them (GgufChatQ / GgufChatQGPU), but there is nothing to compress.

**Legal notes**
- inverenza-z is not affiliated with, nor endorsed by, Alibaba / the Qwen team or ggml-org. Model names and trademarks belong to their owners and are used here only to say which files work.
- Each model stays under its own license, not under the MIT license of this code.
- A `.ggufz` is the same model stored in another way (lossless). If you share a `.ggufz`, Apache 2.0 asks you to
  include a copy of the license, keep the original notices and say that the file was modified (converted to `.ggufz`).
- **If you share models compressed with inverenza-z, always use the `.ggufz` extension** (same name as the original,
  only the extension changes), as the [format specification](docs/GGUFZ_FORMAT.md#file-naming) asks: this way everyone
  knows it is a lossless copy of the original.
- Model answers can be wrong: the models come without warranty, as written in their license.

### 3. Compress (optional)

```
GgufZip.exe comprimi modelli\Qwen3-4B-BF16.gguf                                   → Qwen3-4B-BF16.ggufz
GgufZip.exe verifica modelli\Qwen3-4B-BF16.ggufz modelli\Qwen3-4B-BF16.gguf       → identical?
```

The file format is documented in [docs/GGUFZ_FORMAT.md](docs/GGUFZ_FORMAT.md).

### 4. Chat

```
GgufChat.exe modelli\Qwen3-4B-BF16.ggufz
GgufChat.exe modelli\Qwen3-4B-BF16.ggufz --temp 0 --prompt "What is the capital of Italy?"
GgufChatQwen4GPU.exe modelli\Qwen4-35B-A3B-BF16-00001-of-00003.ggufz --cpu
```

For split models give the first part: the others are found automatically.
Without `--ctx` the context is computed from the free RAM/VRAM.

### 5. API server

```
GgufServer.exe modelli\Qwen4-35B-A3B-BF16-00001-of-00003.ggufz --porta 8090
```

```
curl http://127.0.0.1:8090/v1/chat/completions -H "Content-Type: application/json" ^
     -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}], \"max_tokens\": 512}"
```

- It picks the engine by itself: Qwen3 BF16/`.ggufz` → GgufChatGPU, quantized Qwen3 → GgufChatQGPU (if the whole model fits in VRAM, otherwise GgufChatQ on CPU); `--motore Name` forces one.
- Without `--rete` it only answers the same PC. **With `--rete` always add `--chiave SECRET` too.** In the web page the **Create key** button makes a random key and **Copy** copies it.
- It reuses memory between requests: only the new part of the conversation is computed.
- `max_tokens` and `temperature` go in the request; `--max` and `--temp` are only the defaults.
- **Tool-call loops** (a small model repeating the same call forever, e.g. a script with no output): `--maxripeti 3`
  stops the 3rd identical call in a row and answers with a message instead, so the agent stops. `--presence 1.5` (or
  `presence_penalty` / `frequency_penalty` in the request) fights repetitions *inside* one answer. Both are off by default.

**With pi** (`~/.pi/agent/models.json`):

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

`contextWindow` = the `contesto N token` number the server prints at startup. Keep `maxTokens` high:
pi also uses it for the compaction summary, and with 2048 the summary gets cut.

### 6. Web page

```
GgufWeb.exe          → opens the browser on http://127.0.0.1:8080
```

Step by step: [video on YouTube](https://youtu.be/qd4TQSztrNI). Every program is there, GgufChatQGPU included;
GPU engines also have the `--misto` box. Light and dark theme (the moon/sun button), Italian or English (the IT/EN button; the first time it follows the browser language); `http://127.0.0.1:8080/#monitor`
opens the Monitor directly. With the release: `inverenza-z web`.

### 7. Mac (Apple M1 / M2 / M3 / M4)

GPU programs use the Mac GPU with **Metal**; CPU engines run as on Linux. On the Mac you use the `<Name>_linux` folders
with their `avvia.sh`.

**Setup (once).** Build with `build.bat` on a Windows PC (then copy the folder to the Mac) or, if the Mac has the
.NET 8 SDK, with `sh build.sh` on the Mac itself: the `_linux` folders work for both. Or use the release archive.

The Mac then needs the .NET 8 runtime. Two ways:

- **without installing anything:** download Microsoft's *.NET 8 Runtime, macOS Arm64, Binaries* archive
  (`dotnet-runtime-8.0.x-osx-arm64.tar.gz`) and put it, as it is, in the project's `dotnet_mac/` folder.
  The first time, `avvia.sh` extracts it there (with `dotnet_mac/prepara.sh`) and uses it: nothing goes into the system;
- or install the .NET 8 runtime for macOS Arm64 from Microsoft's site.

**Use.** Copy the project folder to the Mac (with `dotnet_mac/` and `modelli/`) and, in Terminal:

```
cd inverenza-z/chat_gpu/GgufChatGPU_linux
sh avvia.sh --provagpu                                    → tests the Metal kernels against the CPU: must say TUTTO OK
sh avvia.sh ../../modelli/Qwen3-8B-BF16.ggufz             → chat, all on the Mac GPU
sh avvia.sh ../../modelli/Qwen3-8B-BF16.ggufz --bench     → matrix multiplication speed
cd ../../chat_quant_gpu/GgufChatQGPU_linux
sh avvia.sh ../../modelli/Qwen3-4B-Q4_K_M.gguf            → quantized on the Mac GPU (Q4_K_M: 0.03 s/token)
cd ../../chat_gpu/GgufChatGPU_linux
sh ../../web/GgufWeb_linux/avvia.sh                  → web page (opens the browser)
```

Compressing on the Mac: `sh inverenza-z/zip/GgufZip_linux/avvia.sh comprimi model.gguf`.

Good to know:

- **Unified memory:** the GPU uses the Mac's own RAM; macOS gives it about 70–75% (11.8 GB on a 16 GB Mac). Qwen3-4B
  (BF16 or `.ggufz`) fits, Qwen3-8B only compressed (10.2 GB): the 16.4 GB BF16 8B does not.
- The model memory is **locked in RAM**: macOS does not compress it or swap it out even with the browser open (without
  the lock the chat went from 0.26 to 1.7 s/token). If memory is needed, macOS squeezes the other programs.
- The automatic context uses the memory that is really free (leaving 1 GB to macOS): with the browser closed it is longer.
- The GPU needs a Mac with Apple silicon (M1 or later). Tested on a Mac mini M4 (16 GB).
- On the Mac `--bench` also counts the wait after each multiplication (about 0.16 ms each): the real speed is the chat's.
- Right after a big download macOS may leave little free memory for a few minutes: if the program says there is not
  enough, wait a little and try again.

---

## How it is verified

- **Automatic tests:** `dotnet run --project test/Prove` (after building) checks in under a minute: compression
  (compress → verify → decompress, identical file), all 8 engines on tiny fake models (BF16, Q8_0, IQ4_NL, `.ggufz`,
  split in parts) against an independent numpy reference, that a `.ggufz` gives **exactly the same logits** as its
  `.gguf`, that the server, web page and analysis tool answer, and that the single executable gives the same results. If **Qwen3-0.6B** and **Qwen3.5-0.8B** (the BF16 files of
  *2. Get a model*) are in `modelli/`, they also run on these real models (about 3 minutes): compressed file identical,
  "The capital of France is" → " Paris" in every engine, CPU logits **bit-identical** across all engines and the `.ggufz`,
  same answer at temperature 0. `-- --senza-veri` skips them. On GitHub they run by themselves at every push and pull
  request (without the real models and without a GPU). Add `-- --gpu` to test a real GPU too.
- Every architecture is checked on **fake models** (random weights) against numpy: differences between 1e-6 and 4e-5
  with the conversation memory in FP16, as the engines keep it.
- `.ggufz` files are verified byte by byte (`GgufZip verifica`) and weight by weight (`GgufChat --controlla`).
- On real models: comparison with llama.cpp with `--confronta` (perplexity, KL, same token %).
- GPU: `--provagpu` tests every kernel (BF16, compressed, attention) against the CPU, on NVIDIA and Apple (Metal);
  `--controlla` compares GPU and CPU on every matrix of the loaded model and, with the all-on-GPU path, a whole piece
  of text against the previous mode (same logits up to rounding, same word).
- GgufChat35GPU and GgufChatQwen4GPU: `--gpufinta` runs the same "all on GPU" path with the operations on the CPU
  (the same as the kernels), so it can be tested without a GPU; `--controlla` then tests it on the real GPU.
- Quantized on GPU: `--provagpu` also simulates the fast kernels thread by thread on the CPU before running them on the GPU.

## Documentation

- [docs/USO.md](docs/USO.md) — every program and every option (Italian)
- [docs/MODELLI.md](docs/MODELLI.md) — formats read, models tested, speeds (Italian)
- [docs/GGUFZ_FORMAT.md](docs/GGUFZ_FORMAT.md) — the `.ggufz` file format
- [docs/confronto_mistral5.html](docs/confronto_mistral5.html) — measurement only: how much Mistral 5 Flash (422B) would weigh with our method, part by part (Italian, interactive page: download it and open it in a browser; no engine of ours reads that model)
- [CHANGELOG.md](CHANGELOG.md) — what changes in each version
- [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) — how to contribute and how to report a security problem
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — code and ideas from other projects (llama.cpp/ggml, Qwen, DFloat11)

## License

MIT — see [LICENSE](LICENSE). Each model has its own license (the ones listed in *2. Get a model* are Apache 2.0).

## A note from the author

PS: I am not a programmer: without Ai or Si I would never have managed to build this project. I only had a small idea, and I was lucky enough to follow real Italian programmers on YouTube who made me want to work with Ai or Si. My machines are too small for serious tests! So, if I were you, I would experiment: just ask Ai or Si whether the model can be compressed and whether it is worth it. Play, study and don't give up: when you have an idea you have to try to make it, it doesn't matter if it doesn't work in the end, what matters is trying. Sometimes you lose, sometimes you win, but if you don't know how to lose you will never know how to win!

I created this project because I have a fixation: I always want the best, even if I have to wait. The hardware I can use is very small, but I like to go all the way, so as close to the original as possible!!

I also have to apologize to Salvatore: he is the one who made me want to work with Ai or Si, and I am sorry for taking the liberty of contacting him: "Sorry".
