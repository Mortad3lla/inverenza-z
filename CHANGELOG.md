# Changelog

All notable changes to this project are listed here. Versions follow [Semantic Versioning](https://semver.org/);
the version number lives in `Directory.Build.props` and every program prints it with `--version`.

## [0.1.0] - 2026-12-20

First numbered version. It collects everything built so far.

### Single executable
- **inverenza-z** (`lanciatore/`): one executable for every program: `inverenza-z chat / server / web / zip / analisi`
  or any program by name. `chat` picks the engine with the same rules as the server. It loads the programs' own `.dll`
  files, so results are identical. The Windows release is now one `inverenza-z.exe` plus the `.dll` files: about
  30 MB instead of 388 MB. Linux/Mac: `inverenza-z.sh`.

### Engines
- **GgufChat / GgufChatQ**: Qwen3 on CPU, from BF16 `.gguf`, `.ggufz`, and (GgufChatQ) Q4_K, Q5_K, Q6_K, Q8_0, F16.
- **GgufChatGPU / GgufChatQGPU**: Qwen3 on NVIDIA GPUs (hand-written PTX through the driver, no CUDA Toolkit) and on
  Apple M1–M4 GPUs (Metal); compressed weights decoded inside the kernel; quantized blocks decoded inside the kernel.
- **GgufChat35 / GgufChat35GPU**: Qwen3.5 / 3.6 / 3.8 (Gated DeltaNet + gated attention), split models.
- **GgufChatQwen4 / GgufChatQwen4GPU**: Qwen4-35B-A3B (`qwen4exp`: MoE, hyper-connections, n-gram table, QSA sparse attention).
- Whole token on the GPU when all weights fit in VRAM (`--misto` for the previous mixed mode).
- Automatic context from free RAM/VRAM; FP16 conversation memory; faster CPU attention and matrix products.
- `--confronta`: perplexity, KL and same-token % against llama.cpp (`.kld` files).

### Compression
- **GgufZip**: lossless `.ggufz` (Huffman-coded BF16 exponents), −33% on Qwen3-4B, verified identical.
- **GgufCompressione**: how much a BF16 GGUF can be compressed.

### Server and web page
- **GgufServer**: OpenAI-compatible API (chat, completions, streaming, tool calling, `reasoning_content`), picks the
  engine by itself (GgufChatQGPU for quantized Qwen3 when it fits in VRAM).
- **GgufWeb**: local web page for every program, with CPU/RAM/VRAM/GPU monitor and the `--misto` option.
  New look: top bar with version and Programs/Monitor switch, light and dark theme, status bar, line icons,
  `#monitor` address to open the monitor directly.
- GgufServer `--maxripeti N`: stops the N-th identical tool call in a row (tool-call loops of small models) and answers
  with a message instead. `--presence X` and `presence_penalty` / `frequency_penalty` in requests. Both off by default;
  also in GgufWeb.

### Project
- Automatic tests (`test/Prove`): compression round trip, all 8 engines against numpy on tiny fake models,
  `.ggufz` = `.gguf` logits, server and web page. They also run on GitHub Actions at every push and pull request.
  With Qwen3-0.6B and Qwen3.5-0.8B (official BF16) in `modelli/` they also check real models: identical compression,
  " Paris" as next word, bit-identical CPU logits across all engines, same answer at temperature 0 (`--senza-veri` skips).
- Release archives for Windows (self-contained `.exe`) and Linux/Mac, built by GitHub Actions from a version tag.
- Less duplicated code: tokenizer (8 copies in 3 versions), PC memory (8), weight matrices (7) and the Qwen3.5/Qwen4 PTX
  kernels (2) now live once in `comune/` (about 3,100 lines less); results are bit-identical.
- One GGUF header reader (`comune/LettoreGguf.cs`) for the 8 engines, GgufZip, GgufCompressione,
  GgufServer, GgufWeb and `inverenza-z` (it was repeated in 13 places; about 450 lines less).
- GgufServer and `inverenza-z` use the engines through two interfaces (`comune/contratto/IMotore.cs`, small library
  `InverenzaZ.Contratto.dll`) instead of looking up methods and fields by name; same answers as before with every engine.
- One command-line option reader (`comune/Opzioni.cs`) for the 8 engines, GgufServer and GgufWeb: a missing value or a
  wrong number gives a clear message and exit code 1 (before: a crash with a stack trace); decimals take a dot or a comma
  (`--temp 0,7` used to become 7 in the engines); an unknown option is reported and skipped (before it was taken as the
  model file name). Three new tests.
- More shared code in `comune/`: `Dequant` (Qwen4), `MatriceQ` (GgufChatQ/QGPU), `Qwen35.cs` (GgufChat35/35GPU),
  `Strato` (the 4 Qwen3 engines), `Confronta` (now one copy: `--confronta testo.txt --salva base.kld` works in all
  8 engines, before only in GgufChatQGPU). About 740 lines less, same logits.
- Program folders without the `gguf_` prefix: `chat`, `chat_quant`, `chat_gpu`, `chat_quant_gpu`, `chat_q35`,
  `chat_q35_gpu`, `chat_qwen4`, `chat_qwen4_gpu`, `zip`, `compressione`, `server`, `web`. Program names
  (GgufChat, GgufServer, ...) and the `<Name>_exe` / `<Name>_linux` folders do not change.
- GgufWeb: **Create key** / **Copy** buttons next to the GgufServer API key (random `sk-…` key from the browser crypto generator).
- GgufWeb in English too: IT/EN button in the header, remembered; the first time it follows the browser language.
  The output of the started programs stays in Italian.
- The timing line after each answer (all 8 engines, one copy in `comune/Prestazioni.cs`) and the server log now also show
  the real tokens per second, for the prompt and for the answer: `... = 0.04 s/token (22.8 token/s)`.
- GPU engines: without `--ctx`, the context is the most that fits in VRAM down to 1,024 tokens (was 4,096), so the token
  stays all on the GPU (Qwen3-8B `.ggufz` on an RTX 3060: 3,328 tokens, 0.04 s/token instead of 0.09). The rule is in
  `comune/ContestoGpu.cs`; the engine prints the `--ctx` to use for a longer, slower context.
- GgufZipGrande merged into **GgufZip**: one program, reads tensors in 512 MB pieces (tensors over 2 GB too), same `.ggufz`
  bytes as before (checked by sha256 in the tests). The `zip_grande` folder is gone; `inverenza-z zip` runs GgufZip.
- `compila.bat` / `compila.sh` are now `build.bat` / `build.sh`; new `web.bat` / `web.sh` next to them open the web page.
- `inverenza-z.sln`, shared files in `comune/`, `--version` in every program, `.ggufz` format specification,
  English README (Italian in `README.it.md`), shortcuts moved to `avvio/`.
- Mac: `avvia.sh` and `inverenza-z.sh` also use a .NET 8 runtime installed in the system when `dotnet_mac/` has no
  runtime archive (before they stopped with an error).
- `.ggufz` format specification: *File naming* rules (the `.ggufz` extension is only for files that follow the format).
- New test option `--logit` / `--logit1` in the Qwen3 engines (the Qwen3.5 and Qwen4 engines already had it).

[0.1.0]: https://github.com/Mortad3lla/inverenza-z/releases/tag/v0.1.0
