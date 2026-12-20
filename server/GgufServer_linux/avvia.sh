#!/bin/sh
# Server API compatibile OpenAI: altri programmi usano il modello su http://127.0.0.1:8081/v1
# Esempio:  sh avvia.sh ~/inferenza/modelli/Qwen3-8B-BF16.ggufz --porta 8081
# Opzioni:  --porta N  --rete (anche dagli altri PC)  --chiave SEGRETO  --ctx N (senza: automatico)  --max 2048  --temp 0.7  --pensa  --cpu  --vram GB  --engram file.gguf
if [ "$(uname)" = "Darwin" ]; then R="$(cd "$(dirname "$0")/../.." && pwd)/dotnet_mac"; . "$R/prepara.sh" || exit 1; fi   # Mac: .NET portatile
exec dotnet "$(dirname "$0")/GgufServer.dll" "$@"
