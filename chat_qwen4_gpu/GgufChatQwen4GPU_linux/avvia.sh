#!/bin/sh
# Uso: ./avvia.sh Qwen4-35B-A3B-BF16-00001-of-00003.ggufz [--max 3000] [--ctx N, senza = automatico] [--vram 10] [--cpu] [--controlla] [--pensa] [--engram file] [--prompt "domanda"]
if [ -z "$1" ]; then
  echo "Uso: ./avvia.sh modello-00001-of-0000N.ggufz  (Qwen4-35B-A3B, parti .ggufz o .gguf)  [opzioni]"
  exit 1
fi
M="$1"; shift
if [ "$(uname)" = "Darwin" ]; then R="$(cd "$(dirname "$0")/../.." && pwd)/dotnet_mac"; . "$R/prepara.sh" || exit 1; fi   # Mac: .NET portatile
exec dotnet "$(dirname "$0")/GgufChatQwen4GPU.dll" "$M" --max 3000 "$@"
