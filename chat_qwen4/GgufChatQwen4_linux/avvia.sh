#!/bin/sh
# Uso: ./avvia.sh Qwen4-35B-A3B-Q8_0-00001-of-0000N.gguf [--engram file.gguf] [--max 3000] [--ctx N, senza = automatico] [--pensa] [--prompt "domanda"]
if [ -z "$1" ]; then
  echo "Uso: ./avvia.sh modello.gguf  (Qwen4-35B-A3B, se diviso indica la parte -00001-of-...)  [opzioni]"
  exit 1
fi
M="$1"; shift
if [ "$(uname)" = "Darwin" ]; then R="$(cd "$(dirname "$0")/../.." && pwd)/dotnet_mac"; . "$R/prepara.sh" || exit 1; fi   # Mac: .NET portatile
exec dotnet "$(dirname "$0")/GgufChatQwen4.dll" "$M" --max 3000 "$@"
