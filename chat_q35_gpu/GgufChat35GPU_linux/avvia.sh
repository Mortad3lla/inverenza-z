#!/bin/sh
# Uso: ./avvia.sh modello-00001-of-00002.gguf [--max 3000] [--ctx N, senza = automatico] [--vram 10] [--cpu] [--controlla] [--pensa] [--prompt "domanda"]
if [ -z "$1" ]; then
  echo "Uso: ./avvia.sh modello.gguf  (qwen35: Qwen3.5/3.6/3.8, BF16 o .ggufz; se diviso indica la parte -00001-of-...)  [opzioni]"
  exit 1
fi
M="$1"; shift
if [ "$(uname)" = "Darwin" ]; then R="$(cd "$(dirname "$0")/../.." && pwd)/dotnet_mac"; . "$R/prepara.sh" || exit 1; fi   # Mac: .NET portatile
exec dotnet "$(dirname "$0")/GgufChat35GPU.dll" "$M" --max 3000 "$@"
