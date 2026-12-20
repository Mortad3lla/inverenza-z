#!/bin/sh
# Uso: ./avvia.sh modello.ggufz [--max 300] [--temp 0.7] [--ctx N, senza = automatico] [--pensa] [--prompt "domanda"]
if [ -z "$1" ]; then
  echo "Uso: ./avvia.sh modello.ggufz  (oppure modello.gguf)  [opzioni]"
  exit 1
fi
M="$1"; shift
if [ "$(uname)" = "Darwin" ]; then R="$(cd "$(dirname "$0")/../.." && pwd)/dotnet_mac"; . "$R/prepara.sh" || exit 1; fi   # Mac: .NET portatile
exec dotnet "$(dirname "$0")/GgufChat.dll" "$M" --max 300 "$@"
