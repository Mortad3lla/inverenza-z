#!/bin/sh
# Uso: sh avvia.sh modello.gguf (Q4_K_M, Q6_K, Q8_0, F16, BF16) | modello.ggufz [--max 300] [--temp 0.7] [--ctx N, senza = automatico] [--pensa] [--prompt "domanda"]
#      sh avvia.sh --provagpu          (prova i kernel GPU senza modello, compresi quelli dei quantizzati)
#      sh avvia.sh modello --controlla (GPU contro CPU su tutte le matrici)   --bench (velocita)   --cpu (senza GPU)
if [ -z "$1" ]; then
  echo "Uso: sh avvia.sh modello.gguf  (quantizzato, F16, BF16 o .ggufz)  [opzioni]   |   sh avvia.sh --provagpu"
  exit 1
fi
M="$1"; shift
if [ "$(uname)" = "Darwin" ]; then R="$(cd "$(dirname "$0")/../.." && pwd)/dotnet_mac"; . "$R/prepara.sh" || exit 1; fi   # Mac: .NET portatile
exec dotnet "$(dirname "$0")/GgufChatQGPU.dll" "$M" --max 300 "$@"
