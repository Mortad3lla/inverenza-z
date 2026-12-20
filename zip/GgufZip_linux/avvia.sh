#!/bin/sh
# Uso:
#   ./avvia.sh comprimi   modello.gguf  [uscita.ggufz]
#   ./avvia.sh decomprimi modello.ggufz [uscita.gguf]
#   ./avvia.sh verifica   modello.ggufz originale.gguf
if [ "$(uname)" = "Darwin" ]; then R="$(cd "$(dirname "$0")/../.." && pwd)/dotnet_mac"; . "$R/prepara.sh" || exit 1; fi   # Mac: .NET portatile
exec dotnet "$(dirname "$0")/GgufZip.dll" "$@"
