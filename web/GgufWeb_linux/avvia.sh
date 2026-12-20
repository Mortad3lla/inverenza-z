#!/bin/sh
# Avvia la pagina web con tutti i programmi: apri nel browser http://localhost:8080
# Opzioni: --porta 8090  --radice ~/inferenza  --noapri
if [ "$(uname)" = "Darwin" ]; then R="$(cd "$(dirname "$0")/../.." && pwd)/dotnet_mac"; . "$R/prepara.sh" || exit 1; fi   # Mac: .NET portatile
exec dotnet "$(dirname "$0")/GgufWeb.dll" "$@"
