#!/bin/sh
# inverenza-z su Linux e Mac: tutti i programmi da un solo comando (come inverenza-z.exe su Windows).
#   sh inverenza-z.sh chat   modelli/Qwen3-4B-BF16.ggufz
#   sh inverenza-z.sh server modelli/Qwen3-4B-BF16.ggufz --porta 8081
#   sh inverenza-z.sh web
#   sh inverenza-z.sh --help
# Serve .NET 8 (Ubuntu: sudo apt install dotnet-runtime-8.0; sul Mac usa da solo quello portatile di dotnet_mac).
Z="$(cd "$(dirname "$0")" && pwd)"
if [ "$(uname)" = "Darwin" ]; then R="$Z/dotnet_mac"; . "$R/prepara.sh" || exit 1; fi
exec dotnet "$Z/lanciatore/inverenza-z_linux/inverenza-z.dll" "$@"
