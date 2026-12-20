#!/bin/sh
# Compila tutti i programmi per Linux e Mac: cartelle <Nome>_linux, da avviare con il loro avvia.sh.
# Serve il .NET 8 SDK: https://dotnet.microsoft.com/download/dotnet/8.0  (Ubuntu: sudo apt install dotnet-sdk-8.0)
Z="$(cd "$(dirname "$0")" && pwd)"
if ! command -v dotnet >/dev/null 2>&1 || [ -z "$(dotnet --list-sdks 2>/dev/null)" ]; then
  echo "Manca il .NET 8 SDK. Scaricalo da https://dotnet.microsoft.com/download/dotnet/8.0 e riprova."
  exit 1
fi
ERRORI=0
for P in chat:GgufChat chat_quant:GgufChatQ chat_gpu:GgufChatGPU chat_quant_gpu:GgufChatQGPU \
         chat_q35:GgufChat35 \
         chat_q35_gpu:GgufChat35GPU chat_qwen4:GgufChatQwen4 chat_qwen4_gpu:GgufChatQwen4GPU \
         zip:GgufZip compressione:GgufCompressione \
         server:GgufServer web:GgufWeb lanciatore:inverenza-z; do
  D=${P%%:*}; N=${P##*:}
  echo "=== $N"
  if ! dotnet publish "$Z/$D/$N.csproj" -c Release -p:UseAppHost=false -o "$Z/$D/${N}_linux" -v q -nologo -clp:ErrorsOnly; then
    ERRORI=$((ERRORI + 1)); echo "  ERRORE: $N"
  fi
  chmod +x "$Z/$D/${N}_linux/avvia.sh" 2>/dev/null
done
echo
if [ $ERRORI -eq 0 ]; then echo "TUTTO COMPILATO. Metti i modelli in $Z/modelli/ e avvia per esempio: sh chat/GgufChat_linux/avvia.sh modelli/Qwen3-4B-BF16.ggufz"
else echo "ATTENZIONE: $ERRORI compilazioni non riuscite, vedi sopra."; fi
exit $ERRORI
