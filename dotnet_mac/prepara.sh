# prepara.sh — SOLO sul Mac: .NET 8 portatile per i programmi di inverenza-z, senza installare niente nel sistema.
# Lo richiamano gli avvia.sh (con R = questa cartella). La prima volta estrae qui l'archivio ufficiale Microsoft
# dotnet-runtime-8.0.x-osx-arm64.tar.gz; poi mette questo dotnet davanti nel PATH (anche per i programmi lanciati da GgufWeb).
if [ ! -f "$R/dotnet" ]; then
  A=$(ls "$R"/dotnet-runtime-*-osx-arm64.tar.gz 2>/dev/null | head -1)
  if [ -z "$A" ]; then
    command -v dotnet >/dev/null 2>&1 && return 0          # .NET 8 già installato nel sistema: si usa quello
    echo "Manca .NET 8: metti l'archivio dotnet-runtime-8.0.x-osx-arm64.tar.gz in $R"
    echo "oppure installa il runtime .NET 8 per macOS Arm64 dal sito di Microsoft. - .NET 8 is missing: put the archive there or install the .NET 8 runtime."
    return 1
  fi
  echo "Prima volta su questo Mac: preparo .NET 8 in $R ..."
  xattr -dr com.apple.quarantine "$R" 2>/dev/null
  tar -xzf "$A" -C "$R" || { echo "Non riesco a estrarre $A"; return 1; }
  xattr -dr com.apple.quarantine "$R" 2>/dev/null
  echo "Fatto."
fi
[ -x "$R/dotnet" ] || chmod +x "$R/dotnet" 2>/dev/null
export DOTNET_ROOT="$R"
export PATH="$R:$PATH"
export DOTNET_CLI_TELEMETRY_OPTOUT=1
