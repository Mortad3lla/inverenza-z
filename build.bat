@echo off
chcp 65001 >nul
title Compila inverenza-z
rem Compila tutti i programmi: cartelle <Nome>_exe (programmi autonomi per Windows) e <Nome>_linux (dll per Linux, Mac e GgufServer).
rem lanciatore\inverenza-z_exe\inverenza-z.exe e' l'eseguibile unico: inverenza-z chat / server / web / zip / analisi.
rem Serve il .NET 8 SDK: https://dotnet.microsoft.com/download/dotnet/8.0
set "Z=%~dp0"
set ERRORI=0
where dotnet >nul 2>nul || goto :nodotnet
dotnet --list-sdks | findstr /r "^[0-9]" >nul || goto :nodotnet

for %%P in (chat:GgufChat chat_quant:GgufChatQ chat_gpu:GgufChatGPU chat_quant_gpu:GgufChatQGPU chat_q35:GgufChat35 chat_q35_gpu:GgufChat35GPU chat_qwen4:GgufChatQwen4 chat_qwen4_gpu:GgufChatQwen4GPU zip:GgufZip compressione:GgufCompressione server:GgufServer web:GgufWeb lanciatore:inverenza-z) do (
  for /f "tokens=1,2 delims=:" %%a in ("%%P") do call :uno %%a %%b
)
echo.
if %ERRORI%==0 (echo TUTTO COMPILATO. Metti i modelli in "%Z%modelli\" e usa i .bat numerati.) else (echo ATTENZIONE: %ERRORI% compilazioni non riuscite, vedi sopra.)
echo.
pause
exit /b %ERRORI%

:uno
echo === %2
dotnet publish "%Z%%1\%2.csproj" -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:EnableCompressionInSingleFile=true -p:DebugType=none -o "%Z%%1\%2_exe" -v q -nologo -clp:ErrorsOnly
if errorlevel 1 (set /a ERRORI+=1 & echo   ERRORE: %2 per Windows)
dotnet publish "%Z%%1\%2.csproj" -c Release -p:UseAppHost=false -o "%Z%%1\%2_linux" -v q -nologo -clp:ErrorsOnly
if errorlevel 1 (set /a ERRORI+=1 & echo   ERRORE: %2 per Linux/Mac)
exit /b 0

:nodotnet
echo Manca il .NET 8 SDK. Scaricalo da https://dotnet.microsoft.com/download/dotnet/8.0 e riprova.
pause
exit /b 1
