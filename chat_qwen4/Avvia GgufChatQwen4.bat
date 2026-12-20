@echo off
chcp 65001 >nul
title GgufChatQwen4 - Qwen4-35B-A3B su CPU
set "EXE=%~dp0GgufChatQwen4_exe\GgufChatQwen4.exe"
if "%~1"=="" (
    echo Trascina sul file la prima parte del modello, cioe -00001-of-...gguf
    pause
    exit /b 1
)
echo Scrivi "esci" per chiudere.
echo.
set "U=%~dp0..\inverenza-z.exe"
if not exist "%U%" set "U=%~dp0..\lanciatore\inverenza-z_exe\inverenza-z.exe"
if exist "%U%" goto :unico
"%EXE%" "%~1" --max 3000
goto :fatto
:unico
"%U%" GgufChatQwen4 "%~1" --max 3000
:fatto
echo.
pause
