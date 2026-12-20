@echo off
chcp 65001 >nul
title Chat modello a scelta
set "Z=%~dp0..\"
if "%~1"=="" (
    echo Trascina un modello .gguf o .ggufz sopra questo file.
    pause
    exit /b 1
)
set "U=%~dp0..\inverenza-z.exe"
if not exist "%U%" set "U=%~dp0..\lanciatore\inverenza-z_exe\inverenza-z.exe"
if exist "%U%" goto :unico
"%Z%chat_quant\GgufChatQ_exe\GgufChatQ.exe" "%~1" --max 300
goto :fatto
:unico
"%U%" GgufChatQ "%~1" --max 300
:fatto
echo.
pause
