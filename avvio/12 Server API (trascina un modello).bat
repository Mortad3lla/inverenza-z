@echo off
chcp 65001 >nul
title GgufServer - server API
set "Z=%~dp0..\"
if "%~1"=="" (
    echo Trascina un modello .gguf o .ggufz sopra questo file.
    echo Si apre il server API sulla porta 8081: gli altri programmi usano http://127.0.0.1:8081/v1
    pause
    exit /b
)
set /p PORTA="Porta [8081]: "
if "%PORTA%"=="" set "PORTA=8081"
set "U=%~dp0..\inverenza-z.exe"
if not exist "%U%" set "U=%~dp0..\lanciatore\inverenza-z_exe\inverenza-z.exe"
if exist "%U%" goto :unico
"%Z%server\GgufServer_exe\GgufServer.exe" "%~1" --porta %PORTA%
goto :fatto
:unico
"%U%" GgufServer "%~1" --porta %PORTA%
:fatto
pause
