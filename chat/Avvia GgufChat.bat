@echo off
chcp 65001 >nul
title GgufChat - Qwen3 compresso
set "EXE=%~dp0GgufChat_exe\GgufChat.exe"
set "MODELLO=%~dp0..\modelli\Qwen3-4B-BF16.ggufz"
if not "%~1"=="" set "MODELLO=%~1"
if not exist "%MODELLO%" (
    echo Modello non trovato: %MODELLO%
    pause
    exit /b 1
)
echo Scrivi "esci" per chiudere.
echo.
set "U=%~dp0..\inverenza-z.exe"
if not exist "%U%" set "U=%~dp0..\lanciatore\inverenza-z_exe\inverenza-z.exe"
if exist "%U%" goto :unico
"%EXE%" "%MODELLO%" --max 300
goto :fatto
:unico
"%U%" GgufChat "%MODELLO%" --max 300
:fatto
echo.
pause
