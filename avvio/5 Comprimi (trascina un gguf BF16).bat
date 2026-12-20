@echo off
chcp 65001 >nul
title Comprimi
set "Z=%~dp0..\"
if "%~1"=="" (
    echo Trascina un modello .gguf BF16 sopra questo file: crea il .ggufz accanto.
    pause
    exit /b 1
)
set "U=%~dp0..\inverenza-z.exe"
if not exist "%U%" set "U=%~dp0..\lanciatore\inverenza-z_exe\inverenza-z.exe"
if exist "%U%" goto :unico
"%Z%zip\GgufZip_exe\GgufZip.exe" comprimi "%~1"
goto :fatto
:unico
"%U%" GgufZip comprimi "%~1"
:fatto
echo.
pause
