@echo off
chcp 65001 >nul
title Decomprimi
set "Z=%~dp0..\"
if "%~1"=="" (
    echo Trascina un file .ggufz sopra questo file: crea NOME_ricostruito.gguf accanto.
    pause
    exit /b 1
)
set "U=%~dp0..\inverenza-z.exe"
if not exist "%U%" set "U=%~dp0..\lanciatore\inverenza-z_exe\inverenza-z.exe"
if exist "%U%" goto :unico
"%Z%zip\GgufZip_exe\GgufZip.exe" decomprimi "%~1"
goto :fatto
:unico
"%U%" GgufZip decomprimi "%~1"
:fatto
echo.
pause
