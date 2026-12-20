@echo off
rem Apre la pagina web di inverenza-z (GgufWeb): da qui si usano tutti i programmi. Prima serve build.bat.
chcp 65001 >nul
title inverenza-z - pagina web
set "U=%~dp0inverenza-z.exe"
if not exist "%U%" set "U=%~dp0lanciatore\inverenza-z_exe\inverenza-z.exe"
if exist "%U%" goto :unico
if exist "%~dp0web\GgufWeb_exe\GgufWeb.exe" ("%~dp0web\GgufWeb_exe\GgufWeb.exe") else (echo Programmi non trovati: lancia prima build.bat)
goto :fatto
:unico
"%U%" GgufWeb
:fatto
pause
