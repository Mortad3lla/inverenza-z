@echo off
chcp 65001 >nul
title Inverenza-z - pagina web
set "U=%~dp0..\inverenza-z.exe"
if not exist "%U%" set "U=%~dp0..\lanciatore\inverenza-z_exe\inverenza-z.exe"
if exist "%U%" goto :unico
"%~dp0..\web\GgufWeb_exe\GgufWeb.exe"
goto :fatto
:unico
"%U%" GgufWeb
:fatto
pause
