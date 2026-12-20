@echo off
chcp 65001 >nul
title Verifica
set "Z=%~dp0..\"
set "U=%~dp0..\inverenza-z.exe"
if not exist "%U%" set "U=%~dp0..\lanciatore\inverenza-z_exe\inverenza-z.exe"
if exist "%U%" goto :unico
"%Z%zip\GgufZip_exe\GgufZip.exe" verifica "%Z%modelli\Qwen3-4B-BF16.ggufz" "%Z%modelli\Qwen3-4B-BF16.gguf"
goto :fatto
:unico
"%U%" GgufZip verifica "%Z%modelli\Qwen3-4B-BF16.ggufz" "%Z%modelli\Qwen3-4B-BF16.gguf"
:fatto
echo.
pause
