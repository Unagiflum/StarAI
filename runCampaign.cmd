@echo off
setlocal
set "STARAI_DATA_DIR=%TEMP%\StarAI-Campaign"
set "CUDA_VISIBLE_DEVICES=-1"
call "%~dp0runGPU.cmd"
exit /b %ERRORLEVEL%
