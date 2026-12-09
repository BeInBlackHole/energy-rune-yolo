@echo off
setlocal
set "YOLO_PYTHON=D:\envs\yolo\Scripts\python.exe"
if not exist "%YOLO_PYTHON%" (
  echo YOLO Python was not found at %YOLO_PYTHON%.
  pause
  exit /b 1
)
"%YOLO_PYTHON%" -B "%~dp0server.py" --open
if errorlevel 1 pause
