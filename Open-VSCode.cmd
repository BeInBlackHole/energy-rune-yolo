@echo off
setlocal
where code >nul 2>nul
if errorlevel 1 (
  echo Open Energy-Rune.code-workspace from VS Code: File - Open Workspace from File.
  pause
  exit /b 1
)
call code --new-window "%~dp0Energy-Rune.code-workspace"
