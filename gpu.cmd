@echo off
setlocal
cd /d "%~dp0"
if not defined REPO_EQUIPO set "REPO_EQUIPO=C:\claudeskills\WhoisJson-Hackathon"
if not defined PYTHON_GPU set "PYTHON_GPU=%REPO_EQUIPO%\.venv\Scripts\python.exe"
if not defined DATA_DIR set "DATA_DIR=%REPO_EQUIPO%\data"
if exist "%~dp0..\..\work\python_deps\lightgbm" set "PYTHONPATH=%~dp0..\..\work\python_deps;%PYTHONPATH%"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "QUICK="
if not exist "%PYTHON_GPU%" (
  echo Falta el interprete CUDA. Define PYTHON_GPU con la ruta a python.exe.
  exit /b 2
)
if /i "%~1"=="entrenar" goto entrenar
if /i "%~1"=="verificar" goto verificar
echo Uso: gpu.cmd verificar ^| entrenar
exit /b 2

:verificar
"%PYTHON_GPU%" -u -m train.verificar_mezcla --data "%DATA_DIR%" --modelos models --salida "runs\verificacion_manual" --ref-hiroshi "%REPO_EQUIPO%\runs\blend\hiroshi_exp21_22c.zip" --ref-joaquin "%REPO_EQUIPO%\runs\gpu_sweep\exp-1206-095628\final-1206-1510\submission.zip" --ref-mezcla "%REPO_EQUIPO%\runs\blend\mezcla_50_50\submission.zip"
exit /b %errorlevel%

:entrenar
"%PYTHON_GPU%" -u -m train.correr_entrega --data "%DATA_DIR%"
exit /b %errorlevel%
