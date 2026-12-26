@echo off
setlocal
chcp 65001 >nul
title ThyroidAI Web Demosu - Kurulum

set "PYTHONUTF8=1"
set "NO_PAUSE=0"
for %%A in (%*) do (
    if /i "%%~A"=="--no-pause" set "NO_PAUSE=1"
)

for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "VENV_PY=%ROOT%\.venv\Scripts\python.exe"

echo ============================================================
echo   ThyroidAI FET312 - Web Demosu Kurulumu
echo   Kok Dizin: %ROOT%
echo ============================================================
echo.

if exist "%VENV_PY%" goto HAVE_VENV

set "SYS_PY="
where py >nul 2>&1
if errorlevel 1 goto TRY_PYTHON
py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3,11) else 1)" >nul 2>&1
if not errorlevel 1 set "SYS_PY=py -3"

:TRY_PYTHON
if defined SYS_PY goto CREATE_VENV
where python >nul 2>&1
if errorlevel 1 goto NO_PYTHON
python -c "import sys; raise SystemExit(0 if sys.version_info >= (3,11) else 1)" >nul 2>&1
if not errorlevel 1 set "SYS_PY=python"

:NO_PYTHON
if not defined SYS_PY (
    echo [HATA] Python 3.11 veya uzeri bulunamadi.
    echo Lutfen https://www.python.org/downloads/ adresinden Python 3.11+ kurun
    echo ve kurulumda "Add python.exe to PATH" secenegini isaretleyin.
    goto END_ERR
)

:CREATE_VENV
echo [KURULUM] Sanal ortam olusturuluyor: .venv
%SYS_PY% -m venv "%ROOT%\.venv"
if errorlevel 1 (
    echo [HATA] .venv olusturulamadi.
    goto END_ERR
)
goto CHECK_PKGS

:HAVE_VENV
echo [OK] Mevcut sanal ortam bulundu: .venv
"%VENV_PY%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3,11) else 1)" >nul 2>&1
if errorlevel 1 (
    echo [HATA] Mevcut .venv Python 3.11+ degil. Lutfen .venv klasorunu silip tekrar calistirin.
    goto END_ERR
)

:CHECK_PKGS
echo [KONTROL] Gerekli Python paketleri kontrol ediliyor...
"%VENV_PY%" -c "import torch, torchvision, yaml, PIL, joblib, sklearn, numpy" >nul 2>&1
if not errorlevel 1 goto PKGS_OK

echo [KURULUM] requirements.txt yukleniyor, bu islem birkac dakika surebilir...
"%VENV_PY%" -m pip install --upgrade pip
"%VENV_PY%" -m pip install -r "%ROOT%\requirements.txt"
if errorlevel 1 (
    echo [HATA] Paket kurulumu sirasinda hata olustu.
    goto END_ERR
)

:PKGS_OK
echo [OK] Tum gerekli paketler kurulu.
echo.
"%VENV_PY%" "%~dp0download_weights.py"
if errorlevel 1 (
    echo.
    echo [HATA] Model agirliklari indirilemedi veya dogrulanamadi.
    echo Eger depo henuz private ise yetkili gh oturumu ile tekrar deneyin.
    goto END_ERR
)

echo.
echo ============================================================
echo   KURULUM TAMAMLANDI!
echo   Simdi web_demo\2_baslat.bat dosyasini calistirabilirsiniz.
echo ============================================================
if "%NO_PAUSE%"=="0" pause
exit /b 0

:END_ERR
echo.
if "%NO_PAUSE%"=="0" pause
exit /b 1
