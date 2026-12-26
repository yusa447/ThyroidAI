@echo off
setlocal
chcp 65001 >nul
title ThyroidAI Web Demosu - Baslat

set "PYTHONUTF8=1"
set "NO_PAUSE=0"
set "NO_BROWSER=0"
for %%A in (%*) do (
    if /i "%%~A"=="--no-pause" set "NO_PAUSE=1"
    if /i "%%~A"=="--no-browser" set "NO_BROWSER=1"
)

for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "THYROIDAI_VENV_PY=%ROOT%\.venv\Scripts\python.exe"
set "THYROIDAI_SERVER_PY=%~dp0server.py"
set "THYROIDAI_WORKDIR=%~dp0."
set "THYROIDAI_PID_FILE=%~dp0.server.pid"
set "THYROIDAI_LOG_FILE=%~dp0.server.log"
set "THYROIDAI_ERR_FILE=%~dp0.server.err.log"
set "THYROIDAI_HEALTH_URL=http://127.0.0.1:8765/api/health"
set "THYROIDAI_APP_URL=http://127.0.0.1:8765"

if not exist "%THYROIDAI_VENV_PY%" (
    echo [HATA] .venv bulunamadi. Once 1_kurulum.bat dosyasini calistirin.
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $r = Invoke-RestMethod -Uri $env:THYROIDAI_HEALTH_URL -TimeoutSec 2; if ($r.ok) { Write-Host ('[OK] Sunucu zaten calisiyor: ' + $r.gpu_name + ' (' + $r.device + ')'); exit 0 } else { exit 1 } } catch { exit 1 }"
if not errorlevel 1 (
    echo Adres: %THYROIDAI_APP_URL%
    if "%NO_BROWSER%"=="0" start "" "%THYROIDAI_APP_URL%"
    if "%NO_PAUSE%"=="0" timeout /t 2 >nul
    exit /b 0
)

echo [BASLAT] ThyroidAI Web Demosu arka planda baslatiliyor...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$arg = '\"' + $env:THYROIDAI_SERVER_PY + '\"'; $p = Start-Process -FilePath $env:THYROIDAI_VENV_PY -ArgumentList $arg -WorkingDirectory $env:THYROIDAI_WORKDIR -WindowStyle Hidden -RedirectStandardOutput $env:THYROIDAI_LOG_FILE -RedirectStandardError $env:THYROIDAI_ERR_FILE -PassThru; Set-Content -Path $env:THYROIDAI_PID_FILE -Value $p.Id -Encoding ASCII"
if errorlevel 1 (
    echo [HATA] Sunucu sureci baslatilamadi.
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

echo [BEKLE] Sunucu hazir olana kadar bekleniyor (maks. 30 sn)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ok = $false; for ($i = 0; $i -lt 30; $i++) { Start-Sleep -Seconds 1; try { $r = Invoke-RestMethod -Uri $env:THYROIDAI_HEALTH_URL -TimeoutSec 2; if ($r.ok) { $mode = if ($r.has_dataset) { 'Veri seti + Dosya yukleme' } else { 'Dosya yukleme modu' }; Write-Host ('[OK] Hazir! Cihaz: ' + $r.gpu_name + ' (' + $r.device + ') | Mod: ' + $mode + ' | Agirlik: ' + $r.weights_ready); $ok = $true; break } } catch {} }; if (-not $ok) { Write-Host '[HATA] Sunucu 30 saniyede yanit vermedi. Log: web_demo\.server.err.log'; exit 1 }"
if errorlevel 1 (
    if exist "%THYROIDAI_ERR_FILE%" (
        echo --- Son hata kayitlari ---
        powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-Content -Path $env:THYROIDAI_ERR_FILE -Tail 20"
    )
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

echo Adres: %THYROIDAI_APP_URL%
echo Durdurmak icin: web_demo\4_durdur.bat
if "%NO_BROWSER%"=="0" start "" "%THYROIDAI_APP_URL%"
if "%NO_PAUSE%"=="0" timeout /t 2 >nul
exit /b 0
