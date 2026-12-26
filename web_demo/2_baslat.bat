@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
title ThyroidAI Web Demosu - Baslat

set "NO_PAUSE=0"
set "NO_BROWSER=0"
for %%A in (%*) do (
    if /i "%%~A"=="--no-pause" set "NO_PAUSE=1"
    if /i "%%~A"=="--no-browser" set "NO_BROWSER=1"
)

for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "VENV_PY=%ROOT%\.venv\Scripts\python.exe"
set "SERVER_PY=%~dp0server.py"
set "PID_FILE=%~dp0.server.pid"
set "LOG_FILE=%~dp0.server.log"
set "ERR_FILE=%~dp0.server.err.log"
set "HEALTH_URL=http://127.0.0.1:8765/api/health"
set "APP_URL=http://127.0.0.1:8765"

if not exist "%VENV_PY%" (
    echo [HATA] .venv bulunamadi. Once 1_kurulum.bat dosyasini calistirin.
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $r = Invoke-RestMethod -Uri '%HEALTH_URL%' -TimeoutSec 2; if ($r.ok) { Write-Host ('[OK] Sunucu zaten calisiyor: ' + $r.gpu_name + ' (' + $r.device + ')'); exit 0 } else { exit 1 } } catch { exit 1 }"
if %ERRORLEVEL%==0 (
    echo Adres: %APP_URL%
    if "%NO_BROWSER%"=="0" start "" "%APP_URL%"
    if "%NO_PAUSE%"=="0" timeout /t 2 >nul
    exit /b 0
)

echo [BASLAT] ThyroidAI Web Demosu arka planda baslatiliyor...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$p = Start-Process -FilePath '%VENV_PY%' -ArgumentList '\"%SERVER_PY%\"' -WorkingDirectory '%~dp0.' -WindowStyle Hidden -RedirectStandardOutput '%LOG_FILE%' -RedirectStandardError '%ERR_FILE%' -PassThru; Set-Content -Path '%PID_FILE%' -Value $p.Id -Encoding ASCII"
if errorlevel 1 (
    echo [HATA] Sunucu sureci baslatilamadi.
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

echo [BEKLE] Sunucu hazir olana kadar bekleniyor (maks. 30 sn)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ok = $false; for ($i = 0; $i -lt 30; $i++) { Start-Sleep -Seconds 1; try { $r = Invoke-RestMethod -Uri '%HEALTH_URL%' -TimeoutSec 2; if ($r.ok) { $mode = if ($r.has_dataset) { 'Veri seti + Dosya yukleme' } else { 'Dosya yukleme modu' }; Write-Host ('[OK] Hazir! Cihaz: ' + $r.gpu_name + ' (' + $r.device + ') | Mod: ' + $mode + ' | Agirlik: ' + $r.weights_ready); $ok = $true; break } } catch {} }; if (-not $ok) { Write-Host '[HATA] Sunucu 30 saniyede yanit vermedi. Log: web_demo\.server.err.log'; exit 1 }"
if errorlevel 1 (
    if exist "%ERR_FILE%" (
        echo --- Son hata kayitlari ---
        powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-Content -Path '%ERR_FILE%' -Tail 20"
    )
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

echo Adres: %APP_URL%
echo Durdurmak icin: web_demo\4_durdur.bat
if "%NO_BROWSER%"=="0" start "" "%APP_URL%"
if "%NO_PAUSE%"=="0" timeout /t 2 >nul
exit /b 0
