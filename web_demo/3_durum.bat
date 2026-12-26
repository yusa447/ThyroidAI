@echo off
setlocal
chcp 65001 >nul
title ThyroidAI Web Demosu - Durum

set "NO_PAUSE=0"
for %%A in (%*) do (
    if /i "%%~A"=="--no-pause" set "NO_PAUSE=1"
)

for %%I in ("%~dp0..") do set "THYROIDAI_ROOT=%%~fI"
set "THYROIDAI_PID_FILE=%~dp0.server.pid"

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$root = $env:THYROIDAI_ROOT;" ^
  "$pidFile = $env:THYROIDAI_PID_FILE;" ^
  "Write-Host '============================================================';" ^
  "Write-Host '  ThyroidAI FET312 - Web Demosu Durum Raporu';" ^
  "Write-Host '============================================================';" ^
  "Write-Host ('Proje Koku       : ' + $root);" ^
  "$venvOk = Test-Path (Join-Path $root '.venv\Scripts\python.exe');" ^
  "Write-Host ('Sanal Ortam      : ' + ($(if ($venvOk) { 'Kurulu (.venv)' } else { 'EKSIK (1_kurulum.bat calistirin)' })));" ^
  "$w42 = @('runs\b3-42\best.pt','runs\b2-42-retry\best.pt','runs\b1-42\best.pt','runs\a2-42\best.pt','runs\baseline-validation\logistic-42.joblib');" ^
  "$w42Cnt = ($w42 | Where-Object { Test-Path (Join-Path $root $_) }).Count;" ^
  "Write-Host ('Seed 42 Agirlik  : ' + $w42Cnt + ' / 5 dosya');" ^
  "$wExtra = @('runs\b3-123\best.pt','runs\b3-2026\best.pt','runs\final-123\best.pt','runs\final-2026\best.pt');" ^
  "$wExCnt = ($wExtra | Where-Object { Test-Path (Join-Path $root $_) }).Count;" ^
  "Write-Host ('Ek Seed (123/26) : ' + $wExCnt + ' / 4 ana dosya');" ^
  "$dsOk = (Test-Path (Join-Path $root 'data\raw\ThyroidXL\test\test_annotations.json')) -and (Test-Path (Join-Path $root 'data\raw\ThyroidXL\train\train_annotations.json'));" ^
  "Write-Host ('ThyroidXL Veri   : ' + ($(if ($dsOk) { 'Kurulu (Galeri + Dosya Yukleme)' } else { 'Yok (Dosya Yukleme Modu)' })));" ^
  "$procId = $null;" ^
  "if (Test-Path $pidFile) { $raw = (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1); if ($raw -match '^\d+$') { $procId = [int]$raw } };" ^
  "$conn = Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1;" ^
  "$listenPid = if ($conn) { $conn.OwningProcess } else { $null };" ^
  "try {" ^
  "  $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8765/api/health' -TimeoutSec 2;" ^
  "  Write-Host ('Sunucu Durumu    : CALISIYOR (http://127.0.0.1:8765)');" ^
  "  Write-Host ('Surec (PID)      : ' + ($(if ($listenPid) { $listenPid } else { $procId })));" ^
  "  Write-Host ('Cihaz            : ' + $r.gpu_name + ' (' + $r.device + ')');" ^
  "  Write-Host ('Yuklu Tohumlar   : ' + ($r.available_seeds -join ', '));" ^
  "  Write-Host ('Aktif Mod        : ' + ($(if ($r.has_dataset) { 'Veri Seti + Dosya Yukleme' } else { 'Dosya Yukleme Modu' })));" ^
  "} catch {" ^
  "  Write-Host 'Sunucu Durumu    : KAPALI';" ^
  "  if ($procId -and (Get-Process -Id $procId -ErrorAction SilentlyContinue)) { Write-Host ('Not              : PID ' + $procId + ' calisiyor ama 8765 yanit vermiyor') }" ^
  "}" ^
  "Write-Host '============================================================';"
set "RC=%ERRORLEVEL%"
if "%NO_PAUSE%"=="0" pause
exit /b %RC%
