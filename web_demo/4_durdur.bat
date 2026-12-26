@echo off
setlocal
chcp 65001 >nul
title ThyroidAI Web Demosu - Durdur

set "NO_PAUSE=0"
for %%A in (%*) do (
    if /i "%%~A"=="--no-pause" set "NO_PAUSE=1"
)

set "PID_FILE=%~dp0.server.pid"

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$pidFile = '%PID_FILE%';" ^
  "$stopped = @();" ^
  "$targets = New-Object System.Collections.Generic.HashSet[int];" ^
  "if (Test-Path $pidFile) { $raw = (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1); if ($raw -match '^\d+$') { [void]$targets.Add([int]$raw) } };" ^
  "Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { [void]$targets.Add([int]$_.OwningProcess) };" ^
  "foreach ($id in $targets) {" ^
  "  $p = Get-Process -Id $id -ErrorAction SilentlyContinue;" ^
  "  if ($p -and ($p.ProcessName -in @('python','pythonw'))) {" ^
  "    Stop-Process -Id $id -Force -ErrorAction SilentlyContinue;" ^
  "    $stopped += $id;" ^
  "  }" ^
  "};" ^
  "Remove-Item -Path $pidFile -Force -ErrorAction SilentlyContinue;" ^
  "Start-Sleep -Milliseconds 600;" ^
  "$still = Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue;" ^
  "if ($stopped.Count -gt 0) { Write-Host ('[OK] Sunucu durduruldu (PID: ' + ($stopped -join ', ') + ').') } else { Write-Host '[BILGI] Calisan ThyroidAI sunucusu bulunamadi.' };" ^
  "if ($still) { Write-Host '[UYARI] Port 8765 baska bir surec tarafindan kullaniliyor olabilir.'; exit 1 } else { Write-Host '[OK] Port 8765 serbest.' }"

if "%NO_PAUSE%"=="0" pause
exit /b 0
