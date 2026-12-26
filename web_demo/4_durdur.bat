@echo off
setlocal
chcp 65001 >nul
title ThyroidAI Web Demosu - Durdur

set "NO_PAUSE=0"
for %%A in (%*) do (
    if /i "%%~A"=="--no-pause" set "NO_PAUSE=1"
)

for %%I in ("%~dp0..") do set "THYROIDAI_ROOT=%%~fI"
set "THYROIDAI_PID_FILE=%~dp0.server.pid"
set "THYROIDAI_SERVER_PY=%~dp0server.py"

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$pidFile = $env:THYROIDAI_PID_FILE;" ^
  "$srvPy = $env:THYROIDAI_SERVER_PY;" ^
  "$stopped = @();" ^
  "$skipped = @();" ^
  "$targets = New-Object System.Collections.Generic.HashSet[int];" ^
  "if (Test-Path $pidFile) { $raw = (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1); if ($raw -match '^\d+$') { [void]$targets.Add([int]$raw) } };" ^
  "Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { [void]$targets.Add([int]$_.OwningProcess) };" ^
  "$snap = @();" ^
  "foreach ($id in $targets) { $proc = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + $id) -ErrorAction SilentlyContinue; if ($proc) { $snap += $proc } };" ^
  "foreach ($proc in $snap) {" ^
  "  $cmd = [string]$proc.CommandLine;" ^
  "  $isPy = ($proc.Name -in @('python.exe','pythonw.exe'));" ^
  "  $srvNorm = [System.IO.Path]::GetFullPath($srvPy);" ^
  "  $isThyroid = ($srvNorm -and ($cmd.IndexOf($srvNorm, [System.StringComparison]::OrdinalIgnoreCase) -ge 0));" ^
  "  if ($isPy -and $isThyroid) {" ^
  "    Stop-Process -Id $proc.ProcessId -Force -ErrorAction SilentlyContinue;" ^
  "    $stopped += $proc.ProcessId;" ^
  "  } elseif ($cmd) {" ^
  "    $skipped += ($proc.ProcessId.ToString() + ' (' + $proc.Name + ')');" ^
  "  }" ^
  "};" ^
  "Remove-Item -Path $pidFile -Force -ErrorAction SilentlyContinue;" ^
  "Start-Sleep -Milliseconds 600;" ^
  "$still = Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue;" ^
  "if ($stopped.Count -gt 0) { Write-Host ('[OK] ThyroidAI sunucusu durduruldu (PID: ' + ($stopped -join ', ') + ').') } else { Write-Host '[BILGI] Calisan ThyroidAI sunucusu bulunamadi.' };" ^
  "if ($skipped.Count -gt 0) { Write-Host ('[UYARI] ThyroidAI disi surece dokunulmadi: ' + ($skipped -join ', ')) };" ^
  "if ($still) { Write-Host '[UYARI] Port 8765 hala baska bir surec tarafindan kullaniliyor.'; exit 1 } else { Write-Host '[OK] Port 8765 serbest.'; exit 0 }"
set "RC=%ERRORLEVEL%"
if "%NO_PAUSE%"=="0" pause
exit /b %RC%
