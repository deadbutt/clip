@echo off
setlocal

cd /d "%~dp0"

if not exist ".venv\Scripts\mtd-subtitle-web.exe" (
  echo [ERROR] Virtual environment is not ready.
  echo Please run:
  echo   uv venv --python 3.12 .venv
  echo   uv pip install -e ".[torch-runtime,bilibili]"
  pause
  exit /b 1
)

echo Starting DieShang Workbench...
echo The browser will open after the service is ready.
echo Press Ctrl+C here to stop the server.
echo.

set WHISPER_DEVICE=cuda
set WHISPER_DTYPE=float16
rem Leave unset for automatic language detection. Set to ja/en/zh to force a language.
set WHISPER_LANGUAGE=
set WHISPER_LANGUAGE_ARGS=
if defined WHISPER_LANGUAGE set WHISPER_LANGUAGE_ARGS=--language %WHISPER_LANGUAGE%
set WHISPER_MODEL=large-v3-turbo
if exist "models\faster-whisper-large-v3-turbo\config.json" set WHISPER_MODEL=models\faster-whisper-large-v3-turbo
set WHISPER_BEAM_SIZE=5
set HF_HUB_ETAG_TIMEOUT=300
set HF_HUB_DOWNLOAD_TIMEOUT=1800
set HF_ENDPOINT=https://hf-mirror.com
set HF_HUB_DISABLE_XET=1

start "" /min powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$url='http://127.0.0.1:7860'; $edge=@($env:ProgramFiles+'\Microsoft\Edge\Application\msedge.exe',$env:ProgramFiles+' (x86)\Microsoft\Edge\Application\msedge.exe',$env:LOCALAPPDATA+'\Microsoft\Edge\Application\msedge.exe') | Where-Object { Test-Path $_ } | Select-Object -First 1; function Open-Workbench { if ($edge) { Start-Process -FilePath $edge -ArgumentList $url } else { Start-Process $url } }; $ready=$url + '/api/runtime'; for ($i=0; $i -lt 90; $i++) { try { $r=Invoke-WebRequest -UseBasicParsing -Uri $ready -TimeoutSec 1; if ($r.StatusCode -eq 200) { Open-Workbench; exit 0 } } catch { Start-Sleep -Milliseconds 700 } }; Open-Workbench"

".venv\Scripts\mtd-subtitle-web.exe" ^
  --backend whisper ^
  --model %WHISPER_MODEL% ^
  --host 127.0.0.1 ^
  --port 7860 ^
  --device %WHISPER_DEVICE% ^
  --dtype %WHISPER_DTYPE% ^
  %WHISPER_LANGUAGE_ARGS% ^
  --beam-size %WHISPER_BEAM_SIZE% ^
  --max-new-tokens 8192

echo.
echo Server stopped.
pause
endlocal
