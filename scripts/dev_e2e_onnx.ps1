# Live dev-server game with the ONNX strategy (mirrors the headless
# client's scripts/dev_e2e.ps1 pattern; engine clone is only ever copied
# to tmp/devserver, never npm-installed in place).
# Usage: ./scripts/dev_e2e_onnx.ps1 -ModelPath <dir with 3 ONNX files> [-Duration 60]
param(
  [Parameter(Mandatory = $true)][string]$ModelPath,
  [int]$Duration = 60,
  [string]$HeadlessRoot = "C:\Users\Zenith\openfront_headless_client"
)
$ErrorActionPreference = "Stop"
$dest = Join-Path $HeadlessRoot "tmp\devserver"
if (-not (Test-Path (Join-Path $dest "node_modules"))) {
  throw "devserver copy missing node_modules at $dest; run the headless client's dev_e2e.ps1 once"
}
$env:GAME_ENV = "dev"; $env:TURNSTILE_SITE_KEY = "1x00000000000000000000AA"
$env:API_KEY = "WARNING_DEV_API_KEY_DO_NOT_USE_IN_PRODUCTION"
$env:ADMIN_BOT_API_KEY = "WARNING_DEV_ADMIN_BOT_KEY_DO_NOT_USE_IN_PRODUCTION"
$env:DOMAIN = "localhost"; $env:GIT_COMMIT = "DEV"
Push-Location $dest
try {
  $srv = Start-Process node -ArgumentList "node_modules\tsx\dist\cli.mjs", "src\server\Server.ts" -PassThru -NoNewWindow `
    -RedirectStandardOutput (Join-Path $HeadlessRoot "tmp\devserver_out.log") -RedirectStandardError (Join-Path $HeadlessRoot "tmp\devserver_err.log")
  Write-Host "dev server pid=$($srv.Id); waiting for :3001 ..."
  $ok = $false
  for ($i = 0; $i -lt 40; $i++) { Start-Sleep 2; if (Test-NetConnection 127.0.0.1 -Port 3001 -InformationLevel Quiet) { $ok = $true; break } }
  if (-not $ok) { throw "dev server did not listen on 3001; see tmp\devserver_err.log" }
  Push-Location $HeadlessRoot
  try {
    $ErrorActionPreference = "Continue"  # PS5.1: python stderr logs would abort under Stop
    python -m openfront_client create --dev-base http://localhost:3001 --dev-workers 2 `
      --username OnnxBot --git-commit DEV --duration $Duration --start-immediately `
      --strategy onnx-ai --model-path $ModelPath --record tmp\onnx_dev_record.jsonl
    if ($LASTEXITCODE -ne 0) { throw "client create/join exited $LASTEXITCODE" }
  } finally { Pop-Location }
  python -c "import json; ls=[json.loads(l) for l in open(r'$HeadlessRoot\tmp\onnx_dev_record.jsonl',encoding='utf-8')]; turns=[x['msg']['turn'] for x in ls if x['dir']=='in' and x['msg'].get('type')=='turn']; own=[i for t in turns for i in t.get('intents',[]) if i.get('type') in ('spawn','attack','boat','build_unit')]; print('DEV ONNX E2E turns:', len(turns), 'own action intents:', own[:5]); assert any(i.get('type')=='spawn' for i in own), 'no spawn intent from onnx-ai'"
} finally {
  Pop-Location
  if ($srv) { Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue }
}
