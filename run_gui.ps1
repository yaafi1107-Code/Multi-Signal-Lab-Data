$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:MSLAB_DATA = Join-Path $PSScriptRoot 'Datasets'
$env:MSLAB_PYTHON = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path $env:MSLAB_PYTHON)) { throw 'Run run_tests.ps1 first' }
if (!(Test-Path 'target\release\enose_signal_lab.exe')) { cargo build --release; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
& .\target\release\enose_signal_lab.exe
