# Unattended execution; test remains a separate Python entry point/process.
param(
    [string] $Out = 'results/shd-b5',
    [switch] $PilotOnly
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
Push-Location (Join-Path $PSScriptRoot '../..')
try {
    $python = '.\.venv\Scripts\python.exe'
    New-Item -ItemType Directory -Force -Path $Out | Out-Null

    function Invoke-B5Stage([string] $Stage, [string] $Cache) {
        & $python -u -m ptc_lif.shd_b5 $Stage --cache $Cache --out $Out 2>&1 |
            Tee-Object -FilePath (Join-Path $Out "$Stage.log") -Append
        if ($LASTEXITCODE -ne 0) {
            throw "B5 $Stage exited $LASTEXITCODE; see its stage log and preserved checkpoints."
        }
    }

    function Save-Verification {
        $verified = & $python Docs/verify_b5_results.py $Out
        if ($LASTEXITCODE -ne 0) { throw 'Independent B5 artifact verification failed.' }
        $verified | Set-Content -Encoding utf8 (Join-Path $Out 'verified-summary.json')
    }

    $pilot = Join-Path $Out 'pilot-decision.json'
    Invoke-B5Stage pilot 'data/shd_train.npz'
    if (-not (Test-Path -LiteralPath $pilot -PathType Leaf)) {
        Write-Output 'Pilot incomplete; neither formal nor test was opened.'
        return
    }
    Save-Verification
    $decision = Get-Content -LiteralPath $pilot -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($decision.passed -ne $true -or $PilotOnly -or (Test-Path -LiteralPath (Join-Path $Out PAUSE))) {
        Write-Output 'Stopped after pilot; neither formal nor test was opened in this invocation.'
        return
    }
    $h = $decision.total_training_active_seconds / 3600
    Write-Output (('Pilot training active time: {0:N3} h; formal training estimate: {1:N3} h ' +
        '(ten paired sets, excludes added audit/replay and load changes).') -f $h, (10 * $h))
    $formal = Join-Path $Out 'formal-complete.json'
    Invoke-B5Stage formal 'data/shd_train.npz'
    if (-not (Test-Path -LiteralPath $formal -PathType Leaf) -or (Test-Path -LiteralPath (Join-Path $Out PAUSE))) {
        Write-Output 'Formal incomplete or paused; the test cache was not opened.'
        return
    }
    Save-Verification
    Invoke-B5Stage test 'data/shd_test_3062a80e.npz'
    if (Test-Path -LiteralPath (Join-Path $Out 'test-summary.json') -PathType Leaf) { Save-Verification }
}
finally {
    Pop-Location
}
