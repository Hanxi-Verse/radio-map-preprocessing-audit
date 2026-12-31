param(
    [ValidateSet("smoke", "run", "pause", "status", "aggregate", "check")]
    [string]$Action = "status"
)

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$Root = Split-Path -Parent $PSScriptRoot
$PreviousLocation = Get-Location

try {
    Set-Location -LiteralPath $Root
    $Candidates = @(
        $env:CONDA_EXE,
        "$env:ProgramData\miniconda3\Scripts\conda.exe",
        "$env:ProgramData\anaconda3\Scripts\conda.exe",
        "$env:USERPROFILE\miniconda3\Scripts\conda.exe",
        "$env:USERPROFILE\anaconda3\Scripts\conda.exe"
    )
    $Registry = Join-Path $env:USERPROFILE ".conda\environments.txt"
    if (Test-Path -LiteralPath $Registry) {
        foreach ($Environment in (Get-Content -LiteralPath $Registry)) {
            $Candidates += Join-Path $Environment "Scripts\conda.exe"
        }
    }
    $CondaExe = $Candidates | Where-Object {
        $_ -and (Test-Path -LiteralPath $_ -PathType Leaf)
    } | Select-Object -First 1
    if (-not $CondaExe) {
        throw "Conda not found. Open Anaconda Prompt, activate radio_env, then run: python access_experiments/offline_control.py $Action"
    }
    $Hook = & $CondaExe "shell.powershell" "hook"
    if ($LASTEXITCODE -ne 0) { throw "Conda initialization failed." }
    ($Hook | Out-String) | Invoke-Expression
    conda activate radio_env
    if ($LASTEXITCODE -ne 0) { throw "Cannot activate radio_env." }
    & python -u "$PSScriptRoot\offline_control.py" $Action
    $Result = $LASTEXITCODE
}
catch {
    Write-Host $_ -ForegroundColor Red
    $Result = 1
}
finally {
    Set-Location -LiteralPath $PreviousLocation
}
exit $Result
