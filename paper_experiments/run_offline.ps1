param(
    [ValidateSet("factorial", "regularizer", "figures", "all")]
    [string]$Stage = "factorial",
    [string]$Python = "python",
    [string]$Seeds = "42,123,3407",
    [string]$Lambdas = "0,0.003,0.03,0.3",
    [int]$Epochs = 0,
    [int]$Workers = 4,
    [switch]$NoAmp
)

$ErrorActionPreference = "Stop"
$RepositoryRoot = Split-Path -Parent $PSScriptRoot
$PreviousLocation = Get-Location

function Invoke-PythonStep {
    param([string[]]$Arguments)
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python step failed with exit code ${LASTEXITCODE}: $($Arguments -join ' ')"
    }
}

try {
    Set-Location -LiteralPath $RepositoryRoot
    $TrainingOptions = @("--seeds", $Seeds, "--workers", "$Workers")
    if ($Epochs -gt 0) {
        $TrainingOptions += @("--epochs", "$Epochs")
    }
    if ($NoAmp) {
        $TrainingOptions += "--no-amp"
    }

    if ($Stage -eq "factorial" -or $Stage -eq "all") {
        Invoke-PythonStep (@(
            "paper_experiments/train_controlled.py",
            "--study", "factorial",
            "--configs", "byte_buggy,byte_correct,unit_buggy,unit_correct"
        ) + $TrainingOptions)
    }

    if ($Stage -eq "regularizer" -or $Stage -eq "all") {
        Invoke-PythonStep (@(
            "paper_experiments/train_controlled.py",
            "--study", "regularizer",
            "--preprocess", "unit_correct",
            "--regularizers", "radial_unit_outdoor",
            "--lambdas", $Lambdas
        ) + $TrainingOptions)
    }

    if ($Stage -ne "figures") {
        Invoke-PythonStep @("paper_experiments/aggregate_results.py")
    }
    Invoke-PythonStep @("paper_experiments/plot_controlled_results.py")
    if ($Stage -eq "figures" -or $Stage -eq "all") {
        Invoke-PythonStep @(
            "paper_experiments/plot_corrected_legacy_figures.py",
            "--figure", "distance"
        )
    }
}
finally {
    Set-Location -LiteralPath $PreviousLocation
}
