param(
    [ValidateSet("10m", "20m", "32m")]
    [string]$Variant = "10m",

    [ValidateSet("quick", "full")]
    [string]$Profile = "quick",

    [string]$RepoPath = (Split-Path -Parent $PSScriptRoot),
    [string]$ProjectDataRoot = "$HOME\Downloads\Project_Data",

    [switch]$Install,
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"

$datasetMap = @{
    "10m" = Join-Path $ProjectDataRoot "ml-10m"
    "20m" = Join-Path $ProjectDataRoot "ml-20m"
    "32m" = Join-Path $ProjectDataRoot "ml-32m"
}

$datasetPath = $datasetMap[$Variant]
if (-not (Test-Path -LiteralPath $RepoPath -PathType Container)) {
    throw "Repo path not found: $RepoPath"
}
if (-not (Test-Path -LiteralPath $datasetPath -PathType Container)) {
    throw "Dataset path not found: $datasetPath"
}

$RepoPath = (Resolve-Path -LiteralPath $RepoPath).ProviderPath
$datasetPath = (Resolve-Path -LiteralPath $datasetPath).ProviderPath
foreach ($required in @("pyproject.toml", "scripts\run_pipeline.py")) {
    if (-not (Test-Path -LiteralPath (Join-Path $RepoPath $required) -PathType Leaf)) {
        throw "Missing $required in $RepoPath"
    }
}

Set-Location -LiteralPath $RepoPath
$venvPython = Join-Path $RepoPath ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.11 -m venv .venv
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        python -m venv .venv
    } else {
        throw "Python was not found on PATH."
    }
}

if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    throw "Virtual environment creation failed under $RepoPath"
}

if ($Install) {
    & $venvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
    & $venvPython -m pip install -e ".[dev,gpu,dashboard]"
    if ($LASTEXITCODE -ne 0) { throw "Project installation failed" }
}

$env:MOVIELENS_RAW_DIR = $datasetPath
$config = if ($Profile -eq "full") {
    "configs/pipeline_external_gpu_full.yaml"
} else {
    "configs/pipeline_external_gpu_quick.yaml"
}

Write-Host "Repo:      $RepoPath"
Write-Host "Dataset:   $datasetPath"
Write-Host "Variant:   $Variant"
Write-Host "Profile:   $Profile"
Write-Host "Config:    $config"

& $venvPython scripts/check_movielens_path.py $datasetPath --json-out artifacts/local_dataset_path_report.json
if ($LASTEXITCODE -ne 0) { throw "MovieLens path validation failed" }
& $venvPython scripts/preflight_check.py
if ($LASTEXITCODE -ne 0) { throw "Preflight checks failed" }

if (-not $SkipTests) {
    & $venvPython -m pytest -q
    if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
}

& $venvPython scripts/run_pipeline.py --config $config --mode movielens
if ($LASTEXITCODE -ne 0) {
    throw "Pipeline failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "Run completed. Review:"
Write-Host "  artifacts/eval_summary.json"
Write-Host "  artifacts/launch_gate.json"
Write-Host "  reports/03_lambdarank_training_report.md"
Write-Host "  reports/07_launch_readiness_memo.md"
Write-Host "  reports/12_environment_and_runnability_report.md"
