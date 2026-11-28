# Copies this repo's Unity changes and the 5 motion CSVs into a Unity project.
#   - unity\Assets\...  -> <UnityProject>\Assets\...   (originals are backed up first)
#   - data\processed\<base>_{raw,target,refined_e4,refined_e9,refined_final}.csv -> <UnityProject>\MotionCSV\
# MultiVersionPlayer looks in <UnityProject>\MotionCSV automatically, so the folder layout does not matter.
param([string]$UnityProject = "")

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
$Base = "How_to_Do_Squat_Jumps_(Full_Depth)"

if (-not $UnityProject) {
    Write-Host "Unity project folder (the one that contains Assets and ProjectSettings),"
    $UnityProject = Read-Host "e.g. C:\...\AI_ML_Unity_Final\UnityProject"
}
$UnityProject = $UnityProject.Trim('"').TrimEnd('\')
if (-not (Test-Path -LiteralPath (Join-Path $UnityProject "Assets")) -or -not (Test-Path -LiteralPath (Join-Path $UnityProject "ProjectSettings"))) {
    Write-Host "[!] Not a Unity project folder (Assets / ProjectSettings not found): $UnityProject" -ForegroundColor Red
    exit 1
}

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$backup = Join-Path $UnityProject "_backup_before_assignment3\$stamp"
$src = Join-Path $Repo "unity"
$files = Get-ChildItem -LiteralPath (Join-Path $src "Assets") -Recurse -File
foreach ($f in $files) {
    $rel = $f.FullName.Substring($src.Length + 1)
    $dst = Join-Path $UnityProject $rel
    if (Test-Path -LiteralPath $dst) {
        $b = Join-Path $backup $rel
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $b) | Out-Null
        Copy-Item -LiteralPath $dst -Destination $b -Force
    }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
    Copy-Item -LiteralPath $f.FullName -Destination $dst -Force
    Write-Host "  copied  $rel"
}

$csvDir = Join-Path $UnityProject "MotionCSV"
New-Item -ItemType Directory -Force -Path $csvDir | Out-Null
foreach ($v in "raw", "target", "refined_e4", "refined_e9", "refined_final") {
    $csv = Join-Path $Repo "data\processed\$($Base)_$v.csv"
    if (-not (Test-Path -LiteralPath $csv)) { Write-Host "[!] missing $csv (run 2_reproduce.bat first)" -ForegroundColor Red; exit 1 }
    Copy-Item -LiteralPath $csv -Destination $csvDir -Force
    Write-Host "  copied  MotionCSV\$($Base)_$v.csv"
}

Write-Host ""
if (Test-Path -LiteralPath $backup) { Write-Host "Originals backed up to: $backup" }
Write-Host "[OK] Done. In Unity (2022.3):" -ForegroundColor Green
Write-Host "  1. Open the project, then Assets/Scenes/BlazePose.unity"
Write-Host "  2. Press Play"
Write-Host "  3. Select the MultiPlayer object in the Hierarchy and click 'Spawn & Play All' in the Inspector"
Write-Host "     (if the scene has no MultiPlayer object: add an empty GameObject, add MultiVersionPlayer,"
Write-Host "      and drag the scene's BlazeDataExtraction into 'Template Controller')"
