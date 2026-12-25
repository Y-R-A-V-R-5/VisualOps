# VisionOps cleanup. Run from the project root.
#   without -Apply : only lists what would happen (nothing changes)
#   with    -Apply : moves unused items to ..\VisionOps_old and deletes Python caches
param([switch]$Apply)
$ErrorActionPreference = 'Stop'
$root = (Get-Location).Path
if (-not (Test-Path (Join-Path $root 'src/main.py')) -or -not (Test-Path (Join-Path $root 'app/main.py'))) {
    throw "Run this from the VisionOps folder (src and app must be there)."
}
$backup = Join-Path (Split-Path $root -Parent) ("VisionOps_old_" + (Get-Date -Format 'yyyyMMdd_HHmmss'))

# folders kept with everything inside
$keepTrees = 'data/raw', 'artifacts/dev', 'artifacts/release', 'artifacts/app', '.git', '.vscode', '.idea'

$keepFiles = @(
    'README.md', '.gitignore', 'cleanup.ps1'
    'configs/README.md', 'configs/construction-ppe.yaml', 'configs/data.yaml', 'configs/train.yaml'
    'configs/tuning.yaml', 'configs/evaluation.yaml', 'configs/quick.yaml'
    'src/README.md', 'src/__init__.py', 'src/main.py', 'src/requirements.txt'
    'src/data/dataset.py', 'src/data/features.py'
    'src/training/trainer.py', 'src/training/worker.py'
    'src/optimization/tuning.py', 'src/optimization/compression.py'
    'src/evaluation/metrics.py', 'src/release/publish.py'
    'src/utils/config.py', 'src/utils/state.py'
    'app/README.md', 'app/__init__.py', 'app/main.py', 'app/config.py', 'app/requirements.txt'
    'app/database/README.md', 'app/database/__init__.py', 'app/database/db.py'
    'app/services/README.md', 'app/services/__init__.py', 'app/services/model.py'
    'app/templates/README.md', 'app/templates/base.html', 'app/templates/macros.html'
    'app/templates/detect.html', 'app/templates/architecture.html', 'app/templates/performance.html'
    'app/templates/history.html', 'app/templates/prediction.html'
    'app/static/README.md', 'app/static/style.css'
    'tests/README.md', 'tests/requirements.txt', 'tests/test_app.py', 'tests/test_separation.py'
)
foreach ($p in 'data', 'training', 'optimization', 'evaluation', 'release', 'utils') {
    $keepFiles += "src/$p/__init__.py", "src/$p/README.md"
}

$script:move = @()
$script:cache = @()
function Scan($dir, $prefix) {
    foreach ($item in Get-ChildItem -LiteralPath $dir -Force) {
        $rel = $prefix + $item.Name
        if ($item.PSIsContainer) {
            if ($item.Name -in '__pycache__', '.pytest_cache') { $script:cache += $item; continue }
            if ($rel -in $keepTrees) { continue }
            # never touch a virtual environment
            if (Test-Path (Join-Path $item.FullName 'pyvenv.cfg')) { continue }
            $needed = @(($keepFiles + $keepTrees) | Where-Object { $_.StartsWith("$rel/", 'OrdinalIgnoreCase') })
            if ($needed.Count) { Scan $item.FullName "$rel/" }
            else { $script:move += [pscustomobject]@{ Path = $item.FullName; Rel = "$rel" } }
        }
        elseif ($rel -notin $keepFiles) {
            $script:move += [pscustomobject]@{ Path = $item.FullName; Rel = $rel }
        }
    }
}
Scan $root ''

Write-Host "`nMOVE to $backup" -ForegroundColor Yellow
$script:move | ForEach-Object { Write-Host "  $($_.Rel)" }
Write-Host "`nDELETE (Python caches): $($script:cache.Count) folders"
if (-not $Apply) { Write-Host "`nPreview only. Run again with -Apply to do it." -ForegroundColor Cyan; return }

foreach ($m in $script:move) {
    $target = Join-Path $backup $m.Rel
    New-Item -ItemType Directory -Force -Path (Split-Path $target -Parent) | Out-Null
    Move-Item -LiteralPath $m.Path -Destination $target
}
$script:cache | ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force }
Write-Host "`nDone. Backup: $backup" -ForegroundColor Green
