# Build the Windows demo: MetalVision.exe (PyInstaller one-folder build).
#
# Output goes OUTSIDE OneDrive on purpose (OneDrive tries to sync thousands of small build files).
#
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -Python C:\path\to\python.exe
#
# Needs: pip install numpy opencv-python onnxruntime pyinstaller   (no PyTorch needed to build the exe)
# and models\mobilenet_v2_neu.onnx + .json (python scripts\export_onnx.py creates them).

param(
    [string]$Python = "C:\Users\aitha\venvs\metalvision\Scripts\python.exe",
    [string]$BuildRoot = "C:\MetalVision-build"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

foreach ($f in "models\mobilenet_v2_neu.onnx", "models\mobilenet_v2_neu.json") {
    if (-not (Test-Path $f)) { throw "Missing $f. Run: python scripts\export_onnx.py" }
}

New-Item -ItemType Directory -Force $BuildRoot | Out-Null
$dist = Join-Path $BuildRoot "dist"
$work = Join-Path $BuildRoot "work"

& $Python -m PyInstaller --noconfirm --clean --windowed `
    --name MetalVision `
    --distpath $dist --workpath $work --specpath $BuildRoot `
    --paths "$repo\src" `
    --add-data "$repo\models\mobilenet_v2_neu.onnx;models" `
    --add-data "$repo\models\mobilenet_v2_neu.json;models" `
    --exclude-module torch --exclude-module torchvision --exclude-module matplotlib `
    --exclude-module sklearn --exclude-module pandas --exclude-module scipy --exclude-module onnx `
    "$repo\packaging\launcher.py"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

$exe = Join-Path $dist "MetalVision\MetalVision.exe"
if (-not (Test-Path $exe)) { throw "Build finished but $exe was not created" }
$size = [math]::Round((Get-ChildItem (Join-Path $dist "MetalVision") -Recurse | Measure-Object Length -Sum).Sum / 1MB, 1)
Write-Host "Built $exe  (folder size $size MB)"
