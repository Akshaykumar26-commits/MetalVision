# Assemble the zip you carry to another PC (USB stick / cloud / email).
#
#   powershell -ExecutionPolicy Bypass -File packaging\make_zip.ps1
#
# Contents: MetalVision\ (the exe folder), demo_samples\ (private demo images), README_DEMO.txt
# Output: C:\MetalVision-build\MetalVision-demo-win64.zip (outside OneDrive on purpose)

param(
    [string]$BuildRoot = "C:\MetalVision-build"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$app = Join-Path $BuildRoot "dist\MetalVision"
if (-not (Test-Path (Join-Path $app "MetalVision.exe"))) { throw "Build first: packaging\build.ps1" }
if (-not (Test-Path (Join-Path $repo "demo_samples"))) { throw "Create samples first: python scripts\make_demo_samples.py" }

$stage = Join-Path $BuildRoot "package"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory $stage | Out-Null
Copy-Item -Recurse $app (Join-Path $stage "MetalVision")
Copy-Item -Recurse (Join-Path $repo "demo_samples") (Join-Path $stage "demo_samples")
Copy-Item (Join-Path $repo "packaging\README_DEMO.txt") $stage

$zip = Join-Path $BuildRoot "MetalVision-demo-win64.zip"
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path (Join-Path $stage "*") -DestinationPath $zip -CompressionLevel Optimal
$mb = [math]::Round((Get-Item $zip).Length / 1MB, 1)
$hash = (Get-FileHash $zip -Algorithm SHA256).Hash
Write-Host "Created $zip ($mb MB)"
Write-Host "SHA256 $hash"
