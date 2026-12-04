# Simulate "another PC": copy the built folder somewhere new, strip Python from the environment,
# run the headless self-test, then start the window and make sure it stays up.
#
#   powershell -ExecutionPolicy Bypass -File packaging\smoke_test.ps1

param(
    [string]$BuildRoot = "C:\MetalVision-build"
)

$ErrorActionPreference = "Stop"
$src = Join-Path $BuildRoot "dist\MetalVision"
$clean = Join-Path $BuildRoot "clean_pc_test"
if (-not (Test-Path (Join-Path $src "MetalVision.exe"))) { throw "Build first: packaging\build.ps1" }

if (Test-Path $clean) { Remove-Item -Recurse -Force $clean }
Copy-Item -Recurse $src $clean
$exe = Join-Path $clean "MetalVision.exe"

# Environment of a PC with no Python: system folders only, no PYTHON* variables.
$oldPath = $env:PATH
$env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
try {
    $out = Join-Path $BuildRoot "selftest_result.json"
    if (Test-Path $out) { Remove-Item $out }
    $p = Start-Process -FilePath $exe -ArgumentList "--selftest", "--out", "`"$out`"" -WorkingDirectory $env:TEMP -Wait -PassThru
    if (-not (Test-Path $out)) { throw "Self-test wrote no result (exit code $($p.ExitCode))" }
    $r = Get-Content $out -Raw | ConvertFrom-Json
    Write-Host ("Self-test exit code: {0}; passed: {1}; frozen exe: {2}" -f $p.ExitCode, $r.passed, $r.frozen_exe)
    Write-Host ("Grain G on synthetic grid: {0}; model: {1}" -f $r.grain_G_synthetic, $r.model)
    if ($p.ExitCode -ne 0 -or -not $r.passed -or -not $r.frozen_exe) { throw "Self-test failed" }

    # Real images through the packaged exe (held-out test images in demo_samples\, if present).
    $samples = Join-Path (Split-Path -Parent $PSScriptRoot) "demo_samples"
    if (Test-Path $samples) {
        $files = Get-ChildItem $samples -Filter *.jpg
        $correct = 0
        foreach ($f in $files) {
            $res = Join-Path $BuildRoot "classify_result.json"
            if (Test-Path $res) { Remove-Item $res }
            Start-Process -FilePath $exe -ArgumentList "--classify", "`"$($f.FullName)`"", "--out", "`"$res`"" -WorkingDirectory $env:TEMP -Wait | Out-Null
            $j = Get-Content $res -Raw | ConvertFrom-Json
            $truth = $f.BaseName -replace "_\d+$", ""
            if ($j.label -eq $truth) { $correct++ }
            Write-Host ("  {0,-26} true={1,-16} pred={2,-16} {3:P1}" -f $f.Name, $truth, $j.label, $j.confidence)
        }
        Write-Host ("Packaged exe on demo samples: {0}/{1} correct" -f $correct, $files.Count)
        if ($files.Count -gt 0 -and $correct / $files.Count -lt 0.9) { throw "Too many wrong predictions in the packaged exe" }
    }

    $gui = Start-Process -FilePath $exe -PassThru
    Start-Sleep -Seconds 8
    if ($gui.HasExited) { throw "Window closed by itself (exit code $($gui.ExitCode))" }
    Write-Host ("Window is running (PID {0}, title '{1}')" -f $gui.Id, $gui.MainWindowTitle)
    $gui.CloseMainWindow() | Out-Null
    Start-Sleep -Seconds 2
    if (-not $gui.HasExited) { Stop-Process -Id $gui.Id -Force }
    Write-Host "SMOKE TEST PASSED"
}
finally {
    $env:PATH = $oldPath
}
