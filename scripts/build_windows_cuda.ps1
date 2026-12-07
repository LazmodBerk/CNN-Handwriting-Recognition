param(
    [switch]$Run
)

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $PSScriptRoot
$BuildDir = Join-Path $ProjectDir "build-windows-cuda"

if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    throw "CMake bulunamadi. Visual Studio 2022 C++ ve CMake bilesenlerini kurun."
}
if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
    throw "nvcc bulunamadi. NVIDIA CUDA Toolkit kurun ve yeni PowerShell acin."
}

Write-Host "[1/4] CUDA ve Visual Studio yapilandiriliyor..." -ForegroundColor Cyan
& cmake -S $ProjectDir -B $BuildDir -G "Visual Studio 17 2022" -A x64 `
    -DHANDWRITING_ENABLE_CUDA=ON
if ($LASTEXITCODE -ne 0) { throw "CMake yapilandirmasi basarisiz." }

Write-Host "[2/4] Release derleniyor..." -ForegroundColor Cyan
& cmake --build $BuildDir --config Release --parallel
if ($LASTEXITCODE -ne 0) { throw "Derleme basarisiz." }

Write-Host "[3/4] Testler calistiriliyor..." -ForegroundColor Cyan
& ctest --test-dir $BuildDir -C Release --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "Testler basarisiz." }

$ExePath = Join-Path $BuildDir "Release\handwriting_cnn.exe"
Write-Host "[4/4] Hazir: $ExePath" -ForegroundColor Green
Write-Host "Arayuzde 'GPU ile egit' kutusunun isaretli oldugunu kontrol edin."

if ($Run) {
    Start-Process -FilePath $ExePath -WorkingDirectory $ProjectDir
}
