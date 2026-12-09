# Builds llama.cpp's llama-bench (and llama-server) into $HOME\llama.cpp, which Dent looks in.
# Run from PowerShell:  powershell -ExecutionPolicy Bypass -File scripts\install-llama-cpp.ps1
# Needs: git, cmake (3.14 or newer), and Visual Studio Build Tools with the C++ workload.
# If the CUDA toolkit is installed, the build uses NVIDIA GPU support.
param(
    [string]$Dir = (Join-Path $HOME "llama.cpp")
)

$ErrorActionPreference = "Stop"
$Repo = "https://github.com/ggml-org/llama.cpp.git"

function Show-Hints {
    Write-Host "Install the missing tools, then run this script again:"
    Write-Host "  winget install --id Git.Git -e"
    Write-Host "  winget install --id Kitware.CMake -e"
    Write-Host "  winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override ""--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"""
}

$missing = @()
foreach ($tool in @("git", "cmake")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { $missing += $tool }
}
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$hasCompiler = (Get-Command cl -ErrorAction SilentlyContinue) -or (Get-Command g++ -ErrorAction SilentlyContinue) -or (Get-Command clang++ -ErrorAction SilentlyContinue) -or (Test-Path $vswhere)
if (-not $hasCompiler) { $missing += "a C++ compiler (Visual Studio Build Tools with the C++ workload)" }
if ($missing.Count -gt 0) {
    Write-Host "Missing: $($missing -join ', ')" -ForegroundColor Red
    Show-Hints
    exit 1
}

$cmakeVersion = (cmake --version | Select-Object -First 1) -replace '^cmake version ', ''
if ([version]($cmakeVersion -replace '-.*$', '') -lt [version]"3.14") {
    Write-Host "cmake $cmakeVersion is too old: 3.14 or newer is needed." -ForegroundColor Red
    Show-Hints
    exit 1
}

if (-not (Test-Path (Join-Path $Dir ".git"))) {
    Write-Host "Cloning llama.cpp into $Dir"
    git clone --depth 1 $Repo $Dir
} else {
    Write-Host "Updating llama.cpp in $Dir"
    git -C $Dir pull --ff-only
}

$cudaFlag = "-DGGML_CUDA=OFF"
if (Get-Command nvcc -ErrorAction SilentlyContinue) {
    $cudaFlag = "-DGGML_CUDA=ON"
    Write-Host "CUDA toolkit found: building with NVIDIA GPU support."
} else {
    Write-Host "No CUDA toolkit (nvcc): building for CPU only. Install CUDA for NVIDIA GPU speed."
}

$build = Join-Path $Dir "build-dent"
cmake -S $Dir -B $build -DCMAKE_BUILD_TYPE=Release $cudaFlag
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed" }
cmake --build $build --config Release --target llama-bench llama-server
if ($LASTEXITCODE -ne 0) { throw "cmake build failed" }

# Visual Studio puts binaries in bin\Release; other generators use bin\.
$candidates = @(
    (Join-Path $build "bin\Release\llama-bench.exe"),
    (Join-Path $build "bin\llama-bench.exe")
)
$bin = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($bin) {
    Write-Host "Done: $bin" -ForegroundColor Green
    Write-Host "Dent finds it automatically. Check with: dent --check"
} else {
    Write-Host "Build finished but llama-bench.exe was not found under $build\bin" -ForegroundColor Red
    exit 1
}
