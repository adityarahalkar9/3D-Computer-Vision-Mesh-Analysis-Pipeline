param([switch]$Headless)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed (exit $LASTEXITCODE). Fix the reported error and rerun." }
}
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)){
    $VsWhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio/Installer/vswhere.exe"
    if (-not (Test-Path $VsWhere)){
        throw "Install Visual Studio Desktop development with C++ first." 
    }
    $VsPath = & $VsWhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $VsPath) { 
        throw "No Visual Studio C++ toolchain found. Add Desktop development with C++ in Visual Studio Installer." 
    }
    Import-Module (Join-Path $VsPath "Common7/Tools/Microsoft.VisualStudio.DevShell.dll")
    Enter-VsDevShell -VsInstallPath $VsPath -SkipAutomaticLocation -DevCmdArguments "-arch=x64 -host_arch=x64"
}
if (-not (Test-Path ".venv/Scripts/python.exe")){
    Invoke-Checked "py" @("-3.14", "-m", "venv", ".venv")
}
$Python = Join-Path $ProjectRoot ".venv/Scripts/python.exe"
Invoke-Checked $Python @("-c", "import sys,struct; assert sys.version_info[:2] == (3,14) and struct.calcsize('P') == 8, 'Use 64-bit Python 3.14'")
Invoke-Checked $Python @("-m", "pip", "install", "--upgrade", "pip")
Invoke-Checked $Python @("-m", "pip", "install", "torch==2.10.0", "torchvision==0.25.0", "--index-url", "https://download.pytorch.org/whl/cpu")
Invoke-Checked $Python @("-m", "pip", "install", "-r", "requirements.txt")
Invoke-Checked $Python @("-m", "pip", "install", "--no-deps", "-e", ".")
$env:PATH = (Join-Path $ProjectRoot ".venv/Scripts") + ";" + $env:PATH
if (-not $Headless -and (-not $env:VULKAN_SDK -or -not (Test-Path (Join-Path $env:VULKAN_SDK "Bin/glslc.exe")))) {
    throw "Install the LunarG Vulkan SDK 1.4 with shader tools, reopen PowerShell, and rerun. Or use -Headless for Python/C++ only."
}
$Preset = if ($Headless) { "windows-headless" } else { "windows-release" }
$CMake = Join-Path $ProjectRoot ".venv/Scripts/cmake.exe"
Invoke-Checked $CMake @("--preset", $Preset)
Invoke-Checked $CMake @("--build", "--preset", $Preset, "--parallel")
Invoke-Checked (Join-Path $ProjectRoot ".venv/Scripts/ctest.exe") @("--preset", $Preset)
Invoke-Checked $Python @("-m", "visionmesh", "doctor")
Write-Host "Setup complete. Run: .\.venv\Scripts\python.exe -m visionmesh demo"
