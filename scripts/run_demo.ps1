param([int]$Epochs = 16, [switch]$NoViewer)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
& ".\.venv\Scripts\python.exe" -m visionmesh demo --epochs $Epochs
if ($LASTEXITCODE -ne 0) { throw "Demo failed. See the preceding error." }
if (-not $NoViewer) {
    $Viewer = ".\out\build\windows-release\bin\visionmesh_viewer.exe"
    if (-not (Test-Path $Viewer)) { throw "Build windows-release to create the Vulkan viewer, or pass -NoViewer." }
    & $Viewer "runs/demo/reconstruction/mesh.ply"
    if ($LASTEXITCODE -ne 0) { throw "Viewer failed. See the preceding error." }
}
