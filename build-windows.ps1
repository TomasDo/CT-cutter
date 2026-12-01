$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    py -3.12-64 -m venv .venv
    if ($LASTEXITCODE) { throw "Creating the Windows virtual environment failed." }
}
& $Python -c "import sys, sysconfig; assert sys.platform == 'win32' and sysconfig.get_platform() == 'win-amd64'"
if ($LASTEXITCODE) { throw "Use an x64 Windows Python virtual environment." }

& $Python -m pip install -r requirements-dev.txt
if ($LASTEXITCODE) { throw "Installing build dependencies failed." }

& $Python -m pytest -q
if ($LASTEXITCODE) { throw "Tests failed." }

& $Python -m PyInstaller --noconfirm --noupx --onedir --windowed --name CT-cut `
    --hidden-import gdcm --collect-binaries _gdcm --hidden-import libjpeg --hidden-import openjpeg `
    --copy-metadata pylibjpeg --copy-metadata pylibjpeg-libjpeg --copy-metadata pylibjpeg-openjpeg main.py
if ($LASTEXITCODE) { throw "Packaging CT-cut failed." }

$Exe = Join-Path $PSScriptRoot "dist\CT-cut\CT-cut.exe"
$DecoderCheck = Start-Process -FilePath $Exe -ArgumentList "--check-decoders" -Wait -PassThru
if ($DecoderCheck.ExitCode -ne 0) { throw "Bundled DICOM decoders could not be loaded." }

Compress-Archive -Path "dist\CT-cut" -DestinationPath "dist\CT-cut-windows-x64.zip" -Force
Get-Item "dist\CT-cut-windows-x64.zip"
