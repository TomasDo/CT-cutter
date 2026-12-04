$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    py -3.12-64 -m venv .venv
    if ($LASTEXITCODE) { throw "Creating the Windows virtual environment failed." }
}
& $Python -c "import sys, sysconfig; assert sys.platform == 'win32' and sysconfig.get_platform() == 'win-amd64'"
if ($LASTEXITCODE) { throw "Use an x64 Windows Python virtual environment." }

$Version = & $Python -c "from ctcut import __version__; print(__version__)"
if ($LASTEXITCODE -ne 0 -or $Version -notmatch '^[0-9]+\.[0-9]+\.[0-9]+$') {
    throw "Invalid CT-cut version. Expected major.minor.patch."
}
$VersionParts = [Version]$Version
$VersionTuple = "$($VersionParts.Major), $($VersionParts.Minor), $($VersionParts.Build), 0"

& $Python -m pip install -r requirements-dev.txt
if ($LASTEXITCODE) { throw "Installing build dependencies failed." }

& $Python -m pytest -q
if ($LASTEXITCODE) { throw "Tests failed." }

$BuildDirectory = Join-Path $PSScriptRoot "build"
New-Item -ItemType Directory -Path $BuildDirectory -Force | Out-Null
$VersionFile = Join-Path $BuildDirectory "ctcut-version.txt"
@"
VSVersionInfo(
    ffi=FixedFileInfo(
        filevers=($VersionTuple),
        prodvers=($VersionTuple),
        mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)
    ),
    kids=[
        StringFileInfo([StringTable('040904B0', [
            StringStruct('FileDescription', 'CT-cut'),
            StringStruct('FileVersion', '$Version'),
            StringStruct('OriginalFilename', 'CT-cut.exe'),
            StringStruct('ProductName', 'CT-cut'),
            StringStruct('ProductVersion', '$Version')
        ])]),
        VarFileInfo([VarStruct('Translation', [1033, 1200])])
    ]
)
"@ | Set-Content -LiteralPath $VersionFile -Encoding Ascii

& $Python -m PyInstaller --noconfirm --noupx --onedir --windowed --name CT-cut `
    --version-file $VersionFile `
    --hidden-import gdcm --collect-binaries _gdcm --hidden-import libjpeg --hidden-import openjpeg `
    --copy-metadata pylibjpeg --copy-metadata pylibjpeg-libjpeg --copy-metadata pylibjpeg-openjpeg main.py
if ($LASTEXITCODE) { throw "Packaging CT-cut failed." }

$Exe = Join-Path $PSScriptRoot "dist\CT-cut\CT-cut.exe"
$ExeVersion = (Get-Item -LiteralPath $Exe).VersionInfo
if ($ExeVersion.FileVersion -ne $Version -or $ExeVersion.ProductVersion -ne $Version) {
    throw "The bundled executable version does not match CT-cut $Version."
}
$DecoderCheck = Start-Process -FilePath $Exe -ArgumentList "--check-decoders" -Wait -PassThru
if ($DecoderCheck.ExitCode -ne 0) { throw "Bundled DICOM decoders could not be loaded." }

$Archive = Join-Path $PSScriptRoot "dist\CT-cut-${Version}-windows-x64.zip"
Compress-Archive -LiteralPath "dist\CT-cut" -DestinationPath $Archive -Force
Get-Item -LiteralPath $Archive
