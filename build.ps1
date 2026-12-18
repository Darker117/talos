<#
  Build Talos: icons -> llama.cpp backend -> Talos.exe + talos-cli.exe -> TalosSetup-<version>.exe

    .\build.ps1                 full build, bundles the Vulkan llama.cpp build
    .\build.ps1 -NoBackend      skip bundling llama.cpp (the app fetches the right build on first start)
    .\build.ps1 -UpdateBackend  bundle the newest llama.cpp release instead of the one already in vendor\
    .\build.ps1 -SkipInstaller  stop after the PyInstaller folder (dist\Talos)
    .\build.ps1 -Channel dev -Build 57   stamp a dev-channel build (version 0.2.0-dev.57); CI does this

  Output: dist\Talos\ (portable folder) and dist\TalosSetup-<version>.exe (installer wizard)
#>
param(
    [switch]$NoBackend,
    [switch]$SkipInstaller,
    [switch]$UpdateBackend,
    [string]$Backend = "vulkan",
    [ValidateSet("local", "main", "dev")][string]$Channel = "local",
    [int]$Build = 0,
    [string]$Commit = ""
)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location $Root

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Yellow }

# ---------------------------------------------------------------- python env
$py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Step "Creating virtual environment"
    $base = (Get-Command py -ErrorAction SilentlyContinue)
    if ($base) { & py -3 -m venv .venv } else { & python -m venv .venv }
}
Step "Installing build requirements"
& $py -m pip install --disable-pip-version-check -q -r requirements-build.txt
if ($LASTEXITCODE) { throw "pip install failed" }

$base = (& $py -c "import talos; print(talos.__version__)").Trim()
$version = if ($Channel -eq "dev") { "$base-dev.$Build" } else { $base }
if (-not $Commit) { try { $Commit = (& git rev-parse HEAD 2>$null) } catch { $Commit = "" } }
if (-not $Commit) { $Commit = "" }
Write-Host "Talos $version ($Channel channel)"

# what this build is: the app reads it to know its version, channel and commit (update checks)
$buildJson = [ordered]@{ version = $version; channel = $Channel; build = $Build; commit = "$Commit".Trim();
                         date = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ") } | ConvertTo-Json -Compress
[IO.File]::WriteAllText((Join-Path $Root "talos\_build.json"), $buildJson, (New-Object Text.UTF8Encoding $false))

Step "Building the Linux package (talos-*.whl for install.sh)"
Get-ChildItem (Join-Path $Root "dist") -Filter "talos-*-py3-none-any.whl" -ErrorAction SilentlyContinue | Remove-Item -Force
& $py (Join-Path $Root "tools\build_wheel.py") --out (Join-Path $Root "dist")
if ($LASTEXITCODE) { throw "building the Linux package failed" }

# keep the exe's file properties in step with talos/__init__.py
$nums = ($base -split '[.\-+]')[0..2] + @("$Build")
$tuple = ($nums[0..3] | ForEach-Object { [int]$_ }) -join ", "
$vi = Get-Content packaging\version_info.txt -Raw
$vi = $vi -replace 'filevers=\([^)]*\)', "filevers=($tuple)" -replace 'prodvers=\([^)]*\)', "prodvers=($tuple)"
$vi = $vi -replace "StringStruct\('FileVersion', '[^']*'\)", "StringStruct('FileVersion', '$version')"
$vi = $vi -replace "StringStruct\('ProductVersion', '[^']*'\)", "StringStruct('ProductVersion', '$version')"
New-Item -ItemType Directory -Force build | Out-Null
Set-Content build\version_info.txt $vi -Encoding utf8 -NoNewline   # the spec prefers this stamped copy

# ---------------------------------------------------------------- assets
Step "Rendering icon and installer art"
& $py tools\make_icons.py
if ($LASTEXITCODE) { throw "icon render failed" }

# ---------------------------------------------------------------- llama.cpp
if (-not $NoBackend) {
    Step "Fetching llama.cpp ($Backend) to bundle"
    $fetchArgs = @($Backend, (Join-Path $Root "vendor\llama-$Backend"))
    if ($UpdateBackend) { $fetchArgs += "--update" }
    & $py -I tools\fetch_backend.py @fetchArgs
    if ($LASTEXITCODE) { throw "backend fetch failed" }
} else {
    Write-Host "Skipping llama.cpp bundle: Talos will download the right build on first start."
}

# ---------------------------------------------------------------- executables
Step "Building Talos.exe and talos-cli.exe"
try {
    & $py -m PyInstaller packaging\talos.spec --noconfirm --clean --distpath dist --workpath build\pyinstaller
    if ($LASTEXITCODE) { throw "PyInstaller failed" }
} finally {
    Remove-Item (Join-Path $Root "talos\_build.json") -ErrorAction SilentlyContinue  # bundled now; source runs stay "source"
}
& (Join-Path $Root "dist\Talos\talos-cli.exe") --version
if ($LASTEXITCODE) { throw "talos-cli.exe does not start" }

if ($SkipInstaller) { Write-Host "`nPortable build: dist\Talos\Talos.exe"; exit 0 }

# ---------------------------------------------------------------- installer
Step "Building the installer wizard"
$iscc = @(
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) {
    Write-Host "Inno Setup not found; installing it for this user with winget"
    winget install --id JRSoftware.InnoSetup -e --scope user --accept-package-agreements --accept-source-agreements --disable-interactivity
    $iscc = "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
}
& $iscc /Q "/DAppVersion=$version" "/DFileVersion=$($nums[0..3] -join '.')" installer\talos.iss
if ($LASTEXITCODE) { throw "Inno Setup failed" }
$setup = Get-Item "dist\TalosSetup-$version.exe"
Write-Host ("`nInstaller: {0} ({1:N0} MB)" -f $setup.FullName, ($setup.Length / 1MB)) -ForegroundColor Green
