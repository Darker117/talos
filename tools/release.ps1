<#
  Publish a Talos build from this PC: the same thing .github/workflows/release.yml does on GitHub,
  for when Actions can't run (or you'd rather ship by hand).

    .\tools\release.ps1 -Channel dev     push dev, build, prerelease v<version>-dev.<n> in Darker117/talos-dev
    .\tools\release.ps1 -Channel main    push main to both repos, build, release v<version> in Darker117/talos

  Needs the GitHub CLI signed in (gh auth login) with write access to the repo. Main releases once per
  version: bump __version__ in talos\__init__.py to ship a new one.
#>
param(
    [Parameter(Mandatory)][ValidateSet("main", "dev")][string]$Channel,
    [switch]$NoPush
)
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot
Set-Location $Root

$repo = if ($Channel -eq "main") { "Darker117/talos" } else { "Darker117/talos-dev" }
$branch = $Channel
$base = (Select-String -Path talos\__init__.py -Pattern '__version__ = "([^"]+)"').Matches[0].Groups[1].Value

$current = (git rev-parse --abbrev-ref HEAD).Trim()
if ($current -ne $branch) { throw "check out the $branch branch first (you are on $current)" }
if (git status --porcelain --untracked-files=no) { throw "commit your changes first: the release is built from the last commit" }

if (-not $NoPush) {
    git push origin $branch
    if ($LASTEXITCODE) { throw "git push origin $branch failed" }
    if ($Channel -eq "main") {
        git push public main
        if ($LASTEXITCODE) { throw "git push public main failed" }
    }
}

if ($Channel -eq "dev") {
    # one past the newest dev build, whoever built it (this script or CI)
    $n = 0
    foreach ($t in (gh release list --repo $repo --limit 100 --json tagName --jq '.[].tagName')) {
        if ($t -match '-dev\.(\d+)$') { $n = [Math]::Max($n, [int]$Matches[1]) }
    }
    $build = $n + 1
    $ver = "$base-dev.$build"
} else {
    $build = 0
    $ver = $base
}
$tag = "v$ver"
$ErrorActionPreference = "Continue"   # gh prints "release not found" on stderr: not an error here
gh release view $tag --repo $repo *> $null
$exists = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = "Stop"
if ($exists) { throw "$tag is already released in ${repo}: bump __version__ in talos\__init__.py" }

$sha = (git rev-parse HEAD).Trim()
& (Join-Path $Root "build.ps1") -Channel $Channel -Build $build -Commit $sha
$exe = Join-Path $Root "dist\TalosSetup-$ver.exe"
if (-not (Test-Path $exe)) { throw "the build did not produce $exe" }
# Linux: the wheel install.sh installs, and install.sh itself (curl .../releases/latest/download/install.sh | sh)
$whl = Get-ChildItem (Join-Path $Root "dist") -Filter "talos-*-py3-none-any.whl" | Select-Object -First 1
if (-not $whl) { throw "the build did not produce the Linux package" }
$sh = Join-Path $Root "installer\linux\install.sh"
$assets = @($exe, $whl.FullName, $sh)

if ($Channel -eq "main") {
    gh release create $tag @assets --repo $repo --target $sha --title "Talos $ver" --generate-notes --latest
} else {
    $subject = (git log -1 --pretty=%s).Trim()
    gh release create $tag @assets --repo $repo --target $sha --title "Talos $ver" --prerelease `
        --notes "Dev build $ver from $($sha.Substring(0, 7)): $subject"
    $old = gh release list --repo $repo --limit 100 --json tagName,isPrerelease,createdAt | ConvertFrom-Json |
        Where-Object { $_.isPrerelease } | Sort-Object createdAt -Descending | Select-Object -Skip 10
    foreach ($r in $old) { gh release delete $r.tagName --repo $repo --yes --cleanup-tag }
}
if ($LASTEXITCODE) { throw "gh release create failed" }
Write-Host "`nPublished $tag to $repo" -ForegroundColor Green
