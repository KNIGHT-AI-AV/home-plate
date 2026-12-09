# Home Plate installer for Windows (PowerShell 5.1 or 7).
#
#   irm https://homeplate-app.pages.dev/install.ps1 | iex
#
# Downloads the latest Home Plate wheel from the release folder below, checks it against the published
# SHA256SUMS, and installs that file with uv, pipx or pip, in that order of preference.
# It changes no system settings and needs no administrator rights. Home Plate is not code-signed.
#
# Settings (all optional):
#   HOMEPLATE_SOURCE    install this wheel file or URL instead (no checksum check: your choice)
#   HOMEPLATE_DOWNLOAD  the release folder holding version.json, the wheel and SHA256SUMS
#
# Uninstall: uv tool uninstall homeplate, pipx uninstall homeplate, or pip uninstall homeplate

$ErrorActionPreference = 'Stop'
$download = if ($env:HOMEPLATE_DOWNLOAD) { $env:HOMEPLATE_DOWNLOAD.TrimEnd('/') } else { 'https://homeplate-app.pages.dev/download' }
$source = $env:HOMEPLATE_SOURCE
$release = $null

# The latest release wheel, downloaded and checked against SHA256SUMS before anything is installed.
function Get-ReleaseWheel {
    $dir = Join-Path ([IO.Path]::GetTempPath()) ('homeplate-' + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $dir | Out-Null
    try {
        $latest = Invoke-RestMethod -UseBasicParsing -Uri "$download/version.json"
    } catch {
        throw "Could not reach $download"
    }
    $wheel = [string]$latest.wheel
    if ($wheel -notmatch '^homeplate-[0-9][0-9A-Za-z.+]*-py3-none-any\.whl$') { throw "Could not read the release list at $download" }
    $path = Join-Path $dir $wheel
    Invoke-WebRequest -UseBasicParsing -Uri "$download/$wheel" -OutFile $path
    $sums = (Invoke-WebRequest -UseBasicParsing -Uri "$download/SHA256SUMS").Content
    if ($sums -is [byte[]]) { $sums = [Text.Encoding]::UTF8.GetString($sums) }
    $want = $null
    foreach ($line in ($sums -split "`n")) {
        $parts = $line.Trim() -split '\s+'
        if ($parts.Count -eq 2 -and $parts[1].TrimStart('*') -eq $wheel) { $want = $parts[0].ToLower() }
    }
    $got = (Get-FileHash -Algorithm SHA256 -Path $path).Hash.ToLower()
    if (-not $want -or $want -ne $got) {
        Remove-Item -Recurse -Force -LiteralPath $dir
        throw 'The download does not match the published SHA256SUMS, so nothing was installed.'
    }
    Write-Host "  $wheel matches the published SHA-256"
    return @{ Dir = $dir; Wheel = $path }
}

function Find-Python {
    foreach ($candidate in @(@('py', '-3'), @('python'), @('python3'))) {
        $exe = $candidate[0]
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        $rest = @($candidate | Select-Object -Skip 1)
        try {
            # No double quotes inside -c: Windows PowerShell 5.1 drops them when it starts a program.
            $ver = & $exe @rest -c 'import sys; print(*sys.version_info[:2], sep=chr(46))' 2>$null
        } catch { continue }
        if ($LASTEXITCODE -ne 0 -or -not $ver) { continue }
        $parts = $ver.Trim().Split('.')
        if ([int]$parts[0] -gt 3 -or ([int]$parts[0] -eq 3 -and [int]$parts[1] -ge 9)) {
            return ,(@($exe) + $rest)
        }
    }
    return $null
}

Write-Host 'Installing Home Plate...'
if (-not $source) {
    $release = Get-ReleaseWheel
    $source = $release.Wheel
}
try {
if (Get-Command uv -ErrorAction SilentlyContinue) {
    Write-Host '  using uv'
    & uv tool install --force $source
    if ($LASTEXITCODE -ne 0) { throw 'uv tool install failed' }
    if (-not $env:HOMEPLATE_NO_MODIFY_PATH) { & uv tool update-shell 2>$null | Out-Null }
}
elseif (Get-Command pipx -ErrorAction SilentlyContinue) {
    Write-Host '  using pipx'
    & pipx install --force $source
    if ($LASTEXITCODE -ne 0) { throw 'pipx install failed' }
}
else {
    $py = Find-Python
    if (-not $py) {
        Write-Host ''
        Write-Host 'Home Plate needs Python 3.9 or newer. Install it from https://www.python.org/downloads/ (tick "Add python.exe to PATH"), then run this again.'
        return
    }
    $exe = $py[0]
    $rest = @($py | Select-Object -Skip 1)
    Write-Host "  using pip ($exe)"
    & $exe @rest -m pip install --user --upgrade $source
    if ($LASTEXITCODE -ne 0) { throw 'pip install failed' }
    $scripts = & $exe @rest -c 'import sysconfig; print(sysconfig.get_path(''scripts'', ''nt_user''))'
    if ($scripts -and -not (($env:Path -split ';') -contains $scripts)) {
        Write-Host ''
        Write-Host "Add this folder to your PATH to run homeplate from anywhere: $scripts"
        Write-Host "Until then you can run: $exe $($rest -join ' ') -m homeplate"
    }
}
}
finally {
    if ($release) { Remove-Item -Recurse -Force -LiteralPath $release.Dir -ErrorAction SilentlyContinue }
}

Write-Host ''
Write-Host 'Done. Try:'
Write-Host '  homeplate scan'
Write-Host '  homeplate pick --task chat'
Write-Host 'Open a new terminal first if the command is not found.'
