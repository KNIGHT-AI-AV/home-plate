# Home Plate installer for Windows (PowerShell 5.1 or 7).
#
#   irm https://homeplate-app.pages.dev/install.ps1 | iex
#
# Installs the `homeplate` Python package with uv, pipx or pip, in that order of preference.
# It changes no system settings and needs no administrator rights. Home Plate is not code-signed.
# Set HOMEPLATE_SOURCE to install from a specific wheel file or URL instead of the package index.

$ErrorActionPreference = 'Stop'
$source = if ($env:HOMEPLATE_SOURCE) { $env:HOMEPLATE_SOURCE } else { 'homeplate' }

function Find-Python {
    foreach ($candidate in @(@('py', '-3'), @('python'), @('python3'))) {
        $exe = $candidate[0]
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        $rest = @($candidate | Select-Object -Skip 1)
        try {
            $ver = & $exe @rest -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>$null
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
    $scripts = & $exe @rest -c 'import sysconfig; print(sysconfig.get_path("scripts", "nt_user"))'
    if ($scripts -and -not (($env:Path -split ';') -contains $scripts)) {
        Write-Host ''
        Write-Host "Add this folder to your PATH to run homeplate from anywhere: $scripts"
        Write-Host "Until then you can run: $exe $($rest -join ' ') -m homeplate"
    }
}

Write-Host ''
Write-Host 'Done. Try:'
Write-Host '  homeplate scan'
Write-Host '  homeplate pick --task chat'
Write-Host 'Open a new terminal first if the command is not found.'
