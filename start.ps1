<#
.SYNOPSIS
    DraftSage One-Click Launcher for Windows PowerShell (zero manual venv activation).
.EXAMPLE
    .\start.ps1
    .\start.ps1 -InstallCommand
    .\start.ps1 -SetupOnly
    .\start.ps1 -Reinstall -WithAntigravity
#>
[CmdletBinding()]
param(
    [switch]$SetupOnly,
    [switch]$Reinstall,
    [switch]$WithAntigravity,
    [switch]$InstallCommand,
    [switch]$NoOpen,
    [int]$Port = 0
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RootDir

$VenvDir = Join-Path $RootDir ".venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
$StampFile = Join-Path $VenvDir ".draftsage_ready"

function Find-Python311 {
    $candidates = @(
        @("py", @("-3")),
        @("python", @()),
        @("python3", @())
    )
    foreach ($cand in $candidates) {
        $exe = $cand[0]
        $prefix = $cand[1]
        if (Get-Command $exe -ErrorAction SilentlyContinue) {
            & $exe @($prefix + @("-c", "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)")) 2>$null
            if ($LASTEXITCODE -eq 0) {
                return @{ Exe = $exe; Args = $prefix }
            }
        }
    }
    return $null
}

$NeedsSetup = $Reinstall -or (-not (Test-Path $VenvPy)) -or (-not (Test-Path $StampFile))
if (-not $NeedsSetup) {
    $pyprojectTime = (Get-Item (Join-Path $RootDir "pyproject.toml")).LastWriteTimeUtc
    $stampTime = (Get-Item $StampFile).LastWriteTimeUtc
    if ($pyprojectTime -gt $stampTime) { $NeedsSetup = $true }
}

if ($NeedsSetup) {
    Write-Host "`n  [DraftSage] First-time setup — configuring isolated Python environment..." -ForegroundColor Cyan
    $py = Find-Python311
    if (-not $py) {
        Write-Host "`n  ERROR: Python 3.11+ was not found. Install from https://www.python.org/downloads/ (check 'Add Python to PATH')." -ForegroundColor Red
        exit 1
    }

    if ($Reinstall -or (-not (Test-Path $VenvPy))) {
        Write-Host "  -> Creating .venv..."
        & $py.Exe @($py.Args + @("-m", "venv", $VenvDir))
    }

    Write-Host "  -> Installing DraftSage Python packages..."
    & $VenvPy -m pip install --upgrade pip --quiet
    if ($WithAntigravity) {
        & $VenvPy -m pip install -e ".[antigravity]"
    } else {
        & $VenvPy -m pip install -e .
    }
    Set-Content -Path $StampFile -Value "ready"
}

$DistIndex = Join-Path $RootDir "frontend\dist\index.html"
if ($Reinstall -or (-not (Test-Path $DistIndex))) {
    if (Get-Command npm -ErrorAction SilentlyContinue) {
        Write-Host "  -> Building DraftSage War-Room UI (frontend/dist)..." -ForegroundColor Cyan
        Push-Location (Join-Path $RootDir "frontend")
        try {
            if ($Reinstall -or (-not (Test-Path "node_modules"))) {
                npm install
            }
            npm run build
        } finally {
            Pop-Location
        }
    } else {
        Write-Host "  WARNING: Node.js/npm not found. Install Node.js 20+ from https://nodejs.org/ and re-run .\start.ps1 -Reinstall." -ForegroundColor Yellow
    }
}

$EnvFile = Join-Path $RootDir ".env"
$EnvExample = Join-Path $RootDir ".env.example"
if ((-not (Test-Path $EnvFile)) -and (Test-Path $EnvExample)) {
    Copy-Item $EnvExample $EnvFile
}

if ($InstallCommand) {
    $BinDir = Join-Path $env:LOCALAPPDATA "DraftSage\bin"
    New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
    $ShimPath = Join-Path $BinDir "draftsage.cmd"
    $ShimContent = "@echo off`r`ncall `"$RootDir\start.bat`" %*`r`n"
    Set-Content -Path $ShimPath -Value $ShimContent -Encoding ASCII

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if ($UserPath -notlike "*$BinDir*") {
        $NewPath = if ($UserPath) { "$UserPath;$BinDir" } else { $BinDir }
        [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
        Write-Host "`n  [DraftSage] Installed global 'draftsage' command and added $BinDir to your user PATH." -ForegroundColor Green
        Write-Host "  Open a new terminal and run 'draftsage' from anywhere (no venv activation needed)!" -ForegroundColor Green
    } else {
        Write-Host "`n  [DraftSage] Global 'draftsage' command updated at $ShimPath." -ForegroundColor Green
    }
    if ($SetupOnly) { exit 0 }
}

if ($SetupOnly) {
    Write-Host "`n  [DraftSage] Setup complete! Run .\start.ps1 or double-click start.bat anytime." -ForegroundColor Green
    exit 0
}

$CliArgs = @("-m", "draftsage.cli")
if ($NoOpen) { $CliArgs += "--no-open" }
if ($Port -gt 0) { $CliArgs += @("--port", "$Port") }

& $VenvPy @CliArgs
