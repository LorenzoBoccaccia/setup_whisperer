# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later
<#
.SYNOPSIS
    Brings a Windows machine from "nothing installed" to a running Setup Whisperer.

.DESCRIPTION
    Every step asserts one invariant and is a no-op once that invariant holds.
    A step that cannot establish its invariant throws, except the update: a
    checkout that cannot fast-forward still runs the code it already has.
#>
[CmdletBinding()]
param(
    # Linnet voices to make available. Each is a 14 KB speaker embedding over the
    # shared weights, so the default is the whole picker.
    [ValidateSet('linnet-en-m1', 'linnet-en-f1')]
    [string[]] $Voices = @('linnet-en-m1', 'linnet-en-f1'),

    # Launch whatever is checked out without contacting the remote.
    [switch] $SkipUpdate,

    # Everything else is the app's own and is handed to main.py as given
    # (see `main.py --help`).
    [Parameter(ValueFromRemainingArguments)]
    [string[]] $AppArguments = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = Split-Path -Parent $PSScriptRoot
$LinnetRelease = 'https://huggingface.co/VoxRT/linnet-en-35m/resolve/2a8dab99038cd905868fce06997cccb4d491d1a0'
$LinnetHome = Join-Path $Root 'linnet'
$PortableGitApi = 'https://api.github.com/repos/git-for-windows/git/releases/latest'

# matplotlib 3.8.4 publishes no cp313 wheels and building it from source on a
# bare Windows box is not a thing that happens, so 3.12 is the ceiling.
$OldestPython = [Version]'3.10'
$NewestPython = [Version]'3.12'
$PythonPackageId = 'Python.Python.3.12'
$PythonInstallerUrl = 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe'

# linnet-tts 0.4.0 publishes no Windows wheel, so pip compiles it.
$OldestRust = [Version]'1.85'

# Downloads and machine-wide tools land outside the checkout so a wiped clone
# does not re-fetch them.
$ToolsHome = Join-Path $env:LOCALAPPDATA 'setup-whisperer'

function Write-Step([string] $Message) { Write-Host "==> $Message" -ForegroundColor Cyan }
function Write-Warn([string] $Message) { Write-Host "!!  $Message" -ForegroundColor Yellow }

function Invoke-Tool {
    param([string] $Exe, [string[]] $Arguments)

    # A tool's chatter belongs on the console, never in the caller's pipeline:
    # in PowerShell an uncaptured native command contributes to the enclosing
    # function's return value, so a function that returns a path would other-
    # wise return pip's progress lines with it.
    & $Exe @Arguments | Out-Host
    return $LASTEXITCODE
}

function Assert-Tool {
    param([string] $Exe, [string[]] $Arguments, [string] $FailureMessage)

    $status = Invoke-Tool $Exe $Arguments
    if ($status -ne 0) { throw "$FailureMessage (exit $status)" }
}

function Invoke-Installer {
    param([string] $Path, [string] $Arguments, [string] $FailureMessage)

    $process = Start-Process -FilePath $Path -ArgumentList $Arguments -Wait -PassThru -NoNewWindow
    if ($process.ExitCode -ne 0) { throw "$FailureMessage (exit $($process.ExitCode))" }
}

function Find-OnPath([string] $Exe) {
    $command = Get-Command $Exe -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($command) { return $command.Source }
    return $null
}

function Update-ProcessPath {
    # An installer that just ran wrote PATH to the registry; this process still
    # holds the PATH it started with.
    $scopes = 'Machine', 'User' | ForEach-Object { [Environment]::GetEnvironmentVariable('Path', $_) }
    $env:Path = ($scopes | Where-Object { $_ }) -join ';'
}

function Save-Download {
    param([string] $Url, [string] $Destination)

    if (Test-Path -LiteralPath $Destination) { return $Destination }

    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null
    # Downloaded to a .part and renamed only on success, so an interrupted
    # 80 MB fetch resumes instead of leaving a truncated file that looks done.
    $partial = "$Destination.part"
    Assert-Tool curl.exe @(
        '--location', '--fail', '--retry', '3', '--continue-at', '-',
        '--progress-bar', '--output', $partial, $Url
    ) "Could not download $Url"
    Move-Item -LiteralPath $partial -Destination $Destination -Force
    return $Destination
}

function Install-Git {
    Write-Step 'Installing Git for Windows'

    if (Find-OnPath 'winget.exe') {
        Invoke-Tool winget.exe @(
            'install', '--id', 'Git.Git', '--exact', '--source', 'winget', '--silent',
            '--accept-package-agreements', '--accept-source-agreements'
        ) | Out-Null
        Update-ProcessPath
        $installed = Find-OnPath 'git.exe'
        if ($installed) { return $installed }
        Write-Warn 'winget did not produce a usable git - falling back to a portable copy.'
    }

    $release = Invoke-RestMethod $PortableGitApi -Headers @{ 'User-Agent' = 'setup-whisperer-bootstrap' }
    $asset = $release.assets | Where-Object { $_.name -like 'PortableGit-*-64-bit.7z.exe' } |
        Select-Object -First 1
    if (-not $asset) { throw "No 64-bit PortableGit in the latest release at $PortableGitApi" }

    $archive = Save-Download $asset.browser_download_url (Join-Path $ToolsHome $asset.name)
    $target = Join-Path $ToolsHome 'PortableGit'
    Invoke-Installer $archive "-o`"$target`" -y" 'PortableGit extraction failed'

    $git = Join-Path $target 'cmd\git.exe'
    if (-not (Test-Path -LiteralPath $git)) { throw "PortableGit extracted to $target without cmd\git.exe" }
    return $git
}

function Resolve-Git {
    $onPath = Find-OnPath 'git.exe'
    if ($onPath) { return $onPath }

    $portable = Join-Path $ToolsHome 'PortableGit\cmd\git.exe'
    if (Test-Path -LiteralPath $portable) { return $portable }

    return Install-Git
}

function Sync-Repository {
    if ($SkipUpdate) { return }
    if (-not (Test-Path -LiteralPath (Join-Path $Root '.git'))) { return }

    Write-Step 'Updating to the latest revision'
    if ((Invoke-Tool (Resolve-Git) @('-C', $Root, 'pull', '--ff-only')) -ne 0) {
        Write-Warn 'Could not fast-forward - launching the revision already checked out.'
        Write-Warn 'Commit, stash or discard the local changes above to resume updating.'
    }
}

function Get-InterpreterVersion([string] $Exe) {
    if (-not (Test-Path -LiteralPath $Exe)) { return $null }

    # Microsoft Store python.exe/py.exe stubs only advertise; asking for a
    # version distinguishes them from a real interpreter. The argument is
    # unquoted because Windows PowerShell strips quotes for native executables.
    $ErrorActionPreference = 'Continue'
    $reported = & $Exe --version 2>&1
    if ($LASTEXITCODE -ne 0) { return $null }

    if ("$reported" -match 'Python (?<major>\d+)\.(?<minor>\d+)') {
        return [Version]::new([int] $Matches['major'], [int] $Matches['minor'])
    }
    return $null
}

function Get-LauncherInterpreters {
    $launcher = Find-OnPath 'py.exe'
    if (-not $launcher) { return @() }

    $listing = & $launcher -0p
    if ($LASTEXITCODE -ne 0) { return @() }

    $paths = @()
    foreach ($line in $listing) {
        # " -V:3.12          C:\...\python.exe" / " -V:3.14t[-64] *   C:\...\python3.14t.exe"
        if ($line -match '^\s*-V:\d+\.\d+(?<variant>\S*)\s+\*?\s*(?<path>[A-Za-z]:\\.+\.exe)\s*$') {
            # Free-threaded builds have no wheels for this dependency set.
            if ($Matches['variant'] -notmatch '^t') { $paths += $Matches['path'] }
        }
    }
    return $paths
}

function Find-Interpreter {
    $candidates = @(Get-LauncherInterpreters)
    $candidates += @(Get-Command python.exe -CommandType Application -ErrorAction SilentlyContinue |
        ForEach-Object { $_.Source })
    $candidates += Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
    $candidates += 'C:\Python312\python.exe'

    $usable = foreach ($exe in ($candidates | Where-Object { $_ } | Select-Object -Unique)) {
        $version = Get-InterpreterVersion $exe
        if ($version -and $version -ge $OldestPython -and $version -le $NewestPython) {
            [pscustomobject]@{ Path = $exe; Version = $version }
        }
    }

    $newest = $usable | Sort-Object Version -Descending | Select-Object -First 1
    if ($newest) { return $newest.Path }
    return $null
}

function Install-Python {
    Write-Step "Installing Python $NewestPython"

    if (Find-OnPath 'winget.exe') {
        Invoke-Tool winget.exe @(
            'install', '--id', $PythonPackageId, '--exact', '--source', 'winget',
            '--scope', 'user', '--silent',
            '--accept-package-agreements', '--accept-source-agreements'
        ) | Out-Null
        Update-ProcessPath
        if (Find-Interpreter) { return }
        Write-Warn 'winget did not produce a usable Python - falling back to the python.org installer.'
    }

    $installer = Save-Download $PythonInstallerUrl (Join-Path $ToolsHome (Split-Path -Leaf $PythonInstallerUrl))
    Invoke-Installer $installer '/quiet InstallAllUsers=0 PrependPath=1 Include_launcher=1 Include_test=0' `
        'Python installation failed'
    Update-ProcessPath
}

function Resolve-HostPython {
    $found = Find-Interpreter
    if ($found) { return $found }

    Install-Python
    $found = Find-Interpreter
    if (-not $found) {
        throw "Python $OldestPython-$NewestPython is still not reachable after installing it. " +
              "Install it manually from $PythonInstallerUrl and re-run start.bat."
    }
    return $found
}

function Resolve-VenvPython {
    $venv = Join-Path $Root '.venv'
    $python = Join-Path $venv 'Scripts\python.exe'
    if (Get-InterpreterVersion $python) { return $python }

    if (Test-Path -LiteralPath $venv) {
        # Present but not runnable: the interpreter it was built against is gone.
        Write-Warn "$venv is unusable - rebuilding it."
        Remove-Item -LiteralPath $venv -Recurse -Force
    }

    Write-Step 'Creating the virtual environment'
    Assert-Tool (Resolve-HostPython) @('-m', 'venv', $venv) 'Could not create the virtual environment'
    Assert-Tool $python @('-m', 'pip', 'install', '--upgrade', 'pip', '--disable-pip-version-check') `
        'Could not upgrade pip'
    return $python
}

function Assert-RustToolchain {
    # rustup puts its bin directory on the user's PATH, which a console opened
    # before that install has not seen.
    $cargoBin = Join-Path $env:USERPROFILE '.cargo\bin'
    if (-not (Find-OnPath 'cargo.exe') -and (Test-Path -LiteralPath (Join-Path $cargoBin 'cargo.exe'))) {
        $env:Path = "$cargoBin;$env:Path"
    }

    $remedy = "Install Rust $OldestRust or later from https://rustup.rs and the Visual Studio Build Tools " +
              'with the "Desktop development with C++" workload, then re-run start.bat.'
    foreach ($tool in 'cargo.exe', 'rustc.exe') {
        if (-not (Find-OnPath $tool)) { throw "$tool is needed to build linnet-tts and was not found. $remedy" }
    }

    $reported = & (Find-OnPath 'rustc.exe') --version
    if ($LASTEXITCODE -ne 0) { throw "rustc --version failed (exit $LASTEXITCODE). $remedy" }
    if ("$reported" -notmatch '^rustc (?<version>\d+\.\d+)') { throw "Unrecognised rustc version '$reported'. $remedy" }
    if ([Version] $Matches['version'] -lt $OldestRust) { throw "$reported is too old to build linnet-tts. $remedy" }
}

function Install-Dependencies([string] $Python) {
    $requirements = Join-Path $Root 'requirements.txt'
    # Written only after pip succeeds, so a failed install is retried next start.
    $stampFile = Join-Path $Root '.venv\.requirements-stamp'
    $stamp = '{0} {1}' -f (Get-FileHash $requirements -Algorithm SHA256).Hash, (Get-InterpreterVersion $Python)

    if ((Test-Path -LiteralPath $stampFile) -and (Get-Content -LiteralPath $stampFile -Raw).Trim() -eq $stamp) {
        return
    }

    Assert-RustToolchain
    Write-Step 'Installing dependencies'
    Assert-Tool $Python @(
        '-m', 'pip', 'install', '--disable-pip-version-check', '--require-virtualenv', '-r', $requirements
    ) 'Dependency installation failed'
    Set-Content -LiteralPath $stampFile -Value $stamp -Encoding utf8
}

function Install-LinnetFile([string] $RelativePath) {
    $destination = Join-Path $LinnetHome $RelativePath
    if (Test-Path -LiteralPath $destination) { return }

    Write-Step "Downloading Linnet $RelativePath"
    Save-Download "$LinnetRelease/$RelativePath" $destination | Out-Null
}

function Install-LinnetAssets {
    # Apache-2.0 asks for the licence and NOTICE to travel with the weights.
    foreach ($file in 'linnet-en-35m.fp16.safetensors', 'tokenizer.model', 'LICENSE', 'NOTICE') {
        Install-LinnetFile $file
    }
}

function Install-Voice([string] $Name) {
    Install-LinnetFile "voices/$Name.npy"
}

Sync-Repository
$python = Resolve-VenvPython
Install-Dependencies $python
Install-LinnetAssets
foreach ($name in $Voices) { Install-Voice $name }

Write-Step 'Starting Setup Whisperer'
Set-Location -LiteralPath $Root
& $python (Join-Path $Root 'main.py') @AppArguments
exit $LASTEXITCODE
