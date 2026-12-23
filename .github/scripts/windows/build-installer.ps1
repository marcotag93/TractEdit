#Requires -Version 5.1
[CmdletBinding()]
param(
    [switch]$FullBuild,
    [switch]$CheckIsccOnly,
    [string]$SourceDir = '',
    [string]$OutputDir = '',
    [string]$IsccPath = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $ScriptDir '..\..\..')).Path
$PyprojectPath = Join-Path $RepoRoot 'pyproject.toml'
$IssPath = Join-Path $ScriptDir 'tractedit.iss'
$SpecPath = Join-Path $ScriptDir 'tractedit.spec'

function Write-Utf8NoBom {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Content
    )
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Content, $utf8NoBom)
}

function Get-TractEditVersion {
    param([Parameter(Mandatory = $true)][string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Missing pyproject.toml: $Path"
    }
    $inPoetry = $false
    foreach ($line in Get-Content -LiteralPath $Path -Encoding utf8) {
        $trimmed = $line.Trim()
        if ($trimmed -match '^\[(.+)\]$') {
            $inPoetry = ($Matches[1] -eq 'tool.poetry')
            continue
        }
        if ($inPoetry -and $trimmed -match '^version\s*=\s*"([^"]+)"$') {
            return $Matches[1]
        }
    }
    throw "Could not determine [tool.poetry] version from $Path"
}

function Get-InnoAppId {
    param([Parameter(Mandatory = $true)][string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Missing Inno Setup script: $Path"
    }
    foreach ($line in Get-Content -LiteralPath $Path -Encoding utf8) {
        if ($line.Trim() -match '^AppId=\{\{([0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12})\}$') {
            return ('{' + $Matches[1].ToUpperInvariant() + '}')
        }
    }
    throw "Could not extract immutable AppId GUID from $Path"
}

function Parse-InnoVersionString {
    param([string]$Text)
    if (-not $Text) {
        return $null
    }
    if ($Text -match '(?<!\d)(\d+)\.(\d+)(?:\.(\d+))?(?:\.(\d+))?') {
        $major = [int]$Matches[1]
        $minor = [int]$Matches[2]
        # Ignore 0.0 placeholders and internal 51.x compiler ABI numbers.
        if ($major -ge 5 -and $major -le 20) {
            return @{
                Major = $major
                Minor = $minor
                Text  = $Matches[0]
            }
        }
    }
    return $null
}

function Get-InnoSetupRegistryInstalls {
    $results = New-Object System.Collections.Generic.List[hashtable]
    $regKeys = @(
        'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup 6_is1',
        'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup 6_is1',
        'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup 6_is1',
        'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup 7_is1',
        'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup 7_is1',
        'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup 7_is1'
    )
    foreach ($key in $regKeys) {
        $props = Get-ItemProperty -LiteralPath $key -ErrorAction SilentlyContinue
        if (-not $props) {
            continue
        }
        $loc = $null
        if ($props.PSObject.Properties.Name -contains 'InstallLocation') {
            $loc = [string]$props.InstallLocation
        }
        $dispVer = ''
        if ($props.PSObject.Properties.Name -contains 'DisplayVersion') {
            $dispVer = [string]$props.DisplayVersion
        }
        if ($loc) {
            $results.Add(@{
                InstallLocation = $loc.TrimEnd('\')
                DisplayVersion  = $dispVer
            })
        }
    }
    return $results.ToArray()
}

function Get-InnoSetupVersion {
    param(
        [Parameter(Mandatory = $true)][string]$ResolvedPath,
        [object[]]$RegistryInstalls = @()
    )
    $dir = Split-Path -Parent $ResolvedPath
    foreach ($file in @(
        $ResolvedPath,
        (Join-Path $dir 'Compil32.exe'),
        (Join-Path $dir 'ISCmplr.dll')
    )) {
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
            continue
        }
        $info = (Get-Item -LiteralPath $file).VersionInfo
        foreach ($rawVer in @($info.ProductVersion, $info.FileVersion)) {
            $parsed = Parse-InnoVersionString -Text ([string]$rawVer)
            if ($parsed) {
                return $parsed
            }
        }
    }

    foreach ($entry in $RegistryInstalls) {
        if ($entry -and $entry.InstallLocation -and $dir.Equals($entry.InstallLocation, [System.StringComparison]::OrdinalIgnoreCase)) {
            $parsed = Parse-InnoVersionString -Text $entry.DisplayVersion
            if ($parsed) {
                return $parsed
            }
        }
    }

    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        foreach ($flag in @('--version', '/?')) {
            $raw = ''
            try {
                $raw = (& $ResolvedPath $flag 2>&1 | ForEach-Object { $_.ToString() }) -join "`n"
            } catch {
                continue
            }
            if ($raw -match '(?:Inno Setup|version)\s+(\d+\.\d+(?:\.\d+)?)') {
                $parsed = Parse-InnoVersionString -Text $Matches[1]
                if ($parsed) {
                    return $parsed
                }
            }
            if ($raw -match 'Inno Setup\s+([6-9]|[1-9]\d)\s+Command-Line Compiler') {
                $bannerMajor = [int]$Matches[1]
                foreach ($entry in $RegistryInstalls) {
                    if ($entry) {
                        $parsed = Parse-InnoVersionString -Text $entry.DisplayVersion
                        if ($parsed -and $parsed.Major -eq $bannerMajor) {
                            return $parsed
                        }
                    }
                }
                return @{
                    Major = $bannerMajor
                    Minor = 3
                    Text  = "$bannerMajor.x"
                }
            }
        }
    } finally {
        $ErrorActionPreference = $prevEap
        $global:LASTEXITCODE = 0
    }

    return $null
}

function Resolve-IsccExecutable {
    param([string]$ExplicitPath = '')
    $registryInstalls = @(Get-InnoSetupRegistryInstalls)
    $candidates = New-Object System.Collections.Generic.List[string]
    if ($ExplicitPath) {
        $candidates.Add($ExplicitPath)
    }
    if ($env:ISCC_PATH) {
        $candidates.Add($env:ISCC_PATH)
    }
    foreach ($entry in $registryInstalls) {
        if ($entry -and $entry.InstallLocation) {
            $candidates.Add((Join-Path $entry.InstallLocation 'ISCC.exe'))
        }
    }
    foreach ($root in @(${env:ProgramFiles(x86)}, $env:ProgramFiles, (Join-Path $env:LOCALAPPDATA 'Programs'))) {
        if ($root) {
            $candidates.Add((Join-Path $root 'Inno Setup 6\ISCC.exe'))
            $candidates.Add((Join-Path $root 'Inno Setup 7\ISCC.exe'))
        }
    }
    $fromPath = Get-Command 'ISCC.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($fromPath -and $fromPath.Source) {
        $candidates.Add($fromPath.Source)
    }
    if ($env:ProgramData) {
        $candidates.Add((Join-Path $env:ProgramData 'chocolatey\bin\ISCC.exe'))
    }

    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    $rejected = New-Object System.Collections.Generic.List[string]

    foreach ($candidate in $candidates) {
        if (-not $candidate -or -not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            continue
        }
        $resolved = (Resolve-Path -LiteralPath $candidate).Path
        if (-not $seen.Add($resolved)) {
            continue
        }
        $parsed = Get-InnoSetupVersion -ResolvedPath $resolved -RegistryInstalls $registryInstalls
        if (-not $parsed) {
            $rejected.Add("$resolved (unknown version)")
            continue
        }
        if ($parsed.Major -gt 6 -or ($parsed.Major -eq 6 -and $parsed.Minor -ge 3)) {
            return @{
                Path    = $resolved
                Version = $parsed.Text
            }
        }
        $rejected.Add("$resolved (version $($parsed.Text))")
    }

    $detail = if ($rejected.Count -gt 0) {
        ' Rejected candidates: ' + ($rejected -join '; ') + '.'
    } else {
        ''
    }
    throw (
        'Inno Setup 6.3+ (ISCC.exe) was not found.' + $detail + ' ' +
        'Install Inno Setup 6 (for example: choco install innosetup --version=6.4.3 -y) ' +
        'or pass -IsccPath / set ISCC_PATH.'
    )
}

function Assert-WindowsPayload {
    param([Parameter(Mandatory = $true)][string]$PayloadDir)
    $exePath = Join-Path $PayloadDir 'TractEdit.exe'
    $internalDir = Join-Path $PayloadDir '_internal'
    if (-not (Test-Path -LiteralPath $exePath -PathType Leaf)) {
        throw "Missing PyInstaller executable: $exePath"
    }
    if (-not (Test-Path -LiteralPath $internalDir -PathType Container)) {
        throw "Missing PyInstaller internal directory: $internalDir"
    }
    $unexpectedManifest = Join-Path $PayloadDir '.tractedit-install.json'
    if (Test-Path -LiteralPath $unexpectedManifest) {
        throw "Unexpected installer manifest inside portable payload directory: $unexpectedManifest"
    }

    $forbidden = @(Get-ChildItem -LiteralPath $internalDir -Recurse -File | Where-Object {
        $_.Name -match '^(?i)(api-ms-win-.*\.dll|ucrtbase\.dll|libcrypto-3-x64\.dll|libssl-3-x64\.dll)$'
    })
    if ($forbidden.Count -gt 0) {
        $names = ($forbidden | Select-Object -ExpandProperty Name | Sort-Object -Unique) -join ', '
        throw "Unexpected runner/system DLLs bundled: $names"
    }

    foreach ($required in @(
        'VCRUNTIME140.dll',
        'libcrypto-3.dll',
        'libssl-3.dll',
        'PyQt6\Qt6\plugins\tls\qschannelbackend.dll'
    )) {
        $requiredPath = Join-Path $internalDir $required
        if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
            throw "Missing required Windows runtime binary: $required"
        }
    }
}

function Write-Sha256Checksum {
    param([Parameter(Mandatory = $true)][string]$FilePath)
    $hash = (Get-FileHash -LiteralPath $FilePath -Algorithm SHA256).Hash.ToLowerInvariant()
    $name = Split-Path -Leaf $FilePath
    $checksumPath = "$FilePath.sha256"
    Write-Utf8NoBom -Path $checksumPath -Content "$hash  $name`n"
    return @{
        Hash = $hash
        Path = $checksumPath
    }
}

function Invoke-CheckedCommand {
    param(
        [Parameter(Mandatory = $true)][string]$Executable,
        [Parameter(Mandatory = $true)][string[]]$Arguments,
        [Parameter(Mandatory = $true)][string]$WorkingDirectory
    )
    Push-Location -LiteralPath $WorkingDirectory
    try {
        & $Executable @Arguments
        if ($LASTEXITCODE -ne 0) {
            throw "Command failed with exit code ${LASTEXITCODE}: $Executable $($Arguments -join ' ')"
        }
    } finally {
        Pop-Location
    }
}

function Resolve-BuildPython {
    param([Parameter(Mandatory = $true)][string]$WorkingDirectory)
    $poetry = Get-Command 'poetry' -ErrorAction SilentlyContinue
    if ($poetry) {
        Push-Location -LiteralPath $WorkingDirectory
        try {
            & $poetry.Source run python -c "import sys, PyInstaller, numba; assert sys.version_info[:2] == (3, 11)" 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) {
                return @{
                    PythonExe = $poetry.Source
                    Prefix    = @('run', 'python')
                }
            }
        } finally {
            Pop-Location
        }
    }
    $pyLauncher = Get-Command 'py' -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        & $pyLauncher.Source -3.11 -c "import sys, PyInstaller, numba; assert sys.version_info[:2] == (3, 11)" 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) {
            return @{
                PythonExe = $pyLauncher.Source
                Prefix    = @('-3.11')
            }
        }
    }
    $python = Get-Command 'python' -ErrorAction SilentlyContinue
    if ($python) {
        & $python.Source -c "import sys, PyInstaller, numba; assert sys.version_info[:2] == (3, 11)" 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) {
            return @{
                PythonExe = $python.Source
                Prefix    = @()
            }
        }
    }
    throw 'Could not find a Python 3.11 environment with both PyInstaller and numba installed.'
}

if ($CheckIsccOnly) {
    $iscc = Resolve-IsccExecutable -ExplicitPath $IsccPath
    Write-Host "Using Inno Setup compiler: $($iscc.Path) (version $($iscc.Version))"
    return
}

$version = Get-TractEditVersion -Path $PyprojectPath
$appId = Get-InnoAppId -Path $IssPath

if (-not $SourceDir) {
    $SourceDir = Join-Path $RepoRoot 'dist\TractEdit'
}
if (-not $OutputDir) {
    $OutputDir = $RepoRoot
}
if (-not (Test-Path -LiteralPath $OutputDir -PathType Container)) {
    New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
}
$resolvedOutputDir = (Resolve-Path -LiteralPath $OutputDir).Path
$zipPath = Join-Path $resolvedOutputDir "TractEdit-$version-windows-x64-portable.zip"

if ($FullBuild) {
    # Portable CPU target is mandatory for every public Windows build.
    $env:TRACTEDIT_AOT_TARGET_CPU = 'generic'
    $runner = Resolve-BuildPython -WorkingDirectory $RepoRoot

    Write-Host "Compiling AOT extension (TRACTEDIT_AOT_TARGET_CPU=$env:TRACTEDIT_AOT_TARGET_CPU)..."
    Invoke-CheckedCommand -Executable $runner.PythonExe `
        -Arguments ($runner.Prefix + @('tractedit_pkg\_numba_aot\build_aot.py')) `
        -WorkingDirectory $RepoRoot

    $aotFiles = @(Get-ChildItem -LiteralPath (Join-Path $RepoRoot 'tractedit_pkg\_numba_aot') -Filter 'tractedit_numba.*.pyd' -File)
    if ($aotFiles.Count -eq 0) {
        throw 'AOT compilation did not produce a Windows .pyd extension.'
    }

    Write-Host 'Building Windows payload with PyInstaller...'
    Invoke-CheckedCommand -Executable $runner.PythonExe `
        -Arguments ($runner.Prefix + @('-m', 'PyInstaller', $SpecPath, '--noconfirm')) `
        -WorkingDirectory $RepoRoot

    Assert-WindowsPayload -PayloadDir $SourceDir

    Write-Host "Creating portable ZIP: $zipPath"
    if (Test-Path -LiteralPath $zipPath) {
        Remove-Item -LiteralPath $zipPath -Force
    }
    Compress-Archive -Path $SourceDir -DestinationPath $zipPath
}

$resolvedSourceDir = (Resolve-Path -LiteralPath $SourceDir).Path
Assert-WindowsPayload -PayloadDir $resolvedSourceDir

$iscc = Resolve-IsccExecutable -ExplicitPath $IsccPath
Write-Host "Using Inno Setup compiler: $($iscc.Path) (version $($iscc.Version))"

$outputBaseName = "TractEdit-$version-windows-x64-setup"
$installerPath = Join-Path $resolvedOutputDir "$outputBaseName.exe"

$stagingDir = Join-Path ([System.IO.Path]::GetTempPath()) ("tractedit-inno-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stagingDir -Force | Out-Null

try {
    $manifestPath = Join-Path $stagingDir '.tractedit-install.json'
    $manifestObj = [ordered]@{
        schema_version = 1
        installer      = 'inno_setup'
        app_id         = $appId
        version        = $version
        arch           = 'x64'
        scope          = 'user'
    }
    $manifestJson = ($manifestObj | ConvertTo-Json -Depth 4) -replace "`r`n", "`n"
    Write-Utf8NoBom -Path $manifestPath -Content ($manifestJson + "`n")

    Write-Host "Building Inno Setup installer: $installerPath"
    & $iscc.Path `
        "/DAppVersion=$version" `
        "/DSourceDir=$resolvedSourceDir" `
        "/DInstallManifest=$manifestPath" `
        "/DOutputDir=$resolvedOutputDir" `
        "/DOutputBaseFilename=$outputBaseName" `
        $IssPath
    if ($LASTEXITCODE -ne 0) {
        throw "ISCC.exe failed with exit code $LASTEXITCODE"
    }
} finally {
    if (Test-Path -LiteralPath $stagingDir) {
        Remove-Item -LiteralPath $stagingDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

if (-not (Test-Path -LiteralPath $installerPath -PathType Leaf)) {
    throw "Expected installer was not created: $installerPath"
}

$installerChecksum = Write-Sha256Checksum -FilePath $installerPath
Write-Host "Installer SHA-256: $($installerChecksum.Hash)  $(Split-Path -Leaf $installerPath)"

if (Test-Path -LiteralPath $zipPath -PathType Leaf) {
    $zipChecksum = Write-Sha256Checksum -FilePath $zipPath
    Write-Host "Portable ZIP SHA-256: $($zipChecksum.Hash)  $(Split-Path -Leaf $zipPath)"
}
