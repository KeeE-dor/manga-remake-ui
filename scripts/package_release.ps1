param(
    [switch]$SkipBuild,
    [switch]$SkipModels,
    [switch]$SkipPython,
    [ValidateSet('cu130', 'cu128', 'cu126', 'cpu')]
    [string]$PythonBackend = 'cu130',
    [switch]$RebuildPython,
    [ValidateSet('none', '7z', 'zip')]
    [string]$Archive = 'none'
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Release = Join-Path $RepoRoot "dist\manga-remake-ui"
$Stamp = Get-Date -Format yyyyMMddHHmmssfff
$DistRoot = Join-Path $RepoRoot "dist\candidate-$Stamp"

function Remove-PathForce {
    param([Parameter(Mandatory = $true)][string]$Path)
    if ([IO.File]::Exists($Path)) {
        $attr = [IO.File]::GetAttributes($Path)
        if ($attr -band [IO.FileAttributes]::ReadOnly) {
            [IO.File]::SetAttributes($Path, $attr -bxor [IO.FileAttributes]::ReadOnly)
        }
        [IO.File]::Delete($Path)
        return
    }
    if (-not [IO.Directory]::Exists($Path)) { return }
    $di = New-Object IO.DirectoryInfo($Path)
    if ($di.Attributes -band [IO.FileAttributes]::ReparsePoint) {
        [IO.Directory]::Delete($Path, $false)
        return
    }
    foreach ($sub in [IO.Directory]::GetDirectories($Path)) { Remove-PathForce -Path $sub }
    foreach ($file in [IO.Directory]::GetFiles($Path)) { Remove-PathForce -Path $file }
    [IO.Directory]::Delete($Path, $false)
}

function Invoke-NativeRaw {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$Arguments = @()
    )
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $FilePath @Arguments
        $script:LastNativeExitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Format-WindowsArg {
    param([AllowEmptyString()][string]$Arg)
    if ($Arg.Length -eq 0) { return '""' }
    if ($Arg -notmatch '[\s"]') { return $Arg }
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append('"')
    $backslashes = 0
    foreach ($ch in $Arg.ToCharArray()) {
        if ($ch -eq '\') {
            $backslashes++
        } elseif ($ch -eq '"') {
            if ($backslashes -gt 0) { [void]$sb.Append('\', $backslashes * 2) }
            [void]$sb.Append('\"')
            $backslashes = 0
        } else {
            if ($backslashes -gt 0) { [void]$sb.Append('\', $backslashes) }
            [void]$sb.Append($ch)
            $backslashes = 0
        }
    }
    if ($backslashes -gt 0) { [void]$sb.Append('\', $backslashes * 2) }
    [void]$sb.Append('"')
    return $sb.ToString()
}

function Invoke-SandboxedProcess {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$Arguments = @(),
        [Parameter(Mandatory = $true)][string]$WorkingDirectory,
        [Parameter(Mandatory = $true)][string]$DecoyRoot,
        [int]$TimeoutSeconds = 180
    )
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $FilePath
    $quoted = @()
    foreach ($arg in $Arguments) {
        $quoted += (Format-WindowsArg -Arg $arg)
    }
    $psi.Arguments = ($quoted -join ' ')
    $psi.WorkingDirectory = $WorkingDirectory
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true

    $decoyAppData = Join-Path $DecoyRoot "AppData\Roaming"
    $decoyLocal = Join-Path $DecoyRoot "AppData\Local"
    $decoyProfile = Join-Path $DecoyRoot "UserProfile"
    $procEnv = $psi.EnvironmentVariables
    foreach ($key in @($procEnv.Keys)) {
        if ($key -like 'PYTHON*' -or $key -like 'CONDA_*' -or $key -eq 'VIRTUAL_ENV' -or $key -eq 'MANGA_LAYOUT_PYTHON') {
            $procEnv.Remove($key)
        }
    }
    $systemRoot = $env:SystemRoot
    if ([string]::IsNullOrWhiteSpace($systemRoot)) { $systemRoot = "C:\Windows" }
    $procEnv['PATH'] = "$systemRoot\System32;$systemRoot"
    $procEnv['PYTHONNOUSERSITE'] = '1'
    $procEnv['APPDATA'] = $decoyAppData
    $procEnv['LOCALAPPDATA'] = $decoyLocal
    $procEnv['USERPROFILE'] = $decoyProfile
    # NVIDIA driver compute cache is outside app control; redirect it out of decoy dirs.
    $procEnv['CUDA_CACHE_PATH'] = Join-Path $DecoyRoot "CudaCache"
    $procEnv['CUDA_CACHE_DISABLE'] = '1'

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    [void]$proc.Start()
    $outTask = $proc.StandardOutput.ReadToEndAsync()
    $errTask = $proc.StandardError.ReadToEndAsync()
    if (-not $proc.WaitForExit($TimeoutSeconds * 1000)) {
        try { $proc.Kill() } catch { }
        throw "沙箱验收超时（>${TimeoutSeconds}s）: $FilePath $($psi.Arguments)"
    }
    $proc.WaitForExit()
    return [pscustomobject]@{
        ExitCode = $proc.ExitCode
        StdOut   = $outTask.Result
        StdErr   = $errTask.Result
    }
}

function Assert-NoFilesInDir {
    param(
        [Parameter(Mandatory = $true)][string]$Dir,
        [Parameter(Mandatory = $true)][string]$Label,
        [string[]]$AllowedRelativePrefixes = @()
    )
    if (-not (Test-Path -LiteralPath $Dir)) { return }
    $baseDir = [IO.Path]::GetFullPath($Dir).TrimEnd('\', '/')
    $files = @(Get-ChildItem -LiteralPath $Dir -Recurse -Force -File -ErrorAction SilentlyContinue)
    foreach ($f in $files) {
        $rel = $f.FullName.Substring($baseDir.Length).TrimStart('\', '/')
        $allowed = $false
        foreach ($prefix in $AllowedRelativePrefixes) {
            if ($rel.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
                $allowed = $true
                break
            }
        }
        if (-not $allowed) {
            throw "$Label 目录出现非预期写入（应为空）：$($f.FullName)"
        }
    }
}

function Find-MsvcCrtDirectory {
    $roots = New-Object System.Collections.Generic.List[string]
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path -LiteralPath $vswhere) {
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            $vsInstalls = @(& $vswhere -all -products * -property installationPath 2>$null)
        } finally {
            $ErrorActionPreference = $prevEap
        }
        foreach ($p in $vsInstalls) {
            if (-not [string]::IsNullOrWhiteSpace($p)) { $roots.Add($p.Trim()) }
        }
    }
    foreach ($base in @("${env:ProgramFiles}\Microsoft Visual Studio", "${env:ProgramFiles(x86)}\Microsoft Visual Studio")) {
        if (-not (Test-Path -LiteralPath $base)) { continue }
        foreach ($vs in Get-ChildItem -LiteralPath $base -Directory -ErrorAction SilentlyContinue) {
            foreach ($ed in Get-ChildItem -LiteralPath $vs.FullName -Directory -ErrorAction SilentlyContinue) {
                $roots.Add($ed.FullName)
            }
        }
    }
    $found = @()
    foreach ($root in ($roots | Select-Object -Unique)) {
        $redistRoot = Join-Path $root "VC\Redist\MSVC"
        if (-not (Test-Path -LiteralPath $redistRoot)) { continue }
        foreach ($ver in Get-ChildItem -LiteralPath $redistRoot -Directory -ErrorAction SilentlyContinue) {
            $x64 = Join-Path $ver.FullName "x64"
            if (-not (Test-Path -LiteralPath $x64)) { continue }
            foreach ($crt in Get-ChildItem -LiteralPath $x64 -Directory -Filter "Microsoft.VC14*.CRT" -ErrorAction SilentlyContinue) {
                if (Test-Path -LiteralPath (Join-Path $crt.FullName "vcruntime140.dll")) {
                    $version = $null
                    try { $version = [version]$ver.Name } catch { $version = [version]"0.0" }
                    $found += [pscustomobject]@{ Path = $crt.FullName; Version = $version }
                }
            }
        }
    }
    if ($found.Count -eq 0) { return $null }
    return (($found | Sort-Object -Property Version -Descending | Select-Object -First 1).Path)
}

Write-Host "[package] 工作区根目录: $RepoRoot"
Write-Host "[package] 目标发布目录: $DistRoot"

if (-not $SkipBuild) {
    Write-Host "[package] 执行 cargo build --release --locked ..."
    Push-Location -LiteralPath $RepoRoot
    try {
        Invoke-NativeRaw -FilePath "cargo" -Arguments @('build', '--release', '--locked')
        if ($script:LastNativeExitCode -ne 0) {
            throw "cargo build --release --locked 失败，退出码: $($script:LastNativeExitCode)"
        }
    } finally {
        Pop-Location
    }
} else {
    Write-Host "[package] 已指定 -SkipBuild，跳过 release 构建。"
}

# 严格白名单：仅收集发布所需的主程序、已验证模型、启动脚本与文档。
# 明确排除 target\ 其余文件、Python 环境、temp_*、.snapshots\、.mcp-trash\ 与任何用户漫画数据。
$BaseItems = @(
    @{ Source = "target\release\manga-remake-ui.exe"; Dest = "manga-remake-ui.exe" },
    @{ Source = "target\release\DirectML.dll"; Dest = "DirectML.dll" },
    @{ Source = "scripts\koharu_layout.py"; Dest = "scripts\koharu_layout.py" },
    @{ Source = "scripts\models_manifest.json"; Dest = "scripts\models_manifest.json" },
    @{ Source = "start-rust.bat"; Dest = "start-rust.bat" },
    @{ Source = "LICENSE"; Dest = "LICENSE" },
    @{ Source = "THIRD_PARTY_NOTICES.md"; Dest = "THIRD_PARTY_NOTICES.md" },
    @{ Source = "docs\RELEASE_NOTES.md"; Dest = "docs\RELEASE_NOTES.md" },
    @{ Source = "docs\config.example.v2.json"; Dest = "docs\config.example.v2.json" }
)

$ModelItems = @(
    @{ Source = "models\dinov2_vits14.onnx"; Dest = "models\dinov2_vits14.onnx" },
    @{ Source = "models\koharu.safetensors"; Dest = "models\koharu.safetensors" },
    @{ Source = "models\roma.pt"; Dest = "models\roma.pt" },
    @{ Source = "models\matcher_resnet50.onnx"; Dest = "models\matcher_resnet50.onnx" },
    @{ Source = "models\ctd.onnx"; Dest = "models\ctd.onnx" },
    @{ Source = "models\xfeat_backbone.onnx"; Dest = "models\xfeat_backbone.onnx" },
    @{ Source = "models\xfeat_backbone.onnx.data"; Dest = "models\xfeat_backbone.onnx.data" }
)

$ItemsToCopy = @($BaseItems)
if (-not $SkipModels) {
    $ItemsToCopy += $ModelItems
} else {
    Write-Host "[package] 已指定 -SkipModels，跳过 7 个正式模型文件。"
}

# Only the offline model code and its notices, never the Python environment.
$Vision = Join-Path $RepoRoot "scripts\vision"
foreach ($file in Get-ChildItem -LiteralPath $Vision -Recurse -File) {
    if ($file.Extension -eq '.py' -or $file.Name -in @('LICENSE', 'LICENSE.md', 'NOTICE', 'config.json', 'VERSIONS.txt')) {
        $rel = $file.FullName.Substring($RepoRoot.Length + 1)
        $ItemsToCopy += @{ Source = $rel; Dest = $rel }
    }
}

$Layout = Join-Path $RepoRoot "scripts\layout"
foreach ($file in Get-ChildItem -LiteralPath $Layout -Recurse -File) {
    if ($file.FullName -notmatch '\\__pycache__\\' -and $file.Extension -eq '.py') {
        $rel = $file.FullName.Substring($RepoRoot.Length + 1)
        $ItemsToCopy += @{ Source = $rel; Dest = $rel }
    }
}

foreach ($item in $ItemsToCopy) {
    $srcPath = Join-Path $RepoRoot $item.Source
    if (-not (Test-Path -LiteralPath $srcPath -PathType Leaf)) {
        throw "缺少必需发布文件: $srcPath"
    }
}

# MSVC App-Local CRT runtime DLLs so target machines need no VC++ Redistributable.
$CrtDir = Find-MsvcCrtDirectory
if (-not $CrtDir) {
    throw "未找到 MSVC App-Local CRT 目录（Microsoft.VC14*.CRT），请安装 Visual Studio C++ 生成工具"
}
$CrtDlls = @('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll', 'msvcp140_1.dll', 'concrt140.dll')
foreach ($dll in $CrtDlls) {
    if (-not (Test-Path -LiteralPath (Join-Path $CrtDir $dll) -PathType Leaf)) {
        throw "MSVC CRT 目录缺少 $dll : $CrtDir"
    }
}
Write-Host "[package] 使用 MSVC CRT 目录: $CrtDir"

# Reject LF-only Windows launchers before replacing a working release.
$launcher = [IO.File]::ReadAllText((Join-Path $RepoRoot "start-rust.bat"))
if ($launcher -match "(?<!\r)\n") {
    throw "start-rust.bat requires CRLF line endings"
}

$PyCache = Join-Path $RepoRoot "dist\python-cache\$PythonBackend"
if (-not $SkipPython) {
    $portableScript = Join-Path $PSScriptRoot "build_portable_python.ps1"
    if (-not (Test-Path -LiteralPath $portableScript -PathType Leaf)) {
        throw "缺少便携 Python 构建脚本: $portableScript"
    }
    $pyArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $portableScript, '-Backend', $PythonBackend, '-TargetDir', $PyCache)
    if ($RebuildPython) { $pyArgs += '-Rebuild' }
    Write-Host "[package] 构建/复用内置便携 Python (backend=$PythonBackend)..."
    Invoke-NativeRaw -FilePath "powershell.exe" -Arguments $pyArgs
    if ($script:LastNativeExitCode -ne 0) {
        throw "构建内置便携 Python 失败，退出码: $($script:LastNativeExitCode)"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $PyCache "python.exe") -PathType Leaf)) {
        throw "内置便携 Python 缓存缺少 python.exe: $PyCache"
    }
} else {
    Write-Host "[package] 已指定 -SkipPython，跳过内置便携 Python 打包。"
}

New-Item -ItemType Directory -Path $DistRoot -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $DistRoot "config") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $DistRoot "logs") -Force | Out-Null

$HashLines = New-Object System.Collections.Generic.List[string]

foreach ($item in $ItemsToCopy) {
    $srcPath = Join-Path $RepoRoot $item.Source
    $dstPath = Join-Path $DistRoot $item.Dest
    $dstDir = Split-Path -Parent $dstPath
    if (-not (Test-Path -LiteralPath $dstDir)) {
        New-Item -ItemType Directory -Path $dstDir -Force | Out-Null
    }
    Copy-Item -LiteralPath $srcPath -Destination $dstPath -Force
    $hash = (Get-FileHash -LiteralPath $dstPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $relPath = $item.Dest -replace "\\", "/"
    $HashLines.Add("$hash  $relPath")
    Write-Host "[package] 已复制: $relPath ($hash)"
}

foreach ($dll in $CrtDlls) {
    $dstPath = Join-Path $DistRoot $dll
    Copy-Item -LiteralPath (Join-Path $CrtDir $dll) -Destination $dstPath -Force
    $hash = (Get-FileHash -LiteralPath $dstPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $HashLines.Add("$hash  $dll")
    Write-Host "[package] 已复制: $dll ($hash)"
}

if (-not $SkipPython) {
    Write-Host "[package] 复制内置便携 Python -> dist\...\python ..."
    $destPython = Join-Path $DistRoot "python"
    $robocopy = Join-Path $env:SystemRoot "System32\robocopy.exe"
    Invoke-NativeRaw -FilePath $robocopy -Arguments @($PyCache, $destPython, '/E', '/MT:16', '/NFL', '/NDL', '/NJH', '/NJS', '/NP')
    if ($script:LastNativeExitCode -ge 8) {
        throw "复制内置便携 Python 失败（robocopy 退出码: $($script:LastNativeExitCode)）"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $destPython "python.exe") -PathType Leaf)) {
        throw "发布目录缺少 python\python.exe"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $destPython "PORTABLE_MANIFEST.json") -PathType Leaf)) {
        throw "发布目录缺少 python\PORTABLE_MANIFEST.json"
    }
    $HashLines.Add("# python/ 详见 python/PORTABLE_MANIFEST.json 清单")
}

$SumsPath = Join-Path $DistRoot "SHA256SUMS.txt"
[System.IO.File]::WriteAllLines($SumsPath, $HashLines, [System.Text.UTF8Encoding]::new($false))

# Validate only the staged files. A failure leaves the active release untouched.
# Strip host Python/Conda env and redirect APPDATA/LOCALAPPDATA/USERPROFILE to empty decoys.
$SandboxRoot = Join-Path ([IO.Path]::GetTempPath()) "manga-package-sandbox-$Stamp"
$decoyAppData = Join-Path $SandboxRoot "AppData\Roaming"
$decoyLocal = Join-Path $SandboxRoot "AppData\Local"
$decoyProfile = Join-Path $SandboxRoot "UserProfile"
$decoyCuda = Join-Path $SandboxRoot "CudaCache"
foreach ($d in @($decoyAppData, $decoyLocal, $decoyProfile, $decoyCuda)) {
    New-Item -ItemType Directory -Path $d -Force | Out-Null
}
try {
    if (-not $SkipModels) {
        Write-Host "[package] 沙箱验收: manga-remake-ui.exe --check-models --directml"
        $uiRes = Invoke-SandboxedProcess -FilePath (Join-Path $DistRoot "manga-remake-ui.exe") `
            -Arguments @('--check-models', '--directml') `
            -WorkingDirectory $DistRoot -DecoyRoot $SandboxRoot -TimeoutSeconds 180
        if ($uiRes.StdOut) { Write-Host $uiRes.StdOut.TrimEnd() }
        if ($uiRes.StdErr) { Write-Host $uiRes.StdErr.TrimEnd() }
        if ($uiRes.ExitCode -ne 0) {
            throw "Packaged model smoke test failed: $($uiRes.ExitCode)"
        }
    } else {
        Write-Host "[package] 沙箱验收: manga-remake-ui.exe --version"
        $uiRes = Invoke-SandboxedProcess -FilePath (Join-Path $DistRoot "manga-remake-ui.exe") `
            -Arguments @('--version') `
            -WorkingDirectory $DistRoot -DecoyRoot $SandboxRoot -TimeoutSeconds 60
        if ($uiRes.StdOut) { Write-Host $uiRes.StdOut.TrimEnd() }
        if ($uiRes.StdErr) { Write-Host $uiRes.StdErr.TrimEnd() }
        if ($uiRes.ExitCode -ne 0) {
            throw "Packaged executable --version smoke test failed: $($uiRes.ExitCode)"
        }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $DistRoot "logs\app.log") -PathType Leaf)) {
        throw "沙箱验收未在便携根目录生成 logs\app.log"
    }
    if (-not $SkipPython) {
        Write-Host "[package] 沙箱验收: python\python.exe scripts\koharu_layout.py --check-deps"
        $pyRes = Invoke-SandboxedProcess -FilePath (Join-Path $DistRoot "python\python.exe") `
            -Arguments @('-I', '-u', (Join-Path $DistRoot "scripts\koharu_layout.py"), '--check-deps') `
            -WorkingDirectory $DistRoot -DecoyRoot $SandboxRoot -TimeoutSeconds 120
        if ($pyRes.StdOut) { Write-Host $pyRes.StdOut.TrimEnd() }
        if ($pyRes.StdErr) { Write-Host $pyRes.StdErr.TrimEnd() }
        if ($pyRes.ExitCode -ne 0) {
            throw "Packaged Python dependency check failed: $($pyRes.ExitCode)"
        }
        $importCode = 'import sys; sys.path.insert(0, sys.argv[1]); import koharu_layout; assert koharu_layout.MASK_COVERAGE_TEXT_ONLY == 0'
        $impRes = Invoke-SandboxedProcess -FilePath (Join-Path $DistRoot "python\python.exe") `
            -Arguments @('-I', '-c', $importCode, (Join-Path $DistRoot "scripts")) `
            -WorkingDirectory $DistRoot -DecoyRoot $SandboxRoot -TimeoutSeconds 60
        if ($impRes.StdOut) { Write-Host $impRes.StdOut.TrimEnd() }
        if ($impRes.StdErr) { Write-Host $impRes.StdErr.TrimEnd() }
        if ($impRes.ExitCode -ne 0) {
            throw "Packaged Python layout import check failed: $($impRes.ExitCode)"
        }
    }
    Assert-NoFilesInDir -Dir $decoyAppData -Label "APPDATA"
    Assert-NoFilesInDir -Dir $decoyLocal -Label "LOCALAPPDATA"
    # Direct3D 12 / GPU drivers write OS shader caches under %USERPROFILE%\AppData\Local; allow only those OS paths.
    Assert-NoFilesInDir -Dir $decoyProfile -Label "USERPROFILE" -AllowedRelativePrefixes @(
        'appdata\local\D3DSCache\',
        'appdata\local\NVIDIA\',
        'appdata\local\AMD\DxCache\',
        'appdata\local\Intel\ShaderCache\'
    )
    Write-Host "[package] 沙箱验收通过：零应用数据写入（APPDATA / LOCALAPPDATA 为空，USERPROFILE 仅允许系统 GPU 着色器缓存）。"
    $distLogsDir = Join-Path $DistRoot "logs"
    if (Test-Path -LiteralPath $distLogsDir) {
        Get-ChildItem -LiteralPath $distLogsDir -Force -ErrorAction SilentlyContinue |
            ForEach-Object { Remove-PathForce -Path $_.FullName }
    }
} finally {
    Remove-PathForce -Path $SandboxRoot
}

$Backup = Join-Path $RepoRoot "dist\manga-remake-ui-backup-$Stamp"
if (Test-Path -LiteralPath $Release) {
    $existing = Get-Item -LiteralPath $Release
    if ($existing.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Refusing to move linked release directory" }
    if ($existing.FullName -ne [IO.Path]::GetFullPath((Join-Path $RepoRoot 'dist/manga-remake-ui'))) { throw "Unexpected release path" }
    Move-Item -LiteralPath $Release -Destination $Backup -ErrorAction Stop
}
try {
    Move-Item -LiteralPath $DistRoot -Destination $Release -ErrorAction Stop
} catch {
    if ((Test-Path -LiteralPath $Backup) -and -not (Test-Path -LiteralPath $Release)) {
        Move-Item -LiteralPath $Backup -Destination $Release
    }
    throw
}
if (Test-Path -LiteralPath $Backup) {
    Remove-PathForce -Path $Backup
}

if ($Archive -ne 'none') {
    $archivePath = Join-Path $RepoRoot "dist\manga-remake-ui-$PythonBackend-$Stamp.$Archive"
    Write-Host "[package] 生成压缩包: $archivePath"
    if ($Archive -eq '7z') {
        $sevenZip = Get-Command 7z -ErrorAction SilentlyContinue
        if (-not $sevenZip) {
            $fallback7z = "C:\Program Files\7-Zip\7z.exe"
            if (Test-Path -LiteralPath $fallback7z) {
                $sevenZipExe = $fallback7z
            } else {
                throw "未找到 7z.exe，无法生成 -Archive 7z"
            }
        } else {
            $sevenZipExe = $sevenZip.Source
        }
        Invoke-NativeRaw -FilePath $sevenZipExe -Arguments @('a', '-t7z', $archivePath, $Release)
        if ($script:LastNativeExitCode -ne 0) { throw "7z 压缩失败，退出码: $($script:LastNativeExitCode)" }
    } else {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [System.IO.Compression.ZipFile]::CreateFromDirectory(
            $Release, $archivePath,
            [System.IO.Compression.CompressionLevel]::Optimal, $true)
    }
    Write-Host "[package] 压缩包已生成: $archivePath"
}

$SumsPath = Join-Path $Release "SHA256SUMS.txt"
Write-Host "[package] $Release"
if (-not $SkipModels) {
    $PackagedModels = @($ModelItems | ForEach-Object { $_.Dest -replace "\\", "/" })
    Write-Host "[package] 已打包模型文件 ($($PackagedModels.Count)): $($PackagedModels -join ', ')"
} else {
    Write-Host "[package] 已跳过模型文件（轻量骨架包）。"
}
if (-not $SkipPython) {
    Write-Host "[package] 已打包内置便携 Python ($PythonBackend)。"
} else {
    Write-Host "[package] 已跳过内置便携 Python。"
}
Write-Host "[package] 已生成校验清单: $SumsPath"
Write-Host "[package] 发布打包完成（共 $($ItemsToCopy.Count) 个文件 + $($CrtDlls.Count) 个 CRT DLL + SHA256SUMS.txt）。"
$global:LASTEXITCODE = 0
