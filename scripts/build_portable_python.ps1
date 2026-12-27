param(
    [string]$TargetDir = "",
    [ValidateSet('cu130', 'cu128', 'cu126', 'cpu')]
    [string]$Backend = 'cu130',
    [string]$PythonVersion = '3.12',
    [switch]$Rebuild,
    [string]$PyPiMirror = "",
    [string]$PythonInstallMirror = "",
    [string]$TorchFindLinks = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($TargetDir)) {
    $TargetDir = Join-Path $RepoRoot "dist\python-cache\$Backend"
}
$TargetDir = [IO.Path]::GetFullPath($TargetDir)
$RequirementsPath = Join-Path $PSScriptRoot "portable-requirements.txt"
$ManifestName = "PORTABLE_MANIFEST.json"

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

function Invoke-IsolatedPython {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$Arguments = @(),
        [Parameter(Mandatory = $true)][string]$WorkingDirectory,
        [int]$TimeoutSeconds = 600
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

    $decoy = Join-Path ([IO.Path]::GetTempPath()) ("manga-portable-decoy-" + [guid]::NewGuid().ToString('N'))
    $decoyAppData = Join-Path $decoy "AppData\Roaming"
    $decoyLocal = Join-Path $decoy "AppData\Local"
    $decoyProfile = Join-Path $decoy "UserProfile"
    $decoyCuda = Join-Path $decoy "CudaCache"
    foreach ($d in @($decoyAppData, $decoyLocal, $decoyProfile, $decoyCuda)) {
        New-Item -ItemType Directory -Path $d -Force | Out-Null
    }
    $procEnv['APPDATA'] = $decoyAppData
    $procEnv['LOCALAPPDATA'] = $decoyLocal
    $procEnv['USERPROFILE'] = $decoyProfile
    $procEnv['CUDA_CACHE_PATH'] = $decoyCuda
    $procEnv['CUDA_CACHE_DISABLE'] = '1'

    try {
        $proc = New-Object System.Diagnostics.Process
        $proc.StartInfo = $psi
        [void]$proc.Start()
        $outTask = $proc.StandardOutput.ReadToEndAsync()
        $errTask = $proc.StandardError.ReadToEndAsync()
        if (-not $proc.WaitForExit($TimeoutSeconds * 1000)) {
            try { $proc.Kill() } catch { }
            throw "隔离自检超时（>${TimeoutSeconds}s）: $FilePath $($psi.Arguments)"
        }
        $proc.WaitForExit()
        return [pscustomobject]@{
            ExitCode = $proc.ExitCode
            StdOut   = $outTask.Result
            StdErr   = $errTask.Result
        }
    } finally {
        Remove-PathForce -Path $decoy
    }
}

if (-not (Test-Path -LiteralPath $RequirementsPath -PathType Leaf)) {
    throw "缺少依赖清单: $RequirementsPath"
}
$RequirementsSha256 = (Get-FileHash -LiteralPath $RequirementsPath -Algorithm SHA256).Hash.ToLowerInvariant()

if ((Test-Path -LiteralPath $TargetDir) -and -not $Rebuild) {
    $cachedPy = Join-Path $TargetDir "python.exe"
    $cachedManifest = Join-Path $TargetDir $ManifestName
    if ((Test-Path -LiteralPath $cachedPy -PathType Leaf) -and (Test-Path -LiteralPath $cachedManifest -PathType Leaf)) {
        $manifest = Get-Content -LiteralPath $cachedManifest -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($manifest.backend -ne $Backend) {
            throw "缓存目录 $TargetDir 的 backend ($($manifest.backend)) 与请求 ($Backend) 不一致；请使用 -Rebuild 或不同 -TargetDir"
        }
        $cachedPyVer = [string]$manifest.python_version
        $cachedReqHash = [string]$manifest.requirements_sha256
        if ($cachedPyVer -eq $PythonVersion -and $cachedReqHash -eq $RequirementsSha256) {
            Write-Host "[portable-python] 命中缓存: $TargetDir (backend=$Backend, python=$PythonVersion, requirements=$RequirementsSha256)"
            $global:LASTEXITCODE = 0
            return
        }
        Write-Host "[portable-python] 缓存已过期，将自动重建（python_version: '$cachedPyVer' -> '$PythonVersion'，requirements_sha256: '$cachedReqHash' -> '$RequirementsSha256'）"
    }
}

$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv) {
    throw "未找到 uv，请先安装 uv (https://docs.astral.sh/uv/) 并确保其在 PATH 中"
}

$Stamp = Get-Date -Format yyyyMMddHHmmssfff
$DistDir = Join-Path $RepoRoot "dist"
if (-not (Test-Path -LiteralPath $DistDir)) {
    New-Item -ItemType Directory -Path $DistDir -Force | Out-Null
}
$StageRoot = Join-Path $DistDir "python-stage-$Backend-$Stamp"
$ManagedDir = Join-Path $StageRoot "managed-python"
$StagePy = Join-Path $StageRoot "python"

try {
    Write-Host "[portable-python] 安装 python-build-standalone $PythonVersion -> $ManagedDir"
    $prevMirror = $env:UV_PYTHON_INSTALL_MIRROR
    if (-not [string]::IsNullOrWhiteSpace($PythonInstallMirror)) {
        $env:UV_PYTHON_INSTALL_MIRROR = $PythonInstallMirror
    }
    try {
        Invoke-NativeRaw -FilePath $uv.Source -Arguments @('python', 'install', $PythonVersion, '--install-dir', $ManagedDir, '--no-bin', '--no-progress')
        if ($script:LastNativeExitCode -ne 0) {
            throw "uv python install $PythonVersion 失败，退出码: $($script:LastNativeExitCode)"
        }
    } finally {
        if (-not [string]::IsNullOrWhiteSpace($PythonInstallMirror)) {
            if ($null -eq $prevMirror) { Remove-Item Env:UV_PYTHON_INSTALL_MIRROR -ErrorAction SilentlyContinue }
            else { $env:UV_PYTHON_INSTALL_MIRROR = $prevMirror }
        }
    }

    $installedPy = Get-ChildItem -LiteralPath $ManagedDir -Recurse -Filter "python.exe" -File |
        Where-Object { $_.DirectoryName -notmatch '\\Scripts$' } |
        Select-Object -First 1
    if (-not $installedPy) {
        throw "未在 $ManagedDir 找到 python-build-standalone 的 python.exe"
    }
    $StandaloneRoot = $installedPy.DirectoryName
    Write-Host "[portable-python] 复制独立解释器: $StandaloneRoot -> $StagePy"

    New-Item -ItemType Directory -Path $StagePy -Force | Out-Null
    $robocopy = Join-Path $env:SystemRoot "System32\robocopy.exe"
    Invoke-NativeRaw -FilePath $robocopy -Arguments @($StandaloneRoot, $StagePy, '/E', '/MT:16', '/NFL', '/NDL', '/NJH', '/NJS', '/NP')
    if ($script:LastNativeExitCode -ge 8) {
        throw "复制独立 Python 失败（robocopy 退出码: $($script:LastNativeExitCode)）"
    }

    $StagePython = Join-Path $StagePy "python.exe"
    if (-not (Test-Path -LiteralPath $StagePython -PathType Leaf)) {
        throw "暂存目录缺少 python.exe: $StagePython"
    }
    # We own this copied standalone runtime; drop PEP 668 marker so uv can install runtime deps.
    Remove-PathForce -Path (Join-Path $StagePy "Lib\EXTERNALLY-MANAGED")

    if ([string]::IsNullOrWhiteSpace($TorchFindLinks)) {
        Write-Host "[portable-python] 安装 torch / torchvision (index: https://download.pytorch.org/whl/$Backend) ..."
        $torchArgs = @('pip', 'install', '--python', $StagePython, '--link-mode', 'copy', '--index-url', "https://download.pytorch.org/whl/$Backend", 'torch', 'torchvision')
    } else {
        Write-Host "[portable-python] 安装 torch / torchvision (find-links: $TorchFindLinks) ..."
        $torchArgs = @('pip', 'install', '--python', $StagePython, '--link-mode', 'copy', '--no-index', '--no-deps', '--find-links', $TorchFindLinks, 'torch', 'torchvision')
    }
    Invoke-NativeRaw -FilePath $uv.Source -Arguments $torchArgs
    if ($script:LastNativeExitCode -ne 0) {
        throw "安装 torch/torchvision ($Backend) 失败，退出码: $($script:LastNativeExitCode)"
    }

    Write-Host "[portable-python] 安装推理依赖清单: $RequirementsPath"
    $reqArgs = @('pip', 'install', '--python', $StagePython, '--link-mode', 'copy', '-r', $RequirementsPath)
    if (-not [string]::IsNullOrWhiteSpace($PyPiMirror)) {
        $reqArgs += @('--index-url', $PyPiMirror)
    }
    Invoke-NativeRaw -FilePath $uv.Source -Arguments $reqArgs
    if ($script:LastNativeExitCode -ne 0) {
        throw "安装 portable-requirements.txt 失败，退出码: $($script:LastNativeExitCode)"
    }

    Write-Host "[portable-python] 裁剪非运行期目录（保留 Lib\unittest）..."
    $pruneDirs = @('include', 'libs', 'tcl', 'Lib\idlelib', 'Lib\tkinter', 'Lib\turtledemo', 'Lib\test')
    foreach ($rel in $pruneDirs) {
        Remove-PathForce -Path (Join-Path $StagePy $rel)
    }
    Get-ChildItem -LiteralPath $StagePy -Recurse -Filter "*.pdb" -File -ErrorAction SilentlyContinue |
        ForEach-Object { [IO.File]::Delete($_.FullName) }
    if (-not (Test-Path -LiteralPath (Join-Path $StagePy "Lib\unittest") -PathType Container)) {
        throw "裁剪后缺少 Lib\unittest（koharu_layout.py 依赖 unittest.mock）"
    }

    Write-Host "[portable-python] 写入 $ManifestName ..."
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $freezeLines = @(& $uv.Source pip freeze --python $StagePython)
        $script:LastNativeExitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($script:LastNativeExitCode -ne 0) {
        throw "uv pip freeze 失败，退出码: $($script:LastNativeExitCode)"
    }
    $manifest = [ordered]@{
        python_version      = $PythonVersion
        backend             = $Backend
        requirements_sha256 = $RequirementsSha256
        built_at_utc        = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
        packages            = @($freezeLines)
    }
    $manifestJson = $manifest | ConvertTo-Json -Depth 4
    [IO.File]::WriteAllText((Join-Path $StagePy $ManifestName), $manifestJson, (New-Object System.Text.UTF8Encoding($false)))

    Write-Host "[portable-python] 隔离环境自检: --check-deps"
    $scriptPath = Join-Path $RepoRoot "scripts\koharu_layout.py"
    $depsRes = Invoke-IsolatedPython -FilePath $StagePython -Arguments @('-I', '-u', $scriptPath, '--check-deps') -WorkingDirectory $RepoRoot -TimeoutSeconds 120
    if ($depsRes.ExitCode -ne 0) {
        throw "隔离自检 --check-deps 失败（退出码 $($depsRes.ExitCode)）: $($depsRes.StdErr)$($depsRes.StdOut)"
    }
    Write-Host "[portable-python] 隔离环境自检: unittest scripts/test_koharu_layout_policy.py"
    $unitRes = Invoke-IsolatedPython -FilePath $StagePython -Arguments @('-m', 'unittest', '-v', 'scripts/test_koharu_layout_policy.py') -WorkingDirectory $RepoRoot -TimeoutSeconds 300
    if ($unitRes.ExitCode -ne 0) {
        throw "隔离自检 unittest 失败（退出码 $($unitRes.ExitCode)）: $($unitRes.StdErr)$($unitRes.StdOut)"
    }

    Write-Host "[portable-python] 隔离环境自检: torch CUDA 探测"
    $probe = "import torch, torchvision; print('torch=' + torch.__version__); print('torchvision=' + torchvision.__version__); print('cuda_version=' + str(torch.version.cuda)); print('cuda_available=' + str(torch.cuda.is_available()))"
    $probeRes = Invoke-IsolatedPython -FilePath $StagePython -Arguments @('-I', '-c', $probe) -WorkingDirectory $RepoRoot -TimeoutSeconds 120
    if ($probeRes.ExitCode -ne 0) {
        throw "torch 导入探测失败（退出码 $($probeRes.ExitCode)）: $($probeRes.StdErr)
$($probeRes.StdOut)"
    }
    $probeLines = @{}
    foreach ($line in ($probeRes.StdOut -split "`r?`n")) {
        if ($line -match '^([a-z_]+)=(.*)$') {
            $probeLines[$Matches[1]] = $Matches[2]
        }
    }
    Write-Host "[portable-python] torch=$($probeLines['torch']) cuda_version=$($probeLines['cuda_version']) cuda_available=$($probeLines['cuda_available'])"
    if ($Backend -like 'cu*' -and ($probeLines['cuda_version'] -eq 'None' -or [string]::IsNullOrEmpty($probeLines['cuda_version']))) {
        throw "Backend=$Backend 但安装到的 torch 不是 CUDA 版本（torch.version.cuda=$($probeLines['cuda_version'])）"
    }
    $hasNvidia = $false
    $nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($nvidiaSmi) {
        Invoke-NativeRaw -FilePath $nvidiaSmi.Source -Arguments @('-L')
        if ($script:LastNativeExitCode -eq 0) { $hasNvidia = $true }
    }
    if ($Backend -like 'cu*' -and $hasNvidia -and $probeLines['cuda_available'] -ne 'True') {
        throw "宿主机检测到 NVIDIA GPU，但 $Backend 运行时 torch.cuda.is_available() 为 False"
    }

    Write-Host "[portable-python] 自检通过，原子替换目标目录: $TargetDir"
    $parentDir = Split-Path -Parent $TargetDir
    if (-not (Test-Path -LiteralPath $parentDir)) {
        New-Item -ItemType Directory -Path $parentDir -Force | Out-Null
    }
    $backupDir = "$TargetDir.bak-$Stamp"
    if (Test-Path -LiteralPath $TargetDir) {
        Move-Item -LiteralPath $TargetDir -Destination $backupDir -ErrorAction Stop
    }
    try {
        Move-Item -LiteralPath $StagePy -Destination $TargetDir -ErrorAction Stop
    } catch {
        if ((Test-Path -LiteralPath $backupDir) -and -not (Test-Path -LiteralPath $TargetDir)) {
            Move-Item -LiteralPath $backupDir -Destination $TargetDir -ErrorAction SilentlyContinue
        }
        throw
    }
    if (Test-Path -LiteralPath $backupDir) {
        Remove-PathForce -Path $backupDir
    }
    Write-Host "[portable-python] 完成: $TargetDir"
} finally {
    if (Test-Path -LiteralPath $StageRoot) {
        Remove-PathForce -Path $StageRoot
    }
}
$global:LASTEXITCODE = 0
