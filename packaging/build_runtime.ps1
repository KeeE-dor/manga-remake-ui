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
    $TargetDir = Join-Path $RepoRoot ".local\runtime-cache\$Backend"
}
$TargetDir = [IO.Path]::GetFullPath($TargetDir)
$RequirementsPath = Join-Path $PSScriptRoot "portable-requirements.txt"
$ManifestName = "PORTABLE_MANIFEST.json"

function Remove-PathForce {
    param([Parameter(Mandatory = $true)][string]$Path)
    if ([IO.File]::Exists($Path)) {
        [IO.File]::SetAttributes($Path, [IO.FileAttributes]::Normal)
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

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed ($LASTEXITCODE): $Exe $($Arguments -join ' ')"
    }
}

if (-not (Test-Path -LiteralPath $RequirementsPath -PathType Leaf)) {
    throw "Missing requirements file: $RequirementsPath"
}
$ReqSha = (Get-FileHash -LiteralPath $RequirementsPath -Algorithm SHA256).Hash.ToLowerInvariant()

if ((Test-Path -LiteralPath $TargetDir) -and -not $Rebuild) {
    $cachedPy = Join-Path $TargetDir "python.exe"
    $cachedManifest = Join-Path $TargetDir $ManifestName
    if ((Test-Path -LiteralPath $cachedPy -PathType Leaf) -and (Test-Path -LiteralPath $cachedManifest -PathType Leaf)) {
        $manifest = Get-Content -LiteralPath $cachedManifest -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($manifest.backend -eq $Backend -and [string]$manifest.python_version -eq $PythonVersion -and [string]$manifest.requirements_sha256 -eq $ReqSha) {
            Write-Host "[runtime] Cache hit: $TargetDir (backend=$Backend, python=$PythonVersion)"
            exit 0
        }
    }
}

$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv) {
    throw "uv is required to build a standalone Python runtime (https://docs.astral.sh/uv/)"
}

$Stamp = Get-Date -Format yyyyMMddHHmmssfff
$StageRoot = Join-Path $RepoRoot ".local\runtime-stage-$Backend-$Stamp"
$ManagedDir = Join-Path $StageRoot "managed"
$StagePy = Join-Path $StageRoot "python"

try {
    if (-not [string]::IsNullOrWhiteSpace($PythonInstallMirror)) {
        $env:UV_PYTHON_INSTALL_MIRROR = $PythonInstallMirror
    }
    Invoke-Checked -Exe $uv.Source -Arguments @('python', 'install', $PythonVersion, '--install-dir', $ManagedDir, '--no-bin', '--no-progress')
    $installedPy = Get-ChildItem -LiteralPath $ManagedDir -Recurse -Filter "python.exe" -File |
        Where-Object { $_.DirectoryName -notmatch '\\Scripts$' } | Select-Object -First 1
    if (-not $installedPy) { throw "python.exe not found under $ManagedDir" }

    New-Item -ItemType Directory -Path $StagePy -Force | Out-Null
    $robocopy = Join-Path $env:SystemRoot "System32\robocopy.exe"
    & $robocopy $installedPy.DirectoryName $StagePy /E /MT:16 /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy failed ($LASTEXITCODE)" }
    $StagePython = Join-Path $StagePy "python.exe"
    Remove-PathForce -Path (Join-Path $StagePy "Lib\EXTERNALLY-MANAGED")

    if ([string]::IsNullOrWhiteSpace($TorchFindLinks)) {
        Invoke-Checked -Exe $uv.Source -Arguments @('pip', 'install', '--python', $StagePython, '--link-mode', 'copy', '--index-url', "https://download.pytorch.org/whl/$Backend", 'torch==2.13.0', 'torchvision==0.28.0')
    } else {
        Invoke-Checked -Exe $uv.Source -Arguments @('pip', 'install', '--python', $StagePython, '--link-mode', 'copy', '--no-index', '--no-deps', '--find-links', $TorchFindLinks, 'torch==2.13.0', 'torchvision==0.28.0')
    }

    $ortPkg = if ($Backend -like 'cu*') { 'onnxruntime-gpu==1.28.0' } else { 'onnxruntime==1.28.0' }
    $reqArgs = @('pip', 'install', '--python', $StagePython, '--link-mode', 'copy', '-r', $RequirementsPath, $ortPkg)
    if (-not [string]::IsNullOrWhiteSpace($PyPiMirror)) { $reqArgs += @('--index-url', $PyPiMirror) }
    Invoke-Checked -Exe $uv.Source -Arguments $reqArgs

    foreach ($rel in @('include', 'libs', 'tcl', 'Lib\idlelib', 'Lib\tkinter', 'Lib\turtledemo', 'Lib\test')) {
        Remove-PathForce -Path (Join-Path $StagePy $rel)
    }
    Get-ChildItem -LiteralPath $StagePy -Recurse -Filter "*.pdb" -File -ErrorAction SilentlyContinue |
        ForEach-Object { [IO.File]::Delete($_.FullName) }
    if (-not (Test-Path -LiteralPath (Join-Path $StagePy "Lib\unittest") -PathType Container)) {
        throw "Pruned runtime is missing required Lib\unittest"
    }

    $probeCode = "import importlib.metadata as m, torch, onnxruntime, cv2, PIL, scipy, PyQt6.QtWidgets; cvs=[d.metadata['Name'] for d in m.distributions() if (d.metadata['Name'] or '').lower().startswith('opencv')]; assert len(cvs)==1 and cv2.__version__.startswith('4.'), cvs"
    Invoke-Checked -Exe $StagePython -Arguments @('-I', '-B', '-X', 'utf8', '-c', $probeCode)

    $freeze = @(& $uv.Source pip freeze --python $StagePython)
    if ($LASTEXITCODE -ne 0) { throw "uv pip freeze failed" }
    $manifest = [ordered]@{
        python_version      = $PythonVersion
        backend             = $Backend
        requirements_sha256 = $ReqSha
        built_at_utc        = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
        packages            = $freeze
    }
    [IO.File]::WriteAllText((Join-Path $StagePy $ManifestName), ($manifest | ConvertTo-Json -Depth 4), [Text.UTF8Encoding]::new($false))

    $parent = Split-Path -Parent $TargetDir
    if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    $backup = "$TargetDir.bak-$Stamp"
    if (Test-Path -LiteralPath $TargetDir) { Move-Item -LiteralPath $TargetDir -Destination $backup -ErrorAction Stop }
    try {
        Move-Item -LiteralPath $StagePy -Destination $TargetDir -ErrorAction Stop
    } catch {
        if ((Test-Path -LiteralPath $backup) -and -not (Test-Path -LiteralPath $TargetDir)) {
            Move-Item -LiteralPath $backup -Destination $TargetDir -ErrorAction SilentlyContinue
        }
        throw
    }
    if (Test-Path -LiteralPath $backup) { Remove-PathForce -Path $backup }
    Write-Host "[runtime] Standalone Python ready: $TargetDir"
} finally {
    if (Test-Path -LiteralPath $StageRoot) { Remove-PathForce -Path $StageRoot }
}
