---
trigger: always_on
description: Codex 与 Antigravity 并行开发、共享文件互斥和 GPU 排队
---

# 并行开发（所有代理必读）

**所有 Agent 必须遵守：仅在 `D:\manga-remake\manga-remake-py` 内写入项目文件。临时文件、测试输出和缓存放在项目内 `.local/runs/<任务唯一名>/`，禁止在外层新建目录。启动、恢复、委派任务时先读 `D:\manga-remake\manga-remake-py\.agents\rules\output-paths.md`。**

每次开工、恢复任务、切换 worktree 时重读本规则。适用于单代理和并行任务。以 `D:\manga-remake\manga-remake-py\.agents\rules\parallel-development.md` 为本机权威版本。新建 worktree 时先核对 `AGENTS.md` 和本规则，缺失时从主仓补齐。已运行的会话需重新加载规则。

## 分工与交接

- 一个任务独占一个分支和 worktree。先核对实际路径、分支、基线 SHA、未提交改动，列出写入范围。UI 负责界面与交互，算法负责计算与性能，模块化负责流水线与接口。跨界变更先约定接口、兼容性和合并顺序，公共接口指定一名写入者。
- 所有可能被多方修改的文件（含配置、依赖锁、入口、共享测试、规则及跨组文件）写前排队。不确定就加锁。资源名用 `py/` 加仓库相对路径，统一小写和正斜杠，禁止分支名、绝对路径、点段和别名。重命名锁新旧两端。独立文件可并行。
- 取得锁后重新读文件、检查 diff 和上一位提交。不同 worktree 不会自动同步，若依赖尚未合入，释放并等交接，禁止覆盖。只在修改、快速自检和交接期间持文件锁，交接记录分支、基线、提交或待提交差异位置和接口变化。释放后若再改须重排。禁止重置、清理、暂存他人改动。
- 共享分支集成由一人串行执行，使用 integrate/目标分支 资源，核对最新提交、冲突和回归。遵守各仓提交与推送授权。样本只读，输出、临时目录和可写缓存按任务隔离，锁和本地报告不得入库。

## 统一排队操作（PowerShell）

所有 worktree 共用下列目录。每个任务一次登记全部相关文件，按登记序号等待所有相交资源，互不相交可并行。禁止持票再申请、占文件锁等 GPU 或自行跳队。先载入函数，按示例替换任务和资源。目录不可用、登记或查询失败时停止相关操作。

```powershell
function Enter-MangaQueue([string]$Owner, [string[]]$Resources) {
    $ErrorActionPreference = 'Stop'
    $root = 'D:\manga-remake\manga-remake-py\.local\parallel_queue'
    [void][IO.Directory]::CreateDirectory($root)
    $guard = Join-Path $root 'gate'
    $keys = @($Resources | ForEach-Object { $_.Replace('\','/').ToLowerInvariant() })
    if (!$Owner -or !$keys.Count -or $keys -contains '') { throw 'Missing owner or resource' }
    $handle = $null
    for ($i=0; $i -lt 100 -and !$handle; $i++) {
        try { $handle = [IO.File]::Open($guard,'OpenOrCreate','ReadWrite','None') }
        catch [IO.IOException] { Start-Sleep -Milliseconds 100 }
    }
    if (!$handle) { throw 'Queue busy' }
    try {
        $tickets = @(Get-ChildItem -LiteralPath $root -Filter '*.json' | Sort-Object Name)
        $n = if ($tickets.Count) { 1 + [long]$tickets[-1].BaseName.Split('-')[0] } else { 1 }
        $path = Join-Path $root ('{0:D12}-{1}.json' -f $n,[guid]::NewGuid())
        $data = @{owner=$Owner; resources=$keys; time=[DateTime]::UtcNow.ToString('o'); id=[guid]::NewGuid().ToString()}
        [IO.File]::WriteAllText("$path.tmp", ($data | ConvertTo-Json -Compress))
        [IO.File]::Move("$path.tmp",$path)
        Write-Host $path $data.id
    } finally { $handle.Dispose() }
    foreach ($prior in $tickets) {
        try { $record = [IO.File]::ReadAllText($prior.FullName) | ConvertFrom-Json }
        catch [IO.FileNotFoundException] { continue }
        if (!$record.resources) { throw 'Invalid ticket' }
        if ($record.resources | Where-Object { $keys -contains $_ }) {
            Write-Host 'Waiting for' $record.owner
            while ([IO.File]::Exists($prior.FullName)) { Start-Sleep -Seconds 2 }
        }
    }
    return $path
}
```

- 示例（只执行当前需要的一条，Owner 含代理、分支、任务及唯一会话号）
  - 文件 `$ticket = Enter-MangaQueue 'Codex/UI/task-42' @('py/pyproject.toml','py/design.md')`
  - GPU `$ticket = Enter-MangaQueue 'Antigravity/perf/task-73' @('gpu')`
- 函数返回路径才获准执行。保存路径和 id，跨命令继续使用同一票。完成、失败或取消后在 finally 中核对路径和 JSON 的 id、owner 仍属自己，再用 `Remove-Item -LiteralPath $ticket -ErrorAction Stop` 释放。排队中断也要清理自己的票。禁止删除 gate、清空队列或按超时抢锁。异常残票先核实会话、进程和子进程均结束，经持有人或用户确认后仅清理对应票。无法确认则报告阻塞并继续无关工作。

## 性能与验收

- GPU 推理、真实模型 E2E、显存测试、UI 帧率和正式性能基准统一申请 gpu。预热前取得，等子进程退出、显存释放和记录完成再释放。检查外部负载，干扰时延期，禁止结束他人进程。长批次按独立实验分轮重排，同一轮基线与候选连续测。
- 普通 CPU 单测可并行，正式测量期间暂停重编译、批量 IO 等高负载任务（这些任务也申请 gpu）。记录版本、设备与实际后端、输入范围、模式、缓存冷热、预热与重复次数、耗时、峰值显存、正确性和退出码。CPU 回退或受干扰结果单列，不计 GPU 加速比。按原验收规则执行，不能因排队省略测试。
