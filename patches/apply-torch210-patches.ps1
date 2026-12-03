<#
.SYNOPSIS
  把 PyTorch 2.10.0（gfx906 / Windows / HIP SDK 5.7）的源码侧改动打回一棵新树。

.DESCRIPTION
  分两段，按"是不是源头文件"划分：
    series\*.patch  —— 打在 cuda\ 这种真正的源文件上，由 LaoBro/pytorch 的
                       hip57-win/2.10 分支用 git format-patch 导出（幂等）。
                       基线见 baseline.txt；改了分支就重跑 sync-from-fork.ps1。
    overrides\      —— hipify 生成树（hip\）里的文件，整文件覆盖（幂等，带 sha256 清单）。
                       这些路径在 ROCm/pytorch 里根本不存在，只能覆盖，不放进 git。
                       2026-12-04 起这份清单已清空并删除目录：能进兼容层的进层
                       （HIPBlas 靠 umbrella.h 预包含 hip_complex.h，HIPMallocAsync
                       靠 c10_hip 接入层），必须改源码的进 series，.hip 一律由 hipify
                       从 cuda\ 现生成。脚本保留这段是为了将来真需要时能立刻用。

  前置条件：源码树与 -Series 目录下 baseline.txt 记录的 commit 一致。

.EXAMPLE
  .\apply-torch210-patches.ps1
.EXAMPLE
  .\apply-torch210-patches.ps1 -Verify
.EXAMPLE
  .\apply-torch210-patches.ps1 -TorchRoot D:\somewhere\torch210
#>
[CmdletBinding()]
param(
    [string]$TorchRoot = 'D:\TheRock-probe\torch210',
    [string]$Series = 'series',
    [switch]$Verify
)

$ErrorActionPreference = 'Stop'
$here  = $PSScriptRoot
$series = Join-Path $here $Series
$ovr   = Join-Path $here 'overrides'

if (-not (Test-Path -LiteralPath $TorchRoot)) { throw "源码树不存在: $TorchRoot" }
$patches = @(Get-ChildItem -LiteralPath $series -Filter *.patch -ErrorAction SilentlyContinue | Sort-Object Name)
if ($patches.Count -eq 0) { throw "series 里没有补丁: $series" }

function Fail($msg) { Write-Host "[FAIL] $msg" -ForegroundColor Red; exit 1 }

# 调 git 并只取退出码：git 把诊断写进 stderr，PS 5.1 会把它变成 ErrorRecord，
# 在 EAP=Stop 下直接抛异常，所以这里临时降级并把输出吞掉。
function Invoke-Git {
    param([string[]]$GitArgs)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $null = & git @GitArgs 2>&1
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    return $code
}

$head = (& git -C $TorchRoot rev-parse --short HEAD 2>$null)
# 基线从 $series\baseline.txt 里读（第一处 40 位/7 位 hex），不同 series 有各自的基线
$expect = ''
$bline = Join-Path $series 'baseline.txt'
if (Test-Path -LiteralPath $bline) {
    $m = [regex]::Match([IO.File]::ReadAllText($bline), '(?im)^\s*commit:\s*([0-9a-f]{7,40})')
    if ($m.Success) { $expect = $m.Groups[1].Value.Substring(0, 7) }
}
if (-not $expect) { $expect = '7abad84' }
Write-Host ("源码树 HEAD: {0}（基线 {1}）" -f $head, $expect)
if ($head -ne $expect) {
    Write-Host "[warn] HEAD 与基线不一致，补丁可能打不上（见 $Series\baseline.txt）" -ForegroundColor Yellow
}

# ---------- 1. 源码补丁（series） ----------
# 判据：能正向 apply = 没打过；能反向 apply = 已打过。两者都不成立说明树被改乱了，
# 此时不能"跳过继续"，否则会把半套补丁当成全套，跟当初静默覆盖 .hip 是同一种失败。
$applied = 0
foreach ($p in $patches) {
    $canApply       = (Invoke-Git @('-C', $TorchRoot, 'apply', '--check', $p.FullName)) -eq 0
    $alreadyApplied = (Invoke-Git @('-C', $TorchRoot, 'apply', '--check', '-R', $p.FullName)) -eq 0

    if ($canApply) {
        if ($Verify) {
            Write-Host ("[verify] {0} 可以打（尚未应用）" -f $p.Name) -ForegroundColor Yellow
        } else {
            if ((Invoke-Git @('-C', $TorchRoot, 'apply', $p.FullName)) -ne 0) { Fail ("{0} 应用失败" -f $p.Name) }
            Write-Host ("[ok] {0} 已应用" -f $p.Name) -ForegroundColor Green
            $applied++
        }
    } elseif ($alreadyApplied) {
        Write-Host ("[ok] {0} 已是应用状态，跳过" -f $p.Name) -ForegroundColor Green
    } else {
        Fail ("{0} 既打不上、也不符合当前内容：这棵树不是「基线 + 本补丁集」，请手工核对" -f $p.Name)
    }
}

# ---------- 2. hipify 生成树里的手改文件（当前为空） ----------
$manifestPath = Join-Path $ovr 'MANIFEST.sha256'
if (-not (Test-Path -LiteralPath $manifestPath)) {
    Write-Host "`n[ok] 没有 overrides：源码侧改动全在 series 里，.hip 由 hipify 现生成" -ForegroundColor Green
    Write-Host "下一步：跑 hipify（或直接用树里已生成的 .hip），然后按 baseline.txt 里的 configure 脚本配置构建" -ForegroundColor Cyan
    exit 0
}

$same = 0; $differ = 0; $missing = 0
$differList = @()
$staleList  = @()

# 往某个目录里写文件会把该目录的 mtime 顶到当前时间，而 CMake 把
# 「生成目录」本身也当成编译单元的隐式输入（ninja explain 会显示
# "obj older than most recent input .../aten/src/ATen/native/hip"）。
# 结果：改一个 .hip 会让该目录下 200+ 个 TU 全部判脏、重编 25 分钟。
# 所以铺文件前先记住目录时间戳，铺完再还原——文件的 mtime 仍是新的，
# 只有被改的那一个 TU 会重编。
$dirTimes = @{}

foreach ($line in [IO.File]::ReadAllLines($manifestPath)) {
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    $parts = $line -split '\s+', 2
    $sha   = $parts[0]
    $rel   = $parts[1].Trim()
    $srcF = Join-Path $ovr ([IO.Path]::Combine($rel.Split('/')))
    $dstF = Join-Path $TorchRoot ([IO.Path]::Combine($rel.Split('/')))

    if (-not (Test-Path -LiteralPath $dstF)) {
        Write-Host ("  [missing] {0}（hipify 没生成这个文件？）" -f $rel) -ForegroundColor Yellow
        $missing++; continue
    }
    $cur = (Get-FileHash -LiteralPath $dstF -Algorithm SHA256).Hash.ToLower()

    # 以 overrides 源文件的真实哈希为准：MANIFEST 忘了更新时不能把旧文件当成"已应用"。
    if (-not (Test-Path -LiteralPath $srcF)) { Fail "overrides 里缺少源文件: $rel" }
    $srcSha = (Get-FileHash -LiteralPath $srcF -Algorithm SHA256).Hash.ToLower()
    if ($srcSha -ne $sha) {
        $staleList += $rel
    }
    $expected = $srcSha

    if ($cur -eq $expected) { $same++; continue }

    $differ++
    $differList += $rel
    if ($Verify) {
        Write-Host ("  [differs] {0}" -f $rel) -ForegroundColor Yellow
        continue
    }
    $dir = Split-Path -Parent $dstF
    if (-not $dirTimes.ContainsKey($dir)) { $dirTimes[$dir] = (Get-Item -LiteralPath $dir).LastWriteTime }
    Copy-Item -LiteralPath $srcF -Destination $dstF -Force
    # Copy-Item 会把源文件的 LastWriteTime 一并带过来（override 可能是几天前改的）。
    # 若目标 .obj 比这个时间新，ninja 会认为"没变"而跳过重编，静默留下旧二进制。
    (Get-Item -LiteralPath $dstF).LastWriteTime = (Get-Date)
    $now = (Get-FileHash -LiteralPath $dstF -Algorithm SHA256).Hash.ToLower()
    if ($now -ne $expected) { Fail "覆盖后哈希不符: $rel" }
    Write-Host ("  [ok] 覆盖 {0}" -f $rel) -ForegroundColor Green
}

if ($staleList.Count -gt 0) {
    Write-Host ("`n[warn] MANIFEST 与 overrides 源文件不一致（{0} 个）：本次已按源文件哈希判定，请更新清单" -f $staleList.Count) -ForegroundColor Yellow
    $staleList | ForEach-Object { "  - $_" }
}

# 还原被写过的目录时间戳，避免该目录下所有 TU 一起判脏
foreach ($k in $dirTimes.Keys) {
    try { (Get-Item -LiteralPath $k).LastWriteTime = $dirTimes[$k] }
    catch { Write-Host ("  [warn] 目录时间戳还原失败: {0}" -f $k) -ForegroundColor Yellow }
}

Write-Host ("`n覆盖清单：一致 {0} / 已覆盖或待覆盖 {1} / 目标缺失 {2}（共 {3}）" -f $same, $differ, $missing, ($same + $differ + $missing))

if ($Verify) {
    if ($differ -gt 0) {
        Write-Host "`n[verify] 以下文件与 overrides 不一致，实际应用时会整文件覆盖：" -ForegroundColor Yellow
        $differList | ForEach-Object { "  - $_" }
        Write-Host "  想看具体差异: git -C <树> diff --no-index -- <overrides里的文件> <树里的文件>"
    } else {
        Write-Host "`n[verify] 全部一致，无需任何改动" -ForegroundColor Green
    }
    exit 0
}

if ($missing -gt 0) {
    Write-Host "`n[warn] 有 {0} 个目标文件缺失：请先跑完 hipify 再执行本脚本" -ForegroundColor Yellow
    exit 2
}

# 只铺与 overrides 不一致的文件；一致的一律不碰（内容相同也不重写，避免 mtime 变化触发重编）。
if ($differ -eq 0) {
    Write-Host "`n本次没有需要覆盖的文件，源码树时间戳未动，不需要重编。" -ForegroundColor Green
} else {
    Write-Host ("`n本次覆盖了 {0} 个文件（其余 {1} 个一致、未触碰）：" -f $differ, $same) -ForegroundColor Cyan
    $differList | ForEach-Object { "  - $_" }
    $hdr = $differList | Where-Object { $_ -match '\.(h|cuh|hpp|cpp)$' }
    if ($hdr) {
        Write-Host "  含头文件，影响面按包含它的 TU 计：TensorTopK.hip 这类单点 .hip 只重编 1 个 TU（实测 7 条边），" -ForegroundColor Yellow
        Write-Host "  KernelUtils.cuh / Macros.h 这类被广泛包含的头会牵动 200+ TU（实测 256 条边，约 25 分钟）。" -ForegroundColor Yellow
    }
}

Write-Host "`n下一步：D:\TheRock-probe\configure.cmd  然后  build-run.cmd" -ForegroundColor Cyan
exit 0
