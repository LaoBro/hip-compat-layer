<#
  sync-from-fork.ps1 —— 从 fork 分支重新导出 series/*.patch

  为什么要有这一步：补丁的真相源是 LaoBro/pytorch 的 hip57-win/2.10 分支，
  本目录的 series/*.patch 只是它的投影。两者一旦分叉，就会出现"README 说是这样、
  实际打的是那样"的情况——和当初手工维护 .hip 覆盖文件踩的是同一类坑。

  导出的补丁里时间戳/commit id 会变，CI 只比对"导出的内容是否与分支一致"，
  不比对字节。

  用法：
    pwsh -File sync-from-fork.ps1            # 需要本机有 fork 的 clone（默认 ..\..\pytorch-hip57）
    pwsh -File sync-from-fork.ps1 -Repo D:\TheRock-probe\pytorch-hip57
    pwsh -File sync-from-fork.ps1 -Check     # 只校验，不写盘；有差异则 exit 1
#>
[CmdletBinding()]
param(
    [string]$Repo = 'D:\TheRock-probe\pytorch-hip57',
    [switch]$Check
)

$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$base = @{}
foreach ($line in [IO.File]::ReadAllLines((Join-Path $here 'baseline.txt'))) {
    if ($line -match '^\s*#' -or [string]::IsNullOrWhiteSpace($line)) { continue }
    $kv = $line -split '=', 2
    $base[$kv[0].Trim()] = $kv[1].Trim()
}

if (-not (Test-Path -LiteralPath $Repo)) { throw "找不到 fork 的 clone：$Repo" }
$sha = (& git -C $Repo rev-parse --short $base['base_sha']) 2>$null
if ($LASTEXITCODE -ne 0) { throw "clone 里没有基线 commit $($base['base_sha'])，先 git fetch upstream" }

$tmp = Join-Path ([IO.Path]::GetTempPath()) ('series-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
try {
    $null = & git -C $Repo format-patch "$($base['base_sha'])..$($base['fork_branch'])" -o $tmp 2>&1
    $new = Get-ChildItem $tmp -Filter *.patch | Sort-Object Name
    if ($new.Count -eq 0) { throw "分支上没有补丁（base..branch 为空）" }

    $old = Get-ChildItem (Join-Path $here 'series') -Filter *.patch -ErrorAction SilentlyContinue | Sort-Object Name
    $same = ($old.Count -eq $new.Count)
    if ($same) {
        for ($i = 0; $i -lt $new.Count; $i++) {
            # 只比正文：跳过 format-patch 的邮件头（commit id / 日期 / 版本号会变）
            $a = (Get-Content -LiteralPath $old[$i].FullName) -join "`n"
            $b = (Get-Content -LiteralPath $new[$i].FullName) -join "`n"
            $ba = $a.Substring([Math]::Max(0, $a.IndexOf('diff --git')))
            $bb = $b.Substring([Math]::Max(0, $b.IndexOf('diff --git')))
            if ($ba -ne $bb) { $same = $false; break }
        }
    }

    if ($Check) {
        if ($same) { Write-Host "[ok] series 与分支一致" -ForegroundColor Green; exit 0 }
        Write-Host "[FAIL] series 与分支不一致，跑一次不带 -Check 的 sync-from-fork.ps1" -ForegroundColor Red
        exit 1
    }

    Get-ChildItem (Join-Path $here 'series') -Filter *.patch -ErrorAction SilentlyContinue | Remove-Item -Force
    Copy-Item (Join-Path $tmp '*') (Join-Path $here 'series') -Force
    Write-Host ("[ok] 已导出 {0} 个补丁（base {1}）" -f $new.Count, $sha) -ForegroundColor Green
    $new | ForEach-Object { "  - $($_.Name)" }
}
finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
