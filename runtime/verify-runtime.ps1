# 运行期兼容层自检：导出面 + 符号探针 + 属性布局（可选 triton 端到端）。
#
#   pwsh -File verify-runtime.ps1                      # 只验层（秒级）
#   pwsh -File verify-runtime.ps1 -SkipGpu             # 无卡机器上只验符号面
#   pwsh -File verify-runtime.ps1 -TritonDir C:\bench-win   # 再加一个真实调用方
#
# 退出码 0 = 通过，1 = 前置缺失，2 = 断言失败。
[CmdletBinding()]
param(
    [string]$RuntimeDir = $PSScriptRoot,
    [string]$RealDll = 'C:\Users\Liu\rocmlibs\5.7\amdhip64.dll',
    [string]$Python = '',
    [switch]$SkipGpu,
    [string]$TritonDir = ''
)

$ErrorActionPreference = 'Stop'
$bin = Join-Path $RuntimeDir 'bin'
function Say([string]$tag, [string]$msg) { Write-Host ("[{0}] {1}" -f $tag, $msg) }

# --- 前置：产物与真实运行库 ---------------------------------------------
$shim = Join-Path $bin 'amdhip64_compat.dll'
if (-not (Test-Path -LiteralPath $shim)) { Say 'fail' "缺产物 $shim（先跑 build.ps1）"; exit 1 }
if (-not (Test-Path -LiteralPath $RealDll)) { Say 'fail' "缺真实运行库 $RealDll"; exit 1 }

# 转发目标是 amdhip57.dll：把 5.7 运行库放到产物旁边，本层就与系统里的
# amdhip64.dll 彻底解耦（避免 6/7 同名互抢）。
$real = Join-Path $bin 'amdhip57.dll'
if (-not (Test-Path -LiteralPath $real)) {
    Copy-Item -LiteralPath $RealDll -Destination $real -Force
    Say 'ok' "已就位真实运行库 → bin\amdhip57.dll"
}

# --- 导出面：转发条数 + 手写 6 个 ---------------------------------------
$fwd = (Select-String -Path (Join-Path $RuntimeDir 'src\forwarders.h') -Pattern '/export:').Count
$dumpbin = (Get-Command dumpbin.exe -ErrorAction SilentlyContinue).Source
if (-not $dumpbin) {
    $dumpbin = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64\dumpbin.exe'
}
if (Test-Path -LiteralPath $dumpbin) {
    $out = & $dumpbin /nologo /EXPORTS $shim
    $names = ([regex]::Match(($out -join "`n"), '(\d+)\s+number of names')).Groups[1].Value
    $expect = $fwd + 6
    if ([int]$names -eq $expect) { Say 'ok' "导出 $names 个（转发 $fwd + 手写 6）" }
    else { Say 'fail' "导出 $names 个，应为 $expect（转发 $fwd + 手写 6）" }
} else {
    Say 'skip' '没有 dumpbin，跳过导出面断言'
}

# --- 符号探针 + 布局 ------------------------------------------------------
if (-not $Python) {
    $cand = @('C:\bench-win\.venv\Scripts\python.exe', 'python')
    $Python = $cand | Where-Object { if ($_ -eq 'python') { $true } else { Test-Path -LiteralPath $_ } } |
        Select-Object -First 1
}
$probe = Join-Path $RuntimeDir 'verify-runtime.py'
$probeArgs = @($probe, '--dll', $shim, '--real', $real)
if ($SkipGpu) { $probeArgs += '--skip-gpu' }
& $Python @probeArgs
if ($LASTEXITCODE -ne 0) { Say 'fail' "探针失败（退出码 $LASTEXITCODE）"; exit 2 }

# --- 可选：真实调用方（triton 的向量加 + tl.dot）-------------------------
if ($TritonDir) {
    $e2e = Join-Path $TritonDir 'e2e_add.py'
    $dot = Join-Path $TritonDir 'dot_test.py'
    if (-not (Test-Path -LiteralPath $e2e)) { Say 'skip' "找不到 $e2e，跳过端到端" }
    else {
        $env:TRITON_LIBHIP_PATH = $shim
        & $Python $e2e 2>&1 | Select-Object -Last 3
        if ($LASTEXITCODE -ne 0) { Say 'fail' 'triton 向量加失败'; exit 2 }
        if (Test-Path -LiteralPath $dot) {
            & $Python $dot 2>&1 | Select-Object -Last 3
            if ($LASTEXITCODE -ne 0) { Say 'fail' 'triton tl.dot 失败'; exit 2 }
        }
        Say 'ok' 'triton 端到端通过'
    }
}

Write-Host 'VERIFY_OK'
exit 0
