# apply-sdk-patches.ps1 —— 给旧版 HIP SDK 的头文件打最小必要修补。
#
# 为什么不是「改 SDK 文件」：
#   SDK 通常装在 C:\rocm57 这种受保护路径，普通权限写不进去（实测 Access denied）。
#   所以改成「生成 shadow 头」：把修补后的副本放进兼容层的 include/hip/amd_detail/，
#   因为兼容层的 -I 排在 hipcc 自带 -I 之前，编译器会优先吃到修补版。
#   这样既不需要管理员权限，也不依赖某台机器的 SDK 目录内容被改过；
#   换机器时重跑本脚本即可（它会按当前 $HipPath 重新生成）。
#
# 当前补丁清单：
#   1) hip/amd_detail/amd_hip_bf16.h —— 6 个函数漏写 inline（5.7 实测）
#      136 __float2bfloat16 / 180 __bfloat1622float2 / 208 __double2bfloat16
#      216 __float22bfloat162_rn / 246 __high2float / 274 __low2float
#      后果：任何包含该头的 TU 都发出 External 强符号，几百个 TU 链接时
#      报 6 个 duplicate symbol。旁证：同文件 122 行 __bfloat162float 有 inline。
#   2) 同文件里 3 个 "xxx.h" 相对包含改绝对路径：shadow 目录里没有兄弟头，
#      靠绝对路径回原 SDK 目录取（否则 amd_hip_vector_types.h 找不到）。
#
# 用法：
#   powershell -NoProfile -ExecutionPolicy Bypass -File apply-sdk-patches.ps1
#   可选 -HipPath D:\some\rocm（默认 $env:ROCM_PATH，再退到 C:\rocm57）

param(
  [string]$HipPath = $(if ($env:ROCM_PATH) { $env:ROCM_PATH } else { 'C:\rocm57' })
)

$ErrorActionPreference = 'Stop'
$HipPath = $HipPath -replace '\\', '/'

$src = Join-Path $HipPath 'include/hip/amd_detail/amd_hip_bf16.h'
if (-not (Test-Path -LiteralPath $src)) {
  Write-Host "[skip] 没找到 $src（可能不是 5.7，或 -HipPath 不对）"
  exit 0
}

$destDir = Join-Path $PSScriptRoot '..\include\hip\amd_detail'
if (-not (Test-Path -LiteralPath $destDir)) { New-Item -ItemType Directory -Path $destDir -Force | Out-Null }
$dest = Join-Path $destDir 'amd_hip_bf16.h'

$lines = [System.IO.File]::ReadAllLines($src)
$inlined = 0
$absolutized = 0

for ($i = 0; $i -lt $lines.Count; $i++) {
  $line = $lines[$i]

  # (1) 补 inline
  if ($line -match '^__HOST_DEVICE__\s' -and $line -notmatch '\binline\b') {
    $lines[$i] = $line -replace '^__HOST_DEVICE__\s+', '__HOST_DEVICE__ inline '
    $inlined++
    continue
  }

  # (2) 相对包含改绝对路径
  if ($line -match '^\s*#\s*include\s+"([^"]+\.h)"') {
    $name = $Matches[1]
    if ($name -notmatch '/') {   # 只有裸文件名需要重定向
      $lines[$i] = $line -replace '"([^"]+)"', ('"' + $HipPath + '/include/hip/amd_detail/' + $name + '"')
      $absolutized++
    }
  }
}

$banner = @(
  "// 由 rocm-compat/patches/apply-sdk-patches.ps1 生成，不要手改。",
  "// 来源：$HipPath/include/hip/amd_detail/amd_hip_bf16.h",
  "// 改动：6 个函数补 inline（5.7 SDK 漏写，导致 duplicate symbol）；",
  "//       裸文件名的 `"xxx.h`" 改成绝对路径（shadow 目录没有兄弟头）。",
  ""
)
[System.IO.File]::WriteAllLines($dest, ($banner + $lines), (New-Object System.Text.UTF8Encoding($false)))

Write-Host "[done] 生成 $dest"
Write-Host "       补 inline $inlined 处，改绝对包含 $absolutized 处"
