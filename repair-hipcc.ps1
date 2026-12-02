# repair-hipcc.ps1 —— 修 obj.cmake 里指向不存在文件的 HIP_HIPCC_EXECUTABLE
#
# 背景：ROCm 5.7 的 FindHIP.cmake 在 Windows 上给 HIP_HIPCC_EXECUTABLE 无条件追加 ".bat"。
# 而 find_package(HIP) 在配置过程中会被执行多次（LoadHIP 自己一次，hip_add_library 每个目标又一次），
# 于是同一个值被追加成 hipcc.bat.bat / hipcc.bat.bat.bat —— 指向根本不存在的文件。
# 症状：configure 能过，但任何一个 HIP 对象一旦需要（重）编译就报 "not recognized as an internal
# or external command"，错误信息里能看到 .bat.bat。
#
# 本脚本把 obj.cmake 里那行改成兼容层的 hipcc 垫片，并把文件 mtime 还原，
# 这样 ninja 不会因为 obj.cmake 变新而重编整批对象。
#
# 用法（脚本在层根目录，垫片路径自动推导）：
#   pwsh -File repair-hipcc.ps1 -BuildDir <构建树>
#   pwsh -File repair-hipcc.ps1 -BuildDir <构建树> -WhatIf    只统计不改
#
# 何时跑：configure 之后、编译之前（configure 会重算 obj.cmake，可能又写回 .bat.bat）。
# verify.ps1 第 4 节会直接告诉你中了几枪。

param(
  [Parameter(Mandatory = $true)][string]$BuildDir,
  [string]$Shim = '',
  [switch]$WhatIf
)

$ErrorActionPreference = 'Stop'
$layerRoot = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
if (-not $Shim) { $Shim = (Join-Path $layerRoot 'bin\hipcc-compat.bat') -replace '\\', '/' }
$BuildDir = $BuildDir.TrimEnd('\', '/')
if (-not (Test-Path $BuildDir)) { throw "构建树不存在：$BuildDir" }
if (-not (Test-Path $Shim)) { throw "垫片不存在：$Shim" }
$shimFs = $Shim -replace '/', '\'

$fixed = 0; $already = 0; $touched = @()
foreach ($f in Get-ChildItem $BuildDir -Recurse -Filter '*.obj.cmake' -ErrorAction SilentlyContinue) {
  $text = [IO.File]::ReadAllText($f.FullName)
  $m = [regex]::Match($text, 'set\(HIP_HIPCC_EXECUTABLE\s+"([^"]+)"\)')
  if (-not $m.Success) { continue }
  $cur = $m.Groups[1].Value
  $curFs = $cur -replace '/', '\'
  if (Test-Path -LiteralPath $curFs) { $already++; continue }

  $new = 'set(HIP_HIPCC_EXECUTABLE "' + $Shim + '")'
  $orig = $m.Value
  $stamp = $f.LastWriteTime
  if (-not $WhatIf) {
    [IO.File]::WriteAllText($f.FullName, $text.Replace($orig, $new))
    (Get-Item $f.FullName).LastWriteTime = $stamp   # 关键：否则 ninja 认为规则变了，全量重编
  }
  $fixed++; $touched += "$($f.Name) : $cur"
}

"扫描完成：修正 $fixed 个，已正确 $already 个" + $(if ($WhatIf) { '（WhatIf，未写盘）' } else { '' })
$touched | Select-Object -First 5 | ForEach-Object { "  - $_" }
if ($fixed -gt 5) { "  … 其余 $($fixed - 5) 个同类" }
exit 0
