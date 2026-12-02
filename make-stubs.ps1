# rocm-compat: 独立自检 5 个链接期桩能否编过（不参与正式构建）
#
# 背景：Windows HIP SDK 5.7 缺 hipBLASLt / MIOpen，hipblas 也没有
# getrf/geqrf/gels/getrs 的 Batched 族，PyTorch 2.10 的 aten/hip 代码却无条件引用，
# 链接期会报 27 个未定义符号。
#
# 这些桩**已经由 CMake 接管**：rocm-compat/cmake/rocm-compat.cmake 里的
# rocm_compat_attach() 通过 target_sources 把它们编进 torch_hip / torch_python，
# 重跑 configure.cmd 也不会丢（旧版这里是往 build.ninja 手工追加 obj，那种做法会被
# CMake 重生成覆盖，已废弃）。
#
# 本脚本只做一件事：脱离 CMake 单独把这些 TU 编一遍，用来区分
#   「桩源码本身有问题」和「CMake 接线/编译选项有问题」。
#
# 用法：pwsh -File .\make-stubs.ps1            （层目录自动按本脚本位置）
#       pwsh -File .\make-stubs.ps1 -BuildDir D:\somewhere\build

param(
  [string]$BuildDir     = $(if ($env:ROCM_COMPAT_BUILD) { $env:ROCM_COMPAT_BUILD } else { 'D:\TheRock-probe\build210' }),
  [string]$CompatDir    = $PSScriptRoot,
  [string]$PythonInclude = 'C:\Users\Liu\AppData\Local\Programs\Python\Python311\include',
  [string]$RocmDir      = 'C:\rocm57',
  [string]$ClangCl      = 'C:\TheRock\experiments\torch212\toolchain\bin\clang-cl.exe',
  [string]$VcVars       = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat'
)

$ErrorActionPreference = 'Stop'
$buildOut = Join-Path $CompatDir 'build'
New-Item -ItemType Directory -Force $buildOut | Out-Null

$base = "`"$VcVars`" amd64 >nul && `"$ClangCl`" /nologo /c /O2 /EHsc /MD /D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH "

$failed = @()
function Invoke-Cl([string]$argLine, [string]$tag) {
  $log = Join-Path $CompatDir "build\$tag.log"
  cmd /c ($base + $argLine + " > `"$log`" 2>&1") | Out-Null
  if ($LASTEXITCODE -ne 0) {
    Write-Host "✗ $tag"
    Get-Content $log | Select-String -Pattern 'error' | Select-Object -First 6 | ForEach-Object { "    " + $_.Line }
    $script:failed += $tag
  } else {
    Write-Host "✓ $tag"
  }
}

# 1) hipBLASLt 15 个 C 函数 + 2 个 ext 方法 + hipsparseGetErrorString
Invoke-Cl "/I`"$CompatDir\include`" /I`"$RocmDir\include`" /D__HIP_PLATFORM_AMD__ /Fo`"$buildOut\hipblaslt_stub.obj`" `"$CompatDir\src\hipblaslt_stub.cpp`"" 'hipblaslt_stub'

# 2) hipblas 缺失的 Batched 族（16 个 __imp_ IAT 槽）
Invoke-Cl "/Fo`"$buildOut\hipblas_batched_stub.obj`" `"$CompatDir\src\hipblas_batched_stub.cpp`"" 'hipblas_batched_stub'

# 3) OCML 主机侧数学函数垫片（__ocml_* → 标准库）
Invoke-Cl "/Fo`"$buildOut\ocml_host_shim.obj`" `"$CompatDir\src\ocml_host_shim.cpp`"" 'ocml_host_shim'

# 4) PyInit__C（等价于上游 torch/csrc/stub.c，torch 2.10 的 CMake 没引用它）
Invoke-Cl "/I`"$PythonInclude`" /Fo`"$buildOut\pystub.obj`" `"$CompatDir\src\pystub.c`"" 'pystub'

# 5) at::native::miopen_*（9 个）——需要 torch 的 define/include，从 build.ninja 里借用
$lines = Get-Content (Join-Path $BuildDir 'build.ninja')
$idx = ($lines | Select-String -Pattern 'RegisterCUDA_0\.cpp\.obj:' | Select-Object -First 1).LineNumber - 1
if ($idx -lt 0) {
  Write-Host "✗ miopen_ops_stub：build.ninja 里找不到 RegisterCUDA_0.cpp 的编译边，跳过（先跑 configure.cmd）"
  $failed += 'miopen_ops_stub'
} else {
  $flags = @()
  for ($i = $idx + 1; $i -lt $idx + 14; $i++) {
    if ($lines[$i] -match '^\s{2}(DEFINES|FLAGS|INCLUDES) = (.*)$') { $flags += $Matches[2] }
    elseif ($lines[$i] -notmatch '^\s') { break }
  }
  $rsp = Join-Path $buildOut 'miopen_stub.rsp'
  [IO.File]::WriteAllText($rsp, ($flags -join ' ') + " /c /O2 /EHsc /std:c++17 /MD /D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH /Fo`"$buildOut\miopen_ops_stub.obj`" `"$CompatDir\src\miopen_ops_stub.cpp`"", [Text.Encoding]::ASCII)
  cmd /c ($base.Substring(0, $base.Length - 1) + " @`"$rsp`" > `"$CompatDir\build\miopen_ops_stub.log`" 2>&1") | Out-Null
  if ($LASTEXITCODE -ne 0) {
    Write-Host "✗ miopen_ops_stub"
    Get-Content "$buildOut\miopen_ops_stub.log" | Select-String -Pattern 'error' | Select-Object -First 6 | ForEach-Object { "    " + $_.Line }
    $failed += 'miopen_ops_stub'
  } else {
    Write-Host "✓ miopen_ops_stub"
  }
}

if ($failed.Count -gt 0) {
  throw "桩源码自检失败：$($failed -join ', ')"
}
Write-Host ""
Write-Host "5 个桩单独编译通过。正式构建由 CMake 负责（rocm_compat_attach），无需在此注入任何东西。"
