# verify.ps1 —— ROCm 兼容层自检（随层分发，开箱即可跑）
#
# 这个脚本是"层是否自洽"的可执行契约：第 2 节的每一项都对应层里的一个真实产物
# （文件在不在、符号够不够、CMake 有没有接全）。改层就必须同步改这里，否则会出现假绿。
#
# 用法（脚本在层根目录，路径全自动）：
#   pwsh -File verify.ps1                     只验层：文件清单 + 符号面 + CMake 接线（秒级，不要源码树）
#   pwsh -File verify.ps1 -SrcDir <torch 树>   再加验源码树：HEAD / hipify 产物 / 01 补丁 / overrides 哈希
#   pwsh -File verify.ps1 -SrcDir <树> -BuildDir <构建树>
#                                             再加验构建树：ROCM_COMPAT_DIR、桩对象、HIPCC 垫片、guard
#   pwsh -File verify.ps1 -SrcDir <树> -BuildDir <树> -Full
#                                             额外做宿主语法检查与设备端 .hip 抽样编译（慢）
#   pwsh -File verify.ps1 -Recompile          忽略缓存强制重扫
#
# 其它参数：
#   -HipPath   HIP SDK 根目录，默认取 $env:HIP_PATH，否则 C:\rocm57
#   -CompatDir 层根目录，默认脚本所在目录（换机器后一般不用传）
#   -Throttle  并行度，默认 4
#
# 退出码：0 = 全绿；1 = 有问题（看最后的问题清单）。
#
# 设计取向：只有"层自身残缺"或"树与层对不上"才 FAIL；条件不具备（没源码树、没构建树、
# 没 configure）一律 SKIP，这样同一个脚本既能给用户做分发自检，也能在 CI 里当门禁。

param(
  [switch]$Fast,
  [switch]$Full,
  [switch]$Recompile,
  [switch]$SkipSdk,
  [switch]$IgnorePybindGuards,
  [int]$DeviceSample = 4,
  [int]$Throttle = 4,
  [string]$SrcDir = '',
  [string]$BuildDir = '',
  [string]$SeriesDir = $(Join-Path $(if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }) 'patches\series'),
  [string]$Branch = '',                                     # 给了就按「fork 分支 vs 源码树」验，不看 -SeriesDir
  [string]$RepoDir = 'D:\TheRock-probe\fork215',            # fork 的工作副本（-Branch 模式用）
  [string]$Python = '',                                     # hipify 用的解释器，留空则按本机默认
  [string]$CompatDir = $(if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }),
  [string]$HipPath = $(if ($env:HIP_PATH) { $env:HIP_PATH } else { 'C:\rocm57' }),
  [string]$CacheFile = $(Join-Path ([IO.Path]::GetTempPath()) 'rocm-compat-verify.json')
)

$ErrorActionPreference = 'Stop'
$script:Problems = @()
$script:Complaints = 0
$script:Skips = 0

# 路径规整：允许用户传带引号/尾斜杠/相对路径，内部统一成绝对路径 + 无尾斜杠
if (Test-Path -LiteralPath $CompatDir) { $CompatDir = (Resolve-Path -LiteralPath $CompatDir).Path.TrimEnd('\', '/') }
$SrcDir = $SrcDir.Trim().TrimEnd('\', '/')
$BuildDir = $BuildDir.Trim().TrimEnd('\', '/')
$HipPath = ($HipPath.Trim() -replace '\\', '/').TrimEnd('/')
$compatLeaf = Split-Path $CompatDir -Leaf   # 层目录可能被改名，构建树里的字符串匹配不能写死 rocm-compat
$isPS7 = $PSVersionTable.PSVersion.Major -ge 7   # 第 5 节用 ForEach-Object -Parallel，5.1 跑不了
if (-not $Python) {
  $Python = 'C:\Users\Liu\AppData\Local\Programs\Python\Python311\python.exe'
  if (-not (Test-Path -LiteralPath $Python)) {
    $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($cmd) { $Python = $cmd.Source }
  }
}
if ($Branch -and (Test-Path -LiteralPath $RepoDir)) { $RepoDir = (Resolve-Path -LiteralPath $RepoDir).Path.TrimEnd('\', '/') }

function Get-RealDir([string]$p) {
  # 把 junction / symlink 解析成真实目录，用来判断"两个不同名字是不是同一个层"
  if (-not $p) { return '' }
  try {
    $i = Get-Item -LiteralPath $p -ErrorAction Stop
    if ($i.LinkType -and $i.Target) {
      $t = @($i.Target)[0]
      if (Test-Path -LiteralPath $t) { return (Get-Item -LiteralPath $t).FullName.TrimEnd('\', '/') }
    }
    return $i.FullName.TrimEnd('\', '/')
  } catch { return $p.TrimEnd('\', '/') }
}

function Section($name) { "" ; "== $name " + ("=" * [Math]::Max(0, 60 - $name.Length)) }
function Pass($msg) { "  PASS  $msg" }
function Warn($msg) { "  WARN  $msg"; $script:Complaints++ }
function Fail($msg) { "  FAIL  $msg"; $script:Problems += $msg }
function Skip($msg) { "  SKIP  $msg"; $script:Skips++ }

function Get-LayerStamp {
  # 兼容层里任何一个文件变动，都应当让缓存失效
  $files = Get-ChildItem $CompatDir -Recurse -File -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -notmatch '\\build\\|\\patches\\overrides\\' }
  if (-not $files) { return 'none' }
  $max = ($files | Measure-Object LastWriteTime -Maximum).Maximum
  "{0}-{1}" -f $files.Count, $max.Ticks
}

function Load-Cache {
  if ($Recompile -or -not (Test-Path $CacheFile)) { return @{} }
  try {
    $obj = Get-Content $CacheFile -Raw | ConvertFrom-Json -AsHashtable
    if ($obj -is [hashtable]) { return $obj }
    $h = @{}; foreach ($p in $obj.PSObject.Properties) { $h[$p.Name] = $p.Value }; return $h
  } catch { return @{} }
}

function Save-Cache($cache) {
  # 防呆：绝不允许写到构建树里（曾因变量名大小写不敏感，把 build210\CMakeCache.txt 覆盖成 JSON）
  if ($BuildDir -and $CacheFile -like "$BuildDir*") { throw "缓存路径 $CacheFile 落在构建树里，拒绝写入" }
  $cache | ConvertTo-Json -Depth 3 | Set-Content -Encoding utf8 $CacheFile
}

function StrHash([string]$s) {
  # 不能用 String.GetHashCode：PowerShell 每个进程的字符串哈希是随机化的，缓存永远不命中
  $sha = [System.Security.Cryptography.SHA256]::Create()
  ([Convert]::ToHexString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($s)))).Substring(0, 16)
}

function Invoke-Git {
  param([string[]]$GitArgs)
  $prev = $ErrorActionPreference
  $ErrorActionPreference = 'Continue'
  $null = & git @GitArgs 2>&1
  $code = $LASTEXITCODE
  $ErrorActionPreference = $prev
  return $code
}

# 对一个文件就地跑 hipify，返回产物文件与产物相对路径。
# 用 python 直接调 hipify_python，而不是复用 patches\hipify-one.ps1：那边用人眼看的
# Write-Host 输出，脚本里没法可靠捕获。
function Get-Hipified([string]$Rel) {
  $tmp = Join-Path ([IO.Path]::GetTempPath()) ('vfy-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
  $in = Join-Path $tmp 'in'; $out = Join-Path $tmp 'out'
  $dst = Join-Path $in ($Rel -replace '/', '\')
  New-Item -ItemType Directory -Force -Path (Split-Path $dst -Parent) | Out-Null
  Copy-Item -LiteralPath (Join-Path $RepoDir ($Rel -replace '/', '\')) -Destination $dst
  $runner = Join-Path $tmp 'run.py'
  $py = @"
import sys
sys.path.insert(0, r'$RepoDir\torch\utils')
from hipify import hipify_python as hp
hp.hipify(project_directory=r'$in', output_directory=r'$out', includes=['*'], show_detailed=False, show_progress=False)
"@
  [IO.File]::WriteAllText($runner, $py, (New-Object System.Text.UTF8Encoding($false)))
  & $Python $runner | Out-Null
  $all = @(Get-ChildItem -LiteralPath $out -Recurse -File -ErrorAction SilentlyContinue)
  # out-of-place 模式下 hipify 会把原文件也复制一份，真正的产物是"路径变了"的那个
  $prod = $all | Where-Object { ($_.FullName.Substring($out.Length).TrimStart('\', '/') -replace '\\', '/') -ne $Rel } | Select-Object -First 1
  if (-not $prod) { $prod = $all | Select-Object -First 1 }
  if (-not $prod) { return $null }
  return [pscustomobject]@{
    File    = $prod.FullName
    RelPath = ($prod.FullName.Substring($out.Length).TrimStart('\', '/') -replace '\\', '/')
  }
}

# ---------------------------------------------------------------- 1. 环境
Section '1. 环境与 SDK'

$env:HIP_PATH = $HipPath
$env:ROCM_PATH = $HipPath
$env:HIP_PLATFORM = 'amd'
if (-not $env:PYTORCH_ROCM_ARCH) { $env:PYTORCH_ROCM_ARCH = 'gfx906' }
$env:HIP_DEVICE_LIB_PATH = "$HipPath/amdgcn/bitcode"

$sdkOk = [bool](Test-Path "$HipPath/include/hip/hip_version.h")
if ($SkipSdk) {
  Skip "SDK 相关检查（-SkipSdk）：不验环境，只验层自身，可在没有 ROCm 的机器/CI 上跑"
} else {
  if ($sdkOk) { Pass "HIP SDK 头文件存在：$HipPath/include" } else { Fail "找不到 $HipPath/include/hip/hip_version.h（用 -HipPath 指定 SDK 根目录）" }
  if (Test-Path "$($env:HIP_DEVICE_LIB_PATH)\ocml.bc") { Pass "device lib 存在：$env:HIP_DEVICE_LIB_PATH" } else { Warn "device lib 路径可疑：$env:HIP_DEVICE_LIB_PATH 下没有 ocml.bc" }
  if (Test-Path "$HipPath/bin/clang++.exe") { Pass 'clang++ 存在' } else { Fail "找不到 $HipPath/bin/clang++.exe" }
}
if (-not $SrcDir) { "  INFO  未指定 -SrcDir：只验层本身，跳过源码树/构建树相关检查" }
elseif (Test-Path $SrcDir) { Pass "源码树：$SrcDir" } else { Fail "源码树不存在：$SrcDir" }
if (Test-Path $CompatDir) { Pass "兼容层：$CompatDir" } else { Fail "兼容层不存在：$CompatDir" }

if ($sdkOk) {
  $ver = Get-Content "$HipPath/include/hip/hip_version.h" | Select-String 'HIP_VERSION_(MAJOR|MINOR|PATCH)\s+\d+' |
    ForEach-Object { ($_.Line -replace '#define\s+HIP_VERSION_(MAJOR|MINOR|PATCH)\s+', '') -replace '\s+', '' }
  "  INFO  HIP 版本宏（major/minor/patch）= " + ($ver -join ' / ') + "   架构=$env:PYTORCH_ROCM_ARCH"
} elseif (-not $SkipSdk) {
  # 上面已 FAIL 过一次，这里不再重复报错，避免同因双红
}

# perl：5.7 的 hipcc.bat 靠它跑 hipcc.pl，本机只有 Git 的 cygwin perl，路径语义不对
$perl = (Get-Command perl -ErrorAction SilentlyContinue).Source
if ($perl) { Warn "PATH 里有 perl（$perl），但 5.7 的 hipcc.pl 需要 Windows 原生 perl；本工程不走 perl，无需理会" }
else { Pass 'PATH 里没有 perl —— 正常，本工程用 hipcc 垫片绕开 perl' }

# ---------------------------------------------------------------- 2. 兼容层自检
# 本节逐项对应 rocm-compat/ 的实际产物：文件在不在、内容对不对、CMake 有没有接全。
Section '2. 兼容层自检'

$mustFiles = @(
  # 头：版本适配
  'include\rocm-compat\umbrella.h'
  'include\rocm-compat\r507\dt.h'
  'include\rocm-compat\r507\bf16.h'
  'include\rocm-compat\r507\blas-ex.h'
  'include\rocm-compat\r507\stream.h'
  'include\rocm-compat\r507\sparse.h'
  # 头：5.7 完全没带的
  'include\hip\hip_fp8.h'
  'include\miopen\miopen.h'
  'include\miopen\version.h'
  'include\hipblas-common\hipblas-common.h'
  'include\hipblaslt\hipblaslt.h'
  'include\hipblaslt\hipblaslt-ext.hpp'
  # 头：shadow 掉 SDK 里有缺陷的 bf16（由 patches/apply-sdk-patches.ps1 生成）
  'include\hip\amd_detail\amd_hip_bf16.h'
  # 链接期桩
  'src\hipblaslt_stub.cpp'
  'src\hipblas_batched_stub.cpp'
  'src\miopen_ops_stub.cpp'
  'src\ocml_host_shim.cpp'
  'src\pystub.c'
  # 工具与接线
  'bin\hipcc-compat.bat'
  'bin\hipconfig-compat.bat'
  'bin\hipcc_compat.py'
  'cmake\rocm-compat.cmake'
  'make-stubs.ps1'
  'patches\apply-sdk-patches.ps1'
  'patches\apply-torch210-patches.ps1'
  'patches\baseline.txt'
  'patches\sync-from-fork.ps1'
  'patches\hipify-one.ps1'
  # 层自带工具（分发时随层走，自检也要覆盖自己）
  'verify.ps1'
  'repair-hipcc.ps1'
  'README.md'
  'MANUAL.md'
)
$missing = $mustFiles | Where-Object { -not (Test-Path (Join-Path $CompatDir $_)) }
if ($missing) { Fail ("兼容层缺文件（{0}/{1}）：{2}" -f $missing.Count, $mustFiles.Count, ($missing -join ', ')) }
else { Pass "兼容层必需文件齐全（$($mustFiles.Count) 项）" }

# hipblaslt 头不是一两个文件，是一整套声明
$ltHeaders = @(Get-ChildItem (Join-Path $CompatDir 'include\hipblaslt') -Filter '*.h*' -File -ErrorAction SilentlyContinue)
if ($ltHeaders.Count -ge 17) { Pass "hipblaslt 头 $($ltHeaders.Count) 个（含 types/ext/experimental/float8/e8m0 各系列）" }
else { Fail "hipblaslt 头只有 $($ltHeaders.Count) 个，少于预期 17 个（缺头会在编 aten/hip/tunable 时炸）" }

$umbrella = Join-Path $CompatDir 'include\rocm-compat\umbrella.h'
if (Test-Path $umbrella) {
  $u = Get-Content $umbrella -Raw
  if ($u -match 'HIP_VERSION_MAJOR\s*<\s*6') { Pass 'umbrella 按 HIP_VERSION_MAJOR < 6 门控（高版本构建不受影响）' } else { Fail 'umbrella 里没有版本门控' }
  if ($u -match 'undef ROCM_VERSION') { Pass 'umbrella 带 ROCM_VERSION 纠偏' } else { Warn 'umbrella 没有 ROCM_VERSION 纠偏' }
  foreach ($m in 'ROCM_COMPAT_HAS_PROP_UUID', 'ROCM_COMPAT_HAS_PROP_REGS') {
    if ($u -match $m) { Pass "umbrella 提供 $m" } else { Fail "umbrella 缺 $m（源码里的 guard 会退化成恒假/恒真）" }
  }
}

# --- 桩的符号面必须与"27 个未定义符号"的缺口一一对应
$stubDir = Join-Path $CompatDir 'src'

$lt = Get-Content (Join-Path $stubDir 'hipblaslt_stub.cpp') -Raw -ErrorAction SilentlyContinue
if ($lt) {
  $ltFuncs = ([regex]::Matches($lt, 'hipblasLt\w+(?=\s*\()') | ForEach-Object { $_.Value } | Sort-Object -Unique)
  if ($ltFuncs.Count -eq 15) { Pass "hipblasLt C API 桩 15 个（create/destroy/matmul/matmulDesc/matrixLayout/preference…）" }
  else { Fail "hipblasLt C API 桩数量为 $($ltFuncs.Count)，预期 15 个：$($ltFuncs -join ',')" }
  if ($lt -match 'namespace\s+hipblaslt_ext' -and $lt -match 'getIndexFromAlgo' -and $lt -match 'getAllAlgos') { Pass 'hipblaslt_ext::getAllAlgos / getIndexFromAlgo 已提供' } else { Fail 'hipblaslt_ext 命名空间桩不完整（GemmHipblaslt.h 依赖它）' }
  if ($lt -match 'hipsparseGetErrorString') { Pass 'hipsparseGetErrorString 已提供（C++ 链接，必须放在 extern "C" 之外）' } else { Fail '缺 hipsparseGetErrorString' }
  if ($lt -match '#ifndef\s+HIPSPARSE_H') { Pass 'hipsparseStatus_t 有 HIPSPARSE_H 保护（两种编法都成立）' } else { Warn 'hipsparseStatus_t 没有 HIPSPARSE_H 保护，桩编进 torch_hip 时可能冲突' }
}

$bat = Get-Content (Join-Path $stubDir 'hipblas_batched_stub.cpp') -Raw -ErrorAction SilentlyContinue
if ($bat) {
  $expect = @('hipblasSgetrfBatched','hipblasDgetrfBatched','hipblasCgetrfBatched','hipblasZgetrfBatched',
              'hipblasSgeqrfBatched','hipblasDgeqrfBatched','hipblasCgeqrfBatched','hipblasZgeqrfBatched',
              'hipblasSgelsBatched','hipblasDgelsBatched','hipblasCgelsBatched','hipblasZgelsBatched',
              'hipblasSgetrsBatched','hipblasDgetrsBatched','hipblasCgetrsBatched','hipblasZgetrsBatched')
  $miss = $expect | Where-Object { $bat -notmatch [regex]::Escape("COMPAT_IAT($_") }
  if (-not $miss) { Pass 'batched 族 16 个 IAT 槽齐全（getrf/geqrf/gels/getrs × S/D/C/Z）' } else { Fail ("batched 桩缺：" + ($miss -join ', ')) }
  if ($bat -match '__imp_') { Pass 'batched 桩用的是 __imp_ 槽（与 dllimport 引用的 call [__imp_xxx] 对齐）' } else { Fail 'batched 桩没有 __imp_ 定义，链接仍会失败' }
}

$mi = Get-Content (Join-Path $stubDir 'miopen_ops_stub.cpp') -Raw -ErrorAction SilentlyContinue
if ($mi) {
  $miFuncs = ([regex]::Matches($mi, '\bmiopen_(?:batch_norm|batch_norm_backward|convolution|convolution_transpose|depthwise_convolution|convolution_relu|convolution_add_relu|rnn|rnn_backward)\s*\(') | ForEach-Object { $_.Value } | Sort-Object -Unique)
  if ($miFuncs.Count -eq 9) { Pass 'at::native::miopen_* 桩 9 个（与 RegisterCUDA_0.cpp 的引用一一对应）' } else { Fail "miopen 桩只有 $($miFuncs.Count) 个，预期 9 个" }
  if ($mi -match 'namespace\s+at::native' -or ($mi -match 'namespace\s+at\s*\{' -and $mi -match 'namespace\s+native\s*\{')) { Pass 'miopen 桩命名空间是 at::native（写成 at::cuda 会 duplicate symbol）' } else { Fail 'miopen 桩命名空间不对' }
}

$oc = Get-Content (Join-Path $stubDir 'ocml_host_shim.cpp') -Raw -ErrorAction SilentlyContinue
if ($oc) {
  $ocml = ([regex]::Matches($oc, '__ocml_\w+_f32') | ForEach-Object { $_.Value } | Sort-Object -Unique)
  if ($ocml.Count -eq 28) { Pass "__ocml_*_f32 主机垫片 28 个（Windows 无 libdevice）" }
  elseif ($ocml.Count -gt 0) { Warn "__ocml_*_f32 垫片数量变成 $($ocml.Count)（记录值 28），bf16 头若有增删需同步" }
  else { Fail '缺少 __ocml_*_f32 主机垫片' }
}

$py = Get-Content (Join-Path $stubDir 'pystub.c') -Raw -ErrorAction SilentlyContinue
if ($py) {
  if ($py -match 'PyInit__C' -and $py -match 'initModule') { Pass 'pystub.c 提供 PyInit__C → initModule（torch_python 缺的模块入口）' } else { Fail 'pystub.c 没有 PyInit__C' }
}

# --- CMake 接线：attach 必须把 5 个桩都挂上，且可整体关闭
$cm = Get-Content (Join-Path $CompatDir 'cmake\rocm-compat.cmake') -Raw -ErrorAction SilentlyContinue
if ($cm) {
  foreach ($fn in 'rocm_compat_attach', 'rocm_compat_attach_stubs', 'rocm_compat_stub_sources') {
    if ($cm -match "function\(\s*$fn") { Pass "cmake 提供 $fn()" } else { Fail "cmake 缺 $fn()" }
  }
  if ($cm -match 'option\(ROCM_COMPAT_LINK_STUBS') { Pass 'cmake 提供 ROCM_COMPAT_LINK_STUBS 开关' } else { Fail 'cmake 缺 ROCM_COMPAT_LINK_STUBS 开关' }
  $wired = @()
  foreach ($s in 'hipblaslt_stub.cpp','hipblas_batched_stub.cpp','miopen_ops_stub.cpp','ocml_host_shim.cpp','pystub.c') {
    if ($cm -match [regex]::Escape($s)) { $wired += $s }
  }
  if ($wired.Count -eq 5) { Pass 'cmake 映射里 5 个桩全部被引用（torch_hip 3 + torch_python 2）' } else { Fail ("cmake 只引用了 $($wired.Count)/5 个桩：" + ($wired -join ', ')) }
  if ($cm -match 'set_source_files_properties.*pystub\.c') { Pass 'pystub.c 的 Python include 是源文件级（避免全量 TU 判脏）' } else { Warn 'pystub.c 的 include 不是源文件级，可能让 torch_python 全量重编' }
}

# --- 运行期层（runtime/）：顶替 amdhip64_*.dll 的 ABI 层，给预编译二进制用
# 与上面的编译期层是两种模式：这里不参与编译，只要求"源码面 + 转发表 + 产物"自洽。
$rt = Join-Path $CompatDir 'runtime'
$rtFiles = @(
  'README.md'
  'src\hip57_runtime_shim.cpp'
  'src\forwarders.h'
  'build.ps1'
  'verify-runtime.ps1'
  'verify-runtime.py'
  'gen-forwarders.py'
  'examples\triton-smoke.py'
)
$rtMissing = $rtFiles | Where-Object { -not (Test-Path (Join-Path $rt $_)) }
if ($rtMissing) { Fail ("运行期层缺文件（{0}/{1}）：{2}" -f $rtMissing.Count, $rtFiles.Count, ($rtMissing -join ', ')) }
else { Pass "运行期层必需文件齐全（$($rtFiles.Count) 项）" }

$ownSyms = @('hipGetProcAddress', 'hipDriverGetVersion', 'hipGetDevicePropertiesR0600',
             'hipDrvLaunchKernelEx', 'hipExtGetLastError', 'hipEventRecordWithFlags')
$shimSrc = Get-Content (Join-Path $rt 'src\hip57_runtime_shim.cpp') -Raw -ErrorAction SilentlyContinue
if ($shimSrc) {
  $missOwn = $ownSyms | Where-Object { $shimSrc -notmatch "dllexport[^\r\n]*\b$_\s*\(" }
  if (-not $missOwn) { Pass '运行期层 6 个手写入口齐全' }
  else { Fail ("运行期层缺手写入口：" + ($missOwn -join ', ')) }
  if ($shimSrc -match 'HIP57_PROPS_ABI' -and $shimSrc -match 'TRITON_HIP_PROPS_ABI') {
    Pass '属性 ABI 开关同时认 HIP57_* 与 TRITON_* 两套名字'
  } else { Warn '属性 ABI 开关没有双名兼容，旧脚本会用不上' }
  if ($shimSrc -match 'GetModuleHandleA' -and $shimSrc -match 'LoadLibraryA') {
    Pass '真实库定位是"已加载优先 + 按名加载"（转发能解析的前提）'
  } else { Warn '真实库定位可能缺少"已加载优先"，转发会退化成 127' }
}

$fwCount = 0
$fw = Get-Content (Join-Path $rt 'src\forwarders.h') -Raw -ErrorAction SilentlyContinue
if ($fw) {
  $fwCount = ([regex]::Matches($fw, '/export:')).Count
  if ($fwCount -ge 100) { Pass "运行期层转发导出 $fwCount 条（>=100）" }
  else { Warn "运行期层转发只有 $fwCount 条，可能没按目标二进制重新生成" }
  $clash = $ownSyms | Where-Object { $fw -match [regex]::Escape("export:$_=") }
  if (-not $clash) { Pass '转发表与 6 个手写入口无重叠（否则 LNK2005 导出冲突）' }
  else { Fail ("转发表里重复导出了手写入口：" + ($clash -join ', ')) }
  if ($fw -match '=amdhip57\.') { Pass '转发表目标模块名是 amdhip57（与部署约定一致）' }
  else { Warn '转发表目标模块名不是 amdhip57，部署时要同步改名' }
}

# 产物与导出面：只有跑过 build.ps1 才有；分发不带二进制，所以缺产物是 SKIP 不是 FAIL
$rtBin = Join-Path $rt 'bin'
$rtDll = Join-Path $rtBin 'amdhip64_compat.dll'
if (-not (Test-Path $rtDll)) {
  Skip '运行期层产物（先跑 runtime\build.ps1）'
} else {
  $alts = @('amdhip64_compat.dll', 'amdhip64_6.dll', 'amdhip64_7.dll') |
          Where-Object { Test-Path (Join-Path $rtBin $_) }
  if ($alts.Count -eq 3) { Pass '运行期层三个部署文件名齐全（compat / _6 / _7）' }
  else { Fail ("运行期层产物只有：" + ($alts -join ', ')) }
  $dumpbinRt = (Get-Command dumpbin.exe -ErrorAction SilentlyContinue).Source
  if (-not $dumpbinRt) {
    # PATH 里通常没有 MSVC 的 bin，按 VS 安装布局兜一层（BuildTools / Community 都能命中）
    $dumpbinRt = Get-ChildItem 'C:\Program Files*\Microsoft Visual Studio\2022\*\VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe' `
      -ErrorAction SilentlyContinue | Select-Object -Last 1 -ExpandProperty FullName
  }
  if (-not $dumpbinRt) { Skip '运行期层导出面（PATH 里没有 dumpbin）' }
  else {
    $rtOut = & $dumpbinRt /nologo /EXPORTS $rtDll
    $rtNames = [int]([regex]::Match(($rtOut -join "`n"), '(\d+)\s+number of names')).Groups[1].Value
    $rtExpect = $fwCount + $ownSyms.Count
    if ($rtNames -eq $rtExpect) { Pass "运行期层导出 $rtNames 个（转发 $fwCount + 手写 $($ownSyms.Count)）" }
    else { Fail "运行期层导出 $rtNames 个，应为 $rtExpect（转发 $fwCount + 手写 $($ownSyms.Count)）" }
  }
  if ($Full) {
    $rtProbe = Join-Path $rt 'verify-runtime.py'
    $realDll = Join-Path $rtBin 'amdhip57.dll'
    if (-not $Python -or -not (Test-Path $rtProbe)) {
      Skip '运行期层符号探针（缺 python 或探针脚本）'
    } elseif (-not (Test-Path $realDll)) {
      Skip '运行期层符号探针（bin 里没有 amdhip57.dll，跑 verify-runtime.ps1 会自动就位）'
    } else {
      & $Python $rtProbe --dll $rtDll --real $realDll --skip-gpu 2>&1 | Select-Object -Last 1
      if ($LASTEXITCODE -eq 0) { Pass '运行期层符号探针（-Full 模式，跳过 GPU 校验）' }
      else { Fail "运行期层符号探针失败（退出码 $LASTEXITCODE）" }
    }
  }
}

# --- 垫片必须能在没有 perl 的情况下跑起来
# 这一步会真的调用 clang++，所以必须有 SDK；-SkipSdk 或无 SDK 时降级为 SKIP
if (-not $sdkOk) {
  Skip 'hipcc 垫片实跑（没有 SDK，无法调用 clang++）'
  Skip 'hipconfig 垫片实跑（同上）'
} else {
  $hipccOut = cmd /c "`"$CompatDir\bin\hipcc-compat.bat`" --version" 2>&1 | Out-String
  $clangLine = ($hipccOut -split "`r?`n" | Where-Object { $_.Trim() } | Select-Object -First 1)
  if ($hipccOut -match 'clang version') { Pass "hipcc 垫片可用：$clangLine" } else { Fail "hipcc 垫片跑不起来：$($hipccOut.Trim())" }

  $hipcfg = cmd /c "`"$CompatDir\bin\hipconfig-compat.bat`" --platform" 2>&1 | Out-String
  if ($hipcfg.Trim() -eq 'amd') { Pass 'hipconfig 垫片可用：--platform = amd' } else { Fail "hipconfig 垫片异常：$($hipcfg.Trim())" }
}

# 批处理必须 CRLF，否则 cmd 解析会错行（踩过一次）
foreach ($bat2 in @('bin\hipcc-compat.bat', 'bin\hipconfig-compat.bat')) {
  $p = Join-Path $CompatDir $bat2
  if (Test-Path $p) {
    $bytes = [IO.File]::ReadAllBytes($p)
    $lf = 0; for ($i = 0; $i -lt $bytes.Length; $i++) { if ($bytes[$i] -eq 10) { $lf++ } }
    $crlf = 0; for ($i = 1; $i -lt $bytes.Length; $i++) { if ($bytes[$i] -eq 10 -and $bytes[$i - 1] -eq 13) { $crlf++ } }
    if ($lf -ne $crlf) { Fail "$bat2 不是纯 CRLF 换行（LF=$lf CRLF=$crlf），cmd 会解析出错" } else { Pass "$bat2 换行为 CRLF" }
  }
}
$hipccBat = Join-Path $CompatDir 'bin\hipcc-compat.bat'
if (Test-Path $hipccBat) {
  $pyExe = [regex]::Match((Get-Content $hipccBat -Raw), '[A-Za-z]:\\[^"\r\n]*python\.exe').Value
  if (-not $pyExe) { Fail 'hipcc-compat.bat 里没有 python 解释器路径' }
  elseif (Test-Path $pyExe) { Pass "垫片用的 python 存在：$pyExe" }
  elseif ($SkipSdk) { Skip "垫片里的 python 路径（$pyExe）在本机不存在 —— -SkipSdk 模式不判失败，换机器时需改 hipcc-compat.bat" }
  else { Fail "垫片里的 python 路径不存在：$pyExe" }
}

# 层根目录不该有临时文件（t0.cpp 这类）——会被 -I 顺序带进 TU 列表之外，纯属噪声
$stray = @(Get-ChildItem $CompatDir -File -Include *.cpp, *.c, *.h -ErrorAction SilentlyContinue)
if ($stray) { Warn ("层根目录有杂物文件：" + (($stray | ForEach-Object { $_.Name }) -join ', ')) } else { Pass '层根目录干净（无临时 .c/.cpp/.h）' }

# ---------------------------------------------------------------- 3. 源码树状态
Section '3. 源码树状态与补丁'

if (-not $SrcDir) { Skip '源码树检查（未指定 -SrcDir，只验层）' }
elseif (Test-Path $SrcDir) {
  $head = (& git -C $SrcDir rev-parse --short HEAD 2>$null)
  $tag = (& git -C $SrcDir describe --tags --always 2>$null)
  if (-not $head) { "  INFO  HEAD = (无提交，或不是 git 仓库)  路径=$SrcDir" }
  else { "  INFO  HEAD = $head ($tag)" }

  # hipify 是否已经跑过：这决定 overrides/ 有没有落点
  $hipCount = 0
  foreach ($d in 'aten\src\ATen\hip', 'aten\src\ATen\native\hip', 'c10\hip') {
    $p = Join-Path $SrcDir $d
    if (Test-Path $p) { $hipCount += (Get-ChildItem $p -Recurse -File -ErrorAction SilentlyContinue | Measure-Object).Count }
  }
  if ($hipCount -gt 100) { Pass "hipify 产物存在：$hipCount 个 .hip/.cpp/.h" }
  elseif ($hipCount -gt 0) { Warn "hipify 产物只有 $hipCount 个文件，像是没跑完" }
  else { Warn "源码树里没有 aten/src/ATen/hip、native/hip、c10/hip —— 还没跑 hipify（overrides 无处落位，configure 会直接失败）" }

  # 源码补丁：两种模式
  #   -SeriesDir（默认）：补丁目录里每份 .patch 都必须处于"已打"状态
  #   -Branch <ref>     ：分支每个提交改的源文件，其 hipify 产物必须与树里那份逐字节一致
  $SeriesName = Split-Path $SeriesDir -Leaf
  if ($Branch) {
    $base = $null
    $blPath = Join-Path $SeriesDir 'baseline.txt'
    if (Test-Path -LiteralPath $blPath) {
      $base = [regex]::Match((Get-Content -LiteralPath $blPath -Raw), 'commit:\s*([0-9a-fA-F]{7,40})').Groups[1].Value
    }
    if (-not $base) { Fail "读不到基线 commit（$blPath 里应有 'commit: <sha>'）—— -Branch 模式无法界定改动范围" }
    else {
      $tip = (& git -C $RepoDir rev-parse --verify "$Branch^{commit}" 2>$null)
      if (-not $tip) { Fail "fork 仓库里没有分支 $Branch（-RepoDir=$RepoDir）" }
      else {
        $nCommit = (& git -C $RepoDir rev-list --count "$base..$Branch" 2>$null)
        Pass ("分支 {0} = {1}，相对基线 {2} 共 {3} 个提交" -f $Branch, $tip.Substring(0, 7), $base.Substring(0, 7), $nCommit)

        $changed = @(& git -C $RepoDir diff --name-only "$base..$Branch" 2>$null | Where-Object { $_ })
        if ($changed.Count -eq 0) { Fail "分支与基线没有差异" }

        # 分支里不该出现 hipify 产物：那些路径由 tools/amd_build/build_amd.py 现生成
        $hipInBranch = @($changed | Where-Object { $_ -match '^aten/src/ATen/hip/|^aten/src/ATen/native/hip/|^c10/hip/' })
        if ($hipInBranch.Count -gt 0) { Fail ("分支里提交了 hipify 产物（这些路径应现生成）：" + ($hipInBranch -join ', ')) }
        else { Pass '分支只改源侧文件，hipify 产物没有入库' }

        $okCount = 0; $mismatch = @(); $noTree = @(); $hipFail = @()
        foreach ($rel in $changed) {
          if (-not (Test-Path -LiteralPath (Join-Path $RepoDir ($rel -replace '/', '\')))) { $noTree += $rel; continue }
          $prod = Get-Hipified $rel
          if (-not $prod) { $hipFail += $rel; continue }
          $treeFile = Join-Path $SrcDir ($prod.RelPath -replace '/', '\')
          if (-not (Test-Path -LiteralPath $treeFile)) { $noTree += "$rel → $($prod.RelPath)"; continue }
          $ns = (& git diff --no-index --ignore-cr-at-eol --numstat -- $prod.File $treeFile 2>$null) -join ''
          if ([string]::IsNullOrWhiteSpace($ns)) { $okCount++ }
          else { $mismatch += "$rel → $($prod.RelPath)" }
          Remove-Item -LiteralPath $prod.File -Force -ErrorAction SilentlyContinue
        }
        if ($hipFail.Count -gt 0) { Fail ("hipify 跑不动这些文件：" + ($hipFail -join ', ')) }
        if ($mismatch.Count -gt 0) { Fail ("分支的 hipify 产物与树里那份不一致（分支改完没重跑 build_amd.py？）：`n        " + ($mismatch -join "`n        ")) }
        if ($noTree.Count -gt 0) { Fail ("树里找不到对应产物（树没跑 hipify 或分支改了树里不存在的文件）：`n        " + ($noTree -join "`n        ")) }
        if ($hipFail.Count -eq 0 -and $mismatch.Count -eq 0 -and $noTree.Count -eq 0) {
          Pass ("分支 {0} 个文件改动，hipify 产物与树逐字节一致（等价于补丁已全部生效）" -f $okCount)
        }
      }
    }
  }
  else {
    $series = @(Get-ChildItem -LiteralPath $SeriesDir -Filter *.patch -ErrorAction SilentlyContinue | Sort-Object Name)
    if ($series.Count -eq 0) { Fail "补丁目录里没有 .patch：$SeriesDir" }
    $notApplied = @(); $unknown = @()
    foreach ($sp in $series) {
      $applied = (Invoke-Git @('-C', $SrcDir, 'apply', '--check', '-R', $sp.FullName)) -eq 0
      if (-not $applied) {
        $canApply = (Invoke-Git @('-C', $SrcDir, 'apply', '--check', $sp.FullName)) -eq 0
        if ($canApply) { $notApplied += $sp.Name } else { $unknown += $sp.Name }
      }
    }
    if ($unknown.Count -gt 0) { Fail ("以下补丁既打不上也不吻合（树不是基线 + 补丁集）：{0}" -f ($unknown -join ', ')) }
    elseif ($notApplied.Count -gt 0) { Fail ("补丁还没打：{0}（先跑 patches\apply-torch210-patches.ps1 -Series $SeriesName）" -f ($notApplied -join ', ')) }
    else { Pass ("源码补丁 {0} 个全部已应用（基线见 $SeriesName\baseline.txt）" -f $series.Count) }
  }

  # overrides：清单里的文件必须在位且哈希等于清单（清单已清空，只剩兜底）
  $manPath = Join-Path $CompatDir 'patches\overrides\MANIFEST.sha256'
  if ((Test-Path $manPath) -and $hipCount -gt 100) {
    $bad = @(); $absent = @(); $ok = 0
    $list = @()
    foreach ($line in [IO.File]::ReadAllLines($manPath)) {
      if ([string]::IsNullOrWhiteSpace($line)) { continue }
      $parts = $line -split '\s+', 2
      $sha = $parts[0]; $rel = $parts[1].Trim()
      $list += $rel
      $dst = Join-Path $SrcDir ([IO.Path]::Combine($rel.Split('/')))
      if (-not (Test-Path -LiteralPath $dst)) { $absent += $rel; continue }
      if ((Get-FileHash -LiteralPath $dst -Algorithm SHA256).Hash.ToLower() -eq $sha) { $ok++ } else { $bad += $rel }
    }
    if ($absent.Count -or $bad.Count) {
      Fail ("overrides 未对齐：一致 $ok，内容不同 $(@($bad).Count)，缺失 $(@($absent).Count)。先跑 patches\apply-torch210-patches.ps1")
      $bad | Select-Object -First 5 | ForEach-Object { "        - 内容不同：$_" }
      $absent | Select-Object -First 5 | ForEach-Object { "        - 缺失：$_" }
    } else { Pass ("overrides {0} 个文件全部落位且哈希一致" -f $list.Count) }
  } elseif (-not (Test-Path $manPath)) { Pass '没有 overrides（改动全在 series + 兼容层里，.hip 由 hipify 现生成）' }
  else { Skip 'overrides 校验（源码树还没 hipify）' }
} else { Fail "源码树不存在：$SrcDir" }

# ---------------------------------------------------------------- 4. 构建树一致性
Section '4. 构建树一致性'

if (-not $BuildDir) {
  Skip '构建树检查（未指定 -BuildDir）'
} elseif (-not (Test-Path $BuildDir)) {
  Skip "构建树不存在：$BuildDir（还没 configure，本轮跳过构建树检查）"
} else {
  $ninja = Join-Path $BuildDir 'build.ninja'
  $cmakeCachePath = Join-Path $BuildDir 'CMakeCache.txt'
  $compatDirInCache = ''
  if (Test-Path $cmakeCachePath) {
    $line = Select-String -Path $cmakeCachePath -Pattern '^ROCM_COMPAT_DIR:'
    if ($line) { $compatDirInCache = ($line.Line -split '=', 2)[1] }
    $head = Get-Content $cmakeCachePath -TotalCount 1
    if ($head -and $head.Trim() -notmatch '^(#|[A-Za-z_].*:)') { Fail "CMakeCache.txt 内容不是 CMake 缓存（首行：$($head.Trim().Substring(0, [Math]::Min(60, $head.Trim().Length))))，需要重新 configure" }
  }
  # 构建树里记的是 configure 当时的路径。层目录被改名（旧名留 junction）时，
  # 两边字符串不同但指向同一物理目录 —— 这种情况要判 PASS，否则改名就必然误报。
  $treeLeaf = if ($compatDirInCache) { Split-Path ($compatDirInCache -replace '/', '\') -Leaf } else { $compatLeaf }
  $compatInNinja = 0
  if (Test-Path $ninja) {
    $probe = if ($compatDirInCache) { $compatDirInCache } else { $compatLeaf }
    $compatInNinja = (Select-String -Path $ninja -Pattern $probe -SimpleMatch | Measure-Object).Count
  }
  $sameDir = (Get-RealDir $compatDirInCache) -eq (Get-RealDir $CompatDir)
  $renameNote = if ($compatDirInCache -and ($treeLeaf -ne $compatLeaf)) { "（构建树记的是旧名 $treeLeaf，与当前层是同一目录）" } else { '' }

  if ($compatDirInCache -and $compatInNinja -gt 0 -and $sameDir) {
    Pass "兼容层已接入构建：ROCM_COMPAT_DIR=$compatDirInCache，build.ninja 里出现 $compatInNinja 次$renameNote"
  } elseif ($compatDirInCache -and $compatInNinja -gt 0 -and -not $sameDir) {
    Fail "构建树指向另一个层目录（'$compatDirInCache' ≠ '$CompatDir'）：要改路径就得重新 configure"
  } elseif (-not $compatDirInCache -and $compatInNinja -eq 0) {
    Warn '当前构建树没带兼容层（ROCM_COMPAT_DIR 为空）：要全量生效需重新 configure'
  } else {
    Fail "构建树里兼容层状态自相矛盾：CMakeCache='$compatDirInCache'，build.ninja 命中=$compatInNinja（需要重新 configure）"
  }

  # 桩是否真的编进了目标（CMake target_sources 的落点）
  $stubObjs = @(Get-ChildItem $BuildDir -Recurse -Filter '*.obj' -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -match [regex]::Escape("$treeLeaf\src\") })
  if ($stubObjs.Count -ge 5) { Pass "桩对象已生成 $($stubObjs.Count) 个（CMake target_sources 生效）" }
  elseif ($stubObjs.Count -gt 0) { Warn "只找到 $($stubObjs.Count) 个桩对象，预期 ≥5" }
  else { Skip "桩对象（构建树里没有 $treeLeaf\src\*.obj，可能是还没编）" }

  # 手工注入应当为 0：桩必须走 CMake，不是塞 build.ninja
  if (Test-Path $ninja) {
    $handInjected = (Select-String -Path $ninja -Pattern '\.rsp' -SimpleMatch -ErrorAction SilentlyContinue | Measure-Object).Count
    if ($handInjected -eq 0) { Pass 'build.ninja 里没有手工注入的 .rsp' } else { Warn "build.ninja 里仍有 $handInjected 处 .rsp 引用（手工注入残留）" }
  }

  # ROCM_VERSION 是否被算错（LoadHIP 的 patch 段问题）
  if (Test-Path $ninja) {
    $rv = [regex]::Matches((Get-Content $ninja -Raw), '-DROCM_VERSION=(\d+)') | ForEach-Object { $_.Groups[1].Value } | Sort-Object -Unique
    if (-not $rv) { Warn 'build.ninja 里找不到 -DROCM_VERSION' }
    elseif ($rv | Where-Object { [int]$_ -lt 60000 }) { Pass "ROCM_VERSION 合理：$($rv -join ',')" }
    else { Warn "ROCM_VERSION 仍是算错的值（$($rv -join ',')，5.7 应为 50700）：靠兼容层兜底" }
  }

  # HIPCC 调用是否都指向垫片，且没有 .bat.bat
  $objCmakes = Get-ChildItem $BuildDir -Recurse -Filter '*.obj.cmake' -ErrorAction SilentlyContinue
  if ($objCmakes) {
    $onePass = $objCmakes | Select-String -Pattern '\.bat\.bat|set\(HIP_HIPCC_EXECUTABLE\s+"([^"]+)"' -AllMatches
    $doubleBat = @($onePass | Where-Object { $_.Line -match 'hipcc\.bat\.bat' })
    if ($doubleBat.Count -eq 0) { Pass '没有 hipcc.bat.bat（FindHIP 双 .bat bug 已规避）' }
    else { Fail "$($doubleBat.Count) 个 obj.cmake 仍写着 hipcc.bat.bat（指向不存在的文件，这些 TU 一旦重编必失败）：跑层里的 repair-hipcc.ps1 -BuildDir <构建树> 修" }

    $targets = @($onePass | ForEach-Object { $_.Matches | Where-Object { $_.Groups[1].Success } | ForEach-Object { $_.Groups[1].Value } } | Sort-Object -Unique)
    if ($targets.Count -eq 0) { Warn '没找到 HIPCC 可执行文件声明（可能还没 configure）' }
    elseif ($targets.Count -eq 1 -and $targets[0] -match 'hipcc-compat\.bat$') { Pass "HIPCC 指向垫片：$($targets[0])（$($objCmakes.Count) 个对象，$($onePass.Count) 处声明）" }
    else { Fail ("HIPCC 指向不一致：" + ($targets -join ' | ')) }
  }
}

# 已知在 5.7 上不存在的符号，必须落在 guard 里
$srcDirs = @(
  'aten\src\ATen\hip', 'aten\src\ATen\native\hip', 'c10\hip', 'torch\csrc\hip', 'torch\csrc\cuda',
  'aten\src\ATen\cuda\tunable', 'aten\src\ATen\miopen'
)
$srcFiles = @()
if ($SrcDir) {
  $srcFiles = foreach ($d in $srcDirs) {
  $p = Join-Path $SrcDir $d
  if (-not (Test-Path $p)) { continue }
  Get-ChildItem $p -Recurse -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Extension -in '.cpp', '.h', '.hip', '.cuh' } |
    ForEach-Object { $_.FullName }
  }
}
if (-not $srcFiles) {
  Skip ('guard 扫描（' + $(if ($SrcDir) { '源码树里没有 HIP 目录，先跑 hipify' } else { '未指定 -SrcDir' }) + '）')
} else {
  if ($IgnorePybindGuards) {
    $srcFiles = @($srcFiles | Where-Object { $_ -notmatch 'torch\\csrc\\cuda\\Module\.cpp$' })
    "  SKIP  pybind 属性绑定（-IgnorePybindGuards：torch/csrc/cuda/Module.cpp 由 hipify 整篇重写，未纳入补丁）"
  }
  $guarded = @(
    @{ Pattern = 'hipDeviceProp_t::uuid'; Guard = 'ROCM_COMPAT_HAS_PROP_UUID' },
    @{ Pattern = 'regsPerMultiprocessor'; Guard = 'ROCM_COMPAT_HAS_PROP_REGS' },
    @{ Pattern = 'maxBlocksPerMultiProcessor'; Guard = 'ROCM_COMPAT_HAS_PROP_REGS' },
    @{ Pattern = '__hip_bfloat16_raw'; Guard = 'ROCM_VERSION >= 60200' }
  )
  foreach ($g in $guarded) {
    $hits = @(Select-String -Path $srcFiles -Pattern $g.Pattern -SimpleMatch -ErrorAction SilentlyContinue)
    if ($hits.Count -eq 0) { Pass "$($g.Pattern) 未出现（无需 guard）"; continue }
    $unguarded = @()
    foreach ($grp in ($hits | Group-Object Path)) {
      $lines = Get-Content $grp.Name
      foreach ($hit in $grp.Group) {
        if ($lines[$hit.LineNumber - 1].Trim() -match '^(//|/\*|\*)') { continue }
        $ok = $false
        for ($i = [Math]::Max(0, $hit.LineNumber - 12); $i -lt [Math]::Min($lines.Count, $hit.LineNumber); $i++) {
          if ($lines[$i] -match [regex]::Escape($g.Guard) -or $lines[$i] -match 'ROCM_COMPAT_HAS_PROP' -or
              $lines[$i] -match 'TORCH_HIP_VERSION\s*>=' -or $lines[$i] -match 'HIP_VERSION_MAJOR\s*[><=]') { $ok = $true; break }
        }
        if (-not $ok) { $unguarded += "$($hit.Path.Replace($SrcDir + '\', '')):$($hit.LineNumber)" }
      }
    }
    if ($unguarded) { Fail ("$($g.Pattern) 有未加 guard 的用法：" + ($unguarded -join ', ')) } else { Pass "$($g.Pattern) 全部落在 guard 内（$($hits.Count) 处）" }
  }
}

# --offload-compress 必须被门控或由垫片丢弃
$dep = if ($SrcDir) { Join-Path $SrcDir 'cmake\Dependencies.cmake' } else { '' }
if (-not $dep) { Skip '--offload-compress 门控（未指定 -SrcDir）' }
elseif (Test-Path $dep) {
  $txt = Get-Content $dep -Raw
  if ($txt -match 'if\(HIP_VERSION_MAJOR GREATER_EQUAL 6\)\s*[\r\n]+\s*list\(APPEND HIP_HIPCC_FLAGS --offload-compress\)') {
    Pass '--offload-compress 已按 HIP_VERSION_MAJOR >= 6 门控'
  } elseif ($txt -match 'APPEND CMAKE_HIP_FLAGS[^)\r\n]*--offload-compress') {
    # 2.15 起走 CMake 原生 HIP 语言，没有 hipcc；这个开关由 clang 自己消费，
    # clang 19 原生支持，clang 17（5.7）不认 —— 由 compiler launcher 丢弃。
    Pass '--offload-compress 走 CMAKE_HIP_FLAGS（原生 HIP 语言，clang>=19 原生支持）'
  } elseif ($txt -match 'list\(APPEND HIP_HIPCC_FLAGS --offload-compress\)') {
    Warn '--offload-compress 仍无条件添加（靠 hipcc 垫片丢弃，建议同时改源码）'
  } else { Pass '--offload-compress 不存在' }
}

if ($Fast) {
  Section '结果'
  if ($script:Problems) { "失败："; $script:Problems | ForEach-Object { "  - $_" }; exit 1 }
  "全部静态检查通过" + $(if ($script:Complaints) { "（$($script:Complaints) 条提醒）" } else { '' }) + $(if ($script:Skips) { "，$($script:Skips) 项跳过" } else { '' })
  exit 0
}

# ---------------------------------------------------------------- 5/6. 语法与设备端编译
$vs = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat'
$canCompile = $isPS7 -and $BuildDir -and (Test-Path $BuildDir) -and (Test-Path $vs)
if (-not $canCompile) {
  Section '5/6. 语法与设备端编译'
  if (-not $isPS7) { Skip "编译类检查（需要 PowerShell 7 及以上，当前 $($PSVersionTable.PSVersion)：用 pwsh 跑，或只跑 -Fast）" }
  elseif (-not $BuildDir) { Skip '编译类检查（未指定 -BuildDir）' }
  elseif (-not (Test-Path $BuildDir)) { Skip "编译类检查（构建树不存在：$BuildDir）" }
  else { Skip "编译类检查（找不到 $vs：本机没有 VS 2022 BuildTools）" }
} else {
$dump = cmd /c "call `"$vs`" x64 >nul && set"
foreach ($line in $dump) {
  if ($line -match '^([^=]+)=(.*)$') {
    $k = $matches[1]; $v = $matches[2]
    if ($k -notmatch '^(PSModulePath|PROMPT)$') { Set-Item -Path "env:$k" -Value $v }
  }
}

$layerStamp = Get-LayerStamp
$cache = Load-Cache

Section '5. 宿主 HIP TU 语法检查（-fsyntax-only）'
$ccPath = Join-Path $BuildDir 'compile_commands.json'
if (-not (Test-Path $ccPath)) { Skip "没有 $ccPath（先 configure 才能做宿主语法检查）" }
else {
  $cc = Get-Content $ccPath -Raw | ConvertFrom-Json
# 路径分隔符两种都认：CMake 的 compile_commands.json 用 /，旧树里可能混反斜杠
  $hipDirs = '[\\/]ATen[\\/]hip[\\/]|[\\/]native[\\/]hip[\\/]|[\\/]c10[\\/]hip[\\/]|[\\/]ATen[\\/]miopen[\\/]|[\\/]torch[\\/]csrc[\\/]hip[\\/]|[\\/]torch[\\/]csrc[\\/]cuda[\\/]'
  # 2.10：hipcc 垫片把宿主侧交给 clang-cl，命令里有 /Fo -TP，能整套 /FI 预包含跑语法检查。
  # 2.15：CMake 原生 HIP 语言，命令里是 clang++（GNU 前端），-include 与 /FI 不是一套，
  #       且这些 TU 本来就要进第 6 节做真实编译，语法检查没有额外信息量。
  # 判别用命令行特征，不认 exe 文件名：6.1 的 clang++ 在 compile_commands.json 里
  # 写成了 8.3 短名 CLANG_~1.EXE，按名字匹配会漏。
  $hipEntries  = @($cc | Where-Object { $_.file -match $hipDirs })
  $msvcEntries = @($hipEntries | Where-Object { $_.command -match 'clang-cl' -or $_.command -match '\s/TP' })
  $gnuEntries  = @($hipEntries | Where-Object { $_.command -notmatch 'clang-cl' -and $_.command -notmatch '\s/TP' })
  $entries = $msvcEntries
  if ($entries.Count -eq 0 -and $gnuEntries.Count -gt 0) {
    Skip "宿主语法检查（构建树用 clang++ 原生 HIP 语言，$($gnuEntries.Count) 个 HIP 目录 TU 由第 6 节实编覆盖）"
  } else {
  "  INFO  候选 $($entries.Count) 个 TU，缓存命中后只编变化的"

  $jobs = foreach ($e in $entries) {
    $c = $e.command -replace '\s/Fo\S+', '' -replace '\s/Fd\S+', '' -replace '\s/showIncludes', ''
    $c = $c -replace '(?i)(-TP)', ('$1 -fsyntax-only -Wno-enum-constexpr-conversion -I' + $CompatDir + '\include /FI' + $CompatDir + '\include\rocm-compat\umbrella.h')
    $c = $c -replace '\s-c\s+--', ''
    $key = 'host|' + $e.file + '|' + $layerStamp + '|' + (StrHash ($c -replace '\s+', ' '))
    [pscustomobject]@{ File = $e.file; Cmd = $c; Key = $key }
  }

  $todo = $jobs | Where-Object { -not $cache.ContainsKey($_.Key) }
  "  INFO  需要实编 $($todo.Count) 个（其余走缓存）"

  if ($todo.Count -gt 0) {
    $new = $todo | ForEach-Object -Parallel {
      $j = $_
      $out = cmd /c $j.Cmd 2>&1
      $first = $out | Where-Object { $_ -match ': error' } | Select-Object -First 1
      $status = if ($first) { 'ERR' } else { 'OK' }
      [pscustomobject]@{ Key = $j.Key; File = $j.File; Status = $status; Detail = ($first -replace '^\s+', '') }
    } -ThrottleLimit $Throttle
    foreach ($r in $new) { $cache[$r.Key] = @{ Status = $r.Status; Detail = $r.Detail } }
    Save-Cache $cache
  }

  $bad = $jobs | Where-Object { $cache[$_.Key].Status -eq 'ERR' }
  if ($bad) {
    Fail "宿主语法检查失败 $($bad.Count)/$($jobs.Count)"
    $bad | Select-Object -First 10 | ForEach-Object { "        - " + $_.File.Replace($SrcDir + '\', '') + " :: " + $cache[$_.Key].Detail }
  } else { Pass "宿主语法检查全部通过（$($jobs.Count)/$($jobs.Count)）" }
  }
}

Section '6. 设备端 .hip 对象抽样编译'
$samples = @(
  'cub-RadixSortPairs-int32-1.hip.obj',
  'int4mm.hip.obj',
  'BinaryDivTrueKernel.hip.obj',
  'ActivationSiluKernel.hip.obj',
  'AbsKernel.hip.obj',
  'bessel_j0.hip.obj',
  'AmpKernels.hip.obj'
)
$ninjaFile = Join-Path $BuildDir 'build.ninja'
$ninja = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
if (-not (Test-Path $ninjaFile)) { Skip "构建树里没有 build.ninja（还没 configure：$BuildDir）" }
elseif (-not (Test-Path $ninja)) { Skip "找不到 ninja：$ninja" }
else {
  # 2.15 用 CMake 原生 HIP 语言，生成器不再给每个对象留 *.hip.obj.cmake 单编脚本，
  # 目标直接从 build.ninja 的 HIP_COMPILER__ 规则里取，交回 ninja 编（增量由它自己判）。
  $allObj = @(Select-String -Path $ninjaFile -Pattern '^build (\S+\.hip\.obj): HIP_COMPILER__' |
    ForEach-Object { $_.Matches[0].Groups[1].Value })
  if ($allObj.Count -eq 0) { Skip '构建树里没有 HIP 编译规则（build.ninja 里 0 条 HIP_COMPILER__）' }
  else {
    "  INFO  构建树共 $($allObj.Count) 个 HIP 对象"
    if ($Full) { $pick = @($allObj | Select-Object -First $DeviceSample) }
    else {
      $pick = @($samples | ForEach-Object {
        $n = $_
        $allObj | Where-Object { $_ -like "*$n" } | Select-Object -First 1
      })
    }
    $pick = @($pick | Where-Object { $_ } | Select-Object -Unique)
    if (-not $Full -and $pick.Count -gt $DeviceSample) { $pick = @($pick | Select-Object -First $DeviceSample) }
    if ($pick.Count -eq 0) { Skip '抽样名一个都没命中 build.ninja' }
    else {
      "  INFO  本轮编 $($pick.Count) 个"
      $devOk = 0; $devTotal = 0
      foreach ($o in $pick) {
        $short = [IO.Path]::GetFileName($o)
        $key = 'dev|' + $o + '|' + $layerStamp
        $objPath = Join-Path $BuildDir $o
        $devTotal++
        if ($cache.ContainsKey($key) -and -not $Recompile -and (Test-Path -LiteralPath $objPath)) {
          if ($cache[$key].Status -eq 'OK') { "  SKIP  $short（缓存 OK）"; $devOk++; continue }
          "  CACHE-FAIL  $short（上次失败）"
        }
        $sw = [Diagnostics.Stopwatch]::StartNew()
        $out = & $ninja -C $BuildDir -j $Throttle $o 2>&1
        $code = $LASTEXITCODE
        $logPath = Join-Path $BuildDir ('.verify-dev-' + $short + '.log')
        $out | Out-File -LiteralPath $logPath -Encoding utf8
        $size = ((Get-Item -LiteralPath $objPath -ErrorAction SilentlyContinue) | ForEach-Object { $_.Length })
        if ($code -eq 0 -and $size -gt 0) {
          $cache[$key] = @{ Status = 'OK'; Detail = '' }
          $devOk++
          "  PASS  $short  $([Math]::Round($sw.Elapsed.TotalMinutes, 2)) min  $([Math]::Round($size / 1MB, 1)) MB"
        } else {
          $err = ($out | Where-Object { $_ -match ': error' } | Select-Object -First 1) -replace '^\s+', ''
          $cache[$key] = @{ Status = 'ERR'; Detail = $err }
          Fail "$short 编译失败 :: $err（日志 $logPath）"
        }
      }
      Save-Cache $cache
      if ($devOk -eq $devTotal) { Pass "设备端抽样全部通过（$devOk/$devTotal）" }
    }
  }
}

}  # end of canCompile else

# ---------------------------------------------------------------- 结论
Section '结果'
if ($script:Problems) {
  "共 $($script:Problems.Count) 项失败："
  $script:Problems | ForEach-Object { "  - $_" }
  ""
  "先修这些问题再开编，能省掉整轮重编。"
  exit 1
}
"全部检查通过" + $(if ($script:Complaints) { "（$($script:Complaints) 条非阻塞提醒）" } else { '' }) + $(if ($script:Skips) { "，$($script:Skips) 项跳过" } else { '' }) + "，可以开编"
exit 0
