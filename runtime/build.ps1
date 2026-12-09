# 构建运行期 ABI 兼容层：一次编译，产出三个可部署文件名（同一份二进制）。
#   bin\amdhip64_compat.dll  本层原件
#   bin\amdhip64_6.dll       给按 ROCm 6.x 命名找库的调用方覆盖用
#   bin\amdhip64_7.dll       给按 ROCm 7.x 命名找库的调用方覆盖用
# 注意：/utf-8 必须带。源码里有中文注释，MSVC 在 GBK 代码页下会吞行，报一片语法错误。
[CmdletBinding()]
param(
    [string]$OutDir = (Join-Path $PSScriptRoot 'bin'),
    [string]$VsDevCmd = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
)

$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $VsDevCmd)) { throw "找不到 vcvars64.bat：$VsDevCmd" }
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'src\forwarders.h'))) {
    throw '缺少 src\forwarders.h，先跑：python gen-forwarders.py'
}

New-Item -ItemType Directory -Force -Path $OutDir, (Join-Path $OutDir 'obj') | Out-Null

# 全部用相对路径且不加引号：/Fo 目录以反斜杠结尾，套引号会被 cmd 当转义吃掉。
$line = 'call "{0}" >nul && cd /d "{1}" && cl /nologo /O2 /EHsc /std:c++17 /utf-8 /LD src\hip57_runtime_shim.cpp /Fobin\obj\ /Febin\amdhip64_compat.dll /link /IMPLIB:bin\amdhip64_compat.lib' -f $VsDevCmd, $PSScriptRoot
& cmd /c $line
if ($LASTEXITCODE -ne 0) { throw "编译失败，退出码 $LASTEXITCODE" }

$dll = Join-Path $OutDir 'amdhip64_compat.dll'

foreach ($name in 'amdhip64_6.dll', 'amdhip64_7.dll') {
    Copy-Item -LiteralPath $dll -Destination (Join-Path $OutDir $name) -Force
}

Get-ChildItem -LiteralPath $OutDir -Filter 'amdhip64*.dll' |
    Select-Object Name, @{n = 'KB'; e = { [math]::Round($_.Length / 1KB, 1) } } |
    Format-Table -AutoSize
Write-Host 'BUILD_OK'
