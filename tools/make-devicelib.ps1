<#
  make-devicelib.ps1 —— 为 clang（HIP 语言）准备 device lib 目录（.bc）

  为什么需要：本方案是「clang 19（ROCm 6.1 自带）+ ROCm 5.7 的库」。clang 找 device lib
  走 HIP_DEVICE_LIB_PATH，而 PyTorch 的 CMake 在 configure 阶段会把它写进 build.ninja。
  直接把 5.7 SDK 的 amdgcn/bitcode 指过去也行；单独拷一份的好处是构建脚本之间不互相踩
  （SDK 只读，且不同 experiment 可以各自固定一份）。

  实测：5.7 SDK 的 amdgcn/bitcode 与本脚本拷出来的目录逐文件一致（59 个 .bc，3.1 MB）。

  用法：
    pwsh -File tools\make-devicelib.ps1                       # 默认拷到 .\build\devlib
    pwsh -File tools\make-devicelib.ps1 -Dest D:\rocm57-devlib
    pwsh -File tools\make-devicelib.ps1 -RocmRoot 'C:\Program Files\AMD\ROCm\5.7'
#>
[CmdletBinding()]
param(
    [string]$RocmRoot = $(if ($env:HIP_PATH) { $env:HIP_PATH } else { 'C:\Program Files\AMD\ROCm\5.7' }),
    [string]$Dest = $(Join-Path $(if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }) '..\build\devlib')
)

$ErrorActionPreference = 'Stop'

$src = Join-Path $RocmRoot 'amdgcn\bitcode'
if (-not (Test-Path -LiteralPath $src)) { throw "找不到 device lib：$src（-RocmRoot 指错了？）" }

New-Item -ItemType Directory -Force -Path $Dest | Out-Null
$bc = @(Get-ChildItem -LiteralPath $src -File -Filter *.bc)
Copy-Item -LiteralPath $bc.FullName -Destination $Dest -Force

$total = [math]::Round(((Get-ChildItem -LiteralPath $Dest -File | Measure-Object Length -Sum).Sum / 1MB), 1)
Write-Host ("[ok] {0} 个 .bc / {1} MB -> {2}" -f $bc.Count, $total, (Resolve-Path -LiteralPath $Dest).Path) -ForegroundColor Green
Write-Host ("     configure 前设环境变量：set HIP_DEVICE_LIB_PATH={0}" -f ((Resolve-Path -LiteralPath $Dest).Path -replace '\\', '/')) -ForegroundColor DarkGray
