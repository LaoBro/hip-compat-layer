<#
  hipify-one.ps1 —— 对单个 .cu 跑 hipify，用来给"手改的 .hip"找对照基线

  为什么需要它：整树跑 hipify 要几分钟（要遍历 6 万多个文件），但只想知道某个 .cu
  会变成什么样子时，没必要。把目标文件单独放进一个临时目录再跑，是 0.0 秒——因为
  hipify 只遍历 project_directory。

  用法：
    # 只看差异（默认不写盘）：打印 .cu 的 hipify 产物与树里现有 .hip 的 diff 统计
    pwsh -File hipify-one.ps1 -Source aten/src/ATen/native/cuda/TensorTopK.cu -TorchRoot D:\TheRock-probe\torch210-amd

    # 把产物装回树里（LF/CRLF 跟随目标文件，mtime 置为当前时间以便触发重编）
    pwsh -File hipify-one.ps1 -Source aten/src/ATen/native/cuda/TensorTopK.cu -TorchRoot D:\TheRock-probe\torch210-amd -Write

    # 生成到指定位置
    pwsh -File hipify-one.ps1 -Source aten/src/ATen/native/cuda/TensorTopK.cu -OutFile D:\tmp\TensorTopK.hip
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Source,          # 源码树相对路径，.cu / .cuh
    [string]$TorchRoot = 'D:\TheRock-probe\torch210-amd',   # 用来定位 hipify（torch\utils）与目标 .hip
    [string]$OutFile,
    [string]$Python = 'C:\Users\Liu\AppData\Local\Programs\Python\Python311\python.exe',
    [switch]$Write
)

$ErrorActionPreference = 'Stop'

$srcAbs = Join-Path $TorchRoot ([IO.Path]::Combine($Source.Split('/')))
if (-not (Test-Path -LiteralPath $srcAbs)) { throw "源文件不存在：$srcAbs" }

# hipify 就在源码树里，必须用同一份（规则表随版本变）
$utils = Join-Path $TorchRoot 'torch\utils'
if (-not (Test-Path -LiteralPath (Join-Path $utils 'hipify\hipify_python.py'))) {
    throw "找不到 hipify：$utils\hipify\hipify_python.py"
}

$lab = Join-Path ([IO.Path]::GetTempPath()) ('hipify1-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
$in  = Join-Path $lab 'in'
$out = Join-Path $lab 'out'
New-Item -ItemType Directory -Force -Path (Split-Path -Parent (Join-Path $in ([IO.Path]::Combine($Source.Split('/'))))) | Out-Null
Copy-Item -LiteralPath $srcAbs -Destination (Join-Path $in ([IO.Path]::Combine($Source.Split('/'))))

$runner = Join-Path $lab 'run.py'
@"
import sys, time
sys.path.insert(0, r'$utils')
from hipify import hipify_python as hp
t = time.time()
hp.hipify(project_directory=r'$in', output_directory=r'$out', includes=['*'],
          show_detailed=False, show_progress=False)
print('elapsed=%.2fs' % (time.time() - t))
"@ | Set-Content -LiteralPath $runner -Encoding utf8

try {
    & $Python $runner
    if ($LASTEXITCODE -ne 0) { throw "hipify 执行失败（exit $LASTEXITCODE）" }

    $gen = @(Get-ChildItem -LiteralPath $out -Recurse -File |
             Where-Object { $_.Extension -in '.hip', '.cpp', '.h', '.cuh' })
    # out-of-place 模式下 hipify 会把原文件也复制一份，真正的产物是"路径变了"的那个
    if ($gen.Count -gt 1) {
        $gen = @($gen | Where-Object {
            $rel = $_.FullName.Substring($out.Length).TrimStart('\', '/') -replace '\\', '/'
            $rel -ne ($Source -replace '\\', '/')
        })
    }
    if ($gen.Count -ne 1) { throw "预期 1 个产物，实际 $($gen.Count) 个：$($gen.Name -join ', ')" }
    $genPath = $gen[0].FullName
    $rel = $genPath.Substring($out.Length).TrimStart('\', '/')

    Write-Host ("产物：{0}  {1} B / {2} 行" -f $rel, (Get-Item $genPath).Length, (Get-Content $genPath).Count) -ForegroundColor Cyan

    if ($OutFile) {
        Copy-Item -LiteralPath $genPath -Destination $OutFile -Force
        Write-Host "[ok] 已写出 $OutFile" -ForegroundColor Green
        return
    }

    # 与树里现有文件对照（有的树里那份是手改的，差异就是"手改量"）
    $treeFile = Join-Path $TorchRoot ([IO.Path]::Combine($rel.Split('/')))
    if (Test-Path -LiteralPath $treeFile) {
        $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        $ns = (& git diff --no-index --numstat -- $genPath $treeFile 2>$null) -join ''
        $ErrorActionPreference = $prev
        if ([string]::IsNullOrWhiteSpace($ns)) {
            Write-Host "[ok] 树里那份与 hipify 产物逐字节一致（没有手改）" -ForegroundColor Green
        } else {
            Write-Host ("[diff] 树里那份与 hipify 产物有差异：{0}" -f $ns.Trim()) -ForegroundColor Yellow
            Write-Host ("       看全文：git diff --no-index -- `"$genPath`" `"$treeFile`"") -ForegroundColor DarkGray
        }
        if ($Write) {
            # 行尾跟随目标文件：树是 CRLF 就给 CRLF，避免整文件被判为变更
            $dstBytes = [IO.File]::ReadAllBytes($treeFile)
            $dstCrlf = $false
            for ($i = 0; $i -lt [Math]::Min($dstBytes.Length - 1, 4096); $i++) {
                if ($dstBytes[$i] -eq 13 -and $dstBytes[$i + 1] -eq 10) { $dstCrlf = $true; break }
            }
            $text = [IO.File]::ReadAllText($genPath) -replace "`r`n", "`n"
            if ($dstCrlf) { $text = $text -replace "`n", "`r`n" }
            [IO.File]::WriteAllText($treeFile, $text, (New-Object System.Text.UTF8Encoding($false)))
            (Get-Item -LiteralPath $treeFile).LastWriteTime = (Get-Date)
            Write-Host "[ok] 已装回 $treeFile（mtime 置为当前时间，下一次 ninja 会重编该 TU）" -ForegroundColor Green
        }
    } else {
        Write-Host ("[info] 树里没有 {0}（首次生成）" -f $rel) -ForegroundColor DarkGray
    }
}
finally {
    Remove-Item -Recurse -Force $lab -ErrorAction SilentlyContinue
}
