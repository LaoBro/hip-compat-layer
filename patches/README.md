# 源码侧改动（非兼容层部分）

兼容层 `rocm-compat/` 管的是**头文件、枚举、缺失的库符号**，它可以整体拷走、与 torch 版本无关。
这里放的是另一半：**必须落在 PyTorch 源码树里**的改动。没有这些，`torch_hip.dll` 编不出来或跑不起来。

两套补丁并列：`series/` 给 2.10（5 只），`series215/` 给 2.15（12 只，见其 `README.md`）。
本文以下内容主要讲 2.10 那套；2.15 的取舍与踩坑在 `series215/README.md`。

```
patches/
├── baseline.txt                    # 基线 commit + fork 分支（补丁集的唯一坐标）
├── series/                         # 2.10 的源码补丁，git format-patch 导出，按序号 git apply
│   ├── 0001-cmake-configure-*.patch
│   ├── 0002-topk-*.patch
│   ├── 0003-c10-attach-rocm-compat-layer-to-c10_hip-*.patch
│   ├── 0004-KernelUtils-build-__half2-*.patch
│   └── 0005-CUDAHooks-compiledWithMIOpen-*.patch
├── series215/                      # 2.15 的 12 只补丁（0001…0012），说明见其 README.md
├── sync-from-fork.ps1              # 从 fork 分支重新导出 series（两边不许手工对齐）
├── hipify-one.ps1                  # 单文件秒级 hipify（-OutFile 落盘 / -Write 装回树）
├── apply-torch210-patches.ps1      # 应用 / 校验（幂等，两个 series 共用，靠 -Series 指定）
├── gen-solver-shim.py              # 生成 r507/solver.h 的 enum 转型重载
├── gen-hipfile-patches.py          # 为 .hip 产物重新生成 0006 / 0007（TORCH_ROOT / PATCH_OUT）
└── README.md
```

## 怎么用

```powershell
git clone --branch release/2.10 https://github.com/ROCm/pytorch <torch 树>
# 跑 hipify，产出 aten/src/ATen/hip、c10/hip 等

cd <兼容层>\patches
.\apply-torch210-patches.ps1 -Verify     # 先看会改什么
.\apply-torch210-patches.ps1             # 应用（重复执行无副作用）
```

configure 与编译用 fork 里的参数化脚本（`LaoBro/pytorch` 的 `tools/hip57-win/configure.cmd` /
`build.cmd`），必须带 `-DROCM_COMPAT_DIR=<本目录>`；脚本变量表见该目录 `README.md`。
2.10 当年用的是探针期的一次性脚本（未入库），上面这套是按 2.15 实测的，2.10 上未逐条复测。

## 一条判据：这个文件在 ROCm/pytorch 的 git 里存在吗

| 存在？ | 做法 |
|---|---|
| 存在（`cmake/*.cmake`、`c10/CMakeLists.txt`、`cuda/*.cu`、`cuda/*.cuh`…） | 改**源文件**，进 `series/`；`.hip` 由 hipify 现生成 |
| 不存在（只存在于 hipify 输出树） | 说明它一定有源头——先找源头；找不到才允许整文件覆盖 |

**本目录现在没有 `overrides/`。** 曾经的 10 个整文件覆盖全部消掉了：5 个是纯产物（见下），
1 个是 TDR 根因（`TensorTopK.hip`），剩下 4 个里 2 个进了兼容层、2 个改成源文件补丁。

## `series/` 清单（5 个）

| 补丁 | 动到的源文件 | 解决什么 |
|---|---|---|
| `0001-cmake-configure-HIP-5.7-Windows` | `aten/src/ATen/CMakeLists.txt`、`caffe2/CMakeLists.txt`、`cmake/Dependencies.cmake`、`cmake/public/LoadHIP.cmake`、`torch/CMakeLists.txt` | MIOpen 只在 `USE_MIOPEN` 时进源列表、`--offload-compress` 按 HIP 6 门控、`ROCM_VERSION_DEV_INT` 别把构建号当 patch、hipblaslt 移出链接、接入兼容层 |
| `0002-topk-...maxBlocksPerMultiProcessor` | `aten/src/ATen/native/cuda/TensorTopK.cu` | 5.7 的 `hipDeviceProp_t` 没有 `maxBlocksPerMultiProcessor`，用 `regsPerMultiprocessor / 每线程寄存器 × warp 上限` 折算（`ROCM_COMPAT_HAS_PROP_REGS` 门控） |
| `0003-c10-attach-rocm-compat-layer-to-c10_hip` | `c10/CMakeLists.txt` | 给 `c10_hip` 也挂上兼容层（此前只有 `torch_hip`/`torch_python` 挂），于是 `hipStreamWaitEvent(stream,event)` 的两参重载在 c10 里生效 |
| `0004-KernelUtils-...__half2` | `aten/src/ATen/native/cuda/KernelUtils.cuh` | 5.7 的 `__half2` 是 `union{unsigned short x, y}`，`x/y` 不能直接赋 `__half`；改用 `__half2(a, b)` 构造（CUDA 也支持） |
| `0005-CUDAHooks-compiledWithMIOpen` | `aten/src/ATen/cuda/detail/CUDAHooks.cpp` | 上游写死 `return AT_ROCM_ENABLED()`，忽略 `USE_MIOPEN`，`USE_MIOPEN=OFF` 的构建仍把 conv/BN 路由到不存在的 `at::miopen_*` |

## 那 4 个是怎么归位的（2026-12-04）

| 原 override | 手改量 | 归位方式 |
|---|---|---|
| `aten/src/ATen/hip/HIPBlas.cpp` | 56 处 `hipComplex` → `hipblasComplex` | **进层**：`umbrella.h` 加 `#include <hip/hip_complex.h>`，5.7 的 `hipComplex` 就在那里（`amd_detail/amd_hip_complex.h:279`）。源码零改动 |
| `c10/hip/HIPMallocAsyncAllocator.cpp` | 2 处 `hipStreamWaitEvent` 补 `, 0` | **进层**：层里 `r507/stream.h` 本来就有两参重载，只是 `c10_hip` 没挂层。挂上就够，源码零改动 |
| `aten/src/ATen/native/hip/KernelUtils.cuh` | 2 处 `__half2` 赋值 + 注释 | 只能改源码：是函数体语义，层补不出来 → `0004` |
| `aten/src/ATen/hip/detail/HIPHooks.cpp` | 8 行 `#ifdef USE_MIOPEN` | 只能改源码：是函数体语义，且与 HIP 版本无关 → `0005` |

判断方法（可复现）：`hipify-one.ps1` 把"源文件 hipify 出来的样子"落盘，再与树里的文件 `git diff --no-index`。
差异如果是**类型名/调用参数**这一类，先想层能不能补；差异在**函数体/控制流**里，就只能改源文件。

## 已经删掉的 5 个（因为它们根本不是改动）

`HIPSparseBlas.cpp`、`HIPEvent.h`、`HIPDataType.h`、`Module.cpp`、`Macros.h` 逐个与 `hipify(上游源)` 比对后是
**逐字节一致**——它们从来不是"我们改的东西"，只是把 hipify 的产出抄进仓库。删掉之后什么都不用做：跑完 hipify 它们自己就长这样。

## TensorTopK 为什么从 overrides 搬走了

之前 `aten/src/ATen/native/hip/TensorTopK.hip` 是一份**整体替换**的文件，也是那次整机 TDR 的根因：

- 覆盖用的那份 `.hip` 是**旧版 `.cu` 的 hipify 产物**，只有通用（`#ifndef USE_ROCM`）实现、`smem[32]`；
- 而 `cuda/TensorTopK.cu` 早有 ROCm 专用 sbtopk（`reserveWarpSpace` + warp 级压缩 + `smem[256]`）；
- 通用实现配上新版 `countRadixAggregateCounts`（要 2×32×4=256 个 int）→ 越界写 shared → 内核不收敛 → 整机 TDR；
- 更糟的是**看不出来**：文件哈希只能证明"没被人动过"，证明不了"它和源文件一致"，于是我们花了几个小时怀疑上游。

现在这条改动只做一件事：`cuda/TensorTopK.cu` 里给 `maxBlocksPerMultiProcessor` 加 5.7 折算，
由 hipify 产出 `hip/TensorTopK.hip`（1103 行，带 ROCm 双分支，和上游 Linux 构建同一份代码）。

## 注意

- **顺序必须是 `hipify → apply`**：先打下 `series`，再让 hipify 从改好的 `cuda/` 源生成 `.hip`。
- `series` 的真相源是 `LaoBro/pytorch` 的 `hip57-win/2.10` 分支，不是本目录。改了分支要跑 `sync-from-fork.ps1`，
  `-Check` 模式只校验不写盘（CI 用它防止两边分叉）。
- 兼容层与这里的改动是配套的：`ROCM_COMPAT_HAS_PROP_UUID/REGS` 由 `include/rocm-compat/umbrella.h` 提供，缺了它 guard 会退化成"属性全关"。
- 下一个候选上游反馈：`0005` 的 `compiledWithMIOpen()` 是**版本无关的真 bug**（Linux 上 `USE_MIOPEN=OFF` 同样中招），可以单独提 PR。

## 复现单个文件的 hipify 产物

```powershell
# 只把要看的源文件放进临时目录再跑 hipify，秒级完成（整树跑要几分钟）
pwsh -File patches/hipify-one.ps1 -Source aten/src/ATen/cuda/CUDABlas.cpp -TorchRoot <torch 树> -OutFile $env:TEMP\gen_HIPBlas.cpp
# 装回树里（同时把 mtime 刷成当前时间，下一次 ninja 会重编该 TU）
pwsh -File patches/hipify-one.ps1 -Source aten/src/ATen/cuda/CUDABlas.cpp -TorchRoot <torch 树> -Write
```
