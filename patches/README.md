# torch 2.10.0 源码侧改动（非兼容层部分）

兼容层 `rocm-compat/` 管的是**头文件、枚举、缺失的库符号**，它可以整体拷走、与 torch 版本无关。
这里放的是另一半：**必须落在 PyTorch 源码树里**的改动。没有这些，`torch_hip.dll` 编不出来或跑不起来。

```
patches/
├── baseline.txt                    # 基线 commit + fork 分支（补丁集的唯一坐标）
├── series/                         # 源码补丁，git format-patch 导出，按序号 git apply
│   ├── 0001-cmake-configure-*.patch
│   └── 0002-topk-*.patch
├── overrides/                      # hipify 生成树（hip/）里的文件，整文件覆盖
│   ├── MANIFEST.sha256
│   └── <按源码树相对路径存放>
├── sync-from-fork.ps1              # 从 fork 分支重新导出 series（两边不许手工对齐）
├── apply-torch210-patches.ps1      # 应用 / 校验（幂等）
└── README.md
```

## 怎么用

```powershell
git clone --branch release/2.10 https://github.com/ROCm/pytorch D:\TheRock-probe\torch210
# 跑 hipify，产出 aten/src/ATen/hip、c10/hip 等

cd D:\TheRock-probe\hip-compat-layer\patches
.\apply-torch210-patches.ps1 -Verify     # 先看会改什么
.\apply-torch210-patches.ps1             # 应用（重复执行无副作用）

D:\TheRock-probe\configure.cmd           # 必须带 ROCM_COMPAT_DIR，见层根目录 README.md / MANUAL.md
D:\TheRock-probe\build-run.cmd
```

## 两种形式，判据只有一条：这个文件在 ROCm/pytorch 的 git 里存在吗

| 形式 | 覆盖对象 | 为什么 |
|---|---|---|
| `series/*.patch` | `cmake/*.cmake`、`caffe2/CMakeLists.txt`、`torch/CMakeLists.txt`、`aten/src/ATen/CMakeLists.txt`、`aten/src/ATen/native/cuda/TensorTopK.cu` | 这些是仓库里的真文件：有 base、有 diff、有 blame。补丁打在**源文件**上，`cuda/*.cu` 改完由 hipify 自动产出 `hip/*.hip` |
| `overrides/` | 9 个文件，全在 `aten/src/ATen/hip/`、`c10/hip/` 这类 hipify 输出树里 | 这些路径在 `ROCm/pytorch@release/2.10` 里**根本不存在**（只有 `aten/src/ATen/hip/impl`），没有可以打补丁的源文件，只能覆盖 |

判据的意思是：新增一个改动之前，先问"它的上游源文件是什么"。有源文件就改源文件、进 `series`；
没有源文件（只存在于 hipify 输出里）才允许进 `overrides`，并在下面这张表里写清它的源文件是谁。

## `overrides/` 清单（9 个，全部是 hipify 输出）

| 文件（源码树相对路径） | hipify 源头 | 解决什么 |
|---|---|---|
| `aten/src/ATen/hip/detail/HIPHooks.cpp` | `cuda/detail/CUDAHooks.cpp` | `compiledWithMIOpen()` 改按 `USE_MIOPEN`，否则 conv/BN 被路由到不存在的 MIOpen |
| `aten/src/ATen/hip/HIPBlas.cpp` | `cuda/CUDABlas.cpp` | 5.7 hipBLAS 的枚举/签名适配 |
| `aten/src/ATen/hip/HIPSparseBlas.cpp` | `cuda/CUDASparseBlas.cpp` | 同上（hipSPARSE 侧） |
| `aten/src/ATen/hip/HIPDataType.h` | `cuda/CUDADataType.h` | 5.7 的 `hipDataType` 取值不全 |
| `aten/src/ATen/hip/HIPEvent.h` | `cuda/CUDAEvent.h` | 两参 `hipStreamWaitEvent` 之类 |
| `aten/src/ATen/native/hip/KernelUtils.cuh` | `native/cuda/KernelUtils.cuh` | `cmtdStore` 两参模板（`wait_for_commit`），设备属性/launch 边界的兼容 |
| `c10/hip/HIPMallocAsyncAllocator.cpp` | `c10/cuda/CUDAMallocAsyncAllocator.cpp` | 5.7 的 `hipMallocAsync` 没有默认参数 |
| `torch/csrc/cuda/Module.cpp` | 自身（`.cpp` 被 hipify 原地改写） | `hipDeviceProp_t` 无 `uuid` / `regsPerMultiprocessor`，按 `ROCM_COMPAT_HAS_PROP_*` 关掉对应属性导出 |
| `torch/headeronly/macros/Macros.h` | 自身 | `CUDA_KERNEL_ASSERT_PRINTF` 把 `blockIdx.x/threadIdx.x` 裸传进 device printf，补回 `static_cast<unsigned int>`（`ROCm/pytorch release/2.10` 缺这一步，clang 报 non-scalar arg） |

## TensorTopK 为什么从 overrides 搬走了

之前 `aten/src/ATen/native/hip/TensorTopK.hip` 也在这张表里，而且是一份**整体替换**的文件。
它就是那次 TDR 的根因：

- 覆盖用的那份 `.hip` 是**旧版 `.cu` 的 hipify 产物**，只有通用（`#ifndef USE_ROCM`）实现；
- 而 `cuda/TensorTopK.cu` 早就有 ROCm 专用 sbtopk（`reserveWarpSpace` + warp 级压缩 + `smem[256]`）；
- 于是 `smem[32]` 的通用实现配上新版 LDS 双缓冲 `radixSelect`（要 192 个 int）→ 越界写 shared → 内核不收敛 → 整机 TDR；
- 更糟的是：**看不出来**。文件哈希只能证明"没被人动过"，证明不了"它和源文件一致"，于是我们花了几个小时去怀疑上游。

现在这条改动只做两件事，都写在 `cuda/TensorTopK.cu` 里：给 `maxBlocksPerMultiProcessor` 加 5.7 的折算，
由 hipify 产出 `hip/TensorTopK.hip`（1103 行，带 ROCm 双分支结构，和上游 Linux 构建同一份代码）。

迁移实测：`hipify(cuda/TensorTopK.cu)` → 重编 8 条边 / 1.0 min → topk 5 组 `value_err=0.000e+00`、
索引集合一致；`matrix210` 仅 2 项预期 FAIL；`verify2` matmul 4.109e-05 / conv 5.971e-06（与历次逐位相同）。

## 注意

- **重跑 hipify 会把这 9 个文件打回自动产出**，所以顺序必须是 `hipify → apply`，不能反过来。
- 改 `hip/*.hip` 之前先看对应的 `cuda/*.cu`：两者都在 fork 里，`.hip` 往往落后于 `.cu`。
- `overrides/` 是"当前能跑通"的快照。升级 torch 小版本或换 HIP SDK 后，先 `-Verify` 看哪几个文件对不上，再逐个比对差异，不要盲覆盖。
- 兼容层与这里的改动是配套的：`ROCM_COMPAT_HAS_PROP_UUID/REGS` 由 `rocm-compat/include/rocm-compat/umbrella.h` 提供，缺了它这几个 guard 会退化成"属性全关"。
- `series` 的真相源是 `LaoBro/pytorch` 的 `hip57-win/2.10` 分支，不是本目录。改了分支要跑 `sync-from-fork.ps1`，
  `-Check` 模式只校验不写盘（CI 用它防止两边分叉）。

## 待办：把这 9 个也搬回源文件

每个的走法都一样：把 `overrides/X` 与 `hipify(cuda/对应源)` 对比 → 差异回溯到 `cuda/` 源（用 `#if defined(USE_ROCM)` 或兼容层的宏门控）
→ 进 `series` → 重编 → 跑 `_topk_check` / `matrix210` / `verify2`。

门槛在于"差异里哪些是手改、哪些只是 hipify 的标识符重写"——这需要一个可复现的对照基线：

```powershell
# 只把要看的 .cu 放进一个临时目录再跑 hipify，秒级完成（整树跑要几分钟）
pwsh -File patches/hipify-one.ps1 -Source aten/src/ATen/native/cuda/TensorTopK.cu -TorchRoot D:\TheRock-probe\torch210-amd
```

一次只搬一个，搬完就跑全套验证；不要一次全搬，否则出问题时分不清是谁的锅。
