# torch 2.10.0 源码侧改动（非兼容层部分）

兼容层 `rocm-compat/` 管的是**头文件、枚举、缺失的库符号**，它可以整体拷走、与 torch 版本无关。
这里放的是另一半：**必须落在 PyTorch 源码树里**的改动。没有这些，`torch_hip.dll` 编不出来或跑不起来。

```
patches/
├── 01-torch-source.patch           # 受 git 跟踪的 5 个 CMake 文件，git apply 即可
├── overrides/                      # hipify 生成树里的手改文件（整文件覆盖）
│   ├── MANIFEST.sha256
│   └── <按源码树相对路径存放>
├── apply-torch210-patches.ps1      # 应用 / 校验（幂等）
└── README.md
```

## 怎么用

```powershell
git clone --branch v2.10.0 https://github.com/pytorch/pytorch D:\TheRock-probe\torch210
# 跑 hipify（tools/amd_build/build_amd.py 或官方的 hipify 流程），产出 aten/src/ATen/hip、c10/hip 等

cd D:\TheRock-probe\hip-compat-layer\patches
.\apply-torch210-patches.ps1 -Verify     # 先看会改什么
.\apply-torch210-patches.ps1             # 应用（重复执行无副作用）

D:\TheRock-probe\configure.cmd           # 必须带 ROCM_COMPAT_DIR，见层根目录 README.md / MANUAL.md
D:\TheRock-probe\build-run.cmd
```

## 为什么分两种形式

| 形式 | 覆盖对象 | 原因 |
|---|---|---|
| `01-torch-source.patch` | `cmake/public/LoadHIP.cmake`、`caffe2/CMakeLists.txt`、`torch/CMakeLists.txt`、`cmake/Dependencies.cmake`、`aten/src/ATen/CMakeLists.txt` | 这些文件受 git 跟踪、改动语义清晰，用 patch 最直观，`git apply --check -R` 可反向验证与工作树逐字节吻合 |
| `overrides/` | 10 个文件（9 个由 hipify 生成、未被 git 跟踪 + 1 个 `Macros.h`） | 它们的基线是"hipify 自动产出"，不是 git 里的原文；patch 的上下文在别人机器上重跑 hipify 后可能对不上。整文件覆盖 + sha256 清单最稳，代价是这几个文件失去 hipify 自动再生成能力（见下） |

`overrides/` 里的文件清单（源码树相对路径）：

只铺内容真变了的文件，一致的不碰；铺过的文件 `LastWriteTime` 置为当前时间（`Copy-Item` 会带旧时间戳，可能让 ninja 跳过重编、静默留旧 `.obj`）。代价取决于改谁：单点 `.hip` 是 1 个 TU + 重链接（实测 7 条边 / 1.6 min），`KernelUtils.cuh`、`Macros.h` 这类被广泛包含的头是 256 条边（约 25 min）。

| 文件 | 解决什么 |
|---|---|
| `aten/src/ATen/hip/detail/HIPHooks.cpp` | `compiledWithMIOpen()` 改按 `USE_MIOPEN`，否则 conv/BN 会被路由到不存在的 MIOpen |
| `aten/src/ATen/hip/HIPBlas.cpp` | 5.7 hipBLAS 的枚举/签名适配 |
| `aten/src/ATen/hip/HIPSparseBlas.cpp` | 同上（hipSPARSE 侧） |
| `aten/src/ATen/hip/HIPDataType.h` | 5.7 的 `hipDataType` 取值不全 |
| `aten/src/ATen/hip/HIPEvent.h` | 两参 `hipStreamWaitEvent` 之类 |
| `aten/src/ATen/native/hip/KernelUtils.cuh` | `cmtdStore` 两参模板（`wait_for_commit`），设备属性/launch 边界的兼容 |
| `aten/src/ATen/native/hip/TensorTopK.hip` | `maxBlocksPerMultiProcessor` 缺失时的折算；**sbtopk 必须用 fork 的 ROCm 分支实现**（自带 `smem[256]`，与 LDS 双缓冲 `radixSelect` 的尺寸自洽）。早先那版用通用（`#ifndef USE_ROCM`）实现覆盖，只把 `smem` 放大到 256 —— 能跑，但换掉了 fork 的 warp 压缩路径，`smem[32]` 时期正是它把整机打进 TDR |
| `c10/hip/HIPMallocAsyncAllocator.cpp` | 5.7 的 `hipMallocAsync` 没有默认参数 |
| `torch/csrc/cuda/Module.cpp` | `hipDeviceProp_t` 无 `uuid` / `regsPerMultiprocessor`，按 `ROCM_COMPAT_HAS_PROP_*` 关掉对应属性导出 |
| `torch/headeronly/macros/Macros.h` | `CUDA_KERNEL_ASSERT_PRINTF` 等宏把 `blockIdx.x/threadIdx.x` 裸传进 device printf，补回 `static_cast<unsigned int>`（内容同 v2.10.0；`ROCm/pytorch release/2.10` 缺这一步，clang 报 non-scalar arg） |

## 注意

- **重跑 hipify 会把这 10 个文件打回自动产出**，所以顺序必须是 `hipify → apply`，不能反过来。
- `overrides/` 是"当前能跑通"的快照。升级 torch 小版本或换 HIP SDK 后，先 `-Verify` 看哪几个文件对不上，再逐个比对差异，不要盲覆盖。
- 兼容层与这里的改动是配套的：`ROCM_COMPAT_HAS_PROP_UUID/REGS` 这类宏由 `rocm-compat/include/rocm-compat/umbrella.h` 提供，缺了兼容层这几个 guard 会退化成"属性全关"。
- 根目录 `patch-optional-deps.py` 做的 7 处可选依赖降级，已全部包含在 `01-torch-source.patch` 里（其中 5 处在 `LoadHIP.cmake`、2 处在 `Dependencies.cmake`），不需要再单独跑。
