# 验证台账

本层只记录**实际编过、实际跑过 GPU**的对象。没上机跑过的组合一律不写进这张表。

| # | 对象 | 源码 | 平台 | 结果 | 日期 |
| --- | --- | --- | --- | --- | --- |
| 1 | PyTorch 2.10.0 | `v2.10.0` / `449b176` | Win10 22H2 + gfx906（MI50 32G）+ HIP SDK 5.7 | 编过、训过、性能实测 | 2026-12-02 21:41 |
| 2 | PyTorch fork | `ROCm/pytorch release/2.10` | 同上 | 530/530 编过、冒烟通过 | 2026-12-03 15:43 |
| 3 | PyTorch 2.15.0 | [`LaoBro/pytorch` `hip57-win/2.15`](https://github.com/LaoBro/pytorch/tree/hip57-win/2.15)，基点 `b4835f2` | 同上（另用 ROCm 6.1 的 clang 19 当编译器） | `torch_cpu / torch_hip / torch_python / caffe2_nvrtc` 编过、`import` 成功、前向算子全过；**反向/AMP/分布式未验** | 2026-12-04 |

> 表内路径（`D:\TheRock-probe\...`）是实验机上的临时目录，保留原始值以对应当时日志；它们不是仓库要求的位置。
> 现在可复现的入口是：兼容层本仓库 + fork 的 `tools/hip57-win/`（`configure.cmd` / `build.cmd` / `smoke.py` / `numcheck.py`）。
> 2.15 的完整数据：`torch 2.15.0+gitb4835f2` / `hip 5.7.23472` / `device_count 1` / gfx906 60 CU 32752 MB；
> 数值对账 conv2d 9.5e-06、conv2d(groups=2) 4.8e-06、matmul 1.1e-04（量级 105）、softmax 3.7e-09、layer_norm 4.8e-07；
> `verify.ps1 -Branch hip57-win/2.15` 全绿（12 个提交、14 个改动文件 hipify 后逐字节一致）。

判定"通过"的四条，缺一条不记：`ninja` 退出码 0 且全目标完成、`verify.ps1` 全项 PASS（exit 0）、
`import torch` 后 `cuda.is_available()==True` 且设备枚举正确、跑过 matmul + conv2d（含反向）。

---

## 1. PyTorch 2.10.0（上游）

| 项 | 数据 |
| --- | --- |
| 源码 / 构建 | `D:\TheRock-probe\torch210` / `build210` |
| 产物 | `torch_hip.dll` 348.5 MB、`torch_cpu.dll` 162.4 MB、`torch_python.dll` 22.4 MB |
| 导入表 | 只依赖 `shm / python311 / torch_hip / torch_cpu / c10_hip / amdhip64 / c10`，**无 hipblaslt、无 miopen** |
| 数值（vs CPU double） | matmul 512³ 4.11e-05（相对 3.70e-07）、conv2d 5.97e-06、BN/Linear 0 |
| 训练 | 15 步 conv+bn+SGD，loss 2.2951 → 1.8921，GPU/CPU eval 差 0.0 |
| 性能 | matmul 2048³ 1.99 ms / 8.64 TFLOPS、4096³ 14.15 ms / 9.71 TFLOPS；`copy_` 897 GB/s |
| overrides | 10 个（2026-12-03 补齐 `KernelUtils.cuh` 两参版与 `TensorTopK.hip` 的 mbtopk 分流） |
| topk（TDR 修复后） | 5 组全通过、`value_err` 0.000e+00、索引集合一致；`matrix210.py` 之后探活正常，19:00 后无 TDR 事件 |

## 2. PyTorch fork（`ROCm/pytorch release/2.10`）

| 项 | 数据 |
| --- | --- |
| 源码 / 构建 | `D:\TheRock-probe\torch210-amd` / `build210-amd`（fork 为裸树，无 git 提交） |
| 构建 | `530/530`，`NINJA_EXIT=0`，31.4 分钟（8C/16T，`-j8`） |
| 产物 | `torch_hip.dll` 349.9 MB、`torch_python.dll` 22.4 MB、`torch_cpu.dll` 162.4 MB、`c10_hip.dll` 1.7 MB |
| 版本 | `torch.__version__=2.10.0`、`torch.version.hip=5.7.32000`、`torch.cuda.device_count()=1` |
| 设备 | `AMD Radeon Pro VII`（gfx906 / MI50 32G） |
| 冒烟 | matmul 1024² fp32 `max_err 2.7e-4`；conv2d 前向 `(4,8,32,32)` + 反向 `True`；`sum=1000.0` |
| 自检 | `verify.ps1 -Fast -SrcDir torch210-amd -BuildDir build210-amd` → 全部 PASS，exit 0 |
| 数值（vs CPU double） | matmul 512³ 绝对 4.109e-05（相对 3.704e-07）、conv2d 5.971e-06（2.557e-07）、BN 0.0、Linear 0 —— **与上游逐位一致** |
| 能力矩阵 | 25 项 OK；2 项预期 FAIL（`torch.compile` 缺 triton、CUDA profiler 不支持 legacy） |
| 训练 | 15 步 conv+bn+SGD，loss 2.2951 → 1.8921、GPU/CPU eval 差 0.0、1.43 ms/iter、VRAM 69 MB —— **与上游完全一致** |
| 性能 | matmul 2048³ 1.9 ms / 9.02 TFLOPS、4096³ 14.2 ms / 9.68 TFLOPS、conv 0.7 ms / 2.64 TFLOPS、`copy_` 767 GB/s（上游 8.64 / 9.71 TFLOPS、897 GB/s） |
| 相对上游的额外改动 | `KernelUtils.cuh` 升两参模板（4 个 override，合计 71 行手改） |

### 已修：`topk` 会把 GPU 打进 TDR（sbtopk 不可用）

现象：`torch.topk` 调用后 GPU 挂死，进程 `synchronize` 永久阻塞，强杀后任何进程启动 kernel 都
`0xC0000005`，系统日志 `amdwddmg 已停止响应并恢复`（TDR），只能重启。

定位过程（三次重启、逐层二分）：

| 步骤 | 结论 |
| --- | --- |
| 整套能力矩阵跑完 + 探活 | 矩阵报 `MATRIX_OK` 且 exit 0，但**下一个进程**首次 launch 即崩（`T()` 不同步，内核排队成功就算过） |
| 逐算子 `synchronize` 二分 | 卡在 `sort_argsort_topk` |
| `sort(4×16384)` 单独跑 | 正常，exit 0 |
| `topk(4×16384, k=5)` 单独跑 | 挂死 |
| `topk(4×1024, k=5)`（改第一版修复后） | 仍然挂死 |

根因（**是本层 override 与 fork 实现错配，不是 PyTorch 的上游 bug**）：编进 `torch_hip.dll` 的
`aten/src/ATen/native/hip/TensorTopK.hip` 是一份被层整文件覆盖的手写副本，取的是**通用
（`#ifndef USE_ROCM`）实现** —— sbtopk 只按"radixSelect 只碰 `smem[0..3]`"的假设声明
`__shared__ int smem[32]`。而 fork 的 `hip/SortingRadixSelect.cuh` 早已换成"动态 LDS 缓存 +
双缓冲计数"的版本，`countRadixAggregateCounts` 按 `buffer_index × MAX_WARPS × RADIX_SIZE`
（2 × 32 × 4 = 256）写入，第二个缓冲从 `smem[128]` 起。于是：

| 情形 | 实际写入下标 | 数组容量 |
| --- | --- | --- |
| blockDim=1024、warpSize=64 → 16 warp，buffer 0 | `0…63` | `0…31` |
| 第二个缓冲（`buffer_index=1`，offset=32×4） | `128…191` | `0…31` |

越界部分踩到相邻的静态 shared（`dataSmemSize` / `dataSizeRemaining`），这两个值决定后续
`countRadixLoop` 的循环边界，被写成垃圾后内核永不返回 → Windows TDR。因为**第一次 dispatch 就
越界**，所以任何 slice_size 都挂，与 k、与启发式阈值都无关。

为什么会覆盖掉：HIP SDK 5.7 的 `hipDeviceProp_t` 没有 `maxBlocksPerMultiProcessor`，而 fork 的
`get_items_per_thread` 用了它（`cuda/TensorTopK.cu:824`）—— fork 原版在 5.7 上编不过，于是整文件
替换，替换时把 fork 的 ROCm 专用 sbtopk 一并换成了通用实现。

修复（第一版，已废弃）：override 改成"fork 的 ROCm 分支原样保留 + 只做 5.7 字段折算"。能跑通，
但只要这份手写副本还在，`.cu` 与 `.hip` 就仍然可能各自演进——**第二版把这个 override 整个删掉了**，
见下面「最终修法」。

**更正（2026-12-04）**：早先版本把 fork 的 `.cu` 当成了 `smem[32]`，据此写过一条"PR #174837 漏改
sbtopk"的时间线。该说法作废 —— `release/2.10` 的 `cuda/TensorTopK.cu` 里 sbtopk 本来就有两套实现：

| 分支 | 行号 | 实现 | smem |
| --- | --- | --- | --- |
| `#ifndef USE_ROCM`（CUDA） | 33–172 | `exclusiveBinaryPrefixScan` | `smem[32]`（53 行） |
| `#else`（ROCm） | 173–387 | `reserveWarpSpace` + warp 级压缩 | **`smem[256]`（276 行）** |

ROCm 分支从来没漏改，`release/2.10` 与 `main` 都不需要修；之前看到的 32 来自我们自己那份 override
（`hip/TensorTopK.hip` 是 hipify 产物，被整文件覆盖后就不再等于 fork 的实现）。
**结论：没有值得反馈上游的 bug。**


**本轮复核（改回 fork 实现后重建，2026-12-04）**：下面这张表是上一版修法（通用实现 + `smem[256]`）
的实测；换成 fork 实现后按同一套脚本重跑，结论相同，且这次跑的是 fork 的 warp 压缩路径：

| 用例 | 结果 |
| --- | --- |
| `topk(4×1024, k=5)` / `(4×16384, k=5)` / `(1×16384, k=5)` | ✅ `value_err=0.000e+00`、索引集合一致 |
| `topk(4×16384, k=100)` / `(64×4096, k=10)` | ✅ 同上 |
| `topk(4×40000, k=7)` / `(200×8192, k=33)` | ✅ 大 slice，走 mbtopk |
| `sort(4×16384)` | ✅ 未被误伤 |
| 完整 `matrix210.py` + 探活 | ✅ `MATRIX_OK`，矩阵**之后**探活 `ALIVE 0.0` |
| `verify2.py` | ✅ matmul 4.109e-05 / conv 5.971e-06，与历次逐位相同 |
| `train210.py` / `bench210.py` | ✅ `TRAIN_OK`（1.3 ms/iter、VRAM 69 MB、eval 差 0.0）/ `BENCH_OK`（8.60 / 9.73 TFLOPS、conv 3.08、`copy_` 894.8 GB/s） |
| 构建 | ✅ fork 树 185 条边 / 6.1 min（含 deps 失效重编）、`NINJA_EXIT=0` |

**上游 v2.10.0 本来就不受影响**：它的 `SortingRadixSelect.cuh` 还是老三段式（`countRadixUsingMask` +
`findPattern`，只用 `smem[0..3]`），`smem[32]` 都够用；override 两树共用同一份，是为了让 fork 与上游
走同一套文件。两棵树都重建过（`NINJA_EXIT=0`），topk 全组、`matrix210.py` 之后探活、`verify2.py`
数值与修复前逐位一致。

### 最终修法：删掉这份 override，改 `.cu`（2026-12-04）

第一版修法仍然是"整文件覆盖 hipify 产物"，病根没除：覆盖件与源文件可以静默分叉，而哈希清单只能
证明"没人动过这份副本"。于是把改动退回到源文件：

| 项 | 做法 |
| --- | --- |
| 改哪 | `aten/src/ATen/native/cuda/TensorTopK.cu`，`get_items_per_thread()` 里 10 行（`#if defined(ROCM_COMPAT_HAS_PROP_REGS) && !ROCM_COMPAT_HAS_PROP_REGS` 折算 `regs_per_mp` / `max_blocks_per_mp`） |
| 怎么分发 | 进 `patches/series/0002-topk-*.patch`，由 `LaoBro/pytorch` 的 `hip57-win/2.10` 分支 `git format-patch` 导出 |
| `.hip` 从哪来 | hipify 从该 `.cu` 生成（1103 行，保留 `#ifndef USE_ROCM` / `#else` 双分支，ROCm 侧是 `reserveWarpSpace` + `smem[256]`）；层里不再存这份文件 |
| 可复现性 | `patches/hipify-one.ps1` 秒级重跑 hipify 并断言"树里那份 == 产物"，不再是"看起来一样" |

实测（fork 树，`build210-amd`）：

| 项 | 结果 |
| --- | --- |
| 重编 | 8 条边 / **1.0 min**，`NINJA_EXIT=0`（只重编 TensorTopK 一个 TU + 链路） |
| `hipify(cuda/TensorTopK.cu)` vs 树里的 `.hip` | 逐字节一致（`[ok] 树里那份与 hipify 产物逐字节一致`） |
| `topk` 5 组 | ✅ 全部 `value_err=0.000e+00`、索引集合一致 |
| `matrix210.py` + 探活 | ✅ `MATRIX_OK`（仅 triton / profiler 两项预期 FAIL），之后 `ALIVE 0.0` |
| `verify2.py` | ✅ matmul 4.109e-05、conv 5.971e-06 —— 与迁移前**逐位相同** |
| `apply-torch210-patches.ps1 -Verify` | ✅ 两份补丁均"已是应用状态"，4 个 override 全一致 |

### 再削一刀：9 个 override 里 5 个是纯产物（2026-12-04）

用 `patches/hipify-one.ps1` 把每个 override 与 `hipify(它对应的 cuda/ 源)` 逐个对了一遍：

| override | 与 hipify 产物的差异 | 处置 |
| --- | --- | --- |
| `HIPBlas.cpp` | 56+/56− | 保留（真手改） |
| `HIPHooks.cpp` | 8+/0− | 保留 |
| `KernelUtils.cuh` | 4+/8− | 保留 |
| `HIPMallocAsyncAllocator.cpp` | 3+/2− | 保留 |
| `HIPSparseBlas.cpp` / `HIPEvent.h` / `HIPDataType.h` / `Module.cpp` / `Macros.h` | **逐字节一致** | 删除 |

结论：真正需要手改的只有 4 个文件、合计 71 行，其余是当年把 hipify 产出抄了一份进仓库。
删掉这 5 个之后，两棵树的文件内容不变（所以不需要重编），`apply -Verify` 与 `verify.ps1 -Fast` 均通过。

### 第三刀：overrides 清零，2 个进层、2 个进 series（2026-12-04）

目标是"能进兼容层的就不进 fork"。逐项判断后：

| 原 override | 处置 | 依据 |
| --- | --- | --- |
| `aten/src/ATen/hip/HIPBlas.cpp`（56 处 `hipComplex`→`hipblasComplex`） | **进层**：`umbrella.h` 定义 `ROCM_MATHLIBS_API_USE_HIP_COMPLEX` | 5.7 的 `hipblas.h:208` 自带这个开关，打开后 `hipblasComplex` 就是 `hipComplex` |
| `c10/hip/HIPMallocAsyncAllocator.cpp`（2 处补 `, 0`） | **进层**：`c10/CMakeLists.txt` 给 `c10_hip` 加 `rocm_compat_attach()` | 层里 `r507/stream.h` 早有两参重载，只是这个目标没挂层 |
| `aten/src/ATen/native/hip/KernelUtils.cuh`（2 处 `__half2`） | `series/0004` | 函数体语义，层补不出来；`__half2(a,b)` 在 CUDA 上也成立 |
| `aten/src/ATen/hip/detail/HIPHooks.cpp`（8 行） | `series/0005` | 函数体语义，且与 HIP 版本无关（Linux `USE_MIOPEN=OFF` 同样中招） |

**一个被证伪的猜想**：最初只往 `umbrella.h` 里加 `#include <hip/hip_complex.h>`，让 `hipComplex` 可见——
但 5.7 里 `hipComplex`（= `hipFloatComplex` = `HIP_vector_type<float,2>`）与默认的 `hipblasComplex`
（`hipblas.h:223` 的 struct）**是不同类型**，实测仍报
`no matching function for call to 'hipblasZgemmStridedBatched'`（`const hipComplex*` 无法转成 `const hipblasComplex*`）。
真正的开关是 `ROCM_MATHLIBS_API_USE_HIP_COMPLEX`，它让 `hipblasComplex` 直接 typedef 成 `hipFloatComplex`。

实测（`build210-amd`，`-j 8`）：

| 项 | 结果 |
| --- | --- |
| 全量重建（`umbrella.h` 变更 ⇒ 所有 HIP 目标重编） | **964 条边 / 约 41 min / `NINJA_EXIT=0` / 0 个 FAILED** |
| `topk` 5 组 | ✅ `value_err=0.000e+00`、`index_set_equal=True`、`TOPK_CHECK_OK`；之后 `ALIVE 0.0` |
| `matrix210.py` | ✅ `MATRIX_OK`（仅 triton / profiler 两项预期 FAIL）；conv2d/3d、BN、group_norm 全 OK |
| `verify2.py` | ✅ matmul 4.109e-05（rel 3.704e-07）、conv 5.971e-06（rel 2.557e-07）—— 与历次**逐位相同** |
| `apply-torch210-patches.ps1 -Verify` | ✅ 5 个补丁全部"已是应用状态"；`[ok] 没有 overrides` |
| `sync-from-fork.ps1 -Check` | ✅ `series 与分支一致` |
| `verify.ps1 -Fast` | ✅ 全 PASS（含"5 个补丁全部已应用"、"没有 overrides"） |

一处过程教训：中途用两条并发探针（各编一个 `HIPBlas.cpp`）+ 16 路并行构建同时跑，出现过 42 个
"Error generating *.obj"（dep 步骤失败、无编译错误信息）。单独重跑同样命令即成功，降到 `-j 8`
后整轮零失败——**别在构建机上并发跑探针**，否则失败无法归因。




### fork 裸树的三个前置

1. `third_party` 40 个 submodule 全空 —— 从已编好的上游树整份拷贝（排除 `.git`）。
2. `patches/series/*.patch` 可直接打（`git apply --check` 干净），基线见 `patches/baseline.txt`。
3. 先跑 `python tools/amd_build/build_amd.py` 生成 hipify 产物（12 个目录），否则 configure 报
   `HIPConfig.h.in does not exist` / `add_subdirectory "src/THH"`。

### fork 相对上游的三处真差异

| 现象 | 根因 | 处理 |
| --- | --- | --- |
| `cmtdStore<T,false>` 无匹配（19 处） | fork 改为 `template <typename T, bool wait_for_commit = true>` | 改动在 fork 源文件里，hipify 产物自带（第二参带默认值，上游仍可编），无需 override |
| `non-scalar arg to printf` | fork 的 `Macros.h` 裸传 `blockIdx.x`，HIP 坐标是位域 | 不需要处理：hipify 生成 `hip/` 版本时自己会补 `static_cast<unsigned int>`（原 override 已删，与产物逐字节一致） |
| `regsPerMultiprocessor` 未 guard | fork 未跟随 5.7 的 prop 结构 | `Module.cpp` 的 hipify 产物里已按 `ROCM_COMPAT_HAS_PROP_*` 门控（原 override 已删，与产物逐字节一致） |
| `maxBlocksPerMultiProcessor` 不存在 | HIP 5.7 的 prop 结构里没这个字段，fork 的 `get_items_per_thread` 直接用了它 | `cuda/TensorTopK.cu` 里加 `ROCM_COMPAT_HAS_PROP_REGS` 折算（进 `patches/series`），`hip/TensorTopK.hip` 由 hipify 生成 |

### 复现

```powershell
git clone --branch release/2.10 https://github.com/ROCm/pytorch D:\TheRock-probe\torch210-amd
# 拷 third_party → 跑 build_amd.py → 打补丁
D:\TheRock-probe\hip-compat-layer\patches\apply-torch210-patches.ps1 -TorchRoot D:\TheRock-probe\torch210-amd
D:\TheRock-probe\configure.cmd torch210-amd build210-amd
D:\TheRock-probe\build-amd-loop.cmd
pwsh -File D:\TheRock-probe\hip-compat-layer\verify.ps1 -Fast -SrcDir D:\TheRock-probe\torch210-amd -BuildDir D:\TheRock-probe\build210-amd
```

冒烟前必须对 4 个目录 `os.add_dll_directory`（`build210-amd\bin`、`runtime57`、`C:\Users\Liu\rocmlibs\5.7`、`C:\rocm57\bin`），
并把 `torch_python.dll` 复制为 `torch\_C.cp311-win_amd64.pyd`；只设 `PATH` 会报 `DLL load failed while importing _C`。

---

## 未覆盖（别当成已验证）

- fork 的训练与性能基准已补齐。原来的"某个算子把 GPU 打进 TDR"已定位为**层里 `TensorTopK.hip`
  override 用通用实现顶替了 fork 的 ROCm 实现**；该 override 已删除，改动退回到 `cuda/TensorTopK.cu`
  （`patches/series/0002`）。若日后再见整机挂死，先跑
  `patches/hipify-one.ps1 -Source aten/src/ATen/native/cuda/TensorTopK.cu`，确认树里的 `.hip`
  与 hipify 产物逐字节一致——不一致就是又有人手改了产物。
- 批量线代、MIOpen、hipBLASLt 真库、`torch.compile`、分布式在两者上都不支持，见 `MANUAL.md` 第 8 节。

## 非目标（不在本层范围）

- **Linux**：ROCm 官方支持 gfx906，不需要这层。
- **gfx908 / gfx90a（MI100 / MI210）**：官方支持仍在，直接用官方栈。
- **HIP SDK 6.x 及以上**：新接口本来就齐全，本层是为补 5.7 的缺口而存在。

本层只服务「官方已经不支持、但硬件还在手上」的那一档：**Windows + gfx906 + HIP SDK 5.7**。
