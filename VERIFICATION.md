# 验证台账

本层只记录**实际编过、实际跑过 GPU**的对象。没上机跑过的组合一律不写进这张表。

| # | 对象 | 源码 | 平台 | 结果 | 日期 |
| --- | --- | --- | --- | --- | --- |
| 1 | PyTorch 2.10.0 | `v2.10.0` / `449b176` | Win10 22H2 + gfx906（MI50 32G）+ HIP SDK 5.7 | 编过、训过、性能实测 | 2026-12-02 21:41 |
| 2 | PyTorch fork | `ROCm/pytorch release/2.10` | 同上 | 530/530 编过、冒烟通过 | 2026-12-03 15:43 |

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
| 相对上游的额外改动 | `KernelUtils.cuh` 升两参模板、新增 `Macros.h` override（10 个 override） |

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

根因：`TensorTopK.hip` 按 `should_use_multiblock()` 的启发式分流，小/中 slice 走 **sbtopk 单块路径**。
该路径在这个栈上（HIP 5.7 + gfx906 + wave64）不收敛：radixSelect 内核一直转，GPU 永远不返回。
与 fork 无关 —— 两棵树的 `TensorTopK.hip` 只在 **mbtopk 的 occupancy 估算**上有差异（5.7 缺
`regsPerMultiprocessor` / `maxBlocksPerMultiProcessor` 字段，层里给回退值），出问题的 sbtopk 两边一模一样。

修复：override 里让 ROCm 侧一律走 mbtopk（多块路径，带完整 `__syncthreads` 与前缀和）：

```cpp
#if defined(USE_ROCM)
  return true;   // sbtopk 在本机任何 slice_size 都死锁
#endif
```

验证（重启后实测，全部 exit 0，GPU 保持健康）：

| 用例 | 结果 |
| --- | --- |
| `topk(4×1024, k=5)` | ✅ 之前必挂 |
| `topk(4×16384, k=5)` | ✅ |
| `topk(1×16384, k=5)` | ✅ 单 slice 边界 |
| `topk(4×16384, k=100)` | ✅ |
| `topk(64×4096, k=10)` | ✅ |
| 数值 vs CPU | 5 组 `value_err = 0.000e+00`，索引集合完全一致 |
| `sort(4×16384)` | ✅ 未被误伤 |
| 完整 `matrix210.py` + 探活 | ✅ `MATRIX_OK`，矩阵**之后**探活正常（此前必崩） |

修复后回归（同一套脚本，重建产物）：`SMOKE_PASS`、`VERIFY2_OK`（matmul 4.109e-05 / conv 5.971e-06，
与修复前逐位相同）、`TRAIN_OK`（loss 2.2951 → 1.8921、1.3 ms/iter、VRAM 69 MB）、`BENCH_OK`
（matmul 2048³ 8.18 TFLOPS、4096³ 9.75 TFLOPS、conv 2.31 TFLOPS、`copy_` 895 GB/s，处于同水平波动）、
`verify.ps1 -Fast` 全项 PASS。

**上游同样受影响，也已在 `build210` 上重建验证。** 上游树此前没铺这三个 override，`-Verify` 显示
`KernelUtils.cuh` 与 `TensorTopK.hip` 两个 differ；铺上后重建 256 条边（24.9 分钟，`NINJA_EXIT=0`），
结果与 fork 一致：topk 5 组 `value_err` 0.000e+00 / 索引集合一致、完整 `matrix210.py` 报 `MATRIX_OK`
且**紧随其后探活正常**（这正是原先必崩的位置）、`SMOKE_PASS` / `VERIFY2_OK` / `TRAIN_OK` 全绿，
19:00 之后 TDR 事件 0 条。也就是说这不是 fork 的问题，任何按官方 2.10.0 + 本层编出来的
`torch_hip.dll` 都会中招，必须带上这个 override。

### fork 裸树的三个前置

1. `third_party` 40 个 submodule 全空 —— 从已编好的上游树整份拷贝（排除 `.git`）。
2. `01-torch-source.patch` 可直接打，`git apply --check` 干净。
3. 先跑 `python tools/amd_build/build_amd.py` 生成 hipify 产物（12 个目录），否则 configure 报
   `HIPConfig.h.in does not exist` / `add_subdirectory "src/THH"`。

### fork 相对上游的三处真差异

| 现象 | 根因 | 处理 |
| --- | --- | --- |
| `cmtdStore<T,false>` 无匹配（19 处） | fork 改为 `template <typename T, bool wait_for_commit = true>` | override 换成两参版（第二参带默认值，上游仍可编） |
| `non-scalar arg to printf` | fork 的 `Macros.h` 裸传 `blockIdx.x`，HIP 坐标是位域 | 用上游同内容 `Macros.h` 覆盖（补 12 行 `static_cast<unsigned int>`） |
| `regsPerMultiprocessor` 未 guard | fork 未跟随 5.7 的 prop 结构 | 层里 `Module.cpp` 整文件 override 自动生效 |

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

- fork 的训练与性能基准已补齐。原来"某个算子把 GPU 打进 TDR"已定位为 `topk` 的 sbtopk 路径并修掉
  （上游、fork 两面都重建验证过）；若日后再见整机挂死，先看 `TensorTopK.hip` 的 override 是否还在。
- 批量线代、MIOpen、hipBLASLt 真库、`torch.compile`、分布式在两者上都不支持，见 `MANUAL.md` 第 8 节。

## 非目标（不在本层范围）

- **Linux**：ROCm 官方支持 gfx906，不需要这层。
- **gfx908 / gfx90a（MI100 / MI210）**：官方支持仍在，直接用官方栈。
- **HIP SDK 6.x 及以上**：新接口本来就齐全，本层是为补 5.7 的缺口而存在。

本层只服务「官方已经不支持、但硬件还在手上」的那一档：**Windows + gfx906 + HIP SDK 5.7**。
