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
| overrides | 9 个（本层 v1.0 起） |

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

### fork 上的一条硬限制（实测踩到）

`torch.linalg.qr` 走 **批量** 路径（输入 `4×64×64`）在 fork 产物上不是抛异常，而是**把 GPU 挂死**：
进程直接 `0xC0000005` 退出，系统日志连出 3 次 `amdwddmg 已停止响应并恢复`（TDR），此后任何进程
提交 kernel 都报 `PAL fence isn't ready` / `PAL failed to submit CMD`，连原生 `vecadd.exe` 也崩，
只能重启机器恢复。

上游 2.10.0 在同层上是**软失败**（返回 `HIPBLAS_STATUS_NOT_INITIALIZED`，Python 能捕获）。
所以：**跑 fork 产物时不要碰批量 `qr/lu/solve/inv`**；要做批量线代就回上游 2.10.0，或先把这批算子挡在入口。
（重启机器后 GPU 恢复正常，训练与性能基准已补齐；该用例未再复跑。）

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

- fork 的训练与性能基准已补齐；批量线代（`qr/lu/solve/inv`）在 fork 上会挂 GPU，见上，未纳入常规回归。
- 批量线代、MIOpen、hipBLASLt 真库、`torch.compile`、分布式在两者上都不支持，见 `MANUAL.md` 第 8 节。

## 非目标（不在本层范围）

- **Linux**：ROCm 官方支持 gfx906，不需要这层。
- **gfx908 / gfx90a（MI100 / MI210）**：官方支持仍在，直接用官方栈。
- **HIP SDK 6.x 及以上**：新接口本来就齐全，本层是为补 5.7 的缺口而存在。

本层只服务「官方已经不支持、但硬件还在手上」的那一档：**Windows + gfx906 + HIP SDK 5.7**。
