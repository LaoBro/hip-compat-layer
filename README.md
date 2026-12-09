# hip-compat-layer：让「按新版 ROCm 写的代码」在旧版 HIP SDK 上编过

| 分发包信息 | |
| --- | --- |
| 包 | hip-compat-layer（HIP SDK 兼容层），v1.1 / 2026-12-10（v1.0 / 2026-12-03） |
| 适用 | 已验证：Windows + HIP SDK **5.7**（基准 gfx906）｜PyTorch 2.10.0（`ROCm/pytorch release/2.10`）**编过 + 训过**；PyTorch 2.15.0（`release/2.15`）**编过，conv/BN 前后向已接自编 MIOpen 跑通**（AMP/分布式未验）｜triton-windows 3.9 经运行期层跑通｜**HIP 6.0 适配进行中** |
| 立场 | **非官方项目，与 AMD 无关**。HIP / ROCm 是 Advanced Micro Devices, Inc. 的产品名称 |
| 许可 | MIT（第三方文件的许可另见 `NOTICE.md`） |
| 自检 | `pwsh -File verify.ps1`（无参数即可，退出码 0 = 通过；31 项编译期文件 + 运行期层 8 项） |
| 规模 | 18 个 hipblaslt 头、5 个链接期桩、5 个源码补丁（2.10，`patches/series/`）+ 12 个（2.15，`patches/series215/`）+ 0 个 override |
| 运行期层 | `runtime/`：顶替 `amdhip64_*.dll` 的 ABI 层，给**预编译二进制**用（triton-windows 已验证；125 个导出 = 119 转发 + 6 手写） |

一句话：新版 ROCm 工程假设了 6.x 的头、库、符号，Windows 版 HIP SDK 5.7 一样都没有。
这一层把缺口全收在目录里，**不改业务代码**，靠 `-DROCM_COMPAT_DIR` + 两行 CMake 接入。
完整验证对象：PyTorch 2.10.0 + Windows 10 + gfx906（MI50 32G）——能 `import torch`、能训练、
数值与 CPU 一致（2.1.2 也在早期阶段用过同一套思路，见 `MANUAL.md` 第 10 节的背景说明）。

## 先选模式

源码在手上 → 走下面的编译期三步。**只有二进制**（wheel / `.pyd` / 预编译 `.dll`）→ 不要走这里，
直接看 [`runtime/README.md`](runtime/README.md)：那里顶替 `amdhip64_*.dll`，不碰源码，也不需要重编。

## 三步接入（编译期）

```cmake
# 1) configure 时
-DROCM_COMPAT_DIR=<本目录>

# 2) 目标创建之后
include(${ROCM_COMPAT_DIR}/cmake/rocm-compat.cmake)
rocm_compat_attach(torch_hip)      # HIP 目标
rocm_compat_attach(c10_hip)        # c10 的 HIP 目标（两参 hipStreamWaitEvent 靠层的重载）
rocm_compat_attach(torch_python)   # 会间接吃 hipblaslt/miopen 头的宿主目标
```

`rocm_compat_attach()` 做三件事：加 `-I<层>/include`、加 `/FI<层>/include/rocm-compat/umbrella.h`、
把 5 个链接期桩编进目标。**`-I` 与 `/FI` 必须成对**，只挂 `-I` 时伞头里的重载不生效。

## 一条命令自检

```powershell
pwsh -File verify.ps1                                   # 只验层，秒级
pwsh -File verify.ps1 -SrcDir <torch 树>                 # 再加源码树/补丁
pwsh -File verify.ps1 -SrcDir <树> -BuildDir <构建树>     # 再加构建树一致性
```

退出码 0 = 全绿、1 = 有问题。条件不具备（没源码树、没 configure、没有 VS）一律 SKIP 不 FAIL。

**configure 之后记得跑一次 `repair-hipcc.ps1 -BuildDir <构建树>`**：5.7 的 `FindHIP.cmake` 会把
`HIP_HIPCC_EXECUTABLE` 叠成 `hipcc.bat.bat`，不修则任何 HIP 对象重编必失败（详见 MANUAL 第 4 节）。

## 文档地图

| 文件 | 内容 |
| --- | --- |
| `README.md` | 本页：接入与自检 |
| `runtime/README.md` | **运行期层**：顶替 `amdhip64_*.dll` 给预编译二进制用（部署三形态、125 个导出、triton 实测） |
| `VERIFICATION.md` | **验证台账**：哪些对象真编过、真跑过 GPU，含数据与复现步骤 |
| `MANUAL.md` | **使用说明书**：逐项解释层里每个文件、章节编号与 `verify.ps1` 输出一致、故障排查表、已知限制、移植指南 |
| `patches/README.md` | 源码侧补丁的操作卡（`series/` = 2.10，`series215/` = 2.15；`overrides/` 已清空并删除） |
| `tools/README.md` | 构建期辅助件：影子 CMake 包、MIOpen 桩生成器、device lib、5.7 导出表 |
| `verify.ps1` | 可执行契约：31 项编译期文件 + 运行期层 8 项 + 符号面断言 + 构建树一致性 |
| `repair-hipcc.ps1` | 修 `hipcc.bat.bat` 死路径（还原 mtime，不触发重编） |

configure / 编译脚本不在本层，在 [fork](https://github.com/LaoBro/pytorch) 的 `tools/hip57-win/`
（`hip57-win/2.15` 分支）：它们只负责把"clang 19 + 5.7 头库 + 本层"喂给 CMake。两边的变量表互相引用，
接上去的顺序是 **本层 `tools/` 备料 → fork `configure.cmd` → `build.cmd`**。

## 层里有什么（速览）

| 类别 | 内容 |
| --- | --- |
| 头 | `umbrella.h` + `r507/{dt,bf16,blas-ex,stream,sparse}.h`；`hipblaslt/`（18 个）、`hipblas-common/`、`miopen/`、`hip/hip_fp8.h`、shadow 的 `amd_detail/amd_hip_bf16.h` |
| 桩 | `hipblaslt_stub.cpp`（15 个 C API + 2 个 ext + hipsparse 错误串）、`hipblas_batched_stub.cpp`（16 个 `__imp_` 槽）、`miopen_ops_stub.cpp`（9 个）、`ocml_host_shim.cpp`（28 个）、`pystub.c`（`PyInit__C`） |
| 垫片 | `bin/hipcc-compat.bat`（绕开 perl，并补默认 `-O2`）、`bin/hipconfig-compat.bat` |
| 接线 | `cmake/rocm-compat.cmake`：`rocm_compat_attach()` / `rocm_compat_attach_stubs()` / `rocm_compat_stub_sources()`，`ROCM_COMPAT_LINK_STUBS=OFF` 可关桩 |
| 补丁 | `patches/series/`（2.10 的 5 个：CMake 5 文件、`cuda/TensorTopK.cu`、`c10/CMakeLists.txt`、`cuda/KernelUtils.cuh`、`cuda/detail/CUDAHooks.cpp`）与 `patches/series215/`（2.15 的 12 个），均由 fork 分支导出；`overrides/` 已清空，`.hip` 一律由 hipify 现生成 |
| 运行期层 | `runtime/`：`src/hip57_runtime_shim.cpp`（6 个手写入口 + Prop57→R0600 转换）+ `src/forwarders.h`（119 条转发）+ `build.ps1` / `verify-runtime.ps1` / `examples/triton-smoke.py` |

## 已知做不通（详见 MANUAL 第 8 节）

- **批量线代**（`qr/lu_factor/lu_solve/inv/solve` 的批量调用）：5.7 没有那 16 个 `*Batched` 符号，只能给返回 1 的桩。
- **MIOpen 真库不在层里**：层只提供 MIOpen 头与 C API 桩（`ROCM_COMPAT_MIOPEN_API_STUB`，用真库时必须 `OFF`，否则 LNK2005）。
  真库已另行自编（5.7.1 源码 → 362 MB `MIOpen.dll`）并接进 torch 2.15：conv/BN 前后向走 `aten::miopen_convolution`，
  ResNet18 训练 3.1× / 推理 4.9×，详见 `C:\TheRock\gfx906-windows.md` §12/§13。发版所需的 9 个补丁见 §14。
- **hipBLASLt 真库**：Windows SDK 到 7.1.1 都没有，只用于过链接；`addmm` 始终走 rocBLAS。
- **gfx906 不在 hipBLASLt 架构白名单**，即使将来有真库也拿不到它的 kernel。
