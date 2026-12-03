# 来源与许可（NOTICE）

**本仓库是非官方项目，与 Advanced Micro Devices, Inc. 无关。** HIP、ROCm、hipBLASLt、MIOpen
是 AMD 的产品名称；本项目只是把它们公开提供的头文件与运行时缺口做了适配，不代表 AMD 立场。

本仓库自身由项目作者编写，以 **MIT** 许可发布（见 `LICENSE`）。

仓库中包含三类**非本项目原创**的文件，来源与许可如下。

## 1. AMD 头文件（MIT）

| 路径 | 来源 | 许可 |
| --- | --- | --- |
| `include/hipblaslt/`（18 个头） | ROCm hipBLASLt 头文件，原样 vendored | MIT，Copyright (C) 2022-2025 Advanced Micro Devices, Inc. |
| `include/hipblas-common/hipblas-common.h` | ROCm hipBLAS-common 头 | MIT，AMD |
| `include/hip/amd_detail/amd_hip_bf16.h` | 由 `patches/apply-sdk-patches.ps1` 从 HIP SDK 5.7 同名头生成 | MIT，Copyright (c) 2019-2023 AMD；**本仓库已修改**（6 个函数补 `inline`、3 处 `#include` 改绝对路径，文件头有说明） |

MIT 要求保留原始版权与许可声明——上述文件的文件头均已被保留，请勿在再分发时删除。

## 2. PyTorch 派生文件（BSD-3-Clause）

`patches/` 里不再有整文件覆盖的 hipify 产物（`overrides/` 已于 2026-12-04 清空并删除）。
原先那 4 份（`aten/src/ATen/hip/HIPBlas.cpp`、`aten/src/ATen/hip/detail/HIPHooks.cpp`、
`aten/src/ATen/native/hip/KernelUtils.cuh`、`c10/hip/HIPMallocAsyncAllocator.cpp`）的处理是：
能由兼容层头补的进层，改函数体的退回到 `cuda/` 源文件补丁，`.hip` 一律由 hipify 现生成。

（更早还有 `HIPSparseBlas.cpp`、`HIPEvent.h`、`HIPDataType.h`、`torch/csrc/cuda/Module.cpp`、
`torch/headeronly/macros/Macros.h` 五份，经比对确认与 `hipify` 产物逐字节一致、不含本项目改动，
已删除；它们的派生属性同属 PyTorch 的 BSD-3-Clause。）

上游许可：BSD-3-Clause，Copyright (c) 2016-present, Facebook, Inc. 及其贡献者。
`patches/series/` 下的补丁（`cmake/*`、`caffe2/CMakeLists.txt`、`c10/CMakeLists.txt`、
`torch/CMakeLists.txt`、`aten/src/ATen/CMakeLists.txt`、`aten/src/ATen/native/cuda/TensorTopK.cu`、
`aten/src/ATen/native/cuda/KernelUtils.cuh`、`aten/src/ATen/cuda/detail/CUDAHooks.cpp`）同样是针对
PyTorch 源码的修改，适用同一许可。

即：**把这些补丁用于 PyTorch 时，PyTorch 自身的 BSD-3-Clause 条款继续适用**；
本仓库不改变、也不再许可这些上游代码。

## 3. 本项目的桩与适配代码

`src/*`（5 个桩）、`include/rocm-compat/*`、`include/miopen/*`、`include/hip/hip_fp8.h`、
`cmake/rocm-compat.cmake`、`bin/*` 以及三个 PowerShell 脚本为项目原创。
其中 `include/miopen/miopen.h` 只是按 PyTorch 实际引用面写的**假声明**（版本号 2.0.0 是占位），
不含 MIOpen 实现，不能当作 MIOpen 可用的依据。

## 4. 未包含的内容

- HIP SDK 的 `amdhip64.dll` 等二进制运行时（体积大且有独立许可）不在仓库内。
- `patches/backup/` 里的 SDK 原文件备份被 `.gitignore` 排除，可用 `apply-sdk-patches.ps1` 重新生成。
