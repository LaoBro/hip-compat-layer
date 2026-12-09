# hip-compat-layer 使用说明书

> 目录名/仓库名统一为 `hip-compat-layer`；代码里的标识符仍是 `rocm-compat`（
> `include/rocm-compat/`、`cmake/rocm-compat.cmake`、`rocm_compat_attach` 等）——
> 那是被补丁引用且已进构建缓存的接口名，**不随仓库名变**。

适用：**用旧版 HIP SDK（以 5.7 / Windows 为基准）编译"按新版 ROCm 写"的工程**。
已验证对象：PyTorch 2.10.0（上游 `449b176`）与 `ROCm/pytorch release/2.10`（AMD fork），
均为 Windows 10 + gfx906（MI50 32G）+ HIP SDK 5.7；fork 侧 530/530 编过并冒烟通过（见 §11）。

本说明书的章节编号与 `verify.ps1` 的输出编号**一一对应**：
脚本报 `第 2 节 FAIL`，就翻到本文第 2 节看那一项是怎么设计的、坏了会怎样。

```
pwsh -File verify.ps1                      # 只验层（秒级）
pwsh -File verify.ps1 -SrcDir <torch 树>   # 加验源码树与补丁
pwsh -File verify.ps1 -SrcDir <树> -BuildDir <构建树>   # 加验构建树
```

先读第 7 节（故障排查表）也很划算：绝大多数"编不过"都能在那里三行内定位。

---

## 0. 这份层解决什么问题

新版 ROCm 工程的代码里到处假设了 6.x 才有的东西，而 5.7 没有。缺口分四类，
**全部收在层里，不改业务代码**：

| 缺口 | 5.7 的实际状态 | 层的对策 |
| --- | --- | --- |
| 头文件缺失 | 没有 `hipblaslt/`、`hipblas-common/`、`miopen/`、`hip/hip_fp8.h` | 提供头（声明齐全，实现靠桩） |
| 枚举与签名漂移 | `hipDataType` 取值范围只有 [0,31]、`hipStreamWaitEvent` 只有三参、`hipDeviceProp_t` 缺 `uuid`/`regsPerMultiprocessor` | `include/rocm-compat/r507/*.h` + `umbrella.h` 版本门控 |
| 库不存在 → 链接期缺符号 | 27 个未定义符号（hipblasLt 全套、hipsparse 错误串、16 个 batched hipBLAS、9 个 MIOpen 算子、`PyInit__C`） | 5 个桩源，由 CMake `target_sources` 编进目标 |
| SDK 头自身有缺陷 | `amd_hip_bf16.h` 6 个函数漏 `inline` → 200+ TU 一起链接报 duplicate symbol | shadow 一份修好的头，靠 `-I` 顺序盖过原文件 |

设计原则三条：

1. **只加不换**。全部靠 `-I` 顺序、`/FI` 预包含、链接期补符号实现，SDK 一个字节都不动
   （`C:\rocm57` 本来也不可写：实测 `Access denied`）。
2. **对高版本透明**。`umbrella.h` 里所有适配都在 `HIP_VERSION_MAJOR < 6` 门控内，
   将来换到 6.x/7.x 的 SDK，这个层自动变成空操作，不用删。
3. **不手工改构建产物**。桩走 `target_sources`，重跑 configure 不会丢；往 `build.ninja`
   里塞 obj 的做法在早期用过，任何一次 CMake 重生成都会被冲掉。

### 怎么接（三步）

```cmake
# 1) configure 时告诉工程层在哪
#    -DROCM_COMPAT_DIR=<层根目录>
# 2) 目标创建之后引入
include(${ROCM_COMPAT_DIR}/cmake/rocm-compat.cmake)
# 3) 逐个挂上（HIP 目标 + 会间接吃 hipblaslt/miopen 头的宿主目标）
rocm_compat_attach(torch_hip)
rocm_compat_attach(torch_python)
```

`rocm_compat_attach()` 一次做三件事：加 `-I<层>/include`、加 `/FI<层>/include/rocm-compat/umbrella.h`、
把 5 个桩编进该目标。

**`-I` 和 `/FI` 必须成对挂。** 只挂 `-I` 不挂 `/FI` 时伞头里的重载和宏全不生效，
症状是"明明写了适配却还报 no matching function"。`clang-cl` 不认 `-include`（会当成输入文件），
只能用 `/FI`。

`-DROCM_COMPAT_LINK_STUBS=OFF` 可以整体关掉桩注入（只编 CPU 目标时用）。

---

## 1. 环境与前置条件（对应第 1 节）

| 需要 | 说明 |
| --- | --- |
| HIP SDK 5.7 | 默认 `C:\rocm57`，可用 `-HipPath` 指定。判定标准：`include/hip/hip_version.h` 里有 `HIP_VERSION 5.7.x` |
| device lib | `<SDK>/amdgcn/bitcode/ocml.bc` 必须存在，否则设备端链接会缺 `__ocml_*` |
| clang | `<SDK>/bin/clang++.exe`（5.7 自带 ROCm clang 17） |
| PowerShell | 7.x 优先；5.1 也能跑 `-Fast`，第 5/6 节会自动跳过（依赖 `ForEach-Object -Parallel`） |
| perl | **不需要**。5.7 的 `hipcc.bat` 靠 perl 跑 `hipcc.pl`，Windows 上通常没有，层用 `bin/hipcc-compat.bat` 绕开 |

脚本在第 1 节会顺手导出 `HIP_PATH` / `ROCM_PATH` / `HIP_PLATFORM=amd` / `HIP_DEVICE_LIB_PATH`，
并把 `PYTORCH_ROCM_ARCH` 默认设为 `gfx906`（已存在则不覆盖）。

> 换卡 / 换架构时，`PYTORCH_ROCM_ARCH` 必须在 configure 时就设对，它决定 `--offload-arch`。

### 关于运行时 `amdhip64.dll`（gfx906 + Windows 的必读项）

Windows 上系统里通常有**三份同名 `amdhip64.dll`**，Description 都写着 "amdhip64 5.7 Runtime"，
但只有与 SDK 同代构建的那份能用：

| 来源 | 大小 | 文件版本 | 结果 |
| --- | --- | --- | --- |
| 23.Q4 安装包 `Packages\Drivers\Display\WT6A_INF\AMDOCL\` | 21,746,736 | 10.0.3592.0 | **可用** |
| DriverStore `amdocl.inf_amd64_54dbe7c7…` | 19,433,984 | 10.0.3584.0 | 崩 |
| DriverStore `amdocl.inf_amd64_c72beb59…` | 19,435,536 | 10.0.3584.0 | 崩 |

崩的形态是 `hipMalloc` 阶段 0xC0000005，日志里 `linking module flags 'amdgpu_code_object_version':
IDs have conflicting values` → `Couldn't create blit kernels`。**枚举能过、`hipInfo` 正常**，
所以"设备能识别"不能当可用标准。判别办法：跑一次 vecadd + 一次 rocBLAS sgemm，两步都过才算可用
（基线：2048³ sgemm ≈ 1.96 ms / 8.8 TFLOPS）。

处理方式是把可用那份放进独立目录并**前置到 PATH**（不要覆盖 SysWOW64/DriverStore，会被驱动安装改回去）。
本机位置：`C:\TheRock\experiments\hip906\runtime57\amdhip64.dll`。

---

## 2. 层里有什么（对应第 2 节）

`verify.ps1` 第 2 节逐项检查下面这些东西：**文件在不在、符号够不够、CMake 有没有接全**。
共 31 项必需文件 + 十余条内容断言。

### 2.1 头文件层

| 路径 | 内容 | 为什么必需 |
| --- | --- | --- |
| `include/rocm-compat/umbrella.h` | 入口伞头：版本门控、纠正算错的 `ROCM_VERSION`、定义 `ROCM_COMPAT_HAS_PROP_UUID/REGS` | 所有适配的总开关，靠 `/FI` 强制预包含 |
| `r507/dt.h` | 新版 `hipDataType` 多余取值 → 5.7 的 `hipblasDatatype_t` | 5.7 的枚举范围只有 [0,31]，2.10 里 fp8/fp4 占位值 28/29/33/500 越界，编译直接报错 |
| `r507/bf16.h` | `__hip_bfloat16_raw` 等 6.x 裸位类型 + 双向隐式转换 | 新版头/内核代码直接摸 `_raw` 成员 |
| `r507/blas-ex.h` | hipBLAS ex 新 API 垫片 | 5.7 的 `hipblas.h` 没有 ex 段 |
| `r507/stream.h` | 两参 `hipStreamWaitEvent(stream, event)` 重载 | 5.7 只有三参版本 |
| `r507/sparse.h` | hipSPARSE 新接口垫片 | 同上 |
| `include/hipblaslt/`（18 个） | hipBLASLt 全套声明：`hipblaslt.h`、`hipblaslt-ext.hpp`、`types`、`experimental/`、`float8`、`e8m0`、`local-kernel` 等 | Windows 版 SDK 从来没有这个库，但工程无条件 `#include` |
| `include/hipblas-common/hipblas-common.h` | `hipblasComputeType_t` 等公共枚举 | 同上 |
| `include/hip/hip_fp8.h` | fp8 类型 | 5.7 没有 |
| `include/miopen/{miopen.h,version.h}` | MIOpen 桩头：只给 Python 侧要用的枚举与版本宏（2.0.0） | 工程按 `miopen_FOUND` 判断，头存在但库不存在 → 必须让"能找到头但关闭库"成立 |
| `include/hip/amd_detail/amd_hip_bf16.h` | **生成物**（shadow SDK 同名头） | 见 2.4 |

`r507/bf16.h` 只在 hipcc 编译的 TU 里定义实体，宿主 TU 只拿声明——否则会把 SDK 的非 inline 函数
带进宿主目标，引发重复符号。

### 2.2 链接期桩（5 个源文件）

| 文件 | 补什么 | 数量 | 行为 |
| --- | --- | --- | --- |
| `src/hipblaslt_stub.cpp` | hipblasLt C API + `hipblaslt_ext::getAllAlgos/getIndexFromAlgo` + `hipsparseGetErrorString` | 15 + 2 + 1 | 返回 `NOT_SUPPORTED` / 空算法集 / 固定字符串 |
| `src/hipblas_batched_stub.cpp` | `hipblas{S,D,C,Z}{getrf,geqrf,gels,getrs}Batched` | 16 | 定义 `__imp_` 引导槽，统一指向返回 1 的 `compat_hipblas_batched_unavailable` |
| `src/miopen_ops_stub.cpp` | `at::native::miopen_*` | 9 | 调用即抛（`compiledWithMIOpen()` 修好后不会走到） |
| `src/ocml_host_shim.cpp` | `__ocml_*_f32` 主机侧符号 | 28 | 转发到 `std::` 同名函数（Windows 没有 libdevice） |
| `src/pystub.c` | `PyInit__C` | 1 | `PyMODINIT_FUNC` 直接导出，等价于上游 `torch/csrc/stub.c` |

三条容易踩的实现细节，改桩时别改坏：

- **`hipsparseGetErrorString` 必须是 C++ 链接**（`?hipsparseGetErrorString@@YAPEBDW4hipsparseStatus_t@@@Z`），
  定义要放在 `extern "C"` **之外**；`hipsparseStatus_t` 用 `#ifndef HIPSPARSE_H` 保护，
  否则会和 SDK 头的 typedef 撞。
- **batched 族必须给 `__imp_` 槽**：调用方的 `dllimport` 声明生成的是 `call [__imp_xxx]`，
  只给普通函数定义会链接不上。
- **`pystub.c` 的 Python include 用源文件级属性加**，不要动目标的 include 列表——
  否则该目标所有 TU 的命令行都变，触发整目标重编。

### 2.3 CMake 接线（`cmake/rocm-compat.cmake`）

| 函数 | 作用 |
| --- | --- |
| `rocm_compat_stub_sources(<out>)` | 返回 5 个桩源路径 |
| `rocm_compat_attach_stubs(<target>)` | 只挂桩（`ROCM_COMPAT_LINK_STUBS=OFF` 时为空操作） |
| `rocm_compat_attach(<target>)` | 头路径 + `/FI umbrella.h` + 桩，一次接全 |

`verify.ps1` 会检查这三个函数都存在、`ROCM_COMPAT_LINK_STUBS` 开关存在、5 个桩全部被映射引用。

### 2.4 SDK 补丁：为什么 shadow 而不是改 SDK

`patches/apply-sdk-patches.ps1` 把 `<SDK>/include/hip/amd_detail/amd_hip_bf16.h` 复制到层里改两处：

1. 给 6 个函数补 `inline`（`__float2bfloat16`、`__double2bfloat16`、`__bfloat1622float2`、
   `__float22bfloat162_rn`、`__high2float`、`__low2float`——同文件的 `__bfloat162float` 是有 `inline` 的，
   明显是漏写）。不补的后果：每个包含该头的 TU 都发出强符号，链接时报 6 个 duplicate symbol。
2. 3 个裸文件名 `#include "xxx.h"` 改成绝对路径，否则 shadow 文件找不到原目录里的兄弟头
   （`amd_hip_vector_types.h` / `device_library_decls.h` / `math_fwd.h`）。

生成物 31,667 B，指纹固定；重跑脚本是幂等的，`backup/` 里留原文件。

### 2.5 两个垫片与三个脚本

| 文件 | 作用 |
| --- | --- |
| `bin/hipcc-compat.bat` → `bin/hipcc_compat.py` | 替代依赖 perl 的 `hipcc.bat`；调用方没给 `-O*` 时补 `-O2`（5.7 在 Windows 上不给 `HIP_HIPCC_FLAGS_RELEASE` 赋值，设备端默认 `-O0`，性能差一倍以上）；`ROCM_COMPAT_OPT` 可覆盖 |
| `bin/hipconfig-compat.bat` | 替代 `hipconfig.bat`，`--platform` 输出 `amd` |
| `verify.ps1` | 本文对应的自检脚本 |
| `repair-hipcc.ps1` | 修 `hipcc.bat.bat` 死路径（见第 4 节） |
| `make-stubs.ps1` | 脱离 CMake 单独编 5 个桩，用来区分"桩源码问题"和"接线问题" |

### 2.6 运行期层 `runtime/`（第二种模式）

上面的 2.1–2.5 都服务于**编译期**：源码在手，层通过 `-I` / `/FI` / `target_sources` 参与编译。
`runtime/` 解决另一类对象——**二进制已经编好**，只是按新 ROCm 的 DLL 名和 ABI 去找 HIP。它不参与编译，
只顶替一个 DLL 名字，所以对调用方的源码零要求（triton-windows 就是这样跑起来的）。

| 文件 | 作用 |
| --- | --- |
| `src/hip57_runtime_shim.cpp` | 全部逻辑：6 个手写入口 + `Prop57 → Prop63` 布局转换 + 真实库定位 |
| `src/forwarders.h` | 生成物，119 条 `#pragma comment(linker, "/export:x=amdhip57.x")`，别手改 |
| `gen-forwarders.py` | 扫目标二进制的导入表 → 重生成转发表与 `missing.txt`（换调用方只改 `--roots`） |
| `build.ps1` | 一次 `cl /utf-8 /LD`，产出 `bin/amdhip64_{compat,6,7}.dll`（同一二进制三个名字） |
| `verify-runtime.ps1` | 层自检：产物就位 → 导出面 → 符号探针 → 属性布局（`-SkipGpu` 可只验符号面） |
| `examples/triton-smoke.py` | 端到端：向量加 + `tl.dot`，与 rocBLAS 对速 |

三个必须记住的约束（都是实测踩出来的）：

1. **转发只解析已加载模块**。`amdhip57.dll` 没进进程时，`GetProcAddress` 返回 127，即使那个符号 5.7 明明有。
2. **`PATH` 对 `ctypes.CDLL` 无效**。Python 3.8+ 调 `SetDefaultDllDirectories`，依赖只能靠 `os.add_dll_directory`。
   这会伪装成"同一个 DLL，`LoadLibraryW` 成功、`ctypes.CDLL` 报 126"。
3. **设备代码格式不属于 ABI**。目标若自带整套新运行库（wheel 里带 `_rocm_sdk_core`），本层最多做到"能枚举设备、
   能 `hipMalloc`"；kernel 用 7.x 新容器（`.kd` / zstd），5.7 的 HSA 启动即 `hipErrorInvalidDeviceFunction`。这类对象只能重编。

---

## 3. 源码树与补丁（对应第 3 节）

层管"头/库/符号"，还有一批改动必须在工程源码里。这些改动**已固化在 `patches/`**，
一条命令打回（幂等，`-Verify` 只检查不改）：

```powershell
cd <层>\patches
.\apply-torch210-patches.ps1 -Verify   # 检查
.\apply-torch210-patches.ps1           # 应用
```

拆成两种形式，原因不同：

| 形式 | 内容 | 为什么这样 |
| --- | --- | --- |
| `series/*.patch` | 打在**真源文件**上：5 个 CMake 文件 + `cuda/TensorTopK.cu` + `c10/CMakeLists.txt` + `cuda/KernelUtils.cuh` + `cuda/detail/CUDAHooks.cpp` | 有 base、有 diff、有 blame；`git apply --check -R` 可反证与工作树逐字节吻合 |

**`overrides/` 已经没有了。** 早期那份清单最多到 10 个整文件覆盖，2026-12-04 清零：

| 原 override | 手改量 | 现在在哪 |
| --- | --- | --- |
| `aten/src/ATen/hip/HIPBlas.cpp` | 56 处类型名 | 层：`umbrella.h` 预包含 `<hip/hip_complex.h>`，源码零改动 |
| `c10/hip/HIPMallocAsyncAllocator.cpp` | 2 处补 `, 0` | 层：`c10_hip` 也接上兼容层，`r507/stream.h` 的两参重载生效 |
| `aten/src/ATen/native/hip/KernelUtils.cuh` | 2 处 `__half2` | `series/0004`（改 `cuda/` 源，函数体语义层补不出来） |
| `aten/src/ATen/hip/detail/HIPHooks.cpp` | 8 行 | `series/0005`（同上，且与 HIP 版本无关） |

判据是"差异在哪一层"：类型名/缺失重载这类能由头文件补的进层；落在函数体、控制流里的只能改源文件。

重建代价（本机实测，`build210` 上的边数）：

| 改的文件 | 重建边数 | 时间 |
| --- | --- | --- |
| `cuda/TensorTopK.cu` → `hip/TensorTopK.hip`（单点 `.hip`） | 1 个 TU + 重链接（实测 8 条边） | 1.0 min |
| `cuda/KernelUtils.cuh` → 被广泛包含的头 | 256 条边（约 218 个 TU） | 约 25 min |
| `umbrella.h`（强制预包含，改了就是全量） | 全部 HIP 目标 | 与全量构建同量级 |

装回 `.hip` 时会把文件的 `LastWriteTime` 置为当前时间（`hipify-one.ps1 -Write` / 覆盖脚本都这么做）。`Copy-Item` 默认连同源文件的旧时间戳一起复制，若目标的 `.obj` 恰好比它新，ninja 会认为没变、跳过重编，留下静默的旧二进制——这一条曾经是隐患。

**顺序必须是 hipify → apply。** 先打 `series` 再 hipify；反过来会被产出的 `.hip` 覆盖掉。

改动内容（细节见 `patches/README.md`）：

- `CUDAHooks.cpp` 的 `compiledWithMIOpen()` 改为按 `#ifdef USE_MIOPEN` —— 否则 conv/BN 会被路由到不存在的 MIOpen。
- `LoadHIP.cmake` 补 `HIP_VERSION_CLEAN` 的 `else()` 分支、`ROCM_VERSION_DEV_INT` 不计构建号、三个 `find_package` 降 QUIET —— 否则 `torch.version.hip=None`、算出 8.2.7 这种假版本。
- `caffe2/CMakeLists.txt` / `torch/CMakeLists.txt` 各加一次 `rocm_compat_attach()`；`c10/CMakeLists.txt` 给 `c10_hip` 也加一次。
- `cmake/Dependencies.cmake` 给 `--offload-compress` 加版本门控、把 MIOpen/hipblaslt 移出链接列表。
- `aten/src/ATen/CMakeLists.txt` 把 `native_miopen`/`miopen` 源列表包进 `if(USE_MIOPEN)`。
- `cuda/KernelUtils.cuh` 的 `__half2` 用双参构造（5.7 的 `x/y` 是 `unsigned short`，直接赋 `__half` 编不过；CUDA 同样支持双参构造）。
- `TensorTopK.cu` 的 `maxBlocksPerMultiProcessor` 折算（见第 9 节）。

`verify.ps1` 第 3 节会告诉你：HEAD 是什么、hipify 跑了没有（产物数量）、`series` 里每个补丁是"还没打"还是"已打"。

---

## 4. 构建树一致性（对应第 4 节）

configure 之后，检查"层有没有真的接进构建"：

| 检查 | 期望 |
| --- | --- |
| `CMakeCache.txt` 里 `ROCM_COMPAT_DIR` | 等于层路径 |
| `build.ninja` 里层路径出现次数 | > 0（越大越好，说明每个目标的 `-I` 都进去了） |
| 桩对象 | ≥ 5 个 `*.obj`（证明 `target_sources` 生效，而不是手塞） |
| `build.ninja` 里 `.rsp` 手工注入 | 0 处 |
| `-DROCM_VERSION` | 5.7 应为 `50700`；出现 8xxxx 说明 `LoadHIP` 的版本算法没被补丁纠正 |
| `HIP_HIPCC_EXECUTABLE` | 全部指向 `hipcc-compat.bat` |
| `hipcc.bat.bat` | 0 个 |

### `hipcc.bat.bat`：一个必须知道的坑

5.7 的 `cmake/FindHIP.cmake` 在 `if(NOT UNIX)` 下**无条件**给 `HIP_HIPCC_EXECUTABLE` 追加 `.bat`，
而配置过程中 `find_package(HIP)` 会被执行多次（`LoadHIP` 一次、`hip_add_library` 每个目标又一次），
于是叠成 `hipcc.bat.bat`、甚至 `.bat.bat.bat`——指向不存在的文件。

- `configure` 能过，`ninja` 也不一定报错（老对象比规则新，不会重编）；
- 但**任何一次 HIP 对象重编都会整批失败**，报 `'C:\rocm57\bin\hipcc.bat.bat' 不是内部或外部命令`。

SDK 目录不可写，改不了源头，所以层里配了修复脚本：

```powershell
pwsh -File repair-hipcc.ps1 -BuildDir <构建树> [-WhatIf]
```

它把 `*.obj.cmake` 里那行改成垫片路径，并**把文件 mtime 还原**——否则 ninja 认为命令变了，
触发全量重编。实测这台机器上一次 configure 产生 257 个中枪文件，修完待办边仍是 1 条。

**每次 configure 之后都该跑一次**（configure 会重算 obj.cmake，可能又写回 `.bat.bat`），
跑完用 `verify.ps1` 第 4 节确认归零。

---

## 5 / 6. 语法检查与设备端编译（对应第 5/6 节）

这两节默认不开（要 `-SrcDir` + `-BuildDir` + 有 VS 2022 BuildTools + pwsh 7），因为很慢。

- **第 5 节**：从 `compile_commands.json` 里挑出 HIP 相关 TU，去掉 `/Fo`/`/Fd` 后加
  `-fsyntax-only` 编一遍，用来抓头文件层面的错误（不用等链接）。
  结果按"层指纹 + 命令哈希"缓存，改层即失效。
- **第 6 节**：挑几个代表性 `.hip.obj.cmake` 真编设备端对象（`-Full` 是全量）。
  用来确认"设备端能 codegen"，而不是只过了宿主语法。

这两节失败通常意味着**环境**问题（clang/device-lib/VS 不全），而不是层的问题——
先看第 1 节是否全绿。

---

## 7. 故障排查（症状 → 判定 → 修法）

| 症状 | 判定 | 修法 |
| --- | --- | --- |
| `'C:\rocm57\bin\hipcc.bat.bat' 不是内部或外部命令` | 双 `.bat` | 跑 `repair-hipcc.ps1` |
| `clang: error: unknown argument: '--offload-compress'` | 5.7 不认这个 flag | 确认 `Dependencies.cmake` 补丁已打 |
| `hipblaslt/hipblaslt.h: No such file` | 层没接上 | 检查 `-DROCM_COMPAT_DIR` 与 `rocm_compat_attach()` |
| `no matching function for call to hipStreamWaitEvent(s, e)` | 只挂了 `-I` 没挂 `/FI` | 用 `rocm_compat_attach()`，别手写 include |
| `duplicate symbol: __float2bfloat16` | shadow 头没生效或顺序不对 | 跑 `apply-sdk-patches.ps1`，确认层 `-I` 在 SDK 之前 |
| `undefined symbol: hipblasLtMatmul` 等 27 个 | 桩没编进目标 | 确认 `ROCM_COMPAT_LINK_STUBS` 没被关、桩对象 ≥5 |
| `dynamic module does not define module export function (PyInit__C)` | 缺 `pystub.c` | 确认 `torch_python` 挂了 `rocm_compat_attach` |
| `torch.version.hip` 为 `None` | `HIP_VERSION_CLEAN` 空串 | 打 `LoadHIP.cmake` 补丁 |
| `TORCH_USE_HIP` 没定义 / 只编出 CPU | configure 缺 `ROCM_PATH` | 用完整的 configure 脚本，别裸跑 `ninja` |
| 链接报 `too many errors emitted` 只看到 20 个 | `lld-link` 默认 `errorlimit=20` | 加 `/errorlimit:0` 看全量 |
| 一次 reconfigure 后几百个对象待重编 | 目录 mtime 变新（ninja 把目录也当输入） | 回退生成文件与目录 mtime；或只改需要的文件，别整树 touch |
| `HIPBLAS_STATUS_NOT_INITIALIZED` 出现在批量 `qr/lu/solve/inv` | 正常，见第 8 节 | 批量走 CPU，或改小 batch（某些 fork 的 `gels_looped` 路径不碰 batched） |

---

## 8. 已知限制（别当成 bug 去修）

1. **批量线代不可用**：`hipblas{S,D,C,Z}{getrf,geqrf,gels,getrs}Batched` 这 16 个符号在 5.7 的
   `hipblas.dll` 导出表和 `.lib` 导入表里都不存在，rocBLAS 也没有等价物 → 只能给返回 1 的桩。
   影响 `torch.linalg.{qr,lu_factor,lu_solve,inv,solve}` 的批量调用；
   单矩阵调用、`svd/svdvals/eigh/cholesky/matrix_exp` 不受影响（走 rocSOLVER/hipSOLVER）。
2. **Windows 版 HIP SDK 没有 MIOpen 和 hipBLASLt**（到 7.1.1 仍是 "Not Available"）：
   **MIOpen 已由本机自编补上**（5.7.1 源码 → 362 MB `MIOpen.dll`，conv/BN 前后向已接进 torch 2.15，
   ResNet18 训练 3.1× / 推理 4.9×，见 `gfx906-windows.md` §12/§13）——但它不在本层里，本层只提供头与桩；
   用真库时 `ROCM_COMPAT_MIOPEN_API_STUB=OFF`，否则 LNK2005。hipBLASLt 仍然没有，
   只是过链接，不会真被调用（`isGloballyDisabledAddmmCudaLt()` 的架构白名单不含 gfx906，强设
   `TORCH_BLAS_PREFER_HIPBLASLT=1` 会被 `Context.cpp` 覆盖回 `Cublas`）。
3. **`eig` 需要 MAGMA**，未编；`torch.compile` 需要 triton，Windows 没有；
   profiler 需要 kineto，本工程 `USE_KINETO=OFF`；分布式 `USE_DISTRIBUTED=OFF`。
4. **gfx906 自 ROCm 6.0 起进维护模式**，5.7 是最后一个完整支持版。新 runtime 枚举不到 gfx906
   （PAL 层的 `supportedPalDevices` 表里已无 gfx9，见第 10 节）。

---

## 9. 移植到别的 SDK / 架构 / 工程

| 场景 | 要动什么 |
| --- | --- |
| **换 5.7.x 小版本** | 不用动。`umbrella.h` 按 `HIP_VERSION_MAJOR < 6` 门控，5.7.x 全命中 |
| **换 6.x / 7.x SDK** | 层自动失效（门控全关）。此时应该删掉 `-DROCM_COMPAT_DIR` 走原生路径，桩也随之不需要 |
| **换架构（如 gfx90a）** | 层与架构无关；但要改 `PYTORCH_ROCM_ARCH`。若目标架构在 hipBLASLt 白名单内，桩就必须换成真库（桩返回 `NOT_SUPPORTED` 会让 addmm 报错） |
| **换工程（非 PyTorch）** | 只需要第 0 节三步；`src/miopen_ops_stub.cpp`、`pystub.c` 这些是 PyTorch 专用，可整文件去掉，其余头/桩通用 |
| **换操作系统** | Linux 上这些缺口大多不存在（有 hipBLASLt/MIOpen），层无意义 |

---

## 10. 背景：为什么不能直接编官方新版（gfx906 + Windows）

这一层能成立的前提是"有 5.7 的运行时能用"。而 TheRock/ROCm 主线在 Windows 上对 gfx906 是
**结构性不支持**，不是被策略禁用：

- Windows 的 HIP 不做 KFD/ROCr，设备枚举走 PAL：`hipInit → PalDeviceLoad() → Device::create()`，
  后者用 PAL 报上来的 `gfxTriple` 查 `paldevice.cpp` 里的硬编码表 `supportedPalDevices[]`；
  该表只有 gfx1010 起的条目，**没有 gfx9**，查不到就 `return false` → 一个设备都不注册。
- 删除这批表项的是 `ROCm/rocm-systems@52a1f5d`，标题 `SWDEV-507967 - Deprecate gfx9, gfx8, gfx7 on Windows`，
  同时把 PAL 接口主版本从 872 抬到 910，并清掉 `pal*.cpp` 里的 gfx9 分支。
- 即便加回表项也没用：PAL 头的 `AsicRevision` 枚举里连 `Vega20` 都没有（写进代码是**编译错误**），
  CLR 侧 `pal::Settings::create()` 的 `switch` 也只列 gfx10/11/12，`default:` 直接 `assert`。

所以本项目走的是"**5.7 老栈 + 源码侧适配**"，而不是"编一个新 ROCm"。这也是为什么层要按
5.7 的实际能力来设计（缺 MIOpen→走回退、缺 batched→给桩），而不是假装它们存在。

---

## 11. 验证数据（本机实测，供对照）

| 项 | 结果 |
| --- | --- |
| 产物 | `torch_hip.dll` 348.5 MB、`torch_cpu.dll` 162.4 MB、`torch_python.dll` 22.4 MB |
| 导入表 | `torch_python.dll` 只依赖 `shm/python311/torch_hip/torch_cpu/c10_hip/amdhip64/c10`，**无 hipblaslt/miopen** |
| 数值（vs CPU double） | matmul 512³ 绝对 4.11e-05（相对 3.70e-07）、conv2d 5.97e-06（2.56e-07）、BN/Linear 0 |
| 训练 | 15 步 conv+bn+SGD，loss 2.2951 → 1.8921，GPU/CPU eval 差 0.0 |
| 性能 | matmul 2048³ 1.99 ms / 8.64 TFLOPS；4096³ 14.15 ms / 9.71 TFLOPS；`copy_` 897 GB/s；conv 0.70 ms |

同层编 `ROCm/pytorch release/2.10`（AMD fork），同一台机器：

| 项 | 结果 |
| --- | --- |
| 构建 | 530/530 全绿，31.4 分钟（`-j8`），`torch_hip.dll` 349.9 MB / `torch_python.dll` 22.4 MB |
| 版本 | `torch.__version__=2.10.0`、`torch.version.hip=5.7.32000`、`torch.cuda.device_count()=1` |
| 冒烟 | `AMD Radeon Pro VII`；matmul 1024² `max_err 2.7e-4`；conv2d 前向 `(4,8,32,32)` + 反向 `True`；`sum=1000.0` |
| 数值 | matmul 512³ 4.109e-05（相对 3.704e-07）、conv2d 5.971e-06、BN 0.0 —— 与上游逐位一致 |
| 训练 | loss 2.2951 → 1.8921、eval 差 0.0、1.43 ms/iter、VRAM 69 MB |
| 性能 | matmul 2048³ 9.02 TFLOPS、4096³ 9.68 TFLOPS、conv 2.64 TFLOPS、`copy_` 767 GB/s |
| 能力矩阵 | 25 项 OK，2 项预期 FAIL（triton、profiler） |
| 层侧改动 | 0 行 CMake、0 处接口；5 个源码补丁（CMake 5 文件、`TensorTopK.cu`、`c10/CMakeLists.txt`、`KernelUtils.cuh`、`CUDAHooks.cpp`），0 个 override |

`topk` 那个坑已修在层里，起因是**本层的 override 与 fork 实现错配**，不是上游 bug：层里整文件覆盖
`hip/TensorTopK.hip`（因为 5.7 缺 `maxBlocksPerMultiProcessor`），覆盖时用的是通用
（`#ifndef USE_ROCM`）实现，sbtopk 只按 `smem[0..3]` 假设声明 `smem[32]`；而 fork 的 `radixSelect`
已是"LDS 缓存 + 双缓冲"版，`countRadixAggregateCounts` 要 `2×32×4 = 256` 个 int。第一次 dispatch
就越界写、踩坏相邻的 `dataSmemSize`，内核永不返回 → 整机 TDR。

修法已经不是"再写一份 override"，而是**取消这份 override**：`TensorTopK` 的 5.7 折算改成
`cuda/TensorTopK.cu` 里的一处 guard（进 `patches/series`），`hip/TensorTopK.hip` 由 hipify 从该
`.cu` 产出（1103 行，带 ROCm 的 `reserveWarpSpace` + `smem[256]` 分支）。这样 `.cu` 与 `.hip`
不可能再分叉——分叉正是那次事故的全部原因。细节与复现见 `VERIFICATION.md`。

FP32 峰值约 13.4 TFLOPS，matmul 与带宽都接近硬件上限，说明运行时与内核是健康跑的；
conv 的落差完全来自没有 MIOpen。

---

## 12. 文件索引

```
rocm-compat/
├── README.md                 一页速览（接入 + 自检）
├── MANUAL.md                 本说明书
├── VERIFICATION.md           验证台账（已验证对象 + 实测数据 + 复现步骤）
├── verify.ps1                自检（第 1/2/3/4/5/6 节与本文编号对应）
├── repair-hipcc.ps1          修 hipcc.bat.bat
├── make-stubs.ps1            单独编桩
├── include/                  头文件层
│   ├── rocm-compat/          umbrella.h + r507/*.h
│   ├── hipblaslt/            18 个头
│   ├── hipblas-common/       hipblas-common.h
│   ├── miopen/               miopen.h / version.h
│   └── hip/                  hip_fp8.h、amd_detail/amd_hip_bf16.h
├── src/                      5 个桩
├── bin/                      hipcc / hipconfig 垫片
├── cmake/rocm-compat.cmake   接线
├── patches/                  series/（源码补丁）+ 三份脚本（apply / sync / hipify-one）
└── runtime/                  运行期 ABI 层（顶替 amdhip64_*.dll，见 2.6）
    ├── src/hip57_runtime_shim.cpp + forwarders.h
    ├── build.ps1 / verify-runtime.{ps1,py} / gen-forwarders.py
    └── examples/triton-smoke.py
```

层共 101 个文件、约 1.0 MB（不含 `build/` 与 `runtime/bin/`），可整目录拷走。
`runtime/bin/` 被 `.gitignore` 排除：产物由 `build.ps1` 现编，真实运行库由 `verify-runtime.ps1` 按本机路径就位。
