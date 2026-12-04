# series215 —— torch 2.15 在 HIP 5.7（Windows / gfx906）上的最小补丁集

与 `patches/series`（2.10 用）并列存在，互不影响。2.10 的 5 个补丁在 2.15 上有 3 个打不上，
因为对应代码在 2.13 前后被重写过，所以单独一套。基线见 `baseline.txt`。

| 补丁 | 作用 | 为什么必须在源码树里改 |
| --- | --- | --- |
| 0001 | 在 `caffe2/CMakeLists.txt` 的 `torch_hip`、`c10_hip` 目标后接 `rocm_compat_attach` | 兼容层的头路径、预包含、链接期桩都要挂到目标上；`c10_hip` 不接，`ROCM_VERSION` 不会被改回 50700，`HIPCachingAllocator` 会走进 `>= 70200` 分支 |
| 0002 | `cuda/TensorTopK.cu`：`regsPerMultiprocessor` / `maxBlocksPerMultiProcessor` 加版本门控 | 这两个字段 6.0 才进 `hipDeviceProp_t`，5.7 编译期直接报 no member；只影响 occupancy 估算 |
| 0003 | `cuda/int4mm.cu`：`__hip_bfloat16_raw` 加版本门控，低版本用 `__builtin_bit_cast` 构造同样的打包常量 | `__hip_bfloat16_raw` 6.2 才有，5.7 的 `hip_bf16.h` 里 0 处匹配 |
| 0004 | `torch/csrc/autograd/engine.cpp`：`pthread_atfork` 守卫改成 `#if !defined(_WIN32) && !defined(WIN32)` | clang++ 走 GNU 前端，只定义 `_WIN32` 不定义 `WIN32`，原来的 `#if !defined(WIN32)` 在 Windows 上仍成立，会去 include `<pthread.h>` |
| 0005 | 三个 AOTI shim（`torch/csrc/shim_common.cpp`、`shim_exception_state.cpp`、`inductor/aoti_torch/shim_common.cpp`）顶部 `#define EXPORT_AOTI_FUNCTIONS 1` | torch 顶层 `CMakeLists.txt:1404` 的 Windows 定义块挂在 `else()` 里（只有 MSVC 成立），非 MSVC 下 `AOTI_TORCH_EXPORT` 退化成 `__declspec(dllimport)`，定义函数即报错 |
| 0006 | `hip/tunable/GemmHipblaslt.h`：给两处越界的 `static_cast<hipDataType>(500 / 33)` 套 `#pragma clang diagnostic push/ignored` | clang 16+ 把 `-Wenum-constexpr-conversion` 从警告升级为硬错误；这两处是喂 linker 的 dummy 值，语义不变 |
| 0007 | `hip/linalg/HIPSolver.cpp`：拉入 `<rocm-compat/r507/solver.h>` | 5.7 的 hipsolver 用自己的枚举（`hipsolverOperation_t` / `hipsolverFillMode_t`），本文件按 6.x 的 hipblas 枚举写，共 51 处调用要兼容层做同名重载转型 |
| 0008 | `torch/headeronly/cuda/KernelUtils.h`：`__half2` 的 x/y 改成按位写（`ROCM_COMPAT_HALF2_SET`） | 5.7 的 `__half2.x/y` 是 `unsigned short`（`amd_hip_fp16.h:352`），6.x 才是 `__half`，直接赋值在 5.7 上类型不兼容 |

> 0006 / 0007 改的是 hipify 产物（`aten/src/ATen/hip/**`，git 不跟踪），补丁由
> `patches\gen-hipfile-patches.py`（脚本里路径按本机写死） 以「剥掉手加块后的 hipify 基线」为对照生成，
> 形式与普通补丁一致，`git apply` 可以照常打。

## 兼容层侧的配套改动（不在本目录）

- `include/rocm-compat/r507/sparse.h`：补 `hipsparseGetErrorString`（5.7 无此函数，6.x 才有）
  和 9 参 `hipsparseSpSV_solve`（5.7 只有 10 参、末位多一个 `externalBuffer`）。
- `include/rocm-compat/r507/solver.h`：hipsolver 枚举转型重载，共 55 个函数——手写 23 个
  （getrs / potrf / potrf_bufferSize / potrfBatched / sytrf），其余 32 个由 `patches\gen-solver-shim.py`
  按 5.7 头文件原声明自动生成（potrs / potrsBatched、ormqr / unmqr、syevd / heevd、
  syevj / heevjBatched 及各自的 _bufferSize）。两版枚举数值刻意对齐（111/112/113、121/122），
  所以转型是值保持的。

## 构建期的一个已知构造物

`torch_cpu` 的链接行里出现了一个裸 `-lm.lib`（来源未定位：全树 CMake 与 third_party 里
搜不到把 `m` 加进链接项的地方，`build.ninja` 里也只在 `torch_cpu` 这一条边出现）。
当前做法是往构建目录放一个 8 字节的空归档 `m.lib`（`spike215/stub-m.lib`，
构建脚本里 `if not exist m.lib copy` 自动补齐），`lld-link` 读它能过，不贡献任何符号。
等定位到真正的来源再决定是补库还是改 CMake 条件。

## 已知但未纳入补丁的一处

`torch/csrc/cuda/Module.cpp` 里 `&hipDeviceProp_t::regsPerMultiprocessor` 和 `::uuid`
在 5.7 上同样不存在，已在本机树里用 `TORCH_HIP_VERSION >= 601` 门控修掉，但**没有做成补丁**：
hipify 会整篇重写这个文件（`git diff` 里 2666/2658 行，忽略行尾后仍有 65/57 行是 hipify 的改名），
补丁无法与 hipify 产物共存。它只影响 `BUILD_PYTHON=ON` 的 pybind TU；当前 2.15 探针是
`-DBUILD_PYTHON=OFF`，不编到。启用 python 时的正确做法：hipify 之后再手工加这两个门控，
并用 `verify.ps1 -IgnorePybindGuards` 让自检不再报这一处。

## 用法

```powershell
pwsh -File patches\apply-torch210-patches.ps1 -Series patches\series215 -SrcDir D:\TheRock-probe\spike215\torch215
pwsh -File verify.ps1 -Fast -SrcDir <树> -BuildDir <构建树> -SeriesDir patches\series215 -IgnorePybindGuards
```

注意 0002 / 0003 改的是 `.cu`。改完必须对相应文件跑一次 `hipify-one.ps1 -Write`，
否则 `.hip` 还是旧的，编译看不出变化。0006 / 0007 直接改 `.hip` 产物，必须在 hipify
之后应用（`apply-torch210-patches.ps1 -Series patches\series215` 放在 hipify 之后即可）。
