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
| 0009 | `cuda/detail/CUDAHooks.cpp`：`compiledWithMIOpen()` 收进 `#ifdef USE_MIOPEN`，否则返 `false` | 原实现恒返 `AT_ROCM_ENABLED()`（`HIPConfig.h` 里恒 1）。Windows 上没有真 MIOpen，conv 会选到 MIOpen 路径撞桩返回 NotImplemented，默认是直接报错而不回退 |
| 0010 | `torch/CMakeLists.txt`：①`LIBSHM_SUBDIR` 的选择条件 `if(MSVC)` → `if(MSVC OR WIN32)`；②`torch_python` 目标上补 `rocm_compat_includes` / `rocm_compat_preinclude_cxx` / `rocm_compat_attach_stubs`；③链接分支改成 `if(MSVC OR WIN32)`、斜杠参数仍只在 `if(MSVC)` 内加；④`TORCH_PYTHON_LINK_LIBRARIES` 补 `onnx_proto` | ①clang++ 不定义 `MSVC`，会去编 POSIX 版 libshm（缺 `poll.h`）；②`torch_python` 没吃到 `torch_hip` 的目标级头路径/预包含，缺 `hipblaslt/hipblaslt.h`、`hipEventRecordExternal` 等声明；③`/NODEFAULTLIB:`、`/LIBPATH:` 被 clang++ 当输入文件；④`onnx_library` 这个 interface 只带 `onnx` 不带 `onnx_proto`，`onnx_torch::*` 全 undefined |
| 0011 | `torch/csrc/utils/device_lazy_init.cpp`：两处 `#ifndef WIN32` → `#if !defined(WIN32) && !defined(_WIN32)` | 同 0004：clang++ 只定义 `_WIN32`，否则 Windows 上也去 include `<pthread.h>` 并调 `pthread_atfork` |
| 0012 | `torch/csrc/cuda/Module.cpp`：`sharedMemPerMultiprocessor` / `regsPerMultiprocessor` / `uuid` 三处属性注册加 `TORCH_HIP_VERSION >= 601` 门控，5.7 用 `maxSharedMemoryPerMultiProcessor` 或跳过；`__repr__` 里的 `prop.uuid` 同样门控 | 这三个字段 6.1 才进 `hipDeviceProp_t`，5.7 编译期 no member。只影响 `BUILD_PYTHON=ON` 时的 pybind TU |

> 0006 / 0007 改的是 hipify 产物（`aten/src/ATen/hip/**`，git 不跟踪），补丁由
> `patches\gen-hipfile-patches.py`（`TORCH_ROOT` / `PATCH_OUT` 两个环境变量，见脚本头）以「剥掉手加块后的 hipify 基线」为对照生成，
> 形式与普通补丁一致，`git apply` 可以照常打。

## 兼容层侧的配套改动（不在本目录）

- `include/rocm-compat/r507/sparse.h`：补 `hipsparseGetErrorString`（5.7 无此函数，6.x 才有）
  和 9 参 `hipsparseSpSV_solve`（5.7 只有 10 参、末位多一个 `externalBuffer`）。
- `include/rocm-compat/r507/solver.h`：hipsolver 枚举转型重载，共 55 个函数——手写 23 个
  （getrs / potrf / potrf_bufferSize / potrfBatched / sytrf），其余 32 个由 `patches\gen-solver-shim.py`
  按 5.7 头文件原声明自动生成（potrs / potrsBatched、ormqr / unmqr、syevd / heevd、
  syevj / heevjBatched 及各自的 _bufferSize）。两版枚举数值刻意对齐（111/112/113、121/122），
  所以转型是值保持的。
- `include/rocm-compat/umbrella.h`：`__activemask()` / `__match_any_sync()` 的垫片。clang 的 HIP
  单源编译会**在两个 pass 都对 device 函数体做语义分析**，所以垫片必须两 pass 都可见——
  device pass 返 `__builtin_amdgcn_read_exec()`，host pass 返 0；`__match_any_sync` 退化成
  "每 lane 只匹配自己"（只在 `KernelUtils.cuh` 的 warp 内 reduce 用到）。
- `include/miopen/**` + `src/miopen_api_stub.cpp`：MIOpen 的头/桩（方案 a，见下节）。
- `cmake/rocm-compat.cmake`：新增 `ROCM_COMPAT_MIOPEN_OPS_STUB` 开关（2.10 的
  `miopen_ops_stub.cpp` 提供 `at::native::miopen_*` 占位，2.15 编真源会重复定义，故传 OFF）、
  `rocm_compat_includes()`（只加头路径）、`rocm_compat_preinclude_cxx()`（只对 CXX 预包含 umbrella）。

## 没有 MIOpen 时怎么活下来

官方 ROCm fork 在 Windows 上是"自己把 MIOpen 编出来"（`windows_support.md` 里 MIOpen /
MIOpen Provider / MIOpen Legacy Plugin 全 ✅），源码里其实没有"不用 MIOpen"的开关：
`LoadHIP.cmake:58-66` 在 WIN32 下把 `miopen_DIR` 指到 `C:/opt/miopen/lib/cmake/miopen`，
`:343` 是 `find_package(miopen REQUIRED)`；`Dependencies.cmake:1063/1148`、
`aten/src/ATen/CMakeLists.txt:716-724`、`HIPHooks.cpp` 的 `compiledWithMIOpen()` 全是无条件的。
`-DUSE_MIOPEN=OFF` 基本是死开关。

探针采取的是 (a)：给兼容层 vendor 一份 5.7 的 `miopen.h`（`include/miopen/`，附自写的
`config.h` / `export.h` / `version.h`），用 `tools/gen-miopen-stub.py` 解析头文件生成
`src/miopen_api_stub.cpp`（175 个 C API 桩，含手写的 `miopenSetTensorDescriptorV2`、
`miopenSetConvolutionFindMode`——后者必须在 `extern "C"` 里，否则 C++ 修饰名对不上）。
conv 实际走回退路径（0009 让 `compiledWithMIOpen()` 返 false），数值与 CPU 一致。
代价是 conv/RNN 走 ATen 原生实现，性能不是最优；要性能就得真编 MIOpen。

## 构建期的一个已知构造物

`torch_cpu` 的链接行里出现了一个裸 `-lm.lib`（来源未定位：全树 CMake 与 third_party 里
搜不到把 `m` 加进链接项的地方，`build.ninja` 里也只在 `torch_cpu` 这一条边出现）。
当前做法是往构建目录放一个 8 字节的空归档 `m.lib`（由 fork 的 `tools/hip57-win/make-stub-m.py`
生成，`build.cmd` 每次自动补齐），`lld-link` 读它能过，不贡献任何符号。
等定位到真正的来源再决定是补库还是改 CMake 条件。

## 0012 与行尾的一个坑

`torch/csrc/**` 下的文件由 hipify **就地改写**，而 hipify 在 Windows 上以文本模式写盘，
产物是 CRLF（`aten/src/ATen/hip/**` 那份新建的 `.hip` 同样是 CRLF）。索引里是 LF，所以
`git diff` 会显示整文件变更（忽略行尾后才是真实改动）。因此 0012 这份补丁的行尾写成 CRLF，
才能和 hipify 产物逐字节对上、`git apply` 严格模式通过。生成方式：

1. 备份手改版；`git checkout -- torch/csrc/cuda/Module.cpp` 还原成干净源；
2. `hipify-one.ps1 -Source torch/csrc/cuda/Module.cpp -OutFile <tmp>` 得到 hipify 基线；
3. 与备份做 `git diff --no-index`（两边先统一成 LF 再比），把 hunk 拼上 `a/ b/` 头、
   整体按 CRLF 落盘；
4. `git apply --reverse --check` 反检通过。

## 用法

两条路，日常走第二条（补丁集已经在 fork 分支上）：

```powershell
# A) 从零 clone + 打补丁
git clone --branch release/2.15 https://github.com/ROCm/pytorch <torch 树>
$env:ROCM_COMPAT_DIR = '<兼容层检出>'
python tools\amd_build\build_amd.py                    # 先整树 hipify
pwsh -File <兼容层>\patches\apply-torch210-patches.ps1 `
     -Series <兼容层>\patches\series215 -SrcDir <torch 树>
pwsh -File <兼容层>\verify.ps1 -Fast -SrcDir <torch 树> -BuildDir <构建树> -SeriesDir <兼容层>\patches\series215

# B) 直接检分支（推荐，不用记 12 个文件、也不依赖"补丁反检"）
git clone https://github.com/LaoBro/pytorch <fork 检出>
git -C <fork 检出> switch hip57-win/2.15
python tools\amd_build\build_amd.py
pwsh -File <兼容层>\verify.ps1 -Fast -SrcDir <torch 树> -BuildDir <构建树> `
     -Branch hip57-win/2.15 -RepoDir <fork 检出>
```

configure / 编译不看本目录：参数化脚本在 fork 的 `tools/hip57-win/`（`configure.cmd`、`build.cmd`），
前置件（影子包、MIOpen 桩生成、device lib）在本层 `tools/`，两边 README 都有变量表。

`-Branch` 做的事：以 `baseline.txt` 里的基线 commit 为界，取分支改过的每个**源**文件，就地跑一次 hipify，
把产物和树里那份逐字节比。所以它同时验证了三件事——分支里没有 hipify 产物、补丁内容确实是树的现状、
hipify 之后没有任何东西被漏掉。`-SeriesDir` 模式保留着，用于"手上只有补丁、还没有分支"的场合。

注意 0002 / 0003 改的是 `.cu`。改完必须对相应文件跑一次 `hipify-one.ps1 -Write`，
否则 `.hip` 还是旧的，编译看不出变化。0006 / 0007 直接改 `.hip` 产物，必须在 hipify
之后应用（`apply-torch210-patches.ps1 -Series patches\series215` 放在 hipify 之后即可）。
0012 改的 `Module.cpp` 也是就地 hipify 的文件，同样只能在 hipify 之后打。

## fork 分支

补丁集在 `LaoBro/pytorch` 的 `hip57-win/2.15` 分支上，12 个提交与 12 只补丁一一对应
（0001…0012 顺序相同）。三只补丁在分支上的形态与补丁文件不同，因为分支只接受**源侧**改动：

| 补丁 | 分支上改的文件 |
| --- | --- |
| 0006 | `aten/src/ATen/cuda/tunable/GemmHipblaslt.h`（hipify 后即 `.hip` 产物） |
| 0007 | `aten/src/ATen/native/cuda/linalg/CUDASolver.cpp`（hipify 后即 `HIPSolver.cpp`） |
| 0012 | `torch/csrc/cuda/Module.cpp`（就地 hipify，补丁里是 hip 名、分支里是 cuda 名） |

这三处的等价性有机械化证明：`verify.ps1 -Branch` 会把分支版本就地 hipify，和实编树里的产物
逐字节对比（当前 14 个文件全部一致）。

