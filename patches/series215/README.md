# series215 —— torch 2.15 在 HIP 5.7（Windows / gfx906）上的最小补丁集

与 `patches/series`（2.10 用）并列存在，互不影响。2.10 的 5 个补丁在 2.15 上有 3 个打不上，
因为对应代码在 2.13 前后被重写过，所以单独一套。

| 补丁 | 作用 | 为什么必须在源码树里改 |
| --- | --- | --- |
| 0001 | 在 `caffe2/CMakeLists.txt` 的 `torch_hip` 目标后接 `rocm_compat_attach` | 兼容层的头路径、预包含、链接期桩都要挂到目标上，CMake 侧没有别的注入点 |
| 0002 | `cuda/TensorTopK.cu`：`regsPerMultiprocessor` / `maxBlocksPerMultiProcessor` 加版本门控 | 这两个字段 6.0 才进 `hipDeviceProp_t`，5.7 编译期直接报 no member；只影响 occupancy 估算 |
| 0003 | `cuda/int4mm.cu`：`__hip_bfloat16_raw` 加版本门控，低版本用 `__builtin_bit_cast` 构造同样的打包常量 | `__hip_bfloat16_raw` 6.2 才有，5.7 的 `hip_bf16.h` 里 0 处匹配 |

## 已知但未纳入补丁的一处

`torch/csrc/cuda/Module.cpp` 里 `&hipDeviceProp_t::regsPerMultiprocessor` 和 `::uuid`
在 5.7 上同样不存在，已在本机树里用 `TORCH_HIP_VERSION >= 601` 门控修掉，但**没有做成补丁**：
hipify 会整篇重写这个文件（`git diff` 里 2666/2658 行，忽略行尾后仍有 65/57 行是 hipify 的改名），
补丁无法与 hipify 产物共存。它只影响 `BUILD_PYTHON=ON` 的 pybind TU；当前 2.15 探针是
`-DBUILD_PYTHON=OFF`，不编到。启用 python 时的正确做法：hipify 之后再手工加这两个门控，
并用 `verify.ps1 -IgnorePybindGuards` 让自检不再报这一处。

## 用法

```powershell
pwsh -File patches\apply-series215.ps1 -SrcDir D:\TheRock-probe\spike215\torch215
pwsh -File verify.ps1 -Fast -SrcDir <树> -BuildDir <构建树> -SeriesDir patches\series215 -IgnorePybindGuards
```

注意 0002 / 0003 改的是 `.cu`。改完必须对相应文件跑一次 `hipify-one.ps1 -Write`，
否则 `.hip` 还是旧的，编译看不出变化。
