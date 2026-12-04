# tools —— 构建期辅助件（不属于层源码）

这里的东西只服务"把层跑到 torch 上"的那一步，`.cmake` / `include` / `src` 里没有它们的依赖。

| 路径 | 用途 |
| --- | --- |
| `rocm-shadow/` | 影子 CMake 包：5.7 SDK 里没有 `amd_comgr` / `miopen` / `hipblaslt`，clang 19 也不认 5.7 的 `hip-lang`，这里补空壳 `*-config.cmake`。配置时 `-DCMAKE_PREFIX_PATH=<本目录>/rocm-shadow`，`-DCMAKE_HIP_COMPILER_ROCM_LIB=<本目录>/rocm-shadow/lib` |
| `gen-miopen-stub.py` | 从 `include/miopen/miopen.h` 生成 `src/miopen_api_stub.cpp`（175 个 C API 桩）。改了 vendored 头就重跑一次 |
| `make-devicelib.ps1` | 从 HIP SDK 拷 `amdgcn/bitcode/*.bc` 到独立目录，给 `HIP_DEVICE_LIB_PATH` 用（不拷、直接指 SDK 目录也等价） |
| `exports57.txt` | 5.7 的 `amdhip64.dll` 导出表（`dumpbin /exports` 结果），用来判定某个符号在 5.7 上到底有没有——补 `__hip_*` / `hipEvent*` 这类垫片前先查它 |

`patches/gen-solver-shim.py`、`patches/gen-hipfile-patches.py` 仍留在 `patches/` 下，因为它们和补丁集是一套。

影子包里的 `miopen-config.cmake` 目前把 `miopen_INCLUDE_DIR` 指向 5.7 SDK 的 include（那里并没有
`miopen/` 子目录），头的真实来源是层的 `include/miopen/`。改这个文件时注意：torch 只拿它满足
`find_package(miopen REQUIRED)`，头路径由层通过 `rocm_compat_includes()` 提供。
