// MIOpen 版本号桩（ROCm 兼容层）。
//
// 背景：Windows 版 HIP SDK 从来没有 MIOpen 这个组件（到 7.1.1 仍是 "Not Available"），
// 但 PyTorch 里有一部分 TU 是「只要 USE_ROCM 就 #include <miopen/version.h>」，
// 与 USE_MIOPEN 无关，例如：
//   aten/src/ATen/hip/detail/HIPHooks.cpp:32   #if defined(USE_ROCM)
//   torch/csrc/cuda/shared/cudnn.cpp:41-42     #elif defined(USE_ROCM)
// 这些文件只用版本宏做字符串拼接和 python 侧版本上报，不调用任何卷积 API，
// 所以给一组版本宏就能编过。
//
// 版本取 2.0.0：cudnn.cpp 里
//   #if (MIOPEN_VERSION_MAJOR > 2) || (MIOPEN_VERSION_MAJOR == 2 && MIOPEN_VERSION_MINOR > 2)
//       miopenGetVersion(&major, &minor, &patch);
//   #else
//       return getCompileVersion();
// 会把运行时查询那支编译掉——我们本来也没有实现它（桩实现见 miopen/miopen.h）。
#pragma once

#define MIOPEN_VERSION_MAJOR 2
#define MIOPEN_VERSION_MINOR 0
#define MIOPEN_VERSION_PATCH 0

// 部分代码用字符串形式，一并给出
#define MIOPEN_VERSION_STRING "2.0.0"
#define MIOPEN_STRINGIZE_DETAIL(x) #x
#define MIOPEN_STRINGIZE(x) MIOPEN_STRINGIZE_DETAIL(x)
#define MIOPEN_VERSION \
  MIOPEN_STRINGIZE(MIOPEN_VERSION_MAJOR) "." \
  MIOPEN_STRINGIZE(MIOPEN_VERSION_MINOR) "." \
  MIOPEN_STRINGIZE(MIOPEN_VERSION_PATCH)
