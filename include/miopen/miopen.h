// MIOpen 头文件桩（ROCm 兼容层）。
//
// 只声明 PyTorch 在「USE_ROCM 但 USE_MIOPEN=OFF」时真正用到的那一小部分：
//   torch/csrc/cuda/shared/cudnn.cpp  只用到 miopenRNNMode_t 的 4 个枚举值
//   aten/src/ATen/hip/detail/HIPHooks.cpp  只用到 miopen/version.h 的宏
// 不提供卷积、池化、RNN 等任何实现——本机（Windows + ROCm 5.7）没有 MIOpen，
// 卷积走 im2col + hipBLAS 回退（USE_MIOPEN=OFF）。
//
// 不要把它当成 MIOpen 可用：TORCH_CHECK 里报的版本号是假的（2.0.0）。
#pragma once

#include <cstddef>
#include <miopen/version.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int miopenStatus_t;
#define miopenStatusSuccess 0
#define miopenStatusNotImplemented 3

typedef enum {
  miopenRNNRELU = 0,
  miopenRNNTANH = 1,
  miopenLSTM = 2,
  miopenGRU = 3,
  miopenRNNtanh = 1,
  miopenRNNrelu = 0
} miopenRNNMode_t;

#ifdef __cplusplus
}  // extern "C"

// 桩实现：永远返回 2.0.0，与 miopen/version.h 的宏一致。
// 标 static 避免多 TU 重复定义；正常路径下（见 version.h 的说明）不会被调用。
static inline miopenStatus_t miopenGetVersion(size_t* major, size_t* minor, size_t* patch) {
  if (major) *major = MIOPEN_VERSION_MAJOR;
  if (minor) *minor = MIOPEN_VERSION_MINOR;
  if (patch) *patch = MIOPEN_VERSION_PATCH;
  return miopenStatusSuccess;
}
#endif
