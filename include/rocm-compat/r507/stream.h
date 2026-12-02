// hipStreamWaitEvent：新版允许省略 flags（CUDA 风格两参调用），
// ROCm 5.7 的声明是 hipStreamWaitEvent(stream, event, flags)（见
// C:\rocm57\include\hip\hip_runtime_api.h:2204）。这里补一个两参重载。
#pragma once

#include <hip/hip_runtime_api.h>

inline hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event) {
  return ::hipStreamWaitEvent(stream, event, /*flags=*/0);
}
