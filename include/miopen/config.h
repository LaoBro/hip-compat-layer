// MIOpen 后端配置（ROCm 兼容层自备；真 MIOpen 由 CMake 生成同名文件）。
// 本机只有 HIP 后端，且并没有 MIOpen 运行库——这里的配置只为了让真实的
// miopen/miopen.h 能被解析出来（见同目录 miopen.h 顶部说明）。
#pragma once
#define MIOPEN_BACKEND_HIP 1
#define MIOPEN_BACKEND_OPENCL 0