// rocm-compat：让按新版 ROCm（6.x/7.x）API 写的代码，能在旧版 HIP SDK（这里指 5.7）上编译。
//
// 设计约束：
//   * 整个层由版本门控，只要 HIP_VERSION_MAJOR >= 6 就什么都不做，不会污染高版本构建；
//   * 通过 -include 强制预包含，上层源码零改动；
//   * 判断版本用 hip_version.h 的 HIP_VERSION_MAJOR，而不是工程里自算的 ROCM_VERSION
//     （后者常见错误见 LoadHIP.cmake：patch 段是构建号 32000，算出来会变成 8.2.7）。
#pragma once

#include <hip/hip_version.h>

// 有些工程把 ROCM_VERSION 算错（例：LoadHIP.cmake 把 patch 段当版本号，5.7 算成 8.2.7），
// 于是所有 "#if ROCM_VERSION >= 60300" 这类新版本分支都被打开，引用 5.7 根本没有的
// API/类型。这里把明显偏大的值改回真实值，让源码走它自带的旧版本回退分支。
// 想保留原值时定义 ROCM_COMPAT_KEEP_ROCM_VERSION 即可关掉这段。
#if !defined(ROCM_COMPAT_KEEP_ROCM_VERSION) && defined(ROCM_VERSION) && \
    (ROCM_VERSION >= 60000) && (HIP_VERSION_MAJOR < 6)
#undef ROCM_VERSION
#define ROCM_VERSION 50700
#endif

// hipDeviceProp_t 的几个成员只在较新的 HIP 里存在：uuid 和 regsPerMultiprocessor
// 在 5.7 没有、6.1 才有。结构体成员无法由兼容层补出来，只能靠这些宏做条件编译，
// 源码侧写成
//   #if !defined(USE_ROCM) || ROCM_COMPAT_HAS_PROP_UUID
// 保守策略：没实测过的版本一律当没有。
#if HIP_VERSION_MAJOR > 6 || (HIP_VERSION_MAJOR == 6 && HIP_VERSION_MINOR >= 1)
#  define ROCM_COMPAT_HAS_PROP_UUID 1
#  define ROCM_COMPAT_HAS_PROP_REGS 1
#else
#  define ROCM_COMPAT_HAS_PROP_UUID 0
#  define ROCM_COMPAT_HAS_PROP_REGS 0
#endif

#if defined(__cplusplus) && (HIP_VERSION_MAJOR < 6)

// clang 19（ROCm 6.1）+ MSVC STL：rocprim 5.7 的 device/device_transform.hpp 里
// 直接写 std::chrono::high_resolution_clock，自己却没有 #include <chrono>，靠上层传递包含。
// clang 17 下能凑巧从别的头拿到，19 下丢了，报 "no member named 'high_resolution_clock'"。
// 在最早的预包含点补一次；<chrono> 是纯宿主头，不产生 device 代码。
#include <chrono>

// hipblasComplex 的底层类型：5.7 默认给 hipblas 自己的 struct
// （hipblas/hipblas.h:223），和 hipComplex（= hipFloatComplex = HIP_vector_type<float,2>）
// 不是同一个类型。于是 hipify 产物里 `reinterpret_cast<const hipComplex*>(...)` 传不进
// hipblasXgemm 这类原型，报 "no matching function"。5.7 的 hipblas.h 自带开关
// ROCM_MATHLIBS_API_USE_HIP_COMPLEX（第 208 行），打开后别名就是 hipComplex；6.x 起默认如此。
#if !defined(ROCM_MATHLIBS_API_USE_HIP_COMPLEX)
#  define ROCM_MATHLIBS_API_USE_HIP_COMPLEX 1
#endif

#include <rocm-compat/r507/dt.h>
#include <rocm-compat/r507/bf16.h>
#include <rocm-compat/r507/blas-ex.h>
#include <rocm-compat/r507/stream.h>
#include <rocm-compat/r507/sparse.h>

// HIP 5.7 的 device 侧没有 __activemask() / __match_any_sync()。torch 2.15 的
// aten/src/ATen/native/cuda/KernelUtils.cuh 里有一段 ROCm 专用的 fastAtomicAdd 合并路径
// （hipify 产物 aten/src/ATen/native/hip/KernelUtils.cuh:153/195）直接用了这两个内建，
// 于是在 5.7 上 Indexing / Repeat / ScatterGatherKernel 三个 .hip 编不过。
//
// 这里给两个保守实现：
//   * __activemask() —— 直接读执行掩码。gfx906 是 wave64，掩码必须是 64 位，用
//     unsigned long long 返回（CUDART 用 32 位，AMD 上 64 位才对得上 lane 号）。
//   * __match_any_sync() —— 只把自己这一 lane 标出来，即"每个 lane 都只与自己匹配"。
//     语义上等价于退化成逐 lane 原子加：结果正确，只是丢掉了合并加速。真正的 match
//     需要 64 位 shuffle 的位拼接，等有性能需求再补。
// 注意：clang 的 HIP 单源编译对 device 函数体在 **host pass 里也会做语义分析**
// （实测报错是 "1 error generated when compiling for host"），所以这两个函数必须在
// 两个 pass 里都可见；host pass 用一个不调用 AMDGPU 内建的假体，保证不生成代码也没错。
#if defined(__HIP_DEVICE_COMPILE__)
#  define ROCM_COMPAT_ACTIVEMASK_BODY return __builtin_amdgcn_read_exec()
#else
#  define ROCM_COMPAT_ACTIVEMASK_BODY return 0ull
#endif

__device__ __forceinline__ unsigned long long __activemask() {
  ROCM_COMPAT_ACTIVEMASK_BODY;
}

template <typename T>
__device__ __forceinline__ unsigned long long __match_any_sync(unsigned long long mask,
                                                               T /*value*/) {
#if defined(__HIP_DEVICE_COMPILE__)
  const unsigned long long lane = __lane_id();
  return ((mask >> lane) & 1ull) ? (1ull << lane) : 0ull;
#else
  (void)mask;
  return 0ull;
#endif
}

#define ROCM_COMPAT_ACTIVE 1

#endif  // __cplusplus && HIP_VERSION_MAJOR < 6
