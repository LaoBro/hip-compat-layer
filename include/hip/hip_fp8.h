// hip/hip_fp8.h 垫片：ROCm 6.x 才引入这套 fp8 类型，5.7 完全没有。
// hipblaslt 的头文件会按 __HIPCC__ 无条件 include 它，所以必须给一个能编的版本。
//
// 定位：**只为过编译**。这里把 float 的 IEEE-754 位模式截成 1 个字节存起来，
// 往返能还原量级，但完全不等于真正的 E4M3/E5M2 编码（没有指数偏移、没有 NaN/Inf
// 语义、没有 FNUZ 约定）。gfx906 本身没有 fp8 运算单元，凡是要真算 fp8 的路径本来
// 也跑不了；要在支持 fp8 的卡上跑，请换 6.x+ SDK 用官方头。
//
// 用 constexpr 位运算而不是 __float2half_rn，是因为 hipblaslt 的 float8 头里有
// `constexpr` 函数返回这些类型，基类必须是 literal type（要求有 constexpr 构造）。
#pragma once

#include <hip/hip_fp16.h>

namespace rocm_compat_detail {
constexpr unsigned char f32_to_f8(float f) {
  return static_cast<unsigned char>((__builtin_bit_cast(unsigned int, f) >> 20) & 0xFFu);
}
constexpr float f8_to_f32(unsigned char b) {
  return __builtin_bit_cast(float, static_cast<unsigned int>(b) << 20);
}
}  // namespace rocm_compat_detail

#define ROCM_COMPAT_DEFINE_FP8(NAME)                                  \
  struct NAME {                                                       \
    unsigned char __x;                                                \
    __host__ __device__ constexpr NAME() : __x(0) {}                   \
    __host__ __device__ constexpr NAME(float f)                        \
        : __x(rocm_compat_detail::f32_to_f8(f)) {}                     \
    __host__ __device__ NAME(__half h)                                 \
        : __x(rocm_compat_detail::f32_to_f8(__half2float(h))) {}       \
    __host__ __device__ constexpr operator float() const {             \
      return rocm_compat_detail::f8_to_f32(__x);                       \
    }                                                                  \
    __host__ __device__ operator __half() const {                      \
      return __float2half_rn(rocm_compat_detail::f8_to_f32(__x));      \
    }                                                                  \
  };

ROCM_COMPAT_DEFINE_FP8(__hip_fp8_e4m3)
ROCM_COMPAT_DEFINE_FP8(__hip_fp8_e4m3_fnuz)
ROCM_COMPAT_DEFINE_FP8(__hip_fp8_e5m2)
ROCM_COMPAT_DEFINE_FP8(__hip_fp8_e5m2_fnuz)

#undef ROCM_COMPAT_DEFINE_FP8

// 6.x 里 HIP_FP8_TYPE_OCP/FNUZ 决定某些构造函数是否 host+device。
// 这里的类型已经都是 host+device，两个宏统一打开最省事。
#ifndef HIP_FP8_TYPE_OCP
#define HIP_FP8_TYPE_OCP 1
#endif
#ifndef HIP_FP8_TYPE_FNUZ
#define HIP_FP8_TYPE_FNUZ 1
#endif
