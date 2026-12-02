// 数据类型兼容：ROCm 5.7 的 hipDataType 里没有 fp8/fp4，hipblas 也还在用
// 独立的 hipblasDatatype_t（值从 150 起）而不是 hipDataType（值从 0 起）。
#pragma once

#include <hip/hip_runtime.h>
#include <hip/library_types.h>
#include <hipblas/hipblas.h>

// 新版的 hipblasComputeType_t 来自 hipblas-common。这里主动探测一次，
// 否则本层最先被预包含时还看不到它（TU 后面才 include 到），
// 会导致下面的重载签名对不上。
#if defined(__has_include)
#if __has_include(<hipblas-common/hipblas-common.h>)
#include <hipblas-common/hipblas-common.h>
#define ROCM_COMPAT_HAS_COMPUTE_TYPE 1
#endif
#endif

// ---- 1. hipDataType 缺失的 fp8/fp4 名称 -------------------------------------
// 新版代码里会写 HIP_R_8F_E4M3 / HIP_R_8F_E5M2 / *_FNUZ / HIP_R_4F_E2M1。
// 5.7 一个都没有，这里给编译期占位（8 位/4 位整型），只为过编译。
// gfx906 不支持 fp8/fp4 MFMA，运行期真走到这些类型必然失败。
#ifndef HIP_R_8F_E4M3
#define HIP_R_8F_E4M3 HIP_R_8U
#endif
#ifndef HIP_R_8F_E5M2
#define HIP_R_8F_E5M2 HIP_R_8U
#endif
#ifndef HIP_R_8F_E4M3_FNUZ
#define HIP_R_8F_E4M3_FNUZ HIP_R_8U
#endif
#ifndef HIP_R_8F_E5M2_FNUZ
#define HIP_R_8F_E5M2_FNUZ HIP_R_8U
#endif
#ifndef HIP_R_4F_E2M1
#define HIP_R_4F_E2M1 HIP_R_4U
#endif

// ---- 2. hipDataType -> hipblasDatatype_t 的值映射 ---------------------------
// 两套枚举值语义相同、编号不同，必须真映射，不能 static_cast。
inline hipblasDatatype_t rocm_compat_hipdt_to_blasdt(hipDataType t) {
  switch (t) {
    case HIP_R_16F:   return HIPBLAS_R_16F;
    case HIP_R_32F:   return HIPBLAS_R_32F;
    case HIP_R_64F:   return HIPBLAS_R_64F;
    case HIP_C_16F:   return HIPBLAS_C_16F;
    case HIP_C_32F:   return HIPBLAS_C_32F;
    case HIP_C_64F:   return HIPBLAS_C_64F;
    case HIP_R_8I:    return HIPBLAS_R_8I;
    case HIP_R_8U:    return HIPBLAS_R_8U;
    case HIP_R_32I:   return HIPBLAS_R_32I;
    case HIP_R_32U:   return HIPBLAS_R_32U;
    case HIP_R_16BF:  return HIPBLAS_R_16B;
    case HIP_C_16BF:  return HIPBLAS_C_16B;
    case HIP_C_8I:    return HIPBLAS_C_8I;
    case HIP_C_8U:    return HIPBLAS_C_8U;
    case HIP_C_32I:   return HIPBLAS_C_32I;
    case HIP_C_32U:   return HIPBLAS_C_32U;
    default:          return HIPBLAS_R_32F;
  }
}

// ---- 3. 计算类型 -> hipblasDatatype_t --------------------------------------
// 新版把 computeType 独立成 hipblasComputeType_t（0/1/2/...），
// 5.7 仍用 hipblasDatatype_t 表达（HIPBLAS_R_32F 等）。
#ifdef ROCM_COMPAT_HAS_COMPUTE_TYPE
inline hipblasDatatype_t rocm_compat_compute_to_blasdt(hipblasComputeType_t t) {
  switch (t) {
    case HIPBLAS_COMPUTE_16F: return HIPBLAS_R_16F;
    case HIPBLAS_COMPUTE_32F: return HIPBLAS_R_32F;
    case HIPBLAS_COMPUTE_64F: return HIPBLAS_R_64F;
    case HIPBLAS_COMPUTE_32I: return HIPBLAS_R_32I;
    default:                  return HIPBLAS_R_32F;
  }
}
#endif
