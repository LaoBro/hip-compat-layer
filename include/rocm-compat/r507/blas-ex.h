// hipBLAS 的 *Ex 系列：新版签名接受 hipDataType，ROCm 5.7 只接受
// hipblasDatatype_t。这里提供同名的 inline 重载（只在参数是不兼容的
// hipDataType / hipblasComputeType_t 时才被选中），内部做值映射后转发。
//
// 上层代码因此一行都不用改。
#pragma once

#include <rocm-compat/r507/dt.h>

inline hipblasStatus_t hipblasGemmEx(
    hipblasHandle_t handle,
    hipblasOperation_t transA,
    hipblasOperation_t transB,
    int m, int n, int k,
    const void* alpha,
    const void* A, hipDataType aType, int lda,
    const void* B, hipDataType bType, int ldb,
    const void* beta,
    void* C, hipDataType cType, int ldc,
#ifdef ROCM_COMPAT_HAS_COMPUTE_TYPE
    hipblasComputeType_t computeType,
#else
    hipDataType computeType,
#endif
    hipblasGemmAlgo_t algo) {
  return ::hipblasGemmEx(
      handle, transA, transB, m, n, k, alpha,
      A, rocm_compat_hipdt_to_blasdt(aType), lda,
      B, rocm_compat_hipdt_to_blasdt(bType), ldb,
      beta,
      C, rocm_compat_hipdt_to_blasdt(cType), ldc,
#ifdef ROCM_COMPAT_HAS_COMPUTE_TYPE
      rocm_compat_compute_to_blasdt(computeType),
#else
      rocm_compat_hipdt_to_blasdt(computeType),
#endif
      algo);
}

inline hipblasStatus_t hipblasGemmStridedBatchedEx(
    hipblasHandle_t handle,
    hipblasOperation_t transA,
    hipblasOperation_t transB,
    int m, int n, int k,
    const void* alpha,
    const void* A, hipDataType aType, int lda, hipblasStride strideA,
    const void* B, hipDataType bType, int ldb, hipblasStride strideB,
    const void* beta,
    void* C, hipDataType cType, int ldc, hipblasStride strideC,
    int batchCount,
#ifdef ROCM_COMPAT_HAS_COMPUTE_TYPE
    hipblasComputeType_t computeType,
#else
    hipDataType computeType,
#endif
    hipblasGemmAlgo_t algo) {
  return ::hipblasGemmStridedBatchedEx(
      handle, transA, transB, m, n, k, alpha,
      A, rocm_compat_hipdt_to_blasdt(aType), lda, strideA,
      B, rocm_compat_hipdt_to_blasdt(bType), ldb, strideB,
      beta,
      C, rocm_compat_hipdt_to_blasdt(cType), ldc, strideC,
      batchCount,
#ifdef ROCM_COMPAT_HAS_COMPUTE_TYPE
      rocm_compat_compute_to_blasdt(computeType),
#else
      rocm_compat_hipdt_to_blasdt(computeType),
#endif
      algo);
}

inline hipblasStatus_t hipblasDotEx(
    hipblasHandle_t handle, int n,
    const void* x, hipDataType xType, int incx,
    const void* y, hipDataType yType, int incy,
    void* result, hipDataType resultType,
    hipDataType executionType) {
  return ::hipblasDotEx(handle, n,
                        x, rocm_compat_hipdt_to_blasdt(xType), incx,
                        y, rocm_compat_hipdt_to_blasdt(yType), incy,
                        result, rocm_compat_hipdt_to_blasdt(resultType),
                        rocm_compat_hipdt_to_blasdt(executionType));
}

inline hipblasStatus_t hipblasDotcEx(
    hipblasHandle_t handle, int n,
    const void* x, hipDataType xType, int incx,
    const void* y, hipDataType yType, int incy,
    void* result, hipDataType resultType,
    hipDataType executionType) {
  return ::hipblasDotcEx(handle, n,
                         x, rocm_compat_hipdt_to_blasdt(xType), incx,
                         y, rocm_compat_hipdt_to_blasdt(yType), incy,
                         result, rocm_compat_hipdt_to_blasdt(resultType),
                         rocm_compat_hipdt_to_blasdt(executionType));
}
