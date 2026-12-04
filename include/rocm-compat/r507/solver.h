// hipsolver 兼容层：枚举类型分家。
//
// 5.7 的 hipsolver 用自己的枚举：hipsolverOperation_t / hipsolverFillMode_t
//   （internal/hipsolver-types.h:38 HIPSOLVER_OP_N=111/T=112/C=113，
//    第 45 行 HIPSOLVER_FILL_MODE_UPPER=121/LOWER=122）
// 6.x 起 hipsolver 直接收 hipblas 的枚举（hipblasOperation_t / hipblasFillMode_t），
// 于是 torch 2.15 的 aten/src/ATen/native/hip/linalg/HIPSolver.cpp 全部按 hipblas
// 枚举写的调用，在 5.7 上全是 "no known conversion from 'hipblasOperation_t' to
// 'hipsolverOperation_t'"，共 19 处（getrs / sytrf / potrf / potrf_bufferSize /
// potrfBatched 五个函数族 × 4 种精度）。
//
// 好消息：两套枚举的数值是刻意对齐的（111/112/113 与 121/122 完全相同），
// 所以转型是值保持的，不需要 switch，也就没有映射出错的可能。
//
// 对策：对每个函数补一个"第二参换成 hipblas 枚举"的同名重载，转发给 5.7 的
// 真实现。原本按 hipsolver 枚举调用（例如 2.10 的写法）仍精确命中真函数。
#pragma once

#if defined(__has_include)
#  if __has_include(<hipblas/hipblas.h>) && __has_include(<hipsolver/hipsolver.h>)
#    include <hipblas/hipblas.h>
#    include <hipsolver/hipsolver.h>

// ---- getrs: (handle, trans, n, nrhs, A, lda, devIpiv, B, ldb, devInfo) ----
#define ROCM_COMPAT_HIPSOLVER_GETRS(NAME, T)                                   \
  inline hipsolverStatus_t NAME(hipsolverHandle_t handle,                      \
                                hipblasOperation_t trans,                      \
                                int n,                                         \
                                int nrhs,                                      \
                                const T* A,                                    \
                                int lda,                                       \
                                const int* devIpiv,                            \
                                T* B,                                          \
                                int ldb,                                       \
                                int* devInfo) {                                \
    return ::NAME(handle, static_cast<hipsolverOperation_t>(trans), n, nrhs,   \
                  A, lda, devIpiv, B, ldb, devInfo);                           \
  }

ROCM_COMPAT_HIPSOLVER_GETRS(hipsolverDnSgetrs, float)
ROCM_COMPAT_HIPSOLVER_GETRS(hipsolverDnDgetrs, double)
ROCM_COMPAT_HIPSOLVER_GETRS(hipsolverDnCgetrs, hipFloatComplex)
ROCM_COMPAT_HIPSOLVER_GETRS(hipsolverDnZgetrs, hipDoubleComplex)

// ---- potrf: (handle, uplo, n, A, lda, work, lwork, devInfo) ----
#define ROCM_COMPAT_HIPSOLVER_POTRF(NAME, T)                                   \
  inline hipsolverStatus_t NAME(hipsolverHandle_t handle,                      \
                                hipblasFillMode_t uplo,                        \
                                int n,                                         \
                                T* A,                                          \
                                int lda,                                       \
                                T* work,                                       \
                                int lwork,                                     \
                                int* devInfo) {                                \
    return ::NAME(handle, static_cast<hipsolverFillMode_t>(uplo), n, A, lda,   \
                  work, lwork, devInfo);                                       \
  }

ROCM_COMPAT_HIPSOLVER_POTRF(hipsolverDnSpotrf, float)
ROCM_COMPAT_HIPSOLVER_POTRF(hipsolverDnDpotrf, double)
ROCM_COMPAT_HIPSOLVER_POTRF(hipsolverDnCpotrf, hipFloatComplex)
ROCM_COMPAT_HIPSOLVER_POTRF(hipsolverDnZpotrf, hipDoubleComplex)

// ---- potrf_bufferSize: (handle, uplo, n, A, lda, lwork) ----
#define ROCM_COMPAT_HIPSOLVER_POTRF_BUFSIZE(NAME, T)                           \
  inline hipsolverStatus_t NAME(hipsolverHandle_t handle,                      \
                                hipblasFillMode_t uplo,                        \
                                int n,                                         \
                                T* A,                                          \
                                int lda,                                       \
                                int* lwork) {                                  \
    return ::NAME(handle, static_cast<hipsolverFillMode_t>(uplo), n, A, lda,   \
                  lwork);                                                      \
  }

ROCM_COMPAT_HIPSOLVER_POTRF_BUFSIZE(hipsolverDnSpotrf_bufferSize, float)
ROCM_COMPAT_HIPSOLVER_POTRF_BUFSIZE(hipsolverDnDpotrf_bufferSize, double)
ROCM_COMPAT_HIPSOLVER_POTRF_BUFSIZE(hipsolverDnCpotrf_bufferSize, hipFloatComplex)
ROCM_COMPAT_HIPSOLVER_POTRF_BUFSIZE(hipsolverDnZpotrf_bufferSize, hipDoubleComplex)

// ---- potrfBatched: (handle, uplo, n, A[], lda, devInfo, batch_count) ----
#define ROCM_COMPAT_HIPSOLVER_POTRF_BATCHED(NAME, T)                           \
  inline hipsolverStatus_t NAME(hipsolverHandle_t handle,                      \
                                hipblasFillMode_t uplo,                        \
                                int n,                                         \
                                T* A[],                                        \
                                int lda,                                       \
                                int* devInfo,                                  \
                                int batch_count) {                             \
    return ::NAME(handle, static_cast<hipsolverFillMode_t>(uplo), n, A, lda,   \
                  devInfo, batch_count);                                       \
  }

ROCM_COMPAT_HIPSOLVER_POTRF_BATCHED(hipsolverDnSpotrfBatched, float)
ROCM_COMPAT_HIPSOLVER_POTRF_BATCHED(hipsolverDnDpotrfBatched, double)
ROCM_COMPAT_HIPSOLVER_POTRF_BATCHED(hipsolverDnCpotrfBatched, hipFloatComplex)
ROCM_COMPAT_HIPSOLVER_POTRF_BATCHED(hipsolverDnZpotrfBatched, hipDoubleComplex)

// ---- sytrf: (handle, uplo, n, A, lda, ipiv, work, lwork, devInfo) ----
#define ROCM_COMPAT_HIPSOLVER_SYTRF(NAME, T)                                   \
  inline hipsolverStatus_t NAME(hipsolverHandle_t handle,                      \
                                hipblasFillMode_t uplo,                        \
                                int n,                                         \
                                T* A,                                          \
                                int lda,                                       \
                                int* ipiv,                                     \
                                T* work,                                       \
                                int lwork,                                     \
                                int* devInfo) {                                \
    return ::NAME(handle, static_cast<hipsolverFillMode_t>(uplo), n, A, lda,   \
                  ipiv, work, lwork, devInfo);                                 \
  }

ROCM_COMPAT_HIPSOLVER_SYTRF(hipsolverDnSsytrf, float)
ROCM_COMPAT_HIPSOLVER_SYTRF(hipsolverDnDsytrf, double)
ROCM_COMPAT_HIPSOLVER_SYTRF(hipsolverDnCsytrf, hipFloatComplex)
ROCM_COMPAT_HIPSOLVER_SYTRF(hipsolverDnZsytrf, hipDoubleComplex)

// ---- 以下 32 个重载由 spike215/gen-solver-shim.py 按 5.7 头文件里的原声明自动生成 ----
// 覆盖 HIPSolver.cpp 在 5.7 上真正报错的函数：potrs / potrsBatched、ormqr / unmqr
// （含 _bufferSize）、syevd / heevd（含 _bufferSize）、syevjBatched / heevjBatched
// （含 _bufferSize）。生成规则：只把形参里的 hipsolver 枚举换成对应的 hipblas 枚举，
// 转发时 static_cast 回 hipsolver 枚举，其余形参原样。
inline hipsolverStatus_t hipsolverDnSpotrs(
    hipsolverHandle_t handle                  ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    int nrhs                                  ,
    const float* A                            ,
    int lda                                   ,
    float* B                                  ,
    int ldb                                   ,
    int* devInfo                              ) {
    return ::hipsolverDnSpotrs(handle, static_cast<hipsolverFillMode_t>(uplo), n, nrhs, A, lda, B, ldb, devInfo);
}

inline hipsolverStatus_t hipsolverDnDpotrs(
    hipsolverHandle_t handle                  ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    int nrhs                                  ,
    const double* A                           ,
    int lda                                   ,
    double* B                                 ,
    int ldb                                   ,
    int* devInfo                              ) {
    return ::hipsolverDnDpotrs(handle, static_cast<hipsolverFillMode_t>(uplo), n, nrhs, A, lda, B, ldb, devInfo);
}

inline hipsolverStatus_t hipsolverDnCpotrs(
    hipsolverHandle_t handle                  ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    int nrhs                                  ,
    const hipFloatComplex* A                  ,
    int lda                                   ,
    hipFloatComplex* B                        ,
    int ldb                                   ,
    int* devInfo                              ) {
    return ::hipsolverDnCpotrs(handle, static_cast<hipsolverFillMode_t>(uplo), n, nrhs, A, lda, B, ldb, devInfo);
}

inline hipsolverStatus_t hipsolverDnZpotrs(
    hipsolverHandle_t handle                  ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    int nrhs                                  ,
    const hipDoubleComplex* A                 ,
    int lda                                   ,
    hipDoubleComplex* B                       ,
    int ldb                                   ,
    int* devInfo                              ) {
    return ::hipsolverDnZpotrs(handle, static_cast<hipsolverFillMode_t>(uplo), n, nrhs, A, lda, B, ldb, devInfo);
}

inline hipsolverStatus_t hipsolverDnSpotrsBatched(
    hipsolverHandle_t handle                  ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    int nrhs                                  ,
    float* A[]                                ,
    int lda                                   ,
    float* B[]                                ,
    int ldb                                   ,
    int* devInfo                              ,
    int batch_count                           ) {
    return ::hipsolverDnSpotrsBatched(handle, static_cast<hipsolverFillMode_t>(uplo), n, nrhs, A, lda, B, ldb, devInfo, batch_count);
}

inline hipsolverStatus_t hipsolverDnDpotrsBatched(
    hipsolverHandle_t handle                  ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    int nrhs                                  ,
    double* A[]                               ,
    int lda                                   ,
    double* B[]                               ,
    int ldb                                   ,
    int* devInfo                              ,
    int batch_count                           ) {
    return ::hipsolverDnDpotrsBatched(handle, static_cast<hipsolverFillMode_t>(uplo), n, nrhs, A, lda, B, ldb, devInfo, batch_count);
}

inline hipsolverStatus_t hipsolverDnCpotrsBatched(
    hipsolverHandle_t handle                  ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    int nrhs                                  ,
    hipFloatComplex* A[]                      ,
    int lda                                   ,
    hipFloatComplex* B[]                      ,
    int ldb                                   ,
    int* devInfo                              ,
    int batch_count                           ) {
    return ::hipsolverDnCpotrsBatched(handle, static_cast<hipsolverFillMode_t>(uplo), n, nrhs, A, lda, B, ldb, devInfo, batch_count);
}

inline hipsolverStatus_t hipsolverDnZpotrsBatched(
    hipsolverHandle_t handle                  ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    int nrhs                                  ,
    hipDoubleComplex* A[]                     ,
    int lda                                   ,
    hipDoubleComplex* B[]                     ,
    int ldb                                   ,
    int* devInfo                              ,
    int batch_count                           ) {
    return ::hipsolverDnZpotrsBatched(handle, static_cast<hipsolverFillMode_t>(uplo), n, nrhs, A, lda, B, ldb, devInfo, batch_count);
}

inline hipsolverStatus_t hipsolverDnSormqr_bufferSize(
    hipsolverHandle_t handle                  ,
    hipblasSideMode_t side                    ,
    hipblasOperation_t trans                  ,
    int m                                     ,
    int n                                     ,
    int k                                     ,
    const float* A                            ,
    int lda                                   ,
    const float* tau                          ,
    const float* C                            ,
    int ldc                                   ,
    int* lwork                                ) {
    return ::hipsolverDnSormqr_bufferSize(handle, static_cast<hipsolverSideMode_t>(side), static_cast<hipsolverOperation_t>(trans), m, n, k, A, lda, tau, C, ldc, lwork);
}

inline hipsolverStatus_t hipsolverDnDormqr_bufferSize(
    hipsolverHandle_t handle                  ,
    hipblasSideMode_t side                    ,
    hipblasOperation_t trans                  ,
    int m                                     ,
    int n                                     ,
    int k                                     ,
    const double* A                           ,
    int lda                                   ,
    const double* tau                         ,
    const double* C                           ,
    int ldc                                   ,
    int* lwork                                ) {
    return ::hipsolverDnDormqr_bufferSize(handle, static_cast<hipsolverSideMode_t>(side), static_cast<hipsolverOperation_t>(trans), m, n, k, A, lda, tau, C, ldc, lwork);
}

inline hipsolverStatus_t hipsolverDnCunmqr_bufferSize(
    hipsolverHandle_t handle                  ,
    hipblasSideMode_t side                    ,
    hipblasOperation_t trans                  ,
    int m                                     ,
    int n                                     ,
    int k                                     ,
    const hipFloatComplex* A                  ,
    int lda                                   ,
    const hipFloatComplex* tau                ,
    const hipFloatComplex* C                  ,
    int ldc                                   ,
    int* lwork                                ) {
    return ::hipsolverDnCunmqr_bufferSize(handle, static_cast<hipsolverSideMode_t>(side), static_cast<hipsolverOperation_t>(trans), m, n, k, A, lda, tau, C, ldc, lwork);
}

inline hipsolverStatus_t hipsolverDnZunmqr_bufferSize(
    hipsolverHandle_t handle                  ,
    hipblasSideMode_t side                    ,
    hipblasOperation_t trans                  ,
    int m                                     ,
    int n                                     ,
    int k                                     ,
    const hipDoubleComplex* A                 ,
    int lda                                   ,
    const hipDoubleComplex* tau               ,
    const hipDoubleComplex* C                 ,
    int ldc                                   ,
    int* lwork                                ) {
    return ::hipsolverDnZunmqr_bufferSize(handle, static_cast<hipsolverSideMode_t>(side), static_cast<hipsolverOperation_t>(trans), m, n, k, A, lda, tau, C, ldc, lwork);
}

inline hipsolverStatus_t hipsolverDnSormqr(
    hipsolverHandle_t handle                  ,
    hipblasSideMode_t side                    ,
    hipblasOperation_t trans                  ,
    int m                                     ,
    int n                                     ,
    int k                                     ,
    const float* A                            ,
    int lda                                   ,
    const float* tau                          ,
    float* C                                  ,
    int ldc                                   ,
    float* work                               ,
    int lwork                                 ,
    int* devInfo                              ) {
    return ::hipsolverDnSormqr(handle, static_cast<hipsolverSideMode_t>(side), static_cast<hipsolverOperation_t>(trans), m, n, k, A, lda, tau, C, ldc, work, lwork, devInfo);
}

inline hipsolverStatus_t hipsolverDnDormqr(
    hipsolverHandle_t handle                  ,
    hipblasSideMode_t side                    ,
    hipblasOperation_t trans                  ,
    int m                                     ,
    int n                                     ,
    int k                                     ,
    const double* A                           ,
    int lda                                   ,
    const double* tau                         ,
    double* C                                 ,
    int ldc                                   ,
    double* work                              ,
    int lwork                                 ,
    int* devInfo                              ) {
    return ::hipsolverDnDormqr(handle, static_cast<hipsolverSideMode_t>(side), static_cast<hipsolverOperation_t>(trans), m, n, k, A, lda, tau, C, ldc, work, lwork, devInfo);
}

inline hipsolverStatus_t hipsolverDnCunmqr(
    hipsolverHandle_t handle                  ,
    hipblasSideMode_t side                    ,
    hipblasOperation_t trans                  ,
    int m                                     ,
    int n                                     ,
    int k                                     ,
    const hipFloatComplex* A                  ,
    int lda                                   ,
    const hipFloatComplex* tau                ,
    hipFloatComplex* C                        ,
    int ldc                                   ,
    hipFloatComplex* work                     ,
    int lwork                                 ,
    int* devInfo                              ) {
    return ::hipsolverDnCunmqr(handle, static_cast<hipsolverSideMode_t>(side), static_cast<hipsolverOperation_t>(trans), m, n, k, A, lda, tau, C, ldc, work, lwork, devInfo);
}

inline hipsolverStatus_t hipsolverDnZunmqr(
    hipsolverHandle_t handle                  ,
    hipblasSideMode_t side                    ,
    hipblasOperation_t trans                  ,
    int m                                     ,
    int n                                     ,
    int k                                     ,
    const hipDoubleComplex* A                 ,
    int lda                                   ,
    const hipDoubleComplex* tau               ,
    hipDoubleComplex* C                       ,
    int ldc                                   ,
    hipDoubleComplex* work                    ,
    int lwork                                 ,
    int* devInfo                              ) {
    return ::hipsolverDnZunmqr(handle, static_cast<hipsolverSideMode_t>(side), static_cast<hipsolverOperation_t>(trans), m, n, k, A, lda, tau, C, ldc, work, lwork, devInfo);
}

inline hipsolverStatus_t hipsolverDnSsyevd_bufferSize(
    hipsolverHandle_t handle                  ,
    hipsolverEigMode_t jobz                   ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    const float* A                            ,
    int lda                                   ,
    const float* W                            ,
    int* lwork                                ) {
    return ::hipsolverDnSsyevd_bufferSize(handle, jobz, static_cast<hipsolverFillMode_t>(uplo), n, A, lda, W, lwork);
}

inline hipsolverStatus_t hipsolverDnDsyevd_bufferSize(
    hipsolverHandle_t handle                  ,
    hipsolverEigMode_t jobz                   ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    const double* A                           ,
    int lda                                   ,
    const double* W                           ,
    int* lwork                                ) {
    return ::hipsolverDnDsyevd_bufferSize(handle, jobz, static_cast<hipsolverFillMode_t>(uplo), n, A, lda, W, lwork);
}

inline hipsolverStatus_t hipsolverDnCheevd_bufferSize(
    hipsolverHandle_t handle                  ,
    hipsolverEigMode_t jobz                   ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    const hipFloatComplex* A                  ,
    int lda                                   ,
    const float* W                            ,
    int* lwork                                ) {
    return ::hipsolverDnCheevd_bufferSize(handle, jobz, static_cast<hipsolverFillMode_t>(uplo), n, A, lda, W, lwork);
}

inline hipsolverStatus_t hipsolverDnZheevd_bufferSize(
    hipsolverHandle_t handle                  ,
    hipsolverEigMode_t jobz                   ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    const hipDoubleComplex* A                 ,
    int lda                                   ,
    const double* W                           ,
    int* lwork                                ) {
    return ::hipsolverDnZheevd_bufferSize(handle, jobz, static_cast<hipsolverFillMode_t>(uplo), n, A, lda, W, lwork);
}

inline hipsolverStatus_t hipsolverDnSsyevd(
    hipsolverHandle_t handle                  ,
    hipsolverEigMode_t jobz                   ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    float* A                                  ,
    int lda                                   ,
    float* W                                  ,
    float* work                               ,
    int lwork                                 ,
    int* devInfo                              ) {
    return ::hipsolverDnSsyevd(handle, jobz, static_cast<hipsolverFillMode_t>(uplo), n, A, lda, W, work, lwork, devInfo);
}

inline hipsolverStatus_t hipsolverDnDsyevd(
    hipsolverHandle_t handle                  ,
    hipsolverEigMode_t jobz                   ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    double* A                                 ,
    int lda                                   ,
    double* W                                 ,
    double* work                              ,
    int lwork                                 ,
    int* devInfo                              ) {
    return ::hipsolverDnDsyevd(handle, jobz, static_cast<hipsolverFillMode_t>(uplo), n, A, lda, W, work, lwork, devInfo);
}

inline hipsolverStatus_t hipsolverDnCheevd(
    hipsolverHandle_t handle                  ,
    hipsolverEigMode_t jobz                   ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    hipFloatComplex* A                        ,
    int lda                                   ,
    float* W                                  ,
    hipFloatComplex* work                     ,
    int lwork                                 ,
    int* devInfo                              ) {
    return ::hipsolverDnCheevd(handle, jobz, static_cast<hipsolverFillMode_t>(uplo), n, A, lda, W, work, lwork, devInfo);
}

inline hipsolverStatus_t hipsolverDnZheevd(
    hipsolverHandle_t handle                  ,
    hipsolverEigMode_t jobz                   ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    hipDoubleComplex* A                       ,
    int lda                                   ,
    double* W                                 ,
    hipDoubleComplex* work                    ,
    int lwork                                 ,
    int* devInfo                              ) {
    return ::hipsolverDnZheevd(handle, jobz, static_cast<hipsolverFillMode_t>(uplo), n, A, lda, W, work, lwork, devInfo);
}

inline hipsolverStatus_t hipsolverDnSsyevjBatched_bufferSize(
    hipsolverDnHandle_t handle                ,
    hipsolverEigMode_t jobz                   ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    const float* A                            ,
    int lda                                   ,
    const float* W                            ,
    int* lwork                                ,
    hipsolverSyevjInfo_t params               ,
    int batch_count                           ) {
    return ::hipsolverDnSsyevjBatched_bufferSize(handle, jobz, static_cast<hipsolverFillMode_t>(uplo), n, A, lda, W, lwork, params, batch_count);
}

inline hipsolverStatus_t hipsolverDnDsyevjBatched_bufferSize(
    hipsolverDnHandle_t handle                ,
    hipsolverEigMode_t jobz                   ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    const double* A                           ,
    int lda                                   ,
    const double* W                           ,
    int* lwork                                ,
    hipsolverSyevjInfo_t params               ,
    int batch_count                           ) {
    return ::hipsolverDnDsyevjBatched_bufferSize(handle, jobz, static_cast<hipsolverFillMode_t>(uplo), n, A, lda, W, lwork, params, batch_count);
}

inline hipsolverStatus_t hipsolverDnCheevjBatched_bufferSize(
    hipsolverDnHandle_t handle                ,
    hipsolverEigMode_t jobz                   ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    const hipFloatComplex* A                  ,
    int lda                                   ,
    const float* W                            ,
    int* lwork                                ,
    hipsolverSyevjInfo_t params               ,
    int batch_count                           ) {
    return ::hipsolverDnCheevjBatched_bufferSize(handle, jobz, static_cast<hipsolverFillMode_t>(uplo), n, A, lda, W, lwork, params, batch_count);
}

inline hipsolverStatus_t hipsolverDnZheevjBatched_bufferSize(
    hipsolverDnHandle_t handle                ,
    hipsolverEigMode_t jobz                   ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    const hipDoubleComplex* A                 ,
    int lda                                   ,
    const double* W                           ,
    int* lwork                                ,
    hipsolverSyevjInfo_t params               ,
    int batch_count                           ) {
    return ::hipsolverDnZheevjBatched_bufferSize(handle, jobz, static_cast<hipsolverFillMode_t>(uplo), n, A, lda, W, lwork, params, batch_count);
}

inline hipsolverStatus_t hipsolverDnSsyevjBatched(
    hipsolverDnHandle_t handle                ,
    hipsolverEigMode_t jobz                   ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    float* A                                  ,
    int lda                                   ,
    float* W                                  ,
    float* work                               ,
    int lwork                                 ,
    int* devInfo                              ,
    hipsolverSyevjInfo_t params               ,
    int batch_count                           ) {
    return ::hipsolverDnSsyevjBatched(handle, jobz, static_cast<hipsolverFillMode_t>(uplo), n, A, lda, W, work, lwork, devInfo, params, batch_count);
}

inline hipsolverStatus_t hipsolverDnDsyevjBatched(
    hipsolverDnHandle_t handle                ,
    hipsolverEigMode_t jobz                   ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    double* A                                 ,
    int lda                                   ,
    double* W                                 ,
    double* work                              ,
    int lwork                                 ,
    int* devInfo                              ,
    hipsolverSyevjInfo_t params               ,
    int batch_count                           ) {
    return ::hipsolverDnDsyevjBatched(handle, jobz, static_cast<hipsolverFillMode_t>(uplo), n, A, lda, W, work, lwork, devInfo, params, batch_count);
}

inline hipsolverStatus_t hipsolverDnCheevjBatched(
    hipsolverDnHandle_t handle                ,
    hipsolverEigMode_t jobz                   ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    hipFloatComplex* A                        ,
    int lda                                   ,
    float* W                                  ,
    hipFloatComplex* work                     ,
    int lwork                                 ,
    int* devInfo                              ,
    hipsolverSyevjInfo_t params               ,
    int batch_count                           ) {
    return ::hipsolverDnCheevjBatched(handle, jobz, static_cast<hipsolverFillMode_t>(uplo), n, A, lda, W, work, lwork, devInfo, params, batch_count);
}

inline hipsolverStatus_t hipsolverDnZheevjBatched(
    hipsolverDnHandle_t handle                ,
    hipsolverEigMode_t jobz                   ,
    hipblasFillMode_t uplo                    ,
    int n                                     ,
    hipDoubleComplex* A                       ,
    int lda                                   ,
    double* W                                 ,
    hipDoubleComplex* work                    ,
    int lwork                                 ,
    int* devInfo                              ,
    hipsolverSyevjInfo_t params               ,
    int batch_count                           ) {
    return ::hipsolverDnZheevjBatched(handle, jobz, static_cast<hipsolverFillMode_t>(uplo), n, A, lda, W, work, lwork, devInfo, params, batch_count);
}

#    define ROCM_COMPAT_HAS_SOLVER_ENUMS 1
#  endif
#endif
