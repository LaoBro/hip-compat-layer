// rocm-compat: hipBLASLt / hipsparse 桩实现（仅用于让 Windows 版 PyTorch 链接通过）
//
// 背景：Windows HIP SDK 5.7 不带 hipBLASLt，也不带 MIOpen。PyTorch 的 aten/hip
// 代码无条件引用 hipblasLt* 与 hipsparseGetErrorString，链接期会报 20 个未定义符号。
// 这里按“PyTorch 实际调用面”实现最小桩：
//   - 句柄/描述符创建销毁：真分配一个 4 字节对象，保证指针非空；
//   - 版本查询：返回 0 与空字符串（Tunable 的 validator 只做字符串拼装，不校验取值）；
//   - Matmul / AlgoGetHeuristic / getAllAlgos：明确返回 NOT_SUPPORTED 或 0 个算法；
//   - hipsparseGetErrorString：返回固定字符串。
//
// 语义约定：默认路径（addmm → launchGemmAndBiasCublasLt → getTuningContext）只用到
// Create / GetVersion / GetGitRevision，这三个必须成功；真正的 Matmul 只有显式设置
// TORCH_BLAS_PREFER_HIPBLASLT=1 时才会被调用，届时返回 NOT_SUPPORTED 并抛出可读错误。

#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>

#include <cstring>
#include <vector>

namespace {

inline void* make_dummy() { return new int(0); }
inline void free_dummy(void* p) { delete static_cast<int*>(p); }

}  // namespace

extern "C" {

hipblasStatus_t hipblasLtCreate(hipblasLtHandle_t* handle) {
  if (handle == nullptr) return HIPBLAS_STATUS_INVALID_VALUE;
  *handle = make_dummy();
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasLtDestroy(const hipblasLtHandle_t handle) {
  free_dummy(handle);
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasLtGetVersion(hipblasLtHandle_t /*handle*/, int* version) {
  if (version == nullptr) return HIPBLAS_STATUS_INVALID_VALUE;
  *version = 0;
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasLtGetGitRevision(hipblasLtHandle_t /*handle*/, char* rev) {
  if (rev == nullptr) return HIPBLAS_STATUS_INVALID_VALUE;
  rev[0] = '\0';
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasLtMatmulDescCreate(hipblasLtMatmulDesc_t* matmulDesc,
                                          hipblasComputeType_t /*computeType*/,
                                          hipDataType /*scaleType*/) {
  if (matmulDesc == nullptr) return HIPBLAS_STATUS_INVALID_VALUE;
  *matmulDesc = static_cast<hipblasLtMatmulDesc_t>(make_dummy());
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasLtMatmulDescDestroy(const hipblasLtMatmulDesc_t matmulDesc) {
  free_dummy(matmulDesc);
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasLtMatmulDescSetAttribute(hipblasLtMatmulDesc_t /*matmulDesc*/,
                                                hipblasLtMatmulDescAttributes_t /*attr*/,
                                                const void* /*buf*/,
                                                size_t /*sizeInBytes*/) {
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasLtMatrixLayoutCreate(hipblasLtMatrixLayout_t* matLayout,
                                            hipDataType /*type*/,
                                            uint64_t /*rows*/,
                                            uint64_t /*cols*/,
                                            int64_t /*ld*/) {
  if (matLayout == nullptr) return HIPBLAS_STATUS_INVALID_VALUE;
  *matLayout = static_cast<hipblasLtMatrixLayout_t>(make_dummy());
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasLtMatrixLayoutDestroy(const hipblasLtMatrixLayout_t matLayout) {
  free_dummy(matLayout);
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasLtMatrixLayoutSetAttribute(hipblasLtMatrixLayout_t /*matLayout*/,
                                                  hipblasLtMatrixLayoutAttribute_t /*attr*/,
                                                  const void* /*buf*/,
                                                  size_t /*sizeInBytes*/) {
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasLtMatmulPreferenceCreate(hipblasLtMatmulPreference_t* pref) {
  if (pref == nullptr) return HIPBLAS_STATUS_INVALID_VALUE;
  *pref = static_cast<hipblasLtMatmulPreference_t>(make_dummy());
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasLtMatmulPreferenceDestroy(const hipblasLtMatmulPreference_t pref) {
  free_dummy(pref);
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasLtMatmulPreferenceSetAttribute(
    hipblasLtMatmulPreference_t /*pref*/,
    hipblasLtMatmulPreferenceAttributes_t /*attr*/,
    const void* /*buf*/,
    size_t /*sizeInBytes*/) {
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasLtMatmulAlgoGetHeuristic(
    hipblasLtHandle_t /*handle*/,
    hipblasLtMatmulDesc_t /*matmulDesc*/,
    hipblasLtMatrixLayout_t /*Adesc*/,
    hipblasLtMatrixLayout_t /*Bdesc*/,
    hipblasLtMatrixLayout_t /*Cdesc*/,
    hipblasLtMatrixLayout_t /*Ddesc*/,
    hipblasLtMatmulPreference_t /*pref*/,
    int /*requestedAlgoCount*/,
    hipblasLtMatmulHeuristicResult_t /*heuristicResultsArray*/[],
    int* returnAlgoCount) {
  if (returnAlgoCount != nullptr) *returnAlgoCount = 0;
  return HIPBLAS_STATUS_NOT_SUPPORTED;
}

hipblasStatus_t hipblasLtMatmul(hipblasLtHandle_t /*handle*/,
                                hipblasLtMatmulDesc_t /*matmulDesc*/,
                                const void* /*alpha*/,
                                const void* /*A*/,
                                hipblasLtMatrixLayout_t /*Adesc*/,
                                const void* /*B*/,
                                hipblasLtMatrixLayout_t /*Bdesc*/,
                                const void* /*beta*/,
                                const void* /*C*/,
                                hipblasLtMatrixLayout_t /*Cdesc*/,
                                void* /*D*/,
                                hipblasLtMatrixLayout_t /*Ddesc*/,
                                const hipblasLtMatmulAlgo_t* /*algo*/,
                                void* /*workspace*/,
                                size_t /*workspaceSizeInBytes*/,
                                hipStream_t /*stream*/) {
  return HIPBLAS_STATUS_NOT_SUPPORTED;
}

}  // extern "C"

// 5.7 的 hipsparse 导出里没有这个符号。注意它在这里是 C++ 链接（不是 extern "C"）：
// 引用方 SparseHIPTensorMath.hip.obj 里的符号是
//   ?hipsparseGetErrorString@@YAPEBDW4hipsparseStatus_t@@@Z
// 所以必须按同名 enum + const char* 返回值定义，否则 mangling 对不上。
//
// 材质差异：这个文件早期是单独编的（没带 hipsparse 头），现在由 CMake 编进 torch_hip，
// 该 TU 会经 umbrella.h/ATen 间接包含 <hipsparse/hipsparse.h>（guard 是 HIPSPARSE_H），
// 里面的 hipsparseStatus_t 会与本文件的定义冲突。有头就用头的类型，没有才自己补。
#ifndef HIPSPARSE_H
enum hipsparseStatus_t {
  HIPSPARSE_STATUS_SUCCESS = 0,
  HIPSPARSE_STATUS_NOT_INITIALIZED = 1,
  HIPSPARSE_STATUS_ALLOC_FAILED = 2,
  HIPSPARSE_STATUS_INVALID_VALUE = 3,
  HIPSPARSE_STATUS_ARCH_MISMATCH = 4,
  HIPSPARSE_STATUS_MAPPING_ERROR = 5,
  HIPSPARSE_STATUS_EXECUTION_FAILED = 6,
  HIPSPARSE_STATUS_INTERNAL_ERROR = 7,
  HIPSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED = 8,
  HIPSPARSE_STATUS_ZERO_PIVOT = 9,
  HIPSPARSE_STATUS_NOT_SUPPORTED = 10,
  HIPSPARSE_STATUS_INSUFFICIENT_RESOURCES = 11
};
#endif  // HIPSPARSE_H

// 头文件侧的 rocm-compat/r507/sparse.h 在 HIP 5.7 下已经给了 inline 实现（带真实
// 状态码文案）。这里只在没有预包含头文件的场合兜底，避免重复定义。
#if !defined(ROCM_COMPAT_HAS_SPARSE_ERRSTR)
const char* hipsparseGetErrorString(hipsparseStatus_t /*status*/) {
  return "hipsparse: error string unavailable in ROCm 5.7 (rocm-compat stub)";
}
#endif


namespace hipblaslt_ext {

hipblasStatus_t getAllAlgos(hipblasLtHandle_t /*handle*/,
                            GemmType /*typeGemm*/,
                            hipblasOperation_t /*opA*/,
                            hipblasOperation_t /*opB*/,
                            hipDataType /*typeA*/,
                            hipDataType /*typeB*/,
                            hipDataType /*typeC*/,
                            hipDataType /*typeD*/,
                            hipblasComputeType_t /*typeCompute*/,
                            std::vector<hipblasLtMatmulHeuristicResult_t>& heuristicResults) {
  heuristicResults.clear();
  return HIPBLAS_STATUS_SUCCESS;  // 0 个算法：调用方会走“无可用算法”分支
}

hipblasStatus_t matmulIsAlgoSupported(hipblasLtHandle_t /*handle*/,
                                      hipblasLtMatmulDesc_t /*matmulDesc*/,
                                      const void* /*alpha*/,
                                      hipblasLtMatrixLayout_t /*Adesc*/,
                                      hipblasLtMatrixLayout_t /*Bdesc*/,
                                      const void* /*beta*/,
                                      hipblasLtMatrixLayout_t /*Cdesc*/,
                                      hipblasLtMatrixLayout_t /*Ddesc*/,
                                      hipblasLtMatmulAlgo_t& /*algo*/,
                                      size_t& /*workspaceSizeInBytes*/) {
  return HIPBLAS_STATUS_NOT_SUPPORTED;
}


int getIndexFromAlgo(hipblasLtMatmulAlgo_t& /*algo*/) {
  return -1;  // 没有可用的算法索引
}

}  // namespace hipblaslt_ext
