// hipsparse 兼容层：常量性（const）漂移。
//
// 5.7 的声明形参全是非 const：
//   hipsparseStatus_t hipsparseDestroyDnMat(hipsparseDnMatDescr_t dnMatDescr);   // = void*
//   hipsparseStatus_t hipsparseDestroyDnVec(hipsparseDnVecDescr_t dnVecDescr);
//   hipsparseStatus_t hipsparseDestroySpMat(hipsparseSpMatDescr_t spMatDescr);
// 6.x 起形参加了 const。而 ATen 里
//   ConstCuSparseDescriptor<cusparseDnMatDescr, &hipsparseDestroyDnMat>
// 的模板形参类型是 hipsparseStatus_t (*)(const T*)，在 5.7 上取地址不匹配。
//
// 对策：给每个受影响的销毁函数补一个 const 形参的同名重载。取地址时按目标类型做
// 重载解析，命中 const 版本；传非 const 指针的原有调用仍精确命中真函数，行为不变。
#pragma once

#if defined(__has_include)
#  if __has_include(<hipsparse/hipsparse.h>)
#    include <hipsparse/hipsparse.h>

inline hipsparseStatus_t hipsparseDestroyDnMat(const void* d) {
  return ::hipsparseDestroyDnMat(const_cast<void*>(d));
}

inline hipsparseStatus_t hipsparseDestroyDnVec(const void* d) {
  return ::hipsparseDestroyDnVec(const_cast<void*>(d));
}

inline hipsparseStatus_t hipsparseDestroySpMat(const void* d) {
  return ::hipsparseDestroySpMat(const_cast<void*>(d));
}

// hipsparse 兼容层：状态码转字符串。
//
// 5.7 的 hipsparse.h 里没有任何 GetErrorString / GetErrorName（grep "GetError" 只剩
// GetVersion / GetGitRevision / GetStream / GetPointerMode），这个接口是 6.x 才补的。
// torch 只在 TORCH_CHECK 的报错文案里用它（HIPSparseDescriptors.h 等处），返回值
// 不参与任何逻辑判断，所以按 5.7 的枚举给一张常量表即可。
inline const char* hipsparseGetErrorString(hipsparseStatus_t status) {
  switch (status) {
    case HIPSPARSE_STATUS_SUCCESS:                   return "HIPSPARSE_STATUS_SUCCESS";
    case HIPSPARSE_STATUS_NOT_INITIALIZED:           return "HIPSPARSE_STATUS_NOT_INITIALIZED";
    case HIPSPARSE_STATUS_ALLOC_FAILED:              return "HIPSPARSE_STATUS_ALLOC_FAILED";
    case HIPSPARSE_STATUS_INVALID_VALUE:             return "HIPSPARSE_STATUS_INVALID_VALUE";
    case HIPSPARSE_STATUS_ARCH_MISMATCH:             return "HIPSPARSE_STATUS_ARCH_MISMATCH";
    case HIPSPARSE_STATUS_MAPPING_ERROR:             return "HIPSPARSE_STATUS_MAPPING_ERROR";
    case HIPSPARSE_STATUS_EXECUTION_FAILED:          return "HIPSPARSE_STATUS_EXECUTION_FAILED";
    case HIPSPARSE_STATUS_INTERNAL_ERROR:            return "HIPSPARSE_STATUS_INTERNAL_ERROR";
    case HIPSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED: return "HIPSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED";
    case HIPSPARSE_STATUS_ZERO_PIVOT:                return "HIPSPARSE_STATUS_ZERO_PIVOT";
    case HIPSPARSE_STATUS_NOT_SUPPORTED:             return "HIPSPARSE_STATUS_NOT_SUPPORTED";
    case HIPSPARSE_STATUS_INSUFFICIENT_RESOURCES:    return "HIPSPARSE_STATUS_INSUFFICIENT_RESOURCES";
  }
  return "HIPSPARSE_STATUS_UNKNOWN";
}

// hipsparse 兼容层：SpSV_solve 少一个外部缓冲参数。
//
// 5.7 只有 10 参版本，末尾多一个 void* externalBuffer：
//   hipsparseSpSV_solve(handle, opA, alpha, matA, x, y, computeType, alg, spsvDescr, externalBuffer)
// 6.1 增加了一个 9 参重载（缓冲只给 analysis，solve 不再收）。torch 2.15 的
//   aten/src/ATen/native/sparse/hip/SparseBlasImpl.cpp:1246（B.size(-1)==1 的向量分支）
// 走的正是 9 参形态，所以在 5.7 上编译不过。
//
// 对策：补一个 9 参重载，转发到 5.7 的 10 参版本并传 nullptr。缓冲在 analysis 阶段
// 已传入，default alg 下 5.7 是否真的使用 solve 的 externalBuffer 未做运行时确认；
// 若将来稀疏三角求解在 gfx906 上出错，先怀疑这里。
inline hipsparseStatus_t hipsparseSpSV_solve(hipsparseHandle_t handle,
                                             hipsparseOperation_t opA,
                                             const void* alpha,
                                             hipsparseSpMatDescr_t matA,
                                             hipsparseDnVecDescr_t x,
                                             hipsparseDnVecDescr_t y,
                                             hipDataType computeType,
                                             hipsparseSpSVAlg_t alg,
                                             hipsparseSpSVDescr_t spsvDescr) {
  return ::hipsparseSpSV_solve(
      handle, opA, alpha, matA, x, y, computeType, alg, spsvDescr, nullptr);
}

#    define ROCM_COMPAT_HAS_SPARSE_ERRSTR 1
#    define ROCM_COMPAT_HAS_SPARSE_CONST 1
#  endif
#endif
