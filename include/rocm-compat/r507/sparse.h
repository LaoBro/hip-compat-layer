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

#    define ROCM_COMPAT_HAS_SPARSE_CONST 1
#  endif
#endif
