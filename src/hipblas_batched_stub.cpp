// rocm-compat: 5.7 Windows 版 hipblas.dll 缺失的 Batched 族入口（getrf/geqrf/gels/getrs）
//
// 事实核查：dumpbin /exports C:\rocm57\bin\hipblas.dll 里这 16 个符号一个都没有，
// hipblas.lib 也没有对应导入项，所以它们是真正的“SDK 缺件”，只能用占位补。
// 引用方是 aten/ATen/hip/HIPBlas.cpp 的 lu_solve / linalg_qr / linalg_lu_factor 等少数算子。
//
// 这些引用是 __declspec(dllimport)，调用点写成 call qword ptr [__imp_xxx]，
// 因此这里定义的是 16 个 IAT 槽（数据指针），指向一个返回“未初始化”状态的桩函数。

extern "C" {

static int compat_hipblas_batched_unavailable(void) {
  return 1;  // HIPBLAS_STATUS_NOT_INITIALIZED
}

#define COMPAT_IAT(name) void* __imp_##name = (void*)&compat_hipblas_batched_unavailable

COMPAT_IAT(hipblasSgetrfBatched);
COMPAT_IAT(hipblasDgetrfBatched);
COMPAT_IAT(hipblasCgetrfBatched);
COMPAT_IAT(hipblasZgetrfBatched);
COMPAT_IAT(hipblasSgeqrfBatched);
COMPAT_IAT(hipblasDgeqrfBatched);
COMPAT_IAT(hipblasCgeqrfBatched);
COMPAT_IAT(hipblasZgeqrfBatched);
COMPAT_IAT(hipblasSgelsBatched);
COMPAT_IAT(hipblasDgelsBatched);
COMPAT_IAT(hipblasCgelsBatched);
COMPAT_IAT(hipblasZgelsBatched);
COMPAT_IAT(hipblasSgetrsBatched);
COMPAT_IAT(hipblasDgetrsBatched);
COMPAT_IAT(hipblasCgetrsBatched);
COMPAT_IAT(hipblasZgetrsBatched);

#undef COMPAT_IAT

}  // extern "C"