// rocm-compat: OCML 主机侧数学函数垫片（__ocml_* → 标准 C 数学库）
//
// 为什么需要：HIP 的 bf16/fp16 头（hip/amd_detail/amd_hip_bf16.h）里，hsqrt/h2sqrt/htrunc
// 这类 inline 函数被声明成 __host__ __device__，实现里直接调 __ocml_*（设备端 libm）。
// 设备侧由编译器内联成硬件指令，但**主机侧编译**时这些调用会原样留成外部符号，
// 于是纯主机 TU（例如 torch_python 的 csrc/jit/python/init.cpp）在 Windows 上链接时报
// `undefined symbol: __ocml_sqrt_f32` 一类错误——Windows 没有 libdevice/ocml 可链。
//
// 语义上 __ocml_X_f32 就是 float 版的标准数学函数，所以这里按同名一对一转给标准库，
// 主机路径的结果与设备路径一致，不是“假实现”。

#include <cmath>

extern "C" {

float __ocml_ceil_f32(float x) { return std::ceil(x); }
float __ocml_floor_f32(float x) { return std::floor(x); }
float __ocml_trunc_f32(float x) { return std::trunc(x); }
float __ocml_rint_f32(float x) { return std::rint(x); }
float __ocml_round_f32(float x) { return std::round(x); }

float __ocml_sqrt_f32(float x) { return std::sqrt(x); }
float __ocml_rsqrt_f32(float x) { return 1.0f / std::sqrt(x); }

float __ocml_exp_f32(float x) { return std::exp(x); }
float __ocml_exp2_f32(float x) { return std::exp2(x); }
float __ocml_exp10_f32(float x) { return std::pow(10.0f, x); }
float __ocml_log_f32(float x) { return std::log(x); }
float __ocml_log2_f32(float x) { return std::log2(x); }
float __ocml_log10_f32(float x) { return std::log10(x); }

float __ocml_sin_f32(float x) { return std::sin(x); }
float __ocml_cos_f32(float x) { return std::cos(x); }
float __ocml_tan_f32(float x) { return std::tan(x); }
float __ocml_asin_f32(float x) { return std::asin(x); }
float __ocml_acos_f32(float x) { return std::acos(x); }
float __ocml_atan_f32(float x) { return std::atan(x); }
float __ocml_atan2_f32(float y, float x) { return std::atan2(y, x); }
float __ocml_pow_f32(float x, float y) { return std::pow(x, y); }

float __ocml_fma_f32(float a, float b, float c) { return std::fma(a, b, c); }
float __ocml_fmin_f32(float a, float b) { return std::fmin(a, b); }
float __ocml_fmax_f32(float a, float b) { return std::fmax(a, b); }
float __ocml_fabs_f32(float x) { return std::fabs(x); }

int __ocml_isinf_f32(float x) { return std::isinf(x) ? 1 : 0; }
int __ocml_isnan_f32(float x) { return std::isnan(x) ? 1 : 0; }

}  // extern "C"
