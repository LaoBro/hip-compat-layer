// __hip_bfloat16_raw / __hip_bfloat162_raw：HIP 6.x 才有的“裸位模式”类型，
// 5.7 的 amd_hip_bf16.h 里只有 __hip_bfloat16 { unsigned short data; } 和
// __hip_bfloat162 { __hip_bfloat16 x, y; }，没有 _raw 这一对。
//
// 上游代码（例：PyTorch 2.10 的 aten/src/ATen/native/hip/KernelUtils.cuh）这样用：
//   union { __hip_bfloat162_raw bf162_raw; vec_short2 vs2; } u{static_cast<__hip_bfloat162_raw>(v)};
//   ... u.vs2 = <packed atomic>; return static_cast<__hip_bfloat162>(u.bf162_raw);
//   new_val.h2r = __hadd2(old_val.h2r, value);        // h2r 是 _raw，value 是 162
//
// 所以这里必须同时提供双向转换：_raw → 162 有 operator，162 → _raw 有构造，
// 这样 __hadd2(__hip_bfloat162, __hip_bfloat162) 能通过隐式转换接住 _raw 实参，
// 不需要再重载 __hadd2。
#pragma once

// 只在 hipcc 编译的 TU（设备代码）里定义，原因见文件末尾的链接冲突说明。
// clang-cl 编的宿主 TU 不认 __host__/__device__ 属性，会把 amd_hip_bf16.h 里的
// __float2bfloat16 等函数当成普通强符号发出来；hipcc 发的是 COMDAT，两者相遇
// 就报 duplicate symbol。宿主侧本来也不需要 _raw 类型（只有 device kernel 用）。
#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__) || defined(ROCM_COMPAT_FORCE_BF16_RAW)

// 注意：5.7 的 hip/hip_bfloat16.h 只给 hip_bfloat16（无 16x2），
// __hip_bfloat16/__hip_bfloat162 与 __hadd2 等内建在 amd_detail/amd_hip_bf16.h，
// 由 hip/hip_bf16.h 带出来。所以这里包含后者，保证 _raw 的类型依赖一定可见。
#include <hip/hip_bf16.h>

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#define ROCM_COMPAT_HD __host__ __device__
#else
#define ROCM_COMPAT_HD
#endif

struct __hip_bfloat16_raw {
  unsigned short x;
};

struct __hip_bfloat162_raw {
  unsigned short x;
  unsigned short y;

  ROCM_COMPAT_HD __hip_bfloat162_raw() = default;
  ROCM_COMPAT_HD __hip_bfloat162_raw(unsigned short x_, unsigned short y_)
      : x(x_), y(y_) {}
  // 允许从 __hip_bfloat162 直接构造（对应上游 static_cast<__hip_bfloat162_raw>(v)）
  ROCM_COMPAT_HD __hip_bfloat162_raw(const __hip_bfloat162& v)
      : x(v.x.data), y(v.y.data) {}
  // 反向隐式转换（对应上游 static_cast<__hip_bfloat162>(raw) 与 __hadd2(raw, v)）
  ROCM_COMPAT_HD operator __hip_bfloat162() const {
    __hip_bfloat162 r;
    r.x.data = x;
    r.y.data = y;
    return r;
  }
};

#undef ROCM_COMPAT_HD

#endif  // __HIPCC__ || __HIP_DEVICE_COMPILE__ || ROCM_COMPAT_FORCE_BF16_RAW

// 链接冲突备忘（2026-12-02 torch 2.10 实测）：
// C:\rocm57\include\hip\amd_detail\amd_hip_bf16.h:136 的 __float2bfloat16 少写了
// inline（相邻的 __bfloat162float:122 是有的），是 5.7 SDK 的缺陷。任何被
// clang-cl 编译、又包含了这个头的 TU 都会发出一个强符号，最终 torch_hip.dll
// 链接时出现 6 个 duplicate symbol（__float2bfloat16 / __double2bfloat16 /
// __bfloat1622float2 / __float22bfloat162_rn / __high2float / __low2float）。
// 因此这个头只对 hipcc 的 TU 生效；确实需要宿主侧 _raw 时，
// 定义 ROCM_COMPAT_FORCE_BF16_RAW 打开。
