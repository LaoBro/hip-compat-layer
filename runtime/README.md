# runtime/：运行期 ABI 兼容层（顶替 `amdhip64_*.dll`）

本目录是 hip-compat-layer 的**第二种模式**。两者的分工是硬边界，别混用：

| | 上层的 `include/ + cmake/ + patches/`（编译期） | 本目录（运行期） |
| --- | --- | --- |
| 解决 | 源码按新 ROCm 写、5.7 的头/库/符号不够 | 二进制**已经编好了**，但按新 ROCm 的 DLL 名和 ABI 找 HIP |
| 输入 | 源码树 | 一个 `.dll` / `.pyd` / wheel，不含源码 |
| 需要重编 | 是 | **不，只换一个 DLL** |
| 产物 | `rocm_compat_attach()` 挂到头文件与桩上 | `bin\amdhip64_6.dll` / `bin\amdhip64_7.dll` |
| 典型对象 | PyTorch 2.10 / 2.15 源码 | triton-windows、任何预编译轮子 |

一句话：**编译期层让代码编得过，运行期层让别人的二进制跑得起来。** 后者不需要引用、也不需要改任何第三方仓库。

## 三行部署

产物是同一份二进制的三个文件名，按调用方怎么找库来选：

| 调用方找的名字 | 怎么部署 |
| --- | --- |
| `amdhip64_6.dll`（按 ROCm 6.x 命名） | 把 `bin\amdhip64_6.dll` 覆盖到它旁边 |
| `amdhip64_7.dll`（按 ROCm 7.x 命名） | 把 `bin\amdhip64_7.dll` 覆盖到它旁边 |
| `amdhip64.dll`（如 triton-windows） | **别覆盖**真的 5.7 运行库，用 `TRITON_LIBHIP_PATH` 指到 `bin\amdhip64_compat.dll` |

三种形态都要求：**真实 5.7 运行库以 `amdhip57.dll` 的名字和兼容层放在同一目录**（`verify-runtime.ps1` 会自动帮你就位一份）。
这么命名是为了彻底避开与系统里 `amdhip64.dll` / `amdhip64_7.dll` 的同名抢占——Windows 只有「谁先加载谁赢」，没有 SONAME。

## 一条命令自检

```powershell
python gen-forwarders.py                 # 可选：换目标二进制时重算转发表
pwsh -File build.ps1                     # 编出 bin\amdhip64_{compat,6,7}.dll
pwsh -File verify-runtime.ps1            # 导出面 + 符号探针 + 属性布局
pwsh -File verify-runtime.ps1 -SkipGpu   # 无卡机器只验符号面
python examples\triton-smoke.py          # 真实调用方：向量加 + tl.dot
```

当前实测输出：

```
[ok] 导出 125 个（转发 119 + 手写 6）
[ok] 符号探针 16/16
[ok] hipGetProcAddress 解析 6/6
[ok] hipDriverGetVersion = 60100000 (6.1.0)
[ok] 设备 AMD Radeon Pro VII | gcnArchName@1160 = gfx906:sramecc-:xnack-
```

## 目录

| 文件 | 作用 |
| --- | --- |
| `src/hip57_runtime_shim.cpp` | 全部逻辑：6 个手写入口 + 属性布局转换 + 真实库定位 |
| `src/forwarders.h` | 由脚本生成的转发指令（当前 119 条），别手改 |
| `gen-forwarders.py` | 扫目标二进制的导入表 → 生成转发表与 `missing.txt` |
| `build.ps1` | `cl /utf-8 /LD` 一次编译，产出三个文件名 |
| `verify-runtime.ps1` / `verify-runtime.py` | 自检：导出面、静态/动态符号探针、`gcnArchName@1160` |
| `examples/triton-smoke.py` | 端到端：向量加 + `tl.dot`，与 rocBLAS 对速 |

## 手写的 6 个入口（其余全是转发）

| 符号 | 为什么必须自己写 |
| --- | --- |
| `hipGetProcAddress` | 5.7 的 437 个 `hip*` 导出里**一个都没有**；现代调用方第一步就问它，取不到直接报错 |
| `hipDriverGetVersion` | 谎报 6.1.0 才能过调用方的版本门限（本机真值 50732000） |
| `hipGetDevicePropertiesR0600` | 布局转换：`gcnArchName` 在 5.7 里位于 **396**，R0600 在 **1160**，同一设备差 764 字节 |
| `hipDrvLaunchKernelEx` | 7.x 新增，5.7 无实现 → 返回 801，让调用方回退到 `hipModuleLaunchKernel` |
| `hipExtGetLastError` | 只有 rocBLAS 7 要，等价于 `hipGetLastError` |
| `hipEventRecordWithFlags` | 7.x 新增，降级为 `hipEventRecord`（忽略 flags） |

## 环境变量

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `HIP57_REAL_DLL`（旧名 `TRITON_HIP_REAL_DLL`） | 同目录 `amdhip57.dll` → `amdhip64.dll` | 真实 5.7 运行库位置 |
| `HIP57_PROPS_ABI`（旧名 `TRITON_HIP_PROPS_ABI`） | `63`（R0600） | 设 `57` 则属性按 5.7 布局直通 |
| `HIP57_SPOOF_VERSION`（旧名 `TRITON_HIP_SPOOF_VERSION`） | `60100000` | 谎报的 HIP 版本（major×10⁷+minor×10⁵+patch） |
| `TRITON_LIBHIP_PATH` | — | triton 专用：指向本层 DLL（文件名须含 `amdhip64`） |

## Windows 上的三个硬约束

1. **转发导出只解析已加载的模块**。`/export:x=amdhip57.x` 在 `amdhip57.dll` 没进进程时，`GetProcAddress` 返回 127。所以任何使用方（自己的脚本也一样）都必须先 `LoadLibrary` 真实库——`verify-runtime.py` 和 `examples/triton-smoke.py` 都做了这一步。
2. **`PATH` 对 `ctypes.CDLL` 无效**。Python 3.8+ 调 `SetDefaultDllDirectories`，依赖只能靠 `os.add_dll_directory` 注册。这条会伪装成「同一个 DLL，`LoadLibraryW` 成功、`ctypes.CDLL` 报 126」。
3. **同名 DLL 只有一个赢家**。如果目标产物自带了整套 ROCm 运行库（wheel 里带 `_rocm_sdk_core`），本层最多做到「能枚举设备、能分配显存」——设备代码是新工具链的打包格式（`.kd` / zstd / kpack），5.7 的 HSA 读得出 `Code Object V5` 也启动不了 kernel。这种对象应该去改源码重编，不是本层的活。

## 已验证（2026-12-10，Radeon Pro VII / gfx906 / HIP 5.7）

triton-windows 3.9.0.post30（**未改一行源码、未引用任何第三方 fork**）走本层：

| 项 | 结果 |
| --- | --- |
| torch / hip | 2.15.0+gitb4835f2 / 5.7.23472 |
| 向量加（`tl.load/store`） | max abs err **0.000e+00** |
| `tl.dot` 1024³ fp16 | rel err **2.08e-04**，6,915 GFLOP/s（rocBLAS 8,652，**80%**） |
| GPU-Tuning 真实算子 | flash attention 全形状通过；对 SDPA 最高 **2.08x**；sol_attn 4096/8192 上 **4.27x / 4.16x** |

对照：同一层顶替官方 nightly torch（rocm7.14）时，API 面全通、kernel 面必然失败——见根目录 `gfx906-windows-decision.md` 的案例 B。
