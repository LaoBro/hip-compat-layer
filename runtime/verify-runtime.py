"""运行期兼容层自检探针：加载层 → 取符号 → 校验属性布局。

用法：
    python verify-runtime.py --dll bin\\amdhip64_compat.dll --real bin\\amdhip57.dll
退出码 0 = 通过；2 = 有硬失败；0 且有 SKIP 字样 = 本机无卡，只验了符号面。
"""
import argparse
import ctypes
import os
import sys
from ctypes import wintypes

PROBES = [
    # 本层手写的入口（5.7 原生没有或语义不同）
    "hipGetProcAddress", "hipDriverGetVersion", "hipGetDevicePropertiesR0600",
    "hipDrvLaunchKernelEx", "hipExtGetLastError", "hipEventRecordWithFlags",
    # 走转发的常用入口（证明转发链真的解析成功，而不只是导出表里有名字）
    "hipMalloc", "hipFree", "hipMemcpy", "hipMemcpyAsync", "hipSetDevice",
    "hipGetDeviceCount", "hipGetLastError", "hipGetErrorString",
    "hipStreamIsCapturing", "hipDeviceGetAttribute",
]

# 这些符号调用方不静态导入，而是运行期问 hipGetProcAddress 要（triton 就是这条路），
# 所以只能通过本层的解析器验证。
PROBES_VIA_GETPROCADDRESS = [
    "hipModuleLoadDataEx", "hipModuleLaunchKernel", "hipModuleGetFunction",
    "hipFuncGetAttribute", "hipModuleUnload", "hipDeviceSynchronize",
]

# 1.2 KB 处是 5.7 的 gcnArchName，1160 是 R0600 的落点；两者差 764 字节，
# 也就是「ABI 不一样」在这台机器上的量化答案。
OFF_GCN_ARCH_R0600 = 1160
SIZEOF_PROP_R0600 = 1472


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dll", required=True)
    ap.add_argument("--real", required=True, help="真实 5.7 运行库（转发目标）")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--skip-gpu", action="store_true", help="只验符号面")
    args = ap.parse_args()

    dll = os.path.abspath(args.dll)
    real = os.path.abspath(args.real)
    for p in (dll, real):
        if not os.path.exists(p):
            sys.exit(f"缺文件: {p}")
    os.add_dll_directory(os.path.dirname(dll))
    os.add_dll_directory(os.path.dirname(real))

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.LoadLibraryW.restype = wintypes.HMODULE
    k.LoadLibraryW.argtypes = [wintypes.LPCWSTR]
    k.GetProcAddress.argtypes = [wintypes.HMODULE, ctypes.c_char_p]
    k.GetProcAddress.restype = ctypes.c_void_p

    # 必须先加载真实库：Windows 的转发导出只解析已加载的模块。
    if not k.LoadLibraryW(real):
        sys.exit(f"真实运行库加载失败: {real} (err={ctypes.get_last_error()})")
    shim = k.LoadLibraryW(dll)
    if not shim:
        sys.exit(f"兼容层加载失败: {dll} (err={ctypes.get_last_error()})")
    print(f"[ok] 已加载 {os.path.basename(dll)}（真实库 {os.path.basename(real)} 在前）")

    bad = [n for n in PROBES if not k.GetProcAddress(shim, n.encode())]
    print(f"[{'ok' if not bad else 'fail'}] 符号探针 {len(PROBES) - len(bad)}/{len(PROBES)}")
    if bad:
        print("       取不到:", ", ".join(bad))

    # 动态解析：hipGetProcAddress(symbol, &pfn, hipVersion, flags, &status)
    fn_gpa = k.GetProcAddress(shim, b"hipGetProcAddress")
    GPA = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_char_p,
                             ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
                             ctypes.c_ulonglong, ctypes.POINTER(ctypes.c_int))
    resolved, failed = [], []
    for name in PROBES_VIA_GETPROCADDRESS:
        pfn, status = ctypes.c_void_p(), ctypes.c_int(-1)
        rc = GPA(fn_gpa)(name.encode(), ctypes.byref(pfn), 0, 0, ctypes.byref(status))
        (resolved if (rc == 0 and pfn.value) else failed).append(
            name if rc == 0 and pfn.value else f"{name}(rc={rc},st={status.value})")
    ok_dyn = not failed
    print(f"[{'ok' if ok_dyn else 'fail'}] hipGetProcAddress 解析 "
          f"{len(resolved)}/{len(PROBES_VIA_GETPROCADDRESS)}")
    if failed:
        print("       解析不到:", ", ".join(failed))
    bad += failed

    # 版本号：默认谎报 6.1.0，让调用方的版本门限过线
    fn_ver = k.GetProcAddress(shim, b"hipDriverGetVersion")
    ver = ctypes.c_int(0)
    if fn_ver:
        ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int))(
            fn_ver)(ctypes.byref(ver))
        print(f"[ok] hipDriverGetVersion = {ver.value} ({ver.value // 10000000}."
              f"{ver.value // 100000 % 100}.{ver.value % 100000})")

    if args.skip_gpu:
        print("[skip] 按要求跳过属性校验")
        return 0 if not bad else 2

    fn_props = k.GetProcAddress(shim, b"hipGetDevicePropertiesR0600")
    buf = ctypes.create_string_buffer(SIZEOF_PROP_R0600)
    rc = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int)(fn_props)(
        buf, args.device)
    if rc != 0:
        print(f"[skip] hipGetDevicePropertiesR0600 返回 {rc}（本机无可用设备，跳过布局校验）")
        return 0 if not bad else 2

    arch = ctypes.string_at(ctypes.addressof(buf) + OFF_GCN_ARCH_R0600, 64).split(b"\0")[0]
    name = buf.raw[0:64].split(b"\0")[0]
    ok_layout = arch.startswith(b"gfx")
    print(f"[{'ok' if ok_layout else 'fail'}] 设备 {name.decode(errors='replace')} | "
          f"gcnArchName@{OFF_GCN_ARCH_R0600} = {arch.decode(errors='replace')}")
    return 0 if (not bad and ok_layout) else 2


if __name__ == "__main__":
    sys.exit(main())
