"""对照实验：triton 直接用系统 5.7 的 amdhip64.dll（不挂兼容层）会怎样。"""
import os

HIP = r"C:\Users\Liu\rocmlibs\5.7"
MIOPEN = r"C:\TheRock-probe\miopen-fork\build-mlir-verify\bin"

os.environ.pop("TRITON_LIBHIP_PATH", None)      # 明确不指兼容层
os.environ["PATH"] = os.pathsep.join([HIP, MIOPEN, os.environ["PATH"]])
for d in (HIP, MIOPEN):
    os.add_dll_directory(d)

import torch

print("torch", torch.__version__, "| hip", torch.version.hip,
      "| avail", torch.cuda.is_available())

# 先确认原生 5.7 运行库到底有没有 triton 要的东西
import ctypes
from ctypes import wintypes

k = ctypes.WinDLL("kernel32", use_last_error=True)
k.LoadLibraryW.restype = wintypes.HMODULE
k.GetProcAddress.argtypes = [wintypes.HMODULE, ctypes.c_char_p]
k.GetProcAddress.restype = ctypes.c_void_p
h = k.LoadLibraryW(os.path.join(HIP, "amdhip64.dll"))
print("原生 amdhip64.dll 句柄:", bool(h))
for name in (b"hipGetProcAddress", b"hipModuleLoadDataEx", b"hipModuleLaunchKernel"):
    print(f"  GetProcAddress({name.decode():<22}) ->",
          bool(k.GetProcAddress(h, name)))

ver = ctypes.c_int(0)
k.GetProcAddress.argtypes = [wintypes.HMODULE, ctypes.c_char_p]
fn = k.GetProcAddress(h, b"hipDriverGetVersion")
ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int))(fn)(ctypes.byref(ver))
print(f"  hipDriverGetVersion = {ver.value} -> major {ver.value // 10000000}")

import triton
import triton.language as tl

print("triton", triton.__version__)


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


try:
    n = 4096
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    out = torch.empty_like(x)
    add_kernel[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK=1024)
    torch.cuda.synchronize()
    print("RESULT: 没挂层也跑通了，err =", (out - (x + y)).abs().max().item())
except Exception as e:
    print("RESULT: 失败 ->", type(e).__name__)
    for line in str(e).splitlines()[:6]:
        print("   ", line)
