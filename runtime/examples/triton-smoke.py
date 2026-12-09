"""运行期兼容层端到端示例：triton-windows 在 gfx906 上跑向量加与 tl.dot。

这是「兼容层能不能顶住一个真实调用方」的最小验收，不依赖任何仓库外的脚本：

    python examples\\triton-smoke.py
    python examples\\triton-smoke.py --lib <别的 amdhip64_*.dll> --hip <别的 5.7 目录>

前置：torch 2.15（自编 5.7 栈）+ triton-windows 3.9 已装在当前解释器里。
"""
import argparse
import os
import time

ap = argparse.ArgumentParser()
ap.add_argument("--lib", default=os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "bin", "amdhip64_compat.dll"))
ap.add_argument("--hip", default=r"C:\Users\Liu\rocmlibs\5.7")
ap.add_argument("--miopen", default=r"C:\TheRock-probe\miopen-fork\build-mlir-verify\bin")
args = ap.parse_args()

if not os.path.exists(args.lib):
    raise SystemExit(f"缺兼容层: {args.lib}（先跑 build.ps1）")

# triton 只认文件名里带 amdhip64 的库，用环境变量直接指过来，不覆盖真的 5.7 运行库。
os.environ["TRITON_LIBHIP_PATH"] = args.lib
dirs = [d for d in (args.hip, args.miopen) if d and os.path.isdir(d)]
os.environ["PATH"] = os.pathsep.join(dirs + [os.environ["PATH"]])
for d in dirs:
    os.add_dll_directory(d)

import torch  # noqa: E402

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

print("torch", torch.__version__, "| hip", torch.version.hip)
print("device", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
print("triton", triton.__version__, "| lib", os.path.basename(args.lib))


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


@triton.jit
def dot_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :])
        b = tl.load(b_ptr + rk[:, None] * N + rn[None, :])
        acc += tl.dot(a, b)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


def check_add():
    n = 98432
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    out = torch.empty_like(x)
    add_kernel[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK=1024)
    err = (out - (x + y)).abs().max().item()
    print(f"[add]  max abs err = {err:.3e}")
    return err < 1e-5


def check_dot(n=1024):
    a = torch.randn(n, n, device="cuda", dtype=torch.float16)
    b = torch.randn(n, n, device="cuda", dtype=torch.float16)
    c = torch.empty(n, n, device="cuda", dtype=torch.float16)
    grid = (n // 64, n // 64)
    dot_kernel[grid](a, b, c, n, n, n, BM=64, BN=64, BK=32)
    torch.cuda.synchronize()
    ref = (a.double() @ b.double()).float()
    err = ((c - ref).norm() / ref.norm()).item()
    print(f"[dot]  rel err = {err:.3e}")

    def bench(fn, iters=20):
        fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters

    t_tri = bench(lambda: dot_kernel[grid](a, b, c, n, n, n, BM=64, BN=64, BK=32))
    t_blas = bench(lambda: a @ b)
    flops = 2 * n ** 3
    print(f"[dot]  triton {t_tri * 1e3:.3f} ms ({flops / t_tri / 1e9:.0f} GFLOP/s) | "
          f"rocBLAS {t_blas * 1e3:.3f} ms ({flops / t_blas / 1e9:.0f} GFLOP/s) | "
          f"比值 {t_blas / t_tri:.2f}x")
    return err < 5e-3


ok = check_add() and check_dot()
print("SMOKE_OK" if ok else "SMOKE_FAIL")
raise SystemExit(0 if ok else 1)
