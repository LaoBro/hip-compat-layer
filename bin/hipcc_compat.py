"""rocm-compat 的 hipcc 垫片：把 hipcc 调用改写成同一套 SDK 里的 clang++。

要绕开的东西：
  1) 5.7 的 hipcc.bat 是 perl 脚本，机器上不一定有 perl；
  2) FindHIP.cmake(5.7) 在非 UNIX 上会给可执行名无条件再补一个 .bat，
     直接用它就变成 hipcc.bat.bat；
  3) --offload-compress 是 6.x 才有的 hipcc 参数，5.7 的 clang 不认，丢掉；
  4) 新版 HIPCC 规则不再自己补 -x hip / --offload-arch / MSVC STL 兼容开关，
     缺 -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH 会被 MSVC 头里的
     _EMIT_STL_ERROR 静态断言挡下。

为什么用 Python 而不是批处理：cmd 解析 .bat 参数时会按 = 再切一刀，
-DROCM_VERSION=82700 这种参数会被拆成两半，批处理垫片没法安全转发。
"""

import os
import subprocess
import sys

ROOT = os.environ.get("HIP_PATH") or "C:/rocm57"
ARCH = os.environ.get("PYTORCH_ROCM_ARCH") or "gfx906"

DROP = {"--offload-compress"}

args = [a for a in sys.argv[1:] if a not in DROP]

have = set(args)
extra = []
if "-x" not in have:
    extra += ["-x", "hip"]
if not any(a.startswith("--offload-arch") for a in args):
    extra += ["--offload-arch=" + ARCH]
if not any(a.startswith("-std=") for a in args) and not any(
    a.startswith("--std=") for a in args
):
    extra += ["-std=c++17"]
if not any(a.startswith("-fms-runtime-lib") for a in args):
    extra += ["-fms-runtime-lib=dll"]

# 5) 5.7 的 hip-config 在 Windows 上没给 HIP_HIPCC_FLAGS_<CONFIG> 填优化等级，
#    设备端 TU 会按 clang 默认的 -O0 编：kernel 慢，而且大 kernel
#    （rocprim 分段排序）栈帧能到 160KB+，撞 clang 的 128KB 上限直接失败。
#    这里补一个默认等级；调用方显式给了 -O*/_O* 就原样尊重。
OPT = os.environ.get("ROCM_COMPAT_OPT") or "-O2"
if not any(a.startswith("-O") or a.startswith("/O") for a in args):
    extra += [OPT]
extra += [
    "-fms-extensions",
    "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH=1",
    "-D__HIP_PLATFORM_AMD__",
    "-isystem",
    ROOT + "/include",
]

# 设备端 TU 也要能看见兼容层：hipblaslt 桩头文件（HIPContextLight.h 会直接
# include <hipblaslt/hipblaslt.h>）+ 预包含 umbrella（fp8 别名、*Ex 重载等）。
COMPAT_INC = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "include"))
umbrella = os.path.join(COMPAT_INC, "rocm-compat", "umbrella.h")
if os.path.isdir(COMPAT_INC):
    extra += ["-I", COMPAT_INC]
    if os.path.isfile(umbrella):
        extra += ["-include", umbrella]

cmd = [os.path.join(ROOT, "bin", "clang++.exe")] + extra + args
sys.exit(subprocess.call(cmd))
