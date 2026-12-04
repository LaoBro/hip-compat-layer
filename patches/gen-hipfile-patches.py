# -*- coding: utf-8 -*-
"""给两份 hipify 生成的 .hip 产物（git 未跟踪）生成可重复应用的补丁。

这些文件是 hipify 的输出，git 不跟踪，没法直接 `git diff`。所以在内存里把我们手加的
行剥掉得到"hipify 基线"，再做 unified diff，输出标准 a/ b/ 形式，apply 时与普通补丁一致。

用法（在跑过 hipify 的 torch 树上重生成 0006 / 0007）：
    set TORCH_ROOT=D:\\path\\to\\torch215
    set PATCH_OUT=D:\\path\\to\\hip-compat-layer\\patches\\series215
    python patches\\gen-hipfile-patches.py
两个变量都可省略：TORCH_ROOT 缺省取当前目录，PATCH_OUT 缺省取本脚本旁边的 series215/。
"""
import difflib, os, sys

T = os.environ.get("TORCH_ROOT") or os.getcwd()
OUT = os.environ.get("PATCH_OUT") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "series215")
if not os.path.isdir(T):
    sys.exit("TORCH_ROOT 不存在: %s" % T)

CLANG_GATE = "#if defined(__clang__) && __clang_major__ >= 16"
PRAGMAS = {
    "#pragma clang diagnostic push",
    "#pragma clang diagnostic pop",
    '#pragma clang diagnostic ignored "-Wenum-constexpr-conversion"',
}
COMMENT_PREFIXES = (
    "// clang 16+ 把",
    "// （-Wenum-constexpr-conversion）",
    "// （有效范围 0..31）",
    "// 类型分支",
    "// ROCm 5.7 的 hipsolver 用自己的枚举",
    "// 6.x 起才改成直接收 hipblas 枚举",
    '// "no known conversion"',
    "// 兼容层里补了同名重载做数值转型",
)


def strip_noise(lines):
    out, rm = [], 0
    in_gate = False
    skip_blank = False
    for ln in lines:
        s = ln.strip()
        if in_gate:
            rm += 1
            if s == "#endif":
                in_gate = False
                skip_blank = True
            continue
        if s == CLANG_GATE:
            in_gate = True
            rm += 1
            continue
        if s.startswith(COMMENT_PREFIXES) or s == "#include <rocm-compat/r507/solver.h>":
            rm += 1
            skip_blank = s.startswith("#include")
            continue
        if skip_blank and s == "":
            rm += 1
            skip_blank = False
            continue
        skip_blank = False
        out.append(ln)
    return out, rm


JOBS = [
    ("aten/src/ATen/hip/tunable/GemmHipblaslt.h",
     "0006-gemmhipblaslt-enum-constexpr-pragma.patch"),
    ("aten/src/ATen/native/hip/linalg/HIPSolver.cpp",
     "0007-hipsolver-enum-shim-include.patch"),
]

for rel, outname in JOBS:
    p = os.path.join(T, rel.replace("/", os.sep))
    cur = open(p, encoding="utf-8", newline="").read().splitlines(keepends=True)
    base, rm = strip_noise(list(cur))
    diff = list(difflib.unified_diff(base, cur, fromfile="a/" + rel, tofile="b/" + rel, n=4, lineterm="\n"))
    body = "".join(diff)
    open(os.path.join(OUT, outname), "w", encoding="utf-8", newline="\n").write(
        "diff --git a/%s b/%s\n" % (rel, rel) + body)
    print("%-52s 剥离 %d 行, 补丁 %d 行" % (rel, rm, len(diff)))
