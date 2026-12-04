# -*- coding: utf-8 -*-
"""从 ROCm 5.7 的 hipsolver-compat.h 里抽出指定函数的声明，生成"枚举换成 hipblas 版"的
转发重载，追加到 hip-compat-layer 的 r507/solver.h 里。
枚举数值在两版 SDK 里是对齐的（111/112/113、121/122），所以转型是值保持的。
"""
import re, sys

HDR = r"C:\Program Files\AMD\ROCm\5.7\include\hipsolver\internal\hipsolver-compat.h"
OUT = r"D:\TheRock-probe\spike215\solver-gen.h"

FAMILIES = []
LOG = r"D:\TheRock-probe\spike215\hipsolver-syntax.log"
DTYPES = []
for line in open(LOG, encoding="utf-8", errors="replace"):
    m = re.search(r"no matching function for call to '(\w+)'", line)
    if m and m.group(1) not in FAMILIES and m.group(1).startswith("hipsolverDn"):
        FAMILIES.append(m.group(1))

REPL = [
    ("hipsolverOperation_t", "hipblasOperation_t"),
    ("hipsolverFillMode_t", "hipblasFillMode_t"),
    ("hipsolverSideMode_t", "hipblasSideMode_t"),
]

text = open(HDR, encoding="utf-8", errors="replace").read()


def extract(name):
    m = re.search(r"HIPSOLVER_EXPORT\s+hipsolverStatus_t\s+" + name + r"\s*\(", text)
    if not m:
        return None
    i = m.end()
    depth, start = 1, i
    while depth:
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        i += 1
    return text[start:i - 1]


def split_params(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    return [" ".join(p.split()) for p in out]


def param_name(p):
    # 最后一个标识符即可（形如 "const double* A" / "double* A[]"）
    m = re.findall(r"[A-Za-z_]\w*", p)
    return m[-1]


blocks, missing = [], []
for full in FAMILIES:
        raw = extract(full)
        if raw is None:
            missing.append(full)
            continue
        params = split_params(raw)
        new_params, call_args = [], []
        for p in params:
            newp = p
            for a, b in REPL:
                if re.search(r"\b" + a + r"\b", p):
                    newp = re.sub(r"\b" + a + r"\b", b, p)
                    call_args.append("static_cast<%s>(%s)" % (a, param_name(p)))
                    break
            else:
                call_args.append(param_name(p))
            new_params.append(newp)
        blocks.append((full, new_params, call_args))

lines = []
for full, ps, args in blocks:
    lines.append("inline hipsolverStatus_t %s(" % full)
    for k, p in enumerate(ps):
        tail = "," if k < len(ps) - 1 else ") {"
        lines.append("    %-42s%s" % (p, tail))
    argstr = ", ".join(args)
    wrapped = "    return ::%s(" % full
    lines.append(wrapped + argstr + ");")
    lines.append("}")
    lines.append("")

open(OUT, "w", encoding="utf-8").write("\n".join(lines))
print("generated", len(blocks), "functions")
if missing:
    print("MISSING:", ",".join(missing))
