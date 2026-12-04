# -*- coding: utf-8 -*-
"""从 vendored 的 miopen/miopen.h 生成桩实现。

本机（Windows HIP SDK 5.7/6.1）没有 MIOpen，但 torch 在 USE_ROCM 下无条件编译
aten/src/ATen/miopen/** 与 native/miopen/**，链接期需要这些符号。于是：
  * 头用 MIOpen rocm-5.7.0 的原版（声明全）；
  * 实现全部返回 miopenStatusNotImplemented（指针返回 nullptr、字符串返回提示文案）。
运行时不会真的跑通卷积，走 torch 的回退路径。
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
HDR = os.path.join(LAYER, "include", "miopen", "miopen.h")
OUT = os.path.join(LAYER, "src", "miopen_api_stub.cpp")

text = open(HDR, encoding="utf-8", errors="replace").read()

decls = []
i = 0
while True:
    m = re.search(r"MIOPEN_EXPORT\s+([A-Za-z_][\w\s\*]*?)\s+(\w+)\s*\(", text[i:])
    if not m:
        break
    ret = " ".join(m.group(1).split())
    name = m.group(2)
    start = i + m.end()
    depth, j = 1, start
    while depth:
        ch = text[j]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        j += 1
    params = text[start:j - 1]
    # 声明结尾（去掉可能的 MIOPEN_DEPRECATED 之类修饰）
    tail_end = text.find(";", j)
    tail = text[j:tail_end]
    i = tail_end + 1
    decls.append((ret, name, params, tail.strip()))


def clean_params(p):
    """去掉默认值、注释、换行，split 成参数列表（保持类型，去掉形参名不影响定义合法性）。"""
    p = re.sub(r"/\*.*?\*/", " ", p, flags=re.S)
    p = p.replace("//", " ")
    p = " ".join(p.split())
    if not p or p == "void":
        return ""
    out, depth, cur = [], 0, ""
    for ch in p:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    cleaned = []
    for item in out:
        item = item.split("=")[0].strip()
        cleaned.append(item)
    return ", ".join(cleaned)


def body_for(ret):
    if "*" in ret:
        if "char" in ret:
            return '  return "miopen: stub build (no MIOpen on this machine)";'
        return "  return nullptr;"
    if ret == "miopenStatus_t":
        return "  return miopenStatusNotImplemented;"
    if ret == "bool":
        return "  return false;"
    if ret in ("size_t", "int", "unsigned int", "long"):
        return "  return 0;"
    if ret == "float":
        return "  return 0.0f;"
    return "  return {};"


seen, parts = set(), []
for ret, name, params, tail in decls:
    if name in seen:
        continue
    seen.add(name)
    ps = clean_params(params)
    parts.append("MIOPEN_EXPORT %s %s(%s) {\n%s\n}" % (ret, name, ps, body_for(ret)))

head = """// MIOpen 桩实现（ROCm 兼容层）。
//
// 生成方式：patches/gen-miopen-stub.py 解析 include/miopen/miopen.h（MIOpen
// rocm-5.7.0 原版声明）后逐个生成函数体。本机没有 MIOpen 运行库，这些函数只用于
// 满足 torch_hip 的链接需求，统一返回 miopenStatusNotImplemented；指针返回 nullptr。
// 也就是说：卷积/池化/RNN/CTC 这些走 MIOpen 的路径在运行时不可用，torch 会报
// "miopen error" 或走回退实现。
//
// 不要手工改这个文件——改生成脚本后重新生成。
#include <miopen/miopen.h>

// aten/src/ATen/miopen/miopen-wrapper.h 在 MIOPEN_VERSION_MAJOR < 3.4 时会自己声明
// 这一族（原型来自 MIOpen 私有头 miopen_internal.h），vendor 的 2.20.0 公共头里没有，
// 所以生成器扫不到，必须手写。否则链接报 undefined symbol: miopenSetConvolutionFindMode。
// 注意必须显式 extern "C"：它没有头里的声明，光靠“前面有过声明”拿不到 C 链接，
// 否则编出来是 C++ 修饰名，链接期照样找不到。
extern "C" {
typedef enum {
  miopenConvolutionFindModeNormal = 1,
} miopenConvolutionFindMode_t;

MIOPEN_EXPORT miopenStatus_t miopenSetConvolutionFindMode(
    miopenConvolutionDescriptor_t convDesc,
    miopenConvolutionFindMode_t findMode) {
  return miopenStatusNotImplemented;
}
}
"""

open(OUT, "w", encoding="utf-8", newline="\n").write(head + "\n\n".join(parts) + "\n")
print("生成 %d 个函数" % len(parts))
