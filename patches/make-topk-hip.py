import io
import sys

HIP = r"D:\TheRock-probe\torch210-amd\aten\src\ATen\native\hip\TensorTopK.hip"
CU = r"D:\TheRock-probe\torch210-amd\aten\src\ATen\native\cuda\TensorTopK.cu"
OUT = r"D:\TheRock-probe\TensorTopK.new.hip"

raw = open(HIP, "rb").read()
crlf = b"\r\n" in raw
nl = "\r\n" if crlf else "\n"

hip = raw.decode("utf-8-sig").replace("\r\n", "\n").split("\n")
cu = open(CU, "rb").read().decode("utf-8-sig").replace("\r\n", "\n").split("\n")

# 校验锚点，防止行号漂移后拼错
assert "namespace sbtopk" in hip[25], hip[25]
assert hip[34].startswith("template <typename T, typename IndexType, int Dim, bool WithKthValues>"), hip[34]
assert hip[52].startswith("#if defined(USE_ROCM)"), hip[52]
assert hip[62].startswith("#endif"), hip[62]
assert hip[180].strip() == "};", hip[180]
assert hip[216].startswith("} // namespace sbtopk"), hip[216]
assert cu[172].startswith("#else"), cu[172]
assert cu[386].startswith("#endif"), cu[386]

head = hip[0:34]                 # 1..34  头文件与 AddOp
generic = hip[34:181]            # 35..181 通用 gatherTopK（改为纯 smem[32]）
launch = hip[182:216]            # 183..216 sbtopk::launch
tail = hip[216:]                 # 217..   } + mbtopk 及之后

# 通用分支里原本的 #if defined(USE_ROCM) smem[256] 三行判断去掉，回落成纯 smem[32]
assert generic[18].startswith("#if defined(USE_ROCM)"), generic[18]
assert generic[28].startswith("#endif"), generic[28]
assert generic[29].lstrip().startswith("IndexType slice = getLinearBlockId"), generic[29]
generic = generic[:18] + ["  __shared__ int smem[32]; // one per each warp, up to warp limit", ""] + generic[29:]

rocm = cu[173:386]               # 174..386 fork 的 ROCm 专用 sbtopk

out = []
out += head
out += ["#if defined(USE_ROCM)",
        "// ---- 以下取自 ROCm/pytorch release/2.10 aten/src/ATen/native/cuda/TensorTopK.cu 的",
        "// ---- #else (USE_ROCM) 分支，原样保留：warp 级压缩 + 自带 smem[256]（radixSelect 双缓冲需要）。",
        "// ---- 不要再替换成通用实现：通用实现只按 smem[0..3] 假设，与这里的 radixSelect 尺寸不符。"]
out += rocm
out += ["#else"]
out += generic
out += ["#endif"]
out += launch
out += tail

text = nl.join(out)

# 清掉 should_use_multiblock 里那条已经作废的根因注释（注意 nl 是 CRLF）
stale = (
    "#if defined(USE_ROCM)",
    "  // 曾一度无条件 return true（让 ROCm 全走 mbtopk）来绕开 sbtopk 的 TDR。",
    "  // 真正的根因是上面 sbtopk 的 smem 只有 32 个 int 而 ROCm 版 radixSelect 要 256 个",
    "  // （fork 的 mbtopk 已经把同一处修成 smem[256]，sbtopk 这半边漏了）。",
    "  // smem 按 256 声明后 sbtopk 可正常使用，故保留上游启发式。",
    "#endif",
)
fresh = [
    "  // sbtopk 走上面 #if defined(USE_ROCM) 分支（fork 原版实现，自带 smem[256]，",
    "  // 与 radixSelect 的双缓冲尺寸自洽），所以这里保留上游启发式，无需无条件走 mbtopk。",
]
hit = False
for i in range(len(out) - len(stale)):
    if all(out[i + j] == stale[j] for j in range(len(stale))):
        out[i:i + len(stale)] = fresh
        hit = True
        break
print("STALE_COMMENT_REMOVED" if hit else "WARN: 未找到待清理的旧注释块")
text = nl.join(out)

open(OUT, "w", encoding="utf-8", newline="").write(text)

print("WROTE", OUT)
print("lines:", len(out), "newline:", "CRLF" if crlf else "LF")
for i, line in enumerate(out):
    if any(k in line for k in ("smem[", "reserveWarpSpace", "radixSelect<", "#if defined(USE_ROCM)", "#else", "#endif")):
        print(f"{i+1:5}: {line.strip()[:110]}")
