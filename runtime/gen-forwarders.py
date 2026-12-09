"""扫描「按新 ROCm 编好的二进制」到底要哪些 HIP 符号，生成 src/forwarders.h。

原理：Windows 的转发导出（/export:x=real.x）能让本层不写一行代码就把 5.7 已有的
符号原样透传，但必须先知道调用方要什么。所以先读真实 5.7 运行库的导出表，再读
目标二进制的导入表，取交集生成转发指令，差集写进 missing.txt（需要手写实现）。

用法（默认值就是本机布局，可直接跑）：
    python gen-forwarders.py
    python gen-forwarders.py --roots D:\\x\\torch\\lib --real-name amdhip57
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

DUMPBIN_DEFAULT = (r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
                   r"\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64\dumpbin.exe")
REAL_DEFAULT = r"C:\Users\Liu\rocmlibs\5.7\amdhip64.dll"
ROOTS_DEFAULT = [
    r"C:\amdtorch\Lib\site-packages\torch\lib",
    r"C:\amdtorch\Lib\site-packages\_rocm_sdk_core\bin",
    r"C:\amdtorch\Lib\site-packages\_rocm_sdk_libraries_gfx906\bin",
]

# 本层自己实现，不能再转发，否则导出冲突。
OWN = {"hipGetProcAddress", "hipDriverGetVersion", "hipGetDevicePropertiesR0600",
       "hipDrvLaunchKernelEx", "hipExtGetLastError", "hipEventRecordWithFlags"}

RE_DLL = re.compile(r"^ {4}(\S+\.dll)\s*$", re.I)
RE_SYM = re.compile(r"^\s+[0-9A-Fa-f]+\s+(\S+)\s*$")   # hint 列可能是 7B / D1 这种十六进制


def dump(dumpbin, *args):
    p = subprocess.run([dumpbin, "/nologo", *args], capture_output=True,
                       text=True, errors="replace")
    return p.stdout


def exports_of(dumpbin, dll):
    names = set()
    for line in dump(dumpbin, "/EXPORTS", str(dll)).splitlines():
        m = re.match(r"^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)", line)
        if m:
            names.add(m.group(1))
    return names


def imports_of(dumpbin, dll, target):
    """返回 dll 从 target 导入的符号名集合。"""
    res, cur, started = set(), None, False
    for line in dump(dumpbin, "/IMPORTS", str(dll)).splitlines():
        if "Import Address Table" in line:
            started = True
            continue
        m = RE_DLL.match(line)
        if m:
            cur = m.group(1).lower()
            continue
        if started and cur == target.lower():
            m = RE_SYM.match(line)
            if m:
                res.add(m.group(1))
    return res


def main():
    ap = argparse.ArgumentParser(description="生成 HIP 运行期兼容层的转发头")
    ap.add_argument("--dumpbin", default=DUMPBIN_DEFAULT)
    ap.add_argument("--real-dll", default=REAL_DEFAULT, help="真实 5.7 运行库（取导出表）")
    ap.add_argument("--real-name", default="amdhip57.dll",
                    help="转发目标模块名（建议把 5.7 运行库改名成它，避免与 6/7 同名冲突）")
    ap.add_argument("--roots", nargs="*", default=ROOTS_DEFAULT,
                    help="要扫描的目录（调用方二进制所在）")
    ap.add_argument("--target", default="amdhip64_7.dll", help="调用方导入的 HIP DLL 名")
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "src"))
    args = ap.parse_args()

    real = Path(args.real_dll)
    if not real.exists():
        sys.exit(f"真实运行库不存在: {real}")
    if not Path(args.dumpbin).exists():
        sys.exit(f"找不到 dumpbin: {args.dumpbin}")

    real_exports = exports_of(args.dumpbin, real)
    print(f"{real.name} 导出 {len(real_exports)} 个")

    need, scanned = set(), 0
    for root in args.roots:
        rp = Path(root)
        if not rp.is_dir():
            print(f"跳过（不存在）: {rp}")
            continue
        for dll in sorted(rp.glob("*.dll")):
            if dll.name.lower() in (args.target.lower(), args.real_name.lower()):
                continue
            scanned += 1
            need |= imports_of(args.dumpbin, dll, args.target)
    print(f"扫描 {scanned} 个 DLL，合计需要 {len(need)} 个符号")

    forward = sorted((need & real_exports) - OWN)
    missing = sorted(need - real_exports - OWN)
    print(f"可转发 {len(forward)} 个；需手写 {len(missing)} 个：{', '.join(missing) or '无'}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    module = args.real_name.rsplit(".", 1)[0]
    lines = ["// 由 gen-forwarders.py 生成，勿手改。",
             f"// 转发目标: {args.real_name}（真实 5.7 运行库）",
             "// Windows 限制：转发只解析已加载模块，使用前须先加载真实运行库。"]
    lines += [f'#pragma comment(linker, "/export:{n}={module}.{n}")' for n in forward]
    (out_dir / "forwarders.h").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "missing.txt").write_text("\n".join(missing) + "\n", encoding="utf-8")
    print(f"已写 {out_dir / 'forwarders.h'} 与 missing.txt")


if __name__ == "__main__":
    main()
