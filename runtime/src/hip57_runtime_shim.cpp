// hip-compat-layer / runtime —— 运行期 ABI 兼容层（顶替 amdhip64_*.dll）
//
// 与上层（编译期层：include/ + cmake/ + patches/）的分工：
//   编译期层解决「源码按新 ROCm 写、5.7 头库不够」；
//   本文件解决「二进制已经编好了、按新 ROCm 的 DLL 名和 ABI 找 HIP」。
// 后者不需要任何源码，也不需要重新编译，只在运行期顶替一个 DLL 名字。
//
// 两种部署形态（产物同一个，文件名不同）：
//   A. 调用方按 ROCm 6.x 命名找 amdhip64_6.dll   → 命名成 amdhip64_6.dll 覆盖过去
//   B. 调用方按 7.x 命名找 amdhip64_7.dll        → 命名成 amdhip64_7.dll 覆盖过去
//   C. 调用方只找 amdhip64.dll（如 triton-windows），用环境变量指过来
//      （TRITON_LIBHIP_PATH / HIP57_REAL_DLL 同目录即可），不要覆盖真的 5.7 运行库。
//
// 设计要点
//   1. 只手写少量入口：hipGetProcAddress（5.7 根本没有）、hipDriverGetVersion（谎报
//      6.1.0，过调用方的版本门限）、hipGetDevicePropertiesR0600（布局转换）、
//      以及 5.7 缺的 hipDrvLaunchKernelEx / hipExtGetLastError / hipEventRecordWithFlags。
//      其余符号一律走链接器转发，见 src/forwarders.h（由 gen-forwarders.py 生成）。
//   2. 版本谎报后，调用方会按 6.x 的 hipDeviceProp_t 解释内存，因此属性结构必须真转换：
//      见下面的 Prop57 / Prop63。默认 R0600 布局；要 5.7 直通时设 HIP57_PROPS_ABI=57。
//   3. 真实运行库的位置：HIP57_REAL_DLL（兼容旧名 TRITON_HIP_REAL_DLL）→ 同目录
//      amdhip57.dll → amdhip64.dll。
//   4. Windows 限制：转发导出只解析「已加载」的模块，所以使用前必须先把真实运行库
//      拉进进程（verify-runtime.ps1 与 run 脚本都先 LoadLibrary 一次）。
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// ROCm 7 的用户态库在导入表里静态依赖 71 个 HIP 符号；其中 69 个在 5.7 里名字和
// 签名都没变，直接用链接器转发（/export:x=amdhip64.x）。剩下的 3 个见下方实现。
#include "forwarders.h"

typedef int hipError_t;
static const hipError_t kSuccess = 0;
static const hipError_t kInvalidValue = 1;      // hipErrorInvalidValue
static const hipError_t kNotSupported = 801;    // hipErrorNotSupported

// 环境变量双名：HIP57_* 为本层正式名，TRITON_* 为兼容早期脚本的旧名。
static const char* env_first(const char* primary, const char* legacy) {
    if (const char* v = std::getenv(primary)) return v;
    return std::getenv(legacy);
}

// ---------------------------------------------------------------- 真实 DLL
static HMODULE real_module() {
    static HMODULE h = []() -> HMODULE {
        if (const char* p = env_first("HIP57_REAL_DLL", "TRITON_HIP_REAL_DLL")) {
            if (HMODULE m = LoadLibraryA(p)) return m;
            std::fprintf(stderr, "[hip57-shim] HIP57_REAL_DLL '%s' 加载失败 (err=%lu)\n",
                         p, GetLastError());
        }
        // 兼容层改名布局：真实 5.7 运行库以 amdhip57.dll 位于同目录（转发目标）。
        static const char* kCands[2] = {"amdhip57.dll", "amdhip64.dll"};
        for (int i = 0; i < 2; ++i) {
            if (HMODULE m = GetModuleHandleA(kCands[i])) return m;
        }
        for (int i = 0; i < 2; ++i) {
            if (HMODULE m = LoadLibraryA(kCands[i])) return m;
        }
        std::fprintf(stderr, "[hip57-shim] 找不到 amdhip57.dll / amdhip64.dll (err=%lu)\n",
                     GetLastError());
        return nullptr;
    }();
    return h;
}

static void* real_symbol(const char* name) {
    HMODULE m = real_module();
    if (!m) return nullptr;
    return reinterpret_cast<void*>(GetProcAddress(m, name));
}

// ---------------------------------------------------------------- 版本号
// HIP 版本格式：major*10000000 + minor*100000 + patch
static int spoof_version() {
    static int v = []() -> int {
        if (const char* s = env_first("HIP57_SPOOF_VERSION", "TRITON_HIP_SPOOF_VERSION")) {
            int parsed = std::atoi(s);
            if (parsed > 0) return parsed;
        }
        return 60100000;   // 6.1.0
    }();
    return v;
}

extern "C" __declspec(dllexport) hipError_t hipDriverGetVersion(int* version) {
    if (!version) return kInvalidValue;
    *version = spoof_version();
    return kSuccess;
}

// ---------------------------------------------------------------- 设备属性
// 5.7 的 hipDeviceProp_t（"R0500" 布局）。字段顺序照抄 hip_runtime_api.h。
struct Prop57 {
    char name[256];
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int regsPerBlock;
    int warpSize;
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    int clockRate;
    int memoryClockRate;
    int memoryBusWidth;
    size_t totalConstMem;
    int major;
    int minor;
    int multiProcessorCount;
    int l2CacheSize;
    int maxThreadsPerMultiProcessor;
    int computeMode;
    int clockInstructionRate;
    unsigned int arch;                       // 17 个单 bit 位域，占 4 字节
    int concurrentKernels;
    int pciDomainID;
    int pciBusID;
    int pciDeviceID;
    size_t maxSharedMemoryPerMultiProcessor;
    int isMultiGpuBoard;
    int canMapHostMemory;
    int gcnArch;
    char gcnArchName[256];
    int integrated;
    int cooperativeLaunch;
    int cooperativeMultiDeviceLaunch;
    int maxTexture1DLinear;
    int maxTexture1D;
    int maxTexture2D[2];
    int maxTexture3D[3];
    unsigned int* hdpMemFlushCntl;
    unsigned int* hdpRegFlushCntl;
    size_t memPitch;
    size_t textureAlignment;
    size_t texturePitchAlignment;
    int kernelExecTimeoutEnabled;
    int ECCEnabled;
    int tccDriver;
    int cooperativeMultiDeviceUnmatchedFunc;
    int cooperativeMultiDeviceUnmatchedGridDim;
    int cooperativeMultiDeviceUnmatchedBlockDim;
    int cooperativeMultiDeviceUnmatchedSharedMem;
    int isLargeBar;
    int asicRevision;
    int managedMemory;
    int directManagedMemAccessFromHost;
    int concurrentManagedAccess;
    int pageableMemoryAccess;
    int pageableMemoryAccessUsesHostPageTables;
};

// 6.x 的 hipDeviceProp_tR0600 布局。只有当调用方按 6.x/7.x 头文件编译时才需要。
struct Prop63 {
    char name[256];
    struct { char bytes[16]; } uuid;
    char luid[8];
    unsigned int luidDeviceNodeMask;
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int regsPerBlock;
    int warpSize;
    size_t memPitch;
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    int clockRate;
    size_t totalConstMem;
    int major;
    int minor;
    size_t textureAlignment;
    size_t texturePitchAlignment;
    int deviceOverlap;
    int multiProcessorCount;
    int kernelExecTimeoutEnabled;
    int integrated;
    int canMapHostMemory;
    int computeMode;
    int maxTexture1D;
    int maxTexture1DMipmap;
    int maxTexture1DLinear;
    int maxTexture2D[2];
    int maxTexture2DMipmap[2];
    int maxTexture2DLinear[3];
    int maxTexture2DGather[2];
    int maxTexture3D[3];
    int maxTexture3DAlt[3];
    int maxTextureCubemap;
    int maxTexture1DLayered[2];
    int maxTexture2DLayered[3];
    int maxTextureCubemapLayered[2];
    int maxSurface1D;
    int maxSurface2D[2];
    int maxSurface3D[3];
    int maxSurface1DLayered[2];
    int maxSurface2DLayered[3];
    int maxSurfaceCubemap;
    int maxSurfaceCubemapLayered[2];
    size_t surfaceAlignment;
    int concurrentKernels;
    int ECCEnabled;
    int pciBusID;
    int pciDeviceID;
    int pciDomainID;
    int tccDriver;
    int asyncEngineCount;
    int unifiedAddressing;
    int memoryClockRate;
    int memoryBusWidth;
    int l2CacheSize;
    int persistingL2CacheMaxSize;
    int maxThreadsPerMultiProcessor;
    int streamPrioritiesSupported;
    int globalL1CacheSupported;
    int localL1CacheSupported;
    size_t sharedMemPerMultiprocessor;
    int regsPerMultiprocessor;
    int managedMemory;
    int isMultiGpuBoard;
    int multiGpuBoardGroupID;
    int hostNativeAtomicSupported;
    int singleToDoublePrecisionPerfRatio;
    int pageableMemoryAccess;
    int concurrentManagedAccess;
    int computePreemptionSupported;
    int canUseHostPointerForRegisteredMem;
    int cooperativeLaunch;
    int cooperativeMultiDeviceLaunch;
    size_t sharedMemPerBlockOptin;
    int pageableMemoryAccessUsesHostPageTables;
    int directManagedMemAccessFromHost;
    int maxBlocksPerMultiProcessor;
    int accessPolicyMaxWindowSize;
    size_t reservedSharedMemPerBlock;
    int hostRegisterSupported;
    int sparseHipArraySupported;
    int hostRegisterReadOnlySupported;
    int timelineSemaphoreInteropSupported;
    int memoryPoolsSupported;
    int gpuDirectRDMASupported;
    unsigned int gpuDirectRDMAFlushWritesOptions;
    int gpuDirectRDMaWritesOrdering;
    unsigned int memoryPoolSupportedHandleTypes;
    int deferredMappingHipArraySupported;
    int ipcEventSupported;
    int clusterLaunch;
    int unifiedFunctionPointers;
    int reserved[63];
    int hipReserved[32];
    char gcnArchName[256];
    size_t maxSharedMemoryPerMultiProcessor;
    int clockInstructionRate;
    unsigned int arch;
    unsigned int* hdpMemFlushCntl;
    unsigned int* hdpRegFlushCntl;
    int cooperativeMultiDeviceUnmatchedFunc;
    int cooperativeMultiDeviceUnmatchedGridDim;
    int cooperativeMultiDeviceUnmatchedBlockDim;
    int cooperativeMultiDeviceUnmatchedSharedMem;
    int isLargeBar;
    int asicRevision;
};

static bool props_abi_is_r0600() {
    static bool r0600 = []() -> bool {
        // 默认 R0600：现代 HIP 头文件把 hipDeviceProp_t 宏定义成 hipDeviceProp_tR0600，
        // 调用方随之按 6.x 布局解释内存。只有显式要 5.7 布局直通时才关掉。
        const char* s = env_first("HIP57_PROPS_ABI", "TRITON_HIP_PROPS_ABI");
        if (!s) return true;
        return !(std::strcmp(s, "57") == 0 || std::strcmp(s, "500") == 0);
    }();
    return r0600;
}

static hipError_t props_r0600(Prop63* p, int device) {
    if (!p) return kInvalidValue;
    std::memset(p, 0, sizeof *p);
    typedef hipError_t (*Props57Fn)(Prop57*, int);
    static Props57Fn f = reinterpret_cast<Props57Fn>(real_symbol("hipGetDeviceProperties"));
    if (!f) return kNotSupported;
    Prop57 s;
    std::memset(&s, 0, sizeof s);
    const hipError_t e = f(&s, device);
    if (e) return e;

    std::memcpy(p->name, s.name, sizeof p->name);
    p->totalGlobalMem = s.totalGlobalMem;
    p->sharedMemPerBlock = s.sharedMemPerBlock;
    p->regsPerBlock = s.regsPerBlock;
    p->warpSize = s.warpSize;
    p->memPitch = s.memPitch;
    p->maxThreadsPerBlock = s.maxThreadsPerBlock;
    std::memcpy(p->maxThreadsDim, s.maxThreadsDim, sizeof p->maxThreadsDim);
    std::memcpy(p->maxGridSize, s.maxGridSize, sizeof p->maxGridSize);
    p->clockRate = s.clockRate;
    p->totalConstMem = s.totalConstMem;
    p->major = s.major;
    p->minor = s.minor;
    p->textureAlignment = s.textureAlignment;
    p->texturePitchAlignment = s.texturePitchAlignment;
    p->multiProcessorCount = s.multiProcessorCount;
    p->kernelExecTimeoutEnabled = s.kernelExecTimeoutEnabled;
    p->integrated = s.integrated;
    p->canMapHostMemory = s.canMapHostMemory;
    p->computeMode = s.computeMode;
    p->maxTexture1D = s.maxTexture1D;
    p->maxTexture1DLinear = s.maxTexture1DLinear;
    std::memcpy(p->maxTexture2D, s.maxTexture2D, sizeof p->maxTexture2D);
    std::memcpy(p->maxTexture3D, s.maxTexture3D, sizeof p->maxTexture3D);
    p->concurrentKernels = s.concurrentKernels;
    p->ECCEnabled = s.ECCEnabled;
    p->pciBusID = s.pciBusID;
    p->pciDeviceID = s.pciDeviceID;
    p->pciDomainID = s.pciDomainID;
    p->tccDriver = s.tccDriver;
    p->memoryClockRate = s.memoryClockRate;
    p->memoryBusWidth = s.memoryBusWidth;
    p->l2CacheSize = s.l2CacheSize;
    p->maxThreadsPerMultiProcessor = s.maxThreadsPerMultiProcessor;
    p->managedMemory = s.managedMemory;
    p->isMultiGpuBoard = s.isMultiGpuBoard;
    p->pageableMemoryAccess = s.pageableMemoryAccess;
    p->concurrentManagedAccess = s.concurrentManagedAccess;
    p->cooperativeLaunch = s.cooperativeLaunch;
    p->cooperativeMultiDeviceLaunch = s.cooperativeMultiDeviceLaunch;
    p->pageableMemoryAccessUsesHostPageTables = s.pageableMemoryAccessUsesHostPageTables;
    p->directManagedMemAccessFromHost = s.directManagedMemAccessFromHost;
    std::memcpy(p->gcnArchName, s.gcnArchName, sizeof p->gcnArchName);
    p->maxSharedMemoryPerMultiProcessor = s.maxSharedMemoryPerMultiProcessor;
    p->clockInstructionRate = s.clockInstructionRate;
    p->arch = s.arch;
    p->hdpMemFlushCntl = s.hdpMemFlushCntl;
    p->hdpRegFlushCntl = s.hdpRegFlushCntl;
    p->cooperativeMultiDeviceUnmatchedFunc = s.cooperativeMultiDeviceUnmatchedFunc;
    p->cooperativeMultiDeviceUnmatchedGridDim = s.cooperativeMultiDeviceUnmatchedGridDim;
    p->cooperativeMultiDeviceUnmatchedBlockDim = s.cooperativeMultiDeviceUnmatchedBlockDim;
    p->cooperativeMultiDeviceUnmatchedSharedMem = s.cooperativeMultiDeviceUnmatchedSharedMem;
    p->isLargeBar = s.isLargeBar;
    p->asicRevision = s.asicRevision;
    p->luidDeviceNodeMask = 1;
    return kSuccess;
}

// ---------------------------------------------------------------- 符号解析
// ROCm 7 的用户态库（MIOpen / rocblas / hipfft / rocsolver / rocsparse / hipdnn /
// blaslt / rocfft，共 8 个）在导入表里静态依赖这个名字，所以必须真导出。
extern "C" __declspec(dllexport) hipError_t hipGetDevicePropertiesR0600(Prop63* p, int device) {
    return props_r0600(p, device);
}

// hipDrvLaunchKernelEx 是 7.x 新增的驱动式启动入口，5.7 没有对应实现。
// 只有 libhipblaslt 用；返回 NotSupported 让它走 hipModuleLaunchKernel 回退。
extern "C" __declspec(dllexport) hipError_t hipDrvLaunchKernelEx(
    void* config, void* f, void** params, void** extra) {
    (void)config; (void)f; (void)params; (void)extra;
    return kNotSupported;
}

// ROCm 7 的 rocblas 会用 hipExtGetLastError；5.7 没有这个名字，等价于 hipGetLastError。
extern "C" __declspec(dllexport) hipError_t hipExtGetLastError(void) {
    typedef hipError_t (*Fn)();
    static Fn f = reinterpret_cast<Fn>(real_symbol("hipGetLastError"));
    return f ? f() : kSuccess;
}

// hipEventRecordWithFlags 是 7.x 新增；5.7 只有 hipEventRecord，忽略 flags 降级即可。
extern "C" __declspec(dllexport) hipError_t hipEventRecordWithFlags(
    void* event, void* stream, unsigned int flags) {
    (void)flags;
    typedef hipError_t (*Fn)(void*, void*);
    static Fn f = reinterpret_cast<Fn>(real_symbol("hipEventRecord"));
    return f ? f(event, stream) : kNotSupported;
}

static void* resolve(const char* symbol) {
    if (std::strcmp(symbol, "hipDriverGetVersion") == 0)
        return reinterpret_cast<void*>(&hipDriverGetVersion);
    // 现代 HIP 头文件里 hipGetDeviceProperties 是宏，展开成 ...R0600；两种拼写都要认。
    const bool is_props =
        std::strcmp(symbol, "hipGetDeviceProperties") == 0 ||
        std::strcmp(symbol, "hipGetDevicePropertiesR0600") == 0;
    if (is_props) {
        // R0600 拼写在 5.7 上根本不存在，只能走转换；5.7 拼写则听从 ABI 开关。
        if (props_abi_is_r0600() || std::strcmp(symbol, "hipGetDevicePropertiesR0600") == 0)
            return reinterpret_cast<void*>(&props_r0600);
        return real_symbol(symbol);
    }
    return real_symbol(symbol);
}

// hipGetProcAddress(symbol, &pfn, hipVersion, flags, &symbolStatus)
extern "C" __declspec(dllexport) hipError_t hipGetProcAddress(
    const char* symbol, void** pfn, int hipVersion,
    unsigned long long flags, int* symbolStatus) {
    (void)hipVersion;
    (void)flags;
    if (symbolStatus) *symbolStatus = 0;
    if (!symbol || !pfn) return kInvalidValue;
    void* p = resolve(symbol);
    if (!p) {
        static int said = 0;
        if (said < 20) {
            ++said;
            std::fprintf(stderr, "[hip57-shim] 未解析符号: %s\n", symbol);
        }
        if (symbolStatus) *symbolStatus = 1;
        return kNotSupported;
    }
    *pfn = p;
    return kSuccess;
}
