// MIOpen 导出宏（ROCm 兼容层自备）。
// 真 MIOpen 的头里 MIOPEN_EXPORT 会展开成 __attribute__((visibility("default"))) 或
// __declspec(dllimport)；这里的实现是编进 torch_hip 的静态桩，不需要任何修饰。
#pragma once
#define MIOPEN_EXPORT