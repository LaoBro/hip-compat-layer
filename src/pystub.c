/* torch_python 的模块入口。
 *
 * 上游 torch/csrc/stub.c 里就是这个内容，但 torch 2.10 的 CMake 全程没有引用它
 * （只在 setup.py 的打包路径里出现过），结果 torch_python.dll 导出了 503 个符号
 * 却没有 PyInit__C，import _C 报
 *   dynamic module does not define module export function (PyInit__C)
 *
 * initModule() 由 torch/csrc/Module.cpp 以 `extern "C" TORCH_PYTHON_API` 定义，
 * 所以这里必须按 C 编译（文件名 .c 保证这点），否则名字会被 C++ 修饰。
 */

#include <Python.h>

extern PyObject* initModule(void);

/* PyMODINIT_FUNC 在 Windows 上展开成 __declspec(dllexport) PyObject* */
PyMODINIT_FUNC PyInit__C(void)
{
  return initModule();
}
