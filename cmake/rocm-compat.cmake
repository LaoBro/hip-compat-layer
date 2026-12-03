# rocm-compat 接入脚本：给目标注入兼容层的头路径、强制预包含，以及链接期桩。
#
# 用法（在目标创建之后）：
#   include(<rocm-compat>/cmake/rocm-compat.cmake)
#   rocm_compat_attach(torch_hip)
#   rocm_compat_attach(torch_python)
#
# 只有 HIP 目标需要接入；CPU 目标接入反而会把吃不到的好处变成编译负担。
#
# 说明：早期版本只注入头路径，链接期缺的符号靠在 build.ninja 上手工追加 obj
# （rocm-compat/make-stubs.ps1）。那种做法任何一次 CMake 重生成都会被覆盖，
# 现在改成 target_sources 直接编进目标，重配后依然有效。

include_guard(GLOBAL)

set(ROCM_COMPAT_DIR "${CMAKE_CURRENT_LIST_DIR}/.." CACHE PATH "rocm-compat 根目录")

option(ROCM_COMPAT_LINK_STUBS
  "把链接期桩编进 torch_hip / torch_python（Windows 5.x SDK 缺 hipBLASLt/MIOpen、hipblas 缺 Batched 族时必需）" ON)

# 每个目标该补哪些桩。
# torch_hip：新版 aten/hip 无条件引用、而 SDK 里根本不存在的符号。
# torch_python：OCML 主机侧数学函数 + 模块入口 PyInit__C。
function(rocm_compat_stub_sources target out_var)
  set(_srcs "")
  if("${target}" STREQUAL "torch_hip")
    list(APPEND _srcs
      "${ROCM_COMPAT_DIR}/src/hipblaslt_stub.cpp"
      "${ROCM_COMPAT_DIR}/src/hipblas_batched_stub.cpp"
      "${ROCM_COMPAT_DIR}/src/miopen_ops_stub.cpp")
  elseif("${target}" STREQUAL "torch_python")
    list(APPEND _srcs
      "${ROCM_COMPAT_DIR}/src/ocml_host_shim.cpp"
      "${ROCM_COMPAT_DIR}/src/pystub.c")
  endif()
  set(${out_var} "${_srcs}" PARENT_SCOPE)
endfunction()

function(rocm_compat_attach_stubs target)
  if(NOT ROCM_COMPAT_LINK_STUBS)
    message(STATUS "rocm-compat: ROCM_COMPAT_LINK_STUBS=OFF，${target} 不注入链接期桩")
    return()
  endif()
  if(NOT TARGET ${target})
    return()
  endif()
  rocm_compat_stub_sources(${target} _srcs)
  if(NOT _srcs)
    return()
  endif()
  foreach(_f IN LISTS _srcs)
    if(NOT EXISTS "${_f}")
      message(FATAL_ERROR "rocm-compat: 缺少桩源文件 ${_f}")
    endif()
  endforeach()
  target_sources(${target} PRIVATE ${_srcs})
  # pystub.c 需要 Python.h。这里用「源文件级」include 而不是 target 级：
  # target 级会改动该目标所有 TU 的命令行，导致整个 torch_python 全量重编。
  if("${target}" STREQUAL "torch_python" AND Python_INCLUDE_DIRS)
    set_source_files_properties("${ROCM_COMPAT_DIR}/src/pystub.c"
      PROPERTIES INCLUDE_DIRECTORIES "${Python_INCLUDE_DIRS}")
  endif()
  # 这些 TU 不参与 PCH，避免和目标的预编译头互相踩
  set_source_files_properties(${_srcs} PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
  string(REPLACE ";" " " _pretty "${_srcs}")
  message(STATUS "rocm-compat: 链接期桩 → ${target}: ${_pretty}")
endfunction()

# 一次性接全：头路径 + 预包含 umbrella.h + 链接期桩
function(rocm_compat_attach target)
  if(EXISTS "${ROCM_COMPAT_DIR}/include/rocm-compat/umbrella.h")
    set(_umbrella "${ROCM_COMPAT_DIR}/include/rocm-compat/umbrella.h")
    target_include_directories(${target} PRIVATE "${ROCM_COMPAT_DIR}/include")
    # 预包含的写法随前端变体走，不能一律用 /FI：
    #   * HIP 语言永远是 GNU 前端（clang++），只认 -include，/FI 会被当输入文件；
    #   * C/CXX 若用 clang-cl（MSVC 前端）则必须 /FI，GNU 前端同样只能用 -include。
    if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
      set(_cxx_pre "$<$<COMPILE_LANGUAGE:C,CXX>:/FI${_umbrella}>")
    else()
      set(_cxx_pre "$<$<COMPILE_LANGUAGE:C,CXX>:-include;${_umbrella}>")
    endif()
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:HIP>:-include;${_umbrella}>"
      ${_cxx_pre})
    message(STATUS "rocm-compat: 已接入 ${target}")
  else()
    message(WARNING "rocm-compat: 未找到 ${ROCM_COMPAT_DIR}/include/rocm-compat/umbrella.h，跳过头注入")
  endif()
  rocm_compat_attach_stubs(${target})
endfunction()
