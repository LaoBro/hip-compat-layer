# Layer shim: hipBLASLt does not exist in ROCm 5.7 Windows.
# torch 2.15 hard-requires the package and links roc::hipblaslt unconditionally,
# but the code paths using it are guarded by version checks (>= 6.x). An empty
# INTERFACE target satisfies link-line construction.
set(hipblaslt_VERSION "0.0.0")
set(hipblaslt_INCLUDE_DIR "C:/Program Files/AMD/ROCm/5.7/include")

if(NOT TARGET roc::hipblaslt)
  add_library(roc::hipblaslt INTERFACE IMPORTED)
  set_target_properties(roc::hipblaslt PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${hipblaslt_INCLUDE_DIR}")
endif()

set(hipblaslt_FOUND TRUE)
