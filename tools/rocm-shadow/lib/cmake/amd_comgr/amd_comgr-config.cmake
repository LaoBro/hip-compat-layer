# Layer shim: ROCm 5.7 Windows ships amd_comgr.lib/.dll but no CMake package.
# torch 2.15 only find_package()s it (never links it), so a target + version is enough.
set(amd_comgr_VERSION "2.7.0")
set(amd_comgr_VERSION_MAJOR 2)
set(amd_comgr_VERSION_MINOR 7)
set(amd_comgr_VERSION_PATCH 0)
set(amd_comgr_INCLUDE_DIR "C:/Program Files/AMD/ROCm/5.7/include")

if(NOT TARGET amd_comgr::amd_comgr)
  add_library(amd_comgr::amd_comgr INTERFACE IMPORTED)
  set_target_properties(amd_comgr::amd_comgr PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${amd_comgr_INCLUDE_DIR}")
endif()

set(amd_comgr_FOUND TRUE)
