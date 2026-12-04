# Layer shim: MIOpen is not part of the ROCm Windows HIP SDK (5.7).
# torch 2.15 hard-requires the package and links the bare `MIOpen` target, but
# with USE_MIOPEN=OFF no MIOpen symbol is referenced. Provide an INTERFACE target
# so configuration and linking succeed without convolutional acceleration.
set(miopen_VERSION "2.20.0")
set(miopen_INCLUDE_DIR "C:/Program Files/AMD/ROCm/5.7/include")
set(miopen_INCLUDE_DIRS "${miopen_INCLUDE_DIR}")

if(NOT TARGET MIOpen)
  add_library(MIOpen INTERFACE IMPORTED)
  set_target_properties(MIOpen PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${miopen_INCLUDE_DIR}")
endif()

set(miopen_FOUND TRUE)
