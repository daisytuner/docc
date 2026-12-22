option(DOCC_BUILD_TARGET_CUDA "Build CUDA backend" ON)
if(DOCC_BUILD_TARGET_CUDA)
    add_subdirectory(cuda)
endif()

option(DOCC_BUILD_TARGET_ROCM "Build ROCm backend" ON)
if(DOCC_BUILD_TARGET_ROCM)
    add_subdirectory(rocm)
endif()

option(DOCC_BUILD_TARGET_ET "Build ETSOC backend" OFF)
if(DOCC_BUILD_TARGET_ET)
    add_subdirectory(et)
endif()

option(DOCC_BUILD_TARGET_OMP "Build OMP backend" ON)
if(DOCC_BUILD_TARGET_OMP)
    add_subdirectory(omp)
endif()

option(DOCC_BUILD_TARGET_TENSTORRENT "Build Tenstorrent backend" ON)
if(DOCC_BUILD_TARGET_TENSTORRENT)
    add_subdirectory(tenstorrent)
endif()
