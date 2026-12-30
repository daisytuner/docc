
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

option(DOCC_BUILD_TARGET_QANT "Build Q.ANT backend" OFF)
if(DOCC_BUILD_TARGET_QANT)
    add_subdirectory(qant)
endif()

option(DOCC_BUILD_TARGET_AXELERA "Build Axelera backend" ON)
if(DOCC_BUILD_TARGET_AXELERA)
    add_subdirectory(axelera)
endif()
