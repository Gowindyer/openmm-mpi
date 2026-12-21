if(NOT OPENMM_BUILD_SHARED_LIB)
    message(FATAL_ERROR "The experimental MPI CPU platform requires the OpenMM shared library")
endif()

add_library(OpenMMMpiCpu SHARED src/MpiCpuPlatform.cpp src/MpiCpuData.cpp src/MpiCpuKernels.cpp)
target_link_libraries(OpenMMMpiCpu PRIVATE OpenMM MPI::MPI_CXX)
set_target_properties(OpenMMMpiCpu PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
install(TARGETS OpenMMMpiCpu LIBRARY DESTINATION lib/plugins RUNTIME DESTINATION lib/plugins)

if(BUILD_TESTING AND OPENMM_BUILD_CPU_LIB)
    add_executable(TestMpiCpu tests/TestMpiCpu.cpp)
    target_include_directories(TestMpiCpu PRIVATE src)
    target_link_libraries(TestMpiCpu PRIVATE OpenMM OpenMMMpiCpu MPI::MPI_CXX)
    add_dependencies(TestMpiCpu OpenMMCPU)
    foreach(ranks 1 2 4)
        add_test(NAME TestMpiCpu_${ranks}
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:TestMpiCpu> ${MPIEXEC_POSTFLAGS}
                    $<TARGET_FILE:OpenMMCPU> $<TARGET_FILE:OpenMMMpiCpu>)
        set_tests_properties(TestMpiCpu_${ranks} PROPERTIES PROCESSORS ${ranks} TIMEOUT 45)
    endforeach()
endif()
