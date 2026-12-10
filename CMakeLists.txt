cmake_minimum_required(VERSION 3.18)

project(cuda_semiconductor_thermal_simulator
    VERSION 1.0.0
    DESCRIPTION "2D Semiconductor Heat Diffusion Simulator in C++ and CUDA"
    LANGUAGES CXX CUDA
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

# NVIDIA GeForce GTX 1650 (Turing TU117M) uses Compute Capability 7.5 (sm_75).
# Set as a CACHE variable so users on other GPUs can override with -DCMAKE_CUDA_ARCHITECTURES=...
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "Target CUDA GPU architecture(s)")
endif()

# Default to Release optimization when not explicitly specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenMP COMPONENTS CXX)

add_library(thermal_core STATIC
    src/simulation_config.cpp
    src/heat_solver_cpu.cpp
    src/heat_solver_cuda.cu
    src/heat_solver_cuda_shared.cu
    src/benchmark.cpp
)
target_include_directories(thermal_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(thermal_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP CXX found: enabling multi-threaded cpu-omp solver")
    target_compile_definitions(thermal_core PUBLIC THERMAL_HAS_OPENMP=1)
    target_compile_options(thermal_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${OpenMP_CXX_FLAGS}>
    )
    target_link_libraries(thermal_core PUBLIC ${OpenMP_CXX_LIBRARIES})
else()
    message(WARNING "OpenMP CXX not found: cpu-omp solver will fall back to single-threaded execution")
endif()

add_executable(thermal_sim src/main.cpp)
target_link_libraries(thermal_sim PRIVATE thermal_core)
target_compile_options(thermal_sim PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
)

add_executable(test_cpu tests/test_cpu.cpp)
target_link_libraries(test_cpu PRIVATE thermal_core)
target_compile_options(test_cpu PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
)

add_executable(test_cuda tests/test_cuda.cu)
target_link_libraries(test_cuda PRIVATE thermal_core)
target_compile_options(test_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
)

enable_testing()
add_test(NAME cpu_unit_tests COMMAND test_cpu)
add_test(NAME cuda_unit_tests COMMAND test_cuda)

set(PROJECT_VENV_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
if(EXISTS "${PROJECT_VENV_PYTHON}")
    add_test(
        NAME python_integration_tests
        COMMAND "${PROJECT_VENV_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_numerical_correctness.py"
    )
else()
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(
            NAME python_integration_tests
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_numerical_correctness.py"
        )
    endif()
endif()
