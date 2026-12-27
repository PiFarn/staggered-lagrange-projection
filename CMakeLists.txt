cmake_minimum_required(VERSION 3.15)
project(slp_solver LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/O2)
else()
    add_compile_options(-O3 -march=native -fno-math-errno -fno-trapping-math -fassociative-math -Wall -Wextra)
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP)

pybind11_add_module(_slp_core
    cpp/bindings.cpp
    cpp/slp_kernel.cpp
    cpp/slp_cr_kernel.cpp
    cpp/slp_kernel_3d.cpp
    cpp/slp_cr_3d_kernel.cpp
)

target_include_directories(_slp_core PRIVATE cpp)
set_property(TARGET _slp_core PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)

if(OpenMP_CXX_FOUND)
    target_link_libraries(_slp_core PRIVATE OpenMP::OpenMP_CXX)
endif()

install(TARGETS _slp_core DESTINATION slp_solver)
