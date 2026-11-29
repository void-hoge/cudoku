cmake_minimum_required(VERSION 3.24)

project(cudoku LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

include(CTest)

add_library(cudoku_solver STATIC src/solver.cu)
target_include_directories(cudoku_solver PUBLIC src)

add_executable(cudoku src/main.cpp)
target_link_libraries(cudoku PRIVATE cudoku_solver)

if(BUILD_TESTING)
  add_executable(cuda_smoke_test tests/cuda_smoke_test.cu)
  add_test(NAME cuda_smoke_test COMMAND cuda_smoke_test)

  add_executable(solver_test tests/solver_test.cpp)
  target_link_libraries(solver_test PRIVATE cudoku_solver)
  add_test(NAME solver_test COMMAND solver_test)

  set(CUDOKU_CORPUS "" CACHE FILEPATH "Optional 17-clue corpus for the CUDA integration test")
  if(CUDOKU_CORPUS)
    add_test(NAME corpus_test COMMAND cudoku --require-solved --no-output "${CUDOKU_CORPUS}")
    add_test(NAME corpus_benchmark_test
             COMMAND cudoku --benchmark-seconds 0.05 --require-solved --no-output "${CUDOKU_CORPUS}")
  endif()
endif()
