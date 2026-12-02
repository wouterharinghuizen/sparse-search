cmake_minimum_required(VERSION 3.16)
project(sparse_search VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Header-only library
add_library(sparse INTERFACE)
target_include_directories(sparse INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(sparse INTERFACE cxx_std_20)

if(MSVC)
  set(WARNINGS /W4 /permissive-)
else()
  set(WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion)
endif()

add_executable(sparse-search src/main.cpp)
target_link_libraries(sparse-search PRIVATE sparse)
target_compile_options(sparse-search PRIVATE ${WARNINGS})

option(SPARSE_BUILD_TESTS "Build the tests" ON)
if(SPARSE_BUILD_TESTS)
  enable_testing()
  add_executable(sparse-tests tests/test_main.cpp)
  target_link_libraries(sparse-tests PRIVATE sparse)
  target_compile_options(sparse-tests PRIVATE ${WARNINGS})
  add_test(NAME sparse-tests COMMAND sparse-tests)
endif()

install(TARGETS sparse-search RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
