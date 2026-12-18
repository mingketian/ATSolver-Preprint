cmake_minimum_required(VERSION 3.21)
project(autopcg_superlu_mt_session LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(SUPERLU_MT_ROOT "" CACHE PATH "Pinned SuperLU_MT installation prefix")
set(AUTOPCG_SESSION_SOURCE_SHA256 "unknown" CACHE STRING "Session source hash")
set(AUTOPCG_SESSION_RECIPE_SHA256 "unknown" CACHE STRING "Session build recipe hash")
if(NOT SUPERLU_MT_ROOT)
  message(FATAL_ERROR "SUPERLU_MT_ROOT is required")
endif()

find_package(OpenMP REQUIRED COMPONENTS C)
find_path(
  SUPERLU_MT_INCLUDE_DIR
  NAMES slu_mt_ddefs.h
  PATHS "${SUPERLU_MT_ROOT}/include/superlu_mt"
  NO_DEFAULT_PATH
  REQUIRED
)
find_file(
  SUPERLU_MT_LIBRARY
  NAMES libsuperlu_mt_OPENMP.a
  PATHS "${SUPERLU_MT_ROOT}/lib" "${SUPERLU_MT_ROOT}/lib64"
  NO_DEFAULT_PATH
  REQUIRED
)
find_file(
  SUPERLU_MT_CBLAS_LIBRARY
  NAMES libautopcg_superlu_mt_cblas.a
  PATHS "${SUPERLU_MT_ROOT}/lib" "${SUPERLU_MT_ROOT}/lib64"
  NO_DEFAULT_PATH
  REQUIRED
)

add_executable(autopcg-superlu-mt-session main.c)
target_include_directories(
  autopcg-superlu-mt-session PRIVATE "${SUPERLU_MT_INCLUDE_DIR}"
)
target_compile_definitions(
  autopcg-superlu-mt-session PRIVATE
  __OPENMP
  Add_
  AUTOPCG_SESSION_SOURCE_SHA256="${AUTOPCG_SESSION_SOURCE_SHA256}"
  AUTOPCG_SESSION_RECIPE_SHA256="${AUTOPCG_SESSION_RECIPE_SHA256}"
)
target_compile_options(
  autopcg-superlu-mt-session PRIVATE
  $<$<C_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow>
)
target_link_libraries(
  autopcg-superlu-mt-session PRIVATE
  "${SUPERLU_MT_LIBRARY}"
  "${SUPERLU_MT_CBLAS_LIBRARY}"
  OpenMP::OpenMP_C
  m
)

install(TARGETS autopcg-superlu-mt-session RUNTIME DESTINATION bin)
