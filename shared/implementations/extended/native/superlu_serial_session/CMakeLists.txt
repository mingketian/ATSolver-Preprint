cmake_minimum_required(VERSION 3.21)
project(autopcg_superlu_serial_session LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(SUPERLU_SERIAL_ROOT "" CACHE PATH "Pinned SuperLU installation prefix")
set(AUTOPCG_SESSION_SOURCE_SHA256 "unknown" CACHE STRING "Session source hash")
set(AUTOPCG_SESSION_RECIPE_SHA256 "unknown" CACHE STRING "Session build recipe hash")
if(NOT SUPERLU_SERIAL_ROOT)
  message(FATAL_ERROR "SUPERLU_SERIAL_ROOT is required")
endif()

find_path(
  SUPERLU_SERIAL_INCLUDE_DIR
  NAMES slu_ddefs.h
  PATHS "${SUPERLU_SERIAL_ROOT}/include" "${SUPERLU_SERIAL_ROOT}/include/superlu"
  NO_DEFAULT_PATH
  REQUIRED
)
find_file(
  SUPERLU_SERIAL_LIBRARY
  NAMES libsuperlu.a
  PATHS "${SUPERLU_SERIAL_ROOT}/lib" "${SUPERLU_SERIAL_ROOT}/lib64"
  NO_DEFAULT_PATH
  REQUIRED
)
find_file(
  SUPERLU_SERIAL_CBLAS_LIBRARY
  NAMES libblas.a
  PATHS "${SUPERLU_SERIAL_ROOT}/lib" "${SUPERLU_SERIAL_ROOT}/lib64"
  NO_DEFAULT_PATH
  REQUIRED
)

add_executable(autopcg-superlu-serial-session main.c)
target_include_directories(
  autopcg-superlu-serial-session PRIVATE "${SUPERLU_SERIAL_INCLUDE_DIR}"
)
target_compile_definitions(
  autopcg-superlu-serial-session PRIVATE
  AUTOPCG_SESSION_SOURCE_SHA256="${AUTOPCG_SESSION_SOURCE_SHA256}"
  AUTOPCG_SESSION_RECIPE_SHA256="${AUTOPCG_SESSION_RECIPE_SHA256}"
)
target_compile_options(
  autopcg-superlu-serial-session PRIVATE
  $<$<C_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow>
)
target_link_libraries(
  autopcg-superlu-serial-session PRIVATE
  "${SUPERLU_SERIAL_LIBRARY}"
  "${SUPERLU_SERIAL_CBLAS_LIBRARY}"
  m
)

install(TARGETS autopcg-superlu-serial-session RUNTIME DESTINATION bin)
