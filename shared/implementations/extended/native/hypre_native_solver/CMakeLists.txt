cmake_minimum_required(VERSION 3.21)
project(autopcg_hypre_native_solver LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(AUTOPCG_HYPRE_COMMIT
    "9dc9e18aed6a945a95f966e57daacfb1c269f6ec"
    CACHE STRING "Pinned HYPRE source commit")

find_package(HYPRE CONFIG REQUIRED)

# HYPRE_config.h defines HYPRE_SEQUENTIAL when the pinned library was built
# without MPI.  Follow whatever the library actually is instead of demanding MPI.
get_target_property(_autopcg_hypre_includes HYPRE::HYPRE INTERFACE_INCLUDE_DIRECTORIES)
find_file(AUTOPCG_HYPRE_CONFIG_HEADER HYPRE_config.h HINTS ${_autopcg_hypre_includes})
if(NOT AUTOPCG_HYPRE_CONFIG_HEADER)
  message(FATAL_ERROR "cannot locate HYPRE_config.h for the pinned HYPRE")
endif()
file(STRINGS "${AUTOPCG_HYPRE_CONFIG_HEADER}" _autopcg_hypre_sequential
     REGEX "^#define +HYPRE_SEQUENTIAL")

set(AUTOPCG_EXTRA_LINK_LIBRARIES "")
if(_autopcg_hypre_sequential)
  message(STATUS "pinned HYPRE is sequential: building without MPI and OpenMP")
else()
  find_package(MPI REQUIRED COMPONENTS C CXX)
  list(APPEND AUTOPCG_EXTRA_LINK_LIBRARIES MPI::MPI_CXX)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  list(APPEND AUTOPCG_EXTRA_LINK_LIBRARIES OpenMP::OpenMP_CXX)
endif()

add_executable(autopcg-hypre-native-solver main.cpp)
target_link_libraries(
  autopcg-hypre-native-solver
  PRIVATE HYPRE::HYPRE ${AUTOPCG_EXTRA_LINK_LIBRARIES}
)
target_compile_definitions(
  autopcg-hypre-native-solver
  PRIVATE AUTOPCG_HYPRE_COMMIT="${AUTOPCG_HYPRE_COMMIT}"
)
target_compile_options(
  autopcg-hypre-native-solver PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wpedantic>
)

install(TARGETS autopcg-hypre-native-solver RUNTIME DESTINATION bin)
