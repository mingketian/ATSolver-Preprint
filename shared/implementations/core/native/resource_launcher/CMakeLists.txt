cmake_minimum_required(VERSION 3.18)
project(autopcg_native_resource_launcher LANGUAGES C)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "the formal resource launcher is Linux-only")
endif()

add_executable(autopcg-native-resource-launcher main.c)
target_compile_features(autopcg-native-resource-launcher PRIVATE c_std_11)
target_compile_options(
  autopcg-native-resource-launcher
  PRIVATE -Wall -Wextra -Wpedantic -Werror
)

install(TARGETS autopcg-native-resource-launcher RUNTIME DESTINATION bin)
