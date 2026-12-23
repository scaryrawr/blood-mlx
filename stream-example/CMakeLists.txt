cmake_minimum_required(VERSION 3.25)
project(blood_ops LANGUAGES CXX)
find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${Python_EXECUTABLE}" -c "from importlib.metadata import distribution; print(distribution('mlx').locate_file('mlx'))"
  OUTPUT_VARIABLE MLX_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind 3.1.0 EXACT CONFIG REQUIRED)
find_package(MLX 0.32.5 EXACT CONFIG REQUIRED PATHS "${MLX_ROOT}" NO_DEFAULT_PATH)
find_program(BLOOD blood REQUIRED)
set(stage "${CMAKE_CURRENT_BINARY_DIR}/kernels")
file(MAKE_DIRECTORY "${stage}")
foreach(name package.blood kernels.blood workspace.blood)
  configure_file("${name}" "${stage}/${name}" COPYONLY)
endforeach()
add_custom_command(OUTPUT "${stage}/dispatch.a" "${stage}/dispatch.h"
  COMMAND "${BLOOD}" build dispatch --emit staticlib --emit-header dispatch.h -o dispatch.a
  DEPENDS kernels.blood package.blood workspace.blood WORKING_DIRECTORY "${stage}" VERBATIM)
nanobind_add_module(blood_ops NB_STATIC LTO NOMINSIZE NB_DOMAIN mlx primitive.cpp "${stage}/dispatch.h")
target_compile_features(blood_ops PRIVATE cxx_std_20)
target_include_directories(blood_ops PRIVATE "${stage}")
target_link_libraries(blood_ops PRIVATE mlx "${stage}/dispatch.a" "-framework Metal" "-framework Foundation")
set_target_properties(blood_ops PROPERTIES BUILD_RPATH "${MLX_ROOT}/lib")
