# SPDX-License-Identifier: Apache-2.0
# Only link the pack reader, tokenizer and model libraries. No Basalt
# command driver, server, subprocess or benchmark code in the executable.
set(CMAKE_CXX_STANDARD 20)
set(BASALT_MODELS mistral5)
set(BASALT_PYTHON_ENV OFF)
set(BASALT_BIN_DIR "${CMAKE_CURRENT_BINARY_DIR}/tools")
set(BUILD_TESTING OFF)
add_subdirectory("${YSKN_MISTRAL5_CORE}" compute EXCLUDE_FROM_ALL)

add_executable(yskn_nano main.cpp decode.cpp)
target_link_libraries(yskn_nano PRIVATE models CUDA::cudart_static)
target_compile_options(yskn_nano PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(yskn_nano PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

foreach(asset profiles/mistral5-72x512.prof draft-vocab/mistral5-mtp.txt)
  configure_file("${YSKN_MISTRAL5_CORE}/data/${asset}" "${CMAKE_BINARY_DIR}/data/${asset}" COPYONLY)
endforeach()
configure_file("${YSKN_MISTRAL5_CORE}/LICENSE" "${CMAKE_BINARY_DIR}/LICENSE.basalt" COPYONLY)
configure_file("${YSKN_MISTRAL5_CORE}/THIRD_PARTY_LICENSES" "${CMAKE_BINARY_DIR}/NOTICES.basalt" COPYONLY)
add_executable(test_nano_window EXCLUDE_FROM_ALL tests/test_window.cpp)
target_compile_options(test_nano_window PRIVATE -Wall -Wextra -Wpedantic)
add_executable(test_nano_vision EXCLUDE_FROM_ALL tests/test_vision.cpp decode.cpp)
target_include_directories(test_nano_vision PRIVATE "${YSKN_MISTRAL5_CORE}/include" ${CUDAToolkit_INCLUDE_DIRS})
target_compile_options(test_nano_vision PRIVATE -Wall -Wextra -Wpedantic)
add_executable(test_nano_score EXCLUDE_FROM_ALL tests/test_score.cpp decode.cpp)
target_include_directories(test_nano_score PRIVATE "${YSKN_MISTRAL5_CORE}/include" ${CUDAToolkit_INCLUDE_DIRS})
target_compile_options(test_nano_score PRIVATE -Wall -Wextra -Wpedantic)
