# ea_capture (KWS Stage 4b, issue #3): the ALSA and paced-WAV source adapters
# plus the record-stream consumer, on the edge-audio core from the pinned
# submodule at the repository root. Built for the board by
# scripts/build_capture.sh (arm64 Debian bookworm container).
cmake_minimum_required(VERSION 3.21)
project(rk3576_capture C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(EA_SUBMODULE_COMMIT "unknown" CACHE STRING "edge-audio submodule commit (recorded in the run record)")

# only the edgeaudio library target is built from the submodule
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../edge-audio ${CMAKE_BINARY_DIR}/edge-audio EXCLUDE_FROM_ALL)
find_package(ALSA REQUIRED)
find_package(Threads REQUIRED)

add_executable(ea_capture ea_capture.c)
target_compile_options(ea_capture PRIVATE -Wall -Wextra -Werror -O2)
target_compile_definitions(ea_capture PRIVATE EA_SUBMODULE_COMMIT="${EA_SUBMODULE_COMMIT}")
target_link_libraries(ea_capture PRIVATE edgeaudio ALSA::ALSA Threads::Threads)
