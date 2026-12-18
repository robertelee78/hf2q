cmake_minimum_required(VERSION 3.18)
project(adr066_iq_peer LANGUAGES C CXX)

# The verifier supplies a fresh, digest-checked extraction and the CPU flags.
add_subdirectory("${PEER_SOURCE}" peer EXCLUDE_FROM_ALL)
add_executable(iq-peer-load load.cpp)
target_compile_features(iq-peer-load PRIVATE cxx_std_17)
target_link_libraries(iq-peer-load PRIVATE mtmd llama ggml vendor::nlohmann)

find_package(Threads REQUIRED)
add_executable(iq-peer-values values.cpp)
target_compile_features(iq-peer-values PRIVATE cxx_std_17)
target_link_libraries(iq-peer-values PRIVATE ggml Threads::Threads vendor::nlohmann)
