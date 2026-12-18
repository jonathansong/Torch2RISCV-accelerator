# Cross-compile llama.cpp for the KV260 (Ubuntu 22.04, Cortex-A53) with the
# host's clang and lld against a sysroot copied from the board itself (its glibc
# 2.35 and libstdc++ 11: the programs need no newer symbol versions than the
# board has). The sysroot (default build/kv260-sysroot), from the board:
#   /usr/include, /usr/lib/gcc/aarch64-linux-gnu/11, the crt / libc / libm /
#   libpthread / libdl / librt / libstdc++ / libgcc_s files of
#   /usr/lib/aarch64-linux-gnu (symlinks resolved), and lib -> usr/lib.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
if(NOT KV260_SYSROOT)
  get_filename_component(KV260_SYSROOT "${CMAKE_CURRENT_LIST_DIR}/../../build/kv260-sysroot" ABSOLUTE)
endif()
set(CMAKE_SYSROOT "${KV260_SYSROOT}")
set(CMAKE_C_COMPILER clang-18)
set(CMAKE_CXX_COMPILER clang++-18)
set(CMAKE_C_COMPILER_TARGET aarch64-linux-gnu)
set(CMAKE_CXX_COMPILER_TARGET aarch64-linux-gnu)
set(CMAKE_C_FLAGS_INIT "-mcpu=cortex-a53")
set(CMAKE_CXX_FLAGS_INIT "-mcpu=cortex-a53")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-fuse-ld=lld")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-fuse-ld=lld")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
