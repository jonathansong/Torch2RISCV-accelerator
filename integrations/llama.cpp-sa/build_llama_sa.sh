#!/usr/bin/env bash
# Build llama.cpp with the sa engine (LLAMA_SA_ENGINE=ON) from the clone
# integrations/llama.cpp at BASE_COMMIT with llama.cpp-sa.patch applied.
#   build_llama_sa.sh host       -> build/llama.cpp-sa-host     (x86-64; the simulator)
#   build_llama_sa.sh remote     -> build/llama.cpp-sa-remote   (x86-64, linked with libsa_llm_remote: no IREE;
#                                                                 --sa-endpoint tcp://HOST:PORT of a sa-llm-server)
#   build_llama_sa.sh aarch64    -> build/llama.cpp-sa-aarch64  (the KV260; needs build/kv260-sysroot,
#                                                                 see kv260-toolchain.cmake)
#   build_llama_sa.sh apply      applies the patch to a clean clone on branch sa-engine
# libsa_llm.so comes from the IREE runtime builds (compiler/scripts/build_sa_runtime.sh, target sa_llm_shared).
# The web UI: the prebuilt assets of the nearest published release (HF_UI_VERSION, default b13435:
# the base's own build number has none).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
SRC=$ROOT/integrations/llama.cpp
what=${1:-host}

if [ "$what" = apply ]; then
  cd "$SRC"
  git checkout -q "$(cat "$HERE/BASE_COMMIT")"
  git checkout -q -b sa-engine
  git apply "$HERE/llama.cpp-sa.patch"
  echo "applied on branch sa-engine"
  exit 0
fi

case "$what" in
  host)    LIB=$ROOT/build/iree-v3.14.0/build-sa-host/runtime/plugins/hal/drivers/sa/libsa_llm.so
           EXTRA=() ;;
  remote)  LIB=$ROOT/build/iree-v3.14.0/build-sa-host/runtime/plugins/hal/drivers/sa/libsa_llm_remote.so
           EXTRA=() ;;
  aarch64) LIB=$ROOT/build/iree-v3.14.0/build-sa-aarch64/runtime/plugins/hal/drivers/sa/libsa_llm.so
           EXTRA=(-DCMAKE_TOOLCHAIN_FILE="$HERE/kv260-toolchain.cmake" -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF
                  -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld '-DCMAKE_BUILD_RPATH=$ORIGIN') ;;
  *) echo "usage: $0 host|remote|aarch64|apply" >&2; exit 2 ;;
esac
B=$ROOT/build/llama.cpp-sa-$what
HF_UI_VERSION=${HF_UI_VERSION:-b13435} cmake -S "$SRC" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_SA_ENGINE=ON -DLLAMA_SA_INCLUDE_DIR="$ROOT/compiler/runtime/llm" -DLLAMA_SA_LIBRARY="$LIB" \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_OPENSSL=OFF \
  -DBUILD_SHARED_LIBS=OFF "${EXTRA[@]}"
cmake --build "$B" -j "${JOBS:-8}" --target llama-server llama-cli
echo "$B/bin/llama-server"
