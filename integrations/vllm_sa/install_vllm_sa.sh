#!/usr/bin/env bash
# vLLM (the clone integrations/vllm at BASE_COMMIT) and the vllm-sa plugin in a venv
# of their own, build/vllm-venv: CPU torch, vLLM's common requirements, vLLM itself
# as pure Python (VLLM_TARGET_DEVICE=empty: no kernels, no CUDA, no compiler).
#   install_vllm_sa.sh [venv]        PYTHON (3.11-3.14, default /usr/bin/python3.12)
# Where the system python has no ensurepip, PIP names another python's pip (PIP="python3 -m pip").
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
V=${1:-$ROOT/build/vllm-venv}
SRC=$ROOT/integrations/vllm
[ "$(git -C "$SRC" rev-parse HEAD)" = "$(cat "$HERE/BASE_COMMIT")" ] || { echo "$SRC is not at BASE_COMMIT" >&2; exit 1; }
if [ ! -x "$V/bin/pip" ]; then
  "${PYTHON:-/usr/bin/python3.12}" -m venv --without-pip "$V"
  ${PIP:-python3 -m pip} --python "$V/bin/python" install -q pip
fi
pip() { "$V/bin/python" -m pip --disable-pip-version-check install -q "$@"; }
pip "torch==2.14.0+cpu" torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip -r "$SRC/requirements/common.txt"
pip "setuptools-scm>=8" "setuptools-rust>=1.9" wheel "packaging>=24.2" jinja2 "cmake>=3.26.1" pytest
(cd "$SRC" && VLLM_TARGET_DEVICE=empty pip --no-build-isolation --no-deps -e .)
pip --no-build-isolation --no-deps -e "$HERE"
"$V/bin/python" -c 'import vllm, torch; print("vllm", vllm.__version__, "torch", torch.__version__)'
