#!/usr/bin/env bash
# One-click KV260 bitstream build (docs/kv260_upgrade_plan.md K1a / K1b / K1c / K2a). Options are
# passed to build_bitstream.tcl: [-jobs N] [-sa_d 8|16] [-sa_mhz MHZ] [-dma_w 64|128] [-vefp_nb N] [-gemv 0|1|2] [-gemv_mr 1|2] [-nports 1|2|4] [-m1_hp 2|3] [-m3_port hpc0|hp0] [-pico_port hp0|hpc0|hpc1] [-hp_mhz MHZ] [-pico_native 0|1] [-pico_lmem KIB] [-hi_ddr 0|1] [-argmax 0|1] [-tag NAME] [-proj_dir DIR] [-bd_only]
set -euo pipefail

kv_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Override with VIVADO_SETTINGS=/path/to/Vivado/2024.1/settings64.sh
VIVADO_SETTINGS="${VIVADO_SETTINGS:-/home/jon/Projects/Vivado2024/Vivado/2024.1/settings64.sh}"
if ! command -v vivado >/dev/null 2>&1 && [ -f "$VIVADO_SETTINGS" ]; then
    # shellcheck disable=SC1090
    source "$VIVADO_SETTINGS"
fi
if ! command -v vivado >/dev/null 2>&1; then
    echo "ERROR: vivado not found. Set VIVADO_SETTINGS or source settings64.sh first." >&2
    exit 1
fi

mkdir -p "$kv_root/build"
cd "$kv_root/build"
# the configuration's name for the log (build_bitstream.tcl names its outputs the same way)
sa_d=8; sa_mhz=50; dma_w=64; vefp_nb=8; gemv=0; gemv_mr=1; nports=1; m1_hp=3; m3_port=hpc0; pico_port=; hp_mhz=0; pico_native=0; pico_lmem=0; hi_ddr=0; argmax=0; tag=
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    case ${args[i]} in
        -sa_d)   sa_d=${args[i+1]:-8} ;;
        -sa_mhz) sa_mhz=${args[i+1]:-50} ;;
        -dma_w)  dma_w=${args[i+1]:-64} ;;
        -vefp_nb) vefp_nb=${args[i+1]:-8} ;;
        -gemv)   gemv=${args[i+1]:-0} ;;
        -gemv_mr) gemv_mr=${args[i+1]:-1} ;;
        -nports) nports=${args[i+1]:-1} ;;
        -m1_hp)  m1_hp=${args[i+1]:-3} ;;
        -m3_port) m3_port=${args[i+1]:-hpc0} ;;
        -pico_port) pico_port=${args[i+1]:-} ;;
        -hp_mhz) hp_mhz=${args[i+1]:-0} ;;
        -pico_native) pico_native=${args[i+1]:-0} ;;
        -pico_lmem) pico_lmem=${args[i+1]:-0} ;;
        -hi_ddr) hi_ddr=${args[i+1]:-0} ;;
        -argmax) argmax=${args[i+1]:-0} ;;
        -tag)    tag=${args[i+1]:-} ;;
    esac
done
cfg=d${sa_d}_${sa_mhz}mhz$([ "$dma_w" = 128 ] && echo _w128 || true)$([ "$vefp_nb" != 0 ] && echo _p6 || true)$([ "$gemv" = 1 ] && echo _gemv || true)$([ "$gemv" = 2 ] && echo _gemv2 || true)$([ "$gemv_mr" = 2 ] && echo _mr2 || true)$([ "$nports" != 1 ] && echo _np$nports || true)$([ "$nports" != 1 ] && [ "$m1_hp" = 2 ] && echo _hp2 || true)$([ "$nports" = 4 ] && [ "$m3_port" = hp0 ] && echo _m3hp0 || true)$([ "$pico_port" = hpc1 ] && echo _rvhpc1 || true)$([ "$hp_mhz" != 0 ] && echo _hp$hp_mhz || true)$([ "$pico_native" = 1 ] && echo _pn || true)$([ "$pico_lmem" != 0 ] && echo _lm$pico_lmem || true)$([ "$hi_ddr" = 1 ] && echo _hi || true)$([ "$argmax" = 1 ] && echo _am || true)${tag:+_$tag}
cmd=(vivado -mode batch -notrace -log "vivado_$cfg.log" -journal "vivado_$cfg.jou"
     -source "$kv_root/scripts/build_bitstream.tcl" -tclargs "$@")

# Vivado runs in its own systemd scope with a hard cap (MemoryMax): beyond it
# only this scope is killed, never the terminal (systemd-oomd killed the whole
# terminal when Vivado ran in its cgroup). No MemoryHigh: its throttling
# itself raised the session's memory pressure (88%) until oomd killed the
# build. The build runs in one Vivado process (build_bitstream.tcl) to keep
# memory down. KV260_BUILD_MEM overrides the cap, KV260_BUILD_NO_SCOPE=1 runs
# Vivado directly.
MEM=${KV260_BUILD_MEM:-12G}
if [ -z "${KV260_BUILD_NO_SCOPE:-}" ] && command -v systemd-run >/dev/null 2>&1; then
    echo "vivado in a systemd scope: MemoryMax=$MEM (log: $kv_root/build/vivado_$cfg.log)"
    exec systemd-run --user --scope -q -p MemoryMax="$MEM" "${cmd[@]}"
fi
exec "${cmd[@]}"
