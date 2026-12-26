# Core microbenchmark (ITCM plan T0b): fetch / load / store / PCPI from BRAM and DDR.
#   make sim [PICO_NATIVE=1]   (MEMBENCH_TEST in sim/tb_system.v)
FW   := membench_fw
SRCS := membench_fw.c bench.S
SIM_DEFINES := MEMBENCH_TEST
include ../common.mk
