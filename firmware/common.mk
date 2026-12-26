# Shared build + system-simulation rules for the PicoRV32 firmware.
# A firmware directory sets FW (output name) and SRCS, then includes this:
#   make        -> $(FW).bin  (load into the program BRAM; see driver/pynq_matmul.py)
#   make sim    -> sim/tb_system.v: the firmware on picorv32_axi driving the
#                  (SIM_D=16: the D = 16 unit)
#                  real sa_unit (CSR + PCPI) against a DDR model
#                  (SIM_DEFINES: GEMM_TEST for the GEMM firmware)
# clang/lld, rv32imc (matches the overlay's PicoRV32 configuration).

FW_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT    := $(abspath $(FW_ROOT)/..)

CC      := clang
OBJCOPY := llvm-objcopy
CFLAGS  := --target=riscv32-unknown-elf -march=rv32imc -mabi=ilp32 \
           -O2 -ffreestanding -fno-builtin -nostdlib -Wall -Wextra \
           -I$(FW_ROOT)/include
LDFLAGS := -fuse-ld=lld -T $(FW_ROOT)/common/link.ld -Wl,--gc-sections

VIVADO_SETTINGS ?= /home/jon/Projects/Vivado2024/Vivado/2024.1/settings64.sh
PYTHON          ?= python3

SA  := $(ROOT)/rtl/sysarray
RTL := $(ROOT)/rtl/picorv32/picorv32.v $(wildcard $(SA)/*.v)
SIM_DEFINES ?=
# array size of the simulated unit (8 or 16), its DMA data width (64 or 128),
# the GEMV unit (K2b; 1 needs SIM_D=16 SIM_DMA_W=128)
SIM_D       ?= 8
SIM_DMA_W   ?= 64
SIM_GEMV    ?= 0
# PICO_NATIVE=1: the core on its native interface behind rtl/pico/pico_native.v (ITCM plan T0b)
PICO_NATIVE ?= 0
# SIM_LMEM=<bytes>: with PICO_NATIVE, the local memory (UltraRAM, XPM; ITCM plan T1), SIM_LMEM_LAT its read latency
SIM_LMEM ?= 0
SIM_LMEM_LAT ?= 1
ifeq ($(PICO_NATIVE),1)
RTL += $(ROOT)/rtl/pico/pico_native.v $(ROOT)/rtl/pico/pico_lmem.v
override SIM_DEFINES += PICO_NATIVE SIM_LMEM=$(SIM_LMEM) SIM_LMEM_LAT=$(SIM_LMEM_LAT)
endif
SIM := build/sim$(SIM_D)$(if $(filter 128,$(SIM_DMA_W)),_w128)$(if $(filter 1,$(SIM_GEMV)),_gemv)$(if $(filter 1,$(PICO_NATIVE)),_pn$(if $(filter-out 0,$(SIM_LMEM)),_lm$(SIM_LMEM)_$(SIM_LMEM_LAT)))

all: $(FW).bin

$(FW).elf: $(FW_ROOT)/common/start.S $(SRCS) $(wildcard $(FW_ROOT)/include/*.h) $(FW_ROOT)/common/link.ld
	$(CC) $(CFLAGS) $(LDFLAGS) $(FW_ROOT)/common/start.S $(SRCS) -o $@

$(FW).bin: $(FW).elf
	$(OBJCOPY) -O binary $< $@

$(SIM)/fw.hex: $(FW).bin
	mkdir -p $(SIM)
	$(PYTHON) -c "import struct; d=open('$<','rb').read(); d+=b'\0'*(-len(d)%4); \
	open('$@','w').write('\n'.join('%08x'%w for w in struct.unpack('<%dI'%(len(d)//4),d))+'\n')"

$(SIM)/n_cases.vh: $(ROOT)/rtl/sysarray/sim/gen_vectors.py
	mkdir -p $(SIM)
	$(PYTHON) $< --out $(SIM)

# SIM_PREP: optional command run before compiling (e.g. generating test data)
sim: $(SIM)/fw.hex $(SIM)/n_cases.vh
	$(SIM_PREP)
	cd $(SIM) && bash -c 'source $(VIVADO_SETTINGS) >/dev/null && \
	  xvlog -i . -i $(SA) $(addprefix -d ,$(SIM_DEFINES)) -d SIM_D=$(strip $(SIM_D)) -d SIM_DMA_W=$(strip $(SIM_DMA_W)) -d SIM_GEMV=$(strip $(SIM_GEMV)) $(RTL) $(FW_ROOT)/sim/tb_system.v >xvlog.out 2>&1 || { grep ERROR xvlog.out; exit 1; }; \
	  xelab -debug off -L xpm tb_system -s tb >xelab.out 2>&1 || { cat xelab.out; exit 1; }; \
	  xsim tb -R' | grep -E "^(TB|ERROR|FATAL)"

clean:
	rm -rf build $(FW).elf $(FW).bin

.PHONY: all sim clean
