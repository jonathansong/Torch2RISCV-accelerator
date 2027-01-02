# Double-buffered accelerator (docs/double_buffer_design.md).
#   make sim TB=tb_sa_ex      run one testbench from sim/ in Vivado xsim
#   make sim TB=tb_sa_dma GEN="NP=3 D=16"   ... with top-level generics
#   make test                 run all unit testbenches (D = 8); make test16: D = 16;
#                             make test128: the 128-bit DMA (K2a, DMA_W=128) and the
#                             GEMV unit (K2b; tb_sa_dma at D = 16 tests it on its own)
#   make testhp               the DMA ports on their own clock (future_work.md §1.5 stage 3):
#                             the async FIFOs and sa_axi_cdc alone, then the unit with HP_ASYNC = 1; GEMV = 2
#                             (stage 4: two beats per port and cycle; FAST=1 prints its rate)
#   make testmr               GEMV with two rows of x per command (GEMV_MR = 2, docs/multirow_gemv_design.md §4)
#   make testd1               the high DDR segment (MAW = 40: test memory low, then at device address
#                             0x9000_0000) and REDUCE ARGMAX (docs/ddr_addressing_d0.md §8)
#   make synth                out-of-context synth/place/route (CLOCK_NS, SYNTH_GEN)
#   make clean

VIVADO_SETTINGS ?= /home/jon/Projects/Vivado/Vivado/2024.1/settings64.sh
PYTHON          ?= python3
TB              ?= tb_sa_ex
GEN             ?=

RTL := $(abspath $(wildcard *.v))
empty :=
space := $(empty) $(empty)
SIM := build/$(TB)$(subst $(space),_,$(subst =,,$(strip $(GEN))))

VECTORS := $(abspath sim/gen_vectors.py)
# L2 fp32 units: vectors from the bit-exact model llm/fp32.py (NumPy in PYTHON)
FPVEC   := $(abspath sim/gen_fp32_vectors.py)

sim:
	mkdir -p $(SIM)
	$(if $(filter tb_sa_unit,$(TB)),$(PYTHON) $(VECTORS) --out $(SIM) >/dev/null)
	$(if $(filter tb_fp32,$(TB)),$(PYTHON) $(FPVEC) --out $(SIM) >/dev/null)
	$(if $(filter tb_sa_vefp,$(TB)),$(PYTHON) $(abspath sim/gen_vefp_cases.py) --d $(if $(filter D=16,$(GEN)),16,8) $(if $(filter ARGMAX=1,$(GEN)),--argmax) --out $(SIM) >/dev/null)
	cd $(SIM) && bash -c 'source $(VIVADO_SETTINGS) >/dev/null && \
	  xvlog -i $(CURDIR) $(RTL) $(abspath sim/$(TB).v) >xvlog.out 2>&1 || { grep -E "ERROR|WARNING: \[VRFC" xvlog.out; exit 1; }; \
	  xelab -debug off $(foreach g,$(GEN),-generic_top $(g)) $(TB) -s tb >xelab.out 2>&1 || { grep ERROR xelab.out; exit 1; }; \
	  xsim tb -R' | grep -E "^(TB|ERROR|FATAL)"

CLOCK_NS ?= 20.0
SYNTH_GEN ?= D=8 NPORTS=1
SYNTH_PART ?= xc7z020clg400-1     # KV260: xck26-sfvc784-2LV-c

synth:
	mkdir -p build/synth
	cd build/synth && SA_OOC_PART=$(strip $(SYNTH_PART)) bash -c 'source $(VIVADO_SETTINGS) >/dev/null && vivado -mode batch -notrace -nojournal \
	  -log vivado.log -source $(abspath synth_ooc.tcl) -tclargs $(CLOCK_NS) $(CURDIR) $(SYNTH_GEN)' \
	  | grep -E "^(RESULT|ERROR|CRITICAL)"

test:
	@$(MAKE) -s sim TB=tb_sa_ex
	@$(MAKE) -s sim TB=tb_sa_dma GEN=NP=1
	@$(MAKE) -s sim TB=tb_sa_dma GEN=NP=3
	@$(MAKE) -s sim TB=tb_sa_unit
	@$(MAKE) -s sim TB=tb_sa_unit GEN=PERF=0
	@$(MAKE) -s sim TB=tb_sa_ve

test16:                   # the same at D = 16 (M4)
	@$(MAKE) -s sim TB=tb_sa_ex GEN=D=16
	@$(MAKE) -s sim TB=tb_sa_dma GEN="NP=1 D=16"
	@$(MAKE) -s sim TB=tb_sa_dma GEN="NP=3 D=16"
	@$(MAKE) -s sim TB=tb_sa_unit GEN=D=16
	@$(MAKE) -s sim TB=tb_sa_ve GEN=D=16

test128:                  # the 128-bit DMA (K2a): the DMA engines and the unit
	@$(MAKE) -s sim TB=tb_sa_dma GEN="NP=1 D=16 DMA_W=128"
	@$(MAKE) -s sim TB=tb_sa_dma GEN="NP=3 D=16 DMA_W=128"
	@$(MAKE) -s sim TB=tb_sa_dma GEN="NP=1 D=8 DMA_W=128"
	@$(MAKE) -s sim TB=tb_sa_dma GEN="NP=2 D=16 DMA_W=128"
	@$(MAKE) -s sim TB=tb_sa_dma GEN="NP=4 D=16 DMA_W=128"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=1"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=1 NP=2"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=1 NP=4"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=8 DMA_W=128"

testhp:                   # sa_afifo / sa_afifo2, sa_axi_cdc (3.7 ns: no ratio of 10; 13.3: slower than aclk), the unit
	@$(MAKE) -s sim TB=tb_sa_afifo GEN="R2=1"
	@$(MAKE) -s sim TB=tb_sa_afifo GEN="R2=1 WNS=13.3"
	@$(MAKE) -s sim TB=tb_sa_afifo GEN="R2=1 WP=100 RP=100 T2=100"
	@$(MAKE) -s sim TB=tb_sa_afifo GEN="R2=1 WP=100 RP=20"
	@$(MAKE) -s sim TB=tb_sa_afifo GEN="R2=1 WNS=2.0 RP=95 T2=50"
	@$(MAKE) -s sim TB=tb_sa_afifo GEN="R2=0"
	@$(MAKE) -s sim TB=tb_sa_afifo GEN="R2=0 WNS=13.3 WP=100 RP=30"
	@$(MAKE) -s sim TB=tb_sa_axi_cdc
	@$(MAKE) -s sim TB=tb_sa_axi_cdc GEN=MNS=13.3
	@$(MAKE) -s sim TB=tb_sa_axi_cdc GEN="MNS=4.0 BP=0"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=1 NP=4 HPA=1"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=1 NP=4 HPA=1 HPNS=4.0"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=1 NP=4 HPA=1 HPNS=13.3"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=1 NP=2 HPA=1"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 HPA=1"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=8 HPA=1"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=2 NP=4 HPA=1"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=2 NP=4 HPA=1 HPNS=13.3"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=2 NP=4 HPA=1 HPNS=4.0 FAST=1"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=2 NP=2 HPA=1 HPNS=4.0"

clean:
	rm -rf build

.PHONY: sim test test16 test128 testhp testmr testd1 clean

testmr:                   # MR = 2: two rows of x per GEMV command; MR = 1 refuses them
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=1 NP=4 MR=2"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=2 NP=4 HPA=1 MR=2"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=2 NP=4 HPA=1 HPNS=13.3 MR=2"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=2 NP=4 HPA=1 HPNS=4.0 FAST=1 MR=2"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=2 NP=2 HPA=1 HPNS=4.0 MR=2"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=2 NP=4 HPA=1"

testd1:                   # MAW = 40 (M2a) and REDUCE ARGMAX, at the board's configuration and others
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=2 NP=4 HPA=1 MR=2 MAW=40"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=2 NP=4 HPA=1 MR=2 MAW=40 HI=1 ARGMAX=1"
	@$(MAKE) -s sim TB=tb_sa_unit GEN="D=16 DMA_W=128 GEMV=1 NP=4 MR=2 MAW=40 HI=1"
	@$(MAKE) -s sim TB=tb_sa_vefp GEN="D=16 NB=6 ARGMAX=1"
	@$(MAKE) -s sim TB=tb_sa_vefp GEN="D=16 NB=0 ARGMAX=1"
	@$(MAKE) -s sim TB=tb_sa_vefp GEN="D=16 NB=16 ARGMAX=1"
	@$(MAKE) -s sim TB=tb_sa_vefp GEN="ARGMAX=1"
	@$(MAKE) -s sim TB=tb_sa_vefp GEN="FL=8 ARGMAX=1"
