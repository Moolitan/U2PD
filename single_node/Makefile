# SPDX-License-Identifier: Apache-2.0
# U2PD on U55C - GPT-2 345M, single-node (1 MP + 1 MHA + 1 LRG)
# Usage:
#   bash build.sh          # HLS synthesis (parallel, recommended)
#   bash build.sh xclbin   # P&R after HLS
#   bash build.sh all      # HLS + P&R

ifneq ($(MAKECMDGOALS),clean)
ifeq ($(shell command -v v++ 2>/dev/null),)
$(error v++ not found. Run: bash build.sh)
endif
endif

PLATFORM := xilinx_u55c_gen3x16_xdma_3_202210_1
INC      := -I.
BUILD    := _build

XO_MP    := $(BUILD)/u2pd_mp.hw.xo
XO_MHA   := $(BUILD)/u2pd_mha.hw.xo
XO_LRG   := $(BUILD)/u2pd_lrg.hw.xo
LINK_XC  := $(BUILD)/u2pd_single.link.xclbin
XCLBIN   := $(BUILD)/u2pd_single.xclbin

VPP_FLAGS := --save-temps

.PHONY: all xo xclbin clean

all: xclbin

xo: $(XO_MP) $(XO_MHA) $(XO_LRG)

$(XO_MP): u2pd_mp.cpp compile_mp.ini params_u2pd_g2.h qkv_layout.h
	mkdir -p $(BUILD)
	v++ -c $(VPP_FLAGS) --config compile_mp.ini $(INC) -o $@ $<

$(XO_MHA): u2pd_mha.cpp compile_mha.ini params_u2pd_g2.h qkv_layout.h const_data/attn_alpha.txt const_data/ctx_alpha.txt
	mkdir -p $(BUILD)
	v++ -c $(VPP_FLAGS) --config compile_mha.ini $(INC) -o $@ $<

$(XO_LRG): u2pd_lrg.cpp compile_lrg.ini params_u2pd_g2.h qkv_layout.h
	mkdir -p $(BUILD)
	v++ -c $(VPP_FLAGS) --config compile_lrg.ini $(INC) -o $@ $<

xclbin: $(XCLBIN)

$(LINK_XC): $(XO_MP) $(XO_MHA) $(XO_LRG) link.ini
	mkdir -p $(BUILD)
	v++ -l $(VPP_FLAGS) --config link.ini -o $@ $(filter %.xo,$^)

$(XCLBIN): $(LINK_XC)
	v++ -p $< $(VPP_FLAGS) --platform $(PLATFORM) -o $@

clean:
	$(RM) -r _build _x .Xil .ipcache
	$(RM) *.log *.jou
