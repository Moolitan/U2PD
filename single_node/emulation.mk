# SPDX-License-Identifier: Apache-2.0
# Shared command-line emulation build. Set EMU_TARGET in sw_emu/ or hw_emu/Makefile.
ifndef EMU_TARGET
$(error EMU_TARGET must be sw_emu or hw_emu)
endif

PLATFORM := xilinx_u55c_gen3x16_xdma_3_202210_1
XRT_ROOT ?= $(if $(XILINX_XRT),$(XILINX_XRT),/opt/xilinx/xrt)
BUILD := _build
XO_MP := $(BUILD)/u2pd_mp.$(EMU_TARGET).xo
XO_MHA := $(BUILD)/u2pd_mha.$(EMU_TARGET).xo
XO_LRG := $(BUILD)/u2pd_lrg.$(EMU_TARGET).xo
XCLBIN := $(BUILD)/u2pd_single.$(EMU_TARGET).xclbin
HOST_SOURCE := host_u2pd_g2_$(EMU_TARGET).cpp
HOST := $(BUILD)/host_u2pd_single_$(EMU_TARGET)

COMPILE_DEBUG := -g
LINK_DEBUG := -g
ifeq ($(EMU_TARGET),hw_emu)
COMPILE_DEBUG += --advanced.param compiler.deadlockDetection=true
LINK_DEBUG :=
ifeq ($(HW_EMU_WAVEFORM),1)
LINK_DEBUG := -g
endif
endif

.PHONY: all xo run
all: $(XCLBIN) $(HOST) emconfig.json
xo: $(XO_MP) $(XO_MHA) $(XO_LRG)

$(BUILD):
	mkdir -p $@

$(XO_MP): ../u2pd_mp.cpp ../compile_mp.ini ../params_u2pd_g2.h ../qkv_layout.h | $(BUILD)
	v++ -c -t $(EMU_TARGET) $(COMPILE_DEBUG) --config ../compile_mp.ini -I.. -o $@ $<

$(XO_MHA): ../u2pd_mha.cpp ../compile_mha.ini ../params_u2pd_g2.h ../qkv_layout.h ../const_data/attn_alpha.txt ../const_data/ctx_alpha.txt | $(BUILD)
	v++ -c -t $(EMU_TARGET) $(COMPILE_DEBUG) --config ../compile_mha.ini -I.. -o $@ $<

$(XO_LRG): ../u2pd_lrg.cpp ../compile_lrg.ini ../params_u2pd_g2.h ../qkv_layout.h | $(BUILD)
	v++ -c -t $(EMU_TARGET) $(COMPILE_DEBUG) --config ../compile_lrg.ini -I.. -o $@ $<

$(XCLBIN): $(XO_MP) $(XO_MHA) $(XO_LRG) ../link.ini ../emulation.mk
	v++ -l -t $(EMU_TARGET) $(LINK_DEBUG) --config ../link.ini -o $@ $(XO_MP) $(XO_MHA) $(XO_LRG)

$(HOST): $(HOST_SOURCE) | $(BUILD)
	g++ -std=c++17 -O0 -g \
	    -I$(XRT_ROOT)/include -I.. $< -o $@ \
	    -L$(XRT_ROOT)/lib -lxrt_coreutil -lxrt_core \
	    -Wl,-rpath,$(XRT_ROOT)/lib

emconfig.json:
	emconfigutil --platform $(PLATFORM) --od .

run: all
	XCL_EMULATION_MODE=$(EMU_TARGET) XRT_INI_PATH=$(CURDIR)/xrt.ini \
	    $(HOST) $(abspath $(XCLBIN))
