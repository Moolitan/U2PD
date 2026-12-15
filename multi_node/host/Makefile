# SPDX-License-Identifier: Apache-2.0
XRT_ROOT ?= $(if $(XILINX_XRT),$(XILINX_XRT),/opt/xilinx/xrt)

CXX      := g++
CXXFLAGS := -std=c++17 -O2 \
             -I$(XRT_ROOT)/include \
             -I..
LDFLAGS  := -L$(XRT_ROOT)/lib \
             -lxrt_coreutil -lxrt_core \
             -Wl,-rpath,$(XRT_ROOT)/lib

TARGET   := host_u2pd_multi
SRC      := host_u2pd_g2.cpp
REPACK   := repack_qkv_weights

.PHONY: all clean

all: $(TARGET) $(REPACK)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[Makefile] Built: $@"

$(REPACK): repack_qkv_weights.cpp ../qkv_layout.h
	$(CXX) -std=c++17 -O2 $< -o $@

clean:
	rm -f $(TARGET) $(REPACK)
