#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# bash build.sh xo       Synthesize the MP, MHA and LRG kernels (default).
# bash build.sh xclbin   Link and package the hardware image.
# bash build.sh all      Build the hardware image from source.
# Set VITIS_INSTALL_PATH and XRT_ROOT if the tools are installed elsewhere.

set -e
cd "$(dirname "$0")"
case "${1:-xo}" in
    sw_emu|hw_emu) cd "$1"; shift; goal=${1:-all} ;;
    xo|xclbin|all) goal=${1:-xo} ;;
    clean) exec make clean ;;
    *) echo "Usage: bash build.sh [xo|xclbin|all|clean|sw_emu|hw_emu]" >&2; exit 2 ;;
esac

export XRT_ROOT="${XRT_ROOT:-${XILINX_XRT:-/opt/xilinx/xrt}}"
if [[ -z "${XILINX_XRT:-}" && -f "$XRT_ROOT/setup.sh" ]]; then
    source "$XRT_ROOT/setup.sh"
fi

if ! command -v v++ >/dev/null || [[ -n "${VITIS_INSTALL_PATH:-}" && "${XILINX_VITIS:-}" != "$VITIS_INSTALL_PATH" ]]; then
    vitis="${VITIS_INSTALL_PATH:-${XILINX_VITIS:-/opt/Xilinx/Vitis/2024.1}}"
    if [[ ! -f "$vitis/settings64.sh" ]]; then
        echo "Set VITIS_INSTALL_PATH to the Vitis 2024.1 directory containing settings64.sh." >&2
        exit 1
    fi
    source "$vitis/settings64.sh"
fi
exec make -j"${JOBS:-3}" "$goal"
