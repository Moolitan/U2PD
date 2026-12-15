// SPDX-License-Identifier: Apache-2.0
// Modified for U2PD from TeraFly / LoopLynx. See NOTICE.

#pragma once

#include <algorithm>
#include <ap_axi_sdata.h>
#include <ap_fixed.h>
#include <ap_int.h>
#include <hls_math.h>
#include <hls_stream.h>
#include <math.h>
#include <stdint.h>
#include <hls_half.h>
#include "qkv_layout.h"

// Each node owns half the heads and half the output rows of each projection.
const int NUM_LAYER          = 24;
const int FULL_SEQ_NUM       = 1024;
const int CU                 = 2;
const int INP_NUM            = 64;     // int8 elements per AXI beat
const int PROCESSOR          = 8;      // one PE per weight port
const int ROUTE_NUM          = 8;      // floats per output packet
const int INP_PARALLEL       = 8;
const int HEAD_PARALLEL      = 2;
const int ATTENTION_CHANNELS = 2;      // two K banks and two V banks
const int ROUNDS_FROM        = 1;
const int ROUNDS_TO          = 1;

const int HEAD_NUM           = 8;      // heads per node
const int HEAD_LEN           = 64;
const int FULL_INP_LEN       = 1024;
const int INP_LEN            = 512;    // output width per node
const float INV_FULL_INP_LEN = 0.0009765625f;

// One tile spans PROCESSOR outputs and INP_NUM input elements.
const int QKV_ROWS           = 192;
const int QKV_COLS           = 16;
static_assert(QKV_ROWS == u2pd_layout::kQkvRows, "QKV layout must match GPT-2 345M");

const int O_ROWS             = 64;
const int O_COLS             = 16;
const int MLP1_ROWS          = 256;
const int MLP1_COLS          = 16;
const int MLP2_ROWS          = 64;
const int MLP2_COLS          = 64;

// Weight offsets count 64-byte packs within one HBM bank.
const int WEIGHT_O_BIAS      = 3072;
const int WEIGHT_MLP1_BIAS   = 4096;
const int WEIGHT_MLP2_BIAS   = 8192;
const int WEIGHT_SIZE_LAYER  = 12288;
const int WEIGHT_SIZE_TOTAL  = 294912;

const int SCALING_FACTOR_SIZE_LAYER = 9;
const int SCALING_FACTOR_SIZE_TOTAL = 216;
const int SCALE_O_BIAS       = 3;
const int SCALE_MLP1_BIAS    = 4;
const int SCALE_MLP2_BIAS    = 8;

const int BIAS_O             = 1536;
const int BIAS_MLP1          = 2048;
const int BIAS_MLP2          = 4096;
const int BIAS_SIZE_LAYER    = 4608;
const int BIAS_SIZE_TOTAL    = 110592;

// Both nodes store the full LayerNorm vectors.
const int LN_BIAS_HALF       = 128;
const int LN_BIAS_FULL       = 1024;
const int LN_SIZE_LAYER      = 256;
const int LN_SIZE_TOTAL      = 6144;

// Each KV bank is indexed by layer, head within the bank, then sequence position.
const int KV_CACHE_SIZE      = 4096;

const int KV_Q_BIAS          = 0;
const int KV_K_BIAS          = INP_LEN;
const int KV_V_BIAS          = 2 * INP_LEN;

typedef ap_uint<32 * PROCESSOR>    proc_pack_float;
typedef ap_uint<32 * PROCESSOR>    proc_pack_int;
typedef ap_uint<32 * INP_PARALLEL> parallel_pack_float;
typedef ap_uint<8  * INP_PARALLEL> parallel_pack_int8;
typedef ap_uint<32 * ROUTE_NUM>    router_pack_float;
typedef ap_uint<32 * ROUTE_NUM>    router_pack_int;
typedef ap_uint<8  * ROUTE_NUM>    router_pack_int8;
typedef ap_uint<32 * INP_NUM>      io_pack_float;
typedef ap_uint<8  * INP_NUM>      io_pack_int8;
typedef ap_uint<32 * INP_NUM>      io_pack_int32;
typedef ap_uint<16 * 64>           datapack_64;
typedef ap_uint<17 * 32>           datapack_32;
typedef ap_uint<18 * 16>           datapack_16;
typedef ap_uint<19 * 8>            datapack_8;
typedef ap_uint<20 * 4>            datapack_4;
typedef ap_uint<21 * 2>            datapack_2;
typedef union { float f; uint32_t i; } converter_t;
