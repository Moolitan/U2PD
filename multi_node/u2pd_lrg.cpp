// SPDX-License-Identifier: Apache-2.0
// Modified for U2PD from TeraFly / LoopLynx. See NOTICE.

#include "params_u2pd_g2.h"

static inline float gelu_fast(float x)
{
    return x / (1.0f + hls::expf(-1.702f * x));
}

static void compute_ln_stats(float residual[FULL_INP_LEN],
                              float &mean_out, float &inv_std_out)
{
    float mean_acc[INP_PARALLEL];
    float var_acc[INP_PARALLEL];
#pragma HLS array_partition variable=mean_acc complete
#pragma HLS array_partition variable=var_acc complete
    for (int p = 0; p < INP_PARALLEL; p++) {
#pragma HLS UNROLL
        mean_acc[p] = 0.f; var_acc[p] = 0.f;
    }
    for (int i = 0; i < FULL_INP_LEN / INP_PARALLEL; i++) {
#pragma HLS PIPELINE II=1
        for (int p = 0; p < INP_PARALLEL; p++) {
#pragma HLS UNROLL
            float v = residual[i * INP_PARALLEL + p];
            mean_acc[p] += v;
            var_acc[p]  += v * v;
        }
    }
    float mean = 0.f, var_sum = 0.f;
    for (int p = 0; p < INP_PARALLEL; p++) {
#pragma HLS PIPELINE II=1
        mean += mean_acc[p]; var_sum += var_acc[p];
    }
    mean *= INV_FULL_INP_LEN;
    mean_out    = mean;
    inv_std_out = 1.f / hls::sqrtf(var_sum * INV_FULL_INP_LEN - mean * mean + 1e-5f);
}

static void layernorm_pass2(float residual[FULL_INP_LEN],
                            hls::stream<io_pack_int8> &out,
                            float ln_weight[LN_SIZE_TOTAL][INP_PARALLEL],
                            float ln_bias[LN_SIZE_TOTAL][INP_PARALLEL],
                            int ln_offset, float mean, float inv_std)
{
    for (int i = 0; i < FULL_INP_LEN / INP_NUM; i++) {
        io_pack_int8 d = 0;
        for (int group = 0; group < INP_NUM / INP_PARALLEL; group++) {
#pragma HLS PIPELINE II=1
          for (int lane = 0; lane < INP_PARALLEL; lane++) {
#pragma HLS UNROLL
            int e       = group * INP_PARALLEL + lane;
            int buf_idx = i * INP_NUM + e;
            int ln_row  = buf_idx / INP_PARALLEL;
            int ln_col  = buf_idx % INP_PARALLEL;
            float norm  = (residual[buf_idx] - mean) * inv_std;
            float out_v = norm * ln_weight[ln_offset + ln_row][ln_col]
                              + ln_bias  [ln_offset + ln_row][ln_col];
            if (out_v >  127.f) out_v =  127.f;
            if (out_v < -128.f) out_v = -128.f;
            d.range(e * 8 + 7, e * 8) = (int8_t)hls::round(out_v);
          }
        }
        out.write(d);
    }
}

// Accumulate LayerNorm statistics on the updated residual in the same pass.
static void stream_add_residual_stats(hls::stream<router_pack_float> &from_mp,
                                      hls::stream<router_pack_float,64> &from_peer,
                                      hls::stream<router_pack_float,64> &to_peer,
                                      float residual[FULL_INP_LEN], int N,
                                      float &mean_out, float &inv_std_out,
                                      int device_id)
{
    float mean_acc[INP_PARALLEL];
    float var_acc[INP_PARALLEL];
#pragma HLS array_partition variable=mean_acc complete
#pragma HLS array_partition variable=var_acc complete
    for (int p = 0; p < INP_PARALLEL; p++) {
#pragma HLS UNROLL
        mean_acc[p] = 0.f; var_acc[p] = 0.f;
    }

    // Both peers send a complete eight-packet tile before reading.
    const int peer_tile = 8;
    int pkts = N / (CU * ROUTE_NUM);
    router_pack_float local_tile[peer_tile];
    for (int base = 0; base < pkts; base += peer_tile) {
        for (int i = 0; i < peer_tile; i++) {
#pragma HLS PIPELINE II=1
            local_tile[i] = from_mp.read();
        }
        for (int i = 0; i < peer_tile; i++) {
#pragma HLS PIPELINE II=1
            to_peer.write(local_tile[i]);
        }
        for (int i = 0; i < peer_tile; i++) {
#pragma HLS PIPELINE II=1
            router_pack_float local = local_tile[i];
            router_pack_float remote = from_peer.read();
            int p = base + i;
            for (int e = 0; e < ROUTE_NUM; e++) {
#pragma HLS UNROLL
                converter_t lv, rv;
                lv.i = local.range(32 * e + 31, 32 * e);
                rv.i = remote.range(32 * e + 31, 32 * e);
                int local_idx  = device_id * INP_LEN + p * ROUTE_NUM + e;
                int remote_idx = (1-device_id) * INP_LEN + p * ROUTE_NUM + e;
                float new_local  = residual[local_idx] + lv.f;
                float new_remote = residual[remote_idx] + rv.f;
                residual[local_idx] = new_local;
                residual[remote_idx] = new_remote;
                mean_acc[e] += new_local + new_remote;
                var_acc[e]  += new_local * new_local + new_remote * new_remote;
            }
        }
    }

    float mean = 0.f, var_sum = 0.f;
    for (int p = 0; p < INP_PARALLEL; p++) {
#pragma HLS PIPELINE II=1
        mean += mean_acc[p]; var_sum += var_acc[p];
    }
    mean *= INV_FULL_INP_LEN;
    mean_out    = mean;
    inv_std_out = 1.f / hls::sqrtf(var_sum * INV_FULL_INP_LEN - mean * mean + 1e-5f);
}

// MP cannot read GELU results until it finishes FFN1. Buffer the full
// frame here to prevent backpressure from blocking FFN1.
static void gelu_buffered_feedback(hls::stream<router_pack_float> &from_mp,
                                   hls::stream<io_pack_int8,64>    &from_peer,
                                   hls::stream<io_pack_int8,64>    &to_peer,
                                   hls::stream<io_pack_int8>      &to_mp,
                                   int N, int device_id)
{
    int n_io_packs = N / INP_NUM;
    int rp_per_io  = INP_NUM / ROUTE_NUM;
    io_pack_int8 gelu_buffer[MLP2_COLS];
#pragma HLS BIND_STORAGE variable=gelu_buffer type=ram_2p impl=bram

    for (int io_idx = 0; io_idx < n_io_packs; io_idx++) {
        io_pack_int8 out_pack = 0;
        for (int rp = 0; rp < rp_per_io; rp++) {
            router_pack_float d = from_mp.read();
            for (int e = 0; e < ROUTE_NUM; e++) {
#pragma HLS PIPELINE II=1
                converter_t cv; cv.i = d.range(32 * e + 31, 32 * e);
                float g = gelu_fast(cv.f);
                if (g >  127.f) g =  127.f;
                if (g < -128.f) g = -128.f;
                out_pack.range((rp * ROUTE_NUM + e) * 8 + 7,
                               (rp * ROUTE_NUM + e) * 8) = (int8_t)hls::round(g);
            }
        }
        gelu_buffer[device_id * n_io_packs + io_idx] = out_pack;
    }
    // Each tile must fit in the 16-packet peer FIFO.
    const int peer_tile = 8;
    for (int base = 0; base < n_io_packs; base += peer_tile) {
        for (int i = 0; i < peer_tile; i++) {
#pragma HLS PIPELINE II=1
            to_peer.write(gelu_buffer[device_id * n_io_packs + base + i]);
        }
        for (int i = 0; i < peer_tile; i++) {
#pragma HLS PIPELINE II=1
            gelu_buffer[(1-device_id) * n_io_packs + base + i] = from_peer.read();
        }
    }
    for (int io_idx = 0; io_idx < CU * n_io_packs; io_idx++) {
#pragma HLS PIPELINE II=1
        to_mp.write(gelu_buffer[io_idx]);
    }
}

extern "C" void u2pd_lrg(
    int i_seq,
    float *host_addr,
    int load_weight_layer,

    hls::stream<router_pack_float, 64> &stream_from_mp,
    hls::stream<io_pack_int8,      64> &stream_to_mp,
    hls::stream<router_pack_float,64> &residual_from_peer,
    hls::stream<router_pack_float,64> &residual_to_peer,
    hls::stream<io_pack_int8,64> &gelu_from_peer,
    hls::stream<io_pack_int8,64> &gelu_to_peer,
    int device_id)
{
#pragma HLS interface m_axi port=host_addr offset=slave bundle=gmem8

    static float ln_weight[LN_SIZE_TOTAL][INP_PARALLEL];
#pragma HLS bind_storage variable=ln_weight type=ram_1p impl=URAM
    static float ln_bias[LN_SIZE_TOTAL][INP_PARALLEL];
#pragma HLS bind_storage variable=ln_bias type=ram_1p impl=URAM

    if (load_weight_layer >= 0) {
        if (load_weight_layer < NUM_LAYER) {
            int BIAS_FOR_LN = load_weight_layer * LN_SIZE_LAYER;
            for (int idx = 0; idx < LN_SIZE_LAYER; idx++)
                for (int s = 0; s < INP_PARALLEL; s++) {
#pragma HLS PIPELINE II=1
                    int inner = idx * INP_PARALLEL + s;
                    ln_weight[BIAS_FOR_LN + idx][s] = host_addr[inner];
                    ln_bias  [BIAS_FOR_LN + idx][s] = host_addr[inner + 2 * FULL_INP_LEN];
                }
        }
        return;
    }

    float residual[FULL_INP_LEN];
#pragma HLS array_partition variable=residual type=cyclic factor=INP_PARALLEL

    for (int i = 0; i < FULL_INP_LEN; i++) {
#pragma HLS PIPELINE II=1
        residual[i] = host_addr[i];
    }

    // Only layer 0 needs a separate pass. FFN2 updates the statistics for later layers.
    float ln_mean, ln_inv_std;
    compute_ln_stats(residual, ln_mean, ln_inv_std);

    for (int i_layer = 0; i_layer < NUM_LAYER; i_layer++) {
        int ln1_off = i_layer * LN_SIZE_LAYER;
        int ln2_off = ln1_off + LN_BIAS_HALF;

        layernorm_pass2(residual, stream_to_mp, ln_weight, ln_bias,
                        ln1_off, ln_mean, ln_inv_std);

        stream_add_residual_stats(stream_from_mp, residual_from_peer,
                                  residual_to_peer, residual, FULL_INP_LEN,
                                  ln_mean, ln_inv_std, device_id);

        layernorm_pass2(residual, stream_to_mp, ln_weight, ln_bias,
                        ln2_off, ln_mean, ln_inv_std);

        gelu_buffered_feedback(stream_from_mp, gelu_from_peer, gelu_to_peer,
                               stream_to_mp, FULL_INP_LEN * 4 / CU, device_id);

        stream_add_residual_stats(stream_from_mp, residual_from_peer,
                                  residual_to_peer, residual, FULL_INP_LEN,
                                  ln_mean, ln_inv_std, device_id);
    }

    for (int i = 0; i < FULL_INP_LEN; i++) {
#pragma HLS PIPELINE II=1
        host_addr[i] = residual[i];
    }
}
