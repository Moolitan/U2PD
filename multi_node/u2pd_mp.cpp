// SPDX-License-Identifier: Apache-2.0
// Modified for U2PD from TeraFly / LoopLynx. See NOTICE.

#include "params_u2pd_g2.h"

// LoopLynx 64-element reduction tree.
void Mul_Adder_Tree_64(hls::stream<io_pack_int8> &in_0,
                       hls::stream<io_pack_int8> &in_1,
                       hls::stream<int> &out, int ROUNDS)
{
#pragma HLS DATAFLOW
    hls::stream<datapack_64> p64;  hls::stream<datapack_32> p32;
    hls::stream<datapack_16> p16;  hls::stream<datapack_8>  p8;
    hls::stream<datapack_4>  p4;   hls::stream<datapack_2>  p2;
#pragma HLS STREAM variable=p64 depth=2
#pragma HLS BIND_STORAGE variable=p64 type=fifo impl=srl
#pragma HLS STREAM variable=p32 depth=2
#pragma HLS BIND_STORAGE variable=p32 type=fifo impl=srl
#pragma HLS STREAM variable=p16 depth=2
#pragma HLS BIND_STORAGE variable=p16 type=fifo impl=srl
#pragma HLS STREAM variable=p8  depth=2
#pragma HLS BIND_STORAGE variable=p8  type=fifo impl=srl
#pragma HLS STREAM variable=p4  depth=2
#pragma HLS BIND_STORAGE variable=p4  type=fifo impl=srl
#pragma HLS STREAM variable=p2  depth=2
#pragma HLS BIND_STORAGE variable=p2  type=fifo impl=srl

    for (int r=0;r<ROUNDS;r++) {
#pragma HLS PIPELINE II=1
        auto d0=in_0.read(); auto d1=in_1.read(); datapack_64 tp;
        for (int i=0;i<64;i++) {
#pragma HLS UNROLL
            int8_t a=d0.range(8*i+7,8*i); int8_t b=d1.range(8*i+7,8*i);
            ap_int<16> c=a*b;
#pragma HLS BIND_OP variable=c op=mul impl=dsp
            tp.range(16*i+15,16*i)=c;
        } p64.write(tp);
    }
    for (int r=0;r<ROUNDS;r++) {
#pragma HLS PIPELINE II=1
        auto d=p64.read(); datapack_32 tp;
        for (int i=0;i<32;i++) {
#pragma HLS UNROLL
            ap_int<16> a=d.range(i*2*16+15,i*2*16); ap_int<16> b=d.range((i*2+1)*16+15,(i*2+1)*16);
            tp.range(17*i+16,17*i)=a+b;
        } p32.write(tp);
    }
    for (int r=0;r<ROUNDS;r++) {
#pragma HLS PIPELINE II=1
        auto d=p32.read(); datapack_16 tp;
        for (int i=0;i<16;i++) {
#pragma HLS UNROLL
            ap_int<17> a=d.range(i*2*17+16,i*2*17); ap_int<17> b=d.range((i*2+1)*17+16,(i*2+1)*17);
            tp.range(18*i+17,18*i)=a+b;
        } p16.write(tp);
    }
    for (int r=0;r<ROUNDS;r++) {
#pragma HLS PIPELINE II=1
        auto d=p16.read(); datapack_8 tp;
        for (int i=0;i<8;i++) {
#pragma HLS UNROLL
            ap_int<18> a=d.range(i*2*18+17,i*2*18); ap_int<18> b=d.range((i*2+1)*18+17,(i*2+1)*18);
            tp.range(19*i+18,19*i)=a+b;
        } p8.write(tp);
    }
    for (int r=0;r<ROUNDS;r++) {
#pragma HLS PIPELINE II=1
        auto d=p8.read(); datapack_4 tp;
        for (int i=0;i<4;i++) {
#pragma HLS UNROLL
            ap_int<19> a=d.range(i*2*19+18,i*2*19); ap_int<19> b=d.range((i*2+1)*19+18,(i*2+1)*19);
            tp.range(20*i+19,20*i)=a+b;
        } p4.write(tp);
    }
    for (int r=0;r<ROUNDS;r++) {
#pragma HLS PIPELINE II=1
        auto d=p4.read(); datapack_2 tp;
        for (int i=0;i<2;i++) {
#pragma HLS UNROLL
            ap_int<20> a=d.range(i*2*20+19,i*2*20); ap_int<20> b=d.range((i*2+1)*20+19,(i*2+1)*20);
            tp.range(21*i+20,21*i)=a+b;
        } p2.write(tp);
    }
    for (int r=0;r<ROUNDS;r++) {
#pragma HLS PIPELINE II=1
        auto d=p2.read();
        out.write((int)(ap_int<21>(d.range(41,21)) + ap_int<21>(d.range(20,0))));
    }
}

void weight_loader(io_pack_int8 *w, hls::stream<io_pack_int8> &s, int bias, int N)
{
    for (int i=0;i<N;i++) {
#pragma HLS PIPELINE II=1
        s.write(w[bias+i]);
    }
}

void stream_copy_from_io(hls::stream<io_pack_int8, 64> &from_lrg,
                         hls::stream<io_pack_int8, 64> &from_mha,
                         hls::stream<io_pack_int8, 64> &from_peer,
                         hls::stream<io_pack_int8, 64> &to_peer,
                         hls::stream<io_pack_int8> dp[PROCESSOR],
                         int ROWS, int COLS, bool use_mha, int device_id)
{
    io_pack_int8 cache[MLP2_COLS];
#pragma HLS BIND_STORAGE variable=cache type=ram_2p impl=bram

    // Gather both context halves here so HLS can share the GEMM across projections.
    if (use_mha) {
        const int local_cols = O_COLS / CU;
        for (int col=0; col<local_cols; col++) {
#pragma HLS PIPELINE II=1
            cache[device_id*local_cols+col] = from_mha.read();
        }
        // The 16-packet FIFO lets each peer send all eight packets before reading.
        for (int col=0; col<local_cols; col++) {
#pragma HLS PIPELINE II=1
            to_peer.write(cache[device_id*local_cols+col]);
        }
        for (int col=0; col<local_cols; col++) {
#pragma HLS PIPELINE II=1
            cache[(1-device_id)*local_cols+col] = from_peer.read();
        }
    }

    for (int row=0;row<ROWS;row++)
        for (int col=0;col<COLS;col++) {
#pragma HLS PIPELINE II=1
            io_pack_int8 d;
            if (row == 0) {
                if (use_mha)
                    d = cache[col];
                else {
                    d = from_lrg.read();
                    cache[col] = d;
                }
            } else {
                d = cache[col];
            }
            for (int pe=0;pe<PROCESSOR;pe++) {
#pragma HLS UNROLL
                dp[pe].write(d);
            }
        }
}

void accumulate_manager(hls::stream<int> &inp, hls::stream<int> &outp,
                        int ROWS, int COLS)
{
    for (int row=0;row<ROWS;row++) {
        int acc=0;
        for (int col=0;col<COLS;col++) {
#pragma HLS PIPELINE II=1
            acc+=inp.read();
        }
        outp.write(acc);
    }
}

void acc_result_merger(hls::stream<int> inp[PROCESSOR],
                       hls::stream<proc_pack_int> &outp, int ROWS)
{
    for (int row=0;row<ROWS;row++) {
#pragma HLS PIPELINE II=1
        proc_pack_int d;
        for (int pe=0;pe<PROCESSOR;pe++) {
#pragma HLS UNROLL
            d.range(32*pe+31,32*pe)=inp[pe].read();
        }
        outp.write(d);
    }
}

// QKV weights follow head order. Biases and scales still use projection order.
void requant_to_stream(hls::stream<proc_pack_int> &packed,
                       hls::stream<router_pack_float> &out,
                       int BIAS_OFFSET, int SCALE_BIAS, int ROWS,
                       bool clamp_int8, bool qkv_head_order,
                       float bias_onboard[BIAS_SIZE_TOTAL],
                       float linear_alpha[9*NUM_LAYER])
{
    for (int row=0;row<ROWS;row++) {
#pragma HLS PIPELINE II=1
        proc_pack_int pk=packed.read();
        router_pack_float d;
        const int logical_row = qkv_head_order
                              ? u2pd_layout::qkv_logical_row(row) : row;
        for (int pe=0;pe<PROCESSOR;pe++) {
#pragma HLS UNROLL
            int out_idx = logical_row*PROCESSOR+pe;
            int acc     = pk.range(32*pe+31,32*pe);
            float res   = (float)acc * linear_alpha[SCALE_BIAS + out_idx/INP_LEN]
                        + bias_onboard[BIAS_OFFSET + out_idx];
            if (clamp_int8) {
                if (res > 127.f)  res = 127.f;
                if (res < -128.f) res = -128.f;
            }
            converter_t cv; cv.f=res;
            d.range(32*pe+31,32*pe)=cv.i;
        }
        out.write(d);
    }
}

void gemm_pipeline(
    io_pack_int8 *w0, io_pack_int8 *w1, io_pack_int8 *w2, io_pack_int8 *w3,
    io_pack_int8 *w4, io_pack_int8 *w5, io_pack_int8 *w6, io_pack_int8 *w7,
    hls::stream<io_pack_int8> disp[PROCESSOR],
    hls::stream<router_pack_float> &out_stream,
    int WEIGHT_BIAS, int SCALE_BIAS, int BIAS_OFFSET,
    int ROWS, int COLS, bool clamp_int8, bool qkv_head_order,
    float bias_onboard[BIAS_SIZE_TOTAL],
    float linear_alpha[9*NUM_LAYER])
{
#pragma HLS DATAFLOW
    hls::stream<io_pack_int8> bw[PROCESSOR];
#pragma HLS STREAM variable=bw depth=2
#pragma HLS BIND_STORAGE variable=bw type=fifo impl=srl
    hls::stream<int> tree_out[PROCESSOR];
#pragma HLS STREAM variable=tree_out depth=2
#pragma HLS BIND_STORAGE variable=tree_out type=fifo impl=srl
    hls::stream<int> acc_out[PROCESSOR];
#pragma HLS STREAM variable=acc_out depth=128
#pragma HLS BIND_STORAGE variable=acc_out type=fifo impl=bram
    hls::stream<proc_pack_int> packed;
#pragma HLS STREAM variable=packed depth=128
#pragma HLS BIND_STORAGE variable=packed type=fifo impl=bram

    weight_loader(w0,bw[0],WEIGHT_BIAS,ROWS*COLS);
    weight_loader(w1,bw[1],WEIGHT_BIAS,ROWS*COLS);
    weight_loader(w2,bw[2],WEIGHT_BIAS,ROWS*COLS);
    weight_loader(w3,bw[3],WEIGHT_BIAS,ROWS*COLS);
    weight_loader(w4,bw[4],WEIGHT_BIAS,ROWS*COLS);
    weight_loader(w5,bw[5],WEIGHT_BIAS,ROWS*COLS);
    weight_loader(w6,bw[6],WEIGHT_BIAS,ROWS*COLS);
    weight_loader(w7,bw[7],WEIGHT_BIAS,ROWS*COLS);

    // Keep these calls explicit. Serializing them can deadlock the depth-2 weight FIFOs.
    Mul_Adder_Tree_64(disp[0],bw[0],tree_out[0],ROWS*COLS);
    Mul_Adder_Tree_64(disp[1],bw[1],tree_out[1],ROWS*COLS);
    Mul_Adder_Tree_64(disp[2],bw[2],tree_out[2],ROWS*COLS);
    Mul_Adder_Tree_64(disp[3],bw[3],tree_out[3],ROWS*COLS);
    Mul_Adder_Tree_64(disp[4],bw[4],tree_out[4],ROWS*COLS);
    Mul_Adder_Tree_64(disp[5],bw[5],tree_out[5],ROWS*COLS);
    Mul_Adder_Tree_64(disp[6],bw[6],tree_out[6],ROWS*COLS);
    Mul_Adder_Tree_64(disp[7],bw[7],tree_out[7],ROWS*COLS);
    accumulate_manager(tree_out[0],acc_out[0],ROWS,COLS);
    accumulate_manager(tree_out[1],acc_out[1],ROWS,COLS);
    accumulate_manager(tree_out[2],acc_out[2],ROWS,COLS);
    accumulate_manager(tree_out[3],acc_out[3],ROWS,COLS);
    accumulate_manager(tree_out[4],acc_out[4],ROWS,COLS);
    accumulate_manager(tree_out[5],acc_out[5],ROWS,COLS);
    accumulate_manager(tree_out[6],acc_out[6],ROWS,COLS);
    accumulate_manager(tree_out[7],acc_out[7],ROWS,COLS);
    acc_result_merger(acc_out,packed,ROWS);

    requant_to_stream(packed,out_stream,BIAS_OFFSET,SCALE_BIAS,ROWS,
                      clamp_int8,qkv_head_order,bias_onboard,linear_alpha);
}

void gemm_from_io_stream(
    io_pack_int8 *w0, io_pack_int8 *w1, io_pack_int8 *w2, io_pack_int8 *w3,
    io_pack_int8 *w4, io_pack_int8 *w5, io_pack_int8 *w6, io_pack_int8 *w7,
    hls::stream<io_pack_int8, 64> &from_lrg,
    hls::stream<io_pack_int8, 64> &from_mha,
    hls::stream<io_pack_int8, 64> &from_peer,
    hls::stream<io_pack_int8, 64> &to_peer,
    hls::stream<router_pack_float> &out,
    int weight_bias, int scale_bias, int bias_offset,
    int rows, int cols, bool use_mha, bool clamp_int8, bool qkv_head_order,
    int device_id,
    float bias_onboard[BIAS_SIZE_TOTAL], float linear_alpha[9*NUM_LAYER])
{
#pragma HLS DATAFLOW
    hls::stream<io_pack_int8> disp[PROCESSOR];
#pragma HLS STREAM variable=disp depth=2
#pragma HLS BIND_STORAGE variable=disp type=fifo impl=srl
    stream_copy_from_io(from_lrg,from_mha,from_peer,to_peer,disp,
                        rows,cols,use_mha,device_id);
    gemm_pipeline(w0,w1,w2,w3,w4,w5,w6,w7,disp,out,
                  weight_bias,scale_bias,bias_offset,rows,cols,clamp_int8,
                  qkv_head_order,
                  bias_onboard,linear_alpha);
}

extern "C" void u2pd_mp(
    int i_seq,
    float *host_addr,
    int load_weight_layer,

    io_pack_int8 *w_addr_0, io_pack_int8 *w_addr_1,
    io_pack_int8 *w_addr_2, io_pack_int8 *w_addr_3,
    io_pack_int8 *w_addr_4, io_pack_int8 *w_addr_5,
    io_pack_int8 *w_addr_6, io_pack_int8 *w_addr_7,

    hls::stream<io_pack_int8,    64> &stream_from_lrg,
    hls::stream<router_pack_float,64> &stream_to_lrg,
    hls::stream<router_pack_float,64> &stream_to_mha,
    hls::stream<io_pack_int8,64>      &stream_from_mha,
    hls::stream<io_pack_int8,64>      &stream_from_peer,
    hls::stream<io_pack_int8,64>      &stream_to_peer,
    int device_id)
{
#pragma HLS interface m_axi port=host_addr offset=slave bundle=gmem8
// A 64-beat burst spans 4 KiB on each weight port.
#pragma HLS interface m_axi port=w_addr_0 offset=slave bundle=gmem0 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS interface m_axi port=w_addr_1 offset=slave bundle=gmem1 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS interface m_axi port=w_addr_2 offset=slave bundle=gmem2 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS interface m_axi port=w_addr_3 offset=slave bundle=gmem3 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS interface m_axi port=w_addr_4 offset=slave bundle=gmem4 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS interface m_axi port=w_addr_5 offset=slave bundle=gmem5 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS interface m_axi port=w_addr_6 offset=slave bundle=gmem6 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS interface m_axi port=w_addr_7 offset=slave bundle=gmem7 max_read_burst_length=64 num_read_outstanding=8

    static float bias_onboard[BIAS_SIZE_TOTAL];
#pragma HLS bind_storage variable=bias_onboard type=ram_1p impl=URAM
    static float linear_alpha[9*NUM_LAYER];
#pragma HLS bind_storage variable=linear_alpha type=ram_1p impl=BRAM

    if (load_weight_layer >= 0) {
        int BIAS_FOR_BIAS = load_weight_layer * BIAS_SIZE_LAYER;
        if (load_weight_layer < NUM_LAYER) {
            for (int idx=0;idx<BIAS_SIZE_LAYER;idx++) {
#pragma HLS PIPELINE II=1
                bias_onboard[BIAS_FOR_BIAS+idx]=host_addr[idx];
            }
        } else {
            for (int idx=0;idx<9*NUM_LAYER;idx++) {
#pragma HLS PIPELINE II=1
                linear_alpha[idx]=host_addr[idx];
            }
        }
        return;
    }

    for (int i_layer=0; i_layer<NUM_LAYER; i_layer++) {
        int w_bias  = WEIGHT_SIZE_LAYER * i_layer;
        int sc_bias = SCALING_FACTOR_SIZE_LAYER * i_layer;
        int b_bias  = BIAS_SIZE_LAYER * i_layer;

        // Only QKV uses head order and clamps the output to the int8 range.
        gemm_from_io_stream(w_addr_0,w_addr_1,w_addr_2,w_addr_3,
                       w_addr_4,w_addr_5,w_addr_6,w_addr_7,
                       stream_from_lrg, stream_from_mha,
                       stream_from_peer, stream_to_peer, stream_to_mha,
                       w_bias, sc_bias, b_bias,
                       QKV_ROWS, QKV_COLS, /*use_mha=*/false, /*clamp_int8=*/true,
                       /*qkv_head_order=*/true,
                       device_id,
                       bias_onboard, linear_alpha);

        // MP assembles both context halves in global head order.
        gemm_from_io_stream(w_addr_0,w_addr_1,w_addr_2,w_addr_3,
                       w_addr_4,w_addr_5,w_addr_6,w_addr_7,
                       stream_from_lrg, stream_from_mha,
                       stream_from_peer, stream_to_peer, stream_to_lrg,
                       w_bias+WEIGHT_O_BIAS, sc_bias+SCALE_O_BIAS, b_bias+BIAS_O,
                       O_ROWS, O_COLS, /*use_mha=*/true, /*clamp_int8=*/false,
                       /*qkv_head_order=*/false,
                       device_id,
                       bias_onboard, linear_alpha);

        gemm_from_io_stream(w_addr_0,w_addr_1,w_addr_2,w_addr_3,
                       w_addr_4,w_addr_5,w_addr_6,w_addr_7,
                       stream_from_lrg, stream_from_mha,
                       stream_from_peer, stream_to_peer, stream_to_lrg,
                       w_bias+WEIGHT_MLP1_BIAS, sc_bias+SCALE_MLP1_BIAS, b_bias+BIAS_MLP1,
                       MLP1_ROWS, MLP1_COLS, /*use_mha=*/false, /*clamp_int8=*/false,
                       /*qkv_head_order=*/false,
                       device_id,
                       bias_onboard, linear_alpha);

        gemm_from_io_stream(w_addr_0,w_addr_1,w_addr_2,w_addr_3,
                       w_addr_4,w_addr_5,w_addr_6,w_addr_7,
                       stream_from_lrg, stream_from_mha,
                       stream_from_peer, stream_to_peer, stream_to_lrg,
                       w_bias+WEIGHT_MLP2_BIAS, sc_bias+SCALE_MLP2_BIAS, b_bias+BIAS_MLP2,
                       MLP2_ROWS, MLP2_COLS, /*use_mha=*/false, /*clamp_int8=*/false,
                       /*qkv_head_order=*/false,
                       device_id,
                       bias_onboard, linear_alpha);
    }
}
