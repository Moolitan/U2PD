// SPDX-License-Identifier: Apache-2.0
// Modified for U2PD from TeraFly / LoopLynx. See NOTICE.

#include "params_u2pd_g2.h"

static const int HEADS_PER_BANK = HEAD_NUM / ATTENTION_CHANNELS;
static_assert(HEADS_PER_BANK % 2 == 0, "two softmax lanes per KV bank");

// HBM holds positions before seq_id. The current token comes from the stream.
void load_kv_stream(
    io_pack_int8 *kv_addr,
    hls::stream<io_pack_int8> &current,
    hls::stream<io_pack_int8> &kv_stream,
    int layer_id, int seq_id)
{
    int bias = layer_id * KV_CACHE_SIZE;
    for (int h = 0; h < HEADS_PER_BANK; h++) {
        for (int s = 0; s < seq_id; s++) {
#pragma HLS PIPELINE II=1
            kv_stream.write(kv_addr[bias + h * FULL_SEQ_NUM + s]);
        }
#pragma HLS PIPELINE II=1
        kv_stream.write(current.read());
    }
}

template <typename InputStream>
io_pack_int8 read_head(InputStream &input)
{
    io_pack_int8 pack;
    for (int rp=0;rp<INP_NUM/ROUTE_NUM;rp++) {
#pragma HLS PIPELINE II=1
        router_pack_float d=input.read();
        for (int e=0;e<ROUTE_NUM;e++) {
#pragma HLS UNROLL
            converter_t cv; cv.i=d.range(32*e+31,32*e);
            float v=cv.f;
            if (v > 127.f) v=127.f;
            if (v < -128.f) v=-128.f;
            pack.range((rp*ROUTE_NUM+e)*8+7,
                       (rp*ROUTE_NUM+e)*8)=(int8_t)hls::round(v);
        }
    }
    return pack;
}

template <typename InputStream>
void split_qkv_stream(
    InputStream &input,
    hls::stream<io_pack_int8> &q0, hls::stream<io_pack_int8> &q1,
    hls::stream<io_pack_int8> &kc0, hls::stream<io_pack_int8> &kc1,
    hls::stream<io_pack_int8> &vc0, hls::stream<io_pack_int8> &vc1,
    io_pack_int8 kw0[HEADS_PER_BANK], io_pack_int8 kw1[HEADS_PER_BANK],
    io_pack_int8 vw0[HEADS_PER_BANK], io_pack_int8 vw1[HEADS_PER_BANK])
{
    for (int h=0;h<HEAD_NUM;h++) {
        io_pack_int8 q=read_head(input);
        if (h < HEADS_PER_BANK) q0.write(q); else q1.write(q);

        io_pack_int8 k=read_head(input);
        // Keep a copy for the deferred HBM write.
        if (h < HEADS_PER_BANK) { kc0.write(k); kw0[h] = k; }
        else                    { kc1.write(k); kw1[h - HEADS_PER_BANK] = k; }

        io_pack_int8 v=read_head(input);
        if (h < HEADS_PER_BANK) { vc0.write(v); vw0[h] = v; }
        else                    { vc1.write(v); vw1[h - HEADS_PER_BANK] = v; }
    }
}

void value_generator_mha(io_pack_int8 q_head,
                          hls::stream<io_pack_int8> &out, int seq_id)
{
    for (int s = 0; s <= seq_id; s++)
        out.write(q_head);
}

// Uses the reduction order of LoopLynx Mul_Adder_Tree_64.
void Mul_Adder_Tree_64_mha(hls::stream<io_pack_int8> &in0,
                            hls::stream<io_pack_int8> &in1,
                            hls::stream<int> &out, int ROUNDS)
{
#pragma HLS DATAFLOW
    hls::stream<datapack_64> p64; hls::stream<datapack_32> p32;
    hls::stream<datapack_16> p16; hls::stream<datapack_8>  p8;
    hls::stream<datapack_4>  p4;  hls::stream<datapack_2>  p2;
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
        auto d0=in0.read(); auto d1=in1.read(); datapack_64 tp;
        for (int i=0;i<64;i++) {
#pragma HLS UNROLL
            ap_int<8> a=d0.range(8*i+7,8*i); ap_int<8> b=d1.range(8*i+7,8*i);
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
        out.write((int)(ap_int<21>(d.range(41,21))+ap_int<21>(d.range(20,0))));
    }
}

void Attention_head_wise(
    io_pack_int8 q_head,
    hls::stream<io_pack_int8> &k_stream,
    hls::stream<int> &out, int seq_id)
{
#pragma HLS DATAFLOW
    hls::stream<io_pack_int8> q_bc;
#pragma HLS STREAM variable=q_bc depth=2
#pragma HLS BIND_STORAGE variable=q_bc type=fifo impl=srl
    value_generator_mha(q_head, q_bc, seq_id);
    Mul_Adder_Tree_64_mha(q_bc, k_stream, out, seq_id+1);
}

void attention_layer(
    hls::stream<io_pack_int8> &q_stream,
    hls::stream<io_pack_int8> &k_stream,
    hls::stream<int> &out, int seq_id)
{
#pragma HLS DATAFLOW
    for (int h = 0; h < HEADS_PER_BANK; h++) {
        io_pack_int8 q_head = q_stream.read();
        Attention_head_wise(q_head, k_stream, out, seq_id);
    }
}

void requant_attn(
    hls::stream<int> &raw,
    hls::stream<float> &out,
    int seq_id, int layer_id,
    const float attn_alpha[NUM_LAYER])
{
    for (int h = 0; h < HEADS_PER_BANK; h++)
        for (int s = 0; s <= seq_id; s++) {
#pragma HLS PIPELINE II=1
            out.write((float)raw.read() * attn_alpha[layer_id]);
        }
}

void split_softmax_heads(hls::stream<float> &inp,
                         hls::stream<float> &even,
                         hls::stream<float> &odd,
                         int seq_id)
{
    for (int h = 0; h < HEADS_PER_BANK; h++)
        for (int s = 0; s <= seq_id; s++) {
#pragma HLS PIPELINE II=1
            float score = inp.read();
            if (h & 1) odd.write(score);
            else       even.write(score);
        }
}

// Each lane processes alternate heads. The merge restores their original order.
template <int LANE_HEADS>
void softmax_lane(
    hls::stream<float>   &inp,
    hls::stream<int8_t>  &outp,
    int layer_id, int seq_id)
{
#pragma HLS INLINE off
    typedef ap_fixed<42,10> sfm_fixed;
    float score_buf[FULL_SEQ_NUM];
    float exp_buf[FULL_SEQ_NUM];
#pragma HLS BIND_STORAGE variable=score_buf type=ram_2p impl=uram
#pragma HLS BIND_STORAGE variable=exp_buf type=ram_2p impl=uram

    for (int h = 0; h < LANE_HEADS; h++) {
        float mx = -1e9f;
        for (int s = 0; s <= seq_id; s++) {
#pragma HLS PIPELINE II=1
            float v = inp.read();
            if (v > mx) mx = v;
            score_buf[s] = v;
        }

        sfm_fixed sm = 0;
        for (int s = 0; s <= seq_id; s++) {
#pragma HLS PIPELINE II=1
            float e = hls::expf(score_buf[s] - mx) + 1e-6f;
            sm += sfm_fixed(e);
            exp_buf[s] = e;
        }

        float inv = 1.f / (float)sm;
        for (int s = 0; s <= seq_id; s++) {
#pragma HLS PIPELINE II=1
            float n = exp_buf[s] * inv * 127.f;
            int8_t q = (n >=  127.f) ?  127 :
                       (n <= -128.f) ?    0 :
                       (int8_t)hls::round(n);
            outp.write(q);
        }
    }
}

void merge_softmax_heads(hls::stream<int8_t> &even,
                         hls::stream<int8_t> &odd,
                         hls::stream<int8_t> &out,
                         int seq_id)
{
    for (int h = 0; h < HEADS_PER_BANK; h++)
        for (int s = 0; s <= seq_id; s++) {
#pragma HLS PIPELINE II=1
            if (h & 1) out.write(odd.read());
            else       out.write(even.read());
        }
}

void ctx_token_gen(hls::stream<int8_t> &score,
                   hls::stream<io_pack_int8> &out, int seq_id)
{
    for (int s = 0; s <= seq_id; s++) {
        int8_t t = score.read();
        io_pack_int8 pack;
        for (int e = 0; e < INP_NUM; e++) {
#pragma HLS UNROLL
            pack.range(e*8+7,e*8) = t;
        }
        out.write(pack);
    }
}

// LoopLynx Mac_32 widened to 64 elements.
void Mac_64_ctx(hls::stream<io_pack_int8> &score_bc,
                hls::stream<io_pack_int8> &v_stream,
                hls::stream<router_pack_int> &drain, int seq_id)
{
    int C[INP_NUM] = {0};
    for (int s = 0; s <= seq_id; s++) {
#pragma HLS PIPELINE II=1
        io_pack_int8 s0 = score_bc.read();
        io_pack_int8 v0 = v_stream.read();
        for (int i = 0; i < INP_NUM; i++) {
#pragma HLS UNROLL
            ap_int<8> a = s0.range(8*i+7,8*i);
            ap_int<8> b = v0.range(8*i+7,8*i);
            C[i] += (int)(ap_int<16>(a*b));
        }
    }
    for (int s = 0; s < INP_NUM/ROUTE_NUM; s++) {
        router_pack_int r;
        for (int e = 0; e < ROUTE_NUM; e++) {
#pragma HLS UNROLL
            r.range(32*e+31,32*e) = C[s*ROUTE_NUM+e];
        }
        drain.write(r);
    }
}

void context_head_wise(hls::stream<int8_t> &score,
                       hls::stream<io_pack_int8> &v_stream,
                       hls::stream<router_pack_int> &drain, int seq_id)
{
#pragma HLS DATAFLOW
    hls::stream<io_pack_int8> score_bc;
#pragma HLS STREAM variable=score_bc depth=2
#pragma HLS BIND_STORAGE variable=score_bc type=fifo impl=srl
    ctx_token_gen(score, score_bc, seq_id);
    Mac_64_ctx(score_bc, v_stream, drain, seq_id);
}

void context_layer(hls::stream<int8_t> &score,
                   hls::stream<io_pack_int8> &v_stream,
                   hls::stream<router_pack_int> &drain,
                   int seq_id)
{
#pragma HLS DATAFLOW
    for (int h = 0; h < HEADS_PER_BANK; h++)
        context_head_wise(score, v_stream, drain, seq_id);
}

void requant_ctx(hls::stream<router_pack_int> &drain,
                 hls::stream<router_pack_int8> &out,
                 int layer_id, const float ctx_alpha[NUM_LAYER])
{
    int total_pkts = HEADS_PER_BANK * (INP_NUM/ROUTE_NUM);
    for (int pkt = 0; pkt < total_pkts; pkt++) {
        router_pack_int pk = drain.read();
        router_pack_int8 d = 0;
        for (int e = 0; e < ROUTE_NUM; e++) {
#pragma HLS PIPELINE II=1
            int acc = pk.range(32*e+31,32*e);
            float v = (float)acc * ctx_alpha[layer_id];
            if (v >  127.f) v =  127.f;
            if (v < -128.f) v = -128.f;
            d.range(8*e+7,8*e) = (int8_t)hls::round(v);
        }
        out.write(d);
    }
}

static void pack_ctx_channel(hls::stream<router_pack_int8> &ctx,
                             hls::stream<io_pack_int8,64> &out)
{
    const int io_packs = HEADS_PER_BANK * HEAD_LEN / INP_NUM;
    for (int pkt = 0; pkt < io_packs; pkt++) {
        io_pack_int8 packed = 0;
        for (int rp = 0; rp < INP_NUM / ROUTE_NUM; rp++) {
#pragma HLS PIPELINE II=1
            router_pack_int8 part = ctx.read();
            packed.range((rp + 1) * ROUTE_NUM * 8 - 1,
                         rp * ROUTE_NUM * 8) = part;
        }
        out.write(packed);
    }
}

// The projection expects heads from channel 0 before those from channel 1.
void merge_ctx_to_stream(hls::stream<router_pack_int8> &ctx0,
                          hls::stream<router_pack_int8> &ctx1,
                          hls::stream<io_pack_int8,64> &out)
{
    pack_ctx_channel(ctx0, out);
    pack_ctx_channel(ctx1, out);
}

void write_kv_apkv(io_pack_int8 *kv_addr,
                   io_pack_int8 current[HEADS_PER_BANK],
                   int layer_id, int seq_id)
{
    int bias = layer_id * KV_CACHE_SIZE;
    for (int h = 0; h < HEADS_PER_BANK; h++) {
#pragma HLS PIPELINE II=1
        kv_addr[bias + h * FULL_SEQ_NUM + seq_id] = current[h];
    }
}

// Adapted from LoopLynx attention_wrapper_new.
void attention_compute(
    hls::stream<io_pack_int8> &q_0, hls::stream<io_pack_int8> &q_1,
    hls::stream<io_pack_int8> &k_cur_0, hls::stream<io_pack_int8> &k_cur_1,
    hls::stream<io_pack_int8> &v_cur_0, hls::stream<io_pack_int8> &v_cur_1,
    io_pack_int8 *kv_addr_0, io_pack_int8 *kv_addr_1,
    io_pack_int8 *kv_addr_2, io_pack_int8 *kv_addr_3,
    hls::stream<io_pack_int8,64> &stream_to_mp,
    int layer_id, int seq_id)
{
#include "const_data/attn_alpha.txt"
#include "const_data/ctx_alpha.txt"

    // V can arrive several heads before the softmax scores. A depth of two can deadlock.
    hls::stream<io_pack_int8> k_0, k_1, v_0, v_1;
#pragma HLS STREAM variable=k_0 depth=2
#pragma HLS STREAM variable=k_1 depth=2
#pragma HLS STREAM variable=v_0 depth=8
#pragma HLS STREAM variable=v_1 depth=8
#pragma HLS BIND_STORAGE variable=k_0 type=fifo impl=srl
#pragma HLS BIND_STORAGE variable=k_1 type=fifo impl=srl
#pragma HLS BIND_STORAGE variable=v_0 type=fifo impl=srl
#pragma HLS BIND_STORAGE variable=v_1 type=fifo impl=srl

    hls::stream<int>   qk_0, qk_1;
#pragma HLS STREAM variable=qk_0 depth=2
#pragma HLS STREAM variable=qk_1 depth=2
#pragma HLS BIND_STORAGE variable=qk_0 type=fifo impl=srl
#pragma HLS BIND_STORAGE variable=qk_1 type=fifo impl=srl

    hls::stream<float> areq_0, areq_1;
#pragma HLS STREAM variable=areq_0 depth=2
#pragma HLS STREAM variable=areq_1 depth=2
#pragma HLS BIND_STORAGE variable=areq_0 type=fifo impl=srl
#pragma HLS BIND_STORAGE variable=areq_1 type=fifo impl=srl

    hls::stream<float> areq_0_even, areq_0_odd, areq_1_even, areq_1_odd;
#pragma HLS STREAM variable=areq_0_even depth=FULL_SEQ_NUM
#pragma HLS STREAM variable=areq_0_odd  depth=FULL_SEQ_NUM
#pragma HLS STREAM variable=areq_1_even depth=FULL_SEQ_NUM
#pragma HLS STREAM variable=areq_1_odd  depth=FULL_SEQ_NUM
#pragma HLS BIND_STORAGE variable=areq_0_even type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=areq_0_odd  type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=areq_1_even type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=areq_1_odd  type=fifo impl=bram

    hls::stream<int8_t> sfm_0_even, sfm_0_odd, sfm_1_even, sfm_1_odd;
#pragma HLS STREAM variable=sfm_0_even depth=FULL_SEQ_NUM
#pragma HLS STREAM variable=sfm_0_odd  depth=FULL_SEQ_NUM
#pragma HLS STREAM variable=sfm_1_even depth=FULL_SEQ_NUM
#pragma HLS STREAM variable=sfm_1_odd  depth=FULL_SEQ_NUM
#pragma HLS BIND_STORAGE variable=sfm_0_even type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=sfm_0_odd  type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=sfm_1_even type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=sfm_1_odd  type=fifo impl=bram

    hls::stream<int8_t> sfm_0, sfm_1;
#pragma HLS STREAM variable=sfm_0 depth=2
#pragma HLS STREAM variable=sfm_1 depth=2
#pragma HLS BIND_STORAGE variable=sfm_0 type=fifo impl=srl
#pragma HLS BIND_STORAGE variable=sfm_1 type=fifo impl=srl

    hls::stream<router_pack_int>   cdrain_0, cdrain_1;
#pragma HLS STREAM variable=cdrain_0 depth=32
#pragma HLS STREAM variable=cdrain_1 depth=32
#pragma HLS BIND_STORAGE variable=cdrain_0 type=fifo impl=srl
#pragma HLS BIND_STORAGE variable=cdrain_1 type=fifo impl=srl

    hls::stream<router_pack_int8> creq_0, creq_1;
#pragma HLS STREAM variable=creq_0 depth=32
// Buffer all of channel 1 while the merge drains channel 0.
#pragma HLS STREAM variable=creq_1 depth=32
#pragma HLS BIND_STORAGE variable=creq_0 type=fifo impl=srl
#pragma HLS BIND_STORAGE variable=creq_1 type=fifo impl=srl

    // Use direct calls in the dataflow region to avoid HLS 214-114.
#pragma HLS DATAFLOW
    load_kv_stream(kv_addr_0, k_cur_0, k_0, layer_id, seq_id);
    load_kv_stream(kv_addr_1, k_cur_1, k_1, layer_id, seq_id);
    load_kv_stream(kv_addr_2, v_cur_0, v_0, layer_id, seq_id);
    load_kv_stream(kv_addr_3, v_cur_1, v_1, layer_id, seq_id);
    attention_layer(q_0, k_0, qk_0, seq_id);
    attention_layer(q_1, k_1, qk_1, seq_id);
    requant_attn(qk_0, areq_0, seq_id, layer_id, attn_alpha);
    requant_attn(qk_1, areq_1, seq_id, layer_id, attn_alpha);
    split_softmax_heads(areq_0, areq_0_even, areq_0_odd, seq_id);
    split_softmax_heads(areq_1, areq_1_even, areq_1_odd, seq_id);
    softmax_lane<HEADS_PER_BANK / 2>(areq_0_even, sfm_0_even, layer_id, seq_id);
    softmax_lane<HEADS_PER_BANK / 2>(areq_0_odd, sfm_0_odd, layer_id, seq_id);
    softmax_lane<HEADS_PER_BANK / 2>(areq_1_even, sfm_1_even, layer_id, seq_id);
    softmax_lane<HEADS_PER_BANK / 2>(areq_1_odd, sfm_1_odd, layer_id, seq_id);
    merge_softmax_heads(sfm_0_even, sfm_0_odd, sfm_0, seq_id);
    merge_softmax_heads(sfm_1_even, sfm_1_odd, sfm_1, seq_id);
    context_layer(sfm_0, v_0, cdrain_0, seq_id);
    context_layer(sfm_1, v_1, cdrain_1, seq_id);
    requant_ctx(cdrain_0, creq_0, layer_id, ctx_alpha);
    requant_ctx(cdrain_1, creq_1, layer_id, ctx_alpha);
    merge_ctx_to_stream(creq_0, creq_1, stream_to_mp);
}

template <typename InputStream>
void mha_layer_pipeline(
    InputStream &stream_from_mp,
    hls::stream<io_pack_int8,64> &stream_to_mp,
    io_pack_int8 *kv_addr_0, io_pack_int8 *kv_addr_1,
    io_pack_int8 *kv_addr_2, io_pack_int8 *kv_addr_3,
    io_pack_int8 kw0[HEADS_PER_BANK], io_pack_int8 kw1[HEADS_PER_BANK],
    io_pack_int8 vw0[HEADS_PER_BANK], io_pack_int8 vw1[HEADS_PER_BANK],
    int layer_id, int seq_id)
{
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<io_pack_int8> q0,q1,kc0,kc1,vc0,vc1;
#pragma HLS STREAM variable=q0 depth=8
#pragma HLS STREAM variable=q1 depth=8
    // Buffer all current heads so QKV can finish while MP waits to read context.
#pragma HLS STREAM variable=kc0 depth=8
#pragma HLS STREAM variable=kc1 depth=8
#pragma HLS STREAM variable=vc0 depth=8
#pragma HLS STREAM variable=vc1 depth=8
    split_qkv_stream(stream_from_mp,q0,q1,kc0,kc1,vc0,vc1,
                     kw0,kw1,vw0,vw1);
    attention_compute(q0,q1,kc0,kc1,vc0,vc1,
                      kv_addr_0,kv_addr_1,kv_addr_2,kv_addr_3,
                      stream_to_mp,layer_id,seq_id);
}

extern "C" void u2pd_mha(
    int i_seq,
    io_pack_int8 *kv_addr_0,    // K cache, local heads 0..3
    io_pack_int8 *kv_addr_1,    // K cache, local heads 4..7
    io_pack_int8 *kv_addr_2,    // V cache, local heads 0..3
    io_pack_int8 *kv_addr_3,    // V cache, local heads 4..7
    hls::stream<router_pack_float,64> &stream_from_mp,
    hls::stream<io_pack_int8,64>      &stream_to_mp)
{
#pragma HLS interface m_axi port=kv_addr_0 offset=slave bundle=gmem0
#pragma HLS interface m_axi port=kv_addr_1 offset=slave bundle=gmem1
#pragma HLS interface m_axi port=kv_addr_2 offset=slave bundle=gmem2
#pragma HLS interface m_axi port=kv_addr_3 offset=slave bundle=gmem3

    io_pack_int8 kw0[HEADS_PER_BANK], kw1[HEADS_PER_BANK];
    io_pack_int8 vw0[HEADS_PER_BANK], vw1[HEADS_PER_BANK];
#pragma HLS BIND_STORAGE variable=kw0 type=ram_1p impl=bram
#pragma HLS BIND_STORAGE variable=kw1 type=ram_1p impl=bram
#pragma HLS BIND_STORAGE variable=vw0 type=ram_1p impl=bram
#pragma HLS BIND_STORAGE variable=vw1 type=ram_1p impl=bram

    for (int i_layer = 0; i_layer < NUM_LAYER; i_layer++) {
        mha_layer_pipeline(stream_from_mp,stream_to_mp,
                           kv_addr_0,kv_addr_1,kv_addr_2,kv_addr_3,
                           kw0,kw1,vw0,vw1,i_layer,i_seq);
        // Finish attention before writing the current token to the same HBM ports.
        write_kv_apkv(kv_addr_0,kw0,i_layer,i_seq);
        write_kv_apkv(kv_addr_1,kw1,i_layer,i_seq);
        write_kv_apkv(kv_addr_2,vw0,i_layer,i_seq);
        write_kv_apkv(kv_addr_3,vw1,i_layer,i_seq);
    }
}
