// SPDX-License-Identifier: Apache-2.0

// Usage: ./host_u2pd_single [xclbin] [prefill_len=768] [n_decode=256]

#include <iostream>
#include <iomanip>
#include <chrono>
#include <cstring>
#include <string>
#include <cstdlib>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"

static constexpr int  NUM_LAYER      = 24;
static constexpr int  FULL_INP_LEN   = 1024;
static constexpr int  FULL_SEQ_NUM   = 1024;
static constexpr int  WARMUP_SEQ     = 0;
static constexpr int  INP_NUM        = 64;
static constexpr int  PROCESSOR      = 8;

static constexpr size_t IO_PACK_BYTES = INP_NUM;

static constexpr int WEIGHT_SIZE_TOTAL = 589824;
static constexpr size_t MP_W_BYTES    = IO_PACK_BYTES * WEIGHT_SIZE_TOTAL;  // 36 MiB per bank

static constexpr int KV_CACHE_SIZE    = 8192;
static constexpr size_t MHA_KV_BYTES  = IO_PACK_BYTES * KV_CACHE_SIZE * NUM_LAYER;  // 12 MiB per bank

static constexpr size_t HOST_BYTES    = sizeof(float) * FULL_INP_LEN * 16;

static const char *DEFAULT_XCLBIN = "../_build/u2pd_single.xclbin";

static inline double ms(double s) { return s * 1000.0; }

static void print_stat(const char *tag, int n, double secs)
{
    std::cout << std::fixed << std::setprecision(3)
              << "[" << tag << "] "
              << "tokens=" << n
              << "  time=" << secs << " s"
              << "  throughput=" << (n / secs) << " tok/s"
              << "  latency=" << ms(secs / n) << " ms/tok\n";
}

static bool wait_warmup(xrt::run &mp, xrt::run &mha, xrt::run &lrg)
{
    constexpr unsigned int timeout_ms = 10000;
    auto mha_state = mha.wait(timeout_ms);
    if (mha_state != ERT_CMD_STATE_COMPLETED) {
        std::cerr << "[host] Warm-up MHA wait result="
                  << static_cast<int>(mha_state) << " after " << timeout_ms
                  << " ms. State snapshots: MP="
                  << static_cast<int>(mp.state()) << " MHA="
                  << static_cast<int>(mha.state()) << " LRG="
                  << static_cast<int>(lrg.state()) << "\n"
                  << "[host] XRT state 1=NEW, 3=RUNNING, 4=COMPLETED; "
                  << "NEW snapshots do not identify the stalled stream. "
                  << "Reset the device before retrying.\n";
        return false;
    }
    auto mp_state = mp.wait(timeout_ms);
    auto lrg_state = lrg.wait(timeout_ms);
    if (mp_state != ERT_CMD_STATE_COMPLETED ||
        lrg_state != ERT_CMD_STATE_COMPLETED) {
        std::cerr << "[host] Warm-up completion mismatch: MP="
                  << static_cast<int>(mp.state()) << " MHA="
                  << static_cast<int>(mha.state()) << " LRG="
                  << static_cast<int>(lrg.state()) << "\n";
        return false;
    }
    return true;
}

int main(int argc, char **argv)
{
    std::string xclbin_path = (argc >= 2) ? argv[1] : DEFAULT_XCLBIN;
    int prefill_len = (argc >= 3) ? std::atoi(argv[2]) : 768;
    int n_decode    = (argc >= 4) ? std::atoi(argv[3]) : 256;

    if (prefill_len <= 0 || n_decode <= 0 ||
        prefill_len + n_decode > FULL_SEQ_NUM) {
        std::cerr << "Invalid sequence range: require prefill_len > 0, "
                  << "n_decode > 0, and prefill_len + n_decode <= "
                  << FULL_SEQ_NUM << "\n";
        return 1;
    }

    std::cout << "U2PD | GPT-2 345M | single-node | U55C\n";
    std::cout << "  xclbin      : " << xclbin_path << "\n";
    std::cout << "  prefill_len : " << prefill_len << "\n";
    std::cout << "  n_decode    : " << n_decode << "\n";
    std::cout << "  warmup_seq  : " << WARMUP_SEQ << "\n";
    std::cout << "  MP W_BYTES  : " << MP_W_BYTES / (1024*1024) << " MB/bank × 8\n";

    auto device = xrt::device(0);
    auto uuid   = device.load_xclbin(xclbin_path);
    std::cout << "[host] xclbin loaded\n";

    xrt::kernel k_mp  = xrt::kernel(device, uuid, "u2pd_mp:{u2pd_mp_1}");
    xrt::kernel k_mha = xrt::kernel(device, uuid, "u2pd_mha:{u2pd_mha_1}");
    xrt::kernel k_lrg = xrt::kernel(device, uuid, "u2pd_lrg:{u2pd_lrg_1}");

    xrt::bo mp_host_bo = xrt::bo(device, HOST_BYTES, k_mp.group_id(1));
    xrt::bo mp_w_bo[8];
    for (int b = 0; b < 8; b++)
        mp_w_bo[b] = xrt::bo(device, MP_W_BYTES, k_mp.group_id(3 + b));

    xrt::bo mha_kv_bo[4];
    for (int b = 0; b < 4; b++)
        mha_kv_bo[b] = xrt::bo(device, MHA_KV_BYTES, k_mha.group_id(1 + b));

    xrt::bo lrg_host_bo = xrt::bo(device, HOST_BYTES, k_lrg.group_id(1));

    std::cout << "[host] Buffers allocated\n";

    // The timing run uses zero-filled weights and activations.
    memset(mp_host_bo.map<void*>(),  0, HOST_BYTES);
    memset(lrg_host_bo.map<void*>(), 0, HOST_BYTES);
    for (int b = 0; b < 8; b++)
        memset(mp_w_bo[b].map<void*>(), 0, MP_W_BYTES);
    for (int b = 0; b < 4; b++)
        memset(mha_kv_bo[b].map<void*>(), 0, MHA_KV_BYTES);

    std::cout << "[host] Syncing to device...\n";
    mp_host_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    lrg_host_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    for (int b = 0; b < 8; b++) mp_w_bo[b].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    for (int b = 0; b < 4; b++) mha_kv_bo[b].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    std::cout << "[host] Sync done\n";

    xrt::run run_mp  = xrt::run(k_mp);
    xrt::run run_mha = xrt::run(k_mha);
    xrt::run run_lrg = xrt::run(k_lrg);

    // A layer index of -1 skips parameter loading.
    run_mp.set_arg(1,  mp_host_bo);
    run_mp.set_arg(2,  -1);
    for (int b = 0; b < 8; b++)
        run_mp.set_arg(3 + b, mp_w_bo[b]);

    for (int b = 0; b < 4; b++)
        run_mha.set_arg(1 + b, mha_kv_bo[b]);

    run_lrg.set_arg(1, lrg_host_bo);
    run_lrg.set_arg(2, -1);

    std::cout << "[host] Warm-up (seq=" << WARMUP_SEQ << ")...\n";
    run_mp.set_arg(0, WARMUP_SEQ);
    run_mha.set_arg(0, WARMUP_SEQ);
    run_lrg.set_arg(0, WARMUP_SEQ);
    run_lrg.start(); run_mp.start(); run_mha.start();
    if (!wait_warmup(run_mp, run_mha, run_lrg)) return 2;

    std::cout << "[host] Prefill (len=" << prefill_len << ")\n";
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int j = 0; j < prefill_len; j++) {
        run_mp.set_arg(0, j);
        run_mha.set_arg(0, j);
        run_lrg.set_arg(0, j);
        run_lrg.start(); run_mp.start(); run_mha.start();
        run_mha.wait(); run_mp.wait(); run_lrg.wait();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double pf_secs = std::chrono::duration<double>(t1 - t0).count();
    print_stat("prefill", prefill_len, pf_secs);

    std::cout << "[host] Decode (n=" << n_decode << ")\n";
    auto t2 = std::chrono::high_resolution_clock::now();
    for (int j = 0; j < n_decode; j++) {
        int seq_id = prefill_len + j;
        run_mp.set_arg(0, seq_id);
        run_mha.set_arg(0, seq_id);
        run_lrg.set_arg(0, seq_id);
        run_lrg.start(); run_mp.start(); run_mha.start();
        run_mha.wait(); run_mp.wait(); run_lrg.wait();
    }
    auto t3 = std::chrono::high_resolution_clock::now();
    double dec_secs = std::chrono::duration<double>(t3 - t2).count();
    print_stat("decode ", n_decode, dec_secs);

    std::cout << "\nSummary\n" << std::fixed << std::setprecision(2);
    std::cout << "Prefill throughput : " << (prefill_len / pf_secs) << " tok/s\n";
    std::cout << "Decode  throughput : " << (n_decode   / dec_secs) << " tok/s\n";
    std::cout << "Decode  latency    : " << ms(dec_secs / n_decode) << " ms/tok\n";
    return 0;
}
