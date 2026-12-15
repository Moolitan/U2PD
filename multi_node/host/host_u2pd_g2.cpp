// SPDX-License-Identifier: Apache-2.0

// Usage: ./host_u2pd_multi [xclbin] [prefill_len=768] [n_decode=256]
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"

static constexpr int NODES = 2;
static constexpr int NUM_LAYER = 24;
static constexpr int FULL_SEQ_NUM = 1024;
static constexpr int WARMUP_SEQ = 0;
static constexpr size_t HOST_BYTES = sizeof(float) * 1024 * 16;
static constexpr size_t MP_W_BYTES = 64ull * 294912;
static constexpr size_t MHA_KV_BYTES = 64ull * 4096 * NUM_LAYER;

static void print_stat(const char *name, int n, double seconds)
{
    std::cout << std::fixed << std::setprecision(3)
              << "[" << name << "] tokens=" << n
              << "  time=" << seconds << " s"
              << "  throughput=" << n / seconds << " tok/s"
              << "  latency=" << 1000.0 * seconds / n << " ms/tok\n";
}

static bool wait_all(xrt::run (&mp)[NODES], xrt::run (&mha)[NODES],
                     xrt::run (&lrg)[NODES], unsigned int timeout_ms)
{
    bool completed = true;
    for (int n = 0; n < NODES; n++)
        completed &= mha[n].wait(timeout_ms) == ERT_CMD_STATE_COMPLETED;
    for (int n = 0; n < NODES; n++)
        completed &= mp[n].wait(timeout_ms) == ERT_CMD_STATE_COMPLETED;
    for (int n = 0; n < NODES; n++)
        completed &= lrg[n].wait(timeout_ms) == ERT_CMD_STATE_COMPLETED;
    if (!completed) {
        std::cerr << "[host] Token did not complete. CU states:";
        for (int n = 0; n < NODES; n++)
            std::cerr << " node" << n << " MP=" << int(mp[n].state())
                      << " MHA=" << int(mha[n].state())
                      << " LRG=" << int(lrg[n].state());
        std::cerr << "\nTimed-out commands can remain outstanding. Reload a known-good "
                     "xclbin before interpreting another launch smoke.\n";
    }
    return completed;
}

int main(int argc, char **argv)
{
    const std::string xclbin = argc > 1 ? argv[1] : "../_build/u2pd_multi.xclbin";
    const int prefill_len = argc > 2 ? std::atoi(argv[2]) : 768;
    const int n_decode = argc > 3 ? std::atoi(argv[3]) : 256;
    if (prefill_len <= 0 || n_decode <= 0 ||
        prefill_len + n_decode > FULL_SEQ_NUM) {
        std::cerr << "Require prefill_len > 0, n_decode > 0, and sum <= 1024\n";
        return 1;
    }

    std::cout << "U2PD | GPT-2 345M | 2 nodes | U55C\n"
              << "  xclbin      : " << xclbin << '\n'
              << "  prefill_len : " << prefill_len << '\n'
              << "  n_decode    : " << n_decode << '\n'
              << "  warmup_seq  : " << WARMUP_SEQ << '\n'
              << "  MP W_BYTES  : " << MP_W_BYTES / (1024 * 1024)
              << " MB/bank x 8 x 2 nodes\n";

    auto device = xrt::device(0);
    auto uuid = device.load_xclbin(xclbin);
    xrt::kernel k_mp[NODES] = {
        xrt::kernel(device, uuid, "u2pd_mp:{u2pd_mp_1}"),
        xrt::kernel(device, uuid, "u2pd_mp:{u2pd_mp_2}")};
    xrt::kernel k_mha[NODES] = {
        xrt::kernel(device, uuid, "u2pd_mha:{u2pd_mha_1}"),
        xrt::kernel(device, uuid, "u2pd_mha:{u2pd_mha_2}")};
    xrt::kernel k_lrg[NODES] = {
        xrt::kernel(device, uuid, "u2pd_lrg:{u2pd_lrg_1}"),
        xrt::kernel(device, uuid, "u2pd_lrg:{u2pd_lrg_2}")};

    xrt::bo mp_host[NODES], lrg_host[NODES];
    xrt::bo weights[NODES][8], kv[NODES][4];
    for (int n = 0; n < NODES; n++) {
        mp_host[n] = xrt::bo(device, HOST_BYTES, k_mp[n].group_id(1));
        lrg_host[n] = xrt::bo(device, HOST_BYTES, k_lrg[n].group_id(1));
        std::memset(mp_host[n].map<void *>(), 0, HOST_BYTES);
        std::memset(lrg_host[n].map<void *>(), 0, HOST_BYTES);
        for (int b = 0; b < 8; b++) {
            weights[n][b] = xrt::bo(device, MP_W_BYTES, k_mp[n].group_id(3 + b));
            std::memset(weights[n][b].map<void *>(), 0, MP_W_BYTES);
        }
        for (int b = 0; b < 4; b++) {
            kv[n][b] = xrt::bo(device, MHA_KV_BYTES, k_mha[n].group_id(1 + b));
            std::memset(kv[n][b].map<void *>(), 0, MHA_KV_BYTES);
        }
    }
    std::cout << "[host] Buffers allocated; syncing to device...\n";
    for (int n = 0; n < NODES; n++) {
        mp_host[n].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        lrg_host[n].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        for (int b = 0; b < 8; b++) weights[n][b].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        for (int b = 0; b < 4; b++) kv[n][b].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    std::cout << "[host] Sync done\n";

    xrt::run mp[NODES] = {xrt::run(k_mp[0]), xrt::run(k_mp[1])};
    xrt::run mha[NODES] = {xrt::run(k_mha[0]), xrt::run(k_mha[1])};
    xrt::run lrg[NODES] = {xrt::run(k_lrg[0]), xrt::run(k_lrg[1])};
    for (int n = 0; n < NODES; n++) {
        mp[n].set_arg(1, mp_host[n]);
        mp[n].set_arg(2, -1);
        for (int b = 0; b < 8; b++) mp[n].set_arg(3 + b, weights[n][b]);
        mp[n].set_arg(17, n);
        for (int b = 0; b < 4; b++) mha[n].set_arg(1 + b, kv[n][b]);
        lrg[n].set_arg(1, lrg_host[n]);
        lrg[n].set_arg(2, -1);
        lrg[n].set_arg(9, n);
    }

    const char *launch_smoke = std::getenv("U2PD_LAUNCH_SMOKE");
    if (launch_smoke) {
        std::cout << "[host] Launch smoke: MP/LRG load branches, no streams\n";
        for (int n = 0; n < NODES; n++) {
            mp[n].set_arg(0, 0);
            mp[n].set_arg(2, 0);
            lrg[n].set_arg(0, 0);
            lrg[n].set_arg(2, 0);
        }
        if (std::strcmp(launch_smoke, "lrg0") == 0) {
            lrg[0].start();
            auto state = lrg[0].wait(5000);
            std::cout << "[host] node0 LRG=" << int(state) << '\n';
            return state == ERT_CMD_STATE_COMPLETED ? 0 : 2;
        }
        if (std::strcmp(launch_smoke, "mp0") == 0) {
            mp[0].start();
            auto state = mp[0].wait(5000);
            std::cout << "[host] node0 MP=" << int(state) << '\n';
            return state == ERT_CMD_STATE_COMPLETED ? 0 : 2;
        }
        for (int n = 0; n < NODES; n++) lrg[n].start();
        for (int n = 0; n < NODES; n++) mp[n].start();
        bool passed = true;
        for (int n = 0; n < NODES; n++) {
            auto lrg_state = lrg[n].wait(5000);
            auto mp_state = mp[n].wait(5000);
            std::cout << "[host] node" << n << " LRG=" << int(lrg_state)
                      << " MP=" << int(mp_state) << '\n';
            passed &= lrg_state == ERT_CMD_STATE_COMPLETED &&
                      mp_state == ERT_CMD_STATE_COMPLETED;
        }
        return passed ? 0 : 2;
    }

    auto launch = [&](int seq) {
        for (int n = 0; n < NODES; n++) {
            mp[n].set_arg(0, seq);
            mha[n].set_arg(0, seq);
            lrg[n].set_arg(0, seq);
        }
        for (int n = 0; n < NODES; n++) lrg[n].start();
        for (int n = 0; n < NODES; n++) mp[n].start();
        for (int n = 0; n < NODES; n++) mha[n].start();
    };

    std::cout << "[host] Warm-up (seq=0)...\n";
    launch(WARMUP_SEQ);
    if (!wait_all(mp, mha, lrg, 10000)) return 2;

    std::cout << "[host] Prefill (len=" << prefill_len << ")\n";
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int seq = 0; seq < prefill_len; seq++) {
        launch(seq);
        if (!wait_all(mp, mha, lrg, 10000)) return 2;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    const double pf = std::chrono::duration<double>(t1 - t0).count();
    print_stat("prefill", prefill_len, pf);

    std::cout << "[host] Decode (n=" << n_decode << ")\n";
    auto t2 = std::chrono::high_resolution_clock::now();
    for (int seq = prefill_len; seq < prefill_len + n_decode; seq++) {
        launch(seq);
        if (!wait_all(mp, mha, lrg, 10000)) return 2;
    }
    auto t3 = std::chrono::high_resolution_clock::now();
    const double dec = std::chrono::duration<double>(t3 - t2).count();
    print_stat("decode ", n_decode, dec);
    std::cout << "\nSummary\n" << std::fixed << std::setprecision(2)
              << "Prefill throughput : " << prefill_len / pf << " tok/s\n"
              << "Decode  throughput : " << n_decode / dec << " tok/s\n"
              << "Decode  latency    : " << 1000.0 * dec / n_decode << " ms/tok\n";
    return 0;
}
