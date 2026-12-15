// SPDX-License-Identifier: Apache-2.0

// One-token software-emulation host for the full MP-MHA-LRG stream graph.
#include <cstring>
#include <exception>
#include <iostream>
#include <string>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"

static constexpr int SEQ_ID = 0;
static constexpr unsigned int WAIT_MS = 3600000;
static constexpr size_t HOST_BYTES = sizeof(float) * 1024 * 16;
static constexpr size_t MP_W_BYTES = 64ull * 589824;
static constexpr size_t MHA_KV_BYTES = 64ull * 8192 * 24;

static void print_states(xrt::run &mp, xrt::run &mha, xrt::run &lrg)
{
    std::cerr << "[sw_emu] States: MP=" << static_cast<int>(mp.state())
              << " MHA=" << static_cast<int>(mha.state())
              << " LRG=" << static_cast<int>(lrg.state()) << '\n';
}

int main(int argc, char **argv)
{
    const std::string xclbin = argc > 1 ? argv[1] : "_build/u2pd_single.sw_emu.xclbin";
    try {
        auto device = xrt::device(0);
        auto uuid = device.load_xclbin(xclbin);
        auto k_mp = xrt::kernel(device, uuid, "u2pd_mp:{u2pd_mp_1}");
        auto k_mha = xrt::kernel(device, uuid, "u2pd_mha:{u2pd_mha_1}");
        auto k_lrg = xrt::kernel(device, uuid, "u2pd_lrg:{u2pd_lrg_1}");

        auto mp_host = xrt::bo(device, HOST_BYTES, k_mp.group_id(1));
        xrt::bo mp_weights[8];
        for (int bank = 0; bank < 8; ++bank)
            mp_weights[bank] = xrt::bo(device, MP_W_BYTES, k_mp.group_id(3 + bank));
        xrt::bo kv_cache[4];
        for (int bank = 0; bank < 4; ++bank)
            kv_cache[bank] = xrt::bo(device, MHA_KV_BYTES, k_mha.group_id(1 + bank));
        auto lrg_host = xrt::bo(device, HOST_BYTES, k_lrg.group_id(1));

        std::memset(mp_host.map<void *>(), 0, HOST_BYTES);
        std::memset(lrg_host.map<void *>(), 0, HOST_BYTES);
        for (int bank = 0; bank < 8; ++bank)
            std::memset(mp_weights[bank].map<void *>(), 0, MP_W_BYTES);
        for (int bank = 0; bank < 4; ++bank)
            std::memset(kv_cache[bank].map<void *>(), 0, MHA_KV_BYTES);

        mp_host.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        lrg_host.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        for (int bank = 0; bank < 8; ++bank)
            mp_weights[bank].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        for (int bank = 0; bank < 4; ++bank)
            kv_cache[bank].sync(XCL_BO_SYNC_BO_TO_DEVICE);

        auto mp = xrt::run(k_mp);
        auto mha = xrt::run(k_mha);
        auto lrg = xrt::run(k_lrg);
        mp.set_arg(0, SEQ_ID);
        mp.set_arg(1, mp_host);
        mp.set_arg(2, -1);
        for (int bank = 0; bank < 8; ++bank)
            mp.set_arg(3 + bank, mp_weights[bank]);
        mha.set_arg(0, SEQ_ID);
        for (int bank = 0; bank < 4; ++bank)
            mha.set_arg(1 + bank, kv_cache[bank]);
        lrg.set_arg(0, SEQ_ID);
        lrg.set_arg(1, lrg_host);
        lrg.set_arg(2, -1);

        std::cout << "[sw_emu] Running one complete token at seq=0: LRG, MP, MHA"
                  << std::endl;
        lrg.start();
        mp.start();
        mha.start();

        auto mha_state = mha.wait(WAIT_MS);
        if (mha_state != ERT_CMD_STATE_COMPLETED) {
            std::cerr << "[sw_emu] MHA did not complete within " << WAIT_MS << " ms\n";
            print_states(mp, mha, lrg);
            return 2;
        }
        auto mp_state = mp.wait(WAIT_MS);
        auto lrg_state = lrg.wait(WAIT_MS);
        if (mp_state != ERT_CMD_STATE_COMPLETED ||
            lrg_state != ERT_CMD_STATE_COMPLETED) {
            std::cerr << "[sw_emu] MP or LRG did not complete\n";
            print_states(mp, mha, lrg);
            return 2;
        }
        std::cout << "[sw_emu] All three kernels completed" << std::endl;
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "[sw_emu] " << e.what() << '\n';
        return 1;
    }
}
