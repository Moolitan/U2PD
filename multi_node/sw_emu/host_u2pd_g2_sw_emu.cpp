// SPDX-License-Identifier: Apache-2.0

// One-token software emulation of both U2PD model-parallel nodes (six CUs).
#include <cstring>
#include <exception>
#include <iostream>
#include <string>
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"

static constexpr int NODES = 2;
static constexpr size_t HOST_BYTES = sizeof(float) * 1024 * 16;
static constexpr size_t MP_W_BYTES = 64ull * 294912;
static constexpr size_t KV_BYTES = 64ull * 4096 * 24;
static constexpr unsigned int WAIT_MS = 3600000;

int main(int argc, char **argv)
{
    const std::string xclbin = argc > 1 ? argv[1]
        : "_build/u2pd_multi.sw_emu.xclbin";
    try {
        xrt::device device(0);
        auto uuid = device.load_xclbin(xclbin);
        xrt::kernel kmp[NODES] = {
            xrt::kernel(device, uuid, "u2pd_mp:{u2pd_mp_1}"),
            xrt::kernel(device, uuid, "u2pd_mp:{u2pd_mp_2}")};
        xrt::kernel kmha[NODES] = {
            xrt::kernel(device, uuid, "u2pd_mha:{u2pd_mha_1}"),
            xrt::kernel(device, uuid, "u2pd_mha:{u2pd_mha_2}")};
        xrt::kernel klrg[NODES] = {
            xrt::kernel(device, uuid, "u2pd_lrg:{u2pd_lrg_1}"),
            xrt::kernel(device, uuid, "u2pd_lrg:{u2pd_lrg_2}")};
        xrt::bo mp_host[NODES], lrg_host[NODES], weight[NODES][8], kv[NODES][4];
        for (int n = 0; n < NODES; n++) {
            mp_host[n] = xrt::bo(device, HOST_BYTES, kmp[n].group_id(1));
            lrg_host[n] = xrt::bo(device, HOST_BYTES, klrg[n].group_id(1));
            std::memset(mp_host[n].map<void *>(), 0, HOST_BYTES);
            std::memset(lrg_host[n].map<void *>(), 0, HOST_BYTES);
            for (int b = 0; b < 8; b++) {
                weight[n][b] = xrt::bo(device, MP_W_BYTES, kmp[n].group_id(3+b));
                std::memset(weight[n][b].map<void *>(), 0, MP_W_BYTES);
            }
            for (int b = 0; b < 4; b++) {
                kv[n][b] = xrt::bo(device, KV_BYTES, kmha[n].group_id(1+b));
                std::memset(kv[n][b].map<void *>(), 0, KV_BYTES);
            }
            mp_host[n].sync(XCL_BO_SYNC_BO_TO_DEVICE);
            lrg_host[n].sync(XCL_BO_SYNC_BO_TO_DEVICE);
            for (int b = 0; b < 8; b++) weight[n][b].sync(XCL_BO_SYNC_BO_TO_DEVICE);
            for (int b = 0; b < 4; b++) kv[n][b].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }

        xrt::run mp[NODES] = {xrt::run(kmp[0]), xrt::run(kmp[1])};
        xrt::run mha[NODES] = {xrt::run(kmha[0]), xrt::run(kmha[1])};
        xrt::run lrg[NODES] = {xrt::run(klrg[0]), xrt::run(klrg[1])};
        for (int n = 0; n < NODES; n++) {
            mp[n].set_arg(0, 0);
            mp[n].set_arg(1, mp_host[n]);
            mp[n].set_arg(2, -1);
            for (int b = 0; b < 8; b++) mp[n].set_arg(3+b, weight[n][b]);
            mp[n].set_arg(17, n);
            mha[n].set_arg(0, 0);
            for (int b = 0; b < 4; b++) mha[n].set_arg(1+b, kv[n][b]);
            lrg[n].set_arg(0, 0);
            lrg[n].set_arg(1, lrg_host[n]);
            lrg[n].set_arg(2, -1);
            lrg[n].set_arg(9, n);
        }
        std::cout << "[sw_emu] Running one token at seq=0 on six CUs" << std::endl;
        for (int n = 0; n < NODES; n++) lrg[n].start();
        for (int n = 0; n < NODES; n++) mp[n].start();
        for (int n = 0; n < NODES; n++) mha[n].start();

        bool done = true;
        for (int n = 0; n < NODES; n++)
            done &= mha[n].wait(WAIT_MS) == ERT_CMD_STATE_COMPLETED;
        for (int n = 0; n < NODES; n++)
            done &= mp[n].wait(WAIT_MS) == ERT_CMD_STATE_COMPLETED;
        for (int n = 0; n < NODES; n++)
            done &= lrg[n].wait(WAIT_MS) == ERT_CMD_STATE_COMPLETED;
        if (!done) {
            for (int n = 0; n < NODES; n++)
                std::cerr << "[sw_emu] node" << n
                          << " MP=" << int(mp[n].state())
                          << " MHA=" << int(mha[n].state())
                          << " LRG=" << int(lrg[n].state()) << '\n';
            return 2;
        }
        std::cout << "[sw_emu] All six CUs completed" << std::endl;
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "[sw_emu] " << e.what() << '\n';
        return 1;
    }
}
