// SPDX-License-Identifier: Apache-2.0

#include <cstring>
#include <exception>
#include <iostream>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"

static constexpr size_t HOST_BYTES = sizeof(float) * 1024 * 16;
static constexpr size_t MP_W_BYTES = 64ull * 589824;
static constexpr unsigned int TIMEOUT_MS = 10000;

static bool completed(xrt::run &run, const char *name)
{
    auto result = run.wait(TIMEOUT_MS);
    std::cout << "[smoke] " << name << " load branch: wait="
              << static_cast<int>(result) << " (4=COMPLETED, 8=TIMEOUT)\n";
    return result == ERT_CMD_STATE_COMPLETED;
}

int main()
{
    try {
        auto device = xrt::device(0);
        auto uuid = device.load_xclbin("../_build/u2pd_single.xclbin");

        auto k_lrg = xrt::kernel(device, uuid, "u2pd_lrg:{u2pd_lrg_1}");
        auto lrg_host = xrt::bo(device, HOST_BYTES, k_lrg.group_id(1));
        std::memset(lrg_host.map<void *>(), 0, HOST_BYTES);
        lrg_host.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        auto lrg = xrt::run(k_lrg);
        lrg.set_arg(0, 0);
        lrg.set_arg(1, lrg_host);
        lrg.set_arg(2, 0);
        lrg.start();
        if (!completed(lrg, "LRG")) return 2;

        auto k_mp = xrt::kernel(device, uuid, "u2pd_mp:{u2pd_mp_1}");
        auto mp_host = xrt::bo(device, HOST_BYTES, k_mp.group_id(1));
        xrt::bo mp_weights[8];
        for (int bank = 0; bank < 8; ++bank)
            mp_weights[bank] = xrt::bo(device, MP_W_BYTES, k_mp.group_id(3 + bank));
        std::memset(mp_host.map<void *>(), 0, HOST_BYTES);
        mp_host.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        auto mp = xrt::run(k_mp);
        mp.set_arg(0, 0);
        mp.set_arg(1, mp_host);
        mp.set_arg(2, 24);
        for (int bank = 0; bank < 8; ++bank)
            mp.set_arg(3 + bank, mp_weights[bank]);
        mp.start();
        if (!completed(mp, "MP")) return 2;

        std::cout << "[smoke] MP and LRG control/memory paths completed; MHA and streams were not tested.\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "[smoke] " << e.what() << "\n";
        return 1;
    }
}
