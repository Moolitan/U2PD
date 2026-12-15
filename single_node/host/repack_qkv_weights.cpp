// SPDX-License-Identifier: Apache-2.0

// Convert one LoopLynx/U2PD weight bank from [Q all, K all, V all]
// to [Q_h, K_h, V_h] for each head. Other projections are unchanged.
#include "../qkv_layout.h"

#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

namespace {
constexpr int kLayers = 24;
constexpr int kPacksPerLayer = 24576;
constexpr int kQkvCols = 16;
constexpr int kPackBytes = 64;
constexpr size_t kBankBytes = static_cast<size_t>(kLayers) *
                              kPacksPerLayer * kPackBytes;
static_assert(u2pd_layout::kQkvRows * kQkvCols == 6144,
              "QKV weight span changed");
}

int main(int argc, char **argv) {
    if (argc != 3 || std::strcmp(argv[1], argv[2]) == 0) {
        std::cerr << "Usage: repack_qkv_weights input_bank.bin output_bank.bin\n";
        return 1;
    }

    std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
    if (!input || input.tellg() != static_cast<std::streamoff>(kBankBytes)) {
        std::cerr << "Input must be one packed weight bank of "
                  << kBankBytes << " bytes\n";
        return 1;
    }
    input.seekg(0);
    std::vector<char> source(kBankBytes), result(kBankBytes);
    if (!input.read(source.data(), kBankBytes)) {
        std::cerr << "Failed to read input bank\n";
        return 1;
    }
    result = source;

    for (int layer = 0; layer < kLayers; ++layer) {
        const size_t layer_base = static_cast<size_t>(layer) *
                                  kPacksPerLayer * kPackBytes;
        for (int physical_row = 0; physical_row < u2pd_layout::kQkvRows;
             ++physical_row) {
            const int logical_row = u2pd_layout::qkv_logical_row(physical_row);
            const size_t dst = layer_base + static_cast<size_t>(physical_row) *
                                            kQkvCols * kPackBytes;
            const size_t src = layer_base + static_cast<size_t>(logical_row) *
                                            kQkvCols * kPackBytes;
            std::memcpy(result.data() + dst, source.data() + src,
                        kQkvCols * kPackBytes);
        }
    }

    std::ofstream output(argv[2], std::ios::binary | std::ios::trunc);
    if (!output || !output.write(result.data(), kBankBytes)) {
        std::cerr << "Failed to write output bank\n";
        return 1;
    }
    return 0;
}
