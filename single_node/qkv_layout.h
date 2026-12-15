// SPDX-License-Identifier: Apache-2.0
// Modified for U2PD from TeraFly / LoopLynx. See NOTICE.

#pragma once

// QKV weight rows are stored head by head: Q_h, K_h, V_h. Each row is
// one group of eight outputs, with 16 input tiles per row in each HBM bank.
namespace u2pd_layout {
constexpr int kHeads = 16;
constexpr int kRowsPerHead = 8;
constexpr int kRowsPerHeadTriplet = 3 * kRowsPerHead;
constexpr int kRowsPerProjection = kHeads * kRowsPerHead;
constexpr int kQkvRows = 3 * kRowsPerProjection;

constexpr int qkv_logical_row(int physical_row) {
    return ((physical_row % kRowsPerHeadTriplet) / kRowsPerHead)
               * kRowsPerProjection
           + (physical_row / kRowsPerHeadTriplet) * kRowsPerHead
           + (physical_row % kRowsPerHead);
}
} // namespace u2pd_layout
