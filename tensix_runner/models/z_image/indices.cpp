// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

// Indices in the schedule and Fourier feature table fit in seven bits.
static uint32_t fp32_bits(uint32_t value) {
    if (value == 0) {
        return 0;
    }
    uint32_t significand = value << 17;
    uint32_t exponent = 133;
    while (significand < (1u << 23)) {
        significand <<= 1;
        --exponent;
    }
    return (exponent << 23) | (significand & 0x7fffffu);
}

void kernel_main() {
    constexpr uint32_t stick_bytes = 128;
    constexpr auto out_args = TensorAccessorArgs<0>();
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t last = get_arg_val<uint32_t>(1);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2), stick_bytes);
    const uint32_t scratch = get_write_ptr(0);
    auto* const row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    for (uint32_t page = first; page < last; ++page) {
        for (uint32_t lane = 0; lane < 32; ++lane) {
            row[lane] = fp32_bits(page * 32 + lane);
        }
        noc_async_write(scratch, out.get_noc_addr(page), stick_bytes);
        noc_async_write_barrier();
    }
}
