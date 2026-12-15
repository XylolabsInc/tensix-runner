// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

struct Counter {
    uint32_t a, b, c, d;
};

static Counter philox(uint32_t index, uint32_t seed) {
    Counter word{index, 0, 0, 0};
    uint32_t key0 = seed;
    uint32_t key1 = 0;
    for (uint32_t round = 0; round < 10; ++round) {
        const uint64_t ac = uint64_t{word.a} * 0xd2511f53u;
        const uint64_t bd = uint64_t{word.c} * 0xcd9e8d57u;
        word = {
            static_cast<uint32_t>(bd >> 32) ^ word.b ^ key0,
            static_cast<uint32_t>(bd),
            static_cast<uint32_t>(ac >> 32) ^ word.d ^ key1,
            static_cast<uint32_t>(ac),
        };
        key0 += 0x9e3779b9u;
        key1 += 0xbb67ae85u;
    }
    return word;
}

// IEEE float32 bits for the odd integer ((word >> 9) * 2 + 1) divided by 2^24.
static uint32_t uniform_bits(uint32_t word) {
    uint32_t significand = ((word >> 9) << 1) | 1u;
    uint32_t exponent = 126;
    while (significand < (1u << 23)) {
        significand <<= 1;
        --exponent;
    }
    return (exponent << 23) | (significand & 0x7fffffu);
}

void kernel_main() {
    constexpr bool uniforms = get_compile_time_arg_val(0);
    constexpr uint32_t stick_bytes = 128;
    constexpr auto out_args = TensorAccessorArgs<1>();
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t last = get_arg_val<uint32_t>(1);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2), stick_bytes);
    const uint32_t seed = get_arg_val<uint32_t>(3);
    const uint32_t counter = get_arg_val<uint32_t>(4);
    const uint32_t sticks = get_arg_val<uint32_t>(5);
    const uint32_t scratch = get_write_ptr(0);
    auto* const radius = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    auto* const angle = radius + 32;

    for (uint32_t page = first; page < last; ++page) {
        if constexpr (uniforms) {
            for (uint32_t pair = 0; pair < 32; pair += 2) {
                const Counter word = philox(counter + page * 16 + pair / 2, seed);
                radius[pair] = uniform_bits(word.a);
                angle[pair] = uniform_bits(word.b);
                radius[pair + 1] = uniform_bits(word.c);
                angle[pair + 1] = uniform_bits(word.d);
            }
            noc_async_write(scratch + stick_bytes, out.get_noc_addr(page + sticks), stick_bytes);
        } else {
            for (uint32_t lane = 0; lane < 32; lane += 4) {
                const Counter word = philox(counter + page * 8 + lane / 4, seed);
                radius[lane] = word.a;
                radius[lane + 1] = word.b;
                radius[lane + 2] = word.c;
                radius[lane + 3] = word.d;
            }
        }
        noc_async_write(scratch, out.get_noc_addr(page), stick_bytes);
        noc_async_write_barrier();
    }
}
