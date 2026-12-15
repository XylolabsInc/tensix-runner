// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static uint32_t round_shift_even(uint32_t value, uint32_t shift) {
    const uint32_t half = 1u << (shift - 1);
    return (value + half - 1 + ((value >> shift) & 1u)) >> shift;
}

static uint8_t rgb_byte(uint16_t bf16) {
    const bool negative = (bf16 & 0x8000u) != 0;
    const uint32_t magnitude = bf16 & 0x7fffu;
    if (magnitude > 0x7f80u) {
        return 0;
    }
    if (magnitude >= 0x3f80u) {
        return negative ? 0 : 255;
    }

    // In [-1,1], division by two preserves BF16 except at subnormals, which
    // round to 0.5 when added to 0.5. Values too small for these fixed-point
    // units also round to 0.5. The remaining sums are exact in units of 2^-20.
    const uint32_t exponent = magnitude >> 7;
    constexpr uint32_t half = 1u << 19;
    const uint32_t delta = exponent < 115 ? 0 : (128 + (magnitude & 127)) << (exponent - 115);
    const uint32_t sum = negative ? half - delta : half + delta;
    const uint32_t bf16_shift = 24 - __builtin_clz(sum);
    const uint32_t denormalized = round_shift_even(sum, bf16_shift) << bf16_shift;
    // The product of a BF16 significand and 255 is exact in FP32.
    return round_shift_even(denormalized * 255, 20);
}

void kernel_main() {
    constexpr uint32_t channels = get_compile_time_arg_val(0);
    constexpr auto rgb_args = TensorAccessorArgs<1>();
    constexpr auto out_args = TensorAccessorArgs<rgb_args.next_compile_time_args_offset()>();
    constexpr uint32_t tile_bytes = 2048;
    constexpr uint32_t page_bytes = 32 * channels;
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t last = get_arg_val<uint32_t>(1);
    const auto rgb = TensorAccessor(rgb_args, get_arg_val<uint32_t>(2), tile_bytes);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(3), page_bytes);
    const uint32_t tile = get_write_ptr(0);
    const uint32_t page = tile + tile_bytes;
    const auto* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile);
    auto* dst = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(page);

    for (uint32_t i = first; i < last; ++i) {
        noc_async_read(rgb.get_noc_addr(i), tile, tile_bytes);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t pixel = 0; pixel < 32; ++pixel) {
            // The channels occupy the first columns in the two left 16x16 faces.
            const uint32_t offset = (pixel / 16) * 512 + (pixel % 16) * 16;
            for (uint32_t channel = 0; channel < channels; ++channel) {
                dst[channels * pixel + channel] = rgb_byte(src[offset + channel]);
            }
        }
        noc_async_write(page, out.get_noc_addr(i), page_bytes);
        noc_async_write_barrier();
    }
}
