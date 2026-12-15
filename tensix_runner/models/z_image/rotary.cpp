// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto id_args = TensorAccessorArgs<0>();
    constexpr auto a_args = TensorAccessorArgs<id_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr uint32_t id_bytes = 64;
    constexpr uint32_t a_bytes = 128;
    constexpr uint32_t b_bytes = 192;
    constexpr uint32_t out_bytes = 512;
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t last = get_arg_val<uint32_t>(1);
    const auto ids = TensorAccessor(id_args, get_arg_val<uint32_t>(2), id_bytes);
    const auto axis0 = TensorAccessor(a_args, get_arg_val<uint32_t>(3), a_bytes);
    const auto axis1 = TensorAccessor(b_args, get_arg_val<uint32_t>(4), b_bytes);
    const auto axis2 = TensorAccessor(c_args, get_arg_val<uint32_t>(5), b_bytes);
    const auto cos = TensorAccessor(cos_args, get_arg_val<uint32_t>(6), out_bytes);
    const auto sin = TensorAccessor(sin_args, get_arg_val<uint32_t>(7), out_bytes);

    const uint32_t coord = get_write_ptr(0);
    const uint32_t pairs = coord + id_bytes;
    const uint32_t cos_l1 = pairs + a_bytes + 2 * b_bytes;
    const uint32_t sin_l1 = cos_l1 + out_bytes;
    const auto* const id = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(coord);
    const auto* const phases = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pairs);
    auto* const re = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cos_l1);
    auto* const im = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sin_l1);

    for (uint32_t row = first; row < last; ++row) {
        noc_async_read(ids.get_noc_addr(row), coord, id_bytes);
        noc_async_read_barrier();
        invalidate_l1_cache();

        noc_async_read(axis0.get_noc_addr(id[0]), pairs, a_bytes);
        noc_async_read(axis1.get_noc_addr(id[1]), pairs + a_bytes, b_bytes);
        noc_async_read(axis2.get_noc_addr(id[2]), pairs + a_bytes + b_bytes, b_bytes);
        noc_async_read_barrier();
        invalidate_l1_cache();

        for (uint32_t pair = 0; pair < 64; ++pair) {
            re[pair] = re[pair + 64] = phases[2 * pair];
            im[pair] = im[pair + 64] = phases[2 * pair + 1];
        }
        noc_async_write(cos_l1, cos.get_noc_addr(row), out_bytes);
        noc_async_write(sin_l1, sin.get_noc_addr(row), out_bytes);
        noc_async_write_barrier();
    }
}
