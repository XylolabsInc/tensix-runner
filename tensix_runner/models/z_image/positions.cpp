// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t stick_bytes = 64;
    constexpr auto out_args = TensorAccessorArgs<0>();
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t last = get_arg_val<uint32_t>(1);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2), stick_bytes);
    const uint32_t image_rows = get_arg_val<uint32_t>(3);
    const uint32_t height = get_arg_val<uint32_t>(4);
    const uint32_t width = get_arg_val<uint32_t>(5);
    const uint32_t first_frame = get_arg_val<uint32_t>(6);
    const uint32_t area = height * width;
    const uint32_t scratch = get_write_ptr(0);
    auto* const row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    for (uint32_t i = 3; i < stick_bytes / sizeof(uint32_t); ++i) {
        row[i] = 0;
    }
    for (uint32_t page = first; page < last; ++page) {
        if (image_rows == 0) {
            row[0] = page + 1;
            row[1] = row[2] = 0;
        } else if (page < image_rows) {
            row[0] = first_frame + page / area;
            row[1] = (page / width) % height;
            row[2] = page % width;
        } else {
            row[0] = row[1] = row[2] = 0;
        }
        noc_async_write(scratch, out.get_noc_addr(page), stick_bytes);
        noc_async_write_barrier();
    }
}
