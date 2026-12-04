#pragma once
#include <cstddef>
namespace i2m {
constexpr size_t target_kv_block_bytes(size_t dim) { return 8 * 2 * 32 * dim; }
constexpr size_t target_tail_bytes(size_t dim, size_t hidden, bool draft) {
    return 40 * 2 * 1056 * dim + 48 * 12 * (2 * dim + 2 * hidden) * 2 + (draft ? hidden * 2 : 0);
}
}
