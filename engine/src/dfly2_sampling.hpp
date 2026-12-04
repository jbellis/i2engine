#pragma once

// CPU reference for the linear speculative rejection rule. The caller supplies
// already normalized target and draft distributions, including any top-p
// truncation. This is deliberately independent of the DSpark tree verifier.
#include "sampling_math.hpp"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace i2m {
struct DFly2SampleResult {
    int accepted; // Number of accepted draft tokens; the anchor is separate.
    int token;    // Residual token on rejection, or target bonus token.
};

inline DFly2SampleResult dfly2_verify_reference(
    const std::vector<std::vector<double>>& target,
    const std::vector<std::vector<double>>& draft,
    const std::vector<int>& proposed, uint64_t seed, uint64_t step) {
    const size_t gamma = proposed.size();
    if (target.size() != gamma + 1 || draft.size() != gamma || target.empty() || target[0].empty())
        throw std::invalid_argument("invalid DFly2 distribution dimensions");
    const size_t vocab = target[0].size();
    for (const auto& row : target)
        if (row.size() != vocab) throw std::invalid_argument("invalid target vocabulary");
    for (const auto& row : draft)
        if (row.size() != vocab) throw std::invalid_argument("invalid draft vocabulary");
    auto sample = [&](const std::vector<double>& p, size_t slot, bool residual) {
        double total = 0;
        for (size_t v = 0; v < vocab; ++v)
            total += residual ? std::max(0.0, p[v] - draft[slot][v]) : p[v];
        if (!(total > 0)) throw std::invalid_argument("empty sampling distribution");
        const double threshold = rng_u01(seed, step, 16 + slot) * total;
        double cumulative = 0;
        int last = -1;
        for (size_t v = 0; v < vocab; ++v) {
            const double mass = residual ? std::max(0.0, p[v] - draft[slot][v]) : p[v];
            if (mass > 0) last = static_cast<int>(v);
            cumulative += mass;
            if (mass > 0 && threshold < cumulative) return static_cast<int>(v);
        }
        return last; // Floating-point roundoff at the upper endpoint.
    };
    for (size_t k = 0; k < gamma; ++k) {
        const int id = proposed[k];
        if (id < 0 || static_cast<size_t>(id) >= vocab || !(draft[k][id] > 0))
            throw std::invalid_argument("proposal has zero draft probability");
        const double acceptance = std::min(1.0, target[k][id] / draft[k][id]);
        if (rng_u01(seed, step, k) >= acceptance)
            return {static_cast<int>(k), sample(target[k], k, true)};
    }
    return {static_cast<int>(gamma), sample(target[gamma], gamma, false)};
}
}
