#pragma once

// Independent decoded FP64 expert oracle. No production encoder, dot product, nonlinear
// function or CPU expert implementation is used. Stored scales and BF16 boundaries are explicit.
#include "ops/offloaded_moe_fixtures.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <vector>

namespace infernix::test::offloaded_moe::oracle {
inline double bf16(std::uint16_t x) { return std::bit_cast<float>(std::uint32_t{x} << 16); }
inline std::uint16_t round_bf16(float x) {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1)) >> 16);
}
inline double scale(unsigned x) {
    const int exponent = (x >> 3) & 15;
    return exponent == 0 ? std::ldexp(double(x & 7), -9)
                         : std::ldexp(1.0 + double(x & 7) / 8.0, exponent - 7);
}
inline double code(unsigned x) {
    constexpr double grid[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    return (x & 8 ? -1 : 1) * grid[x & 7];
}
template<std::size_t N> unsigned nearest(const std::array<double, N>& grid, double x) {
    const auto it = std::lower_bound(grid.begin(), grid.end(), x);
    if (it == grid.begin()) { return 0; }
    if (it == grid.end()) { return N - 1; }
    const auto hi = static_cast<unsigned>(it - grid.begin()), lo = hi - 1;
    const double a = x - grid[lo], b = grid[hi] - x;
    return a < b ? lo : b < a ? hi : (lo % 2 == 0 ? lo : hi);
}
inline std::vector<double> quantize(const std::vector<std::uint16_t>& x, float g) {
    std::array<double,127> scales{};
    for (unsigned i = 0; i < scales.size(); ++i) { scales[i] = scale(i); }
    const std::array<double,8> values{0, .5, 1, 1.5, 2, 3, 4, 6};
    std::vector<double> out(x.size());
    for (std::size_t b = 0; b < x.size(); b += 16) {
        float maximum = 0;
        for (int k = 0; k < 16; ++k) { maximum = std::max(maximum, float(std::fabs(bf16(x[b+k])))); }
        const float denominator = float(6.0F * g);
        const double s = scales[nearest(scales, float(maximum / denominator))];
        if (s == 0) { continue; }
        const float d = float(float(s) * g);
        for (int k = 0; k < 16; ++k) {
            const double v = bf16(x[b+k]);
            const auto c = nearest(values, std::fabs(float(float(v) / d)));
            out[b+k] = std::copysign(values[c], v) * s;
        }
    }
    return out;
}
inline std::uint16_t row(const std::uint8_t* matrix, int blocks, int row,
                         const std::vector<double>& x, float alpha) {
    double sum = 0;
    for (int b = 0; b < blocks; ++b) {
        const auto* unit = matrix + (std::size_t(row / 16) * blocks + b) * moe::kUnitBytes;
        const int r = row % 16;
        const double s = scale(unit[128 + r]);
        for (int k = 0; k < 16; ++k) {
            const auto byte = unit[32 * (k / 4) + 4 * (r % 8) + k % 4];
            const unsigned c = r < 8 ? byte & 15 : byte >> 4;
            sum += code(c) * s * x[16*b+k];
        }
    }
    return round_bf16(float(float(sum) * alpha));
}
inline std::vector<std::uint16_t> expert(const Expert& e, const std::vector<std::uint16_t>& inputs, int cols) {
    std::vector<std::uint16_t> out(cols * moe::kHidden);
    for (int c = 0; c < cols; ++c) {
        std::vector<std::uint16_t> x(inputs.begin() + c * moe::kHidden, inputs.begin() + (c+1) * moe::kHidden);
        const auto gate = quantize(x, e.scales.input_gate), up = quantize(x, e.scales.input_up);
        std::vector<std::uint16_t> hidden(moe::kIntermediate);
        for (int r = 0; r < moe::kIntermediate; ++r) {
            const double g = bf16(row(e.record.data(), moe::kGateUpBlocks, 2*r, gate, e.scales.alpha_gate));
            const double u = bf16(row(e.record.data(), moe::kGateUpBlocks, 2*r+1, up, e.scales.alpha_up));
            const double silu = g >= 0 ? g / (1 + std::exp(-g)) : (g * std::exp(g)) / (1 + std::exp(g));
            hidden[r] = round_bf16(float(silu * u));
        }
        const auto h = quantize(hidden, e.scales.input_down);
        for (int r = 0; r < moe::kHidden; ++r) {
            out[c*moe::kHidden+r] = row(e.record.data()+moe::kGateUpBytes, moe::kDownBlocks, r, h, e.scales.alpha_down);
        }
    }
    return out;
}
} // namespace infernix::test::offloaded_moe::oracle
