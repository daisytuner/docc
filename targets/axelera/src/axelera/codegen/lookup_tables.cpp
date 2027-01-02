#include "docc/target/axelera/codegen/lookup_tables.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace docc::target::axelera::codegen {

namespace {

/// The largest float18: 10 mantissa bits and exponent 63.
constexpr double LARGEST_FLOAT18 = (2.0 - 0x1p-10) * 0x1p63;

/// @p value rounded to float18 (10 mantissa bits, ties to even, infinite from exponent 64 on, and 0 below exponent
/// -62, the smallest normal one, as there are no subnormals), as the DPU rounds every register; held in a float.
float float18(double value) {
    auto x = static_cast<float>(value);
    if (std::isnan(x)) {
        return x;
    }
    auto bits = std::bit_cast<uint32_t>(x);
    auto exponent = static_cast<int>((bits >> 23) & 0xFF) - 127;
    if (exponent >= 64) {
        return std::copysign(std::numeric_limits<float>::infinity(), x);
    }
    if (exponent < -62) {
        return 0.0f;
    }
    return std::bit_cast<float>((bits + 0xFFFu + ((bits >> 13) & 1u)) & 0xFFFFE000u);
}

/// A table of steps: bin k, below delimiter k, maps to @p values[k]; the delimiters it does not use are infinite, so
/// that the last bin takes every finite value beyond them (the DPU maps values at or beyond the last delimiter to 0).
LookupTable steps(const std::vector<double>& delimiters, const std::vector<double>& values) {
    LookupTable table;
    table.delimiters.fill(std::numeric_limits<double>::infinity());
    std::ranges::copy(delimiters, table.delimiters.begin());
    std::ranges::copy(values, table.offsets.begin());
    return table;
}

/// A table approximating @p f on bins between @p breaks (17 of them), each by its secant in float18, shifted onto the
/// middle of the function's deviation from it as the DPU computes it; the last bin extends to @p last, as rounding may
/// carry its arguments onto its end.
template<typename F>
LookupTable fit(F f, const std::array<double, 17>& breaks, double last) {
    LookupTable table;
    for (size_t bin = 0; bin < 16; ++bin) {
        auto from = breaks[bin];
        auto to = breaks[bin + 1];
        double slope = float18((f(to) - f(from)) / (to - from));
        auto low = std::numeric_limits<double>::infinity();
        auto high = -low;
        for (int k = 0; k <= 4000; ++k) {
            auto x = from + (to - from) * k / 4000.0;
            auto deviation = f(x) - float18(float18(x) * slope);
            low = std::min(low, deviation);
            high = std::max(high, deviation);
        }
        table.delimiters[bin] = to;
        table.slopes[bin] = slope;
        table.offsets[bin] = (low + high) / 2;
    }
    table.delimiters[15] = last;
    return table;
}

/// 17 breaks from @p from, each @p step times the last if @p geometric, else @p step more.
std::array<double, 17> breaks(double from, double step, bool geometric) {
    std::array<double, 17> result;
    for (size_t k = 0; k < result.size(); ++k) {
        result[k] = geometric ? from * std::pow(step, static_cast<double>(k)) : from + step * static_cast<double>(k);
    }
    return result;
}

std::vector<double> sequence(size_t count, const std::function<double(size_t)>& value) {
    std::vector<double> result(count);
    for (size_t k = 0; k < count; ++k) {
        result[k] = value(k);
    }
    return result;
}

// Groups of 8 octaves, [2^(-63 + 8i), 2^(-55 + 8i)) for i = 0 ... 15; the first takes everything below as well.
std::vector<double> octave_groups() {
    return sequence(15, [](size_t i) {
        return std::ldexp(1.0, -55 + 8 * static_cast<int>(i));
    });
}

/// 2^(63 - 8i) for group i: it scales the group to [1, 256).
const LookupTable& group_scale() {
    static const auto table = steps(octave_groups(), sequence(16, [](size_t i) {
                                        return std::ldexp(1.0, 63 - 8 * static_cast<int>(i));
                                    }));
    return table;
}

/// -63 + 8i for group i: the exponent of its first octave.
const LookupTable& group_exponent() {
    static const auto table = steps(octave_groups(), sequence(16, [](size_t i) {
                                        return -63.0 + 8.0 * static_cast<double>(i);
                                    }));
    return table;
}

std::vector<double> octaves() {
    return sequence(8, [](size_t k) {
        return std::ldexp(1.0, static_cast<int>(k) + 1);
    });
}

/// 2^-k on [2^k, 2^(k + 1)) for k = 0 ... 7: it scales [1, 256) to [1, 2).
const LookupTable& octave_scale() {
    static const auto table = steps(octaves(), sequence(8, [](size_t k) {
                                        return std::ldexp(1.0, -static_cast<int>(k));
                                    }));
    return table;
}

/// k on [2^k, 2^(k + 1)).
const LookupTable& octave_exponent() {
    static const auto table = steps(octaves(), sequence(8, [](size_t k) {
                                        return static_cast<double>(k);
                                    }));
    return table;
}

// For rsqrt, groups of 8 octaves that start at even exponents, [2^(-62 + 8i), 2^(-54 + 8i)), whose square roots are
// powers of two.
/// 2^(31 - 4i) for group i, the square root of the power of two that scales it to [1, 256).
const LookupTable& group_root_scale() {
    static const auto table = steps(
        sequence(
            15,
            [](size_t i) {
                return std::ldexp(1.0, -54 + 8 * static_cast<int>(i));
            }
        ),
        sequence(16, [](size_t i) {
            return std::ldexp(1.0, 31 - 4 * static_cast<int>(i));
        })
    );
    return table;
}

/// 2^-k on [4^k, 4^(k + 1)) for k = 0 ... 3, the square root of the power of two that scales [1, 256) to [1, 4).
const LookupTable& quarter_root_scale() {
    static const auto table = steps({4.0, 16.0, 64.0, 256.0}, {1.0, 0.5, 0.25, 0.125});
    return table;
}

// The tables of functions of m in [1, 2) or [1, 4) take t = m - 1, which is exact: the products the DPU rounds, t
// times a slope, then stay small next to the result. Their bins have even ratios in m, over which the relative error
// of 1/m and 1/sqrt(m) is even.

/// The breaks of bins between 1 and @p end of even ratio, less 1.
std::array<double, 17> ratio_breaks(double end) {
    auto result = breaks(1.0, std::pow(end, 1.0 / 16), true);
    for (auto& value : result) {
        value -= 1.0;
    }
    return result;
}

/// 1/(1 + t) on [0, 1).
const LookupTable& reciprocal() {
    static const auto table = fit(
        [](double t) {
            return 1.0 / (1.0 + t);
        },
        ratio_breaks(2.0),
        1.0
    );
    return table;
}

/// 1/sqrt(1 + t) on [0, 3).
const LookupTable& reciprocal_root() {
    static const auto table = fit(
        [](double t) {
            return 1.0 / std::sqrt(1.0 + t);
        },
        ratio_breaks(4.0),
        3.0
    );
    return table;
}

/// log2(1 + t) on [0, 1).
const LookupTable& logarithm() {
    static const auto table = fit(
        [](double t) {
            return std::log2(1.0 + t);
        },
        breaks(0.0, 1.0 / 16, false),
        1.0
    );
    return table;
}

/// -1 below 0, 1 from 0 on.
const LookupTable& sign() {
    static const auto table = steps({0.0}, sequence(16, [](size_t k) {
                                        return k == 0 ? -1.0 : 1.0;
                                    }));
    return table;
}

// For exp2, groups of 8 integers, [-62 + 8i, -54 + 8i), from the exponent of the smallest float18; the first takes
// everything below as well.
std::vector<double> integer_groups() {
    return sequence(15, [](size_t i) {
        return -54.0 + 8.0 * static_cast<double>(i);
    });
}

/// -62 + 8i for group i.
const LookupTable& group_start() {
    static const auto table = steps(integer_groups(), sequence(16, [](size_t i) {
                                        return -62.0 + 8.0 * static_cast<double>(i);
                                    }));
    return table;
}

/// 2^(-62 + 8i) for group i; 2^-63 would be 0.
const LookupTable& group_power() {
    static const auto table = steps(integer_groups(), sequence(16, [](size_t i) {
                                        return std::ldexp(1.0, -62 + 8 * static_cast<int>(i));
                                    }));
    return table;
}

// The integers 0 ... 9 of an argument within its group, which rounding may take to -1 or 9.
std::vector<double> integers() {
    return sequence(10, [](size_t k) {
        return static_cast<double>(k);
    });
}

/// The floor j of u in [-1, 10): bin b holds [b - 1, b).
const LookupTable& integer_floor() {
    static const auto table = steps(integers(), sequence(11, [](size_t b) {
                                        return static_cast<double>(b) - 1.0;
                                    }));
    return table;
}

/// 2^j for the floor j of u.
const LookupTable& integer_power() {
    static const auto table = steps(integers(), sequence(11, [](size_t b) {
                                        return std::ldexp(1.0, static_cast<int>(b) - 1);
                                    }));
    return table;
}

/// 2^f on [0, 1).
const LookupTable& fraction_power() {
    static const auto table = fit(
        [](double f) {
            return std::exp2(f);
        },
        breaks(0.0, 1.0 / 16, false),
        2.0
    );
    return table;
}

} // namespace

double round_float18(double value) {
    return float18(value);
}

std::vector<double> LookupTable::lanes() const {
    std::vector<double> result(64, 0.0);
    std::ranges::copy(delimiters, result.begin());
    std::ranges::copy(slopes, result.begin() + 16);
    std::ranges::copy(offsets, result.begin() + 32);
    return result;
}

double LookupTable::operator()(double x) const {
    auto value = float18(x);
    std::array<float, 16> delimiter;
    for (size_t k = 0; k < 16; ++k) {
        delimiter[k] = float18(delimiters[k]);
    }
    if (value >= delimiter[15]) {
        return float18(float18(value * 0.0f) + 0.0f);
    }
    auto bin = std::min<size_t>(std::upper_bound(delimiter.begin(), delimiter.end(), value) - delimiter.begin(), 15);
    return float18(float18(value * float18(slopes[bin])) + float18(offsets[bin]));
}

std::optional<size_t> lower_with_tables(DpuOp function, size_t x, const DpuEmitter& emit) {
    auto mul = [&](size_t a, size_t b) {
        return emit.operation(DpuOp::Mul, {a, b});
    };
    auto add = [&](size_t a, size_t b) {
        return emit.operation(DpuOp::Add, {a, b});
    };
    auto lookup = [&](size_t value, const LookupTable& table) {
        return emit.operation(DpuOp::Lut, {value, emit.table(table)});
    };
    // m - 1, for m in [1, 2) or [1, 4) exactly.
    auto less_one = [&](size_t m) {
        return emit.operation(DpuOp::Sub, {m, emit.constant(1.0)});
    };
    switch (function) {
        case DpuOp::Neg:
            return mul(x, emit.constant(-1.0));
        case DpuOp::Recip: {
            // 1/x = sign(x) * s1 * s2 / m, where m = |x| * s1 * s2 lies in [1, 2). x is clamped to the float18s,
            // since a table computes slope * x + offset, NaN for an infinite x; the largest's reciprocal flushes to 0
            // as 1/inf is.
            auto finite = emit.operation(
                DpuOp::Min,
                {emit.operation(DpuOp::Max, {x, emit.constant(-LARGEST_FLOAT18)}), emit.constant(LARGEST_FLOAT18)}
            );
            auto magnitude = emit.operation(DpuOp::Max, {finite, mul(finite, emit.constant(-1.0))});
            auto s1 = lookup(magnitude, group_scale());
            auto grouped = mul(magnitude, s1);
            auto s2 = lookup(grouped, octave_scale());
            auto reciprocal_m = lookup(less_one(mul(grouped, s2)), reciprocal());
            auto sign_of_x = lookup(finite, sign());
            return mul(mul(mul(reciprocal_m, s1), s2), sign_of_x);
        }
        case DpuOp::Rsqrt: {
            // 1/sqrt(x) = t1 * t2 / sqrt(m), where m = x * t1^2 * t2^2 lies in [1, 4).
            auto t1 = lookup(x, group_root_scale());
            auto grouped = mul(x, mul(t1, t1));
            auto t2 = lookup(grouped, quarter_root_scale());
            auto root = lookup(less_one(mul(grouped, mul(t2, t2))), reciprocal_root());
            return mul(mul(root, t1), t2);
        }
        case DpuOp::Sqrt:
            return mul(x, *lower_with_tables(DpuOp::Rsqrt, x, emit));
        case DpuOp::Log2: {
            // log2(x) = e1 + e2 + log2(m), where m = x * 2^-(e1 + e2) lies in [1, 2).
            auto grouped = mul(x, lookup(x, group_scale()));
            auto reduced = mul(grouped, lookup(grouped, octave_scale()));
            auto exponent = add(lookup(x, group_exponent()), lookup(grouped, octave_exponent()));
            return add(exponent, lookup(less_one(reduced), logarithm()));
        }
        case DpuOp::Exp2: {
            // 2^x = 2^f * 2^j * 2^b, where x = b + j + f with b the start of x's group, j an integer and f in [0, 1).
            // x is clamped to where 2^x is a float18 or 0 or infinite, which the clamped result is too.
            auto clamped =
                emit.operation(DpuOp::Max, {emit.operation(DpuOp::Min, {x, emit.constant(64.0)}), emit.constant(-64.0)});
            auto start = lookup(clamped, group_start());
            auto within = emit.operation(DpuOp::Sub, {clamped, start});
            auto floor = add(start, lookup(within, integer_floor()));
            auto fraction = emit.operation(DpuOp::Sub, {clamped, floor});
            auto power = mul(lookup(fraction, fraction_power()), lookup(within, integer_power()));
            return mul(power, lookup(clamped, group_power()));
        }
        default:
            return std::nullopt;
    }
}

} // namespace docc::target::axelera::codegen
