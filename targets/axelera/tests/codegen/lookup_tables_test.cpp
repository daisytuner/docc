#include "docc/target/axelera/codegen/lookup_tables.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <vector>

namespace axelera = docc::target::axelera;
using axelera::codegen::DpuOp;

namespace {

/// Runs the DPU program lower_with_tables emits for @p function on @p x, every register rounded to float18 as the
/// DPU rounds them.
double run(DpuOp function, double x) {
    std::vector<double> registers{axelera::codegen::round_float18(x)};
    std::map<size_t, axelera::codegen::LookupTable> tables;
    axelera::codegen::DpuEmitter emit{
        .operation =
            [&](DpuOp op, std::vector<size_t> operands) {
                auto a = registers.at(operands.at(0));
                auto b = operands.size() > 1 ? registers.at(operands.at(1)) : 0.0;
                double value = 0.0;
                switch (op) {
                    case DpuOp::Add:
                        value = a + b;
                        break;
                    case DpuOp::Sub:
                        value = a - b;
                        break;
                    case DpuOp::Mul:
                        value = a * b;
                        break;
                    case DpuOp::Max:
                        value = std::max(a, b);
                        break;
                    case DpuOp::Min:
                        value = std::min(a, b);
                        break;
                    case DpuOp::Lut:
                        value = tables.at(operands.at(1))(a);
                        break;
                    default:
                        ADD_FAILURE() << "an operation Metis's DPU lacks";
                }
                registers.push_back(axelera::codegen::round_float18(value));
                return registers.size() - 1;
            },
        .constant =
            [&](double value) {
                registers.push_back(axelera::codegen::round_float18(value));
                return registers.size() - 1;
            },
        .table =
            [&](const axelera::codegen::LookupTable& table) {
                registers.push_back(0.0);
                tables[registers.size() - 1] = table;
                return registers.size() - 1;
            },
    };
    auto result = axelera::codegen::lower_with_tables(function, 0, emit);
    EXPECT_TRUE(result.has_value());
    return result ? registers.at(*result) : std::nan("");
}

/// The largest error of @p function over @p arguments against @p exact, relative unless @p absolute.
double worst_error(DpuOp function, double (*exact)(double), const std::vector<double>& arguments, bool absolute = false) {
    double worst = 0;
    for (auto x : arguments) {
        auto rounded = axelera::codegen::round_float18(x);
        auto want = exact(rounded);
        auto error = std::abs(run(function, rounded) - want) / (absolute ? 1.0 : std::abs(want));
        worst = std::max(worst, error);
    }
    return worst;
}

/// @p count arguments 2^e for e uniform in [@p from, @p to).
std::vector<double> powers(double from, double to, size_t count = 20000) {
    std::mt19937 random(0);
    std::uniform_real_distribution<double> exponent(from, to);
    std::vector<double> result(count);
    for (auto& x : result) {
        x = std::exp2(exponent(random));
    }
    return result;
}

std::vector<double> uniform(double from, double to, size_t count = 20000) {
    std::mt19937 random(1);
    std::uniform_real_distribution<double> value(from, to);
    std::vector<double> result(count);
    for (auto& x : result) {
        x = value(random);
    }
    return result;
}

} // namespace

TEST(AxeleraLookupTableTest, LooksUpAsTheDpuDoes) {
    // Bins hold their lower delimiter; the first takes everything below, and nothing maps at or beyond the last.
    axelera::codegen::LookupTable table;
    for (size_t bin = 0; bin < 16; ++bin) {
        table.delimiters[bin] = static_cast<double>(bin + 1);
        table.slopes[bin] = 2.0;
        table.offsets[bin] = static_cast<double>(bin);
    }
    EXPECT_EQ(table(-5.0), -10.0);
    EXPECT_EQ(table(0.5), 1.0);
    EXPECT_EQ(table(1.0), 3.0);
    EXPECT_EQ(table(15.5), 46.0);
    EXPECT_EQ(table(16.0), 0.0);
    auto lanes = table.lanes();
    ASSERT_EQ(lanes.size(), 64u);
    EXPECT_EQ(lanes[0], 1.0);
    EXPECT_EQ(lanes[16], 2.0);
    EXPECT_EQ(lanes[47], 15.0);
    EXPECT_EQ(lanes[63], 0.0);
}

TEST(AxeleraLookupTableTest, RoundsToFloat18) {
    EXPECT_EQ(axelera::codegen::round_float18(1.0 + 0x1p-11), 1.0);
    EXPECT_EQ(axelera::codegen::round_float18(1.0 + 0x1p-10), 1.0 + 0x1p-10);
    // A Metis card flushes exponent -63 to 0, though alto's model keeps it.
    EXPECT_EQ(axelera::codegen::round_float18(0x1p-62), 0x1p-62);
    EXPECT_EQ(axelera::codegen::round_float18(0x1.8p-63), 0.0);
    EXPECT_TRUE(std::isinf(axelera::codegen::round_float18(0x1p64)));
}

TEST(AxeleraLookupTableTest, ComputesTheFunctionsWithinAFewFloat18Roundings) {
    // A float18 rounds by up to 2^-11, about 4.9e-4.
    auto positive = powers(-62, 62);
    auto both = positive;
    for (auto x : positive) {
        both.push_back(-x);
    }
    EXPECT_LT(
        worst_error(
            DpuOp::Recip,
            [](double x) {
                return 1 / x;
            },
            both
        ),
        1.25e-3
    );
    EXPECT_LT(
        worst_error(
            DpuOp::Rsqrt,
            [](double x) {
                return 1 / std::sqrt(x);
            },
            positive
        ),
        1.25e-3
    );
    EXPECT_LT(
        worst_error(
            DpuOp::Sqrt,
            [](double x) {
                return std::sqrt(x);
            },
            positive
        ),
        1.5e-3
    );
    EXPECT_LT(
        worst_error(
            DpuOp::Log2,
            [](double x) {
                return std::log2(x);
            },
            uniform(0.25, 4),
            true
        ),
        1e-3
    );
    EXPECT_LT(
        worst_error(
            DpuOp::Exp2,
            [](double x) {
                return std::exp2(x);
            },
            uniform(-62, 62)
        ),
        1.25e-3
    );
    EXPECT_LT(
        worst_error(
            DpuOp::Exp2,
            [](double x) {
                return std::exp2(x);
            },
            uniform(-24, 0),
            true
        ),
        1e-3
    );
}

TEST(AxeleraLookupTableTest, KeepsTheEdgesOfTheFunctions) {
    EXPECT_EQ(run(DpuOp::Neg, 1.5), -1.5);
    EXPECT_TRUE(std::isinf(run(DpuOp::Exp2, 100.0)));
    EXPECT_EQ(run(DpuOp::Exp2, -100.0), 0.0);
    EXPECT_EQ(run(DpuOp::Exp2, 0.0), 1.0);
    // The smallest float18s, which a table of 2^-63 for the first group would flush.
    EXPECT_EQ(run(DpuOp::Exp2, -62.0), 0x1p-62);
    EXPECT_EQ(run(DpuOp::Exp2, -56.0), 0x1p-56);
    // The largest float18 lies within the tables' last bins, not beyond them.
    constexpr double largest = (2.0 - 0x1p-10) * 0x1p63;
    EXPECT_NEAR(run(DpuOp::Sqrt, largest), std::sqrt(largest), 3e-3 * std::sqrt(largest));
    EXPECT_NEAR(run(DpuOp::Rsqrt, largest), 1 / std::sqrt(largest), 3e-3 / std::sqrt(largest));
    EXPECT_NEAR(run(DpuOp::Log2, largest), std::log2(largest), 3e-3 * 64);
    EXPECT_EQ(run(DpuOp::Sqrt, 0.0), 0.0);
    EXPECT_LT(run(DpuOp::Recip, -4.0), 0.0);
    // An overflowed exponential, as a sigmoid's 1 / (1 + e^-x) divides by for x below -44.
    EXPECT_EQ(run(DpuOp::Recip, std::numeric_limits<double>::infinity()), 0.0);
    EXPECT_EQ(run(DpuOp::Recip, -std::numeric_limits<double>::infinity()), 0.0);
    EXPECT_EQ(run(DpuOp::Recip, largest), 0.0);
    EXPECT_FALSE(axelera::codegen::lower_with_tables(DpuOp::Sin, 0, {}).has_value());
}
