#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <optional>
#include <vector>

#include "docc/target/axelera/codegen/datapath.h"

/**
 * @file
 * The DPU functions computed with the DPU's lookup tables (A.dpu.ops.lut), for generations without them (Metis).
 *
 * A lookup table maps each lane x piecewise linearly over 16 bins: the bin is the number of delimiters at or below x
 * (at most 15), and the result is float18(float18(x * slope) + offset), all operands rounded to float18; x at or
 * beyond the last delimiter maps to 0. This is how alto's emulation computes it (apply_lut, checked bit for bit).
 *
 * Sixteen bins cannot cover float18's 127 octaves, so each function first reduces its argument with tables whose
 * bins are octaves and whose results are powers of two or integers, which multiply and add exactly: a table of groups
 * of 8 octaves, then one of the octaves within a group. A last table approximates the function on the reduced
 * argument, with bins its relative error is about even over, and each bin's line centred on the function. The
 * results err by up to about four float18 roundings (2^-11).
 */

namespace docc::target::axelera::codegen {

/// @p value rounded to float18 as the DPU rounds every register: 10 mantissa bits, ties to even, no subnormals (0 below
/// 2^-62), and infinite from 2^64 on.
double round_float18(double value);

/// The 16 bins of a DPU lookup table.
struct LookupTable {
    std::array<double, 16> delimiters{};
    std::array<double, 16> slopes{};
    std::array<double, 16> offsets{};

    /// The table as the PWORD the DPU reads it from: the delimiters, the slopes, the offsets and 16 zeros.
    std::vector<double> lanes() const;

    /// The table applied to @p x as the DPU computes it, in float18.
    double operator()(double x) const;
};

/// Emits DPU instructions: an operation on registers, a constant in every lane, or a lookup table's PWORD; each
/// returns the register it writes.
struct DpuEmitter {
    std::function<size_t(DpuOp, std::vector<size_t>)> operation;
    std::function<size_t(double)> constant;
    std::function<size_t(const LookupTable&)> table;
};

/**
 * Emits the computation of the DPU function @p function of register @p x with lookup tables, multiplications and
 * additions: recip, rsqrt, sqrt, log2 and exp2, and neg as a multiplication by -1, which is exact.
 * @return the register of the result, which the last instruction emitted writes; nullopt for sin and cos
 */
std::optional<size_t> lower_with_tables(DpuOp function, size_t x, const DpuEmitter& emit);

} // namespace docc::target::axelera::codegen
