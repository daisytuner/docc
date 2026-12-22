#pragma once

/**
 * @file contraction_unit.h
 * @brief A unit of a machine that runs a contraction in tiles of fixed shapes, and where it keeps its operands.
 */

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace sdfg {
namespace scheduling {
namespace machine_model {

/// Where a contraction unit keeps one of its operands while it works on a tile.
struct ContractionOperand {
    /// The scratchpad memory, e.g. "l1", "imc" or "register".
    std::string tier;
    /// Whether the operand stays in the tier while the unit streams the others through it, as the MVM keeps a panel of
    /// its weights while the rows of its activations pass.
    bool stationary = false;
};

/// The element types of a contraction a unit runs, as precision ids such as "int8" or "fp16": of the inputs, of the
/// sums of their products, and of the output.
struct ContractionPrecision {
    std::string input;
    std::string accumulator;
    std::string output;
};

/**
 * @brief A unit that runs a contraction, written as an einsum, in tiles of fixed shapes, such as an AI core's MVM
 *        ("mk,kn->mn") or a GPU's tensor cores.
 *
 * A program's einsum maps onto the unit by its indices: each takes the role of the unit's index that appears in the
 * same operands (in the output and the first input only, in both inputs only, ...); several of the program's may take
 * one role, and an index in every operand the unit lacks runs as a loop around it. Each operand lives in a scratchpad
 * memory while the unit works on it, a stationary one usually in a memory dedicated to the unit.
 */
struct ContractionUnit {
    std::string name;
    /// The concurrency tier each of whose units has one, e.g. "device" for an AI core, "subgroup" for a warp.
    std::string owner;
    /// The compute pipe its products run on, as a performance model names it.
    std::string pipe;
    /// The contraction over single-letter indices, inputs before the output, e.g. "mk,kn->mn".
    std::string einsum;
    std::vector<ContractionPrecision> precisions;
    /// The tile shapes, per index of @ref einsum the extent its tiles are multiples of (1 if absent); a tile is of one.
    std::vector<std::map<char, size_t>> shapes;
    /// Per operand of @ref einsum, inputs then the output, where it lives.
    std::vector<ContractionOperand> operands;

    /// The indices of each input of @ref einsum, in order.
    std::vector<std::string> inputs() const;

    /// The indices of the output of @ref einsum.
    std::string output() const;

    /// A contraction unit of a machine-model file; @p machine names it in errors.
    static ContractionUnit from_json(const nlohmann::json& j, const std::string& machine);
};

} // namespace machine_model
} // namespace scheduling
} // namespace sdfg
