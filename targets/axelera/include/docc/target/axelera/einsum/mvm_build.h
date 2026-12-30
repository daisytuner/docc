#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>
#include <sdfg/passes/expansion/lib_node_expander.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/sequence.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "docc/target/axelera/analysis/mvm.h"
#include "docc/target/axelera/machine.h"

namespace docc::target::axelera::einsum {

using namespace sdfg;

/// A loop over the rows of A in the AI cores that build_mvm builds: the row of A and C it is at, and the columns of C
/// it computes.
struct MvmRowLoop {
    structured_control_flow::StructuredLoop* loop;
    sdfg::symbolic::Expression row;
    sdfg::symbolic::Expression first_column;
    int64_t columns;
};

/// Where an MVM's operands come from (see build_mvm).
struct MvmOperands {
    /// The access nodes of the replaced computation that are its products, A and B.
    size_t y = 0, a = 1, b = 2;
    /// Whether it runs in the program of an AI core, on its tiles, rather than as a program of its own: it loads each
    /// panel of B from L1 into an IMC array, once for all rows.
    bool in_program = false;
    /// Whether it adds to the products, rather than overwrite them.
    bool accumulate = false;
    /// Where the products, A and B start in their containers, such as at a matrix of a batch the program walks.
    sdfg::symbolic::Expression y_offset = sdfg::symbolic::zero(), a_offset = sdfg::symbolic::zero(), b_offset = sdfg::symbolic::zero();
};

/**
 * Builds the MVM computation of @p problem into @p sequence, from @p operands that @p access provides: each AI core of
 * its grid multiplies its block of the rows of A with its block of the columns of B, row by row, into float32
 * products. A and the result must be dense row-major and B dense row-major as the MVM holds it, its columns along
 * the lanes (see docc's fp_math::read_b_row_major). With panels of K smaller than K, the reduction runs in panels of
 * that many rows of B, each loaded into the IMC in turn; the first panel's products overwrite, the later ones
 * accumulate. Columns no panel of K fits with split into panels of their own (see analysis::plan_panels), each with
 * its own loop over the rows.
 * @return the loops over each core's rows, one per panel of its columns
 */
std::vector<MvmRowLoop> build_mvm(
    sdfg::passes::LibNodeExpander::AccessNodeExpand& access,
    structured_control_flow::Sequence& sequence,
    const analysis::MvmProblem& problem,
    const DebugInfo& debug_info,
    const MvmOperands& operands
);

/// Retypes the Int32 elements of the buffer @p name, and of every access to it, to float32, as the MVM writes its
/// products.
void retype_to_float(builder::StructuredSDFGBuilder& builder, const std::string& name);

} // namespace docc::target::axelera::einsum
