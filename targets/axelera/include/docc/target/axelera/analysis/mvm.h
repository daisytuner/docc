#pragma once

#include <cstdint>
#include <optional>
#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>
#include <sdfg/structured_control_flow/sequence.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <sdfg/transformations/transformation.h>
#include <string>
#include <unordered_map>
#include <vector>

#include "docc/target/axelera/machine.h"

/**
 * @file
 * The grids of AI cores a matmul runs on, and the MVM's limits on them.
 */

namespace docc::target::axelera::analysis {

/**
 * The AI cores a matmul runs on: a grid of @ref row_cores blocks of the rows of A by @ref column_cores blocks of the
 * columns of B, each core multiplying one block of each; or, if @ref planned, the grid of up to that many cores whose
 * cores load the fewest bytes (see on_cores) among those the MVM runs, reducing over all of K at once if any does.
 */
struct MvmGrid {
    int64_t row_cores = 1;
    int64_t column_cores = 1;
    bool planned = false;

    static MvmGrid rows(int64_t cores) {
        return {cores, 1, false};
    }

    static MvmGrid columns(int64_t cores) {
        return {1, cores, false};
    }

    static MvmGrid up_to(int64_t cores) {
        return {cores, 1, true};
    }

    int64_t cores() const {
        return row_cores * column_cores;
    }
};

/// A float matmul C = A @ B for the MVM, all dense row-major except B, which may be stored transposed, on a
/// grid of AI cores: each multiplies a block of the rows of A with a block of the columns of B. A batch multiplies
/// several such matrices, one after the other; @ref batch_cores groups of such grids each multiply a block of them.
/// Each core loads its block of B into its IMC in
/// panels of @ref k_panel rows by @ref n_panel columns, 0 for all of the core's columns; the last panel of columns
/// holds the rest if they do not divide evenly.
struct MvmProblem {
    int64_t m = 0, n = 0, k = 0, k_panel = 0, n_panel = 0, row_cores = 1, column_cores = 1, batch = 1, batch_cores = 1;
    bool b_transposed = false;

    int64_t cores() const {
        return row_cores * column_cores * batch_cores;
    }

    /// The columns of B each core multiplies.
    int64_t core_columns() const {
        return n / column_cores;
    }

    /// The columns of B per IMC load.
    int64_t panel_columns() const {
        return n_panel == 0 ? core_columns() : n_panel;
    }
};

/// The rows of B per IMC load on @p target: the most whole PWORDs dividing @p k that the MVM reduces at once and, with
/// @p columns of B unless 0, the IMC holds; 0 if none.
int64_t largest_panel(const Arch& target, int64_t k, int64_t columns);

/// Whether the MVM of @p target runs @p problem: it works on whole PWORDs of the reduction and of each core's result
/// columns, and each core's IMC holds its panels of B.
bool fits_mvm(const Arch& target, const MvmProblem& problem);

/**
 * Sets the panels of @p problem on its grid of @p target's AI cores: each core's columns of B at once, with the largest
 * panel of K the IMC holds with them; or, if none does, the largest panel of K the MVM reduces at once, all of K if it
 * can, by as few panels of whole PWORDs of those columns as the IMC holds with it, all as wide but the last. Panels of
 * K accumulate their products in memory, while panels of the columns only read A again, so the columns split only once
 * K cannot. False if no panels fit.
 */
bool plan_panels(const Arch& target, MvmProblem& problem);

/**
 * @p problem on the grid of @p target's AI cores, among the most up to @p cores that run it, whose cores load the
 * fewest bytes: their rows of A and the scales of their rows, a PWORD each, as int8 and float32; their columns of B, in
 * whole PWORDs, and their scales; and their block of C in float32, of each of their matrices of a batch; each
 * contiguous run past the first of a block costs @p target's DMA chunk bytes more. Grids reducing over all of K at once
 * come first, as panels of K accumulate their products in memory.
 */
std::optional<MvmProblem> on_cores(const Arch& target, MvmProblem problem, int64_t cores);

/// The Int8 MatMul nodes in @p scope.
std::vector<math::tensor::MatMulNode*> int8_matmuls(structured_control_flow::ControlFlowNode& scope);

/// The containers @p node reads as A and B and writes as Y.
std::array<std::string, 3> operands(const math::tensor::MatMulNode& node);

bool same_problem(const MvmProblem& a, const MvmProblem& b);

/// The number of @p rows x @p columns matrices @p layout holds one after the other from element 0, dense and
/// row-major, or with @p transposed stored transposed, as dense row-major @p columns x @p rows matrices.
std::optional<int64_t>
dense_matrices(const math::tensor::TensorLayout& layout, int64_t rows, int64_t columns, bool transposed = false);

/// The problem of the Int8 MatMul @p node on the MVM, without its grid: dense operands, B row-major unless
/// @p b_transposed allows B stored transposed, and a result the program allocates.
std::optional<MvmProblem>
node_problem(const StructuredSDFG& sdfg, const math::tensor::MatMulNode& node, bool b_transposed = false);

/// The problem of the Int8 MatMul @p node on the grid @p planned plans for it, if the MVM runs it there, or else on
/// up to @p cores AI cores.
std::optional<MvmProblem> int8_problem(
    const Arch& target,
    const StructuredSDFG& sdfg,
    const math::tensor::MatMulNode& node,
    int64_t cores,
    const MvmGrid* planned
);

/// The problem of the Int8 MatMul @p node on @p grid, in panels of @p k_panel rows of B (0 for the largest each core's
/// IMC holds), if the MVM runs it so.
std::optional<MvmProblem> grid_problem(
    const Arch& target,
    const StructuredSDFG& sdfg,
    const math::tensor::MatMulNode& node,
    int64_t k_panel,
    const MvmGrid& grid
);

/// The problem of an Int8 matmul of an @p m x @p k tile of A with a @p k x @p n tile of B, which an AI core of @p
/// target keeps, if the MVM runs it on that core, in panels of B its IMC holds (see plan_panels).
std::optional<MvmProblem> tile_problem(const Arch& target, int64_t m, int64_t n, int64_t k);

/// @p node if it is a matmul the MVM runs as build_mvm emits it (see einsum::MvmEinsumTransform): `Y (+)= A @ B` of
/// int8 operands accumulated in int32 into float32 products, marked with ImplementationType_Axelera.
const math::tensor::MatMulNode* mvm_node(const data_flow::LibraryNode& node);
math::tensor::MatMulNode* mvm_node(data_flow::LibraryNode& node);

} // namespace docc::target::axelera::analysis
