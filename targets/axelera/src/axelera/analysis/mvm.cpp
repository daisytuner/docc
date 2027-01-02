#include "docc/target/axelera/analysis/mvm.h"
#include "docc/target/axelera/plugin.h"

#include <array>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <sdfg/analysis/users.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/math/blas/gemm_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/deepcopy/structured_sdfg_deep_copy.h>
#include <sdfg/fp_math/contractions/row_major_operand.h>
#include <sdfg/fp_math/transformations/quantize_contraction.h>
#include <sdfg/loops/transformations/loop_tiling.h>
#include <sdfg/passes/structured_control_flow/sequence_fusion.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/for.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/while.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/tiles/transformations/local_storage.h>
#include <sdfg/tiles/transformations/software_pipelining.h>
#include <sdfg/types/array.h>
#include <sdfg/types/pointer.h>
#include <sdfg/types/scalar.h>
#include <sdfg/visitor/for_each.h>
#include <utility>
#include <vector>
#include "docc/target/axelera/analysis/mvm.h"

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <set>


#include "docc/target/axelera/machine.h"

namespace docc::target::axelera::analysis {

/// The rows of B per IMC load: the most whole PWORDs dividing @p k that the MVM reduces at once and, with @p columns
/// of B unless 0, the IMC holds; 0 if none.
int64_t largest_panel(const Arch& target, int64_t k, int64_t columns) {
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    for (auto panel = std::min(k, target.max_mvm_reduction()) / lanes * lanes; panel > 0; panel -= lanes) {
        if (k % panel == 0 && (columns == 0 || panel * columns <= target.imc_bytes())) {
            return panel;
        }
    }
    return 0;
}

/// Whether the MVM runs @p problem: it works on whole PWORDs of the reduction and of each core's result columns, and
/// each core's IMC holds its panels of B.
bool fits_mvm(const Arch& target, const MvmProblem& problem) {
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    if (problem.row_cores < 1 || problem.column_cores < 1 || problem.batch_cores < 1 || problem.k_panel <= 0 ||
        problem.batch % problem.batch_cores != 0) {
        return false;
    }
    if (problem.m % problem.row_cores != 0 || problem.n % (problem.column_cores * lanes) != 0) {
        return false;
    }
    auto columns = problem.panel_columns();
    return problem.k_panel % lanes == 0 && problem.k_panel <= target.max_mvm_reduction() &&
           problem.k % problem.k_panel == 0 && columns > 0 && columns % lanes == 0 &&
           columns <= problem.core_columns() && problem.k_panel * columns <= target.imc_bytes();
}

bool plan_panels(const Arch& target, MvmProblem& problem) {
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    problem.n_panel = 0;
    if (problem.column_cores < 1 || problem.n % problem.column_cores != 0) {
        problem.k_panel = 0;
        return false;
    }
    auto columns = problem.core_columns();
    problem.k_panel = largest_panel(target, problem.k, columns);
    if (problem.k_panel > 0) {
        return true;
    }
    // The largest panel of K the MVM reduces at once, all of it if it can, by as few panels of whole PWORDs of the
    // core's columns as the IMC holds with it, all as wide but the last.
    auto rows = largest_panel(target, problem.k, 0);
    auto widest = rows == 0 ? 0 : std::min(columns, target.imc_bytes() / rows) / lanes;
    if (widest > 0 && columns % lanes == 0) {
        auto pwords = columns / lanes;
        auto panels = (pwords + widest - 1) / widest;
        problem.k_panel = rows;
        problem.n_panel = (pwords + panels - 1) / panels * lanes;
        return true;
    }
    return false;
}

namespace {

/// A split of an MVM's rows, columns and matrices over AI cores, and what it costs.
struct MvmSplit {
    int64_t batch = 1, rows = 1, columns = 1;
    int64_t cost = 0;
};

/**
 * The splits of @p problem over exactly @p cores AI cores, the least costly first: what each core loads, its rows of
 * A and the scales of their rows, a PWORD each, as int8 and float32, its columns of B and their scales, and its block
 * of C in float32, of each of its matrices of a batch, plus @p chunk bytes for each contiguous run past the first of
 * each of these blocks. The reduction does not split, and the columns split only into whole PWORDs.
 */
std::vector<MvmSplit> mvm_splits(const MvmProblem& problem, int64_t cores, int64_t chunk) {
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    auto divisors = [](int64_t extent) {
        std::vector<int64_t> found;
        for (int64_t d = 1; d * d <= extent; ++d) {
            if (extent % d == 0) {
                found.push_back(d);
                if (d != extent / d) {
                    found.push_back(extent / d);
                }
            }
        }
        std::ranges::sort(found, std::greater<>());
        return found;
    };
    // The operands as their dimensions, outermost first: per dimension its extent and how many cores split it.
    struct Dimension {
        int64_t extent;
        int64_t MvmSplit::* split;
    };
    struct Operand {
        std::vector<Dimension> dimensions;
        int64_t element_bytes;
    };
    std::vector<Dimension> batch;
    if (problem.batch > 1) {
        batch.push_back({problem.batch, &MvmSplit::batch});
    }
    auto with_batch = [&](std::vector<Dimension> dimensions) {
        dimensions.insert(dimensions.begin(), batch.begin(), batch.end());
        return dimensions;
    };
    Dimension rows{problem.m, &MvmSplit::rows}, columns{problem.n, &MvmSplit::columns}, reduction{problem.k, nullptr};
    std::vector<Operand> operands{
        {with_batch({rows, reduction}), 1},
        {{rows}, 4 * lanes},
        {with_batch({reduction, columns}), 1},
        {{columns}, 4},
        {with_batch({rows, columns}), 4},
    };
    auto split_of = [](const MvmSplit& split, const Dimension& dimension) {
        return dimension.split ? split.*dimension.split : int64_t{1};
    };
    std::vector<MvmSplit> splits;
    auto add = [&](MvmSplit split) {
        for (auto& operand : operands) {
            int64_t elements = 1;
            std::optional<size_t> innermost_split;
            for (size_t d = 0; d < operand.dimensions.size(); ++d) {
                elements *= operand.dimensions[d].extent / split_of(split, operand.dimensions[d]);
                if (split_of(split, operand.dimensions[d]) > 1) {
                    innermost_split = d;
                }
            }
            split.cost += elements * operand.element_bytes;
            if (innermost_split) {
                int64_t runs = 1;
                for (size_t d = 0; d < *innermost_split; ++d) {
                    runs *= operand.dimensions[d].extent / split_of(split, operand.dimensions[d]);
                }
                split.cost += (runs - 1) * chunk;
            }
        }
        splits.push_back(split);
    };
    for (auto b : problem.batch > 1 ? divisors(problem.batch) : std::vector<int64_t>{1}) {
        for (auto i : divisors(problem.m)) {
            for (auto j : divisors(problem.n)) {
                if (b * i * j == cores && (j == 1 || (problem.n / j) % lanes == 0)) {
                    add({b, i, j});
                }
            }
        }
    }
    std::ranges::stable_sort(splits, {}, &MvmSplit::cost);
    return splits;
}

} // namespace

/**
 * @p problem on the grid of AI cores, among the most up to @p cores that run it, whose cores load the fewest bytes
 * (see mvm_splits). Grids reducing over all of K at once come first, as panels of K accumulate their products in
 * memory.
 */
std::optional<MvmProblem> on_cores(const Arch& target, MvmProblem problem, int64_t cores) {
    for (auto count = std::max<int64_t>(cores, 1); count >= 1; --count) {
        auto splits = mvm_splits(problem, count, target.dma_chunk_bytes());
        for (bool whole : {true, false}) {
            for (auto& split : splits) {
                problem.row_cores = split.rows;
                problem.column_cores = split.columns;
                problem.batch_cores = split.batch;
                // The datapaths around the MVM split a batch's matrices over the cores if they divide evenly, else
                // each matrix's rows, which the MVM's cores then match.
                if (problem.batch > 1 && (problem.batch % count == 0 ? problem.batch_cores != count
                                                                     : problem.cores() != problem.row_cores)) {
                    continue;
                }
                if (plan_panels(target, problem) && (!whole || problem.k_panel == problem.k) &&
                    fits_mvm(target, problem)) {
                    return problem;
                }
            }
        }
    }
    return std::nullopt;
}

/// The Int8 MatMul nodes in @p scope.
std::vector<math::tensor::MatMulNode*> int8_matmuls(structured_control_flow::ControlFlowNode& scope) {
    std::vector<math::tensor::MatMulNode*> found;
    visitor::for_each_block(scope, [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            auto matmul = dynamic_cast<math::tensor::MatMulNode*>(node);
            if (matmul && matmul->input_type() == types::PrimitiveType::Int8 && !mvm_node(*matmul)) {
                found.push_back(matmul);
            }
        }
    });
    return found;
}

/// The containers @p node reads as A and B and writes as Y.
std::array<std::string, 3> operands(const math::tensor::MatMulNode& node) {
    std::array<std::string, 3> names;
    for (auto& memlet : node.get_parent().in_edges(node)) {
        auto& data = static_cast<const data_flow::AccessNode&>(memlet.src()).data();
        names.at(memlet.dst_conn() == "A" ? 0 : memlet.dst_conn() == "B" ? 1 : 2) = data;
    }
    return names;
}

bool same_problem(const MvmProblem& a, const MvmProblem& b) {
    return a.m == b.m && a.n == b.n && a.k == b.k && a.k_panel == b.k_panel && a.n_panel == b.n_panel &&
           a.row_cores == b.row_cores && a.column_cores == b.column_cores && a.batch == b.batch &&
           a.batch_cores == b.batch_cores && a.b_transposed == b.b_transposed;
}

std::optional<int64_t>
dense_matrices(const math::tensor::TensorLayout& layout, int64_t rows, int64_t columns, bool transposed) {
    auto dims = layout.dims();
    if (dims < 2 || sdfg::symbolic::constant(layout.get_dim(dims - 2)) != rows ||
        sdfg::symbolic::constant(layout.get_dim(dims - 1)) != columns ||
        !(transposed ? layout.has_transposed_strides_no_padding() : layout.has_linear_accesses_no_padding())) {
        return std::nullopt;
    }
    auto elements = sdfg::symbolic::constant(layout.total_elements());
    if (!elements) {
        return std::nullopt;
    }
    return *elements / (rows * columns);
}

/// The problem of the Int8 MatMul @p node on the MVM, without its grid: dense operands, B row-major unless
/// @p b_transposed allows B stored transposed, and a result the program allocates.
std::optional<MvmProblem> node_problem(const StructuredSDFG& sdfg, const math::tensor::MatMulNode& node, bool b_transposed) {
    auto m = sdfg::symbolic::constant(node.m());
    auto n = sdfg::symbolic::constant(node.n());
    auto k = sdfg::symbolic::constant(node.k());
    if (node.input_type() != types::PrimitiveType::Int8 || node.accumulator_type() != types::PrimitiveType::Int32 ||
        node.output_type() != types::PrimitiveType::Int32 || !m || !n || !k || node.get_parent().in_degree(node) != 3 ||
        !dense_matrices(node.layout_a(), *m, *k) ||
        !(dense_matrices(node.layout_b(), *k, *n) || (b_transposed && dense_matrices(node.layout_b(), *k, *n, true))) ||
        !dense_matrices(node.layout_y(), *m, *n) || !sdfg.is_transient(operands(node)[2])) {
        return std::nullopt;
    }
    auto batch = *dense_matrices(node.layout_y(), *m, *n);
    if (dense_matrices(node.layout_a(), *m, *k) != batch) {
        return std::nullopt;
    }
    return MvmProblem{.m = *m, .n = *n, .k = *k, .batch = batch};
}

/// The problem of the Int8 MatMul @p node on the grid @p planned plans for it, if the MVM runs it there, or else on
/// up to @p cores AI cores.
std::optional<MvmProblem> int8_problem(
    const Arch& target,
    const StructuredSDFG& sdfg,
    const math::tensor::MatMulNode& node,
    int64_t cores,
    const MvmGrid* planned
) {
    auto problem = node_problem(sdfg, node);
    auto b_matrices = problem ? dense_matrices(node.layout_b(), problem->k, problem->n) : std::nullopt;
    if (problem && !b_matrices) {
        b_matrices = dense_matrices(node.layout_b(), problem->k, problem->n, true);
    }
    if (!problem || b_matrices != problem->batch) {
        return std::nullopt;
    }
    if (planned && problem->n % planned->column_cores == 0) {
        auto grid = *problem;
        grid.row_cores = planned->row_cores;
        grid.column_cores = planned->column_cores;
        if (plan_panels(target, grid) && fits_mvm(target, grid)) {
            return grid;
        }
    }
    return on_cores(target, *problem, cores);
}

/// The problem of the Int8 MatMul @p node on @p grid, in panels of @p k_panel rows of B (0 for the largest each core's
/// IMC holds), if the MVM runs it so.
std::optional<MvmProblem> grid_problem(
    const Arch& target,
    const StructuredSDFG& sdfg,
    const math::tensor::MatMulNode& node,
    int64_t k_panel,
    const MvmGrid& grid
) {
    auto problem = node_problem(sdfg, node, /*b_transposed=*/true);
    if (!problem || problem->batch != 1 || grid.row_cores < 1 || grid.column_cores < 1) {
        return std::nullopt;
    }
    problem->row_cores = grid.row_cores;
    problem->column_cores = grid.column_cores;
    if (grid.planned) {
        problem = on_cores(target, *problem, grid.cores());
    } else if (k_panel != 0) {
        problem->k_panel = k_panel;
    } else {
        plan_panels(target, *problem);
    }
    if (!problem || !fits_mvm(target, *problem)) {
        return std::nullopt;
    }
    return problem;
}

std::optional<MvmProblem> tile_problem(const Arch& target, int64_t m, int64_t n, int64_t k) {
    MvmProblem problem{.m = m, .n = n, .k = k};
    if (!plan_panels(target, problem) || !fits_mvm(target, problem)) {
        return std::nullopt;
    }
    return problem;
}

const math::tensor::MatMulNode* mvm_node(const data_flow::LibraryNode& node) {
    auto matmul = dynamic_cast<const math::tensor::MatMulNode*>(&node);
    if (!matmul || matmul->implementation_type() != ImplementationType_Axelera ||
        matmul->input_type() != types::PrimitiveType::Int8 || matmul->output_type() != types::PrimitiveType::Float) {
        return nullptr;
    }
    return matmul;
}

math::tensor::MatMulNode* mvm_node(data_flow::LibraryNode& node) {
    return const_cast<math::tensor::MatMulNode*>(mvm_node(std::as_const(node)));
}

} // namespace docc::target::axelera::analysis
