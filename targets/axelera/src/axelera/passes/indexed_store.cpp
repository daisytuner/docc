#include "docc/target/axelera/passes/indexed_store.h"

#include <cmath>
#include <map>
#include <optional>
#include <ranges>
#include <sdfg/analysis/loop_analysis.h>
#include <sdfg/analysis/users.h>
#include <sdfg/code_motion/transformations/block_fission.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_node.h>
#include <sdfg/data_flow/library_nodes/math/blas/gemm_node.h>
#include <sdfg/data_flow/library_nodes/math/cmath/cmath_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/loops/passes/loop_branches.h>
#include <sdfg/loops/passes/map_delinearization.h>
#include <sdfg/loops/passes/trivial_loop_elimination_pass.h>
#include <sdfg/loops/transformations/trivial_loop_elimination.h>
#include <sdfg/parallelization/analysis/parallel_patterns.h>
#include <sdfg/passes/dataflow/constant_propagation.h>
#include <sdfg/passes/dataflow/dead_data_elimination.h>
#include <sdfg/passes/dataflow/tasklet_fusion.h>
#include <sdfg/passes/redundant_load_elimination_pass.h>
#include <sdfg/passes/structured_control_flow/block_fusion.h>
#include <sdfg/reordering/passes/component_distribution.h>
#include <sdfg/reordering/passes/perfect_loop_distribution.h>
#include <sdfg/reordering/transformations/loop_distribute.h>
#include <sdfg/structured_control_flow/for.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/tiles/transformations/local_storage.h>
#include <sdfg/types/array.h>
#include <sdfg/types/pointer.h>
#include <sdfg/visitor/for_each.h>
#include <set>
#include <unordered_map>
#include "docc/target/axelera/analysis/block_copies.h"
#include "docc/target/axelera/analysis/container_elements.h"
#include "docc/target/axelera/legality/legality.h"

namespace docc::target::axelera::passes {

using namespace sdfg;

bool IndexedStorePass::run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    std::set<std::string> loaded;
    visitor::for_each_block(sdfg.root(), [&](structured_control_flow::Block& block) {
        for (auto& scalar : analysis::loaded_scalars(sdfg, block)) {
            loaded.insert(scalar);
        }
    });
    auto selected = [&](const sdfg::symbolic::Expression& expr) {
        return std::ranges::any_of(SymEngine::free_symbols(*expr), [&](auto& symbol) {
            return loaded.contains(SymEngine::rcp_static_cast<const SymEngine::Symbol>(symbol)->get_name());
        });
    };
    bool applied = false;
    for (bool again = !loaded.empty(); again;) {
        again = false;
        for (auto* node : analysis_manager.get<sdfg::analysis::LoopAnalysis>().loops()) {
            auto map = dynamic_cast<structured_control_flow::Map*>(node);
            if (!map ||
                std::ranges::any_of(structured_control_flow::ControlFlowNode::parent_chain(*map), [&](auto* up) {
                    return up != map && dynamic_cast<structured_control_flow::Map*>(up) != nullptr;
                })) {
                continue;
            }
            auto& copy = analysis_manager.get<parallelization::ParallelPatterns>().copy(*map);
            if (!copy || !analysis::pointer_element(sdfg, copy->source) ||
                !analysis::pointer_element(sdfg, copy->target)) {
                continue;
            }
            auto& source = copy->source;
            auto& target = copy->target;
            auto from = sdfg::symbolic::expand(copy->source_layout.offset());
            auto to = sdfg::symbolic::expand(copy->target_layout.offset());
            // Stores at elements loaded scalars select, of elements at a fixed position: only the target's offset
            // uses symbols, and only selectors.
            auto symbols_only = [&](const sdfg::symbolic::Expression& expr, bool selectors) {
                return std::ranges::all_of(SymEngine::free_symbols(*expr), [&](auto& symbol) {
                    return selectors &&
                           loaded.contains(SymEngine::rcp_static_cast<const SymEngine::Symbol>(symbol)->get_name());
                });
            };
            if (!selected(to) || !symbols_only(to, true) || !symbols_only(from, false)) {
                continue;
            }
            // The target is of a known extent, which the RISC-V checks each store against: the program's own array, or
            // an argument, which the code generator either keeps on the device and updates in place (a state
            // argument) or starts as a copy of the caller's array.
            auto extent = analysis::container_elements(sdfg, analysis_manager, target);
            if (!extent || *extent <= 0) {
                continue;
            }
            // Each level's count and steps on both sides, constant.
            std::vector<std::tuple<int64_t, int64_t, int64_t>> steps;
            for (size_t k = 0; k < copy->axes.size(); ++k) {
                auto count = sdfg::symbolic::constant(copy->source_layout.shape()[k]);
                auto sr = sdfg::symbolic::constant(copy->source_layout.strides()[k]);
                auto sw = sdfg::symbolic::constant(copy->target_layout.strides()[k]);
                if (!count || !sr || !sw) {
                    steps.clear();
                    break;
                }
                steps.emplace_back(*count, *sr, *sw);
            }
            if (steps.empty()) {
                continue;
            }
            // A nest not contiguous along its innermost loop, such as one scale per head of a token, stores one
            // element per row.
            if (std::get<1>(steps.back()) != 1 || std::get<2>(steps.back()) != 1) {
                steps.emplace_back(1, 1, 1);
            }
            int64_t rows = 1;
            for (size_t k = 0; k + 1 < steps.size(); ++k) {
                rows *= std::get<0>(steps[k]);
            }
            if (rows > 64) {
                continue;
            }
            auto elements = std::get<0>(steps.back());
            auto& parent = static_cast<structured_control_flow::Sequence&>(*map->get_parent());
            types::Pointer flat(types::Scalar(copy->element));
            for (int64_t row = 0; row < rows; ++row) {
                int64_t rest = row, read_offset = 0, write_offset = 0;
                for (size_t k = steps.size() - 1; k-- > 0;) {
                    auto [count, sr, sw] = steps[k];
                    read_offset += (rest % count) * sr;
                    write_offset += (rest % count) * sw;
                    rest /= count;
                }
                auto& block = builder.add_block_before(parent, *map, map->debug_info());
                math::tensor::TensorLayout
                    x({sdfg::symbolic::integer(elements)},
                      {sdfg::symbolic::one()},
                      sdfg::symbolic::expand(sdfg::symbolic::add(from, sdfg::symbolic::integer(read_offset))));
                math::tensor::TensorLayout
                    y({sdfg::symbolic::integer(elements)},
                      {sdfg::symbolic::one()},
                      sdfg::symbolic::expand(sdfg::symbolic::add(to, sdfg::symbolic::integer(write_offset))));
                auto& copy = builder.add_library_node<math::tensor::TensorCopyNode>(block, map->debug_info(), x, y);
                builder.add_computational_memlet(block, builder.add_access(block, source), copy, "X", {}, flat);
                builder.add_computational_memlet(block, builder.add_access(block, target), copy, "Y", {}, flat);
            }
            builder.remove_child(parent, parent.index(*map));
            analysis_manager.invalidate_all();
            applied = again = true;
            break;
        }
    }
    return applied;
}

} // namespace docc::target::axelera::passes
