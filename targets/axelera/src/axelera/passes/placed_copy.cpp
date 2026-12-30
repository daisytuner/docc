#include "docc/target/axelera/passes/placed_copy.h"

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

namespace docc::target::axelera::passes {

using namespace sdfg;

bool PlacedCopyPass::run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    bool applied = false;
    for (bool converted = true; converted;) {
        converted = false;
        for (auto* node : analysis_manager.get<sdfg::analysis::LoopAnalysis>().loops()) {
            auto* loop = dynamic_cast<structured_control_flow::For*>(node);
            // A single iteration has nothing to replay.
            auto count = loop ? analysis::constant_trips(*loop) : std::nullopt;
            if (!count || *count < 2 || !analysis::replays_better(builder.subject(), analysis_manager, *loop)) {
                continue;
            }
            auto copies = analysis::placed_copies(builder.subject(), analysis_manager, *loop);
            for (auto* map : copies) {
                auto copy = *analysis::placed_copy(builder.subject(), analysis_manager, *map, loop->indvar());
                auto& body = loop->root();
                auto& block = builder.add_block_before(body, *map, map->debug_info());
                math::tensor::TensorLayout from({sdfg::symbolic::integer(copy.extent)}, {sdfg::symbolic::one()}, copy.from);
                math::tensor::TensorLayout to({sdfg::symbolic::integer(copy.extent)}, {sdfg::symbolic::one()}, copy.to);
                auto& node = builder.add_library_node<math::tensor::TensorCopyNode>(block, map->debug_info(), from, to);
                types::Pointer flat(types::Scalar(copy.element));
                builder.add_computational_memlet(block, builder.add_access(block, copy.source), node, "X", {}, flat);
                builder.add_computational_memlet(block, builder.add_access(block, copy.target), node, "Y", {}, flat);
                builder.remove_child(body, body.index(*map));
            }
            if (!copies.empty()) {
                analysis_manager.invalidate_all();
                applied = converted = true;
                break;
            }
        }
    }
    return applied;
}

} // namespace docc::target::axelera::passes
