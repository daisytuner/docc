#include "docc/target/axelera/passes/row_collapse.h"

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
#include <sdfg/symbolic/polynomials.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/tiles/transformations/local_storage.h>
#include <sdfg/types/array.h>
#include <sdfg/types/pointer.h>
#include <sdfg/visitor/for_each.h>
#include <set>
#include <unordered_map>
#include "docc/target/axelera/machine.h"

namespace docc::target::axelera::passes {

using namespace sdfg;

bool RowCollapsePass::run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    bool applied = false;
    for (bool again = true; again;) {
        again = false;
        for (auto* node : analysis_manager.get<sdfg::analysis::LoopAnalysis>().loops()) {
            auto outer = dynamic_cast<structured_control_flow::Map*>(node);
            auto inner = outer && outer->root().size() == 1
                             ? dynamic_cast<structured_control_flow::Map*>(&outer->root().at(0))
                             : nullptr;
            if (!inner) {
                continue;
            }
            auto rows = sdfg::symbolic::constant(outer->num_iterations());
            auto columns = sdfg::symbolic::constant(inner->num_iterations());
            if (!rows || !columns || *rows < 2 || *columns < 2) {
                continue;
            }
            // Rows of fewer elements than whole PWORDs, such as a result per head and token, which whole PWORDs of
            // rows together fill; rows that fill whole PWORDs keep their levels, which the schedule plans on.
            auto lanes = static_cast<int64_t>(PWORD_LANES);
            if (*columns % lanes == 0 || (*rows * *columns) % lanes != 0) {
                continue;
            }
            bool unit = true;
            for (auto* map : {outer, inner}) {
                unit &= sdfg::symbolic::eq(map->init(), sdfg::symbolic::zero()) && sdfg::symbolic::eq(map->stride(), sdfg::symbolic::one());
            }
            if (!unit) {
                continue;
            }
            auto a = outer->indvar(), b = inner->indvar();
            // The counters only address memory, and every address uses them as one counter over rows * columns.
            auto& users = analysis_manager.get<sdfg::analysis::Users>();
            sdfg::analysis::UsersView inside(users, inner->root());
            bool addresses_only = true;
            for (auto& counter : {a, b}) {
                for (auto* use : inside.uses(counter->get_name())) {
                    addresses_only &= dynamic_cast<data_flow::Memlet*>(use->element()) != nullptr;
                }
            }
            sdfg::symbolic::ExpressionMapping origin{{a, sdfg::symbolic::zero()}, {b, sdfg::symbolic::zero()}};
            visitor::for_each_block(inner->root(), [&](structured_control_flow::Block& block) {
                for (auto& memlet : block.dataflow().edges()) {
                    for (auto& index : memlet.subset()) {
                        auto expr = sdfg::symbolic::expand(index);
                        auto base = sdfg::symbolic::expand(sdfg::symbolic::subs(expr, origin));
                        auto step = [&](const sdfg::symbolic::Symbol& counter) {
                            return sdfg::symbolic::constant(sdfg::symbolic::affine_decomposition(expr, counter, true).coeff);
                        };
                        auto ca = step(a), cb = step(b);
                        addresses_only &= ca && cb && *ca == *columns * *cb &&
                                          sdfg::symbolic::
                                              eq(expr,
                                                 sdfg::symbolic::expand(
                                                     sdfg::symbolic::
                                                         add(base,
                                                             sdfg::symbolic::
                                                                 add(sdfg::symbolic::mul(sdfg::symbolic::integer(*ca), a),
                                                                     sdfg::symbolic::mul(sdfg::symbolic::integer(*cb), b)))
                                                 ));
                    }
                }
            });
            if (!addresses_only) {
                continue;
            }
            // b runs over all rows; a, whose part b now carries, stays at zero in a single iteration.
            builder.update_loop(
                *inner,
                b,
                sdfg::symbolic::Lt(b, sdfg::symbolic::integer(*rows * *columns)),
                sdfg::symbolic::zero(),
                sdfg::symbolic::add(b, sdfg::symbolic::one())
            );
            inner->root().replace(a, sdfg::symbolic::zero());
            builder.update_loop(
                *outer, a, sdfg::symbolic::Lt(a, sdfg::symbolic::one()), sdfg::symbolic::zero(), sdfg::symbolic::add(a, sdfg::symbolic::one())
            );
            analysis_manager.invalidate_all();
            loops::transformations::TrivialLoopElimination elimination(*outer);
            if (elimination.can_be_applied(builder, analysis_manager)) {
                elimination.apply(builder, analysis_manager);
                analysis_manager.invalidate_all();
            }
            applied = again = true;
            break;
        }
    }
    return applied;
}

} // namespace docc::target::axelera::passes
