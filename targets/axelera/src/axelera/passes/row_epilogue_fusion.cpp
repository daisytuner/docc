#include "docc/target/axelera/passes/row_epilogue_fusion.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <sdfg/analysis/users.h>
#include <sdfg/code_motion/transformations/block_fission.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/loops/transformations/map_collapse.h>
#include <sdfg/passes/dataflow/dead_data_elimination.h>
#include <sdfg/passes/dataflow/memlet_simplification.h>
#include <sdfg/reordering/transformations/loop_distribute.h>
#include <sdfg/reordering/transformations/map_fusion.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/for.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/types/array.h>
#include <sdfg/types/pointer.h>
#include <sdfg/types/scalar.h>
#include <sdfg/types/utils.h>
#include <sdfg/visitor/for_each.h>
#include <set>
#include <unordered_map>
#include <vector>
#include "docc/target/axelera/analysis/datapath_nest.h"
#include "docc/target/axelera/analysis/programs.h"
#include "docc/target/axelera/legality/legality.h"

namespace docc::target::axelera::passes {

using namespace sdfg;

namespace {

/// Whether @p next computes per row of @p rows, from elements at its counter of arrays that the blocks storing the
/// reduction's result of @p rows, or @p next itself, stored before.
bool is_row_epilogue(const StructuredSDFG& sdfg, structured_control_flow::Map& rows, structured_control_flow::Map& next) {
    if (!sdfg::symbolic::eq(next.init(), sdfg::symbolic::zero()) || !sdfg::symbolic::eq(next.stride(), sdfg::symbolic::one()) ||
        !sdfg::symbolic::eq(rows.init(), sdfg::symbolic::zero()) || !sdfg::symbolic::eq(rows.stride(), sdfg::symbolic::one()) ||
        !sdfg::symbolic::eq(next.num_iterations(), rows.num_iterations())) {
        return false;
    }
    std::set<std::string> available;
    for (size_t k = 2; k < rows.root().size(); ++k) {
        std::set<std::string> reads;
        analysis::accesses(rows.root().at(k), reads, available);
    }
    for (size_t k = 0; k < next.root().size(); ++k) {
        auto block = dynamic_cast<structured_control_flow::Block*>(&next.root().at(k));
        if (!block) {
            return false;
        }
        for (auto& memlet : block->dataflow().edges()) {
            auto read = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
            auto access = read ? read : dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
            if (!access || dynamic_cast<const data_flow::ConstantNode*>(access) ||
                dynamic_cast<const types::Scalar*>(&sdfg.type(access->data()))) {
                continue;
            }
            if (memlet.subset().size() != 1 || !sdfg::symbolic::eq(memlet.subset().at(0), next.indvar()) ||
                (read && !available.contains(access->data()))) {
                return false;
            }
        }
        std::set<std::string> reads;
        analysis::accesses(*block, reads, available);
    }
    return true;
}

} // namespace

bool RowEpilogueFusionPass::
    run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    fused_.clear();
    auto& sdfg = builder.subject();
    for (auto* sequence : analysis::sequential_scopes(sdfg.root())) {
        auto& root = *sequence;
        for (size_t p = 0; p + 1 < root.size(); ++p) {
            auto rows = dynamic_cast<structured_control_flow::Map*>(&root.at(p));
            if (!rows || !analysis::nested_reduction(*rows)) {
                continue;
            }
            for (;;) {
                // Blocks in between that touch nothing of the reduction, such as allocations, go before it.
                std::set<std::string> touched;
                analysis::accesses(*rows, touched, touched);
                auto q = p + 1;
                while (q < root.size() && dynamic_cast<structured_control_flow::Block*>(&root.at(q)) &&
                       std::ranges::none_of(
                           touched,
                           [&](auto& name) {
                               return analysis::touches(root.at(q), name);
                           }
                       )) {
                    ++q;
                }
                auto next = q < root.size() ? dynamic_cast<structured_control_flow::Map*>(&root.at(q)) : nullptr;
                if (!next || !is_row_epilogue(sdfg, *rows, *next)) {
                    break;
                }
                for (; p + 1 < q; ++p) {
                    builder.move_child(root, p + 1, root, p);
                }
                // docc's map fusion inlines the epilogue where the reduction stores its result.
                reordering::transformations::MapFusion fusion(*rows, *next, true, false, false);
                if (!fusion.can_be_applied(builder, analysis_manager)) {
                    break;
                }
                auto id = next->element_id();
                fusion.apply(builder, analysis_manager);
                analysis_manager.invalidate_all();
                // The fusion streams the result to the epilogue in a scalar; its store goes if nothing else reads it.
                sdfg::passes::DeadDataElimination().run(builder, analysis_manager);
                if (builder.find_element_by_id(id)) {
                    break;
                }
                fused_.insert(next);
            }
        }
    }
    return !fused_.empty();
}

} // namespace docc::target::axelera::passes
