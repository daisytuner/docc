#include "docc/target/axelera/analysis/datapath_nest.h"

#include <algorithm>
#include <optional>
#include <sdfg/analysis/loop_analysis.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/loops/transformations/loop_tiling.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/types/pointer.h>
#include <sdfg/visitor/for_each.h>
#include <set>
#include <vector>
#include "docc/target/axelera/analysis/core_plan.h"
#include "docc/target/axelera/codegen/datapath.h"
#include "docc/target/axelera/legality/legality.h"
#include "docc/target/axelera/machine.h"
#include "docc/target/axelera/options.h"
#include "docc/target/axelera/plugin.h"

namespace docc::target::axelera::analysis {

using namespace sdfg;

namespace {

/// Loops along the deepest branch under @p node, counting @p node if it is one.
size_t nest_depth(structured_control_flow::ControlFlowNode& node) {
    size_t depth = 0;
    if (auto sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t k = 0; k < sequence->size(); ++k) {
            depth = std::max(depth, nest_depth(sequence->at(k)));
        }
    } else if (auto branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t k = 0; k < branches->size(); ++k) {
            depth = std::max(depth, nest_depth(branches->at(k).first));
        }
    } else if (auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        depth = 1 + nest_depth(loop->root());
    }
    return depth;
}

} // namespace

structured_control_flow::Map* row_body(structured_control_flow::StructuredLoop& loop) {
    return loop.root().size() == 1 ? dynamic_cast<structured_control_flow::Map*>(&loop.root().at(0)) : nullptr;
}

structured_control_flow::Reduce* nested_reduction(structured_control_flow::Map& map) {
    auto& body = map.root();
    if (body.size() < 3 || !dynamic_cast<structured_control_flow::Block*>(&body.at(0))) {
        return nullptr;
    }
    for (size_t k = 2; k < body.size(); ++k) {
        if (!dynamic_cast<structured_control_flow::Block*>(&body.at(k))) {
            return nullptr;
        }
    }
    return dynamic_cast<structured_control_flow::Reduce*>(&body.at(1));
}

DatapathNest datapath_nest(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop
) {
    auto map = dynamic_cast<structured_control_flow::Map*>(&loop);
    if (auto reduce = map ? analysis::nested_reduction(*map) : nullptr) {
        legality::ReductionNest nest;
        legality::LaneSpace space;
        legality::reduction_nest_obstacle(sdfg, analysis_manager, *map, nest, space);
        return nest == legality::ReductionNest::Row ? DatapathNest{reduce, &loop} : DatapathNest{&loop};
    }
    if (auto inner = row_body(loop)) {
        return {inner, &loop};
    }
    return {&loop};
}

BatchedNest batched_nest(structured_control_flow::StructuredLoop& loop) {
    BatchedNest result{{}, &loop};
    while (nest_depth(*result.nest) > 2) {
        auto map = dynamic_cast<structured_control_flow::Map*>(result.nest);
        auto inner = map ? row_body(*map) : nullptr;
        if (!inner) {
            break;
        }
        result.batch.push_back(map);
        result.nest = inner;
    }
    return result;
}

/// The outermost map of @p batched whose iterations split evenly over @p cores, if more than one.
structured_control_flow::Map* batch_split(const BatchedNest& batched, int64_t cores) {
    if (cores < 2) {
        return nullptr;
    }
    for (auto* map : batched.batch) {
        if (SymEngine::down_cast<const SymEngine::Integer&>(*map->num_iterations()).as_int() % cores == 0) {
            return map;
        }
    }
    return nullptr;
}

/// The pointers whose elements vary with both the row and the lane of @p nest, which staging copies tile by tile, and
/// in @p planned the grid the partition planned for the first one it writes, or else for the first one it reads: a
/// step writing values handed on after planning, such as the products' sums, takes the grid of what it reads.
std::set<std::string> staged_matrices(StructuredSDFG& sdfg, const DatapathNest& nest, std::optional<MvmGrid>* planned) {
    std::set<std::string> matrices;
    std::optional<MvmGrid> read;
    visitor::for_each_block(nest.rows->root(), [&](structured_control_flow::Block& block) {
        for (auto& memlet : block.dataflow().edges()) {
            for (auto* node : {&memlet.src(), &memlet.dst()}) {
                auto access = dynamic_cast<const data_flow::AccessNode*>(node);
                if (!access || dynamic_cast<const data_flow::ConstantNode*>(access) ||
                    !dynamic_cast<const types::Pointer*>(&sdfg.type(access->data()))) {
                    continue;
                }
                auto varies = [&](const sdfg::symbolic::Symbol& counter) {
                    return std::ranges::any_of(memlet.subset(), [&](auto& index) {
                        return sdfg::symbolic::uses(index, counter);
                    });
                };
                if (varies(nest.rows->indvar()) && varies(nest.lanes->indvar())) {
                    matrices.insert(access->data());
                    if (planned && node == &memlet.dst() && !*planned) {
                        *planned = planned_grid(sdfg, access->data());
                    }
                    if (planned && node == &memlet.src() && !read) {
                        read = planned_grid(sdfg, access->data());
                    }
                }
            }
        }
    });
    if (planned && !*planned) {
        *planned = read;
    }
    return matrices;
}

/// The most cores up to @p cores that @p loop splits over evenly: its rows, PWORDs, or a map around it.
} // namespace docc::target::axelera::analysis
