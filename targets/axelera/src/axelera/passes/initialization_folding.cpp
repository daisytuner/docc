#include "docc/target/axelera/passes/initialization_folding.h"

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

/// A constant assigned to elements of an array.
struct Fill {
    std::string container;
    const data_flow::ConstantNode* value = nullptr;
    data_flow::Subset subset;
};

/// The constant @p node assigns, if it is a block holding nothing but `c[e] = v`.
Fill constant_assignment(structured_control_flow::ControlFlowNode& node) {
    auto block = dynamic_cast<structured_control_flow::Block*>(&node);
    if (!block || std::ranges::distance(block->dataflow().nodes()) != 3) {
        return {};
    }
    auto& dataflow = block->dataflow();
    for (auto& memlet : dataflow.edges()) {
        auto tasklet = dynamic_cast<const data_flow::Tasklet*>(&memlet.src());
        auto access = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
        if (!tasklet || !access || tasklet->code() != data_flow::TaskletCode::assign) {
            continue;
        }
        if (auto value = dynamic_cast<const data_flow::ConstantNode*>(&(*dataflow.in_edges(*tasklet).begin()).src())) {
            return {access->data(), value, memlet.subset()};
        }
    }
    return {};
}

/// The contiguous block of elements, its first and its size, that @p index addresses over the perfect nest of unit-step
/// maps @p levels, each element once; none if it does not.
std::optional<std::pair<sdfg::symbolic::Expression, int64_t>>
covered_block(const std::vector<structured_control_flow::Map*>& levels, const sdfg::symbolic::Expression& index) {
    sdfg::symbolic::ExpressionMapping zero;
    for (auto* level : levels) {
        if (!sdfg::symbolic::eq(level->init(), sdfg::symbolic::zero()) || !sdfg::symbolic::eq(level->stride(), sdfg::symbolic::one())) {
            return std::nullopt;
        }
        zero[level->indvar()] = sdfg::symbolic::zero();
    }
    auto expr = sdfg::symbolic::expand(index);
    std::vector<std::pair<int64_t, int64_t>> digits;
    for (auto* level : levels) {
        auto count = sdfg::symbolic::constant(level->num_iterations());
        if (!count || *count < 1) {
            return std::nullopt;
        }
        auto next = sdfg::symbolic::subs(expr, level->indvar(), sdfg::symbolic::add(level->indvar(), sdfg::symbolic::one()));
        auto step = sdfg::symbolic::constant(sdfg::symbolic::expand(sdfg::symbolic::sub(next, expr)));
        if (*count == 1) {
            continue;
        }
        if (!step || *step <= 0) {
            return std::nullopt;
        }
        digits.emplace_back(*step, *count);
    }
    std::ranges::sort(digits);
    int64_t span = 1;
    for (auto& [step, count] : digits) {
        if (step != span) {
            return std::nullopt;
        }
        span *= count;
    }
    return std::make_pair(sdfg::symbolic::expand(sdfg::symbolic::subs(expr, zero)), span);
}

/// The constant @p node fills element @p subset of an array with, @p subset in terms of the counters of @p maps: a
/// block `c[subset] = v` without maps, else a nest of maps over as many iterations as @p maps, and maps of a single
/// iteration inside them, whose block sets the same element.
Fill fill_of(
    structured_control_flow::ControlFlowNode& node,
    const std::vector<structured_control_flow::Map*>& maps,
    const data_flow::Subset& subset
) {
    // A nest of other levels, such as one the row levels of the reduction's nest were collapsed in but not its own,
    // fills the same elements if it covers the same contiguous block, each element once.
    std::vector<structured_control_flow::Map*> levels;
    auto* inner = &node;
    while (auto map = dynamic_cast<structured_control_flow::Map*>(inner)) {
        levels.push_back(map);
        inner = map->root().size() == 1 ? &map->root().at(0) : nullptr;
    }
    if (inner && levels.size() != maps.size()) {
        auto fill = constant_assignment(*inner);
        if (fill.value && fill.subset.size() == 1 && subset.size() == 1) {
            auto filled = covered_block(levels, fill.subset[0]);
            auto read = covered_block(maps, subset[0]);
            if (filled && read && filled->second == read->second && sdfg::symbolic::eq(filled->first, read->first)) {
                return fill;
            }
        }
    }
    auto* current = &node;
    sdfg::symbolic::ExpressionMapping counters;
    for (auto* map : maps) {
        auto fill_map = dynamic_cast<structured_control_flow::Map*>(current);
        if (!fill_map || fill_map->root().size() != 1 || !sdfg::symbolic::eq(fill_map->init(), sdfg::symbolic::zero()) ||
            !sdfg::symbolic::eq(fill_map->stride(), sdfg::symbolic::one()) || !sdfg::symbolic::eq(map->init(), sdfg::symbolic::zero()) ||
            !sdfg::symbolic::eq(map->stride(), sdfg::symbolic::one()) ||
            !sdfg::symbolic::eq(fill_map->num_iterations(), map->num_iterations())) {
            return {};
        }
        counters[fill_map->indvar()] = map->indvar();
        current = &fill_map->root().at(0);
    }
    // Maps of a single iteration, such as over the kept axis of a reduction with keepdim, select one element.
    while (auto single = dynamic_cast<structured_control_flow::Map*>(current)) {
        if (single->root().size() != 1 || !sdfg::symbolic::eq(single->num_iterations(), sdfg::symbolic::one())) {
            return {};
        }
        counters[single->indvar()] = single->init();
        current = &single->root().at(0);
    }
    auto fill = constant_assignment(*current);
    bool same = fill.subset.size() == subset.size() && std::ranges::equal(fill.subset, subset, [&](auto& a, auto& b) {
                    return sdfg::symbolic::eq(sdfg::symbolic::expand(sdfg::symbolic::subs(a, counters)), sdfg::symbolic::expand(b));
                });
    return same ? fill : Fill{};
}

/// The memlet loading an array element into the accumulator of @p reduce in @p block, which holds nothing but
/// `acc = c[e]`, as scalar promotion initializes the accumulator.
data_flow::Memlet* accumulator_load(structured_control_flow::Block& block, structured_control_flow::Reduce& reduce) {
    auto& dataflow = block.dataflow();
    if (std::ranges::distance(dataflow.nodes()) != 3 || reduce.reductions().size() != 1) {
        return nullptr;
    }
    data_flow::Memlet* load = nullptr;
    bool stores_accumulator = false;
    for (auto& memlet : dataflow.edges()) {
        if (auto access = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst())) {
            stores_accumulator = access->data() == reduce.reductions().front().container;
        } else if (!memlet.subset().empty()) {
            load = &memlet;
        }
    }
    return stores_accumulator ? load : nullptr;
}

} // namespace

bool InitializationFoldingPass::
    run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    removed_.clear();
    auto& sdfg = builder.subject();
    for (auto* sequence : analysis::sequential_scopes(sdfg.root())) {
        auto& root = *sequence;
        for (size_t p = 0; p < root.size(); ++p) {
            auto map = dynamic_cast<structured_control_flow::Map*>(&root.at(p));
            std::vector<structured_control_flow::Map*> maps;
            if (map) {
                auto batched = analysis::batched_nest(*map);
                maps = batched.batch;
                maps.push_back(static_cast<structured_control_flow::Map*>(batched.nest));
            }
            auto& scope = map ? maps.back()->root() : root;
            // The position in scope of the reduction's init block, and the first position at the top level before it.
            size_t j = map ? 0 : p;
            size_t q = p;
            data_flow::Memlet* load = nullptr;
            structured_control_flow::Block* init = nullptr;
            for (; j + 1 < scope.size() && (map || j == p); ++j) {
                init = dynamic_cast<structured_control_flow::Block*>(&scope.at(j));
                auto reduce = dynamic_cast<structured_control_flow::Reduce*>(&scope.at(j + 1));
                load = init && reduce ? accumulator_load(*init, *reduce) : nullptr;
                if (load) {
                    break;
                }
            }
            if (!load) {
                continue;
            }
            auto container = static_cast<const data_flow::AccessNode&>(load->src()).data();
            while (q > 0 && !analysis::touches(root.at(q - 1), container)) {
                --q;
            }
            if (q == 0) {
                continue;
            }
            auto& previous = root.at(q - 1);
            auto fill = fill_of(previous, maps, load->subset());
            if (fill.container != container) {
                continue;
            }

            auto& tasklet = static_cast<data_flow::CodeNode&>(load->dst());
            auto connector = load->dst_conn();
            auto& source = load->src();
            builder.remove_memlet(*init, *load);
            builder.remove_node(*init, source);
            auto& type = fill.value->type();
            auto& constant = builder.add_constant(*init, fill.value->data(), type, init->debug_info());
            builder.add_memlet(*init, constant, "void", tasklet, connector, {}, type, init->debug_info());

            bool read_before = false;
            for (size_t k = 0; map && k < j; ++k) {
                read_before |= analysis::touches(scope.at(k), container);
            }
            analysis_manager.invalidate_all();
            if (!read_before &&
                !(map && legality::shares_arrays_across_iterations(sdfg, analysis_manager, *map, maps.size()))) {
                removed_.insert(&previous);
                builder.remove_child(root, q - 1);
                analysis_manager.invalidate_all();
                --p;
            }
        }
    }
    return !removed_.empty();
}

} // namespace docc::target::axelera::passes
