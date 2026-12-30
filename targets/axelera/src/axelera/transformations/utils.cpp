#include "docc/target/axelera/transformations/utils.h"
#include "docc/target/axelera/analysis/declarations.h"

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <sdfg/analysis/users.h>
#include <sdfg/code_motion/transformations/block_fission.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/loops/transformations/map_collapse.h>
#include <sdfg/passes/dataflow/dead_data_elimination.h>
#include <sdfg/passes/dataflow/memlet_simplification.h>
#include <sdfg/reordering/transformations/loop_distribute.h>
#include <sdfg/reordering/transformations/map_fission.h>
#include <sdfg/reordering/transformations/map_fusion.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/for.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/structured_control_flow/while.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/types/array.h>
#include <sdfg/types/pointer.h>
#include <sdfg/types/scalar.h>
#include <sdfg/types/utils.h>
#include <sdfg/visitor/for_each.h>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "docc/target/axelera/analysis/core_plan.h"
#include "docc/target/axelera/analysis/datapath_nest.h"
#include "docc/target/axelera/analysis/programs.h"
#include "docc/target/axelera/analysis/row_program.h"
#include "docc/target/axelera/analysis/staging_copy.h"
#include "docc/target/axelera/legality/legality.h"
#include "docc/target/axelera/machine.h"
#include "docc/target/axelera/plugin.h"
#include "docc/target/axelera/transformations/outer_map_fusion.h"

namespace docc::target::axelera::transformations {

using namespace sdfg;

namespace {

/// The perfect nest of maps at @p outer, outermost first.
std::vector<structured_control_flow::Map*> map_nest(structured_control_flow::Map& outer) {
    std::vector<structured_control_flow::Map*> maps{&outer};
    while (maps.back()->root().size() == 1) {
        auto inner = dynamic_cast<structured_control_flow::Map*>(&maps.back()->root().at(0));
        if (!inner) {
            break;
        }
        maps.push_back(inner);
    }
    return maps;
}

} // namespace

structured_control_flow::Map* flatten_dense_nest(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& outer
) {
    auto maps = map_nest(outer);
    if (maps.size() < 2) {
        return nullptr;
    }
    sdfg::loops::transformations::MapCollapse collapse(outer, maps.size());
    if (!collapse.can_be_applied(builder, analysis_manager)) {
        return nullptr;
    }
    // A datapath streams addresses linear in its one counter: the counters may only index memlets, and only so that
    // collapsing leaves each index affine in the flat counter.
    auto flat_counter = sdfg::symbolic::symbol(builder.find_new_name(outer.indvar()->get_name() + "_flat"));
    auto recovery = collapse.recovery(flat_counter);
    auto& users = analysis_manager.get<sdfg::analysis::Users>();
    sdfg::analysis::UsersView body(users, maps.back()->root());
    for (auto* map : maps) {
        for (auto* user : body.uses(map->indvar()->get_name())) {
            auto* memlet = dynamic_cast<data_flow::Memlet*>(user->element());
            if (!memlet) {
                return nullptr;
            }
            for (auto& dimension : memlet->subset()) {
                if (sdfg::symbolic::uses(dimension, map->indvar()) &&
                    !sdfg::passes::MemletSimplification::
                        simplify_index(sdfg::symbolic::subs(dimension, recovery), flat_counter)) {
                    return nullptr;
                }
            }
        }
    }
    // The collapse removes the maps: their counters' names outlive them.
    std::vector<std::string> counters;
    for (auto* map : maps) {
        counters.push_back(map->indvar()->get_name());
    }
    collapse.apply(builder, analysis_manager);
    auto* flat = collapse.collapsed_loop();
    sdfg::passes::MemletSimplification(builder, analysis_manager).accept(*flat);
    analysis_manager.invalidate_all();
    // No longer read, the counters need not be recovered.
    auto& simplified = analysis_manager.get<sdfg::analysis::Users>();
    if (std::ranges::none_of(counters, [&](auto& counter) {
            return !sdfg::analysis::UsersView(simplified, *flat).reads(counter).empty();
        })) {
        builder.remove_child(flat->root(), 0);
        analysis_manager.invalidate_all();
    }
    return flat;
}

namespace {

/// As accesses, but @p reads takes only what @p node reads before writing it, in program order after @p writes: the
/// values it takes from before it.
void exposed_accesses(
    structured_control_flow::ControlFlowNode& node, std::set<std::string>& reads, std::set<std::string>& writes
) {
    visitor::for_each_block(node, [&](structured_control_flow::Block& block) {
        auto& dataflow = block.dataflow();
        for (auto* access : dataflow.data_nodes()) {
            if (dataflow.out_degree(*access) > 0 && dataflow.in_degree(*access) == 0 &&
                !writes.contains(access->data())) {
                reads.insert(access->data());
            }
        }
        for (auto& symbol : analysis::symbol_reads(block)) {
            if (!writes.contains(symbol)) {
                reads.insert(symbol);
            }
        }
        for (auto* access : dataflow.data_nodes()) {
            if (dataflow.in_degree(*access) > 0) {
                writes.insert(access->data());
            }
        }
    });
}

/// Splits each block of @p body whose dataflow falls apart into independent parts into one block per part.
void split_components(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Sequence& body
) {
    for (size_t i = 0; i < body.size(); ++i) {
        auto block = dynamic_cast<structured_control_flow::Block*>(&body.at(i));
        if (!block) {
            continue;
        }
        sdfg::code_motion::transformations::BlockFission fission(*block);
        if (fission.can_be_applied(builder, analysis_manager)) {
            fission.apply(builder, analysis_manager);
            i += fission.parts().size() - 1;
        }
    }
}

/// Whether the child @p i of @p body initializes the accumulator of the reduction after it.
bool starts_reduction(structured_control_flow::Sequence& body, size_t i) {
    return i + 1 < body.size() && dynamic_cast<structured_control_flow::Block*>(&body.at(i)) &&
           dynamic_cast<structured_control_flow::Reduce*>(&body.at(i + 1));
}

/// The children of @p body each step covers: a reduction with the block initializing its accumulator and the blocks
/// after it that compute from its result, or any other child.
std::vector<size_t> steps_of(structured_control_flow::Sequence& body) {
    std::vector<size_t> sizes;
    for (size_t i = 0; i < body.size(); i += sizes.back()) {
        size_t end = i + 1;
        if (starts_reduction(body, i)) {
            std::set<std::string> reads, written;
            analysis::accesses(body.at(i + 1), reads, written);
            for (end = i + 2; end < body.size() && dynamic_cast<structured_control_flow::Block*>(&body.at(end)) &&
                              !starts_reduction(body, end);
                 ++end) {
                std::set<std::string> block_reads, block_writes;
                analysis::accesses(body.at(end), block_reads, block_writes);
                if (std::ranges::none_of(block_reads, [&](auto& name) {
                        return written.contains(name);
                    })) {
                    break;
                }
                written.insert(block_writes.begin(), block_writes.end());
            }
        }
        sizes.push_back(end - i);
    }
    return sizes;
}

/// The array @p block stores @p scalar to at @p counter, if that is all it does.
const data_flow::AccessNode*
row_store(structured_control_flow::Block& block, const std::string& scalar, const sdfg::symbolic::Expression& counter) {
    auto& dataflow = block.dataflow();
    if (std::ranges::distance(dataflow.nodes()) != 3) {
        return nullptr;
    }
    for (auto& memlet : dataflow.edges()) {
        auto tasklet = dynamic_cast<const data_flow::Tasklet*>(&memlet.src());
        auto target = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
        if (!tasklet || !target || tasklet->code() != data_flow::TaskletCode::assign || memlet.subset().size() != 1 ||
            !sdfg::symbolic::eq(memlet.subset().at(0), counter)) {
            continue;
        }
        auto source = dynamic_cast<const data_flow::AccessNode*>(&(*dataflow.in_edges(*tasklet).begin()).src());
        return source && source->data() == scalar ? target : nullptr;
    }
    return nullptr;
}

/**
 * Lets the steps after each reduction step in @p body that read its accumulator read it from an array with an
 * element per iteration instead, @p count elements at @p index: the one the step stores it to, or a new one it then
 * stores it to, allocated by a block it adds to @p allocations.
 */
void expand_row_accumulators(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& body,
    std::vector<size_t>& sizes,
    const sdfg::symbolic::Expression& index,
    const sdfg::symbolic::Expression& count,
    std::vector<structured_control_flow::ControlFlowNode*>& allocations
) {
    auto& sdfg = builder.subject();
    for (size_t step = 0, i = 0; step < sizes.size(); i += sizes[step++]) {
        if (!starts_reduction(body, i)) {
            continue;
        }
        auto& reduce = static_cast<structured_control_flow::Reduce&>(body.at(i + 1));
        if (reduce.reductions().size() != 1) {
            continue;
        }
        auto accumulator = reduce.reductions().front().container;
        auto scalar = dynamic_cast<const types::Scalar*>(&sdfg.type(accumulator));
        auto later = i + sizes[step];
        std::set<std::string> reads, writes;
        for (size_t k = later; k < body.size(); ++k) {
            analysis::accesses(body.at(k), reads, writes);
        }
        if (!scalar || !sdfg.is_transient(accumulator) || !reads.contains(accumulator) ||
            writes.contains(accumulator)) {
            continue;
        }
        const data_flow::AccessNode* stored = nullptr;
        for (size_t k = i + 2; k < later && !stored; ++k) {
            stored = row_store(static_cast<structured_control_flow::Block&>(body.at(k)), accumulator, index);
        }
        std::string rows;
        std::unique_ptr<types::IType> rows_type;
        if (stored) {
            rows = stored->data();
            rows_type = builder.declared_type(rows);
        } else {
            rows = builder.find_new_name(accumulator + "_rows");
            types::Scalar element(scalar->primitive_type());
            rows_type = std::make_unique<types::Pointer>(element);
            builder.add_container(rows, *rows_type);
            // Allocated like the frontend's transients, which staging copies in tiles and fusion keeps in L1; the
            // results per row are the accumulator's, which the plan may keep there.
            auto& root = sdfg.root();
            auto& allocation = builder.add_block_before(root, root.at(0), reduce.debug_info());
            allocations.push_back(&allocation);
            auto& malloc = builder.add_library_node<stdlib::MallocNode>(
                allocation, reduce.debug_info(), sdfg::symbolic::mul(count, types::get_type_size(element, false))
            );
            builder.add_computational_memlet(
                allocation, malloc, "_ret", builder.add_access(allocation, rows), {}, *rows_type, reduce.debug_info()
            );
            analysis::plan_like(sdfg, rows, accumulator);
            auto& store = builder.add_block_after(body, reduce, reduce.debug_info());
            auto& assign = builder.add_tasklet(store, data_flow::TaskletCode::assign, "_out", {"_in"});
            builder.add_computational_memlet(store, builder.add_access(store, accumulator), assign, "_in", {}, element);
            builder
                .add_computational_memlet(store, assign, "_out", builder.add_access(store, rows), {index}, *rows_type);
            ++sizes[step];
            ++later;
        }
        for (size_t k = later; k < body.size(); ++k) {
            visitor::for_each_block(body.at(k), [&](structured_control_flow::Block& block) {
                for (auto* access : block.dataflow().data_nodes()) {
                    if (access->data() != accumulator) {
                        continue;
                    }
                    access->data(rows);
                    for (auto& memlet : block.dataflow().out_edges(*access)) {
                        memlet.set_subset({index});
                        memlet.set_base_type(*rows_type);
                    }
                }
            });
        }
    }
}

/// Gives each group of @p sizes children of the body of @p map a copy of @p map of its own, in order.
/// @return the copies, ending with @p map, which keeps the last group
std::vector<structured_control_flow::Map*> split_map(
    builder::StructuredSDFGBuilder& builder, structured_control_flow::Map& map, const std::vector<size_t>& sizes
) {
    std::vector<structured_control_flow::Map*> maps;
    auto& parent = static_cast<structured_control_flow::Sequence&>(*map.get_parent());
    for (size_t step = 0; step + 1 < sizes.size(); ++step) {
        auto name = builder.find_new_name(map.indvar()->get_name() + "_step");
        builder.add_container(name, builder.subject().type(map.indvar()->get_name()));
        auto counter = sdfg::symbolic::symbol(name);
        auto& part = builder.add_map_before(
            parent,
            map,
            counter,
            sdfg::symbolic::subs(map.condition(), map.indvar(), counter),
            map.init(),
            sdfg::symbolic::subs(map.update(), map.indvar(), counter),
            map.schedule_type(),
            map.debug_info()
        );
        for (size_t k = 0; k < sizes[step]; ++k) {
            builder.move_child(map.root(), 0, part.root());
        }
        part.root().replace(map.indvar(), counter);
        maps.push_back(&part);
    }
    maps.push_back(&map);
    return maps;
}

} // namespace

/**
 * Distributes the body of @p map, which fusion may have filled with several steps over the same rows (e.g. a relu,
 * the absmax of each row, and its quantization), into one map per step (see steps_of). This is legal if no iteration
 * touches array elements another writes, and no scalar passes from one step to another; accumulators that later
 * steps read go to an array first. A body that is a map over the elements of each row, which fusion may have filled
 * with several nests' bodies, is first distributed with docc's LoopDistribute, each part a step. Maps around the map
 * over rows, as over the heads of attention, are distributed with it, so accumulators take an element per iteration
 * of all of them.
 * @return the maps in order, ending with @p map
 */
std::vector<structured_control_flow::Map*> distribute_rows(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& map
) {
    auto batched = analysis::batched_nest(map);
    auto& rows = static_cast<structured_control_flow::Map&>(*batched.nest);
    auto& body = rows.root();
    auto& sdfg = builder.subject();
    if (body.size() == 1) {
        auto elements = dynamic_cast<structured_control_flow::Map*>(&body.at(0));
        if (elements) {
            split_components(builder, analysis_manager, elements->root());
        }
        while (elements && elements->root().size() > 1) {
            reordering::transformations::LoopDistribute distribute(*elements, elements->root().at(0));
            if (!distribute.can_be_applied(builder, analysis_manager)) {
                break;
            }
            distribute.apply(builder, analysis_manager);
            elements = dynamic_cast<structured_control_flow::Map*>(&body.at(body.index(*elements) + 1));
        }
    }
    split_components(builder, analysis_manager, body);
    auto sizes = steps_of(body);
    if (sizes.size() < 2) {
        return {&map};
    }
    sdfg::symbolic::Expression index = rows.indvar();
    sdfg::symbolic::Expression count = rows.num_iterations();
    for (auto it = batched.batch.rbegin(); it != batched.batch.rend(); ++it) {
        auto& outer = **it;
        if (!sdfg::symbolic::eq(outer.init(), sdfg::symbolic::zero()) || !sdfg::symbolic::eq(outer.stride(), sdfg::symbolic::one())) {
            return {&map};
        }
        index = sdfg::symbolic::add(index, sdfg::symbolic::mul(count, outer.indvar()));
        count = sdfg::symbolic::mul(count, outer.num_iterations());
    }
    std::vector<structured_control_flow::ControlFlowNode*> allocations;
    expand_row_accumulators(builder, body, sizes, sdfg::symbolic::expand(index), sdfg::symbolic::expand(count), allocations);
    analysis_manager.invalidate_all(map);
    for (auto* allocation : allocations) {
        analysis_manager.invalidate_all(*allocation);
    }
    if (legality::shares_arrays_across_iterations(sdfg, analysis_manager, map, batched.batch.size() + 1)) {
        return {&map};
    }
    // Only a scalar one step writes and another reads before writing it passes a value between them; steps that each
    // compute into the same scalar, such as the products of a * b + c, keep their own.
    std::vector<std::set<std::string>> scalars(sizes.size());
    std::vector<std::set<std::string>> reads(sizes.size());
    for (size_t step = 0, i = 0; step < sizes.size(); i += sizes[step++]) {
        std::set<std::string> writes;
        for (size_t k = i; k < i + sizes[step]; ++k) {
            exposed_accesses(body.at(k), reads[step], writes);
        }
        for (auto& container : writes) {
            if (dynamic_cast<const types::Scalar*>(&sdfg.type(container))) {
                scalars[step].insert(container);
            }
        }
    }
    for (size_t step = 0; step < sizes.size(); ++step) {
        for (size_t other = 0; other < sizes.size(); ++other) {
            if (other != step && std::ranges::any_of(scalars[step], [&](auto& scalar) {
                    return reads[other].contains(scalar);
                })) {
                return {&map};
            }
        }
    }
    // Each later step computing into a scalar an earlier one does too gets its own, which it writes before reading.
    std::set<std::string> computed;
    bool renamed = false;
    for (size_t step = 0, i = 0; step < sizes.size(); i += sizes[step++]) {
        for (auto& scalar : scalars[step]) {
            if (computed.insert(scalar).second) {
                continue;
            }
            auto own = builder.find_new_name(scalar);
            builder.add_container(own, sdfg.type(scalar));
            for (size_t k = i; k < i + sizes[step]; ++k) {
                body.at(k).replace(sdfg::symbolic::symbol(scalar), sdfg::symbolic::symbol(own));
            }
            renamed = true;
        }
    }
    if (renamed) {
        analysis_manager.invalidate_all(map);
    }

    auto maps = split_map(builder, rows, sizes);
    for (auto it = batched.batch.rbegin(); it != batched.batch.rend(); ++it) {
        maps = split_map(builder, **it, std::vector<size_t>((*it)->root().size(), 1));
    }
    // The copies, and the map that keeps the last step, hold every change.
    for (auto* part : maps) {
        analysis_manager.invalidate_all(*part);
    }
    return maps;
}

namespace {

/// Whether each pair of Row loops among the children [@p begin, @p end) of @p body may fuse, whatever lies between.
bool fusable(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Sequence& body,
    size_t begin,
    size_t end
) {
    for (size_t a = begin; a < end; ++a) {
        for (size_t b = a + 1; b < end; ++b) {
            auto first = dynamic_cast<structured_control_flow::Map*>(&body.at(a));
            auto second = dynamic_cast<structured_control_flow::Map*>(&body.at(b));
            if (!first || !second || !is_level(*first, Level::Row) || !is_level(*second, Level::Row)) {
                continue;
            }
            if (!OuterMapFusion(*first, *second, false).can_be_applied(builder, analysis_manager)) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

bool fuse_rows(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& cores
) {
    auto& sdfg = builder.subject();
    bool fused = false;
    auto& body = cores.root();
    for (size_t i = 0; i < body.size(); ++i) {
        if (!is_level(body.at(i), Level::Row)) {
            continue;
        }
        // The longest run of rows from i on that forms a row program.
        std::optional<analysis::RowProgram> program;
        size_t end = i + 1;
        for (size_t j = i + 1; j < body.size(); ++j) {
            if (analysis::staging_copy(body.at(j))) {
                continue;
            }
            if (!is_level(body.at(j), Level::Row)) {
                break;
            }
            try {
                auto candidate = analysis::row_program(sdfg, analysis_manager, body, i, j + 1);
                if (!fusable(builder, analysis_manager, body, i, j + 1)) {
                    break;
                }
                program = std::move(candidate);
                end = j + 1;
            } catch (const analysis::StoresSeveral&) {
                // More rows may read what it would store.
                continue;
            } catch (const std::runtime_error&) {
                break;
            }
        }
        if (!program) {
            continue;
        }

        std::vector<structured_control_flow::StructuredLoop*> loops;
        for (size_t k = i; k < end; ++k) {
            if (is_level(body.at(k), Level::Row)) {
                loops.push_back(static_cast<structured_control_flow::StructuredLoop*>(&body.at(k)));
            }
        }
        std::vector<structured_control_flow::ControlFlowNode*> hoisted, forwarded;
        for (auto k : program->hoisted) {
            hoisted.push_back(&body.at(k));
        }
        for (auto k : program->forwarded) {
            forwarded.push_back(&body.at(k));
        }
        for (auto* node : forwarded) {
            auto copy = *analysis::staging_copy(*node);
            auto shift = *analysis::copy_shift(sdfg, copy);
            for (auto* loop : loops) {
                if (body.index(*loop) < body.index(*node)) {
                    continue;
                }
                visitor::for_each_block(loop->root(), [&](structured_control_flow::Block& block) {
                    for (auto* access : block.dataflow().data_nodes()) {
                        if (access->data() != copy.local) {
                            continue;
                        }
                        access->data(copy.global);
                        for (auto& memlet : block.dataflow().out_edges(*access)) {
                            memlet.set_subset({sdfg::symbolic::add(shift, memlet.subset().at(0))});
                            memlet.set_base_type(*analysis::declaration(sdfg, copy.global));
                        }
                    }
                });
            }
            builder.remove_child(body, body.index(*node));
            builder.remove_container(copy.local);
        }
        for (auto* node : hoisted) {
            builder.move_child(body, body.index(*node), body, body.index(*loops.front()));
        }
        analysis_manager.invalidate_all();

        auto& first = static_cast<structured_control_flow::Map&>(*loops.front());
        for (size_t k = 1; k < loops.size(); ++k) {
            OuterMapFusion fusion(first, static_cast<structured_control_flow::Map&>(*loops[k]));
            if (!fusion.can_be_applied(builder, analysis_manager)) {
                throw std::logic_error(
                    "Axelera row fusion: rows that form a row program do not fuse: " + loops[k]->indvar()->get_name()
                );
            }
            fusion.apply(builder, analysis_manager);
        }
        fused = true;
        i = body.index(first);
    }
    return fused;
}

namespace {

/// A perfect nest of maps counting from zero in unit steps around one block.
struct Nest {
    std::vector<structured_control_flow::Map*> maps;
    std::vector<int64_t> extents;
    structured_control_flow::Block* block = nullptr;
};

std::optional<Nest> nest_of(structured_control_flow::Map& map) {
    Nest nest;
    auto* loop = &map;
    while (loop) {
        auto iterations = loop->num_iterations();
        if (!sdfg::symbolic::eq(loop->init(), sdfg::symbolic::zero()) || !sdfg::symbolic::eq(loop->stride(), sdfg::symbolic::one()) ||
            !SymEngine::is_a<SymEngine::Integer>(*iterations)) {
            return std::nullopt;
        }
        nest.maps.push_back(loop);
        nest.extents.push_back(SymEngine::down_cast<const SymEngine::Integer&>(*iterations).as_int());
        auto& body = loop->root();
        if (body.size() != 1) {
            return std::nullopt;
        }
        loop = dynamic_cast<structured_control_flow::Map*>(&body.at(0));
        if (!loop) {
            nest.block = dynamic_cast<structured_control_flow::Block*>(&body.at(0));
        }
    }
    if (!nest.block) {
        return std::nullopt;
    }
    return nest;
}

bool is_array(const types::IType& type) {
    return dynamic_cast<const types::Pointer*>(&type) || dynamic_cast<const types::Array*>(&type);
}

/// The scalar access node whose value the cut hands from the first nest to the rest, and the memlet assigning it to
/// an output array if the first nest stores it there rather than to a new array.
struct Cut {
    const data_flow::AccessNode* value = nullptr;
    const data_flow::Memlet* store = nullptr;
};

/// The value to compute first: an input of the first code node that would stream too many arrays, computed from at
/// most as many arrays as there are IFDs; the one streaming the most of them.
std::optional<Cut> find_cut(const StructuredSDFG& sdfg, structured_control_flow::Block& block) {
    auto& dataflow = block.dataflow();
    std::unordered_map<const data_flow::DataFlowNode*, std::set<std::string>> streams;
    // The code node producing a scalar access node, if any.
    auto producer = [&](const data_flow::AccessNode& access) -> const data_flow::DataFlowNode* {
        if (dataflow.in_degree(access) != 1) {
            return nullptr;
        }
        return &(*dataflow.in_edges(access).begin()).src();
    };
    for (auto* node : dataflow.topological_sort()) {
        if (dynamic_cast<const data_flow::AccessNode*>(node)) {
            continue;
        }
        auto& reads = streams[node];
        std::optional<Cut> cut;
        size_t best = 0;
        for (auto& memlet : dataflow.in_edges(*node)) {
            auto access = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
            if (!access || dynamic_cast<const data_flow::ConstantNode*>(access)) {
                continue;
            }
            if (is_array(sdfg.type(access->data()))) {
                std::string key = access->data();
                for (auto& index : memlet.subset()) {
                    key += "[" + sdfg::symbolic::expand(index)->__str__() + "]";
                }
                reads.insert(key);
                continue;
            }
            auto source = producer(*access);
            if (!source) {
                continue;
            }
            auto& computed = streams[source];
            reads.insert(computed.begin(), computed.end());
            if (!computed.empty() && computed.size() <= DATAPATH_IFDS && computed.size() > best &&
                analysis::declaration(sdfg, access->data())->primitive_type() == types::PrimitiveType::Float) {
                best = computed.size();
                cut = Cut{access};
            }
        }
        if (reads.size() > DATAPATH_IFDS) {
            return cut;
        }
    }
    return std::nullopt;
}

/// If @p block writes more than one array, the value it assigns to one of them and also computes more from; the ODR
/// stores a single output.
std::optional<Cut> find_store(const StructuredSDFG& sdfg, structured_control_flow::Block& block) {
    auto& dataflow = block.dataflow();
    std::set<std::string> outputs;
    for (auto& memlet : dataflow.edges()) {
        auto target = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
        if (target && is_array(sdfg.type(target->data()))) {
            outputs.insert(target->data());
        }
    }
    if (outputs.size() < 2) {
        return std::nullopt;
    }
    for (auto& memlet : dataflow.edges()) {
        auto assign = dynamic_cast<const data_flow::Tasklet*>(&memlet.src());
        auto target = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
        if (!assign || !target || assign->code() != data_flow::TaskletCode::assign ||
            !is_array(sdfg.type(target->data()))) {
            continue;
        }
        auto value = dynamic_cast<const data_flow::AccessNode*>(&(*dataflow.in_edges(*assign).begin()).src());
        // The rest reads the value back from the store, so it must hold it unconverted.
        bool copies = value && memlet.base_type().primitive_type() ==
                                   analysis::declaration(sdfg, value->data())->primitive_type();
        if (copies && !dynamic_cast<const data_flow::ConstantNode*>(value) && !is_array(sdfg.type(value->data())) &&
            dataflow.out_degree(*value) > 1) {
            return Cut{value, &memlet};
        }
    }
    return std::nullopt;
}

/// Moves the computation of @p cut out of @p nest into a nest before it that stores it to a new array, which @p nest
/// then reads instead; returns the new nest's outer map, or null if docc's map fission cannot split it there.
structured_control_flow::Map* split_at(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    const Nest& nest,
    const Cut& cut,
    bool local
) {
    auto& sdfg = builder.subject();
    auto& dataflow = nest.block->dataflow();
    auto& value = *cut.value;
    auto element_declaration = analysis::declaration(sdfg, value.data());
    const auto& element = *element_declaration;

    // One element per iteration: the output it is assigned to, L1 rows of lanes, or an allocated array indexed by the
    // linear iteration.
    std::string temporary;
    std::unique_ptr<types::IType> type;
    sdfg::symbolic::MultiExpression index;
    sdfg::symbolic::Expression size = SymEngine::null;
    if (cut.store) {
        temporary = static_cast<const data_flow::AccessNode&>(cut.store->dst()).data();
        type = cut.store->base_type().clone();
        index = cut.store->subset();
    } else if (local) {
        auto rows = nest.extents.size() == 2 ? nest.extents.front() : 1;
        types::Array row(element, sdfg::symbolic::integer(nest.extents.back()));
        type = std::make_unique<types::Array>(StorageType_L1(), 0, "", row, sdfg::symbolic::integer(rows));
        sdfg::symbolic::Expression first = sdfg::symbolic::zero();
        if (nest.extents.size() == 2) {
            first = nest.maps.front()->indvar();
        }
        index = {first, nest.maps.back()->indvar()};
    } else {
        // Rows of the innermost map start PWORDs, as datapaths store them: a nest of several maps pads them to whole
        // PWORDs.
        int64_t count = 1;
        sdfg::symbolic::Expression linear = sdfg::symbolic::zero();
        auto lanes = static_cast<int64_t>(PWORD_LANES);
        for (size_t k = 0; k < nest.maps.size(); ++k) {
            auto extent = nest.extents[k];
            if (k + 1 == nest.maps.size() && nest.maps.size() > 1) {
                extent = (extent + lanes - 1) / lanes * lanes;
            }
            count *= extent;
            linear = sdfg::symbolic::add(sdfg::symbolic::mul(linear, sdfg::symbolic::integer(extent)), nest.maps[k]->indvar());
        }
        type = std::make_unique<types::Pointer>(element);
        index = {sdfg::symbolic::expand(linear)};
        size = sdfg::symbolic::mul(sdfg::symbolic::integer(count), types::get_type_size(element, false));
    }
    structured_control_flow::Block* allocated = nullptr;
    if (!cut.store) {
        temporary = builder.find_new_name(value.data() + "_split");
        builder.add_container(temporary, *type);
        // Allocated like the frontend's transients, a matrix staging copies in tiles and fusion keeps in L1.
        if (!size.is_null()) {
            auto& root = sdfg.root();
            auto& allocation = builder.add_block_before(root, root.at(0), value.debug_info());
            allocated = &allocation;
            auto& malloc = builder.add_library_node<stdlib::MallocNode>(allocation, value.debug_info(), size);
            auto& pointer = builder.add_access(allocation, temporary, value.debug_info());
            builder.add_computational_memlet(allocation, malloc, "_ret", pointer, {}, *type, value.debug_info());
            analysis::plan_like(sdfg, temporary, value.data());
            // A scalar the plan does not name, such as the product of a * b + c, is planned with what the nest
            // computes from it.
            for (auto& memlet : dataflow.edges()) {
                auto target = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
                if (target && is_array(sdfg.type(target->data()))) {
                    analysis::plan_within(sdfg, temporary, target->data());
                    break;
                }
            }
        }
        // It takes the grid of the first array the step writes that has one, else the tiles of the first that has
        // them.
        std::string original;
        for (auto& memlet : dataflow.edges()) {
            auto target = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
            if (!target || !is_array(sdfg.type(target->data()))) {
                continue;
            }
            if (analysis::planned_grid(sdfg, target->data())) {
                original = target->data();
                break;
            }
            if (original.empty() && analysis::planned_tile(sdfg, target->data())) {
                original = target->data();
            }
        }
        if (!original.empty()) {
            analysis::plan_alias(sdfg, temporary, original);
        }
    }

    // docc's map fission computes the value first into the temporary, which the nest then reads, except from an
    // argument, which a module may not both read and write: then the nest computes it again for its other uses.
    reordering::transformations::MapFission
        fission(*nest.maps.front(), value, temporary, index, !cut.store || sdfg.is_transient(temporary));
    analysis_manager.invalidate_all();
    if (!fission.can_be_applied(builder, analysis_manager)) {
        if (!cut.store) {
            if (allocated) {
                builder.remove_child(sdfg.root(), sdfg.root().index(*allocated));
            }
            builder.remove_container(temporary);
            analysis_manager.invalidate_all();
        }
        return nullptr;
    }
    fission.apply(builder, analysis_manager);
    return fission.first();
}

} // namespace

std::vector<structured_control_flow::Map*> split_streams(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& map,
    bool local
) {
    std::vector<structured_control_flow::Map*> nests;
    for (;;) {
        auto nest = nest_of(map);
        // L1 temporaries hold the rows of one tile.
        if (nest && local && nest->maps.size() > 2) {
            nest.reset();
        }
        auto cut = nest ? find_store(builder.subject(), *nest->block) : std::nullopt;
        if (nest && !cut) {
            cut = find_cut(builder.subject(), *nest->block);
        }
        if (!cut) {
            break;
        }
        // A value stored to an output may itself stream too many arrays.
        auto* first = split_at(builder, analysis_manager, *nest, *cut, local);
        if (!first) {
            break;
        }
        auto split = split_streams(builder, analysis_manager, *first, local);
        nests.insert(nests.end(), split.begin(), split.end());
    }
    nests.push_back(&map);
    return nests;
}

} // namespace docc::target::axelera::transformations
