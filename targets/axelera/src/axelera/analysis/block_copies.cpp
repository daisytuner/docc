#include "docc/target/axelera/analysis/block_copies.h"
#include "docc/target/axelera/analysis/declarations.h"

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

namespace docc::target::axelera::analysis {

using namespace sdfg;

/// The block @p copy moves, if its counters step through both sides alike, as mixed-radix digits (1, then each the
/// span of the ones before), so that every element of the block is copied once and in order.
std::optional<BlockCopy> block_copy(const parallelization::CopyPattern& copy) {
    std::vector<std::pair<int64_t, int64_t>> digits;
    for (size_t k = 0; k < copy.axes.size(); ++k) {
        auto count = sdfg::symbolic::constant(copy.source_layout.shape()[k]);
        auto step = sdfg::symbolic::constant(copy.source_layout.strides()[k]);
        if (!count || !step || *step <= 0 || !sdfg::symbolic::eq(copy.target_layout.strides()[k], sdfg::symbolic::integer(*step))) {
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
    return BlockCopy{copy.source_layout.offset(), copy.target_layout.offset(), span};
}

/// The scalar element of the pointer @p name, if it is one.
std::unique_ptr<types::Scalar> pointer_element(const StructuredSDFG& sdfg, const std::string& name) {
    auto declared = declaration(sdfg, name);
    auto* pointer = dynamic_cast<const types::Pointer*>(declared.get());
    auto* element = pointer && pointer->has_pointee_type()
                        ? dynamic_cast<const types::Scalar*>(&pointer->pointee_type())
                        : nullptr;
    return element ? std::make_unique<types::Scalar>(*element) : nullptr;
}

/// The array @p map's nest writes, if the nest only copies the block of @p extent elements at @p offset of @p source
/// (see IndirectStagingPass) to the start of a different transient array of @p element, so that one copy of the block
/// writes what it does.
std::optional<std::string> copied_block(
    const StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& map,
    const std::string& source,
    const sdfg::symbolic::Expression& offset,
    int64_t extent,
    types::PrimitiveType element
) {
    auto& copy = analysis_manager.get<parallelization::ParallelPatterns>().copy(map);
    auto block = copy ? block_copy(*copy) : std::nullopt;
    if (!block || copy->source != source) {
        return std::nullopt;
    }
    // Like a staging array, the target is the program's own: arguments are not indexed copies' targets.
    auto scalar = pointer_element(sdfg, copy->target);
    if (!sdfg.is_transient(copy->target) || !scalar || scalar->primitive_type() != element ||
        !sdfg::symbolic::eq(block->from, offset) || !sdfg::symbolic::eq(block->to, sdfg::symbolic::zero()) || block->extent != extent) {
        return std::nullopt;
    }
    return copy->target;
}

/// The copy @p map's nest makes, if it only copies a contiguous block of one pointer to another of the same element
/// type, at an offset in @p counter on one side and from the start on the other, as `y[n*i + j] = row[j]` copies a row
/// a loop over `i` computed into its place.
std::optional<PlacedCopy> placed_copy(
    const StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& map,
    const sdfg::symbolic::Symbol& counter
) {
    auto& copy = analysis_manager.get<parallelization::ParallelPatterns>().copy(map);
    auto block = copy ? block_copy(*copy) : std::nullopt;
    if (!block || !pointer_element(sdfg, copy->source) || !pointer_element(sdfg, copy->target)) {
        return std::nullopt;
    }
    for (auto& offset : {block->from, block->to}) {
        for (auto& symbol : SymEngine::free_symbols(*offset)) {
            if (SymEngine::rcp_static_cast<const SymEngine::Symbol>(symbol)->get_name() != counter->get_name()) {
                return std::nullopt;
            }
        }
    }
    bool reads = sdfg::symbolic::uses(block->from, counter->get_name()),
         writes = sdfg::symbolic::uses(block->to, counter->get_name());
    if (reads == writes || !sdfg::symbolic::eq(reads ? block->to : block->from, sdfg::symbolic::zero())) {
        return std::nullopt;
    }
    return PlacedCopy{copy->source, copy->target, block->from, block->to, block->extent, copy->element};
}

/// The maps of @p loop's body that are block copies its counter places (see placed_copy).
std::vector<structured_control_flow::Map*> placed_copies(
    const StructuredSDFG& sdfg, sdfg::analysis::AnalysisManager& analysis_manager, structured_control_flow::For& loop
) {
    std::vector<structured_control_flow::Map*> maps;
    for (size_t i = 0; i < loop.root().size(); ++i) {
        auto map = dynamic_cast<structured_control_flow::Map*>(&loop.root().at(i));
        if (map && placed_copy(sdfg, analysis_manager, *map, loop.indvar())) {
            maps.push_back(map);
        }
    }
    return maps;
}

/// Whether @p loop's body loads a scalar from an array at a position its counter gives and addresses an element by
/// that scalar, as `a[sel[i]]` does: a selection per iteration, which no staging before the loop covers.
bool selects_by_counter(const StructuredSDFG& sdfg, structured_control_flow::StructuredLoop& loop) {
    auto counter = loop.indvar()->get_name();
    std::set<std::string> selectors;
    std::vector<const data_flow::Memlet*> accesses;
    visitor::for_each_block(loop.root(), [&](structured_control_flow::Block& block) {
        auto& graph = block.dataflow();
        for (auto& edge : graph.edges()) {
            accesses.push_back(&edge);
            auto tasklet = dynamic_cast<const data_flow::Tasklet*>(&edge.dst());
            auto source = dynamic_cast<const data_flow::AccessNode*>(&edge.src());
            if (!tasklet || !source || dynamic_cast<const data_flow::ConstantNode*>(source) ||
                tasklet->code() != data_flow::TaskletCode::assign ||
                dynamic_cast<const types::Scalar*>(&sdfg.type(source->data()))) {
                continue;
            }
            bool by_counter = std::ranges::any_of(edge.subset(), [&](auto& dimension) {
                return sdfg::symbolic::uses(dimension, counter);
            });
            auto& out = *graph.out_edges(*tasklet).begin();
            auto target = dynamic_cast<const data_flow::AccessNode*>(&out.dst());
            if (by_counter && target && dynamic_cast<const types::Scalar*>(&sdfg.type(target->data()))) {
                selectors.insert(target->data());
            }
        }
    });
    return std::ranges::any_of(accesses, [&](auto* edge) {
        return std::ranges::any_of(edge->subset(), [&](auto& dimension) {
            return std::ranges::any_of(selectors, [&](auto& selector) {
                return sdfg::symbolic::uses(dimension, selector);
            });
        });
    });
}

/// Whether the AI cores should replay @p loop rather than have it unrolled: its body multiplies matrices, whose
/// datapaths and MVM loads make every unrolled copy large (a SwiGLU expert is some 60 datapaths), and it uses its
/// counter only to load scalars and to place block copies, as the replay requires (see
/// legality::sequential_loop_obstacle), such as the selections of a mixture-of-experts layer's top k experts and the
/// rows of its gathered contractions. Block fusion may have merged such a load with other work of the body, which
/// LoadSplitPass moves out again after the pipeline.
bool replays_better(
    const StructuredSDFG& sdfg, sdfg::analysis::AnalysisManager& analysis_manager, structured_control_flow::For& loop
) {
    bool contracts = false;
    bool loads_only = true;
    auto counter = loop.indvar()->get_name();
    auto copies = placed_copies(sdfg, analysis_manager, loop);
    visitor::for_each_block(loop.root(), [&](structured_control_flow::Block& block) {
        auto& graph = block.dataflow();
        auto chain = structured_control_flow::ControlFlowNode::parent_chain(block);
        if (std::ranges::any_of(copies, [&](auto* map) {
                return std::ranges::find(chain, map) != chain.end();
            })) {
            return;
        }
        for (auto* node : graph.library_nodes()) {
            contracts |= dynamic_cast<math::tensor::MatMulNode*>(node) != nullptr ||
                         dynamic_cast<math::blas::GEMMNode*>(node) != nullptr;
        }
        for (auto& edge : graph.edges()) {
            if (std::ranges::none_of(edge.subset(), [&](auto& dimension) {
                    return sdfg::symbolic::uses(dimension, counter);
                })) {
                continue;
            }
            auto source = dynamic_cast<const data_flow::AccessNode*>(&edge.src());
            auto tasklet = dynamic_cast<const data_flow::Tasklet*>(&edge.dst());
            auto target = tasklet && graph.out_degree(*tasklet) == 1
                              ? dynamic_cast<const data_flow::AccessNode*>(&(*graph.out_edges(*tasklet).begin()).dst())
                              : nullptr;
            loads_only &= source && tasklet && tasklet->code() == data_flow::TaskletCode::assign && target &&
                          dynamic_cast<const types::Scalar*>(&sdfg.type(target->data())) &&
                          sdfg.is_transient(target->data());
        }
    });
    if (!contracts || !loads_only) {
        return false;
    }
    // Nothing else reads the counter: no tasklet as a value, no loop bounds or conditions, no library node other than
    // a copy alone in its block, which the RISC-V runs at the counter's offset.
    auto& users = analysis_manager.get<sdfg::analysis::Users>();
    for (auto* use : sdfg::analysis::UsersView(users, loop.root()).uses(counter)) {
        auto access = dynamic_cast<data_flow::AccessNode*>(use->element());
        auto copy = dynamic_cast<math::tensor::TensorCopyNode*>(use->element());
        if (copy && copy->get_parent().library_nodes().size() == 1 && copy->get_parent().tasklets().empty()) {
            continue;
        }
        if (!dynamic_cast<data_flow::Memlet*>(use->element()) && !(access && access->data() != counter)) {
            return false;
        }
    }
    return true;
}

/// The number of iterations of @p loop if constant, and if its init and stride are.
std::optional<int64_t> constant_trips(structured_control_flow::StructuredLoop& loop) {
    auto iterations = sdfg::symbolic::expand(loop.num_iterations());
    if (!SymEngine::is_a<SymEngine::Integer>(*iterations) || !SymEngine::is_a<SymEngine::Integer>(*loop.init()) ||
        !SymEngine::is_a<SymEngine::Integer>(*loop.stride())) {
        return std::nullopt;
    }
    return SymEngine::down_cast<const SymEngine::Integer&>(*iterations).as_int();
}

bool unrolls(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop
) {
    auto& sdfg = builder.subject();
    auto* sequential = dynamic_cast<structured_control_flow::For*>(&loop);
    // Maps and reductions are datapaths, unless the elements they read are selected by values loaded at their counter,
    // which no staging covers: as sequential loops of scalar steps, such as a gather of the top k or a sum over them.
    if (!sequential && !selects_by_counter(sdfg, loop)) {
        return false;
    }
    auto count = constant_trips(loop);
    if (!count || (sequential && *count > 1 && replays_better(sdfg, analysis_manager, *sequential))) {
        return false;
    }
    auto& users = analysis_manager.get<sdfg::analysis::Users>();
    return !sdfg::analysis::UsersView(users, loop.root()).uses(loop.indvar()->get_name()).empty();
}

std::vector<std::string> loaded_scalars(const StructuredSDFG& sdfg, structured_control_flow::Block& block) {
    auto& dataflow = block.dataflow();
    if (dataflow.nodes().empty() || dataflow.nodes().size() != 3 * dataflow.tasklets().size() ||
        dataflow.edges().size() != 2 * dataflow.tasklets().size() || !dataflow.library_nodes().empty()) {
        return {};
    }
    std::vector<std::string> scalars;
    for (auto* tasklet : dataflow.tasklets()) {
        if (tasklet->code() != data_flow::TaskletCode::assign || dataflow.in_degree(*tasklet) != 1 ||
            dataflow.out_degree(*tasklet) != 1) {
            return {};
        }
        auto& in = *dataflow.in_edges(*tasklet).begin();
        auto& out = *dataflow.out_edges(*tasklet).begin();
        auto source = dynamic_cast<const data_flow::AccessNode*>(&in.src());
        auto target = dynamic_cast<const data_flow::AccessNode*>(&out.dst());
        if (!source || !target || dynamic_cast<const data_flow::ConstantNode*>(source) ||
            !dynamic_cast<const types::Scalar*>(&sdfg.type(target->data())) || !sdfg.is_transient(target->data()) ||
            dynamic_cast<const types::Scalar*>(&sdfg.type(source->data()))) {
            return {};
        }
        scalars.push_back(target->data());
    }
    return scalars;
}

} // namespace docc::target::axelera::analysis
