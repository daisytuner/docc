#include "docc/target/axelera/scheduling/sdfg_scheduler.h"
#include "docc/target/axelera/analysis/declarations.h"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <map>
#include <sdfg/code_motion/transformations/block_split.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/fp_math/contractions/row_major_operand.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/structured_control_flow/while.h>
#include <sstream>

#include <sdfg/analysis/assumptions_analysis.h>
#include <sdfg/analysis/type_analysis.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/math/cmath/cmath_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>
#include <sdfg/passes/expansion/library_node_expansion_pass.h>
#include <sdfg/passes/structured_control_flow/sequence_fusion.h>
#include <sdfg/reordering/transformations/loop_distribute.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/symbolic/delinearization.h>
#include <sdfg/symbolic/polynomials.h>
#include <sdfg/types/pointer.h>
#include <sdfg/types/tensor.h>
#include <sdfg/types/utils.h>
#include <sdfg/visitor/for_each.h>

#include "docc/target/axelera/analysis/datapath_nest.h"
#include "docc/target/axelera/analysis/mvm.h"
#include "docc/target/axelera/analysis/stencils.h"
#include "docc/target/axelera/einsum/mvm_build.h"
#include "docc/target/axelera/instrumentation/dma_traffic.h"
#include "docc/target/axelera/legality/datapath.h"
#include "docc/target/axelera/legality/stencil.h"
#include "docc/target/axelera/machine.h"
#include "docc/target/axelera/options.h"
#include "docc/target/axelera/passes/lane_layout.h"
#include "docc/target/axelera/plugin.h"
#include "docc/target/axelera/scheduling/loop_scheduler.h"
#include "docc/target/axelera/scheduling/normal_form.h"
#include "docc/target/axelera/transformations/array_padding.h"
#include "docc/target/axelera/analysis/container_sites.h"

namespace docc::target::axelera::scheduling {

namespace {

/// The containers the library nodes the target runs itself access in @p scope, such as an MVM's products: steps
/// around them run in the target's programs too.
std::set<std::string> library_operands(structured_control_flow::ControlFlowNode& scope) {
    std::set<std::string> operands;
    visitor::for_each_block(scope, [&](structured_control_flow::Block& block) {
        // Math functions run on the datapaths, like tasklets.
        bool runs = std::ranges::any_of(block.dataflow().library_nodes(), [](auto* node) {
            return !dynamic_cast<stdlib::MallocNode*>(node) && !dynamic_cast<stdlib::FreeNode*>(node) &&
                   !dynamic_cast<math::cmath::CMathNode*>(node);
        });
        if (runs) {
            for (auto* node : block.dataflow().data_nodes()) {
                operands.insert(node->data());
            }
        }
    });
    return operands;
}

/// Whether @p loop accesses any of @p containers.
bool accesses_any(structured_control_flow::StructuredLoop& loop, const std::set<std::string>& containers) {
    bool accesses = false;
    visitor::for_each_block(loop.root(), [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().data_nodes()) {
            accesses |= containers.contains(node->data());
        }
    });
    return accesses;
}

/// Whether the step @p loop runs on datapaths, as LoopScheduler would schedule it, the plan staging @p staged around it
/// (see legality::datapath_obstacle): those it rejects stay as they are, for the code generator to report why.
bool runs_on_datapaths(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop,
    const std::set<std::string>& staged
) {
    // A sequential loop around steps, such as a time loop, runs its steps one iteration after the other.
    if (auto* sequential = dynamic_cast<structured_control_flow::For*>(&loop)) {
        auto& body = sequential->root();
        bool any = false;
        for (size_t i = 0; i < body.size(); ++i) {
            if (auto* step = dynamic_cast<structured_control_flow::StructuredLoop*>(&body.at(i))) {
                if (!runs_on_datapaths(sdfg, analysis_manager, *step, staged)) {
                    return false;
                }
                any = true;
            }
        }
        if (any) {
            return true;
        }
    }
    // A neighborhood runs its halo schedule's datapaths on the tiles the plan's program stages (see
    // tiles::tile_stencil).
    if (auto* map = dynamic_cast<structured_control_flow::Map*>(&loop);
        map && legality::stencil_obstacle(sdfg, analysis_manager, *map).empty()) {
        return true;
    }
    auto cores = legality::datapath_cores(sdfg, analysis_manager, loop, num_cores(analysis_manager.options()));
    return cores > 1 || legality::datapath_obstacle(sdfg, analysis_manager, loop, cores, staged).empty();
}

/**
 * Expands the Int8 MatMuls at the top level into loops, as the planning copy does (see lower_for_planning), so that
 * The scheduler's realize tiles and stages them like the other steps. A B stored transposed is read row-major first, as
 * the MVM holds it, through a copy the device's transposer makes (docc's fp_math::read_b_row_major).
 * @return the top-level steps of the expansions
 */
std::set<structured_control_flow::ControlFlowNode*>
expand_int8_matmuls(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    auto& root = builder.subject().root();
    // The block of a matmul that is a step of its own: at the top level, or in the body of a sequential loop there.
    auto step_of = [&](math::tensor::MatMulNode& matmul) -> structured_control_flow::Block* {
        auto* block = dynamic_cast<structured_control_flow::Block*>(matmul.get_parent().get_parent());
        if (!block) {
            return nullptr;
        }
        for (auto* node : structured_control_flow::ControlFlowNode::parent_chain(*block)) {
            if (node != block && !dynamic_cast<structured_control_flow::Sequence*>(node) &&
                !dynamic_cast<structured_control_flow::For*>(node)) {
                return nullptr;
            }
        }
        return block;
    };
    // The sequences holding steps, with their children before the expansion.
    std::map<structured_control_flow::Sequence*, std::set<size_t>> before;
    for (auto* matmul : analysis::int8_matmuls(root)) {
        if (auto* block = step_of(*matmul)) {
            auto* sequence = static_cast<structured_control_flow::Sequence*>(block->get_parent());
            auto& ids = before[sequence];
            for (size_t i = 0; i < sequence->size(); ++i) {
                ids.insert(sequence->at(i).element_id());
            }
        }
    }
    for (auto* matmul : analysis::int8_matmuls(root)) {
        auto k = sdfg::symbolic::constant(matmul->k()), n = sdfg::symbolic::constant(matmul->n());
        if (step_of(*matmul) && k && n && analysis::dense_matrices(matmul->layout_b(), *k, *n, true) &&
            !analysis::dense_matrices(matmul->layout_b(), *k, *n)) {
            // The codegen transposes on the device, so the generic expansion must leave the copy.
            fp_math::read_b_row_major(builder, *matmul).copy.set_implementation_type(ImplementationType_Axelera);
            analysis_manager.invalidate_all();
        }
    }
    bool expanded = false;
    for (auto* matmul : analysis::int8_matmuls(root)) {
        auto* block = step_of(*matmul);
        if (!block) {
            continue;
        }
        // As the MVM computes: int8 products summed exactly in Int32, written in float32, which datapaths stream.
        auto types = matmul->types();
        types.accumulator = types::PrimitiveType::Int32;
        types.output = types::PrimitiveType::Float;
        matmul->set_types(types);
        einsum::retype_to_float(builder, analysis::operands(*matmul)[2]);
        matmul->set_implementation_type(data_flow::ImplementationType_NONE);
        expanded |=
            sdfg::passes::expansion::expand_single_math_node(builder, analysis_manager, *block, *matmul).expanded;
        analysis_manager.invalidate_all();
    }
    std::set<structured_control_flow::ControlFlowNode*> steps;
    if (expanded) {
        // Each expansion's loops are steps of their own.
        sdfg::passes::SequenceFusion().run(builder, analysis_manager);
        analysis_manager.invalidate_all();
        for (auto& [sequence, ids] : before) {
            for (size_t i = 0; i < sequence->size(); ++i) {
                if (!ids.contains(sequence->at(i).element_id())) {
                    steps.insert(&sequence->at(i));
                }
            }
        }
    }
    return steps;
}

/**
 * Splits each perfect nest of maps around computations that write several arrays into a nest per array: a datapath
 * stores one output, and a neighborhood one (see legality::stencil_obstacle). Fusion makes such nests, as when it moves
 * the computation of a temporary from a stored value into the nest that stores it. Each nest computes what its array
 * needs again (see code_motion::transformations::BlockSplit). The nests lie at the top level, in sequential loops'
 * bodies, or in the bodies of the target's own maps, such as a program's, which are not split themselves.
 * @return whether it split any nest
 */
bool split_outputs(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    auto computes = [](structured_control_flow::Sequence& body) {
        for (size_t k = 0; k < body.size(); ++k) {
            auto* block = dynamic_cast<structured_control_flow::Block*>(&body.at(k));
            if (!block || !block->dataflow().library_nodes().empty()) {
                return false;
            }
        }
        return body.size() > 0;
    };
    std::vector<std::vector<structured_control_flow::Map*>> nests;
    std::function<void(structured_control_flow::Sequence&)> collect = [&](structured_control_flow::Sequence& sequence) {
        for (size_t k = 0; k < sequence.size(); ++k) {
            auto* map = dynamic_cast<structured_control_flow::Map*>(&sequence.at(k));
            if (map && map->schedule_type().value() != ScheduleType_Axelera::value()) {
                std::vector<structured_control_flow::Map*> chain{map};
                while (chain.back()->root().size() == 1) {
                    auto* inner = dynamic_cast<structured_control_flow::Map*>(&chain.back()->root().at(0));
                    if (!inner) {
                        break;
                    }
                    chain.push_back(inner);
                }
                if (computes(chain.back()->root())) {
                    nests.push_back(chain);
                }
            } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&sequence.at(k))) {
                collect(loop->root());
            } else if (auto* inner = dynamic_cast<structured_control_flow::Sequence*>(&sequence.at(k))) {
                collect(*inner);
            }
        }
    };
    collect(sdfg.root());
    bool changed = false;
    for (auto& chain : nests) {
        auto& body = chain.back()->root();
        auto written_arrays = [&](structured_control_flow::Block& block) {
            std::vector<std::string> arrays;
            for (auto* node : block.dataflow().data_nodes()) {
                if (block.dataflow().in_degree(*node) > 0 && !dynamic_cast<data_flow::ConstantNode*>(node) &&
                    !dynamic_cast<const types::Scalar*>(&sdfg.type(node->data())) &&
                    std::ranges::find(arrays, node->data()) == arrays.end()) {
                    arrays.push_back(node->data());
                }
            }
            return arrays;
        };
        // In each block, each but one array moves into a block of its own before it, as long as one can: an array
        // computed from the value another is stored, which the block reads back after, can only move once that one
        // has.
        bool split = false;
        for (size_t b = 0; b < body.size(); ++b) {
            auto& block = static_cast<structured_control_flow::Block&>(body.at(b));
            for (auto arrays = written_arrays(block); arrays.size() > 1; arrays = written_arrays(block)) {
                bool moved = false;
                for (auto& array : arrays) {
                    data_flow::AccessNode* target = nullptr;
                    for (auto* node : block.dataflow().data_nodes()) {
                        if (node->data() == array && block.dataflow().in_degree(*node) > 0) {
                            target = node;
                        }
                    }
                    sdfg::code_motion::transformations::BlockSplit block_split(block, *target);
                    if (!block_split.can_be_applied(builder, analysis_manager)) {
                        continue;
                    }
                    block_split.apply(builder, analysis_manager);
                    analysis_manager.invalidate_all();
                    // The new block lies before this one.
                    ++b;
                    split = moved = true;
                    break;
                }
                if (!moved) {
                    break;
                }
            }
        }
        // Only a body that writes several arrays distributes, as an initialization and the accumulation into one stay.
        std::set<std::string> outputs;
        for (size_t b = 0; b < body.size(); ++b) {
            for (auto& array : written_arrays(static_cast<structured_control_flow::Block&>(body.at(b)))) {
                outputs.insert(array);
            }
        }
        if (outputs.size() < 2) {
            continue;
        }
        // The maps then distribute over the blocks, innermost first.
        for (auto loop = chain.rbegin(); loop != chain.rend(); ++loop) {
            while ((*loop)->root().size() > 1) {
                sdfg::reordering::transformations::LoopDistribute distribute(**loop);
                if (!distribute.can_be_applied(builder, analysis_manager)) {
                    break;
                }
                distribute.apply(builder, analysis_manager);
                analysis_manager.invalidate_all();
                changed = true;
            }
        }
        changed |= split;
    }
    return changed;
}

/**
 * Stores the rows of transients that are no whole PWORDs a whole number of PWORDs apart (see
 * transformations::ArrayPadding): rows start PWORDs, as streams and DMAs of tiles of them need, and a row streams
 * whole within its own. Their rows are the lengths their accesses step through, the least coefficient past one.
 */
void pad_rows(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    std::vector<std::string> containers;
    for (auto& container : sdfg.containers()) {
        if (sdfg.is_transient(container) && dynamic_cast<const types::Pointer*>(&sdfg.type(container))) {
            containers.push_back(container);
        }
    }
    for (auto& container : containers) {
        auto declared = analysis::declaration(sdfg, container);
        auto* pointer = declared ? dynamic_cast<const types::Pointer*>(&*declared) : nullptr;
        auto* element = pointer && pointer->has_pointee_type()
                            ? dynamic_cast<const types::Scalar*>(&pointer->pointee_type())
                            : nullptr;
        if (!element) {
            continue;
        }
        std::optional<int64_t> elements, length;
        bool flat = true;
        for (auto& site : analysis_manager.get<analysis::ContainerSites>().of(container)) {
            auto* block = site.access ? dynamic_cast<const structured_control_flow::Block*>(site.node) : nullptr;
            if (!block) {
                flat = false;
                break;
            }
            for (auto& memlet : block->dataflow().edges()) {
                auto* node = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
                if (!node || node->data() != container) {
                    node = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
                }
                if (!node || node->data() != container) {
                    continue;
                }
                if (auto* malloc = dynamic_cast<const stdlib::MallocNode*>(&memlet.src())) {
                    auto bytes = sdfg::symbolic::constant(sdfg::symbolic::expand(malloc->size()));
                    auto size = sdfg::symbolic::constant(types::get_type_size(*element, false));
                    elements = bytes && size && *size > 0 ? std::optional(*bytes / *size) : std::nullopt;
                    continue;
                }
                if (memlet.subset().size() != 1) {
                    continue;
                }
                auto index = sdfg::symbolic::expand(memlet.subset().front());
                for (auto& atom : sdfg::symbolic::atoms(index)) {
                    auto coefficient =
                        sdfg::symbolic::constant(sdfg::symbolic::affine_decomposition(index, atom, true).coeff);
                    if (coefficient && *coefficient > 1 && (!length || *coefficient < *length)) {
                        length = *coefficient;
                    }
                }
            }
        }
        if (!flat || !elements || !length || *length <= lanes || *length % lanes == 0 || *elements % *length != 0) {
            continue;
        }
        auto pitch = (*length + lanes - 1) / lanes * lanes;
        transformations::ArrayPadding padding(container, *elements / *length, *length, pitch);
        if (padding.can_be_applied(builder, analysis_manager)) {
            padding.apply(builder, analysis_manager);
        }
    }
}

} // namespace

bool SDFGScheduler::realize(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    const sdfg::scheduling::SDFGSchedule& schedule
) const {
    bool changed = RemoteSDFGScheduler::realize(builder, analysis_manager, schedule);
    return split_outputs(builder, analysis_manager) || changed;
}

bool SDFGScheduler::normalize(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    split_outputs(builder, analysis_manager);
    // Before the normal form collapses nests over rows that are contiguous.
    pad_rows(builder, analysis_manager);
    NormalFormPass().run_pass(builder, analysis_manager);
    passes::LaneLayoutPass().run_pass(builder, analysis_manager);
    // The scheduler plans the steps datapaths run, so that it keeps what they hand each other in L1. The matmuls' loops
    // are steps of their own already.
    auto matmul_steps = expand_int8_matmuls(builder, analysis_manager);
    // Steps that run library nodes the target runs itself stay as the target splits them (see refine); those
    // around them, which reach their operands through memory, split as any.
    std::vector<structured_control_flow::StructuredLoop*> loops;
    std::function<void(structured_control_flow::Sequence&)> collect = [&](auto& sequence) {
        for (size_t i = 0; i < sequence.size(); ++i) {
            auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&sequence.at(i));
            if (auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&sequence.at(i))) {
                for (size_t k = 0; k < branches->size(); ++k) {
                    collect(branches->at(k).first);
                }
            }
            if (!loop || loop->schedule_type().value() == ScheduleType_Axelera::value() ||
                matmul_steps.contains(loop)) {
                continue;
            }
            if (dynamic_cast<structured_control_flow::Map*>(loop) ||
                dynamic_cast<structured_control_flow::Reduce*>(loop)) {
                if (library_operands(*loop).empty()) {
                    loops.push_back(loop);
                }
            } else {
                collect(loop->root());
            }
        }
    };
    collect(builder.subject().root());
    LoopScheduler().split_steps(builder, analysis_manager, loops);
    return true;
}

std::optional<sdfg::scheduling::machine_model::MachineModel> SDFGScheduler::
    processor(const sdfg::analysis::AnalysisManager& analysis_manager) const {
    return arch(analysis_manager.options()).processor(num_cores(analysis_manager.options()));
}

void SDFGScheduler::parallelize(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Map& blocks,
    const sdfg::scheduling::ScheduleLevel& level
) const {
    // realize() cuts loops of constant extents into constant blocks.
    auto cores = *sdfg::symbolic::constant(blocks.num_iterations());
    builder.update_schedule_type(blocks, ScheduleType_Axelera::create(Level::Core, cores));
}

std::optional<types::StorageType> SDFGScheduler::staging_storage(const sdfg::scheduling::ScheduleLevel& level) const {
    return TileTarget().tier_storage(level.tier);
}

void SDFGScheduler::refine(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    sdfg::scheduling::SDFGSchedule& schedule
) const {
    auto level = schedule.distributed();
    if (!level) {
        return;
    }
    auto& root = builder.subject().root();
    // The scheduler's realize stages the steps of subgraphs that run on the cores' datapaths alone; those that run a
    // library node, such as a transpose or an arg step, or hand values to one in the same subgraph, run as the target
    // maps them. A library node a subgraph of its own runs hands its results on through memory. The plan's steps are at
    // the top level or in the bodies of sequential loops.
    std::map<size_t, structured_control_flow::StructuredLoop*> loops;
    for (auto& subgraph : schedule.subgraphs) {
        for (auto id : subgraph.nodes) {
            if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(builder.find_element_by_id(id))) {
                loops[id] = loop;
            }
        }
    }
    for (auto& subgraph : schedule.subgraphs) {
        // The steps of the contractions the MVM runs, such as their products' initialization: the MVM runs their
        // tiles (see MvmEinsumTransform).
        std::set<std::string> products;
        for (auto& contraction : subgraph.contractions) {
            products.insert(contraction.operands.back().container);
        }
        std::map<size_t, std::set<std::string>> operands;
        for (auto id : subgraph.nodes) {
            if (auto loop = loops.find(id); loop != loops.end()) {
                operands[id] = library_operands(*loop->second);
            }
        }
        // The scheduler's realize splits maps over the cores; a reduction the cores share needs its partial results
        // combined, as the target's programs do. A step none of whose loops' variables split runs whole on each
        // core, a reduction included.
        std::set<std::string> split;
        std::map<size_t, std::string> variable_of;
        if (auto* part = subgraph.at(*level)) {
            if (auto variables = part->properties.find("variables");
                variables != part->properties.end() && variables->is_object()) {
                for (auto& [variable, splits] : variables->items()) {
                    if (!splits.is_number() || splits.get<int64_t>() > 1) {
                        split.insert(variable);
                    }
                }
            }
            if (auto found = part->properties.find("loop_variables");
                found != part->properties.end() && found->is_object()) {
                for (auto& [loop, variable] : found->items()) {
                    variable_of[std::stoull(loop)] = variable.get<std::string>();
                }
            }
        }
        auto splits_reduction = [&](structured_control_flow::StructuredLoop& step) {
            if (dynamic_cast<structured_control_flow::Map*>(&step)) {
                return false;
            }
            bool splits = false;
            std::function<void(structured_control_flow::ControlFlowNode&)> visit = [&](auto& node) {
                if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
                    // Maps split freely; a loop that carries values from one iteration to the next may not.
                    auto variable = variable_of.find(loop->element_id());
                    if (!dynamic_cast<structured_control_flow::Map*>(loop)) {
                        splits |= variable == variable_of.end() || split.contains(variable->second);
                    }
                    visit(loop->root());
                } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                    for (size_t k = 0; k < sequence->size(); ++k) {
                        visit(sequence->at(k));
                    }
                }
            };
            visit(step);
            return splits && !split.empty();
        };
        // The containers the subgraph's tiles stage in the cores' memory, which realign them (see TileTarget::padding).
        std::set<std::string> staged;
        if (auto* part = subgraph.at(*level)) {
            for (auto& [container, extents] : part->tiles) {
                staged.insert(container);
            }
        }
        bool datapaths = std::ranges::all_of(subgraph.nodes, [&](size_t id) {
            auto loop = loops.find(id);
            if (loop == loops.end() || splits_reduction(*loop->second) || !operands.at(id).empty() ||
                std::ranges::any_of(operands, [&](auto& other) {
                    return accesses_any(*loop->second, other.second);
                })) {
                return false;
            }
            return accesses_any(*loop->second, products) ||
                   runs_on_datapaths(builder.subject(), analysis_manager, *loop->second, staged);
        });
        if (datapaths) {
            continue;
        }
        for (auto& part : subgraph.levels) {
            part.properties.erase("blocks");
            part.properties.erase("loops");
        }
    }
}

std::set<std::string> SDFGScheduler::lower_for_planning(builder::StructuredSDFGBuilder& copy, const Expand& expand) const {
    // The planner sees loops, not library nodes: the Int8 MatMuls and the transposes kept as steps become loops. The
    // plan names the original blocks, which the sched-time mapping maps onto the MVM as nodes.
    std::vector<std::pair<structured_control_flow::Block*, math::MathNode*>> nodes;
    // The transposer reads and writes memory, so no program keeps its source or target in L1, nor the MVM's weights.
    std::set<std::string> transposed;
    auto& sdfg = copy.subject();
    visitor::for_each_block(sdfg.root(), [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            auto matmul = dynamic_cast<math::tensor::MatMulNode*>(node);
            auto transpose = dynamic_cast<math::tensor::TensorCopyNode*>(node);
            if (((matmul && matmul->input_type() == types::PrimitiveType::Int8) || transpose) &&
                block.get_parent() == &sdfg.root()) {
                nodes.emplace_back(&block, static_cast<math::MathNode*>(node));
            }
            if (transpose) {
                for (auto& memlet : block.dataflow().in_edges(*transpose)) {
                    transposed.insert(static_cast<const data_flow::AccessNode&>(memlet.src()).data());
                }
            }
            // The MVM loads its weights into the IMC from memory: no program computes them in its cores' L1s.
            if (matmul && matmul->input_type() == types::PrimitiveType::Int8) {
                for (auto& memlet : block.dataflow().in_edges(*matmul)) {
                    if (memlet.dst_conn() == "B") {
                        transposed.insert(static_cast<const data_flow::AccessNode&>(memlet.src()).data());
                    }
                }
            }
        }
    });
    for (auto& [block, node] : nodes) {
        // A copy's expansion indexes its operands by their tensor types, which pointers lost before codegen.
        if (auto copy_node = dynamic_cast<math::tensor::TensorCopyNode*>(node)) {
            for (auto& memlet : block->dataflow().in_edges(*copy_node)) {
                auto pointer = dynamic_cast<const types::Pointer*>(&memlet.base_type());
                if (!pointer || !pointer->has_pointee_type()) {
                    continue;
                }
                auto& element = static_cast<const types::Scalar&>(pointer->pointee_type());
                auto& layout = memlet.dst_conn() == "X" ? copy_node->layout_x() : copy_node->layout_y();
                memlet.set_base_type(types::Tensor(element, layout));
            }
        }
        expand(*block, *node);
    }
    return transposed;
}

std::unordered_map<std::string, std::int64_t> SDFGScheduler::element_bytes(StructuredSDFG& copy) const {
    // The accesses as the planner sees them: per dimension, delinearized, one loop's counter plus a constant.
    // Statements are single operations handing values on through scalars, so the matrix is another statement's of the
    // same loop.
    sdfg::analysis::AnalysisManager analysis_manager(copy);
    auto& assumptions = analysis_manager.get<sdfg::analysis::AssumptionsAnalysis>();
    struct Access {
        std::string array;
        std::vector<size_t> loops; ///< per dimension, the loop whose counter indexes it
    };
    std::vector<Access> accesses;
    visitor::for_each_block(copy.root(), [&](structured_control_flow::Block& block) {
        // A loop of one iteration fixes its counter, as a statement's domain does.
        std::map<std::string, size_t> counters;
        sdfg::symbolic::ExpressionMapping fixed;
        for (auto* ancestor : structured_control_flow::ControlFlowNode::parent_chain(block)) {
            if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(ancestor)) {
                if (sdfg::symbolic::constant(loop->num_iterations()) == 1) {
                    fixed.try_emplace(loop->indvar(), loop->init());
                } else {
                    counters.try_emplace(loop->indvar()->get_name(), loop->element_id());
                }
            }
        }
        auto& assums = assumptions.get(block, true);
        for (auto& memlet : block.dataflow().edges()) {
            auto* access = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
            if (!access) {
                access = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
            }
            if (!access || dynamic_cast<const data_flow::ConstantNode*>(access) || memlet.subset().empty()) {
                continue;
            }
            auto indices = memlet.subset();
            for (auto& index : indices) {
                index = sdfg::symbolic::expand(sdfg::symbolic::subs(index, fixed));
            }
            if (indices.size() == 1) {
                if (auto delinearized = sdfg::symbolic::delinearize(indices[0], assums); delinearized.success) {
                    indices = delinearized.indices;
                }
            }
            Access pattern{access->data(), {}};
            for (auto& index : indices) {
                auto atoms = sdfg::symbolic::atoms(index);
                if (atoms.size() != 1 || !counters.contains((*atoms.begin())->get_name()) ||
                    !sdfg::symbolic::constant(sdfg::symbolic::sub(index, *atoms.begin()))) {
                    break;
                }
                pattern.loops.push_back(counters.at((*atoms.begin())->get_name()));
            }
            if (pattern.loops.size() == indices.size()) {
                accesses.push_back(std::move(pattern));
            }
        }
    });
    std::set<size_t> row_loops;
    for (auto& access : accesses) {
        row_loops.insert(access.loops.begin(), access.loops.end() - 1);
    }
    auto& types = analysis_manager.get<sdfg::analysis::TypeAnalysis>();
    std::unordered_map<std::string, std::int64_t> bytes;
    for (auto& access : accesses) {
        if (access.loops.size() != 1 || !row_loops.contains(access.loops.front())) {
            continue;
        }
        const types::IType* element = types.element_type(access.array);
        if (!element) {
            element = types.info(access.array).declared_hint;
        }
        auto size = element ? static_cast<std::int64_t>(types::bit_width(element->primitive_type()) / 8) : 0;
        bytes[access.array] = std::max<std::int64_t>(1, size) * static_cast<std::int64_t>(PWORD_LANES);
    }
    return bytes;
}

namespace {

/// The arrays @p nest writes from inside a PWORD: its first element, every counter at its first value, is not one's.
std::set<std::string> misaligned_writes(StructuredSDFG& sdfg, structured_control_flow::StructuredLoop& nest) {
    std::set<std::string> misaligned;
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    visitor::for_each_block(nest, [&](structured_control_flow::Block& block) {
        sdfg::symbolic::ExpressionMapping first;
        for (auto* node : structured_control_flow::ControlFlowNode::parent_chain(block)) {
            if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(node)) {
                first[loop->indvar()] = loop->init();
            }
            if (node == &nest) {
                break;
            }
        }
        for (auto& memlet : block.dataflow().edges()) {
            auto* access = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
            if (!access || memlet.subset().empty() || sdfg.kind(access->data()) == types::TypeID::Scalar) {
                continue;
            }
            auto strides = codegen::element_strides(*analysis::declaration(sdfg, access->data()));
            if (strides.size() != memlet.subset().size()) {
                continue;
            }
            sdfg::symbolic::Expression index = sdfg::symbolic::zero();
            for (size_t d = 0; d < strides.size(); ++d) {
                index = sdfg::symbolic::add(index, sdfg::symbolic::mul(sdfg::symbolic::integer(strides[d]), memlet.subset()[d]));
            }
            auto start = sdfg::symbolic::constant(sdfg::symbolic::expand(sdfg::symbolic::subs(index, first)));
            if (start && (*start % lanes + lanes) % lanes != 0) {
                misaligned.insert(access->data());
            }
        }
    });
    return misaligned;
}

} // namespace

std::set<std::string> SDFGScheduler::one_processor(StructuredSDFG& copy) const {
    sdfg::analysis::AnalysisManager analysis_manager(copy);
    std::set<std::string> outputs;
    std::function<void(structured_control_flow::Sequence&)> visit = [&](auto& sequence) {
        for (size_t i = 0; i < sequence.size(); ++i) {
            auto& node = sequence.at(i);
            analysis::StencilPlan plan;
            auto* map = dynamic_cast<structured_control_flow::Map*>(&node);
            if (map && legality::stencil_obstacle(copy, analysis_manager, *map, plan).empty()) {
                outputs.insert(plan.datapath.output->container);
            } else if (map) {
                // A tile written from inside a PWORD is copied out exactly, overlaid on the PWORDs around it: two
                // processors' tiles sharing one would each write back the other's old values.
                auto writes = misaligned_writes(copy, *map);
                outputs.insert(writes.begin(), writes.end());
            } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
                visit(loop->root());
            } else if (auto* loop = dynamic_cast<structured_control_flow::While*>(&node)) {
                visit(loop->root());
            } else if (auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
                for (size_t k = 0; k < branches->size(); ++k) {
                    visit(branches->at(k).first);
                }
            }
        }
    };
    visit(copy.root());
    return outputs;
}

std::set<std::string> SDFGScheduler::laid_out(const StructuredSDFG& copy) const {
    std::set<std::string> constants;
    if (auto found = copy.metadata().find(std::string(CONSTANT_ARGUMENTS)); found != copy.metadata().end()) {
        std::stringstream names(found->second);
        for (std::string name; std::getline(names, name, ',');) {
            constants.insert(name);
        }
    }
    return constants;
}

std::int64_t SDFGScheduler::tile_bytes(const sdfg::scheduling::ScheduleLevel& level) const {
    return level.tier == "l1" ? level.bytes / STAGING_SHARE : level.bytes;
}

} // namespace docc::target::axelera::scheduling
