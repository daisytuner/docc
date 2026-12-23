#include "docc/target/axelera/scheduling/sdfg_scheduler.h"

#include <algorithm>
#include <functional>
#include <map>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/fp_math/contractions/row_major_operand.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sstream>

#include <sdfg/analysis/assumptions_analysis.h>
#include <sdfg/analysis/type_analysis.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/math/cmath/cmath_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>
#include <sdfg/passes/expansion/library_node_expansion_pass.h>
#include <sdfg/passes/structured_control_flow/sequence_fusion.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/symbolic/delinearization.h>
#include <sdfg/types/pointer.h>
#include <sdfg/types/tensor.h>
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

/// Whether the step @p loop runs on datapaths, as LoopScheduler would schedule it: those it rejects stay as they are,
/// for the code generator to report why.
bool runs_on_datapaths(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop
) {
    // A sequential loop around steps, such as a time loop, runs its steps one iteration after the other.
    if (auto* sequential = dynamic_cast<structured_control_flow::For*>(&loop)) {
        auto& body = sequential->root();
        bool any = false;
        for (size_t i = 0; i < body.size(); ++i) {
            if (auto* step = dynamic_cast<structured_control_flow::StructuredLoop*>(&body.at(i))) {
                if (!runs_on_datapaths(sdfg, analysis_manager, *step)) {
                    return false;
                }
                any = true;
            }
        }
        if (any) {
            return true;
        }
    }
    auto cores = legality::datapath_cores(sdfg, analysis_manager, loop, num_cores(analysis_manager.options()));
    return cores > 1 || legality::datapath_obstacle(sdfg, analysis_manager, loop, cores).empty();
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
        auto k = symbolic::constant(matmul->k()), n = symbolic::constant(matmul->n());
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

} // namespace

bool SDFGScheduler::normalize(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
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
    auto cores = *symbolic::constant(blocks.num_iterations());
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
        bool datapaths = std::ranges::all_of(subgraph.nodes, [&](size_t id) {
            auto loop = loops.find(id);
            if (loop == loops.end() || splits_reduction(*loop->second) || !operands.at(id).empty() ||
                std::ranges::any_of(operands, [&](auto& other) {
                    return accesses_any(*loop->second, other.second);
                })) {
                return false;
            }
            return accesses_any(*loop->second, products) ||
                   runs_on_datapaths(builder.subject(), analysis_manager, *loop->second);
        });
        if (datapaths) {
            continue;
        }
        for (auto& part : subgraph.levels) {
            part.properties.erase("blocks");
            part.properties.erase("loops");
        }
    }
    size_t stencils = 0;
    for (size_t i = 0; i < root.size(); ++i) {
        auto* map = dynamic_cast<structured_control_flow::Map*>(&root.at(i));
        analysis::StencilPlan stencil;
        if (!map || !legality::stencil_obstacle(builder.subject(), analysis_manager, *map, stencil).empty()) {
            continue;
        }
        auto output = stencil.datapath.output->container;
        for (auto& subgraph : schedule.subgraphs) {
            auto* part = subgraph.at(*level);
            if (subgraph.outputs != std::set<std::string>{output} || !part) {
                continue;
            }
            // A stencil runs its own schedule on one core (see legality::stencil_obstacle).
            auto traffic = instrumentation::stencil_traffic(stencil);
            auto bytes = traffic.total() + traffic.l2_to_l1 + traffic.l1_to_l2;
            schedule.bytes += bytes - part->bytes;
            part->bytes = bytes;
            part->properties["variables"] = nlohmann::json::object();
            // Nor does the scheduler's realize cut its loops.
            part->properties.erase("blocks");
            part->properties.erase("loops");
            part->splits.erase(output);
            ++stencils;
        }
    }
    if (stencils && stencils == schedule.subgraphs.size()) {
        schedule.levels.at(*level).processors = 1;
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
        symbolic::ExpressionMapping fixed;
        for (auto* ancestor : structured_control_flow::ControlFlowNode::parent_chain(block)) {
            if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(ancestor)) {
                if (symbolic::constant(loop->num_iterations()) == 1) {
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
                index = symbolic::expand(symbolic::subs(index, fixed));
            }
            if (indices.size() == 1) {
                if (auto delinearized = symbolic::delinearize(indices[0], assums); delinearized.success) {
                    indices = delinearized.indices;
                }
            }
            Access pattern{access->data(), {}};
            for (auto& index : indices) {
                auto atoms = symbolic::atoms(index);
                if (atoms.size() != 1 || !counters.contains((*atoms.begin())->get_name()) ||
                    !symbolic::constant(symbolic::sub(index, *atoms.begin()))) {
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
