#include "sdfg/fp_math/passes/reciprocal_math.h"

#include <cmath>
#include <iomanip>
#include <map>
#include <optional>
#include <sstream>
#include <unordered_map>
#include <vector>

#include "sdfg/analysis/type_analysis.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/types/pointer.h"
#include "sdfg/visitor/for_each.h"

namespace sdfg {
namespace fp_math {

namespace {

/// The innermost loop around @p node, if any.
const structured_control_flow::StructuredLoop* innermost_loop(const structured_control_flow::ControlFlowNode& node) {
    for (auto* parent = node.get_parent(); parent; parent = parent->get_parent()) {
        if (auto loop = dynamic_cast<const structured_control_flow::StructuredLoop*>(parent)) {
            return loop;
        }
    }
    return nullptr;
}

/// Turns the division @p division in @p block into a multiplication whose divisor input @p divisor reads @p factor
/// at @p subset as @p base_type instead.
void multiply_instead(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Block& block,
    data_flow::Tasklet& division,
    const data_flow::Memlet& divisor,
    data_flow::AccessNode& factor,
    const data_flow::Subset& subset,
    const types::IType& base_type
) {
    auto& source = divisor.src();
    auto connector = divisor.dst_conn();
    builder.remove_memlet(block, divisor);
    // The divisor's node, unless something else accesses it.
    if (block.dataflow().in_degree(source) == 0 && block.dataflow().out_degree(source) == 0) {
        builder.remove_node(block, source);
    }
    builder.update_tasklet(division, data_flow::TaskletCode::fp_mul);
    builder.add_computational_memlet(block, factor, division, connector, subset, base_type);
}

/// @p value as a literal of a C double, exactly.
std::string literal(double value) {
    std::ostringstream stream;
    stream << std::setprecision(17) << value;
    return stream.str();
}

} // namespace

bool ReciprocalMathPass::run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    // Every memlet writing each container, but allocations.
    std::unordered_map<std::string, std::vector<std::pair<structured_control_flow::Block*, const data_flow::Memlet*>>>
        writes;
    struct Division {
        structured_control_flow::Block* block;
        data_flow::Tasklet* tasklet;
        const data_flow::Memlet* divisor;
    };
    std::vector<Division> divisions;
    std::unordered_map<std::string, size_t> reads;
    visitor::for_each_block(sdfg.root(), [&](structured_control_flow::Block& block) {
        auto& dataflow = block.dataflow();
        for (auto& memlet : dataflow.edges()) {
            auto access = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
            if (access && !dynamic_cast<const stdlib::MallocNode*>(&memlet.src())) {
                writes[access->data()].push_back({&block, &memlet});
            }
            // Releasing a transient reads no element of it.
            auto read = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
            if (read && !dynamic_cast<const stdlib::FreeNode*>(&memlet.dst())) {
                ++reads[read->data()];
            }
        }
        for (auto* tasklet : dataflow.tasklets()) {
            if (tasklet->code() != data_flow::TaskletCode::fp_div || tasklet->inputs().size() != 2) {
                continue;
            }
            for (auto& memlet : dataflow.in_edges(*tasklet)) {
                if (memlet.dst_conn() == tasklet->inputs().at(1)) {
                    divisions.push_back({&block, tasklet, &memlet});
                }
            }
        }
    });

    // The divisions by each transient that could divide by its reciprocal instead.
    std::map<std::string, std::vector<const Division*>> hoistable;
    for (auto& division : divisions) {
        auto access = dynamic_cast<const data_flow::AccessNode*>(&division.divisor->src());
        if (!access || dynamic_cast<const data_flow::ConstantNode*>(access)) {
            continue;
        }
        auto& name = access->data();
        auto loop = innermost_loop(*division.block);
        auto written = writes.find(name);
        if (loop && sdfg.is_transient(name) && written != writes.end() && written->second.size() == 1 &&
            written->second.front().first != division.block &&
            std::ranges::none_of(division.divisor->subset(), [&](auto& index) {
                return symbolic::uses(index, loop->indvar());
            })) {
            hoistable[name].push_back(&division);
        }
    }

    std::map<std::string, std::string> reciprocals;
    bool applied = false;
    for (auto& [block, tasklet, divisor] : divisions) {
        if (auto constant = dynamic_cast<const data_flow::ConstantNode*>(&divisor->src())) {
            double value = 0;
            try {
                value = std::stod(constant->data());
            } catch (const std::exception&) {
                continue;
            }
            if (value == 0 || !std::isfinite(value) || !std::isfinite(1 / value)) {
                continue;
            }
            // The division's float type, which a constant divisor such as an integer need not have.
            std::optional<types::PrimitiveType> result;
            for (auto& memlet : block->dataflow().out_edges(*tasklet)) {
                auto& written = memlet.base_type();
                auto pointer = dynamic_cast<const types::Pointer*>(&written);
                auto& element = pointer && pointer->has_pointee_type() ? pointer->pointee_type() : written;
                if (auto scalar = dynamic_cast<const types::Scalar*>(&element)) {
                    result = scalar->primitive_type();
                }
            }
            if (!result || !types::is_floating_point(*result)) {
                continue;
            }
            types::Scalar type(*result);
            auto& factor = builder.add_constant(*block, literal(1 / value), type, constant->debug_info());
            multiply_instead(builder, *block, *tasklet, *divisor, factor, {}, type);
            applied = true;
            continue;
        }
        auto access = dynamic_cast<const data_flow::AccessNode*>(&divisor->src());
        if (!access) {
            continue;
        }
        auto& name = access->data();
        // Only if every read of the transient divides by it, so that the transient is dead afterwards and the rewrite
        // stores no more than before.
        auto candidates = hoistable.find(name);
        if (candidates == hoistable.end() || candidates->second.size() != reads[name]) {
            continue;
        }
        auto written = writes.find(name);
        bool pointer = sdfg.kind(name) == types::TypeID::Pointer;
        auto element = pointer ? analysis_manager.get<analysis::TypeAnalysis>().element_type_or_hint(name)
                               : &sdfg.value_type(name);
        auto scalar = dynamic_cast<const types::Scalar*>(element);
        if (!scalar || !types::is_floating_point(scalar->primitive_type())) {
            continue;
        }
        auto reciprocal = reciprocals.find(name);
        if (reciprocal == reciprocals.end()) {
            auto [producer, write] = written->second.front();
            // A pointer is allocated as the transient it mirrors.
            const stdlib::MallocNode* allocation = nullptr;
            visitor::for_each_block(sdfg.root(), [&](structured_control_flow::Block& candidate) {
                for (auto& memlet : candidate.dataflow().edges()) {
                    auto target = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
                    auto malloc = dynamic_cast<const stdlib::MallocNode*>(&memlet.src());
                    if (target && malloc && target->data() == name) {
                        allocation = malloc;
                    }
                }
            });
            if (pointer && !allocation) {
                continue;
            }
            auto r = builder.find_new_name(name + "_reciprocal");
            builder.copy_container(sdfg, name, ContainerRole::Transient, r);
            if (pointer) {
                auto& root = sdfg.root();
                auto& allocate = builder.add_block_before(root, root.at(0), producer->debug_info());
                auto& malloc =
                    builder.add_library_node<stdlib::MallocNode>(allocate, producer->debug_info(), allocation->size());
                builder.add_computational_memlet(
                    allocate, malloc, "_ret", builder.add_access(allocate, r), {}, *builder.declared_type(r)
                );
            }
            // r[k] = 1 / s[k], right after s[k] is written.
            auto& parent = static_cast<structured_control_flow::Sequence&>(*producer->get_parent());
            auto& compute = builder.add_block_after(parent, *producer, producer->debug_info());
            auto& inverse = builder.add_tasklet(compute, data_flow::TaskletCode::fp_div, "_out", {"_in1", "_in2"});
            builder.add_computational_memlet(
                compute, builder.add_constant(compute, "1.0", *scalar), inverse, "_in1", {}, *scalar
            );
            builder.add_computational_memlet(
                compute, builder.add_access(compute, name), inverse, "_in2", write->subset(), write->base_type()
            );
            builder.add_computational_memlet(
                compute, inverse, "_out", builder.add_access(compute, r), write->subset(), write->base_type()
            );
            reciprocal = reciprocals.emplace(name, r).first;
        }
        auto& factor = builder.add_access(*block, reciprocal->second, access->debug_info());
        auto subset = divisor->subset();
        auto base_type = divisor->base_type().clone();
        multiply_instead(builder, *block, *tasklet, *divisor, factor, subset, *base_type);
        applied = true;
    }
    if (applied) {
        analysis_manager.invalidate_all();
    }
    return applied;
}

bool reciprocal_math(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    const docc::target::TargetOptions& options,
    const docc::target::DoccTarget* target
) {
    if (!docc::target::resolve_reciprocal_math(options, target)) {
        return false;
    }
    ReciprocalMathPass pass;
    return pass.run(builder, analysis_manager);
}

} // namespace fp_math
} // namespace sdfg
