#include "sdfg/transformations/offloading/offload_transform.h"

#include <map>
#include <memory>
#include <string>
#include <unordered_map>

#include "sdfg/analysis/type_analysis.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/symbolic/symbolic.h"

#include "sdfg/data_flow/library_node.h"
#include "sdfg/optimization_report/pass_report_consumer.h"
#include "sdfg/types/utils.h"
#include "sdfg/visitor/immutable_structured_sdfg_visitor.h"
#include "symengine/symengine_rcp.h"

namespace sdfg {
namespace transformations {


OffloadTransform::OffloadTransform(structured_control_flow::StructuredLoop& loop, bool allow_dynamic_sizes)
    : loop_(loop), allow_dynamic_sizes_(allow_dynamic_sizes) {
}


bool OffloadTransform::can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    if (dynamic_cast<structured_control_flow::Map*>(&loop_) == nullptr &&
        dynamic_cast<structured_control_flow::Reduce*>(&loop_) == nullptr) {
        return false;
    }

    // Already-scheduled loops (e.g. tuned cutouts returned from remote tuning) must not be
    // offloaded again, which would nest device buffers (double offloading).
    if (loop_.schedule_type().category() != structured_control_flow::ScheduleTypeCategory::None) {
        if (report_) {
            report_->transform_impossible(this, "already scheduled");
        }
        DEBUG_PRINTLN("Cannot apply transform: loop already carries a non-sequential schedule");
        return false;
    }

    auto& sdfg = builder.subject();

    auto& arguments_analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    if (!arguments_analysis.inferred_types(analysis_manager, this->loop_)) {
        if (report_) {
            report_->transform_impossible(this, "unranged args");
        }
        DEBUG_PRINTLN("Cannot apply transform: argument types not inferred");
        return false;
    }
    auto& arguments = arguments_analysis.arguments(analysis_manager, this->loop_);
    auto& type_analysis = analysis_manager.get<analysis::TypeAnalysis>();

    // Criterion: arg Data Types must be continuous. A pointer argument's element is the one ArgumentsAnalysis sized
    // its transfer with; a value argument is its declaration.
    for (auto& [argument, meta] : arguments) {
        auto base_type = meta.is_ptr ? type_analysis.element_type_or_hint(argument, &this->loop_)
                                     : &sdfg.value_type(argument);
        if (base_type == nullptr) {
            if (report_) {
                report_->transform_impossible(this, "cannot infer type");
            }
            DEBUG_PRINTLN("Cannot apply transform: argument type cannot be inferred");
            return false;
        }
        if (!types::is_contiguous_type(*base_type, sdfg)) {
            if (report_) {
                report_->transform_impossible(this, "type is not contiguous");
            }
            DEBUG_PRINTLN("Cannot apply transform: argument type is not contiguous");
            return false;
        }
        if (meta.is_scalar && meta.is_output) {
            if (report_) {
                report_->transform_impossible(this, "scalar output");
            }
            DEBUG_PRINTLN("Cannot apply transform: map writes to scalar argument");
            return false;
        }
    }

    // Note: arbitrary `init` and `stride` are permitted on the kernel-boundary
    // Map. The CUDA/ROCm dispatchers emit
    //   `<map.indvar> = init + thread_flat_id * stride`,
    // and `num_iterations()` already accounts for both when computing the grid
    // geometry.
    if (loop_.num_iterations().is_null()) {
        if (report_) {
            report_->transform_impossible(this, "cannot determine num iterations");
        }
        DEBUG_PRINTLN("Cannot apply transform: cannot determine number of iterations for map");
        return false;
    }

    // Criterion: Map cannot write to scalar arguments
    for (auto& [argument, meta] : arguments) {
        if (meta.is_scalar && meta.is_output) {
            if (report_) {
                report_->transform_impossible(this, "scalar output");
            }
            DEBUG_PRINTLN("Cannot apply transform: map writes to scalar argument");
            return false;
        }
    }

    if (!arguments_analysis.argument_size_known(analysis_manager, this->loop_, allow_dynamic_sizes_)) {
        if (report_) {
            report_->transform_impossible(this, "args not understood");
        }
        DEBUG_PRINTLN("Cannot apply transform: argument sizes not known");
        return false;
    }

    // Criterion: Map cannot contain function calls with side effects (e.g. library nodes that write to memory)
    SideEffectFinder side_effect_finder(sdfg, analysis_manager, this->loop_);
    if (side_effect_finder.visit()) {
        if (report_) {
            report_->transform_impossible(this, "side effects");
        }
        DEBUG_PRINTLN("Cannot apply transform: map contains library nodes with side effects");
        return false;
    }

    if (report_) {
        report_->transform_possible(this);
    }
    return true;
}

void OffloadTransform::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    // Schedule
    builder.update_schedule_type(this->loop_, transformed_schedule_type());

    auto& sdfg = builder.subject();

    // Identify arguments and locals
    auto& arguments_analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();

    auto& arguments = arguments_analysis.arguments(analysis_manager, this->loop_);
    auto& locals = arguments_analysis.locals(analysis_manager, this->loop_);

    // Infer subsets for arguments
    auto& argument_sizes = arguments_analysis.argument_sizes(analysis_manager, this->loop_, allow_dynamic_sizes_);

    // The offloading memlets of a pointer argument carry the element its transfer was sized with.
    auto& type_analysis = analysis_manager.get<analysis::TypeAnalysis>();
    std::unordered_map<std::string, std::unique_ptr<types::IType>> elements;
    for (auto& [argument, meta] : arguments) {
        if (!meta.is_ptr) {
            continue;
        }
        auto element = type_analysis.element_type_or_hint(argument, &this->loop_);
        elements.emplace(argument, element ? element->clone() : nullptr);
    }
    auto transfer_type = [&](const std::string& container, const std::string& argument) {
        return types::with_pointee(type_analysis.declaration(container), elements.at(argument).get());
    };

    auto parent_scope = static_cast<structured_control_flow::Sequence*>(this->loop_.get_parent());

    // Key the device-buffer names by THIS map's element id so every offloaded loop nest gets its own SSA device
    // buffer. Keying by the parent scope instead would make two maps under the same sequence that offload the same
    // host container resolve to one device name, allocated and freed once per map -- a single device name carrying
    // multiple alloc/free lifetimes. DataTransferMinimization's reuse reconciliation bails on exactly that
    // (a device buffer with more than one free cannot be proven double-free safe), which blocks the D2H->H2D
    // device aliasing and leaves a redundant host round-trip. One buffer per loop nest keeps each name single-alloc
    // single-free, so the reuse fires and DeadDataElimination can drop the now-userless staging container.
    std::string container_prefix = copy_prefix() + std::to_string(this->loop_.element_id()) + "_";

    // Allocate arguments and locals
    allocate_locals_on_device_stack(builder, analysis_manager, locals);
    handle_device_setup_and_teardown(builder, arguments, argument_sizes, container_prefix);

    // Copy-in arguments to device memory & allocation
    for (auto& [argument, meta] : arguments) {
        if (!meta.is_ptr) {
            continue;
        }
        auto argument_device = container_prefix + argument;
        auto& new_block = builder.add_block_before(*parent_scope, this->loop_, this->loop_.debug_info());
        auto& size = argument_sizes.at(argument);
        auto host_type = transfer_type(argument, argument);
        auto device_type = transfer_type(argument_device, argument);
        copy_to_device_with_allocation(
            builder, argument, argument_device, *host_type, *device_type, size, SymEngine::null, new_block
        );
    }

    update_loop_containers(arguments, container_prefix);

    // Copy-out arguments to host memory & free
    for (auto& [argument, meta] : arguments) {
        if (!meta.is_ptr) {
            continue;
        }
        auto argument_device = container_prefix + argument;
        auto& new_block = builder.add_block_after(*parent_scope, this->loop_, this->loop_.debug_info());
        auto& size = argument_sizes.at(argument);
        auto host_type = transfer_type(argument, argument);
        auto device_type = transfer_type(argument_device, argument);
        if (!skip_unneeded_d2h_ || meta.is_output) {
            copy_from_device_with_free(
                builder, new_block, argument, argument_device, *host_type, *device_type, size, SymEngine::null
            );
        } else {
            deallocate_device_arg(builder, new_block, argument_device, *device_type, size, SymEngine::null);
        }
    }

    if (report_) {
        report_->transform_applied(this);
    }
}

void OffloadTransform::handle_device_setup_and_teardown(
    builder::StructuredSDFGBuilder& builder,

    const std::map<std::string, analysis::RegionArgument>& arguments,
    const std::unordered_map<std::string, symbolic::Expression>& argument_sizes,
    std::string prefix
) {
    // Add managed buffers for pointer arguments
    for (auto& [argument, meta] : arguments) {
        if (!meta.is_ptr || builder.subject().exists(prefix + argument)) {
            continue;
        }
        auto argument_device = prefix + argument;

        auto arg_size = argument_sizes.at(argument);

        add_device_buffer(builder, argument, argument_device, arg_size);
    }
}

void OffloadTransform::
    update_loop_containers(const std::map<std::string, analysis::RegionArgument>& arguments, std::string prefix) {
    for (auto& [argument, meta] : arguments) {
        if (meta.is_ptr) {
            auto argument_device = prefix + argument;
            this->loop_.replace(symbolic::symbol(argument), symbolic::symbol(argument_device));
        }
    }
}

bool ::sdfg::transformations::SideEffectFinder::accept(structured_control_flow::Block& node) {
    for (const auto& lib_node : node.dataflow().library_nodes()) {
        if (lib_node->side_effect()) {
            return true;
        }
    }
    return false;
}

bool ::sdfg::transformations::SideEffectFinder::visit() {
    return visitor::ImmutableStructuredSDFGVisitor::visit_internal(loop_.StructuredLoop::root());
}

::sdfg::transformations::SideEffectFinder::SideEffectFinder(
    StructuredSDFG& sdfg, analysis::AnalysisManager& analysis_manager, structured_control_flow::StructuredLoop& loop
)
    : visitor::ImmutableStructuredSDFGVisitor(sdfg, analysis_manager), loop_(loop) {
}

} // namespace transformations
} // namespace sdfg
