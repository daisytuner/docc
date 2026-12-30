#include "docc/target/axelera/analysis/container_elements.h"
#include "docc/target/axelera/analysis/declarations.h"

#include <functional>

#include <sdfg/analysis/arguments_analysis.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/sequence.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <sdfg/structured_control_flow/while.h>
#include <sdfg/types/array.h>
#include <sdfg/types/pointer.h>
#include <sdfg/types/utils.h>

#include "docc/target/axelera/analysis/programs.h"

namespace docc::target::axelera::analysis {

using namespace sdfg;

std::optional<int64_t>
allocated_elements(const StructuredSDFG& sdfg, const std::string& name, const types::Scalar& element) {
    // The malloc may sit in the body of a loop, such as a scan's, which allocates the buffer per iteration.
    std::optional<int64_t> found;
    std::function<void(const structured_control_flow::ControlFlowNode&)> visit = [&](auto& node) {
        if (auto block = dynamic_cast<const structured_control_flow::Block*>(&node)) {
            for (auto* library : block->dataflow().library_nodes()) {
                auto malloc = dynamic_cast<const stdlib::MallocNode*>(library);
                if (!malloc) {
                    continue;
                }
                for (auto& memlet : block->dataflow().out_edges(*malloc)) {
                    if (static_cast<const data_flow::AccessNode&>(memlet.dst()).data() != name) {
                        continue;
                    }
                    auto elements =
                        sdfg::symbolic::expand(sdfg::symbolic::div(malloc->size(), types::get_type_size(element, false)));
                    if (!found && SymEngine::is_a<SymEngine::Integer>(*elements)) {
                        found = SymEngine::down_cast<const SymEngine::Integer&>(*elements).as_int();
                    }
                }
            }
        } else if (auto sequence = dynamic_cast<const structured_control_flow::Sequence*>(&node)) {
            for (size_t i = 0; i < sequence->size(); ++i) {
                visit(sequence->at(i));
            }
        } else if (auto loop = dynamic_cast<const structured_control_flow::StructuredLoop*>(&node)) {
            visit(loop->root());
        } else if (auto loop = dynamic_cast<const structured_control_flow::While*>(&node)) {
            visit(loop->root());
        } else if (auto branches = dynamic_cast<const structured_control_flow::IfElse*>(&node)) {
            for (size_t i = 0; i < branches->size(); ++i) {
                visit(branches->at(i).first);
            }
        }
    };
    visit(sdfg.root());
    if (found) {
        return found;
    }
    // Without a Malloc node, the size its storage type allocates.
    return argument_elements(sdfg, name);
}

std::optional<int64_t> argument_elements(const StructuredSDFG& sdfg, const std::string& name) {
    if (!sdfg.exists(name)) {
        return std::nullopt;
    }
    auto declared = declaration(sdfg, name);
    auto pointer = dynamic_cast<const types::Pointer*>(declared.get());
    auto element = pointer && pointer->has_pointee_type() ? dynamic_cast<const types::Scalar*>(&pointer->pointee_type())
                                                          : nullptr;
    auto bytes = pointer ? pointer->storage_type().allocation_size() : SymEngine::null;
    if (!element || bytes.is_null()) {
        return std::nullopt;
    }
    auto elements = sdfg::symbolic::expand(sdfg::symbolic::div(bytes, types::get_type_size(*element, false)));
    if (!SymEngine::is_a<SymEngine::Integer>(*elements)) {
        return std::nullopt;
    }
    return SymEngine::down_cast<const SymEngine::Integer&>(*elements).as_int();
}

std::optional<int64_t> container_elements(
    StructuredSDFG& sdfg, sdfg::analysis::AnalysisManager& analysis_manager, const std::string& container
) {
    auto declared = declaration(sdfg, container);
    auto& type = *declared;
    if (sdfg.is_transient(container)) {
        if (auto array = dynamic_cast<const types::Array*>(&type)) {
            auto elements = sdfg::symbolic::expand(array->num_elements());
            if (SymEngine::is_a<SymEngine::Integer>(*elements)) {
                return SymEngine::down_cast<const SymEngine::Integer&>(*elements).as_int();
            }
            return std::nullopt;
        }
        auto pointer = dynamic_cast<const types::Pointer*>(&type);
        auto element = pointer && pointer->has_pointee_type()
                           ? dynamic_cast<const types::Scalar*>(&pointer->pointee_type())
                           : nullptr;
        return element ? allocated_elements(sdfg, container, *element) : std::nullopt;
    }
    // The caller's array, as the frontend gives its size, then what the code generator sizes the buffer by.
    if (auto known = argument_elements(sdfg, container)) {
        return known;
    }
    auto matrices = matrix_arguments(sdfg);
    if (auto matrix = matrices.find(container); matrix != matrices.end()) {
        return matrix->second.elements;
    }
    auto& arguments = analysis_manager.get<sdfg::analysis::ArgumentsAnalysis>();
    if (arguments.argument_size_known(analysis_manager, sdfg.root(), false)) {
        auto& sizes = arguments.argument_sizes(analysis_manager, sdfg.root(), false);
        auto& element_sizes = arguments.argument_element_sizes(analysis_manager, sdfg.root(), false);
        if (sizes.contains(container) && element_sizes.contains(container)) {
            auto elements = sdfg::symbolic::expand(sdfg::symbolic::div(sizes.at(container), element_sizes.at(container)));
            if (SymEngine::is_a<SymEngine::Integer>(*elements)) {
                return SymEngine::down_cast<const SymEngine::Integer&>(*elements).as_int();
            }
        }
    }
    return std::nullopt;
}

} // namespace docc::target::axelera::analysis
