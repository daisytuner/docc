#pragma once

#include "sdfg/codegen/dispatchers/node_dispatcher_registry.h"
#include "sdfg/codegen/language_extension.h"
#include "sdfg/data_flow/data_flow_graph.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/function.h"
#include "sdfg/plugins/plugins.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/targets/offloading/external_offloading_node.h"

namespace sdfg {
namespace offloading {

inline void register_external_data_transfers_plugin(plugins::Context& context) {
    context.get_library_node_dispatcher_registry().register_library_node_dispatcher(
        LibraryNodeType_External_Offloading,
        data_flow::ImplementationType_NONE,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<ExternalDataOffloadingNodeDispatcher>(
                language_extension, function, analysis_manager, data_flow_graph, node
            );
        }
    );

    context.get_library_node_serializer_registry()
        .register_library_node_serializer(LibraryNodeType_External_Offloading.value(), []() {
            return std::make_unique<ExternalDataOffloadingNodeSerializer>();
        });
}

/// @deprecated Use the variant with explicit context.
inline void register_external_data_transfers_plugin() {
    auto context = plugins::Context::global_context();
    register_external_data_transfers_plugin(context);
}

} // namespace offloading
} // namespace sdfg
