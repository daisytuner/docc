#pragma once

#include <sdfg/plugins/plugins.h>
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/tiles/library_nodes/pipeline_node.h"
#include "sdfg/tiles/library_nodes/tile_copy_node.h"
#include "sdfg/tiles/transformations/local_storage.h"
#include "sdfg/tiles/transformations/overlapped_tiling.h"
#include "sdfg/tiles/transformations/software_pipelining.h"
#include "sdfg/tiles/transformations/tile_forwarding.h"
#include "sdfg/tiles/transformations/tile_fusion.h"
#include "sdfg/tiles/transformations/tile_streaming_copy.h"
#include "sdfg/tiles/transformations/tile_vectorizer.h"

namespace sdfg {
namespace tiles {

inline void register_tiles_plugin(plugins::Context& context) {
    auto& registry = context.transformation_registry();
    registry.add<transformations::LocalStorage>("LocalStorage");
    registry.add<transformations::SoftwarePipelining>("SoftwarePipelining");
    registry.add<transformations::TileForwarding>("TileForwarding");
    registry.add<transformations::SubtileForwarding>("SubtileForwarding");
    registry.add<transformations::TileFusion>("TileFusion");
    registry.add<transformations::OverlappedTiling>("OverlappedTiling");
    registry.add<transformations::TileVectorizer>("TileVectorizer");
    registry.add<transformations::TileStreamingCopy>("TileStreamingCopy");
    auto& libNodeSerRegistry = context.library_node_serializer_registry;

    // Pipeline primitives
    libNodeSerRegistry.register_library_node_serializer(LibraryNodeType_PipelineCommit.value(), []() {
        return std::make_unique<PipelineCommitNodeSerializer>();
    });
    libNodeSerRegistry.register_library_node_serializer(LibraryNodeType_PipelineWait.value(), []() {
        return std::make_unique<PipelineWaitNodeSerializer>();
    });
    libNodeSerRegistry.register_library_node_serializer(LibraryNodeType_PipelineSchedule.value(), []() {
        return std::make_unique<PipelineScheduleNodeSerializer>();
    });
    libNodeSerRegistry.register_library_node_serializer(LibraryNodeType_TileCopy.value(), []() {
        return std::make_unique<TileCopyNodeSerializer>();
    });

    auto& libNodeDispRegistry = context.library_node_dispatcher_registry;
    // A schedule only hints a backend instruction scheduler: targets without one ignore it.
    libNodeDispRegistry.register_library_node_dispatcher(
        LibraryNodeType_PipelineSchedule,
        data_flow::ImplementationType_NONE,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<
                PipelineScheduleNodeDispatcher>(language_extension, function, analysis_manager, data_flow_graph, node);
        }
    );

    // Reference (host / sequential) dispatcher for the whole-copy TileCopyNode. GPU
    // targets register their own impl-typed dispatcher for the cooperative/async atoms.
    libNodeDispRegistry.register_library_node_dispatcher(
        LibraryNodeType_TileCopy,
        data_flow::ImplementationType_NONE,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<TileCopyNodeDispatcher>(
                language_extension, function, analysis_manager, data_flow_graph, static_cast<const TileCopyNode&>(node)
            );
        }
    );
}

/**
 * @deprecated use the variant with explicit context
 */
inline void register_tiles_plugin() {
    auto ctx = sdfg::plugins::Context::global_context();
    register_tiles_plugin(ctx);
}

} // namespace tiles
} // namespace sdfg
