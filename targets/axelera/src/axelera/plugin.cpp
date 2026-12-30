#include "docc/target/axelera/plugin.h"
#include "docc/target/axelera/target.h"

#include <filesystem>
#include <fstream>
#include <stdexcept>

#include <sdfg/data_flow/library_nodes/math/blas/blas_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>
#include <sdfg/plugins/targets.h>
#include <sdfg/types/utils.h>
#include <sdfg/visitor/for_each.h>

#include "docc/target/axelera/codegen/datapath_dispatcher.h"
#include "docc/target/axelera/einsum/mvm_einsum.h"
#include "docc/target/axelera/library_nodes/imc_load_node.h"
#include "docc/target/axelera/library_nodes/lane_gather_node.h"
#include "docc/target/axelera/options.h"
#include "docc/target/axelera/transformations/axelera_transform.h"

namespace docc::target::axelera {

void register_plugin(sdfg::plugins::Context& context) {
    context.option_registry().register_option(ARCH.spec(
        "",
        "The generation of Axelera AI processors to compile for, such as metis; empty for DOCC_AXELERA_ARCH, else "
        "metis. "
        "Modules run on a card of that generation"
    ));
    context.option_registry().register_option(NUM_CORES.spec(
        0,
        "AI cores each Axelera datapath loop is split across in contiguous chunks, at most those of the generation; 0 "
        "for all of them"
    ));
    context.option_registry().register_option(MIN_CORE_PWORDS.spec(
        DEFAULT_MIN_CORE_PWORDS,
        "The fewest PWORDs per AI core an Axelera datapath over one row splits its lanes into, as the cores' "
        "synchronization outweighs smaller shares"
    ));
    context.map_dispatcher_registry.register_map_dispatcher(
        ScheduleType_Axelera::value(),
        [](sdfg::codegen::LanguageExtension& language_extension,
           sdfg::StructuredSDFG& sdfg,
           sdfg::analysis::AnalysisManager& analysis_manager,
           sdfg::structured_control_flow::Map& node,
           sdfg::codegen::InstrumentationPlan& instrumentation_plan,
           sdfg::codegen::ArgCapturePlan& arg_capture_plan) {
            return std::make_unique<codegen::MapDispatcher>(
                language_extension, sdfg, analysis_manager, node, instrumentation_plan, arg_capture_plan
            );
        }
    );
    context.reduce_dispatcher_registry.register_reduce_dispatcher(
        ScheduleType_Axelera::value(),
        [](sdfg::codegen::LanguageExtension& language_extension,
           sdfg::StructuredSDFG& sdfg,
           sdfg::analysis::AnalysisManager& analysis_manager,
           sdfg::structured_control_flow::Reduce& node,
           sdfg::codegen::InstrumentationPlan& instrumentation_plan,
           sdfg::codegen::ArgCapturePlan& arg_capture_plan) {
            return std::make_unique<codegen::ReduceDispatcher>(
                language_extension, sdfg, analysis_manager, node, instrumentation_plan, arg_capture_plan
            );
        }
    );
    context.get_tile_target_registry().register_target(ScheduleType_Axelera::value(), std::make_shared<TileTarget>());
    context.transformation_registry().add<transformations::AxeleraTransform>("AxeleraTransform");
    context.transformation_registry().add<einsum::MvmEinsumTransform>("AxeleraMvmEinsumTransform");
    auto& serializers = context.get_library_node_serializer_registry();
    serializers.register_library_node_serializer(library_nodes::LibraryNodeType_AxeleraImcLoad.value(), []() {
        return std::make_unique<library_nodes::ImcLoadNodeSerializer>();
    });
    serializers.register_library_node_serializer(library_nodes::LibraryNodeType_AxeleraLaneGather.value(), []() {
        return std::make_unique<library_nodes::LaneGatherNodeSerializer>();
    });
    context.add_target(&target());
}

} // namespace docc::target::axelera
