#pragma once

#include <sdfg/analysis/analysis.h>
#include <sdfg/codegen/dispatchers/node_dispatcher.h>
#include <sdfg/codegen/instrumentation/instrumentation_info.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/symbolic/symbolic.h>

namespace docc::target::omp {

class OMPMapDispatcher : public sdfg::codegen::NodeDispatcher {
private:
    sdfg::structured_control_flow::Map& node_;

public:
    OMPMapDispatcher(
        sdfg::codegen::LanguageExtension& language_extension,
        sdfg::StructuredSDFG& sdfg,
        sdfg::analysis::AnalysisManager& analysis_manager,
        sdfg::structured_control_flow::Map& node,
        sdfg::codegen::InstrumentationPlan& instrumentation_plan,
        sdfg::codegen::ArgCapturePlan& arg_capture_plan
    );

    void dispatch_node(
        sdfg::codegen::PrettyPrinter& main_stream,
        sdfg::codegen::PrettyPrinter& globals_stream,
        sdfg::codegen::CodeSnippetFactory& library_snippet_factory
    ) override;

    sdfg::codegen::InstrumentationInfo instrumentation_info() const override;
};

} // namespace docc::target::omp
