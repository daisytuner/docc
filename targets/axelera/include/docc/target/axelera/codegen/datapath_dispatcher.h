#pragma once

#include <sdfg/codegen/dispatchers/node_dispatcher.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>

namespace docc::target::axelera::codegen {

using namespace sdfg;

class AxScriptLanguageExtension;

/// Emits the datapath of an AXELERA Row or Stream map @p map, as @ref MapDispatcher does, into @p out. Maps
/// around reductions need @p analysis_manager.
void emit_datapath(
    AxScriptLanguageExtension& lang,
    sdfg::codegen::PrettyPrinter& out,
    const StructuredSDFG& sdfg,
    structured_control_flow::StructuredLoop& map,
    sdfg::analysis::AnalysisManager* analysis_manager = nullptr
);

/**
 * Emits an AXELERA map as AxScript: a Core loop becomes one `A.AICore` region per core, a Stream loop an `A.grid`
 * loop around one `A.Datapath`, whose Lane loop is absorbed into the PWORD dtypes, and a Row loop around a Stream
 * loop an `A.grid` over rows and PWORDs. A Row loop around a reduction runs one datapath per row that reduces the
 * row's lanes; a Stream loop whose lanes each run a reduction runs one datapath per PWORD that folds rows into it.
 */
/// A one-PWORD datapath on core 0 computing the float @p scalar, as @p block does, from constants and the uniforms of
/// other scalars, into its own uniform.
void emit_scalar_datapath(
    AxScriptLanguageExtension& lang,
    sdfg::codegen::PrettyPrinter& out,
    const StructuredSDFG& sdfg,
    structured_control_flow::Block& block,
    const std::string& scalar
);

class MapDispatcher : public sdfg::codegen::NodeDispatcher {
private:
    structured_control_flow::Map& map_;

public:
    MapDispatcher(
        sdfg::codegen::LanguageExtension& language_extension,
        StructuredSDFG& sdfg,
        sdfg::analysis::AnalysisManager& analysis_manager,
        structured_control_flow::Map& node,
        sdfg::codegen::InstrumentationPlan& instrumentation_plan,
        sdfg::codegen::ArgCapturePlan& arg_capture_plan
    );

    void dispatch_node(
        sdfg::codegen::PrettyPrinter& main_stream,
        sdfg::codegen::PrettyPrinter& globals_stream,
        sdfg::codegen::CodeSnippetFactory& library_snippet_factory
    ) override;
};

/**
 * Emits an AXELERA reduction as AxScript: one datapath accumulates the PWORDs in a DPU register and reduces its
 * lanes; on several cores each core stores its partial PWORD to L2 and the last core combines them after a barrier.
 * The surrounding accumulator initialization and result store are part of the datapath.
 */
class ReduceDispatcher : public sdfg::codegen::NodeDispatcher {
private:
    structured_control_flow::Reduce& reduce_;

public:
    ReduceDispatcher(
        sdfg::codegen::LanguageExtension& language_extension,
        StructuredSDFG& sdfg,
        sdfg::analysis::AnalysisManager& analysis_manager,
        structured_control_flow::Reduce& node,
        sdfg::codegen::InstrumentationPlan& instrumentation_plan,
        sdfg::codegen::ArgCapturePlan& arg_capture_plan
    );

    void dispatch_node(
        sdfg::codegen::PrettyPrinter& main_stream,
        sdfg::codegen::PrettyPrinter& globals_stream,
        sdfg::codegen::CodeSnippetFactory& library_snippet_factory
    ) override;
};

} // namespace docc::target::axelera::codegen
