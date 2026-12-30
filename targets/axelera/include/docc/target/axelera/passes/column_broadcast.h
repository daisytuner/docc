#pragma once

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>
#include <sdfg/structured_sdfg.h>

namespace docc::target::axelera::passes {

using namespace sdfg;

/// Materializes aligned float column broadcasts, at the top level or in a sequential loop's body, by streaming rows and
/// transposing them, except broadcasts of values per row that follow from a reduction over rows, which the row program
/// reads in all lanes of each row.
class ColumnBroadcastPass : public sdfg::passes::Pass {
public:
    std::string name() override {
        return "AxeleraColumnBroadcast";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
