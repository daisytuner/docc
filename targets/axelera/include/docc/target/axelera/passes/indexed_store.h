#pragma once

#include <optional>
#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>
#include <sdfg/passes/pipeline.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <string>
#include <vector>

namespace docc::target::axelera::passes {

using namespace sdfg;

/**
 * Writes at elements that scalars loaded from arrays select, which only the RISC-V can address: a nest that only copies
 * a block, contiguous along its innermost loop, to an offset that loaded scalars give, such as the keys of the current
 * token into a static KV cache at its position, becomes one copy per row of the block, which the RISC-V stores at the
 * selected offset (see codegen's indexed stores); a nest not contiguous along it, such as a token's scale per head,
 * one copy per element. At most 64 rows, into a transient of known extent.
 */
class IndexedStorePass : public sdfg::passes::Pass {
public:
    std::string name() override {
        return "AxeleraIndexedStore";
    }
    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
