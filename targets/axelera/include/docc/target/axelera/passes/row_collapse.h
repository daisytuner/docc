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
 * Reads whose element depends on scalars loaded from arrays (indirect accesses such as `table[idx[i], j]`, whose
 * subset is `256*_idx_0 + j`) read a staging buffer instead: docc's LocalStorage stages the tile they reach before the
 * outermost map around them, from the offset the loaded scalar gives, and the reads address it by the map's counters
 * alone; its tile copy becomes a TensorCopyNode, as the target's other copies between arrays in memory are. The copy is
 * the only data-dependent operation left (see codegen's indexed copies). Counters of sequential loops with run-time
 * trip counts select like loaded scalars.
 *
 * The copy reads what the reads would only if the selected part of the element depends on nothing but the selectors,
 * and the nest writes neither a selector nor the array, nor reaches them through views; a nest that is not staged
 * keeps its data-selected reads, which no datapath can realize (see legality::data_selected_access).
 */
/**
 * Coalesces the row levels of map nests: two perfectly nested maps over `A` and `B` iterations, whose counters every
 * access uses only as `B·s·a + s·b`, become one map over `A·B`, if `B` is not whole PWORDs but `A·B` is, such as the
 * tokens and heads of a norm per head, around its sum and in its epilogue. A reduction per row then has one row map,
 * whose results per row fill whole PWORDs, and the maps computing from them run along one contiguous row.
 */
class RowCollapsePass : public sdfg::passes::Pass {
public:
    std::string name() override {
        return "AxeleraRowCollapse";
    }
    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
