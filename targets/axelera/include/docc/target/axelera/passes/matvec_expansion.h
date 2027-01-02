#pragma once

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>
#include <string>

namespace docc::target::axelera::passes {

using namespace sdfg;

/**
 * Expands the float MatMul and GEMM nodes that multiply a matrix with a vector (M or N is 1) into docc's loops, which
 * datapaths run in float32: a reduction over each row of the matrix (`A @ x`) or a fold of its rows into each column
 * (`x @ A`), their accumulating loops as Reduce loops. The MVM reuses no weight in them, so it would only add the int8 slices of the contraction precision and a
 * transpose of the matrix, and the product is bound by reading the matrix either way.
 * @return whether any node was expanded
 */
class MatVecExpansionPass : public sdfg::passes::Pass {
public:
    std::string name() override {
        return "AxeleraMatVecExpansion";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
