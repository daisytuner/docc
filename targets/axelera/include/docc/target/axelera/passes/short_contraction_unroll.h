#pragma once

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>
#include <string>

namespace docc::target::axelera::passes {

using namespace sdfg;

/**
 * Computes the float MatMul nodes at the top level that contract fewer elements than a PWORD (K < 64) on the vector
 * unit instead of the MVM, whose matrices need whole PWORDs of K: per row of each matrix of A, the AI core's RISC-V
 * loads its K elements, and a datapath over the N columns sums their products with B's rows, `y = a0 * b0 + ... +
 * a(K-1) * b(K-1)`. A mixture-of-experts layer combines its top k experts' outputs this way (`einsum("tai,ta->ti")`,
 * K = k). A MatMul qualifies if A or B is computed by the program; the host pads arguments to whole PWORDs of K
 * instead (see GemmPackingPass). The loops over matrices and rows are sequential, as many as
 * analysis::unrolls unrolls at most, so that every address is fixed.
 * @return whether any MatMul was rewritten
 */
class ShortContractionUnrollPass : public sdfg::passes::Pass {
public:
    std::string name() override {
        return "AxeleraShortContractionUnroll";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
