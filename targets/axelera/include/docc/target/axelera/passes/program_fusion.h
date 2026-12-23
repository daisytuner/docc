#pragma once

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>

namespace docc::target::axelera::passes {

using namespace sdfg;

/**
 * Merges consecutive AI-core programs that hand on intermediates the plan placed in L1 (see
 * analysis::planned_intermediates) into
 * one, moving independent steps between them ahead, at the top level and in the bodies of sequential loops. Programs
 * copying in tiles an earlier one leaves in L1, such as MVMs of the same weights, merge as well, each with the program
 * it shares the most bytes of tiles with, unless a datapath of one streams a buffer in DDR or L2 the other accesses. In
 * a merged program, loops of the same iterations fuse, a copy into L1 takes the tile an earlier step copied in or out,
 * and a copy out that nothing reads any more goes, with the intermediate's DDR buffer.
 *
 * Programs on several cores merge only if no core accesses elements of DDR or L2 another core writes, since the
 * barrier between the programs goes.
 */
class ProgramFusionPass : public sdfg::passes::Pass {
    bool fuse_rows_;

public:
    /// @param fuse_rows whether a merged program's passes over the same rows fuse before the next merge (see
    /// RowFusionPass)
    explicit ProgramFusionPass(bool fuse_rows = true) : fuse_rows_(fuse_rows) {
    }

    std::string name() override {
        return "AxeleraProgramFusion";
    }
    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
