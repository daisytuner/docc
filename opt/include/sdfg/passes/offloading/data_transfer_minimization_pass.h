#pragma once

#include <string>
#include <utility>

#include "sdfg/analysis/analysis.h"
#include "sdfg/analysis/control_flow_analysis.h"
#include "sdfg/analysis/data_transfer_elimination_analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/code_node.h"
#include "sdfg/data_flow/data_flow_graph.h"
#include "sdfg/passes/pass.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/targets/offloading/data_offloading_node.h"
#include "sdfg/visitor/structured_sdfg_visitor.h"

namespace sdfg {
namespace passes {

class DataTransferMinimizationPass : public Pass {
public:
    DataTransferMinimizationPass();

    std::string name() override {
        return "DataTransferMinimization";
    };

    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    static bool available(analysis::AnalysisManager& AM) {
        return true;
    }

protected:
    /**
     * @brief Removes the H2D @p copy_in of data that @p copy_out just copied back from the device.
     *
     * If the two transfers use different device buffers S (copy_out) and T (copy_in), T is aliased to S by a
     * reference memlet typed after copy_out's device memlet, and the dominated device free is dropped. Bails out if
     * the frees of S and T cannot be ordered.
     *
     * @param remove_d2h Whether copy_out is removed as well
     * @return Whether the pair was eliminated
     */
    bool eliminate_transfer_pair(
        builder::StructuredSDFGBuilder& builder,
        analysis::OffloadHolder& copy_out,
        analysis::OffloadHolder& copy_in,
        const analysis::DataTransferEliminationAnalysis& transfer_analysis,
        analysis::ControlFlowAnalysis& cf_analysis,
        bool remove_d2h = false
    );
    bool eliminate_malloc_first_transfer(
        builder::StructuredSDFGBuilder& builder,
        analysis::OffloadHolder& malloc_holder,
        analysis::OffloadHolder& copy_in
    );
    bool eliminate_redundant_d2h(
        builder::StructuredSDFGBuilder& builder, analysis::OffloadHolder& h2d, analysis::OffloadHolder& d2h
    );
    /// Removes the copy of every copy-in whose device buffer the next kernel overwrites entirely before reading any of
    /// it, keeping the allocation: the copied data is never observed, whatever the host holds.
    bool eliminate_dead_copy_ins(builder::StructuredSDFGBuilder& builder);
};


} // namespace passes
} // namespace sdfg
