#pragma once

#include <string>

#include "sdfg/data_flow/library_node.h"
#include "sdfg/passes/pass.h"

namespace sdfg {
namespace gpu {

/**
 * @brief Offloads non-loop control flow directly nested in the SDFG root.
 *
 * Maximal runs of consecutive eligible root children (Block, IfElse, While, Sequence) are
 * wrapped into a single-iteration Map and offloaded via Traits::OffloadTransform. A child is
 * eligible if its subtree contains no Return, no scheduled loop, no data offloading node and
 * no GPU-implemented library node. If a run cannot be offloaded, it is restored and each of
 * its children is retried on its own.
 */
template<typename Traits>
class GPUControlFlowOffloadPass : public passes::Pass {
private:
    bool allow_dynamic_sizes_;

public:
    explicit GPUControlFlowOffloadPass(bool allow_dynamic_sizes = false);
    ~GPUControlFlowOffloadPass() override = default;

    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    std::string name() override {
        return Traits::name();
    }
};

} // namespace gpu
} // namespace sdfg
