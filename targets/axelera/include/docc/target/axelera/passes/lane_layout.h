#pragma once

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>

namespace docc::target::axelera::passes {

using namespace sdfg;

/**
 * Lays out the data of nests whose lanes do not fill whole PWORDs so that another loop runs along the lanes.
 *
 * A nest's innermost loops run along the lanes. When they cover less than a PWORD or start inside one, such as the
 * halves of each head that rotary embeddings swap, the nest cannot stream whole PWORDs. A loop over a multiple of
 * the lanes that every access of the nest varies with, such as the tokens, can run along the lanes instead: each
 * container it accesses is stored transposed so that this loop steps through consecutive elements, and the loop
 * moves innermost. Consecutive such nests are laid out together, so that the values they hand each other stay
 * transposed, and so are the nests before them that only compute values for them, such as a product that loop
 * distribution gave a nest of its own; the others get transposed copies before and after them, which run as
 * transposes.
 *
 * Runs on the normal form (scheduling::NormalFormPass), whose loops no longer branch on their positions. The containers
 * are transposed with ArrayPermute and the lane loop moved inwards with LoopDistribute and LoopInterchange, before
 * the planning, so that the plan counts the transposes' traffic.
 *
 * Nests without such a loop, such as rotary embeddings of a single token, whose rows are the heads, become lane
 * gathers if all they do is copy and negate elements, or compute alike on complementary lanes in nests of the same
 * ranges, and every row of what they hand on takes the same lanes of the same row of one source: a
 * library_nodes::LaneGatherNode, which the MVM runs exactly, from the source next to its negation in each row if any
 * lanes are negated, which datapaths write over whole PWORDs.
 *
 * @return Whether any nests were laid out or gathered.
 */
class LaneLayoutPass : public sdfg::passes::Pass {
public:
    std::string name() override {
        return "AxeleraLaneLayout";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
