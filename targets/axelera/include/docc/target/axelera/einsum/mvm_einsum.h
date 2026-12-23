#pragma once

#include <cstdint>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/einsum/einsum_detection.h>
#include <sdfg/einsum/replacers/einsum2matmul.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <sdfg/transformations/transformation.h>
#include <string>
#include "docc/target/axelera/analysis/mvm.h"
#include "docc/target/axelera/machine.h"

namespace docc::target::axelera::einsum {

using namespace sdfg;

/**
 * Runs a matmul-shaped einsum of tiles an AI core keeps on its MVM, as docc's GpuMmaEinsumReplacer runs one on tensor
 * cores: `Y[i, j] += A[i, k] * B[k, j]` of Int8 operands summed in Int32, all dense row-major, which the MVM runs with
 * B whole in the core's IMC (see analysis::tile_problem). The core loads B from L1 into its IMC once and multiplies
 * each row of A with it, adding to the products, which it writes in float32 (see build_mvm).
 */
class MvmEinsumReplacer : public sdfg::einsum::Einsum2MatMul {
    const Arch& target_;

public:
    explicit MvmEinsumReplacer(const Arch& target) : target_(target) {
    }

    std::string name() const override {
        return "AxeleraMvmEinsum";
    }

    /// The MVM multiplies rows: a vector times a matrix is a matmul of one row.
    bool single_rows() const override {
        return true;
    }

    /// The MVM problem of @p cluster, if the MVM runs it.
    std::optional<analysis::MvmProblem> problem(const sdfg::einsum::EinsumCluster& cluster, MatMulAnalysis& analysis) const;

    bool can_be_applied(const sdfg::einsum::EinsumCluster& cluster) const override;

    sdfg::einsum::ReplaceOutcome
    replace(sdfg::einsum::EinsumReplacementContext& context, const sdfg::einsum::EinsumCluster& cluster) const override;
};

/**
 * Runs the matmul nest @p loop, a step of an AI core's program on tiles of its L1 (see
 * scheduling::SDFGScheduler::realize), on the MVM (see MvmEinsumReplacer), as docc's GpuMmaEinsumTransform runs nests
 * on tensor cores. The products the nest sums into become float32, as the MVM writes them.
 */
class MvmEinsumTransform : public sdfg::transformations::Transformation {
    structured_control_flow::StructuredLoop& loop_;

    bool run(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager, bool apply);

public:
    explicit MvmEinsumTransform(structured_control_flow::StructuredLoop& loop) : loop_(loop) {
    }

    std::string name() const override {
        return "AxeleraMvmEinsumTransform";
    }

    bool can_be_applied(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
    void apply(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
    void to_json(nlohmann::json& j) const override;
    static MvmEinsumTransform from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc);
};

} // namespace docc::target::axelera::einsum
