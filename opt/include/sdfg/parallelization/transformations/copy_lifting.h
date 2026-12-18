#pragma once

#include "sdfg/data_flow/library_nodes/math/tensor/copy_node.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/transformations/transformation.h"

namespace sdfg {
namespace transformations {

/**
 * @brief Replaces a nest of maps that only copies (see parallelization::CopyPattern) by one copy node.
 *
 * The math::tensor::TensorCopyNode copies with the pattern's layouts: X its source, Y its target, both passed as
 * pointers to their first element. Every target can expand it into loops again; one that moves blocks of memory itself,
 * such as with a DMA, runs it as one copy, at offsets that may depend on values only known at run time.
 */
class CopyLifting : public Transformation {
    structured_control_flow::Map& map_;
    math::tensor::TensorCopyNode* copy_ = nullptr;

public:
    explicit CopyLifting(structured_control_flow::Map& map);

    std::string name() const override;

    bool can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void to_json(nlohmann::json& j) const override;

    static CopyLifting from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);

    /// The copy node that replaced the nest; null before apply().
    math::tensor::TensorCopyNode* copy() const;
};

} // namespace transformations
} // namespace sdfg
