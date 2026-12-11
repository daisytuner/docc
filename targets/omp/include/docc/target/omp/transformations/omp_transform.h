#pragma once

#include "docc/target/omp/schedule.h"
#include "sdfg/transformations/transformation.h"

namespace docc::target::omp {

/**
 * @brief OMPTransform transformation for Map nodes
 *
 * This transformation changes the schedule type of a Map from sequential
 * to parallel execution (CPU_Parallel). This enables the loop iterations
 * to be executed in parallel, potentially improving performance on
 * multi-core processors.
 *
 * @note Only applicable to Maps with sequential schedule type
 */
class OMPTransform : public sdfg::transformations::Transformation {
    sdfg::structured_control_flow::Map& map_;

public:
    /**
     * @brief Construct a OMPTransform transformation
     * @param map The map to be parallelized
     */
    OMPTransform(sdfg::structured_control_flow::Map& map);

    /**
     * @brief Get the name of this transformation
     * @return "OMPTransform"
     */
    virtual std::string name() const override;

    /**
     * @brief Check if this transformation can be applied
     * @param builder The SDFG builder
     * @param analysis_manager The analysis manager
     * @return true if the map is sequential
     */
    virtual bool can_be_applied(
        sdfg::builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager
    ) override;

    /**
     * @brief Apply the OMPTransform transformation
     * @param builder The SDFG builder
     * @param analysis_manager The analysis manager
     */
    virtual void
    apply(sdfg::builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;

    /**
     * @brief Serialize this transformation to JSON
     * @param j JSON object to populate
     */
    virtual void to_json(nlohmann::json& j) const override;

    /**
     * @brief Deserialize a OMPTransform transformation from JSON
     * @param builder The SDFG builder
     * @param j JSON description of the transformation
     * @return The deserialized transformation
     */
    static OMPTransform from_json(sdfg::builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);
};

} // namespace docc::target::omp
