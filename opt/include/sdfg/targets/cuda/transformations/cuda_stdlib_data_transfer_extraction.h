#pragma once

#include <nlohmann/json_fwd.hpp>
#include <string>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/memcpy.h"
#include "sdfg/data_flow/library_nodes/stdlib/memset.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/transformations/transformation.h"
#include "sdfg/types/pointer.h"

namespace sdfg {
namespace cuda {

class CUDAStdlibDataTransferExtraction : public transformations::Transformation {
private:
    data_flow::LibraryNode& lib_node_;

    /**
     * @brief Adds a transient device copy of @p host_container's declaration holding @p size bytes.
     * @return The name of the device container
     */
    std::string create_device_container(
        builder::StructuredSDFGBuilder& builder, const std::string& host_container, const symbolic::Expression& size
    );

    /**
     * @brief Adds a block before @p block that allocates @p device_container.
     * @param type Type of the offloading memlets (the stdlib node's memlet type)
     */
    void create_allocate(
        builder::StructuredSDFGBuilder& builder,
        structured_control_flow::Sequence& sequence,
        structured_control_flow::Block& block,
        const std::string& device_container,
        const symbolic::Expression& size,
        const types::IType& type
    );
    /**
     * @brief Adds a block after @p block that frees @p device_container.
     * @param type Type of the offloading memlets (the stdlib node's memlet type)
     */
    void create_deallocate(
        builder::StructuredSDFGBuilder& builder,
        structured_control_flow::Sequence& sequence,
        structured_control_flow::Block& block,
        const std::string& device_container,
        const types::IType& type
    );

    /**
     * @brief Adds a block after @p block that copies @p device_container back to @p host_container and frees it.
     * @param type Type of the offloading memlets (the stdlib node's memlet type)
     */
    void create_copy_from_device_with_deallocation(
        builder::StructuredSDFGBuilder& builder,
        structured_control_flow::Sequence& sequence,
        structured_control_flow::Block& block,
        const std::string& host_container,
        const std::string& device_container,
        const symbolic::Expression& size,
        const types::IType& type
    );

    /**
     * @brief Adds a block before @p block that allocates @p device_container and copies @p host_container into it.
     * @param type Type of the offloading memlets (the stdlib node's memlet type)
     */
    void create_copy_to_device_with_allocation(
        builder::StructuredSDFGBuilder& builder,
        structured_control_flow::Sequence& sequence,
        structured_control_flow::Block& block,
        const std::string& host_container,
        const std::string& device_container,
        const symbolic::Expression& size,
        const types::IType& type
    );

    /**
     * @brief Redirects the memset to a new device buffer that is allocated before and copied back and freed after
     * it; the offloading memlets take the memset's `_ptr` memlet type.
     */
    void apply_memset(
        builder::StructuredSDFGBuilder& builder,
        analysis::AnalysisManager& analysis_manager,
        data_flow::DataFlowGraph& dfg,
        structured_control_flow::Sequence& sequence,
        structured_control_flow::Block& block
    );

    /**
     * @brief Redirects the memcpy to device copies of its source (copied in) and destination (copied back); the
     * offloading memlets take the memcpy's `_src`/`_dst` memlet types.
     */
    void apply_memcpy(
        builder::StructuredSDFGBuilder& builder,
        analysis::AnalysisManager& analysis_manager,
        data_flow::DataFlowGraph& dfg,
        structured_control_flow::Sequence& sequence,
        structured_control_flow::Block& block
    );

public:
    CUDAStdlibDataTransferExtraction(data_flow::LibraryNode& lib_node);

    virtual std::string name() const override;

    virtual bool
    can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    virtual void apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    virtual void to_json(nlohmann::json& json) const override;
};

} // namespace cuda
} // namespace sdfg
