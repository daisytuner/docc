#pragma once

#include <utility>

#include "docc/target/tenstorrent/plugin.h"
#include "docc/target/tenstorrent/tenstorrent_offloading_expansion.h"
#include "docc/target/tenstorrent/tenstorrent_transfer_arg.h"
#include "sdfg/transformations/offloading/offload_transform.h"
#include "sdfg/transformations/transformation.h"

namespace sdfg {
namespace tenstorrent {

/// 4K pages often fits with TT. 32 vars in a vector. This is 32 vectors at 4 byte size. 64 vectors at 2 bytes
const int TENSTORRENT_DEFAULT_BLOCK_SIZE_BYTES = 4096;

class TransformPlan;

class TenstorrentTransform : public transformations::OffloadTransform, TenstorrentOffloadingExpansion {
public:
    explicit TenstorrentTransform(
        builder::StructuredSDFGBuilder& builder,
        analysis::AnalysisManager& analysisManager,
        structured_control_flow::StructuredLoop& loop,
        bool force_synchronous = false,
        bool allow_dynamic_sizes = false
    )
        : OffloadTransform(loop, allow_dynamic_sizes),
          TenstorrentOffloadingExpansion(builder, analysisManager, loop, force_synchronous, nullptr) {
    }

    std::string name() const override;

    bool can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    bool try_apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    /**
     * @brief Checks whether the loop can be offloaded to Tenstorrent and, if so, plans the transfers.
     *
     * Pointer arguments are typed by their element within the loop, which must be a 32-bit int or float; value
     * arguments by their declaration, which must be a scalar.
     *
     * @return The plan, or nullptr if the loop cannot be offloaded
     */
    std::unique_ptr<TransformPlan>
    try_create_transform_plan(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager);

    void apply_plan(
        builder::StructuredSDFGBuilder& builder,
        analysis::AnalysisManager& analysis_manager,
        std::unique_ptr<TransformPlan> plan
    );

    static TenstorrentTransform from_json(
        builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager, const nlohmann::json& j
    ) {
        size_t loop_id;
        if (j.contains("subgraph")) {
            const auto& node_desc = j.at("subgraph").at("0");
            loop_id = node_desc.at("element_id").get<size_t>();
        } else if (j.contains("loop_element_id")) {
            loop_id = j.at("loop_element_id").get<size_t>();
        } else {
            throw transformations::InvalidTransformationDescriptionException(
                "TenstorrentTransform descriptor missing 'subgraph' or 'loop_element_id'."
            );
        }

        auto element = builder.find_element_by_id(loop_id);
        if (!element) {
            throw transformations::
                InvalidTransformationDescriptionException("Element with ID " + std::to_string(loop_id) + " not found.");
        }
        auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(element);
        if (!loop) {
            throw transformations::InvalidTransformationDescriptionException(
                "Element with ID " + std::to_string(loop_id) + " is not a StructuredLoop."
            );
        }

        bool force_synchronous = false;
        bool allow_dynamic_sizes = false;
        if (j.contains("parameters")) {
            const auto& params = j.at("parameters");
            if (params.contains("force_synchronous")) {
                force_synchronous = params.at("force_synchronous").get<bool>();
            }
            if (params.contains("allow_dynamic_sizes")) {
                allow_dynamic_sizes = params.at("allow_dynamic_sizes").get<bool>();
            }
        }

        return TenstorrentTransform(builder, analysis_manager, *loop, force_synchronous, allow_dynamic_sizes);
    }

    void to_json(nlohmann::json& j) const override {
        j["transformation_type"] = this->name();

        j["subgraph"] = {{"0", {{"element_id", this->loop_.element_id()}, {"type", "map"}}}};
        j["parameters"] = {
            {"force_synchronous", this->force_synchronous_}, {"allow_dynamic_sizes", this->allow_dynamic_sizes_}
        };
    }

    void set_report(sdfg::PassReportConsumer* report) override;

protected:
    using transformations::Transformation::report_;

    types::StorageType local_device_storage_type() override {
        return TenstorrentOffloadingExpansion::local_device_storage_type();
    }

    types::StorageType global_device_storage_type(symbolic::Expression arg_size) override {
        throw std::runtime_error("Global memory always requires page size on Tenstorrent");
    }

    ScheduleType transformed_schedule_type() override {
        return ScheduleType_Tenstorrent_Kernel::create();
    }

    std::string copy_prefix() override {
        return TenstorrentOffloadingExpansion::copy_prefix();
    }

    void setup_device(builder::StructuredSDFGBuilder& builder, Block& global_alloc_block) override;
    void teardown_device(builder::StructuredSDFGBuilder& builder, Block& global_alloc_block) override;

    void add_device_buffer(
        builder::StructuredSDFGBuilder& builder,
        std::string host_arg_name,
        std::string device_arg_name,
        symbolic::Expression arg_size
    ) override;

    void allocate_device_arg(
        builder::StructuredSDFGBuilder& builder,
        Block& alloc_block,
        std::string host_arg_name,
        std::string device_arg_name,
        const types::IType& device_type,
        symbolic::Expression arg_size,
        symbolic::Expression page_size
    ) override {
        TenstorrentOffloadingExpansion::allocate_device_arg(
            builder, loop_, alloc_block, host_arg_name, device_arg_name, device_type, arg_size, page_size
        );
    }

    void deallocate_device_arg(
        builder::StructuredSDFGBuilder& builder,
        Block& dealloc_block,
        std::string device_arg_name,
        const types::IType& device_type,
        symbolic::Expression arg_size,
        symbolic::Expression page_size
    ) override {
        TenstorrentOffloadingExpansion::
            deallocate_device_arg(builder, loop_, dealloc_block, device_arg_name, device_type, arg_size, page_size);
    }

    void copy_to_device(
        builder::StructuredSDFGBuilder& builder,
        std::string host_arg_name,
        std::string device_arg_name,
        const types::IType& host_type,
        const types::IType& device_type,
        symbolic::Expression size,
        symbolic::Expression page_size,
        Block& copy_block
    ) override {
        TenstorrentOffloadingExpansion::copy_to_device(
            builder, loop_, host_arg_name, device_arg_name, host_type, device_type, size, page_size, copy_block
        );
    }

    void copy_to_device_with_allocation(
        builder::StructuredSDFGBuilder& builder,
        std::string host_arg_name,
        std::string device_arg_name,
        const types::IType& host_type,
        const types::IType& device_type,
        symbolic::Expression size,
        symbolic::Expression page_size,
        Block& copy_block
    ) override {
        TenstorrentOffloadingExpansion::copy_to_device_with_allocation(
            builder, loop_, host_arg_name, device_arg_name, host_type, device_type, size, copy_block, page_size
        );
    }

    void copy_from_device(
        builder::StructuredSDFGBuilder& builder,
        Block& copy_out_block,
        std::string host_arg_name,
        std::string device_arg_name,
        const types::IType& host_type,
        const types::IType& device_type,
        symbolic::Expression size,
        symbolic::Expression page_size
    ) override {
        TenstorrentOffloadingExpansion::copy_from_device(
            builder, loop_, copy_out_block, host_arg_name, device_arg_name, host_type, device_type, size, page_size
        );
    }

    void copy_from_device_with_free(
        builder::StructuredSDFGBuilder& builder,
        Block& copy_out_block,
        std::string host_arg_name,
        std::string device_arg_name,
        const types::IType& host_type,
        const types::IType& device_type,
        symbolic::Expression size,
        symbolic::Expression page_size
    ) override {
        TenstorrentOffloadingExpansion::copy_from_device(
            builder, loop_, copy_out_block, host_arg_name, device_arg_name, host_type, device_type, size, page_size
        );
    }
};


class TransformPlan {
    friend class TenstorrentTransform;

private:
    std::vector<TransferArg> transferred_arguments_;
    std::vector<std::tuple<std::string, const types::IType&>> scalar_args_;
    std::vector<std::string> locals_;

    uint32_t tile_entries_;
};

} // namespace tenstorrent
} // namespace sdfg
