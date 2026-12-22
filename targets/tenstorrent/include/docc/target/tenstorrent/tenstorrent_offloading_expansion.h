#pragma once

#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/data_flow/library_nodes/math/blas/blas_node.h>
#include <sdfg/optimization_report/pass_report_consumer.h>
#include "docc/target/tenstorrent/storage.h"
#include "tenstorrent_transfer_arg.h"

namespace sdfg::tenstorrent {

inline std::string TENSTORRENT_DEVICE_VAR_PREFIX = "__daisy_tt_";

class TenstorrentOffloadingExpansion {
protected:
    builder::StructuredSDFGBuilder& builder_;
    analysis::AnalysisManager& analysis_mgr_;
    structured_control_flow::ControlFlowNode& scope_;
    std::string device_handle_ = "tt_device";
    bool force_synchronous_;
    PassReportConsumer* report_;

    structured_control_flow::Sequence* parent_scope_ = nullptr;
    structured_control_flow::Block* copy_in_block_ = nullptr;
    structured_control_flow::Block* alloc_block_ = nullptr;
    structured_control_flow::Block* copy_out_block_ = nullptr;

public:
    TenstorrentOffloadingExpansion(
        sdfg::builder::StructuredSDFGBuilder& builder,
        analysis::AnalysisManager& analysis_mgr,
        structured_control_flow::ControlFlowNode& scope,
        bool force_synchronous = false,
        sdfg::PassReportConsumer* report = nullptr
    )
        : builder_(builder), analysis_mgr_(analysis_mgr), scope_(scope), force_synchronous_(force_synchronous),
          report_(report) {
    }

    std::string name() const;

    void set_report(sdfg::PassReportConsumer* report);

    void expand_blas(sdfg::math::blas::BLASNode& node);

protected:
    virtual types::StorageType local_device_storage_type() {
        return types::StorageType(StorageType_Tenstorrent_Local.value());
    }

    virtual types::StorageType global_device_storage_type(symbolic::Expression arg_size, symbolic::Expression page_size) {
        types::StorageType st(StorageType_Tenstorrent_DRAM.value(), arg_size);
        st.arg1(page_size);
        return st;
    }

    virtual std::string copy_prefix() {
        return TENSTORRENT_DEVICE_VAR_PREFIX;
    }

    /**
     * @brief Adds a node to @p alloc_block that allocates @p device_arg_name on the device.
     * @param device_type Type of the device buffer's memlets
     */
    void allocate_device_arg(
        builder::StructuredSDFGBuilder& builder,
        const ControlFlowNode& org,
        Block& alloc_block,
        std::string host_arg_name,
        std::string device_arg_name,
        const types::IType& device_type,
        symbolic::Expression arg_size,
        symbolic::Expression page_size
    );

    /**
     * @brief Adds a node to @p dealloc_block that frees @p device_arg_name.
     * @param device_type Type of the device buffer's memlets
     */
    void deallocate_device_arg(
        builder::StructuredSDFGBuilder& builder,
        const ControlFlowNode& org,
        Block& dealloc_block,
        std::string device_arg_name,
        const types::IType& device_type,
        symbolic::Expression arg_size,
        symbolic::Expression page_size
    );

    /**
     * @brief Adds a node to @p copy_block that copies @p size bytes from @p host_arg_name to @p device_arg_name.
     * @param host_type Type of the host buffer's memlet
     * @param device_type Type of the device buffer's memlet
     */
    void copy_to_device(
        builder::StructuredSDFGBuilder& builder,
        const ControlFlowNode& org,
        const std::string host_arg_name,
        std::string device_arg_name,
        const types::IType& host_type,
        const types::IType& device_type,
        symbolic::Expression size,
        symbolic::Expression page_size,
        Block& copy_block
    );

    /**
     * @brief Like copy_to_device, but the node also allocates @p device_arg_name.
     * @param host_type Type of the host buffer's memlet
     * @param device_type Type of the device buffer's memlets
     */
    void copy_to_device_with_allocation(
        builder::StructuredSDFGBuilder& builder,
        const ControlFlowNode& org,
        const std::string host_arg_name,
        std::string device_arg_name,
        const types::IType& host_type,
        const types::IType& device_type,
        symbolic::Expression size,
        Block& block,
        symbolic::Expression page_size
    );

    /**
     * @brief Adds a node to @p copy_out_block that copies @p size bytes from @p device_arg_name to @p host_arg_name.
     * @param host_type Type of the host buffer's memlet
     * @param device_type Type of the device buffer's memlet
     */
    void copy_from_device(
        builder::StructuredSDFGBuilder& builder,
        const ControlFlowNode& org,
        Block& copy_out_block,
        const std::string host_arg_name,
        std::string device_arg_name,
        const types::IType& host_type,
        const types::IType& device_type,
        symbolic::Expression size,
        symbolic::Expression page_size
    );

    structured_control_flow::Sequence& require_parent_scope();

    structured_control_flow::Block& require_copy_in_block();

    structured_control_flow::Block& require_copy_out_block();

    structured_control_flow::Block& require_allocate_block();

    /**
     * @brief Stages each of @p transfer_args through a device buffer: allocates (and copies in) before the scope and
     * copies out (or frees) after it, and renames the scope's accesses to the device buffers.
     *
     * The host memlets point to TransferArg::type; the device buffers' memlets have their declared structure type.
     */
    void create_offloaded_memory_handling(std::vector<TransferArg>& transfer_args);
};

} // namespace sdfg::tenstorrent
