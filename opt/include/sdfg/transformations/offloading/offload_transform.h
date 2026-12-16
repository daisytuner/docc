#pragma once

#include <map>

#include "sdfg/analysis/arguments_analysis.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/transformations/transformation.h"
#include "sdfg/visitor/immutable_structured_sdfg_visitor.h"

namespace sdfg {
namespace transformations {

class OffloadTransform : public transformations::Transformation {
protected:
    structured_control_flow::StructuredLoop& loop_;
    bool allow_dynamic_sizes_ = false;
    bool skip_unneeded_d2h_ = true;

public:
    explicit OffloadTransform(structured_control_flow::StructuredLoop& loop, bool allow_dynamic_sizes = false);

    /**
     * @brief Whether the loop can be offloaded as one kernel.
     *
     * Among other criteria, the types of all arguments must be inferred and contiguous: a pointer argument's element
     * (the one its transfer is sized with) and a value argument's declaration must not contain pointers.
     */
    bool can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    /**
     * @brief Offloads the loop: allocates device buffers for its pointer arguments, copies them in before and out
     * after the loop and renames the loop's accesses to the device buffers.
     *
     * The offloading memlets of a pointer argument point to the element its transfer is sized with (see
     * can_be_applied).
     */
    void apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;


protected:
    virtual types::StorageType local_device_storage_type() = 0;

    virtual types::StorageType global_device_storage_type(symbolic::Expression arg_size) = 0;

    virtual ScheduleType transformed_schedule_type() = 0;

    virtual std::string copy_prefix() = 0;

    /**
     * @brief Moves the containers in @p locals, which only the offloaded loop uses, from the host stack to
     * local_device_storage_type(). Locals already placed elsewhere (e.g. in shared memory) keep their storage.
     */
    template<class Container>
    void allocate_locals_on_device_stack(
        builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager, Container& locals
    ) {
        for (auto& local : locals) {
            if (builder.subject().storage_type(local).is_cpu_stack()) {
                builder.change_storage_type(local, local_device_storage_type());
            }
        }
    }

    virtual void setup_device(builder::StructuredSDFGBuilder& builder, Block& global_alloc_block) = 0;

    virtual void teardown_device(builder::StructuredSDFGBuilder& builder, Block& global_alloc_block) = 0;

    void handle_device_setup_and_teardown(
        builder::StructuredSDFGBuilder& builder,
        const std::map<std::string, analysis::RegionArgument>& arguments,
        const std::unordered_map<std::string, symbolic::Expression>& argument_sizes,
        std::string prefix
    );

    void update_loop_containers(const std::map<std::string, analysis::RegionArgument>& arguments, std::string prefix);

    virtual void add_device_buffer(
        builder::StructuredSDFGBuilder& builder,
        std::string host_arg_name,
        std::string device_arg_name,
        symbolic::Expression arg_size
    ) = 0;

    /**
     * @brief Adds a node to @p alloc_block that allocates @p device_arg_name on the device.
     * @param device_type Type of the device buffer's memlets (a pointer to the transferred element)
     */
    virtual void allocate_device_arg(
        builder::StructuredSDFGBuilder& builder,
        Block& alloc_block,
        std::string host_arg_name,
        std::string device_arg_name,
        const types::IType& device_type,
        symbolic::Expression arg_size,
        symbolic::Expression page_size
    ) = 0;

    /**
     * @brief Adds a node to @p dealloc_block that frees @p device_arg_name.
     * @param device_type Type of the device buffer's memlets (a pointer to the transferred element)
     */
    virtual void deallocate_device_arg(
        builder::StructuredSDFGBuilder& builder,
        Block& dealloc_block,
        std::string device_arg_name,
        const types::IType& device_type,
        symbolic::Expression arg_size,
        symbolic::Expression page_size
    ) = 0;

    /**
     * @brief Adds a node to @p copy_block that copies @p size bytes from @p host_arg_name to @p device_arg_name.
     * @param host_type Type of the host buffer's memlet (a pointer to the transferred element)
     * @param device_type Type of the device buffer's memlet (a pointer to the transferred element)
     */
    virtual void copy_to_device(
        builder::StructuredSDFGBuilder& builder,
        std::string host_arg_name,
        std::string device_arg_name,
        const types::IType& host_type,
        const types::IType& device_type,
        symbolic::Expression size,
        symbolic::Expression page_size,
        Block& copy_block
    ) = 0;

    /**
     * @brief Like copy_to_device, but the node also allocates @p device_arg_name.
     * @param host_type Type of the host buffer's memlet (a pointer to the transferred element)
     * @param device_type Type of the device buffer's memlets (a pointer to the transferred element)
     */
    virtual void copy_to_device_with_allocation(
        builder::StructuredSDFGBuilder& builder,
        std::string host_arg_name,
        std::string device_arg_name,
        const types::IType& host_type,
        const types::IType& device_type,
        symbolic::Expression size,
        symbolic::Expression page_size,
        Block& copy_block
    ) = 0;

    /**
     * @brief Adds a node to @p copy_out_block that copies @p size bytes from @p device_arg_name to @p host_arg_name.
     * @param host_type Type of the host buffer's memlet (a pointer to the transferred element)
     * @param device_type Type of the device buffer's memlet (a pointer to the transferred element)
     */
    virtual void copy_from_device(
        builder::StructuredSDFGBuilder& builder,
        Block& copy_out_block,
        std::string host_arg_name,
        std::string device_arg_name,
        const types::IType& host_type,
        const types::IType& device_type,
        symbolic::Expression size,
        symbolic::Expression page_size
    ) = 0;

    /**
     * @brief Like copy_from_device, but the node also frees @p device_arg_name.
     * @param host_type Type of the host buffer's memlet (a pointer to the transferred element)
     * @param device_type Type of the device buffer's memlets (a pointer to the transferred element)
     */
    virtual void copy_from_device_with_free(
        builder::StructuredSDFGBuilder& builder,
        Block& copy_out_block,
        std::string host_arg_name,
        std::string device_arg_name,
        const types::IType& host_type,
        const types::IType& device_type,
        symbolic::Expression size,
        symbolic::Expression page_size
    ) = 0;
};

class SideEffectFinder : public visitor::ImmutableStructuredSDFGVisitor {
private:
    structured_control_flow::StructuredLoop& loop_;

public:
    SideEffectFinder(
        StructuredSDFG& sdfg, analysis::AnalysisManager& analysis_manager, structured_control_flow::StructuredLoop& loop
    );

    bool visit() override;

    bool accept(structured_control_flow::Block& node) override;
};


} // namespace transformations
} // namespace sdfg
