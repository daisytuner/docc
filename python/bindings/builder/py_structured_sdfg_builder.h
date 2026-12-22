#pragma once

#include <optional>
#include <pybind11/pybind11.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_node.h>
#include <sdfg/data_flow/library_nodes/math/math.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/control_flow_node.h>
#include <sdfg/structured_control_flow/for.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/structured_control_flow/sequence.h>
#include <sdfg/structured_control_flow/while.h>
#include <sdfg/targets/offloading/data_offloading_node.h>
#include <stack>
#include <unordered_map>
#include <vector>

#include "py_structured_sdfg.h"
#include "types/py_types.h"

namespace py = pybind11;

struct Scope {
    sdfg::structured_control_flow::Sequence* sequence;
    sdfg::structured_control_flow::ControlFlowNode* node;
    int branch_index;
};

class PyStructuredSDFGBuilder {
private:
    sdfg::plugins::Context& docc_context_;
    sdfg::builder::StructuredSDFGBuilder builder_;
    std::vector<Scope> scope_stack;
    /// The type each container was declared with (see add_container).
    std::unordered_map<std::string, std::unique_ptr<sdfg::types::IType>> declared_types_;

    sdfg::structured_control_flow::Sequence& current_sequence();

    /**
     * @brief The type @p name was declared with, including the element of a pointer.
     *
     * The frontend's own record of what it declared (through add_container, or the declarations of the SDFG this
     * builder was created for); memlets whose type the caller omits are typed from it.
     * @throws std::runtime_error if @p name was not declared
     */
    const sdfg::types::IType& declared_type(const std::string& name) const;

public:
    PyStructuredSDFGBuilder(sdfg::plugins::Context& ctx, const std::string& name);
    PyStructuredSDFGBuilder(sdfg::plugins::Context& ctx, const std::string& name, const sdfg::types::IType& return_type);
    /// @brief A builder for @p sdfg; its containers are recorded with their TypeAnalysis::declaration.
    PyStructuredSDFGBuilder(PyStructuredSDFG& sdfg);

    sdfg::builder::StructuredSDFGBuilder& builder() {
        return builder_;
    }

    sdfg::plugins::Context& docc_context() const;

    PyStructuredSDFG move();

    void dump(const std::string& output_dir, const std::string& type, bool dump_json = true, bool dump_dot = true);

    /***** Metadata *****/

    void add_metadata(const std::string& key, const std::string& value);

    void remove_metadata(const std::string& key);

    bool has_metadata(const std::string& key) const;

    const std::string& get_metadata(const std::string& key) const;

    const std::unordered_map<std::string, std::string>& metadata() const;

    /***** Containers *****/

    /// @brief Declares @p name with @p type and records @p type for declared_type().
    void add_container(const std::string& name, const sdfg::types::IType& type, bool is_argument);

    void add_structure(const std::string& name, const std::vector<const sdfg::types::IType*>& member_types);

    bool exists(const std::string& name);

    void set_return_type(const sdfg::types::IType& type);

    std::string get_sizeof(const sdfg::types::IType& type);

    std::string find_new_name(const std::string& prefix = "tmp_");

    void add_assumption_lb(const std::string& symbol, const std::string& bound);

    void add_assumption_ub(const std::string& symbol, const std::string& bound);

    void add_assumption_const(const std::string& symbol, bool constant);

    /***** Control Flow *****/

    void add_return(const std::string& data, const sdfg::DebugInfo& debug_info = sdfg::DebugInfo());

    void add_constant_return(
        const std::string& value, const sdfg::types::IType& type, const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    sdfg::structured_control_flow::IfElse&
    begin_if(const std::string& condition, const sdfg::DebugInfo& debug_info = sdfg::DebugInfo());

    void begin_else(const sdfg::DebugInfo& debug_info = sdfg::DebugInfo());

    void end_if();

    sdfg::structured_control_flow::While& begin_while(const sdfg::DebugInfo& debug_info = sdfg::DebugInfo());

    void add_break(const sdfg::DebugInfo& debug_info = sdfg::DebugInfo());

    void add_continue(const sdfg::DebugInfo& debug_info = sdfg::DebugInfo());

    void end_while();

    sdfg::structured_control_flow::For& begin_for(
        const std::string& var,
        const std::string& start,
        const std::string& end,
        const std::string& step,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void end_for();

    sdfg::structured_control_flow::Map& begin_map(
        const std::string& var,
        const std::string& start,
        const std::string& end,
        const std::string& step,
        const sdfg::structured_control_flow::ScheduleType* schedule_type = nullptr,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void end_map();

    sdfg::structured_control_flow::Reduce& begin_reduce(
        const std::string& var,
        const std::string& start,
        const std::string& end,
        const std::string& step,
        const std::vector<std::pair<std::string, std::string>>& reductions,
        const sdfg::structured_control_flow::ScheduleType* schedule_type = nullptr,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void end_reduce();

    void add_assignments(
        const std::string& lhs, const std::string& rhs, const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_empty_assignments(const sdfg::DebugInfo& debug_info = sdfg::DebugInfo());

    void add_assignment(
        const std::string& target, const std::string& value, const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    /***** Dataflow *****/

    sdfg::structured_control_flow::Block& add_block(const sdfg::DebugInfo& debug_info = sdfg::DebugInfo());

    sdfg::data_flow::AccessNode& add_access(
        sdfg::structured_control_flow::Block& block,
        const std::string& name,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    sdfg::data_flow::ConstantNode& add_constant(
        sdfg::structured_control_flow::Block& block,
        const std::string& value,
        const sdfg::types::IType& type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    sdfg::data_flow::Tasklet& add_tasklet(
        sdfg::structured_control_flow::Block& block,
        sdfg::data_flow::TaskletCode code,
        const std::vector<std::string>& inputs,
        const std::vector<std::string>& outputs,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_memlet(
        sdfg::structured_control_flow::Block& block,
        sdfg::data_flow::DataFlowNode& src,
        const std::string& src_conn,
        sdfg::data_flow::DataFlowNode& dst,
        const std::string& dst_conn,
        const std::string& subset = "",
        const sdfg::types::IType* type = nullptr,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_reference_memlet(
        sdfg::structured_control_flow::Block& block,
        sdfg::data_flow::AccessNode& src,
        sdfg::data_flow::AccessNode& dst,
        const std::string& subset = "",
        const sdfg::types::IType* type = nullptr,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_dereference_memlet(
        sdfg::structured_control_flow::Block& block,
        sdfg::data_flow::AccessNode& src,
        sdfg::data_flow::AccessNode& dst,
        bool derefs_src = true,
        const sdfg::types::IType* type = nullptr,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    /***** Library Nodes *****/

    sdfg::data_flow::LibraryNode& add_cmath(
        sdfg::structured_control_flow::Block& block,
        sdfg::math::cmath::CMathFunction func,
        sdfg::types::PrimitiveType primitive_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    sdfg::data_flow::LibraryNode& add_malloc(
        sdfg::structured_control_flow::Block& block,
        const std::string& size,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_malloc_block(
        const std::string& container, const std::string& size, const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    sdfg::data_flow::LibraryNode& add_memset(
        sdfg::structured_control_flow::Block& block,
        const std::string& value,
        const std::string& num,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    sdfg::data_flow::LibraryNode& add_memcpy(
        sdfg::structured_control_flow::Block& block,
        const std::string& count,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_memcpy_block(
        const std::string& src_container,
        const std::string& dst_container,
        const std::string& count,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    sdfg::data_flow::LibraryNode&
    add_free(sdfg::structured_control_flow::Block& block, const sdfg::DebugInfo& debug_info = sdfg::DebugInfo());

    void add_free_block(const std::string& container, const sdfg::DebugInfo& debug_info = sdfg::DebugInfo());

    // Emits a block-local thread barrier (__syncthreads) into the current sequence.
    void add_barrier_local_block(const sdfg::DebugInfo& debug_info = sdfg::DebugInfo());

    // Creates an atomic-accumulate library node (inputs `_dst` pointer + `_src` value/tile).
    sdfg::data_flow::LibraryNode& add_atomic_accumulate(
        sdfg::structured_control_flow::Block& block,
        const std::string& data_type,
        const std::string& implementation_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    /**
     * @brief Add a CUDA data-offloading block (cudaMalloc/cudaMemcpy/cudaFree) to the current sequence
     * @param host_container Name of the host-side container
     * @param dev_container Name of the device-side container
     * @param direction Transfer direction (H2D, D2H, NONE)
     * @param lifecycle Buffer lifecycle (ALLOC, FREE, NO_CHANGE)
     * @param data_type The element/pointer type transferred
     * @param size Size expression in bytes
     * @param device_id Device id expression (default "0")
     * @param debug_info Optional debug info
     */
    void add_cuda_offloading_block(
        const std::string& host_container,
        const std::string& dev_container,
        sdfg::offloading::DataTransferDirection direction,
        sdfg::offloading::BufferLifecycle lifecycle,
        const sdfg::types::IType& data_type,
        const std::string& size,
        const std::string& device_id = "0",
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    /**
     * @brief Add a ROCm data-offloading block (hipMalloc/hipMemcpy/hipFree) to the current sequence
     * @param host_container Name of the host-side container
     * @param dev_container Name of the device-side container
     * @param direction Transfer direction (H2D, D2H, NONE)
     * @param lifecycle Buffer lifecycle (ALLOC, FREE, NO_CHANGE)
     * @param data_type The element/pointer type transferred
     * @param size Size expression in bytes
     * @param device_id Device id expression (default "0")
     * @param debug_info Optional debug info
     */
    void add_rocm_offloading_block(
        const std::string& host_container,
        const std::string& dev_container,
        sdfg::offloading::DataTransferDirection direction,
        sdfg::offloading::BufferLifecycle lifecycle,
        const sdfg::types::IType& data_type,
        const std::string& size,
        const std::string& device_id = "0",
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    /**
     * @brief Check if a size expression only depends on function arguments (hoistable to function entry)
     * @param size_expr Size expression string to check
     * @return true if all symbols in the expression are function arguments
     */
    bool is_hoistable_size(const std::string& size_expr);

    /**
     * @brief Insert a block at the very beginning of the root sequence
     * @param debug_info Optional debug info
     * @return Reference to the newly created block
     */
    sdfg::structured_control_flow::Block& insert_block_at_root_start(const sdfg::DebugInfo& debug_info = sdfg::DebugInfo());

    void add_gemm(
        const std::string& A,
        const std::string& B,
        const std::string& C,
        const std::string& alpha,
        const std::string& beta,
        const std::string& m,
        const std::string& n,
        const std::string& k,
        bool trans_a,
        bool trans_b,
        const std::vector<std::string>& a_subset,
        const std::vector<std::string>& b_subset,
        const std::vector<std::string>& c_subset,
        const std::string& lda = "",
        const std::string& ldb = "",
        const std::string& ldc = "",
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_dot(
        const std::string& X,
        const std::string& Y,
        const std::string& result,
        const std::string& n,
        const std::string& incx,
        const std::string& incy,
        const std::vector<std::string>& x_subset,
        const std::vector<std::string>& y_subset,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_elementwise_op(
        const std::string& op_type,
        const std::string& A,
        const sdfg::types::Tensor& A_type,
        const std::string& B,
        const sdfg::types::Tensor& B_type,
        const std::string& C,
        const sdfg::types::Tensor& C_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_elementwise_tasklet_op(
        sdfg::data_flow::TaskletCode tasklet_code,
        const std::vector<std::string>& inputs,
        const std::vector<const sdfg::types::Tensor*>& input_types,
        const std::string& output,
        const sdfg::types::Tensor& output_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_elementwise_cmath_op(
        sdfg::math::cmath::CMathFunction func,
        const std::string& A,
        const sdfg::types::Tensor& A_type,
        const std::string& B,
        const sdfg::types::Tensor& B_type,
        const std::string& C,
        const sdfg::types::Tensor& C_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_elementwise_unary_op(
        const std::string& op_type,
        const std::string& A,
        const sdfg::types::Tensor& A_type,
        const std::string& C,
        const sdfg::types::Tensor& C_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_elementwise_unary_cmath_op(
        sdfg::math::cmath::CMathFunction func,
        const std::string& A,
        const sdfg::types::Tensor& A_type,
        const std::string& C,
        const sdfg::types::Tensor& C_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_cast_op(
        const std::string& A,
        const sdfg::types::Tensor& A_type,
        const std::string& C,
        const sdfg::types::Tensor& C_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );


    void add_copy_op(
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_conditional_copy_op(
        const std::string& Mask,
        const sdfg::types::Tensor& Mask_type,
        const std::string& X1,
        const sdfg::types::Tensor& X1_type,
        const std::string& X2,
        const sdfg::types::Tensor& X2_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const sdfg::DebugInfo debug_info = sdfg::DebugInfo()
    );

    void add_concat_op(
        const std::vector<std::string>& tensors,
        const std::vector<const sdfg::types::Tensor*>& tensor_types,
        const std::string& result,
        const sdfg::types::Tensor& result_type,
        long long dim,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_const_padding_op(
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::string& Val,
        const sdfg::types::Scalar& Val_type,
        const std::vector<std::string>& pads,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_embedding_op(
        const std::string& W,
        const sdfg::types::Tensor& W_type,
        const std::string& I,
        const sdfg::types::Tensor& I_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_embedding_renorm_op(
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const std::string& Weight,
        const sdfg::types::Tensor& Weight_type,
        const std::string& Indices,
        const sdfg::types::Tensor& Indices_type,
        const std::string& MaxNorm,
        const sdfg::types::Scalar& MaxNorm_type,
        const std::string& NormType,
        const sdfg::types::Scalar& NormType_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_reduce_op(
        const std::string& op_type,
        const std::string& input,
        const sdfg::types::Tensor& input_type,
        const std::string& output,
        const sdfg::types::Tensor& output_type,
        const std::vector<int64_t>& axes,
        bool keepdims,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_index_op(
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::vector<std::string>& Indices,
        const std::vector<sdfg::types::Tensor*>& Index_types,
        const std::vector<long long>& index_positions,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_broadcast_op(
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const std::vector<std::string>& input_shape,
        const std::vector<std::string>& output_shape,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    sdfg::data_flow::LibraryNode& add_matmul_op(
        const std::string& A,
        const sdfg::types::Tensor& A_type,
        const std::string& B,
        const sdfg::types::Tensor& B_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    /// The Ozaki slices of the rows of X and the scales of its rows, as add_ozaki_matmul_op takes a B stored
    /// transposed; see sdfg::fp_math::OzakiSliceNode.
    sdfg::data_flow::LibraryNode& add_ozaki_slice_op(
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::string& scales,
        const sdfg::types::Tensor& scales_type,
        const std::vector<std::string>& slices,
        const sdfg::types::Tensor& slice_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    /// Y = A @ B with B given as its prepared Ozaki slices (row-major k x n Int8, or column-major if the slice type's
    /// strides say B is stored transposed) and the scales of its columns, possibly over a batch of leading dimensions;
    /// see sdfg::fp_math::OzakiMatMulNode.
    sdfg::data_flow::LibraryNode& add_ozaki_matmul_op(
        const std::string& A,
        const sdfg::types::Tensor& A_type,
        const std::string& scales,
        const sdfg::types::Tensor& scales_type,
        const std::vector<std::string>& slices,
        const sdfg::types::Tensor& slice_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    /// Add a whole-block cooperative TileCopyNode staging one tile between a global
    /// container and a local (e.g. shared/LDS) buffer. @p global_layout / @p
    /// buffer_layout are the source/destination geometries (plan.src / plan.dst);
    /// @p direction is "in" (global->buffer) or "out" (buffer->global). @p
    /// implementation selects the backend dispatcher ("ROCM"/"CUDA"/"" for the
    /// sequential reference). The `{_dst,_src}` memlets are bare pointers.
    sdfg::data_flow::LibraryNode& add_tile_copy_node(
        const std::string& buffer_name,
        const std::string& global_name,
        const sdfg::types::Tensor& global_layout,
        const sdfg::types::Tensor& buffer_layout,
        const sdfg::types::IType& pointer_type,
        const std::string& direction,
        const std::string& implementation,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_fill_op(
        const std::string& X,
        const sdfg::types::Scalar& X_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const sdfg::DebugInfo& = sdfg::DebugInfo()
    );

    void add_arange(
        const std::string& start,
        const sdfg::types::Scalar& start_type,
        const std::string& end,
        const sdfg::types::Scalar& end_type,
        const std::string& step,
        const sdfg::types::Scalar& step_type,
        const std::string& out,
        const sdfg::types::Tensor& out_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_einsum(
        const std::vector<std::string>& inputs,
        const std::string& output,
        const std::vector<std::tuple<std::string, std::string, std::string>>& dims,
        const std::vector<std::string>& out_indices,
        const std::vector<std::vector<std::string>>& in_indices,
        const std::vector<const sdfg::types::Tensor*>& input_types,
        const sdfg::types::Tensor& output_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_load_const_op(
        const std::string& output,
        const sdfg::types::IType& type,
        py::buffer buffer,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_relu(
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_gelu(
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        bool tanh_approx = false,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_elu(
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::string& Alpha,
        const sdfg::types::Scalar& Alpha_type,
        const std::string& Scale,
        const sdfg::types::Scalar& Scale_type,
        const std::string& InputScale,
        const sdfg::types::Scalar& InputScale_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_erf(
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_leaky_relu(
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::string& Alpha,
        const sdfg::types::Scalar& Alpha_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    // A bound is omitted when its type is null.
    void add_clamp(
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::string& Min,
        const std::optional<sdfg::types::Scalar>& Min_type,
        const std::string& Max,
        const std::optional<sdfg::types::Scalar>& Max_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_conv(
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::string& W,
        const sdfg::types::Tensor& W_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const std::vector<std::string>& shape,
        const std::vector<std::string>& kernel_shape,
        const std::vector<std::string>& strides,
        const std::vector<std::string>& pads,
        const std::vector<std::string>& dilations,
        const std::string& output_channels,
        const std::string& group,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );
    void add_conv_with_bias(
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::string& W,
        const sdfg::types::Tensor& W_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const std::string& B,
        const sdfg::types::Tensor& B_type,
        const std::vector<std::string>& shape,
        const std::vector<std::string>& kernel_shape,
        const std::vector<std::string>& strides,
        const std::vector<std::string>& pads,
        const std::vector<std::string>& dilations,
        const std::string& output_channels,
        const std::string& group,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_batchnorm_with_bias(
        const std::string& Batch,
        const sdfg::types::Tensor& Batch_type,
        const std::string& Var,
        const sdfg::types::Tensor& Var_type,
        const std::string& E,
        const sdfg::types::Tensor& E_type,
        const std::string& Gamma,
        const sdfg::types::Tensor& Gamma_type,
        const std::string& Beta,
        const sdfg::types::Tensor& Beta_type,
        const std::string& epsilon,
        const sdfg::types::Scalar& epsilon_type,
        const std::string& B_out,
        const sdfg::types::Tensor& B_out_type,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_layernorm(
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::string& Eps,
        const sdfg::types::Scalar& Eps_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const std::string& Mean,
        const sdfg::types::Tensor& Mean_type,
        const std::string& Rstd,
        const sdfg::types::Tensor& Rstd_type,
        const std::vector<std::string>& normalized_shape,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );
    void add_layernorm_affine(
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::string& Eps,
        const sdfg::types::Scalar& Eps_type,
        const std::string& Gamma,
        const sdfg::types::Tensor& Gamma_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const std::string& Mean,
        const sdfg::types::Tensor& Mean_type,
        const std::string& Rstd,
        const sdfg::types::Tensor& Rstd_type,
        const std::vector<std::string>& normalized_shape,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );
    void add_layernorm_affine_with_bias(
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::string& Eps,
        const sdfg::types::Scalar& Eps_type,
        const std::string& Gamma,
        const sdfg::types::Tensor& Gamma_type,
        const std::string& Beta,
        const sdfg::types::Tensor& Beta_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const std::string& Mean,
        const sdfg::types::Tensor& Mean_type,
        const std::string& Rstd,
        const sdfg::types::Tensor& Rstd_type,
        const std::vector<std::string>& normalized_shape,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_pooling(
        const std::string& mode_type,
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const std::vector<std::string>& shape,
        const std::vector<std::string>& kernel_shape,
        const std::vector<std::string>& strides,
        const std::vector<std::string>& pads,
        const std::vector<std::string>& dilations,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );

    void add_upsample_bilinear2d(
        const std::string& X,
        const sdfg::types::Tensor& X_type,
        const std::string& Y,
        const sdfg::types::Tensor& Y_type,
        const std::vector<std::string>& input_shape,
        const std::vector<std::string>& output_shape,
        bool align_corners,
        const std::vector<double>& scale_factors,
        const sdfg::DebugInfo& debug_info = sdfg::DebugInfo()
    );
};
