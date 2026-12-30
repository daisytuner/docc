#include "docc/qant/passes/reduce_quantization_pass.h"

#include "docc/qant/dataflow/library_nodes/math/tensor/conv_node.h"
#include "docc/qant/dataflow/library_nodes/math/tensor/elementwise_ops/relu_node.h"
#include "docc/qant/dataflow/library_nodes/math/tensor/matmul_node.h"
#include "docc/qant/dataflow/library_nodes/math/tensor/pooling_node.h"
#include "docc/qant/qant.h"
#include "sdfg/codegen/dispatchers/node_dispatcher_registry.h"
#include "sdfg/codegen/language_extensions/cpp_language_extension.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/cast_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/tensor.h"
#include "sdfg/types/utils.h"

namespace docc::qant {

using namespace sdfg;

namespace {

using math::tensor::QantConvNode;
using math::tensor::QantMatMulNode;
using math::tensor::QantPoolingNode;
using math::tensor::QantReLUNode;
using math::tensor::TensorLayout;

/// The casts are placed into separate blocks before / after the node's block. This is only safe if nothing else in
/// that block touches the operands.
bool is_alone_in_block(const data_flow::DataFlowGraph& dflow, const data_flow::LibraryNode& node) {
    if (dflow.out_degree(node) != 0) {
        return false;
    }
    for (auto& other : dflow.nodes()) {
        if (&other == &node) {
            continue;
        }
        auto* access = dynamic_cast<const data_flow::AccessNode*>(&other);
        if (!access || dynamic_cast<const data_flow::ConstantNode*>(access) || dflow.in_degree(other) != 0) {
            return false;
        }
        for (auto& edge : dflow.out_edges(other)) {
            if (&edge.dst() != &node) {
                return false;
            }
        }
    }
    return true;
}

TensorLayout dense_layout(const TensorLayout& layout) {
    return TensorLayout(layout.shape(), TensorLayout::linear_strides(layout.shape()), sdfg::symbolic::zero());
}

/// A node operand that is redirected to a BFloat temporary
struct OperandSpec {
    std::string conn;
    TensorLayout tmp_layout; ///< layout of the BFloat temporary, as seen by the node afterwards
};

/**
 * Rewrites a Float Q.ANT node into: cast inputs to BFloat temporaries -> node computes in BFloat into a BFloat
 * temporary -> cast the result back into the original container. All memlets keep honest types, so the node passes
 * the docc data type verifiers. The caller has to update the node's quantization (and layouts) on success.
 *
 * @param inputs all read operands of the node
 * @param result the written operand, cast back after the node
 */
bool reduce_to_bfloat(
    builder::StructuredSDFGBuilder& builder,
    data_flow::LibraryNode& node,
    const std::vector<OperandSpec>& inputs,
    const OperandSpec& result
) {
    auto& block = static_cast<structured_control_flow::Block&>(*node.get_parent().get_parent());
    auto* parent = dynamic_cast<structured_control_flow::Sequence*>(block.get_parent());
    auto& dflow = block.dataflow();
    if (!parent || !is_alone_in_block(dflow, node) || dflow.in_degree(node) != inputs.size() + 1) {
        return false;
    }

    struct Operand {
        const data_flow::Memlet* memlet;
        std::string conn;
        std::string container;
        TensorLayout src_layout; ///< layout of the original container
        TensorLayout tmp_layout; ///< layout of the BFloat temporary (and of the node operand)
        std::string tmp;
    };

    std::vector<Operand> operands;
    std::vector<OperandSpec> specs(inputs);
    specs.push_back(result);
    for (auto& spec : specs) {
        auto* memlet = dflow.in_edge_for_connector(node, spec.conn);
        if (!memlet || !memlet->subset().empty() || memlet->base_type().primitive_type() != types::Float) {
            return false;
        }
        auto* tensor = dynamic_cast<const types::Tensor*>(&memlet->base_type());
        if (!tensor || tensor->layout().dims() != spec.tmp_layout.dims()) {
            return false;
        }
        auto& src_layout = tensor->layout();
        for (size_t d = 0; d < src_layout.dims(); ++d) {
            if (!sdfg::symbolic::eq(src_layout.get_dim(d), spec.tmp_layout.get_dim(d))) {
                return false;
            }
        }
        operands.push_back(
            {memlet,
             spec.conn,
             static_cast<const data_flow::AccessNode&>(memlet->src()).data(),
             src_layout,
             spec.tmp_layout,
             ""}
        );
    }

    auto dbg = node.debug_info();
    types::Scalar bf16(types::BFloat);
    types::Scalar fp32(types::Float);
    types::Pointer bf16_ptr(bf16);

    // allocate temporaries
    for (auto& op : operands) {
        op.tmp = builder.find_new_name("__qant_bf16_" + op.container);
        builder.add_container(op.tmp, bf16_ptr);
        auto& alloc_block = builder.add_block_before(*parent, block, dbg);
        auto bytes = sdfg::symbolic::mul(op.tmp_layout.memory_span(), types::get_type_size(bf16, false));
        auto& malloc = builder.add_library_node<stdlib::MallocNode>(alloc_block, dbg, bytes);
        builder.add_computational_memlet(
            alloc_block, malloc, "_ret", builder.add_access(alloc_block, op.tmp, dbg), {}, bf16_ptr, dbg
        );
    }

    // cast inputs to BFloat
    for (size_t i = 0; i < inputs.size(); ++i) {
        auto& op = operands.at(i);
        auto& cast_block = builder.add_block_before(*parent, block, dbg);
        auto& cast =
            builder.add_library_node<math::tensor::CastNode>(cast_block, dbg, op.src_layout.shape(), types::BFloat);
        builder.add_computational_memlet(
            cast_block,
            builder.add_access(cast_block, op.container, dbg),
            cast,
            "X",
            {},
            types::Tensor(fp32, op.src_layout),
            dbg
        );
        builder.add_computational_memlet(
            cast_block,
            builder.add_access(cast_block, op.tmp, dbg),
            cast,
            "Y",
            {},
            types::Tensor(bf16, op.tmp_layout),
            dbg
        );
    }

    // rewire the node onto the temporaries
    std::unordered_set<const data_flow::DataFlowNode*> old_sources;
    for (auto& op : operands) {
        old_sources.insert(&op.memlet->src());
        builder.add_computational_memlet(
            block, builder.add_access(block, op.tmp, dbg), node, op.conn, {}, types::Tensor(bf16, op.tmp_layout), dbg
        );
        builder.remove_memlet(block, *op.memlet);
    }
    for (auto* source : old_sources) {
        builder.remove_node(block, *source);
    }

    // cast the result back, then free temporaries
    structured_control_flow::ControlFlowNode* last = &block;
    {
        auto& y = operands.back();
        auto& cast_block = builder.add_block_after(*parent, *last, dbg);
        last = &cast_block;
        auto& cast =
            builder.add_library_node<math::tensor::CastNode>(cast_block, dbg, y.src_layout.shape(), types::Float);
        builder.add_computational_memlet(
            cast_block, builder.add_access(cast_block, y.tmp, dbg), cast, "X", {}, types::Tensor(bf16, y.tmp_layout), dbg
        );
        builder.add_computational_memlet(
            cast_block,
            builder.add_access(cast_block, y.container, dbg),
            cast,
            "Y",
            {},
            types::Tensor(fp32, y.src_layout),
            dbg
        );
    }
    for (auto& op : operands) {
        auto& free_block = builder.add_block_after(*parent, *last, dbg);
        last = &free_block;
        auto& free = builder.add_library_node<stdlib::FreeNode>(free_block, dbg);
        builder.add_computational_memlet(
            free_block,
            builder.add_access(free_block, op.tmp, dbg),
            free,
            "_ptr",
            {},
            types::Pointer(types::Scalar(types::PrimitiveType::Void)),
            dbg
        );
    }

    return true;
}

bool reduce_node(builder::StructuredSDFGBuilder& builder, data_flow::LibraryNode& node) {
    auto& code = node.code();
    if (code == math::tensor::LibraryNodeType_QantMatMul) {
        auto& matmul = static_cast<QantMatMulNode&>(node);
        // the result temporary is dense, even if Y is a strided view
        auto layout_y = dense_layout(matmul.layout_y());
        if (!reduce_to_bfloat(
                builder,
                node,
                {{matmul.input(QantMatMulNode::A_INPUT_IDX), matmul.layout_a()},
                 {matmul.input(QantMatMulNode::B_INPUT_IDX), matmul.layout_b()}},
                {matmul.input(QantMatMulNode::Y_INPUT_IDX), layout_y}
            )) {
            return false;
        }
        matmul.layout_y() = layout_y;
        matmul.set_quantization(types::BFloat);
        return true;
    }
    // the remaining nodes only accept dense layouts (see QantRemappingPass), so the temporaries reuse them
    if (code == math::tensor::LibraryNodeType_QantConv) {
        auto& conv = static_cast<QantConvNode&>(node);
        if (!reduce_to_bfloat(builder, node, {{"X", conv.layout_x()}, {"W", conv.layout_w()}}, {"Y", conv.layout_y()})) {
            return false;
        }
        conv.set_fixed_quantization(types::BFloat);
        return true;
    }
    if (code == math::tensor::LibraryNodeType_QantPooling) {
        auto& pooling = static_cast<QantPoolingNode&>(node);
        if (!reduce_to_bfloat(builder, node, {{"X", pooling.layout_x()}}, {"Y", pooling.layout_y()})) {
            return false;
        }
        pooling.set_fixed_quantization(types::BFloat);
        return true;
    }
    if (code == math::tensor::LibraryNodeType_QantReLU) {
        auto& relu = static_cast<QantReLUNode&>(node);
        if (!reduce_to_bfloat(builder, node, {{"X", relu.layout_x()}}, {"Y", relu.layout_y()})) {
            return false;
        }
        relu.set_fixed_quantization(types::BFloat);
        return true;
    }
    return false;
}

} // namespace

ReduceQuantizationVisitor::ReduceQuantizationVisitor(
    sdfg::builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager
)
    : builder_(builder), analysis_manager_(analysis_manager) {}

bool ReduceQuantizationVisitor::visit(sdfg::structured_control_flow::Block& node) {
    auto& dflow = node.dataflow();
    for (auto* lib_node : dflow.library_nodes()) {
        if (filter(*lib_node)) {
            try_reduce(*lib_node);
        }
    }
    return true;
}

bool ReduceQuantizationVisitor::try_reduce(sdfg::data_flow::LibraryNode& node) {
    auto& code = node.code();
    bool is_float = false;
    if (code == math::tensor::LibraryNodeType_QantMatMul) {
        is_float = static_cast<QantMatMulNode&>(node).quantization() == types::Float;
    } else if (code == math::tensor::LibraryNodeType_QantConv) {
        is_float = static_cast<QantConvNode&>(node).quantization() == types::Float;
    } else if (code == math::tensor::LibraryNodeType_QantPooling) {
        is_float = static_cast<QantPoolingNode&>(node).quantization() == types::Float;
    } else if (code == math::tensor::LibraryNodeType_QantReLU) {
        is_float = static_cast<QantReLUNode&>(node).quantization() == types::Float;
    }
    if (is_float) {
        // rewritten after the traversal, as it inserts blocks into the parent sequence
        reduce_queue_.push_back(&node);
    }
    return is_float;
}

bool ReduceQuantizationVisitor::filter(sdfg::data_flow::LibraryNode& node) {
    return node.implementation_type() == docc::qant::ImplementationType_QANT;
}

ReduceQuantizationPass::ReduceQuantizationPass() : Pass() {}

std::string ReduceQuantizationPass::name() { return "ReduceQuantizationPass"; }

bool ReduceQuantizationPass::
    run_pass(sdfg::builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    ReduceQuantizationVisitor visitor(builder, analysis_manager);
    visitor.dispatch(builder.subject().root());

    bool applied = false;
    for (auto* node : visitor.reduce_queue_) {
        // if the rewrite is not possible, the node stays Float and the dispatcher converts internally
        applied |= reduce_node(builder, *node);
    }

    return applied;
}

void QuantConversion::emit_conversion(
    CodegenOutput& output,
    sdfg::codegen::LanguageExtension& language_extension,
    const std::string& input_var,
    const sdfg::types::IType& input_type,
    const std::string& output_var,
    const sdfg::types::IType& output_type,
    sdfg::symbolic::Expression it_start,
    sdfg::symbolic::Expression it_end
) {
    builder::StructuredSDFGBuilder builder("hidden", FunctionType_CPU);

    // output.main << "{" << std::endl;
    // output.main.changeIndent(+4);
    auto it_name = "it";
    types::Scalar it_type(types::PrimitiveType::UInt64);
    auto c_type = language_extension.declaration("", it_type);
    // output.main << c_type << " " << it_name << ";" << std::endl;

    output.main << "for (" << c_type << " " << it_name << " = " << language_extension.expression(it_start) << "; "
                << it_name << " < " << language_extension.expression(it_end) << "; ++" << it_name << ") {" << std::endl;
    output.main.changeIndent(+4);

    auto target_type = language_extension.primitive_type(output_type.primitive_type());

    output.main << output_var << "[" << it_name << "] = static_cast<" << target_type << ">(" << input_var << "["
                << it_name << "]);" << std::endl;

    // auto& root_scope = builder.subject().root();
    // builder.add_container(it_name, types::Scalar(input_type.primitive_type()), false);
    // builder.add_container(input_var, input_type, false);
    // builder.add_container(output_var, output_type, false);
    //
    // auto indvar_sym = sdfg::symbolic::symbol(it_name);
    // auto& it_scope = builder.add_map(builder.subject().root(), indvar_sym, sdfg::symbolic::Lt(indvar_sym, it_end),
    // it_start, sdfg::symbolic::add(indvar_sym, sdfg::symbolic::integer(1)),
    // structured_control_flow::ScheduleType_Sequential::create()); auto& it_block = builder.add_block(it_scope.root());
    // auto& src_node = builder.add_access(it_block, input_var);
    // auto& dst_node = builder.add_access(it_block, output_var);
    // auto& copy_op = builder.add_tasklet(it_block, data_flow::assign, "_ret", {"_in"});
    // builder.add_computational_memlet(it_block, src_node, copy_op, "_in", {indvar_sym}, input_type);
    // builder.add_computational_memlet(it_block, copy_op, "_ret", dst_node, {indvar_sym}, output_type);
    //
    //
    // analysis::AnalysisManager analysis_manager(builder.subject());
    // codegen::CPPLanguageExtension cpp_language_extension(builder.subject());
    // auto instrumentation_plan = codegen::InstrumentationPlan::none(builder.subject());
    // auto arg_capture_plan = codegen::ArgCapturePlan::none(builder.subject());
    // auto dispatcher = codegen::create_dispatcher(
    //     cpp_language_extension,
    //     builder.subject(),
    //     analysis_manager,
    //     root_scope,
    //     *instrumentation_plan,
    //     *arg_capture_plan
    // );
    // dispatcher->dispatch(output.main, output.globals, output.library_snippet_factory);


    output.main.changeIndent(-4);
    output.main << "}" << std::endl;
}

} // namespace docc::qant
