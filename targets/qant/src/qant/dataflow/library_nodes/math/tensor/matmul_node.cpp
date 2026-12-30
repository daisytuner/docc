#include "docc/qant/dataflow/library_nodes/math/tensor/matmul_node.h"
#include <string>

#include "daisy_rtl/primitive_types.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/blas/gemm_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/element.h"
#include "sdfg/structured_control_flow/control_flow_node.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/tensor.h"
#include "sdfg/types/type.h"
#include "sdfg/types/utils.h"

namespace sdfg {
namespace math {
namespace tensor {

QantMatMulNode::QantMatMulNode(
    size_t element_id,
    const DebugInfo& debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph& parent,
    const types::PrimitiveType quantization,
    const TensorLayout& layout_a,
    const TensorLayout& layout_b,
    const TensorLayout& layout_y
)
    : MatMulNode(
          element_id, debug_info, vertex, parent, layout_a, layout_b, ContractionTypes::uniform(quantization), &layout_y
      ) {
    code_ = LibraryNodeType_QantMatMul;
};

std::string QantMatMulNode::toStr() const {
    std::stringstream ss;
    ss << "QantMatMul(";
    ss << types::primitive_type_to_string(quantization()) << ", ";
    ss << "A: " << layout_a();
    ss << ", B: " << layout_b();
    ss << ", Y: " << layout_y();

    ss << ")";
    return ss.str();
}

/**
 * Warning: this is wrong, as it assumes linear iteration. If the strides were used to skip over some element, this
 * reduction will not be reflected in the current flop estimation. For this, fix the m, n, k accessors that only rely on
 * shape
 */
sdfg::symbolic::Expression QantMatMulNode::flop() const {
    auto res_elems = sdfg::symbolic::mul(this->m(), this->n());
    auto k = this->k();

    auto mm_mul_ops = sdfg::symbolic::mul(res_elems, k);
    auto mm_sum_ops = sdfg::symbolic::mul(res_elems, sdfg::symbolic::sub(k, sdfg::symbolic::one()));

    auto mul_ops = mm_mul_ops;
    auto add_ops = mm_sum_ops;
    auto per_mat = sdfg::symbolic::add(mul_ops, add_ops);
    auto& layout_a = this->layout_a();
    auto& layout_b = this->layout_b();
    int a_dims = layout_a.dims();
    int b_dims = layout_b.dims();
    if (a_dims > 2 || b_dims > 2) {
        std::vector<sdfg::symbolic::Expression> factors{per_mat};
        auto max_dims = std::max(a_dims, b_dims);
        for (int i = 2; i < max_dims; ++i) {
            sdfg::symbolic::Expression dim_a, dim_b;
            if (i < a_dims) {
                dim_a = layout_a.get_dim_innermost(i);
            }
            if (i < b_dims) {
                dim_b = layout_b.get_dim_innermost(i);
            }
            if (dim_a.is_null() & !dim_b.is_null()) {
                factors.push_back(dim_b);
            } else if (!dim_a.is_null() & dim_b.is_null()) {
                factors.push_back(dim_a);
            } else if (!dim_a.is_null() & !dim_b.is_null()) {
                if (!sdfg::symbolic::eq(dim_a, dim_b)) {
                    throw InvalidSDFGException(
                        "Batch dimension " + std::to_string(i) + " mismatch between A and B. A has " +
                        dim_a->__str__() + ", B has " + dim_b->__str__()
                    );
                } else {
                    factors.push_back(dim_a);
                }
            } else {
                return SymEngine::null;
            }
        }
        return SymEngine::mul(factors);
    } else {
        return per_mat;
    }
}

types::PrimitiveType QantMatMulNode::quantization() const { return output_type(); }

void QantMatMulNode::set_quantization(const types::PrimitiveType quant) { set_types(ContractionTypes::uniform(quant)); }

std::unique_ptr<data_flow::DataFlowNode> QantMatMulNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const {
    auto node = std::unique_ptr<QantMatMulNode>(new QantMatMulNode(
        element_id, this->debug_info(), vertex, parent, quantization(), layout_a(), layout_b(), layout_y()
    ));
    node->implementation_type() = this->implementation_type();
    return node;
}

nlohmann::json QantMatMulNodeSerializer::serialize(const data_flow::LibraryNode& library_node) {
    const QantMatMulNode& matmul_node = static_cast<const QantMatMulNode&>(library_node);
    nlohmann::json j;

    j["code"] = matmul_node.code().value();

    serializer::JSONSerializer serializer;

    matmul_node.layout_a().serialize_to_json(j["layout_a"]);
    matmul_node.layout_b().serialize_to_json(j["layout_b"]);
    matmul_node.layout_y().serialize_to_json(j["layout_y"]);

    j["result_quant"] = matmul_node.quantization();

    return j;
}

data_flow::LibraryNode& QantMatMulNodeSerializer::deserialize(
    const nlohmann::json& j, builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& parent
) {
    assert(j.contains("element_id"));
    assert(j.contains("code"));
    assert(j.contains("debug_info"));

    auto layout_a = TensorLayout::deserialize_from_json(j.at("layout_a"));
    auto layout_b = TensorLayout::deserialize_from_json(j.at("layout_b"));
    auto layout_y = j.contains("layout_y") ? TensorLayout::deserialize_from_json(j.at("layout_y"))
                                           : MatMulNode::get_linear_result_layout(layout_a, layout_b);

    auto result_quant = j.find("result_quant");
    types::PrimitiveType quantization = types::BFloat;
    if (result_quant != j.end()) {
        quantization = result_quant->get<types::PrimitiveType>();
    }

    sdfg::serializer::JSONSerializer serializer;
    DebugInfo debug_info = serializer.json_to_debug_info(j["debug_info"]);

    return builder.add_library_node<QantMatMulNode>(parent, debug_info, quantization, layout_a, layout_b, layout_y);
}

} // namespace tensor
} // namespace math
} // namespace sdfg
