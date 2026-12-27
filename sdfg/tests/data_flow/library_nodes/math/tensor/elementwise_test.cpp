#include "gtest/gtest.h"
#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/gelu_node.h"
#include "sdfg_debug_dump.h"

#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/abs_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/add_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/cast_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/div_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/erf_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/exp_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/logical_not_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/mul_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/pow_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/relu_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/rsqrt_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/sigmoid_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/sqrt_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/sub_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/tanh_node.h"
#include "sdfg/passes/dataflow/tensor_to_pointer_conversion.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"

using namespace sdfg;

// scalar_inputs: names of additional scalar connectors (e.g. alpha), each fed by a scalar container of the same name
template<typename NodeType, typename... Args>
void TestUnary(
    std::vector<size_t> shape_dims,
    types::PrimitiveType expected_indvar_type,
    const std::vector<std::string>& scalar_inputs,
    Args&&... args
) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Double);
    types::Pointer desc_ptr(desc);

    builder.add_container("a", desc_ptr);
    builder.add_container("b", desc_ptr);
    for (auto& scalar_name : scalar_inputs) {
        builder.add_container(scalar_name, desc);
    }

    auto& block = builder.add_block(sdfg.root());

    auto a_name = "a";
    auto& a_node = builder.add_access(block, a_name);
    auto b_name = "b";
    auto& b_node = builder.add_access(block, b_name);

    std::vector<symbolic::Expression> shape;
    for (auto d : shape_dims) {
        shape.push_back(symbolic::integer(d));
    }
    types::Tensor tensor_type(types::PrimitiveType::Double, shape);

    auto& node =
        static_cast<NodeType&>(builder
                                   .add_library_node<NodeType>(block, DebugInfo(), shape, std::forward<Args>(args)...));

    builder.add_computational_memlet(block, a_node, node, "X", {}, tensor_type, block.debug_info());
    builder.add_computational_memlet(block, b_node, node, "Y", {}, tensor_type, block.debug_info());
    for (auto& scalar_name : scalar_inputs) {
        auto& scalar_node = builder.add_access(block, scalar_name);
        builder.add_computational_memlet(block, scalar_node, node, scalar_name, {}, desc, block.debug_info());
    }

    dump_sdfg(builder.subject(), "0.init");

    sdfg.validate();
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::expand_single_math_node(builder, analysis_manager, block, node);
    EXPECT_TRUE(outcome.expanded);
    EXPECT_TRUE(outcome.block_removed);

    dump_sdfg(builder.subject(), "1.expanded");

    auto& new_sequence = dyn_cast<structured_control_flow::Sequence&>(sdfg.root().at(0));

    // Navigate to the innermost map
    structured_control_flow::Sequence* current_scope = &new_sequence;
    for (size_t i = 0; i < shape_dims.size(); ++i) {
        auto map_loop = dyn_cast<structured_control_flow::Map*>(&current_scope->at(0));
        ASSERT_NE(map_loop, nullptr);
        EXPECT_EQ(sdfg.scalar_type(map_loop->indvar()->get_name()).primitive_type(), expected_indvar_type)
            << "Expect indvar to have type fitting dimension";
        current_scope = &map_loop->root();
    }

    auto code_block = dyn_cast<structured_control_flow::Block*>(&current_scope->at(0));
    ASSERT_NE(code_block, nullptr);

    // Check that the block is not empty (contains either tasklets or library nodes)
    bool has_content = !code_block->dataflow().tasklets().empty() || !code_block->dataflow().library_nodes().empty();
    EXPECT_TRUE(has_content) << "Inner block is empty for " << typeid(NodeType).name();

    // Check that all original inputs are read and the output is written with the right subsets
    std::unordered_set<std::string> read_containers;
    bool writes_output = false;
    for (auto& edge : code_block->dataflow().edges()) {
        if (auto* src_access = dynamic_cast<const data_flow::AccessNode*>(&edge.src())) {
            read_containers.insert(src_access->data());
            if (src_access->data() == a_name) {
                EXPECT_EQ(edge.subset().size(), shape_dims.size())
                    << "Input subset size is not " << shape_dims.size() << " for " << typeid(NodeType).name();
            }
            for (auto& scalar_name : scalar_inputs) {
                if (src_access->data() == scalar_name) {
                    EXPECT_TRUE(edge.subset().empty())
                        << "Scalar input " << scalar_name << " is indexed for " << typeid(NodeType).name();
                }
            }
        }
        if (auto* dst_access = dynamic_cast<const data_flow::AccessNode*>(&edge.dst())) {
            if (dst_access->data() == b_name) {
                writes_output = true;
                EXPECT_EQ(edge.subset().size(), shape_dims.size())
                    << "Output subset size is not " << shape_dims.size() << " for " << typeid(NodeType).name();
            }
        }
    }
    EXPECT_TRUE(read_containers.contains(a_name)) << "Input is not read for " << typeid(NodeType).name();
    EXPECT_TRUE(writes_output) << "Output is not written for " << typeid(NodeType).name();
    for (auto& scalar_name : scalar_inputs) {
        EXPECT_TRUE(read_containers.contains(scalar_name))
            << "Scalar input " << scalar_name << " is not read for " << typeid(NodeType).name();
    }

    // Check subsets of the first node's edges
    data_flow::DataFlowNode* inner_node = nullptr;
    if (!code_block->dataflow().library_nodes().empty()) {
        inner_node = *code_block->dataflow().library_nodes().begin();
    } else if (!code_block->dataflow().tasklets().empty()) {
        inner_node = *code_block->dataflow().tasklets().begin();
    }
    ASSERT_NE(inner_node, nullptr);

    auto& dataflow = inner_node->get_parent();

    // Check input edges
    for (auto& edge : dataflow.in_edges(*inner_node)) {
        if (dynamic_cast<data_flow::ConstantNode*>(&edge.src()) != nullptr) {
            continue; // Skip constant nodes
        }
        if (auto* src_access = dynamic_cast<data_flow::AccessNode*>(&edge.src())) {
            if (src_access->data() == a_name) {
                if (edge.subset().size() != shape_dims.size()) {
                    EXPECT_EQ(edge.subset().size(), shape_dims.size())
                        << "Input subset size is not " << shape_dims.size() << " for " << typeid(NodeType).name();
                }
            }
        }
    }

    // Check output edges
    for (auto& edge : dataflow.out_edges(*inner_node)) {
        if (auto* dst_access = dynamic_cast<data_flow::AccessNode*>(&edge.dst())) {
            if (dst_access->data() == b_name) {
                if (edge.subset().size() != shape_dims.size()) {
                    EXPECT_EQ(edge.subset().size(), shape_dims.size())
                        << "Output subset size is not " << shape_dims.size() << " for " << typeid(NodeType).name();
                }
            }
        }
    }
}

template<typename NodeType>
void TestBinary(std::vector<size_t> shape_dims, types::PrimitiveType expected_indvar_type) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Double);
    types::Pointer desc_ptr(desc);

    builder.add_container("a", desc_ptr);
    builder.add_container("b", desc_ptr);
    builder.add_container("c", desc_ptr);

    auto& block = builder.add_block(sdfg.root());

    auto& a_node = builder.add_access(block, "a");
    auto& b_node = builder.add_access(block, "b");
    auto& c_node = builder.add_access(block, "c");

    std::vector<symbolic::Expression> shape;
    for (auto d : shape_dims) {
        shape.push_back(symbolic::integer(d));
    }
    types::Tensor tensor_type(types::PrimitiveType::Double, shape);

    auto& node = static_cast<NodeType&>(builder.add_library_node<NodeType>(block, DebugInfo(), shape));

    builder.add_computational_memlet(block, a_node, node, "A", {}, tensor_type, block.debug_info());
    builder.add_computational_memlet(block, b_node, node, "B", {}, tensor_type, block.debug_info());
    builder.add_computational_memlet(block, c_node, node, "C", {}, tensor_type, block.debug_info());

    sdfg.validate();
    analysis::AnalysisManager analysis_manager(sdfg);
    auto outcome = passes::expansion::expand_single_math_node(builder, analysis_manager, block, node);
    EXPECT_TRUE(outcome.expanded);
    EXPECT_TRUE(outcome.block_removed);

    auto& new_sequence = dyn_cast<structured_control_flow::Sequence&>(sdfg.root().at(0));

    // Navigate to the innermost map
    structured_control_flow::Sequence* current_scope = &new_sequence;
    for (size_t i = 0; i < shape_dims.size(); ++i) {
        auto map_loop = dyn_cast<structured_control_flow::Map*>(&current_scope->at(0));
        ASSERT_NE(map_loop, nullptr);
        EXPECT_EQ(sdfg.scalar_type(map_loop->indvar()->get_name()).primitive_type(), expected_indvar_type)
            << "Expect indvar to have type fitting dimension";
        current_scope = &map_loop->root();
    }

    auto code_block = dyn_cast<structured_control_flow::Block*>(&current_scope->at(0));
    ASSERT_NE(code_block, nullptr);

    bool has_content = !code_block->dataflow().tasklets().empty() || !code_block->dataflow().library_nodes().empty();
    EXPECT_TRUE(has_content) << "Inner block is empty for " << typeid(NodeType).name();

    data_flow::DataFlowNode* inner_node = nullptr;
    if (!code_block->dataflow().library_nodes().empty()) {
        inner_node = *code_block->dataflow().library_nodes().begin();
    } else if (!code_block->dataflow().tasklets().empty()) {
        inner_node = *code_block->dataflow().tasklets().begin();
    }
    ASSERT_NE(inner_node, nullptr);

    auto& dataflow = inner_node->get_parent();

    for (auto& edge : dataflow.in_edges(*inner_node)) {
        if (dynamic_cast<data_flow::ConstantNode*>(&edge.src()) != nullptr) {
            continue; // Skip constant nodes
        }
        if (edge.subset().size() != shape_dims.size()) {
            EXPECT_EQ(edge.subset().size(), shape_dims.size())
                << "Input subset size is not " << shape_dims.size() << " for " << typeid(NodeType).name();
        }
    }

    for (auto& edge : dataflow.out_edges(*inner_node)) {
        if (edge.subset().size() != shape_dims.size()) {
            EXPECT_EQ(edge.subset().size(), shape_dims.size())
                << "Output subset size is not " << shape_dims.size() << " for " << typeid(NodeType).name();
        }
    }
}

#define REGISTER_UNARY_TEST(NodeType, Dim)                                        \
    TEST(ElementWiseTest, NodeType##_##Dim##D) {                                  \
        std::vector<size_t> dims;                                                 \
        for (int i = 0; i < Dim; ++i)                                             \
            dims.push_back(32);                                                   \
        TestUnary<math::tensor::NodeType>(dims, types::PrimitiveType::Int32, {}); \
    }

#define REGISTER_UNARY_TEST_OPT(NodeType, Dim, Opt)                                    \
    TEST(ElementWiseTest, NodeType##_##Dim##D) {                                       \
        std::vector<size_t> dims;                                                      \
        for (int i = 0; i < Dim; ++i)                                                  \
            dims.push_back(32);                                                        \
        TestUnary<math::tensor::NodeType>(dims, types::PrimitiveType::Int32, {}, Opt); \
    }

#define REGISTER_UNARY_SCALAR_PARAMS_TEST(NodeType, Suffix, Dim, ...)                        \
    TEST(ElementWiseTest, NodeType##_##Suffix##_##Dim##D) {                                  \
        std::vector<size_t> dims;                                                            \
        for (int i = 0; i < Dim; ++i)                                                        \
            dims.push_back(32);                                                              \
        TestUnary<math::tensor::NodeType>(dims, types::PrimitiveType::Int32, {__VA_ARGS__}); \
    }

#define REGISTER_BINARY_TEST(NodeType, Dim)                                    \
    TEST(ElementWiseTest, NodeType##_##Dim##D) {                               \
        std::vector<size_t> dims;                                              \
        for (int i = 0; i < Dim; ++i)                                          \
            dims.push_back(32);                                                \
        TestBinary<math::tensor::NodeType>(dims, types::PrimitiveType::Int32); \
    }

// Unary Tests
REGISTER_UNARY_TEST(AbsNode, 1)
REGISTER_UNARY_TEST(AbsNode, 2)
REGISTER_UNARY_TEST(AbsNode, 3)
REGISTER_UNARY_TEST(AbsNode, 4)

REGISTER_UNARY_TEST(SqrtNode, 1)
REGISTER_UNARY_TEST(SqrtNode, 2)
REGISTER_UNARY_TEST(SqrtNode, 3)
REGISTER_UNARY_TEST(SqrtNode, 4)

REGISTER_UNARY_TEST(RsqrtNode, 1)
REGISTER_UNARY_TEST(RsqrtNode, 2)
REGISTER_UNARY_TEST(RsqrtNode, 3)
REGISTER_UNARY_TEST(RsqrtNode, 4)

REGISTER_UNARY_TEST(TanhNode, 1)
REGISTER_UNARY_TEST(TanhNode, 2)
REGISTER_UNARY_TEST(TanhNode, 3)
REGISTER_UNARY_TEST(TanhNode, 4)

REGISTER_UNARY_TEST(ErfNode, 1)
REGISTER_UNARY_TEST(ErfNode, 2)
REGISTER_UNARY_TEST(ErfNode, 3)
REGISTER_UNARY_TEST(ErfNode, 4)

REGISTER_UNARY_TEST(ExpNode, 1)
REGISTER_UNARY_TEST(ExpNode, 2)
REGISTER_UNARY_TEST(ExpNode, 3)
REGISTER_UNARY_TEST(ExpNode, 4)

REGISTER_UNARY_TEST(ReLUNode, 1)
REGISTER_UNARY_TEST(ReLUNode, 2)
REGISTER_UNARY_TEST(ReLUNode, 3)
REGISTER_UNARY_TEST(ReLUNode, 4)

REGISTER_UNARY_TEST(GELUNode, 1)
REGISTER_UNARY_TEST(GELUNode, 2)
REGISTER_UNARY_TEST(GELUNode, 3)
REGISTER_UNARY_TEST(GELUNode, 4)

REGISTER_UNARY_TEST(SigmoidNode, 1)
REGISTER_UNARY_TEST(SigmoidNode, 2)
REGISTER_UNARY_TEST(SigmoidNode, 3)
REGISTER_UNARY_TEST(SigmoidNode, 4)

// Binary Tests
REGISTER_BINARY_TEST(AddNode, 1)
REGISTER_BINARY_TEST(AddNode, 2)
REGISTER_BINARY_TEST(AddNode, 3)
REGISTER_BINARY_TEST(AddNode, 4)

REGISTER_BINARY_TEST(SubNode, 1)
REGISTER_BINARY_TEST(SubNode, 2)
REGISTER_BINARY_TEST(SubNode, 3)
REGISTER_BINARY_TEST(SubNode, 4)

REGISTER_BINARY_TEST(MulNode, 1)
REGISTER_BINARY_TEST(MulNode, 2)
REGISTER_BINARY_TEST(MulNode, 3)
REGISTER_BINARY_TEST(MulNode, 4)

REGISTER_BINARY_TEST(DivNode, 1)
REGISTER_BINARY_TEST(DivNode, 2)
REGISTER_BINARY_TEST(DivNode, 3)
REGISTER_BINARY_TEST(DivNode, 4)

REGISTER_BINARY_TEST(PowNode, 1)
REGISTER_BINARY_TEST(PowNode, 2)
REGISTER_BINARY_TEST(PowNode, 3)
REGISTER_BINARY_TEST(PowNode, 4)

// Cast tests - specialized template for CastNode
template<types::PrimitiveType SourceType, types::PrimitiveType TargetType>
void TestCast(std::vector<size_t> shape_dims) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar source_desc(SourceType);
    types::Scalar target_desc(TargetType);
    types::Pointer source_ptr(source_desc);
    types::Pointer target_ptr(target_desc);

    builder.add_container("a", source_ptr);
    builder.add_container("b", target_ptr);

    auto& block = builder.add_block(sdfg.root());

    auto& a_node = builder.add_access(block, "a");
    auto& b_node = builder.add_access(block, "b");

    std::vector<symbolic::Expression> shape;
    for (auto d : shape_dims) {
        shape.push_back(symbolic::integer(d));
    }
    types::Tensor tensor_type_source(SourceType, shape);
    types::Tensor tensor_type_target(TargetType, shape);

    auto& node = static_cast<math::tensor::CastNode&>(builder.add_library_node<
                                                      math::tensor::CastNode>(block, DebugInfo(), shape, TargetType));

    builder.add_computational_memlet(block, a_node, node, "X", {}, tensor_type_source, block.debug_info());
    builder.add_computational_memlet(block, b_node, node, "Y", {}, tensor_type_target, block.debug_info());

    sdfg.validate();
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::expand_single_math_node(builder, analysis_manager, block, node);
    EXPECT_TRUE(outcome.expanded);
    EXPECT_TRUE(outcome.block_removed);

    auto& new_sequence = dyn_cast<structured_control_flow::Sequence&>(sdfg.root().at(0));

    // Navigate to the innermost map
    structured_control_flow::Sequence* current_scope = &new_sequence;
    for (size_t i = 0; i < shape_dims.size(); ++i) {
        auto map_loop = dyn_cast<structured_control_flow::Map*>(&current_scope->at(0));
        ASSERT_NE(map_loop, nullptr);
        current_scope = &map_loop->root();
    }

    auto code_block = dyn_cast<structured_control_flow::Block*>(&current_scope->at(0));
    ASSERT_NE(code_block, nullptr);

    // Check that the block is not empty (contains either tasklets or library nodes)
    bool has_content = !code_block->dataflow().tasklets().empty() || !code_block->dataflow().library_nodes().empty();
    EXPECT_TRUE(has_content) << "Inner block is empty for CastNode";

    // Check subsets of the first node's edges
    data_flow::DataFlowNode* inner_node = nullptr;
    if (!code_block->dataflow().library_nodes().empty()) {
        inner_node = *code_block->dataflow().library_nodes().begin();
    } else if (!code_block->dataflow().tasklets().empty()) {
        inner_node = *code_block->dataflow().tasklets().begin();
    }
    ASSERT_NE(inner_node, nullptr);

    auto& dataflow = inner_node->get_parent();

    // Check input edges
    for (auto& edge : dataflow.in_edges(*inner_node)) {
        if (edge.subset().size() != shape_dims.size()) {
            EXPECT_EQ(edge.subset().size(), shape_dims.size())
                << "Input subset size is not " << shape_dims.size() << " for CastNode";
        }
        // Check that input type is the source type
        EXPECT_EQ(edge.result_type(sdfg)->primitive_type(), SourceType);
    }

    // Check output edges
    for (auto& edge : dataflow.out_edges(*inner_node)) {
        if (edge.subset().size() != shape_dims.size()) {
            EXPECT_EQ(edge.subset().size(), shape_dims.size())
                << "Output subset size is not " << shape_dims.size() << " for CastNode";
        }
        // Check that output type is the target type
        EXPECT_EQ(edge.result_type(sdfg)->primitive_type(), TargetType);
    }
}

#define REGISTER_CAST_TEST(SourceType, TargetType, Dim)                                     \
    TEST(ElementWiseTest, CastNode_##SourceType##_to_##TargetType##_##Dim##D) {             \
        std::vector<size_t> dims;                                                           \
        for (int i = 0; i < Dim; ++i)                                                       \
            dims.push_back(32);                                                             \
        TestCast<types::PrimitiveType::SourceType, types::PrimitiveType::TargetType>(dims); \
    }

// Register cast tests for various type conversions
REGISTER_CAST_TEST(Int32, Float, 1)
REGISTER_CAST_TEST(Int32, Float, 2)
REGISTER_CAST_TEST(Int32, Float, 3)
REGISTER_CAST_TEST(Int32, Float, 4)

REGISTER_CAST_TEST(Float, Int32, 1)
REGISTER_CAST_TEST(Float, Int32, 2)
REGISTER_CAST_TEST(Float, Int32, 3)
REGISTER_CAST_TEST(Float, Int32, 4)

REGISTER_CAST_TEST(Float, Double, 1)
REGISTER_CAST_TEST(Float, Double, 2)
REGISTER_CAST_TEST(Float, Double, 3)
REGISTER_CAST_TEST(Float, Double, 4)

REGISTER_CAST_TEST(Double, Float, 1)
REGISTER_CAST_TEST(Double, Float, 2)
REGISTER_CAST_TEST(Double, Float, 3)
REGISTER_CAST_TEST(Double, Float, 4)

REGISTER_CAST_TEST(Int32, Int64, 1)
REGISTER_CAST_TEST(Int32, Int64, 2)
REGISTER_CAST_TEST(Int32, Int64, 3)
REGISTER_CAST_TEST(Int32, Int64, 4)

REGISTER_CAST_TEST(Int64, Int32, 1)
REGISTER_CAST_TEST(Int64, Int32, 2)
REGISTER_CAST_TEST(Int64, Int32, 3)
REGISTER_CAST_TEST(Int64, Int32, 4)

// LogicalNot tests - input of arbitrary type, Bool output
template<types::PrimitiveType SourceType>
void TestLogicalNot(std::vector<size_t> shape_dims) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar source_desc(SourceType);
    types::Scalar bool_desc(types::PrimitiveType::Bool);
    types::Pointer source_ptr(source_desc);
    types::Pointer bool_ptr(bool_desc);

    builder.add_container("a", source_ptr);
    builder.add_container("b", bool_ptr);

    auto& block = builder.add_block(sdfg.root());

    auto& a_node = builder.add_access(block, "a");
    auto& b_node = builder.add_access(block, "b");

    std::vector<symbolic::Expression> shape;
    for (auto d : shape_dims) {
        shape.push_back(symbolic::integer(d));
    }
    types::Tensor tensor_type_source(SourceType, shape);
    types::Tensor tensor_type_bool(types::PrimitiveType::Bool, shape);

    auto& node = static_cast<math::tensor::LogicalNotNode&>(builder.add_library_node<
                                                            math::tensor::LogicalNotNode>(block, DebugInfo(), shape));

    builder.add_computational_memlet(block, a_node, node, "X", {}, tensor_type_source, block.debug_info());
    builder.add_computational_memlet(block, b_node, node, "Y", {}, tensor_type_bool, block.debug_info());

    sdfg.validate();
    analysis::AnalysisManager analysis_manager(builder.subject());
    auto outcome = passes::expansion::expand_single_math_node(builder, analysis_manager, block, node);
    EXPECT_TRUE(outcome.expanded);
    EXPECT_TRUE(outcome.block_removed);

    auto& new_sequence = dyn_cast<structured_control_flow::Sequence&>(sdfg.root().at(0));

    // Navigate to the innermost map
    structured_control_flow::Sequence* current_scope = &new_sequence;
    for (size_t i = 0; i < shape_dims.size(); ++i) {
        auto map_loop = dyn_cast<structured_control_flow::Map*>(&current_scope->at(0));
        ASSERT_NE(map_loop, nullptr);
        current_scope = &map_loop->root();
    }

    auto code_block = dyn_cast<structured_control_flow::Block*>(&current_scope->at(0));
    ASSERT_NE(code_block, nullptr);

    // Check that the block is not empty (contains either tasklets or library nodes)
    bool has_content = !code_block->dataflow().tasklets().empty() || !code_block->dataflow().library_nodes().empty();
    EXPECT_TRUE(has_content) << "Inner block is empty for LogicalNotNode";

    data_flow::DataFlowNode* inner_node = nullptr;
    if (!code_block->dataflow().library_nodes().empty()) {
        inner_node = *code_block->dataflow().library_nodes().begin();
    } else if (!code_block->dataflow().tasklets().empty()) {
        inner_node = *code_block->dataflow().tasklets().begin();
    }
    ASSERT_NE(inner_node, nullptr);

    auto& dataflow = inner_node->get_parent();

    // Check input edges
    for (auto& edge : dataflow.in_edges(*inner_node)) {
        if (dynamic_cast<data_flow::ConstantNode*>(&edge.src()) != nullptr) {
            continue; // Skip constant nodes
        }
        if (auto* src_access = dynamic_cast<data_flow::AccessNode*>(&edge.src())) {
            if (src_access->data() == "a") {
                EXPECT_EQ(edge.subset().size(), shape_dims.size())
                    << "Input subset size is not " << shape_dims.size() << " for LogicalNotNode";
                EXPECT_EQ(edge.result_type(sdfg)->primitive_type(), SourceType);
            }
        }
    }

    // Check output edges
    for (auto& edge : dataflow.out_edges(*inner_node)) {
        if (auto* dst_access = dynamic_cast<data_flow::AccessNode*>(&edge.dst())) {
            if (dst_access->data() == "b") {
                EXPECT_EQ(edge.subset().size(), shape_dims.size())
                    << "Output subset size is not " << shape_dims.size() << " for LogicalNotNode";
                EXPECT_EQ(edge.result_type(sdfg)->primitive_type(), types::PrimitiveType::Bool);
            }
        }
    }
}

#define REGISTER_LOGICAL_NOT_TEST(SourceType, Dim)                  \
    TEST(ElementWiseTest, LogicalNotNode_##SourceType##_##Dim##D) { \
        std::vector<size_t> dims;                                   \
        for (int i = 0; i < Dim; ++i)                               \
            dims.push_back(32);                                     \
        TestLogicalNot<types::PrimitiveType::SourceType>(dims);     \
    }

REGISTER_LOGICAL_NOT_TEST(Bool, 1)
REGISTER_LOGICAL_NOT_TEST(Bool, 2)
REGISTER_LOGICAL_NOT_TEST(Bool, 3)
REGISTER_LOGICAL_NOT_TEST(Bool, 4)

REGISTER_LOGICAL_NOT_TEST(Int32, 1)
REGISTER_LOGICAL_NOT_TEST(Int32, 2)
REGISTER_LOGICAL_NOT_TEST(Int32, 3)
REGISTER_LOGICAL_NOT_TEST(Int32, 4)

REGISTER_LOGICAL_NOT_TEST(Float, 1)
REGISTER_LOGICAL_NOT_TEST(Float, 2)
REGISTER_LOGICAL_NOT_TEST(Float, 3)
REGISTER_LOGICAL_NOT_TEST(Float, 4)

REGISTER_LOGICAL_NOT_TEST(Double, 1)
REGISTER_LOGICAL_NOT_TEST(Double, 2)
REGISTER_LOGICAL_NOT_TEST(Double, 3)
REGISTER_LOGICAL_NOT_TEST(Double, 4)

TEST(RsqrtNodeTest, SerializeDeserialize_RoundTrip) {
    builder::StructuredSDFGBuilder builder("sdfg_rsqrt_serialize", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);
    builder.add_container("a", desc_ptr);
    builder.add_container("b", desc_ptr);

    auto& block = builder.add_block(sdfg.root());
    auto& a_node = builder.add_access(block, "a");
    auto& b_node = builder.add_access(block, "b");

    std::vector<symbolic::Expression> shape = {symbolic::integer(2), symbolic::integer(3)};
    types::Tensor tensor_type(types::PrimitiveType::Float, shape);

    auto& node = builder.add_library_node<math::tensor::RsqrtNode>(block, DebugInfo(), shape);
    builder.add_computational_memlet(block, a_node, node, "X", {}, tensor_type);
    builder.add_computational_memlet(block, b_node, node, "Y", {}, tensor_type);

    ASSERT_NO_THROW(sdfg.validate());

    serializer::JSONSerializer serializer;
    nlohmann::json j;
    ASSERT_NO_THROW(j = serializer.serialize(sdfg));

    std::unique_ptr<StructuredSDFG> new_sdfg;
    ASSERT_NO_THROW(new_sdfg = serializer.deserialize(j));
    ASSERT_NE(new_sdfg, nullptr);

    const math::tensor::RsqrtNode* found = nullptr;
    auto& new_root = new_sdfg->root();
    ASSERT_EQ(new_root.size(), 1);
    auto* deserialized_block = dyn_cast<structured_control_flow::Block*>(&new_root.at(0));
    ASSERT_NE(deserialized_block, nullptr);
    for (auto& n : deserialized_block->dataflow().nodes()) {
        if (auto* rsqrt_node = dynamic_cast<const math::tensor::RsqrtNode*>(&n)) {
            found = rsqrt_node;
            break;
        }
    }
    ASSERT_NE(found, nullptr);
    EXPECT_EQ(found->code(), math::tensor::LibraryNodeType_Rsqrt.value());
}

template<typename NodeType>
void TestSerializeRoundTrip(const data_flow::LibraryNodeCode& code, const std::vector<std::string>& scalar_inputs) {
    builder::StructuredSDFGBuilder builder("sdfg_serialize", FunctionType_CPU);
    auto& sdfg = builder.subject();

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);
    builder.add_container("a", desc_ptr);
    builder.add_container("b", desc_ptr);
    for (auto& scalar_name : scalar_inputs) {
        builder.add_container(scalar_name, desc);
    }

    auto& block = builder.add_block(sdfg.root());
    auto& a_node = builder.add_access(block, "a");
    auto& b_node = builder.add_access(block, "b");

    std::vector<symbolic::Expression> shape = {symbolic::integer(2), symbolic::integer(3)};
    types::Tensor tensor_type(types::PrimitiveType::Float, shape);

    auto& node = builder.add_library_node<NodeType>(block, DebugInfo(), shape);
    builder.add_computational_memlet(block, a_node, node, "X", {}, tensor_type);
    builder.add_computational_memlet(block, b_node, node, "Y", {}, tensor_type);
    for (auto& scalar_name : scalar_inputs) {
        auto& scalar_node = builder.add_access(block, scalar_name);
        builder.add_computational_memlet(block, scalar_node, node, scalar_name, {}, desc);
    }

    ASSERT_NO_THROW(sdfg.validate());

    serializer::JSONSerializer serializer;
    nlohmann::json j;
    ASSERT_NO_THROW(j = serializer.serialize(sdfg));

    std::unique_ptr<StructuredSDFG> new_sdfg;
    ASSERT_NO_THROW(new_sdfg = serializer.deserialize(j));
    ASSERT_NE(new_sdfg, nullptr);
    ASSERT_NO_THROW(new_sdfg->validate());

    const NodeType* found = nullptr;
    auto& new_root = new_sdfg->root();
    ASSERT_EQ(new_root.size(), 1);
    auto* deserialized_block = dyn_cast<structured_control_flow::Block*>(&new_root.at(0));
    ASSERT_NE(deserialized_block, nullptr);
    for (auto& n : deserialized_block->dataflow().nodes()) {
        if (auto* typed_node = dynamic_cast<const NodeType*>(&n)) {
            found = typed_node;
            break;
        }
    }
    ASSERT_NE(found, nullptr);
    EXPECT_EQ(found->code(), code.value());
    ASSERT_EQ(found->shape().size(), shape.size());
    for (size_t i = 0; i < shape.size(); ++i) {
        EXPECT_TRUE(symbolic::eq(found->shape().at(i), shape.at(i)));
    }
    EXPECT_EQ(found->inputs(), node.inputs());
    for (auto& conn : node.inputs()) {
        bool is_connected = deserialized_block->dataflow().in_edge_for_connector(*found, conn) != nullptr;
        bool was_connected = block.dataflow().in_edge_for_connector(node, conn) != nullptr;
        EXPECT_EQ(is_connected, was_connected) << "Connector " << conn;
    }
}

TEST(ErfNodeTest, SerializeDeserialize_RoundTrip) {
    TestSerializeRoundTrip<math::tensor::ErfNode>(math::tensor::LibraryNodeType_Erf, {});
}

// Connects one container per connector with a whole-tensor memlet of the given type
template<typename NodeType>
NodeType& AddElementWiseNode(
    builder::StructuredSDFGBuilder& builder,
    const std::vector<std::string>& connectors,
    const types::Tensor& tensor_type,
    const symbolic::MultiExpression& shape
) {
    auto& block = builder.add_block(builder.subject().root());
    auto& node = static_cast<NodeType&>(builder.add_library_node<NodeType>(block, DebugInfo(), shape));
    for (auto& conn : connectors) {
        builder.add_container(conn, types::Pointer(types::Scalar(types::PrimitiveType::Float)));
        builder.add_computational_memlet(block, builder.add_access(block, conn), node, conn, {}, tensor_type);
    }
    return node;
}

// After TensorToPointerConversion, the memlets of an elementwise node are pointers without a shape, which validation
// has to accept instead of interpreting them as tensors
template<typename NodeType>
void TestValidateAfterTensorToPointerConversion(const std::vector<std::string>& connectors) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    symbolic::MultiExpression shape = {symbolic::integer(64), symbolic::integer(128)};
    types::Tensor tensor_type(types::PrimitiveType::Float, shape);
    auto& node = AddElementWiseNode<NodeType>(builder, connectors, tensor_type, shape);
    ASSERT_NO_THROW(builder.subject().validate());

    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::TensorToPointerConversionPass pass;
    EXPECT_TRUE(pass.run(builder, analysis_manager));

    auto& dataflow = node.get_parent();
    for (auto& conn : connectors) {
        auto* edge = dataflow.in_edge_for_connector(node, conn);
        ASSERT_NE(edge, nullptr);
        EXPECT_EQ(edge->base_type().type_id(), types::TypeID::Pointer) << "Connector " << conn;
    }
    EXPECT_NO_THROW(builder.subject().validate());
}

TEST(ElementWiseNodeValidateTest, Binary_AfterTensorToPointerConversion) {
    TestValidateAfterTensorToPointerConversion<math::tensor::AddNode>({"A", "B", "C"});
}

TEST(ElementWiseNodeValidateTest, Unary_AfterTensorToPointerConversion) {
    TestValidateAfterTensorToPointerConversion<math::tensor::ExpNode>({"X", "Y"});
}

// Skipping pointers must not skip the shape check of tensors
TEST(ElementWiseNodeValidateTest, TensorShapeMismatchIsRejected) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    symbolic::MultiExpression shape = {symbolic::integer(64), symbolic::integer(128)};
    types::Tensor wrong_tensor_type(types::PrimitiveType::Float, {symbolic::integer(64)});
    AddElementWiseNode<math::tensor::AddNode>(builder, {"A", "B", "C"}, wrong_tensor_type, shape);
    EXPECT_THROW(builder.subject().validate(), InvalidSDFGException);
}
