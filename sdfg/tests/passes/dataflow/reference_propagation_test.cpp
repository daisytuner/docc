#include "sdfg/passes/dataflow/reference_propagation.h"

#include <gtest/gtest.h>

#include <ostream>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"

using namespace sdfg;

TEST(ReferencePropagationTest, ReferenceToComputational) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);

    types::Scalar desc(types::PrimitiveType::Double);
    types::Pointer desc_ptr(desc);

    types::Pointer opaque_desc;
    builder.add_container("A", opaque_desc, true);
    builder.add_container("a", opaque_desc);

    auto& root = builder.subject().root();
    auto& block1 = builder.add_block(root);
    auto& a_input = builder.add_access(block1, "A");
    auto& a_output = builder.add_access(block1, "a");
    builder.add_reference_memlet(block1, a_input, a_output, {symbolic::integer(0)}, desc_ptr);

    auto& block2 = builder.add_block(root);
    auto& input_node = builder.add_access(block2, "a");
    auto& output_node = builder.add_access(block2, "a");
    auto& tasklet = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in0"});
    auto& iedge =
        builder.add_computational_memlet(block2, input_node, tasklet, "_in0", {symbolic::integer(0)}, desc_ptr);
    auto& oedge =
        builder.add_computational_memlet(block2, tasklet, "_out", output_node, {symbolic::integer(0)}, desc_ptr);

    auto sdfg = builder.move();

    // Apply pass
    builder::StructuredSDFGBuilder builder_opt(sdfg);
    analysis::AnalysisManager analysis_manager(builder_opt.subject());
    passes::ReferencePropagation pass;
    EXPECT_TRUE(pass.run(builder_opt, analysis_manager));
    sdfg = builder_opt.move();

    // Check result
    EXPECT_EQ(input_node.data(), "A");
    EXPECT_EQ(output_node.data(), "A");

    EXPECT_EQ(iedge.subset().size(), 1);
    EXPECT_TRUE(symbolic::eq(iedge.subset()[0], symbolic::integer(0)));
    EXPECT_EQ(iedge.base_type(), desc_ptr);

    EXPECT_EQ(oedge.subset().size(), 1);
    EXPECT_TRUE(symbolic::eq(oedge.subset()[0], symbolic::integer(0)));
    EXPECT_EQ(oedge.base_type(), desc_ptr);
}

TEST(ReferencePropagationTest, ReferenceToComputational_Subsets) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);

    types::Scalar desc_base(types::PrimitiveType::Double);
    types::Pointer desc_base_ptr(desc_base);
    types::Array desc_array(desc_base, symbolic::integer(10));
    types::Pointer desc_array_ptr(desc_array);

    types::Pointer opaque_desc;
    builder.add_container("A", opaque_desc, true);
    builder.add_container("a", opaque_desc);

    auto& root = builder.subject().root();
    auto& block1 = builder.add_block(root);
    auto& a_input = builder.add_access(block1, "A");
    auto& a_output = builder.add_access(block1, "a");
    builder
        .add_reference_memlet(block1, a_input, a_output, {symbolic::integer(1), symbolic::integer(2)}, desc_array_ptr);

    auto& block2 = builder.add_block(root);
    auto& input_node = builder.add_access(block2, "a");
    auto& output_node = builder.add_access(block2, "a");
    auto& tasklet = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in0"});
    auto& iedge =
        builder.add_computational_memlet(block2, input_node, tasklet, "_in0", {symbolic::integer(0)}, desc_base_ptr);
    auto& oedge =
        builder.add_computational_memlet(block2, tasklet, "_out", output_node, {symbolic::integer(0)}, desc_base_ptr);

    auto sdfg = builder.move();

    // Apply pass
    builder::StructuredSDFGBuilder builder_opt(sdfg);
    analysis::AnalysisManager analysis_manager(builder_opt.subject());
    passes::ReferencePropagation pass;
    EXPECT_TRUE(pass.run(builder_opt, analysis_manager));
    sdfg = builder_opt.move();

    // Check result
    EXPECT_EQ(input_node.data(), "A");
    EXPECT_EQ(output_node.data(), "A");

    EXPECT_EQ(iedge.subset().size(), 2);
    EXPECT_TRUE(symbolic::eq(iedge.subset()[0], symbolic::integer(1)));
    EXPECT_TRUE(symbolic::eq(iedge.subset()[1], symbolic::integer(2)));

    EXPECT_EQ(oedge.subset().size(), 2);
    EXPECT_TRUE(symbolic::eq(oedge.subset()[0], symbolic::integer(1)));
    EXPECT_TRUE(symbolic::eq(oedge.subset()[1], symbolic::integer(2)));
}

TEST(ReferencePropagationTest, ReferenceToDereference_Src) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);

    types::Pointer opaque_desc;
    types::Pointer ptr_desc(static_cast<const types::IType&>(opaque_desc));

    builder.add_container("A", opaque_desc, true);
    builder.add_container("A_", opaque_desc);
    builder.add_container("a", opaque_desc);

    auto& root = builder.subject().root();

    // Alias A -> A_
    {
        auto& block1 = builder.add_block(root);
        auto& a_input = builder.add_access(block1, "A");
        auto& a_output = builder.add_access(block1, "A_");

        types::Pointer opaque_desc;
        types::Pointer ptr_desc(static_cast<const types::IType&>(opaque_desc));
        builder.add_reference_memlet(block1, a_input, a_output, {symbolic::integer(0)}, ptr_desc);
    }

    // Load a = *A_
    auto& block2 = builder.add_block(root);
    auto& a_input = builder.add_access(block2, "A_");
    auto& a_output = builder.add_access(block2, "a");
    builder.add_dereference_memlet(block2, a_input, a_output, true, ptr_desc);

    // Apply pass
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::ReferencePropagation pass;
    EXPECT_TRUE(pass.run(builder, analysis_manager));

    // Check result
    EXPECT_EQ(a_input.data(), "A");
}

TEST(ReferencePropagationTest, ReferenceToDereference_Dst) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);

    types::Pointer opaque_desc;
    types::Pointer ptr_desc(static_cast<const types::IType&>(opaque_desc));

    builder.add_container("A", opaque_desc, true);
    builder.add_container("A_", opaque_desc);
    builder.add_container("a", opaque_desc);

    auto& root = builder.subject().root();

    // Alias A -> A_
    {
        auto& block1 = builder.add_block(root);
        auto& a_input = builder.add_access(block1, "A");
        auto& a_output = builder.add_access(block1, "A_");

        types::Pointer opaque_desc;
        types::Pointer ptr_desc(static_cast<const types::IType&>(opaque_desc));
        builder.add_reference_memlet(block1, a_input, a_output, {symbolic::integer(0)}, ptr_desc);
    }

    // Load a = *A_
    auto& block2 = builder.add_block(root);
    auto& a_input = builder.add_access(block2, "a");
    auto& a_output = builder.add_access(block2, "A_");
    builder.add_dereference_memlet(block2, a_input, a_output, false, ptr_desc);

    // Apply pass
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::ReferencePropagation pass;
    EXPECT_TRUE(pass.run(builder, analysis_manager));

    // Check result
    EXPECT_EQ(a_output.data(), "A");
}

TEST(ReferencePropagationTest, ReferenceToDereference_NonTrivialSubset) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);

    types::Pointer opaque_desc;
    types::Pointer ptr_desc(static_cast<const types::IType&>(opaque_desc));

    builder.add_container("A", opaque_desc, true);
    builder.add_container("A_", opaque_desc);
    builder.add_container("a", opaque_desc);

    auto& root = builder.subject().root();

    // Alias A -> A_
    {
        auto& block1 = builder.add_block(root);
        auto& a_input = builder.add_access(block1, "A");
        auto& a_output = builder.add_access(block1, "A_");

        types::Pointer opaque_desc;
        types::Pointer ptr_desc(static_cast<const types::IType&>(opaque_desc));
        builder.add_reference_memlet(block1, a_input, a_output, {symbolic::integer(1)}, ptr_desc);
    }

    // Load a = *A_
    auto& block2 = builder.add_block(root);
    auto& a_input = builder.add_access(block2, "a");
    auto& a_output = builder.add_access(block2, "A_");
    builder.add_dereference_memlet(block2, a_input, a_output, false, ptr_desc);

    // Apply pass
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::ReferencePropagation pass;
    EXPECT_FALSE(pass.run(builder, analysis_manager));

    // Check result
    EXPECT_EQ(a_output.data(), "A_");
}

TEST(ReferencePropagationTest, ReferenceToReference) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);

    types::Pointer opaque_desc;
    types::Pointer ptr_desc(static_cast<const types::IType&>(opaque_desc));

    builder.add_container("A", opaque_desc, true);
    builder.add_container("B", opaque_desc, true);
    builder.add_container("a", opaque_desc);

    auto& root = builder.subject().root();

    // Alias A -> a
    {
        auto& block1 = builder.add_block(root);
        auto& a_input = builder.add_access(block1, "A");
        auto& a_output = builder.add_access(block1, "a");

        types::Pointer opaque_desc;
        types::Pointer ptr_desc(static_cast<const types::IType&>(opaque_desc));
        builder.add_reference_memlet(block1, a_input, a_output, {symbolic::integer(0)}, ptr_desc);
    }

    // Alias a+1 -> B
    auto& block2 = builder.add_block(root);
    auto& a_input = builder.add_access(block2, "a");
    auto& a_output = builder.add_access(block2, "B");
    builder.add_reference_memlet(block2, a_input, a_output, {symbolic::integer(1)}, ptr_desc);

    // Apply pass
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::ReferencePropagation pass;
    EXPECT_TRUE(pass.run(builder, analysis_manager));

    // Check result
    EXPECT_EQ(a_input.data(), "A");
}

TEST(ReferencePropagationTest, ReferenceToReference_SameContainer) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);

    types::Pointer opaque_desc;
    types::Pointer ptr_desc(static_cast<const types::IType&>(opaque_desc));

    builder.add_container("A", opaque_desc, true);
    builder.add_container("B", opaque_desc, true);
    builder.add_container("a", opaque_desc);

    auto& root = builder.subject().root();

    // Alias A -> a
    {
        auto& block1 = builder.add_block(root);
        auto& a_input = builder.add_access(block1, "A");
        auto& a_output = builder.add_access(block1, "a");

        types::Pointer opaque_desc;
        types::Pointer ptr_desc(static_cast<const types::IType&>(opaque_desc));
        builder.add_reference_memlet(block1, a_input, a_output, {symbolic::integer(1)}, ptr_desc);
    }

    // Alias B -> a
    auto& block2 = builder.add_block(root);
    auto& a_input = builder.add_access(block2, "B");
    auto& a_output = builder.add_access(block2, "a");
    builder.add_reference_memlet(block2, a_input, a_output, {symbolic::integer(2)}, ptr_desc);

    // Apply pass
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::ReferencePropagation pass;
    EXPECT_FALSE(pass.run(builder, analysis_manager));

    // Check result
    EXPECT_EQ(a_output.data(), "a");
}

TEST(ReferencePropagationTest, StoreIntoSelf) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);

    types::Pointer opaque_desc;
    types::Pointer ptr_desc(static_cast<const types::IType&>(opaque_desc));

    builder.add_container("A", opaque_desc, true);
    builder.add_container("a", opaque_desc);

    auto& root = builder.subject().root();

    // a = A + 1
    {
        auto& block1 = builder.add_block(root);
        auto& a_input = builder.add_access(block1, "A");
        auto& a_output = builder.add_access(block1, "a");

        types::Pointer opaque_desc;
        types::Pointer ptr_desc(static_cast<const types::IType&>(opaque_desc));
        builder.add_reference_memlet(block1, a_input, a_output, {symbolic::integer(1)}, ptr_desc);
    }

    // *a = a
    auto& block2 = builder.add_block(root);
    auto& a_input = builder.add_access(block2, "A");
    auto& a_output = builder.add_access(block2, "a");
    builder.add_dereference_memlet(block2, a_input, a_output, false, ptr_desc);

    // Apply pass
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::ReferencePropagation pass;
    EXPECT_FALSE(pass.run(builder, analysis_manager));
}

TEST(ReferencePropagationTest, PointerIteration) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);

    types::Pointer opaque_desc;
    types::Pointer ptr_desc(static_cast<const types::IType&>(opaque_desc));

    builder.add_container("A", opaque_desc, true);
    builder.add_container("tmp", opaque_desc);

    auto& root = builder.subject().root();

    // a = A + 1
    {
        auto& block1 = builder.add_block(root);
        auto& a_input = builder.add_access(block1, "A");
        auto& a_output = builder.add_access(block1, "tmp");

        types::Pointer opaque_desc;
        types::Pointer ptr_desc(static_cast<const types::IType&>(opaque_desc));
        builder.add_reference_memlet(block1, a_input, a_output, {symbolic::one()}, ptr_desc);
    }

    // A = a
    auto& block2 = builder.add_block(root);
    auto& a_input = builder.add_access(block2, "tmp");
    auto& a_output = builder.add_access(block2, "A");
    auto& ref_edge = builder.add_reference_memlet(block2, a_input, a_output, {symbolic::zero()}, ptr_desc);

    // Apply pass
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::ReferencePropagation pass;
    EXPECT_TRUE(pass.run(builder, analysis_manager));

    EXPECT_EQ(a_input.data(), "A");
    EXPECT_EQ(a_output.data(), "A");
    EXPECT_EQ(ref_edge.subset().size(), 1);
    EXPECT_TRUE(symbolic::eq(ref_edge.subset()[0], symbolic::one()));
}

TEST(ReferencePropagationTest, PointerIteration2) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);

    types::Pointer opaque_desc;
    types::Pointer ptr_desc(static_cast<const types::IType&>(opaque_desc));

    builder.add_container("A", opaque_desc, true);
    builder.add_container("tmp", opaque_desc);

    auto& root = builder.subject().root();

    // a = A + 1
    {
        auto& block1 = builder.add_block(root);
        auto& a_input = builder.add_access(block1, "A");
        auto& a_output = builder.add_access(block1, "tmp");

        types::Pointer opaque_desc;
        types::Pointer ptr_desc(static_cast<const types::IType&>(opaque_desc));
        builder.add_reference_memlet(block1, a_input, a_output, {symbolic::zero()}, ptr_desc);
    }

    // A = a
    auto& block2 = builder.add_block(root);
    auto& a_input = builder.add_access(block2, "tmp");
    auto& a_output = builder.add_access(block2, "A");
    auto& ref_edge = builder.add_reference_memlet(block2, a_input, a_output, {symbolic::one()}, ptr_desc);

    // Apply pass
    analysis::AnalysisManager analysis_manager(builder.subject());
    passes::ReferencePropagation pass;
    EXPECT_TRUE(pass.run(builder, analysis_manager));

    EXPECT_EQ(a_input.data(), "A");
    EXPECT_EQ(a_output.data(), "A");
    EXPECT_EQ(ref_edge.subset().size(), 1);
    EXPECT_TRUE(symbolic::eq(ref_edge.subset()[0], symbolic::one()));
}

TEST(ReferencePropagationTest, AggregatePointers_Array) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);

    types::Scalar desc(types::PrimitiveType::Double);
    types::Pointer desc_ptr(desc);
    types::Array array_desc(desc, symbolic::integer(10));
    types::Pointer array_desc_ptr(array_desc);

    types::Pointer opaque_desc;
    builder.add_container("A", opaque_desc, true);
    builder.add_container("a", opaque_desc);

    auto& root = builder.subject().root();
    auto& block1 = builder.add_block(root);
    auto& a_input = builder.add_access(block1, "A");
    auto& a_output = builder.add_access(block1, "a");
    builder.add_reference_memlet(block1, a_input, a_output, {symbolic::one()}, array_desc_ptr);

    auto& block2 = builder.add_block(root);
    auto& input_node = builder.add_access(block2, "a");
    auto& output_node = builder.add_access(block2, "a");
    auto& tasklet = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in0"});
    auto& iedge = builder.add_computational_memlet(block2, input_node, tasklet, "_in0", {symbolic::zero()}, desc_ptr);
    auto& oedge = builder.add_computational_memlet(block2, tasklet, "_out", output_node, {symbolic::zero()}, desc_ptr);

    auto sdfg = builder.move();

    // Apply pass
    builder::StructuredSDFGBuilder builder_opt(sdfg);
    analysis::AnalysisManager analysis_manager(builder_opt.subject());
    passes::ReferencePropagation pass;
    EXPECT_TRUE(pass.run(builder_opt, analysis_manager));
    sdfg = builder_opt.move();

    // Check result
    EXPECT_EQ(input_node.data(), "A");
    EXPECT_EQ(output_node.data(), "A");

    EXPECT_EQ(iedge.subset().size(), 2);
    EXPECT_TRUE(symbolic::eq(iedge.subset()[0], symbolic::one()));
    EXPECT_TRUE(symbolic::eq(iedge.subset()[1], symbolic::zero()));
    EXPECT_EQ(iedge.base_type(), array_desc_ptr);

    EXPECT_EQ(oedge.subset().size(), 2);
    EXPECT_TRUE(symbolic::eq(oedge.subset()[0], symbolic::one()));
    EXPECT_TRUE(symbolic::eq(oedge.subset()[1], symbolic::zero()));
    EXPECT_EQ(oedge.base_type(), array_desc_ptr);
}

TEST(ReferencePropagationTest, AggregatePointers_Structure) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);

    auto& struct_def = builder.add_structure("my_struct", false);
    struct_def.add_member(types::Scalar(types::PrimitiveType::Double));

    types::Scalar desc(types::PrimitiveType::Double);
    types::Pointer desc_ptr(desc);
    types::Structure struct_desc("my_struct");
    types::Pointer struct_desc_ptr(struct_desc);

    types::Pointer opaque_desc;
    builder.add_container("A", opaque_desc, true);
    builder.add_container("a", opaque_desc);

    auto& root = builder.subject().root();
    auto& block1 = builder.add_block(root);
    auto& a_input = builder.add_access(block1, "A");
    auto& a_output = builder.add_access(block1, "a");
    builder.add_reference_memlet(block1, a_input, a_output, {symbolic::one()}, struct_desc_ptr);

    auto& block2 = builder.add_block(root);
    auto& input_node = builder.add_access(block2, "a");
    auto& output_node = builder.add_access(block2, "a");
    auto& tasklet = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in0"});
    auto& iedge = builder.add_computational_memlet(block2, input_node, tasklet, "_in0", {symbolic::zero()}, desc_ptr);
    auto& oedge = builder.add_computational_memlet(block2, tasklet, "_out", output_node, {symbolic::zero()}, desc_ptr);

    auto sdfg = builder.move();

    // Apply pass
    builder::StructuredSDFGBuilder builder_opt(sdfg);
    analysis::AnalysisManager analysis_manager(builder_opt.subject());
    passes::ReferencePropagation pass;
    EXPECT_TRUE(pass.run(builder_opt, analysis_manager));
    sdfg = builder_opt.move();

    // Check result
    EXPECT_EQ(input_node.data(), "A");
    EXPECT_EQ(output_node.data(), "A");

    EXPECT_EQ(iedge.subset().size(), 2);
    EXPECT_TRUE(symbolic::eq(iedge.subset()[0], symbolic::one()));
    EXPECT_TRUE(symbolic::eq(iedge.subset()[1], symbolic::zero()));
    EXPECT_EQ(iedge.base_type(), struct_desc_ptr);

    EXPECT_EQ(oedge.subset().size(), 2);
    EXPECT_TRUE(symbolic::eq(oedge.subset()[0], symbolic::one()));
    EXPECT_TRUE(symbolic::eq(oedge.subset()[1], symbolic::zero()));
    EXPECT_EQ(oedge.base_type(), struct_desc_ptr);
}

TEST(ReferencePropagationTest, AggregatePointers_Structure_Cast) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);

    auto& struct_def = builder.add_structure("my_struct", false);
    struct_def.add_member(types::Scalar(types::PrimitiveType::Float));

    types::Scalar desc(types::PrimitiveType::Double);
    types::Pointer desc_ptr(desc);
    types::Structure struct_desc("my_struct");
    types::Pointer struct_desc_ptr(struct_desc);

    types::Pointer opaque_desc;
    builder.add_container("A", opaque_desc, true);
    builder.add_container("a", opaque_desc);

    auto& root = builder.subject().root();
    auto& block1 = builder.add_block(root);
    auto& a_input = builder.add_access(block1, "A");
    auto& a_output = builder.add_access(block1, "a");
    builder.add_reference_memlet(block1, a_input, a_output, {symbolic::one()}, struct_desc_ptr);

    auto& block2 = builder.add_block(root);
    auto& input_node = builder.add_access(block2, "a");
    auto& output_node = builder.add_access(block2, "a");
    auto& tasklet = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in0"});
    auto& iedge = builder.add_computational_memlet(block2, input_node, tasklet, "_in0", {symbolic::zero()}, desc_ptr);
    auto& oedge = builder.add_computational_memlet(block2, tasklet, "_out", output_node, {symbolic::zero()}, desc_ptr);

    auto sdfg = builder.move();

    // Apply pass
    builder::StructuredSDFGBuilder builder_opt(sdfg);
    analysis::AnalysisManager analysis_manager(builder_opt.subject());
    passes::ReferencePropagation pass;
    EXPECT_FALSE(pass.run(builder_opt, analysis_manager));
}

TEST(ReferencePropagationTest, ReferenceUsedInsideForLoop) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);

    types::Scalar desc(types::PrimitiveType::Float);
    types::Pointer desc_ptr(desc);
    types::Array desc_array(desc, symbolic::symbol("N"));
    types::Pointer desc_array_ptr(desc_array);

    types::Pointer opaque_desc;
    builder.add_container("A", opaque_desc, true);
    builder.add_container("B", opaque_desc, true);
    builder.add_container("a", opaque_desc);

    auto& root = builder.subject().root();

    // Block 1: a = &A[0]  (reference assignment)
    auto& block1 = builder.add_block(root);
    auto& a_input = builder.add_access(block1, "A");
    auto& a_output = builder.add_access(block1, "a");
    builder.add_reference_memlet(block1, a_input, a_output, {symbolic::integer(0)}, desc_array_ptr);

    // For loop: for (i = 0; i < N; i++)
    auto i = symbolic::symbol("i");
    builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
    auto N = symbolic::symbol("N");
    auto& loop =
        builder.add_for(root, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::integer(1)));
    auto& body = loop.root();

    // Inside loop body: read a[i], write B[i]
    auto& block2 = builder.add_block(body);
    auto& input_node = builder.add_access(block2, "a");
    auto& output_node = builder.add_access(block2, "B");
    auto& tasklet = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in0"});
    auto& iedge = builder.add_computational_memlet(block2, input_node, tasklet, "_in0", {i}, desc_array_ptr);
    auto& oedge = builder.add_computational_memlet(block2, tasklet, "_out", output_node, {i}, desc_array_ptr);

    auto sdfg = builder.move();

    // Apply pass
    builder::StructuredSDFGBuilder builder_opt(sdfg);
    analysis::AnalysisManager analysis_manager(builder_opt.subject());
    passes::ReferencePropagation pass;
    EXPECT_TRUE(pass.run(builder_opt, analysis_manager));
    sdfg = builder_opt.move();

    // Check result: 'a' should be replaced by 'A'
    EXPECT_EQ(input_node.data(), "A");

    EXPECT_EQ(iedge.subset().size(), 1);
    EXPECT_TRUE(symbolic::eq(iedge.subset()[0], i));
    EXPECT_EQ(iedge.base_type(), desc_array_ptr);
}

namespace {

/// `t = &A[0]`, then A takes a new allocation, then `t[0] = 1`: t still names the old buffer. @p in_loop puts the
/// write and the reallocation in a loop after the view, so the reallocation happens between them across iterations.
struct ReallocatedView {
    builder::StructuredSDFGBuilder builder{"sdfg", FunctionType_CPU};
    data_flow::AccessNode* written = nullptr;

    explicit ReallocatedView(bool in_loop) {
        types::Scalar element(types::PrimitiveType::Double);
        types::Pointer pointer(element);
        builder.add_container("A", pointer);
        builder.add_container("t", pointer);
        builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
        auto& root = builder.subject().root();
        allocate(root, pointer);
        auto& view = builder.add_block(root);
        builder.add_reference_memlet(
            view, builder.add_access(view, "A"), builder.add_access(view, "t"), {symbolic::zero()}, pointer
        );
        auto* body = &root;
        if (in_loop) {
            auto i = symbolic::symbol("i");
            body = &builder
                        .add_for(
                            root,
                            i,
                            symbolic::Lt(i, symbolic::integer(2)),
                            symbolic::zero(),
                            symbolic::add(i, symbolic::one())
                        )
                        .root();
        } else {
            allocate(*body, pointer);
        }
        auto& write = builder.add_block(*body);
        auto& tasklet = builder.add_tasklet(write, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(write, builder.add_constant(write, "1.0", element), tasklet, "_in", {});
        written = &builder.add_access(write, "t");
        builder.add_computational_memlet(write, tasklet, "_out", *written, {symbolic::zero()}, pointer);
        if (in_loop) {
            allocate(*body, pointer);
        }
    }

    void allocate(structured_control_flow::Sequence& parent, const types::Pointer& pointer) {
        auto& block = builder.add_block(parent);
        auto& malloc = builder.add_library_node<stdlib::MallocNode>(block, DebugInfo(), symbolic::integer(8));
        builder.add_computational_memlet(block, malloc, "_ret", builder.add_access(block, "A"), {}, pointer);
    }

    void propagate() {
        analysis::AnalysisManager analysis_manager(builder.subject());
        passes::ReferencePropagation pass;
        pass.run(builder, analysis_manager);
    }
};

} // namespace

TEST(ReferencePropagationTest, KeepsAViewOfAPointerReallocatedBeforeTheUse) {
    ReallocatedView program(false);
    program.propagate();
    EXPECT_EQ(program.written->data(), "t");
}

TEST(ReferencePropagationTest, KeepsAViewOfAPointerReallocatedInALoopAfterTheUse) {
    ReallocatedView program(true);
    program.propagate();
    EXPECT_EQ(program.written->data(), "t");
}

TEST(ReferencePropagationTest, OpaquePointersAreIncompatible) {
    builder::StructuredSDFGBuilder builder("sdfg", FunctionType_CPU);
    types::Pointer opaque;
    types::Pointer rows{types::Array(types::Scalar(types::PrimitiveType::Double), symbolic::integer(4))};
    types::Pointer doubles{types::Scalar(types::PrimitiveType::Double)};
    builder.add_container("A", opaque, true);
    builder.add_container("a", opaque);

    auto& block = builder.add_block(builder.subject().root());
    auto& opaque_reference =
        builder.add_reference_memlet(block, builder.add_access(block, "A"), builder.add_access(block, "a"), {}, opaque);
    auto& row_reference = builder.add_reference_memlet(
        block, builder.add_access(block, "A"), builder.add_access(block, "a"), {symbolic::zero()}, rows
    );
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in0", "_in1"});
    auto& typed_target =
        builder
            .add_computational_memlet(block, builder.add_access(block, "a"), tasklet, "_in0", {symbolic::zero()}, doubles);
    auto& opaque_target =
        builder
            .add_computational_memlet(block, builder.add_access(block, "a"), tasklet, "_in1", {symbolic::zero()}, opaque);

    // Neither an opaque reference (a = &A) nor an opaque target has an element type to rewrite with.
    EXPECT_FALSE(passes::ReferencePropagation::compatible_type(builder.subject(), opaque_reference, typed_target));
    EXPECT_FALSE(passes::ReferencePropagation::compatible_type(builder.subject(), row_reference, opaque_target));
}
