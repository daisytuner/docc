#include "sdfg/memory/pointer.h"

#include <gtest/gtest.h>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/atomic_op_node.h"
#include "sdfg/data_flow/library_nodes/math/cmath/cmath_node.h"
#include "sdfg/data_flow/library_nodes/metadata_node.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

using namespace sdfg;

TEST(PointerUseTest, ReadOnly) {
    builder::StructuredSDFGBuilder builder("ta_read_only", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1))
    );
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, a_in, tasklet, "_in", {i}, ptr);
    builder.add_computational_memlet(block, tasklet, "_out", c_out, {}, elem);

    auto summary = memory::body_uses(builder.subject(), loop, "A");
    EXPECT_TRUE(summary.reads);
    EXPECT_FALSE(summary.writes);
    EXPECT_FALSE(summary.aliased());
}

TEST(PointerUseTest, WriteOnly) {
    builder::StructuredSDFGBuilder builder("ta_write_only", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1))
    );
    auto& block = builder.add_block(loop.root());
    auto& c_in = builder.add_access(block, "C");
    auto& a_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, c_in, tasklet, "_in", {}, elem);
    builder.add_computational_memlet(block, tasklet, "_out", a_out, {i}, ptr);

    auto summary = memory::body_uses(builder.subject(), loop, "A");
    EXPECT_FALSE(summary.reads);
    EXPECT_TRUE(summary.writes);
    EXPECT_FALSE(summary.aliased());
}

TEST(PointerUseTest, ReadAndWrite) {
    builder::StructuredSDFGBuilder builder("ta_read_write", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1))
    );
    // A[i] = A[i] + C
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_in = builder.add_access(block, "C");
    auto& a_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, a_in, tasklet, "_in1", {i}, ptr);
    builder.add_computational_memlet(block, c_in, tasklet, "_in2", {}, elem);
    builder.add_computational_memlet(block, tasklet, "_out", a_out, {i}, ptr);

    auto summary = memory::body_uses(builder.subject(), loop, "A");
    EXPECT_TRUE(summary.reads);
    EXPECT_TRUE(summary.writes);
    EXPECT_FALSE(summary.aliased());
}

TEST(PointerUseTest, MathNodeWritingAnElementIsNoAlias) {
    builder::StructuredSDFGBuilder builder("ta_math_write", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1))
    );
    // A[i] = fmax(C, 0)
    auto& block = builder.add_block(loop.root());
    auto& max = builder.add_library_node<
        math::cmath::CMathNode>(block, DebugInfo(), math::cmath::CMathFunction::fmax, types::PrimitiveType::Float);
    builder.add_computational_memlet(block, builder.add_access(block, "C"), max, "_in1", {}, elem);
    builder.add_computational_memlet(block, builder.add_constant(block, "0.0", elem), max, "_in2", {}, elem);
    builder.add_computational_memlet(block, max, "_out", builder.add_access(block, "A"), {i}, ptr);

    auto summary = memory::body_uses(builder.subject(), loop, "A");
    EXPECT_FALSE(summary.reads);
    EXPECT_TRUE(summary.writes);
    EXPECT_FALSE(summary.aliased());
}

TEST(PointerUseTest, ScalarValueIntoLibraryNodeIsNoAlias) {
    builder::StructuredSDFGBuilder builder("ta_scalar_value", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1))
    );
    // atomic A[i] += C: the node takes C's value, and describes no pointer it could keep.
    auto& block = builder.add_block(loop.root());
    auto& add = builder.add_library_node<data_flow::AtomicScalarOpNode>(
        block,
        DebugInfo(),
        types::PrimitiveType::Float,
        data_flow::AtomicOpType::Add,
        data_flow::AtomicScalarOpCPUImpl::instance()
    );
    builder.add_computational_memlet(block, builder.add_access(block, "A"), add, "_dst", {i}, ptr);
    builder.add_computational_memlet(block, builder.add_access(block, "C"), add, "_src", {}, elem);

    EXPECT_FALSE(memory::body_uses(builder.subject(), loop, "C").aliased());
}

TEST(PointerUseTest, Unused) {
    builder::StructuredSDFGBuilder builder("ta_unused", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true); // never accessed in the loop
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1))
    );
    auto& block = builder.add_block(loop.root());
    auto& c_in = builder.add_access(block, "C");
    auto& c_out = builder.add_access(block, "C");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, c_in, tasklet, "_in", {}, elem);
    builder.add_computational_memlet(block, tasklet, "_out", c_out, {}, elem);

    auto summary = memory::body_uses(builder.subject(), loop, "A");
    EXPECT_FALSE(summary.reads);
    EXPECT_FALSE(summary.writes);
    EXPECT_FALSE(summary.aliased());
}

TEST(PointerUseTest, TellsEscapesOverwritesAndCapturesApart) {
    builder::StructuredSDFGBuilder builder("pointer_facts", FunctionType_CPU);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("A", ptr, true);
    builder.add_container("B", ptr);
    builder.add_container("C", ptr, true);

    // B = &A[0]: A's address escapes into B, and B is overwritten.
    auto& reference = builder.add_block(builder.subject().root());
    builder.add_reference_memlet(
        reference, builder.add_access(reference, "A"), builder.add_access(reference, "B"), {symbolic::zero()}, ptr
    );
    // A node taking C with no pointer metadata may keep it.
    auto& call = builder.add_block(builder.subject().root());
    auto& node = builder.add_library_node<data_flow::MetadataNode>(
        call,
        DebugInfo(),
        std::vector<std::string>{},
        std::vector<std::string>{"_in"},
        std::unordered_map<std::string, std::string>{}
    );
    builder.add_computational_memlet(call, builder.add_access(call, "C"), node, "_in", {}, ptr);

    auto uses = memory::uses(builder.subject(), builder.subject().root());
    EXPECT_TRUE(uses["A"].escapes);
    EXPECT_FALSE(uses["A"].overwritten);
    EXPECT_FALSE(uses["A"].captured);
    EXPECT_TRUE(uses["B"].overwritten);
    EXPECT_FALSE(uses["B"].escapes);
    EXPECT_TRUE(uses["C"].captured);
    EXPECT_FALSE(uses["C"].overwritten);
}
