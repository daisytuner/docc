#include "sdfg/reordering/transformations/loop_distribute.h"

#include <gtest/gtest.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/tensor/copy_node.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"

using namespace sdfg;

TEST(LoopDistributeTest, BasicDistribution) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer desc(base_desc);

    types::Pointer opaque_desc;
    builder.add_container("A", opaque_desc, true);
    builder.add_container("B", opaque_desc, true);

    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);

    // Define loop
    auto bound = symbolic::symbol("N");
    auto indvar = symbolic::symbol("i");
    auto init = symbolic::integer(0);
    auto condition = symbolic::Lt(indvar, bound);
    auto update = symbolic::add(indvar, symbolic::integer(1));

    auto& loop = builder.add_for(root, indvar, condition, init, update);
    auto& body = loop.root();

    // Add first computation (will be distributed)
    auto& block1 = builder.add_block(body);
    auto& A_in = builder.add_access(block1, "A");
    auto& A_out = builder.add_access(block1, "A");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, A_in, tasklet1, "_in", {symbolic::symbol("i")}, desc);
    builder.add_computational_memlet(block1, tasklet1, "_out", A_out, {symbolic::symbol("i")}, desc);

    // Add second computation
    auto& block2 = builder.add_block(body);
    auto& B_in = builder.add_access(block2, "B");
    auto& B_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block2, B_in, tasklet2, "_in", {symbolic::symbol("i")}, desc);
    builder.add_computational_memlet(block2, tasklet2, "_out", B_out, {symbolic::symbol("i")}, desc);

    // Verify initial state
    EXPECT_EQ(body.size(), 2);

    analysis::AnalysisManager analysis_manager(builder.subject());
    reordering::transformations::LoopDistribute transformation(loop);
    EXPECT_TRUE(transformation.can_be_applied(builder, analysis_manager));

    // Store element counts before transformation
    size_t initial_loop_count = 1;

    transformation.apply(builder, analysis_manager);

    // Verify transformation created a new loop. New semantics: child_ stays
    // in the original loop in place; siblings before/after move into new
    // loops added before/after. Default constructor uses child_ = at(0), so
    // the only sibling (block2) is moved into a suffix loop added AFTER.
    auto& new_sdfg = builder.subject();
    EXPECT_EQ(new_sdfg.root().size(), 2); // Now we should have 2 loops

    // First loop is the original For (kept) holding block1
    auto first_loop = dyn_cast<structured_control_flow::For*>(&new_sdfg.root().at(0));
    EXPECT_TRUE(first_loop != nullptr);
    EXPECT_EQ(first_loop->root().size(), 1);
    EXPECT_EQ(&first_loop->root().at(0), &block1);

    // Second loop is the new suffix holding block2, sequential like the original
    auto second_loop = dyn_cast<structured_control_flow::For*>(&new_sdfg.root().at(1));
    EXPECT_TRUE(second_loop != nullptr);
    EXPECT_EQ(second_loop->root().size(), 1);
    EXPECT_EQ(&second_loop->root().at(0), &block2);
}

TEST(LoopDistributeTest, KeepsTheUsesOfSwappedPointersTogether) {
    // for t: { for n: dst[n] = src[n]; tmp = src; src = dst; dst = tmp; }
    // Every sweep reads and writes through the pointers of its own iteration: distributing the swap away would leave
    // all sweeps on the first pair of buffers.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar element(types::PrimitiveType::Float);
    types::Pointer pointer(element);
    types::Scalar index(types::PrimitiveType::UInt64);
    builder.add_container("src", pointer, true);
    builder.add_container("dst", pointer, true);
    builder.add_container("tmp", pointer);
    builder.add_container("N", index, true);
    builder.add_container("T", index, true);
    builder.add_container("t", index);
    builder.add_container("n", index);

    auto t = symbolic::symbol("t");
    auto& time =
        builder
            .add_for(root, t, symbolic::Lt(t, symbolic::symbol("T")), symbolic::zero(), symbolic::add(t, symbolic::one()));
    auto n = symbolic::symbol("n");
    auto& sweep = builder.add_for(
        time.root(), n, symbolic::Lt(n, symbolic::symbol("N")), symbolic::zero(), symbolic::add(n, symbolic::one())
    );
    auto& copy = builder.add_block(sweep.root());
    auto& assign = builder.add_tasklet(copy, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(copy, builder.add_access(copy, "src"), assign, "_in", {n}, pointer);
    builder.add_computational_memlet(copy, assign, "_out", builder.add_access(copy, "dst"), {n}, pointer);

    auto& swap = builder.add_block(time.root());
    auto move = [&](const std::string& from, const std::string& to) {
        builder.add_reference_memlet(
            swap, builder.add_access(swap, from), builder.add_access(swap, to), {symbolic::zero()}, pointer
        );
    };
    move("src", "tmp");
    move("dst", "src");
    move("tmp", "dst");

    analysis::AnalysisManager analysis_manager(builder.subject());
    reordering::transformations::LoopDistribute transformation(time);
    EXPECT_FALSE(transformation.can_be_applied(builder, analysis_manager));
}

TEST(LoopDistributeTest, KeepsABufferEachIterationOverwritesWithItsReaders) {
    // for i: { s = copy(a[i*M : i*M + M]); for j2: acc[j2] = acc[j2] + s[j2]; }
    // Every iteration stages its row in s before reading it: distributed, all sums would read the last row.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar element(types::PrimitiveType::Float);
    types::Pointer pointer(element);
    types::Scalar index(types::PrimitiveType::UInt64);
    builder.add_container("a", pointer, true);
    builder.add_container("acc", pointer, true);
    types::Array row(element, symbolic::integer(64));
    builder.add_container("s", row);
    builder.add_container("N", index, true);
    for (auto* name : {"i", "j2"}) {
        builder.add_container(name, index);
    }
    auto M = symbolic::integer(64);
    auto i = symbolic::symbol("i");
    auto& loop =
        builder
            .add_for(root, i, symbolic::Lt(i, symbolic::symbol("N")), symbolic::zero(), symbolic::add(i, symbolic::one()));
    auto add_map = [&](const char* name) -> structured_control_flow::Map& {
        auto j = symbolic::symbol(name);
        return builder.add_map(
            loop.root(),
            j,
            symbolic::Lt(j, M),
            symbolic::zero(),
            symbolic::add(j, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
    };
    auto& copy = builder.add_block(loop.root());
    math::tensor::TensorLayout from({M}, {symbolic::one()}, symbolic::mul(i, M));
    math::tensor::TensorLayout to({M}, {symbolic::one()}, symbolic::zero());
    auto& node = builder.add_library_node<math::tensor::TensorCopyNode>(copy, DebugInfo(), from, to);
    builder.add_computational_memlet(copy, builder.add_access(copy, "a"), node, "X", {}, pointer);
    // The copy writes through the pointer it is given, as Y.
    builder.add_computational_memlet(copy, builder.add_access(copy, "s"), node, "Y", {}, pointer);

    auto& sum = add_map("j2");
    auto j2 = symbolic::symbol("j2");
    auto& update = builder.add_block(sum.root());
    auto& add = builder.add_tasklet(update, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(update, builder.add_access(update, "acc"), add, "_in1", {j2}, pointer);
    builder.add_computational_memlet(update, builder.add_access(update, "s"), add, "_in2", {j2}, row);
    builder.add_computational_memlet(update, add, "_out", builder.add_access(update, "acc"), {j2}, pointer);

    analysis::AnalysisManager analysis_manager(builder.subject());
    reordering::transformations::LoopDistribute transformation(loop);
    EXPECT_FALSE(transformation.can_be_applied(builder, analysis_manager));
}

TEST(LoopDistributeTest, KeepsABufferWrittenThroughAViewWithItsReaders) {
    // for i: { v = &s[0]; copy(a[i*M : i*M + M]) -> v; for j2: acc[j2] = acc[j2] + s[j2]; }
    // The copy writes s through the view v, which LCDA does not relate to s: distributed, all sums would read the
    // last row.
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar element(types::PrimitiveType::Float);
    types::Pointer pointer(element);
    types::Scalar index(types::PrimitiveType::UInt64);
    builder.add_container("a", pointer, true);
    builder.add_container("acc", pointer, true);
    types::Array row(element, symbolic::integer(64));
    builder.add_container("s", row);
    builder.add_container("v", pointer);
    builder.add_container("N", index, true);
    for (auto* name : {"i", "j2"}) {
        builder.add_container(name, index);
    }
    auto M = symbolic::integer(64);
    auto i = symbolic::symbol("i");
    auto& loop =
        builder
            .add_for(root, i, symbolic::Lt(i, symbolic::symbol("N")), symbolic::zero(), symbolic::add(i, symbolic::one()));
    auto& copy = builder.add_block(loop.root());
    auto& view = builder.add_access(copy, "v");
    builder.add_reference_memlet(copy, builder.add_access(copy, "s"), view, {symbolic::zero()}, row);
    math::tensor::TensorLayout from({M}, {symbolic::one()}, symbolic::mul(i, M));
    math::tensor::TensorLayout to({M}, {symbolic::one()}, symbolic::zero());
    auto& node = builder.add_library_node<math::tensor::TensorCopyNode>(copy, DebugInfo(), from, to);
    builder.add_computational_memlet(copy, builder.add_access(copy, "a"), node, "X", {}, pointer);
    builder.add_computational_memlet(copy, view, node, "Y", {}, pointer);

    auto j2 = symbolic::symbol("j2");
    auto& sum = builder.add_map(
        loop.root(),
        j2,
        symbolic::Lt(j2, M),
        symbolic::zero(),
        symbolic::add(j2, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& update = builder.add_block(sum.root());
    auto& add = builder.add_tasklet(update, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(update, builder.add_access(update, "acc"), add, "_in1", {j2}, pointer);
    builder.add_computational_memlet(update, builder.add_access(update, "s"), add, "_in2", {j2}, row);
    builder.add_computational_memlet(update, add, "_out", builder.add_access(update, "acc"), {j2}, pointer);

    analysis::AnalysisManager analysis_manager(builder.subject());
    reordering::transformations::LoopDistribute transformation(loop);
    EXPECT_FALSE(transformation.can_be_applied(builder, analysis_manager));
}

TEST(LoopDistributeTest, StagedArrayMustRemainWithItsReaders) {
    for (bool disjoint_rows : {false, true}) {
        builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
        auto& root = builder.subject().root();
        types::Scalar element(types::PrimitiveType::Float);
        types::Pointer pointer(element);
        types::Scalar index(types::PrimitiveType::UInt64);
        for (auto* name : {"input", "scratch", "output"}) {
            builder.add_container(name, pointer, true);
        }
        for (auto* name : {"i", "j", "k", "l", "m"}) {
            builder.add_container(name, index);
        }

        auto i = symbolic::symbol("i");
        auto& loop = builder.add_for(
            root, i, symbolic::Lt(i, symbolic::integer(3)), symbolic::zero(), symbolic::add(i, symbolic::one())
        );
        auto add_map = [&](structured_control_flow::Sequence& parent,
                           const char* name,
                           int bound) -> structured_control_flow::Map& {
            auto indvar = symbolic::symbol(name);
            return builder.add_map(
                parent,
                indvar,
                symbolic::Lt(indvar, symbolic::integer(bound)),
                symbolic::zero(),
                symbolic::add(indvar, symbolic::one()),
                structured_control_flow::ScheduleType_Sequential::create()
            );
        };
        symbolic::Expression offset = symbolic::zero();
        if (disjoint_rows) {
            offset = symbolic::mul(i, symbolic::integer(24));
        }
        auto& rows = add_map(loop.root(), "j", 6);
        auto& columns = add_map(rows.root(), "k", 4);
        auto write_index =
            symbolic::add(symbolic::mul(symbolic::symbol("j"), symbolic::integer(4)), symbolic::symbol("k"));
        auto& copy = builder.add_block(columns.root());
        auto& copy_tasklet = builder.add_tasklet(copy, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(
            copy,
            builder.add_access(copy, "input"),
            copy_tasklet,
            "_in",
            {symbolic::add(symbolic::mul(i, symbolic::integer(24)), write_index)},
            pointer
        );
        builder.add_computational_memlet(
            copy, copy_tasklet, "_out", builder.add_access(copy, "scratch"), {symbolic::add(offset, write_index)}, pointer
        );
        auto& view_rows = add_map(loop.root(), "l", 3);
        auto& view_columns = add_map(view_rows.root(), "m", 3);
        auto read_index = symbolic::
            add(symbolic::integer(5),
                symbolic::add(symbolic::mul(symbolic::symbol("l"), symbolic::integer(8)), symbolic::symbol("m")));
        auto& use = builder.add_block(view_columns.root());
        auto& use_tasklet = builder.add_tasklet(use, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(
            use, builder.add_access(use, "scratch"), use_tasklet, "_in", {symbolic::add(offset, read_index)}, pointer
        );
        builder.add_computational_memlet(
            use,
            use_tasklet,
            "_out",
            builder.add_access(use, "output"),
            {symbolic::add(symbolic::mul(i, symbolic::integer(24)), read_index)},
            pointer
        );

        analysis::AnalysisManager analysis_manager(builder.subject());
        reordering::transformations::LoopDistribute transformation(loop);
        EXPECT_EQ(transformation.can_be_applied(builder, analysis_manager), disjoint_rows);
    }
}

TEST(LoopDistributeTest, PiecesMayEachUseATemporaryOfTheirOwn) {
    // for i < 3: { map j < 4: s = in[4i + j]; a[4i + j] = s;  map k < 4: (s = in[4i + k];) b[4i + k] = s }: a piece
    // that writes s before reading it reads its own value, so the pieces distribute; one that only reads s reads the
    // other piece's, which distribution would leave at its last iteration's.
    for (bool own : {true, false}) {
        builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
        auto& root = builder.subject().root();
        types::Scalar element(types::PrimitiveType::Float);
        types::Pointer pointer(element);
        types::Scalar index(types::PrimitiveType::UInt64);
        for (auto* name : {"in", "a", "b"}) {
            builder.add_container(name, pointer, true);
        }
        builder.add_container("s", element);
        for (auto* name : {"i", "j", "k"}) {
            builder.add_container(name, index);
        }
        auto i = symbolic::symbol("i");
        auto& loop = builder.add_for(
            root, i, symbolic::Lt(i, symbolic::integer(3)), symbolic::zero(), symbolic::add(i, symbolic::one())
        );
        auto piece = [&](const char* counter, bool writes, const char* out) {
            auto v = symbolic::symbol(counter);
            auto& map = builder.add_map(
                loop.root(),
                v,
                symbolic::Lt(v, symbolic::integer(4)),
                symbolic::zero(),
                symbolic::add(v, symbolic::one()),
                structured_control_flow::ScheduleType_Sequential::create()
            );
            auto at = symbolic::add(symbolic::mul(i, symbolic::integer(4)), v);
            auto& block = builder.add_block(map.root());
            if (writes) {
                auto& load = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
                builder.add_computational_memlet(block, builder.add_access(block, "in"), load, "_in", {at}, pointer);
                builder.add_computational_memlet(block, load, "_out", builder.add_access(block, "s"), {}, element);
            }
            auto& store = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
            builder.add_computational_memlet(block, builder.add_access(block, "s"), store, "_in", {}, element);
            builder.add_computational_memlet(block, store, "_out", builder.add_access(block, out), {at}, pointer);
        };
        piece("j", true, "a");
        piece("k", own, "b");

        analysis::AnalysisManager analysis_manager(builder.subject());
        reordering::transformations::LoopDistribute transformation(loop);
        EXPECT_EQ(transformation.can_be_applied(builder, analysis_manager), own) << own;
    }
}

TEST(LoopDistributeTest, MapPiecesKeepSchedule) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer desc(base_desc);
    types::Pointer opaque_desc;
    builder.add_container("A", opaque_desc, true);
    builder.add_container("B", opaque_desc, true);
    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);

    auto indvar = symbolic::symbol("i");
    auto schedule = structured_control_flow::ScheduleType_Sequential::create();
    structured_control_flow::ScheduleType_Vectorize::set(schedule);
    auto& loop = builder.add_map(
        root,
        indvar,
        symbolic::Lt(indvar, symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(indvar, symbolic::integer(1)),
        schedule
    );
    for (auto* container : {"A", "B"}) {
        auto& block = builder.add_block(loop.root());
        auto& in = builder.add_access(block, container);
        auto& out = builder.add_access(block, container);
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, in, tasklet, "_in", {indvar}, desc);
        builder.add_computational_memlet(block, tasklet, "_out", out, {indvar}, desc);
    }

    analysis::AnalysisManager analysis_manager(builder.subject());
    reordering::transformations::LoopDistribute transformation(loop);
    ASSERT_TRUE(transformation.can_be_applied(builder, analysis_manager));
    transformation.apply(builder, analysis_manager);

    ASSERT_EQ(root.size(), 2);
    auto* suffix = dyn_cast<structured_control_flow::Map*>(&root.at(1));
    ASSERT_NE(suffix, nullptr);
    EXPECT_TRUE(structured_control_flow::ScheduleType_Vectorize::is_set(suffix->schedule_type()));
}

TEST(LoopDistributeTest, Serialization) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer desc(base_desc);

    types::Pointer opaque_desc;
    builder.add_container("A", opaque_desc, true);
    builder.add_container("B", opaque_desc, true);

    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);

    // Define loop
    auto bound = symbolic::symbol("N");
    auto indvar = symbolic::symbol("i");
    auto init = symbolic::integer(0);
    auto condition = symbolic::Lt(indvar, bound);
    auto update = symbolic::add(indvar, symbolic::integer(1));

    auto& loop = builder.add_for(root, indvar, condition, init, update);
    auto& body = loop.root();

    // Add two blocks
    auto& block1 = builder.add_block(body);
    auto& A_in = builder.add_access(block1, "A");
    auto& A_out = builder.add_access(block1, "A");
    auto& tasklet1 = builder.add_tasklet(block1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block1, A_in, tasklet1, "_in", {symbolic::symbol("i")}, desc);
    builder.add_computational_memlet(block1, tasklet1, "_out", A_out, {symbolic::symbol("i")}, desc);

    auto& block2 = builder.add_block(body);
    auto& B_in = builder.add_access(block2, "B");
    auto& B_out = builder.add_access(block2, "B");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block2, B_in, tasklet2, "_in", {symbolic::symbol("i")}, desc);
    builder.add_computational_memlet(block2, tasklet2, "_out", B_out, {symbolic::symbol("i")}, desc);

    size_t loop_id = loop.element_id();

    reordering::transformations::LoopDistribute transformation(loop);

    // Test to_json
    nlohmann::json j;
    EXPECT_NO_THROW(transformation.to_json(j));

    // Verify JSON structure
    EXPECT_EQ(j["transformation_type"], "LoopDistribute");
    EXPECT_TRUE(j.contains("subgraph"));
    EXPECT_TRUE(j["subgraph"].contains("0"));
    EXPECT_EQ(j["subgraph"]["0"]["element_id"], loop_id);
    EXPECT_TRUE(j["subgraph"]["0"]["type"] == "for" || j["subgraph"]["0"]["type"] == "map");
}

TEST(LoopDistributeTest, Deserialization) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer desc(base_desc);

    types::Pointer opaque_desc;
    builder.add_container("A", opaque_desc, true);

    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);

    // Define loop
    auto bound = symbolic::symbol("N");
    auto indvar = symbolic::symbol("i");
    auto init = symbolic::integer(0);
    auto condition = symbolic::Lt(indvar, bound);
    auto update = symbolic::add(indvar, symbolic::integer(1));

    auto& loop = builder.add_for(root, indvar, condition, init, update);
    auto& body = loop.root();

    auto& block = builder.add_block(body);
    auto& A_in = builder.add_access(block, "A");
    auto& A_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, A_in, tasklet, "_in", {symbolic::symbol("i")}, desc);
    builder.add_computational_memlet(block, tasklet, "_out", A_out, {symbolic::symbol("i")}, desc);

    size_t loop_id = loop.element_id();

    // Create JSON description
    nlohmann::json j;
    j["transformation_type"] = "LoopDistribute";
    j["subgraph"] = {{"0", {{"element_id", loop_id}, {"type", "for"}}}};

    // Test from_json
    EXPECT_NO_THROW({
        auto deserialized = reordering::transformations::LoopDistribute::from_json(builder, j);
        EXPECT_EQ(deserialized.name(), "LoopDistribute");
    });
}

TEST(LoopDistributeTest, CannotApplySingleChild) {
    builder::StructuredSDFGBuilder builder("sdfg_test", FunctionType_CPU);

    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Add containers
    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer desc(base_desc);

    types::Pointer opaque_desc;
    builder.add_container("A", opaque_desc, true);

    types::Scalar sym_desc(types::PrimitiveType::UInt64);
    builder.add_container("N", sym_desc, true);
    builder.add_container("i", sym_desc);

    // Define loop with only one child
    auto bound = symbolic::symbol("N");
    auto indvar = symbolic::symbol("i");
    auto init = symbolic::integer(0);
    auto condition = symbolic::Lt(indvar, bound);
    auto update = symbolic::add(indvar, symbolic::integer(1));

    auto& loop = builder.add_for(root, indvar, condition, init, update);
    auto& body = loop.root();

    // Add only one computation
    auto& block = builder.add_block(body);
    auto& A_in = builder.add_access(block, "A");
    auto& A_out = builder.add_access(block, "A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, A_in, tasklet, "_in", {symbolic::symbol("i")}, desc);
    builder.add_computational_memlet(block, tasklet, "_out", A_out, {symbolic::symbol("i")}, desc);

    analysis::AnalysisManager analysis_manager(builder.subject());
    reordering::transformations::LoopDistribute transformation(loop);

    // Should not be applicable with only one child
    EXPECT_FALSE(transformation.can_be_applied(builder, analysis_manager));
}
