#include <gtest/gtest.h>

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/data_flow/library_nodes/math/blas/gemm_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/scop/scop.h>
#include <sdfg/symbolic/symbolic.h>
#include <sdfg/types/tensor.h>

#include <isl/map.h>
#include <isl/set.h>
#include <isl/union_map.h>
#include <isl/union_set.h>

using namespace sdfg;

namespace {

scop::MemoryAccess* find_access(const scop::ScopStatement& statement, const std::string& data, scop::AccessType type) {
    for (auto* access : statement.accesses()) {
        if (access->data() == data && access->access_type() == type) {
            return access;
        }
    }
    return nullptr;
}

scop::ScopStatement* find_statement(const scop::Scop& scop, size_t element_id) {
    for (auto* statement : scop.statements()) {
        if (statement->element_id() == element_id) {
            return statement;
        }
    }
    return nullptr;
}

/// Whether @p access relates each instance of @p statement to the elements @p expected relates it to.
testing::AssertionResult
relates(const scop::ScopStatement& statement, const scop::MemoryAccess& access, const std::string& expected) {
    isl_map* expected_map = isl_map_read_from_str(isl_map_get_ctx(access.relation()), expected.c_str());
    if (!expected_map) {
        return testing::AssertionFailure() << "cannot parse " << expected;
    }
    expected_map = isl_map_intersect_domain(expected_map, isl_set_copy(statement.domain()));
    isl_map* actual = isl_map_intersect_domain(isl_map_copy(access.relation()), isl_set_copy(statement.domain()));
    bool equal = isl_map_is_equal(actual, expected_map) == isl_bool_true;
    char* text = isl_map_to_str(actual);
    auto result = equal ? testing::AssertionSuccess() : testing::AssertionFailure() << text << " is not " << expected;
    free(text);
    isl_map_free(actual);
    isl_map_free(expected_map);
    return result;
}

testing::AssertionResult domain_is(const scop::ScopStatement& statement, const std::string& expected) {
    isl_set* expected_set = isl_set_read_from_str(isl_set_get_ctx(statement.domain()), expected.c_str());
    if (!expected_set) {
        return testing::AssertionFailure() << "cannot parse " << expected;
    }
    bool equal = isl_set_is_equal(statement.domain(), expected_set) == isl_bool_true;
    char* text = isl_set_to_str(statement.domain());
    auto result = equal ? testing::AssertionSuccess() : testing::AssertionFailure() << text << " is not " << expected;
    free(text);
    isl_set_free(expected_set);
    return result;
}

/// Whether some instance of @p sink depends on some instance of @p source through @p dependences.
bool depends(isl_union_map* dependences, const scop::ScopStatement& source, const scop::ScopStatement& sink) {
    dependences = isl_union_map_intersect_domain(dependences, isl_union_set_from_set(isl_set_copy(source.domain())));
    dependences = isl_union_map_intersect_range(dependences, isl_union_set_from_set(isl_set_copy(sink.domain())));
    bool result = isl_union_map_is_empty(dependences) == isl_bool_false;
    isl_union_map_free(dependences);
    return result;
}

/// A row-major float GEMM c = a @ b + beta * c in @p block for a (m x k, rows lda apart), b (k x n) and c (m x n).
data_flow::LibraryNode& add_gemm(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Block& block,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t lda,
    const std::string& c,
    const std::string& beta = "0.0"
) {
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer f32_pointer(f32);
    auto& gemm = builder.add_library_node<math::blas::GEMMNode>(
        block,
        DebugInfo(),
        data_flow::ImplementationType_NONE,
        math::blas::BLAS_Precision::s,
        math::blas::BLAS_Layout::RowMajor,
        math::blas::BLAS_Transpose::No,
        math::blas::BLAS_Transpose::No,
        symbolic::integer(m),
        symbolic::integer(n),
        symbolic::integer(k),
        symbolic::integer(lda),
        symbolic::integer(n),
        symbolic::integer(n)
    );
    builder.add_computational_memlet(block, builder.add_access(block, "a"), gemm, "__A", {}, f32_pointer);
    builder.add_computational_memlet(block, builder.add_access(block, "b"), gemm, "__B", {}, f32_pointer);
    builder.add_computational_memlet(block, builder.add_access(block, c), gemm, "__C", {}, f32_pointer);
    builder.add_computational_memlet(block, builder.add_constant(block, "1.0", f32), gemm, "__alpha", {}, f32);
    builder.add_computational_memlet(block, builder.add_constant(block, beta, f32), gemm, "__beta", {}, f32);
    return gemm;
}

/// A block in @p parent storing @p value into @p data[@p index].
data_flow::Tasklet& add_store(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& parent,
    const std::string& data,
    const symbolic::Expression& index,
    const std::string& value
) {
    types::Scalar f32(types::PrimitiveType::Float);
    auto& block = builder.add_block(parent);
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, builder.add_constant(block, value, f32), tasklet, "_in", {});
    builder
        .add_computational_memlet(block, tasklet, "_out", builder.add_access(block, data), {index}, types::Pointer(f32));
    return tasklet;
}

} // namespace

TEST(ScopBuilderTest, LibraryNodesAccessTheFootprintsOfTheirOperands) {
    builder::StructuredSDFGBuilder builder("gemm", FunctionType_CPU);
    types::Pointer f32_pointer{types::Scalar(types::PrimitiveType::Float)};
    for (auto name : {"a", "b", "c"}) {
        builder.add_container(name, f32_pointer, true);
    }
    // The rows of a are 10 elements apart, of which the GEMM reads the first 8.
    auto& gemm = add_gemm(builder, builder.add_block(builder.subject().root()), 4, 6, 8, 10, "c");

    analysis::AnalysisManager analysis_manager(builder.subject());
    scop::ScopBuilder scop_builder(builder.subject(), builder.subject().root());
    auto scop = scop_builder.build(analysis_manager);
    ASSERT_NE(scop, nullptr) << scop_builder.failure_reason();
    ASSERT_EQ(scop->statements().size(), 1);
    auto& statement = *scop->statements().front();
    EXPECT_EQ(statement.element_id(), gemm.element_id());
    auto name = statement.name();

    auto* a = find_access(statement, "a", scop::AccessType::READ);
    ASSERT_NE(a, nullptr);
    EXPECT_TRUE(
        relates(statement, *a, "{ " + name + "[] -> [e] : exists (r, q : 0 <= r < 4 and 0 <= q < 8 and e = 10r + q) }")
    );
    EXPECT_TRUE(a->is_must());
    auto* b = find_access(statement, "b", scop::AccessType::READ);
    ASSERT_NE(b, nullptr);
    EXPECT_TRUE(relates(statement, *b, "{ " + name + "[] -> [e] : 0 <= e < 48 }"));
    EXPECT_TRUE(b->is_must());
    auto* c = find_access(statement, "c", scop::AccessType::WRITE);
    ASSERT_NE(c, nullptr);
    EXPECT_TRUE(relates(statement, *c, "{ " + name + "[] -> [e] : 0 <= e < 24 }"));
    EXPECT_TRUE(c->is_must());
    EXPECT_EQ(find_access(statement, "c", scop::AccessType::READ), nullptr);
}

TEST(ScopBuilderTest, AccumulatingLibraryNodesReadTheirOutput) {
    builder::StructuredSDFGBuilder builder("gemm", FunctionType_CPU);
    types::Pointer f32_pointer{types::Scalar(types::PrimitiveType::Float)};
    for (auto name : {"a", "b", "c"}) {
        builder.add_container(name, f32_pointer, true);
    }
    auto& root = builder.subject().root();
    auto& first = add_gemm(builder, builder.add_block(root), 4, 6, 8, 8, "c");
    auto& second = add_gemm(builder, builder.add_block(root), 4, 6, 8, 8, "c", "1.0");

    analysis::AnalysisManager analysis_manager(builder.subject());
    scop::ScopBuilder scop_builder(builder.subject(), root);
    auto scop = scop_builder.build(analysis_manager);
    ASSERT_NE(scop, nullptr) << scop_builder.failure_reason();
    auto* overwrite = find_statement(*scop, first.element_id());
    auto* accumulate = find_statement(*scop, second.element_id());
    ASSERT_NE(overwrite, nullptr);
    ASSERT_NE(accumulate, nullptr);

    auto* c = find_access(*accumulate, "c", scop::AccessType::READ);
    ASSERT_NE(c, nullptr);
    EXPECT_TRUE(relates(*accumulate, *c, "{ " + accumulate->name() + "[] -> [e] : 0 <= e < 24 }"));
    EXPECT_TRUE(c->is_must());

    scop::Dependences dependences(*scop);
    EXPECT_TRUE(depends(dependences.dependences(scop::Dependences::TYPE_RAW), *overwrite, *accumulate));
}

TEST(ScopBuilderTest, AllocationAndReleaseOrderTheAccessesToTheirMemory) {
    builder::StructuredSDFGBuilder builder("returned_gemm", FunctionType_CPU);
    types::Pointer f32_pointer{types::Scalar(types::PrimitiveType::Float)};
    for (auto name : {"a", "b", "c"}) {
        builder.add_container(name, f32_pointer, true);
    }
    builder.add_container("tmp", f32_pointer);
    builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
    auto& root = builder.subject().root();

    // tmp = malloc(...); tmp = a @ b; for i: c[i] = tmp[i]; free(tmp); return
    auto& allocation = builder.add_block(root);
    auto& malloc_node = builder.add_library_node<stdlib::MallocNode>(allocation, DebugInfo(), symbolic::integer(96));
    builder
        .add_computational_memlet(allocation, malloc_node, "_ret", builder.add_access(allocation, "tmp"), {}, f32_pointer);

    auto& gemm = add_gemm(builder, builder.add_block(root), 4, 6, 8, 8, "tmp");

    auto i = symbolic::symbol("i");
    auto& loop =
        builder
            .add_for(root, i, symbolic::Lt(i, symbolic::integer(24)), symbolic::zero(), symbolic::add(i, symbolic::one()));
    auto& copy = builder.add_block(loop.root());
    auto& assign = builder.add_tasklet(copy, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(copy, builder.add_access(copy, "tmp"), assign, "_in", {i}, f32_pointer);
    builder.add_computational_memlet(copy, assign, "_out", builder.add_access(copy, "c"), {i}, f32_pointer);

    auto& release = builder.add_block(root);
    auto& free_node = builder.add_library_node<stdlib::FreeNode>(release, DebugInfo());
    builder.add_computational_memlet(release, builder.add_access(release, "tmp"), free_node, "_ptr", {}, f32_pointer);
    builder.add_return(root, "");

    analysis::AnalysisManager analysis_manager(builder.subject());
    scop::ScopBuilder scop_builder(builder.subject(), root);
    auto scop = scop_builder.build(analysis_manager);
    ASSERT_NE(scop, nullptr) << scop_builder.failure_reason();
    ASSERT_EQ(scop->statements().size(), 4);
    auto* allocate = find_statement(*scop, malloc_node.element_id());
    auto* multiply = find_statement(*scop, gemm.element_id());
    auto* move = find_statement(*scop, assign.element_id());
    auto* deallocate = find_statement(*scop, free_node.element_id());
    ASSERT_TRUE(allocate && multiply && move && deallocate);

    // The copy reads tmp as the elements the GEMM writes, in the flat space of the library node's footprint.
    auto* read = find_access(*move, "tmp", scop::AccessType::READ);
    ASSERT_NE(read, nullptr);
    EXPECT_TRUE(relates(*move, *read, "{ " + move->name() + "[i] -> [i] }"));

    scop::Dependences dependences(*scop);
    EXPECT_TRUE(depends(dependences.dependences(scop::Dependences::TYPE_WAW), *allocate, *multiply));
    EXPECT_TRUE(depends(dependences.dependences(scop::Dependences::TYPE_RAW), *multiply, *move));
    EXPECT_TRUE(depends(dependences.dependences(scop::Dependences::TYPE_WAR), *move, *deallocate));
    EXPECT_FALSE(depends(dependences.dependences(scop::Dependences::TYPE_RAW), *move, *multiply));
}

TEST(ScopBuilderTest, AllocatedMemoryIsDelinearizedLikeAnyOther) {
    builder::StructuredSDFGBuilder builder("allocated", FunctionType_CPU);
    types::Pointer f32_pointer{types::Scalar(types::PrimitiveType::Float)};
    builder.add_container("out", f32_pointer, true);
    builder.add_container("tmp", f32_pointer);
    for (auto name : {"i", "j"}) {
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
    }
    auto& root = builder.subject().root();
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto element = symbolic::add(symbolic::mul(symbolic::integer(8), i), j);
    auto rows_and_columns = [&]() -> structured_control_flow::Sequence& {
        auto& rows = builder.add_for(
            root, i, symbolic::Lt(i, symbolic::integer(4)), symbolic::zero(), symbolic::add(i, symbolic::one())
        );
        return builder
            .add_for(
                rows.root(),
                j,
                symbolic::Lt(j, symbolic::integer(8)),
                symbolic::zero(),
                symbolic::add(j, symbolic::one())
            )
            .root();
    };

    // tmp = malloc(...); tmp[8*i + j] = 1; out[8*i + j] = tmp[8*i + j]; free(tmp)
    auto& allocation = builder.add_block(root);
    auto& malloc_node = builder.add_library_node<stdlib::MallocNode>(allocation, DebugInfo(), symbolic::integer(128));
    builder
        .add_computational_memlet(allocation, malloc_node, "_ret", builder.add_access(allocation, "tmp"), {}, f32_pointer);
    auto& fill = add_store(builder, rows_and_columns(), "tmp", element, "1.0");
    auto& copy = builder.add_block(rows_and_columns());
    auto& assign = builder.add_tasklet(copy, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(copy, builder.add_access(copy, "tmp"), assign, "_in", {element}, f32_pointer);
    builder.add_computational_memlet(copy, assign, "_out", builder.add_access(copy, "out"), {element}, f32_pointer);
    auto& release = builder.add_block(root);
    auto& free_node = builder.add_library_node<stdlib::FreeNode>(release, DebugInfo());
    builder.add_computational_memlet(release, builder.add_access(release, "tmp"), free_node, "_ptr", {}, f32_pointer);

    analysis::AnalysisManager analysis_manager(builder.subject());
    scop::ScopBuilder scop_builder(builder.subject(), root);
    auto scop = scop_builder.build(analysis_manager);
    ASSERT_NE(scop, nullptr) << scop_builder.failure_reason();
    auto* allocate = find_statement(*scop, malloc_node.element_id());
    auto* store = find_statement(*scop, fill.element_id());
    auto* move = find_statement(*scop, assign.element_id());
    auto* deallocate = find_statement(*scop, free_node.element_id());
    ASSERT_TRUE(allocate && store && move && deallocate);

    // Allocating and freeing touch no element in particular, so tmp is a 4x8 array like out.
    auto* read = find_access(*move, "tmp", scop::AccessType::READ);
    ASSERT_NE(read, nullptr);
    EXPECT_TRUE(relates(*move, *read, "{ " + move->name() + "[i, j] -> [i, j] }"));
    auto* allocated = find_access(*allocate, "tmp", scop::AccessType::WRITE);
    ASSERT_NE(allocated, nullptr);
    EXPECT_EQ(isl_map_dim(allocated->relation(), isl_dim_out), 2);

    scop::Dependences dependences(*scop);
    EXPECT_TRUE(depends(dependences.dependences(scop::Dependences::TYPE_WAW), *allocate, *store));
    EXPECT_TRUE(depends(dependences.dependences(scop::Dependences::TYPE_RAW), *store, *move));
    EXPECT_TRUE(depends(dependences.dependences(scop::Dependences::TYPE_WAR), *move, *deallocate));
}

TEST(ScopBuilderTest, ContainersDelinearizedDifferentlyStayFlat) {
    // s[i] = 1 for i < 8; out[4*c + r] = s[4*c + r] for c < 2, r < 4: the second access splits into [c, r].
    builder::StructuredSDFGBuilder builder("split", FunctionType_CPU);
    types::Pointer f32_pointer{types::Scalar(types::PrimitiveType::Float)};
    builder.add_container("out", f32_pointer, true);
    builder.add_container("s", f32_pointer);
    for (auto name : {"i", "c", "r"}) {
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
    }
    auto& root = builder.subject().root();
    auto i = symbolic::symbol("i");
    auto c = symbolic::symbol("c");
    auto r = symbolic::symbol("r");
    auto& fill_loop =
        builder
            .add_for(root, i, symbolic::Lt(i, symbolic::integer(8)), symbolic::zero(), symbolic::add(i, symbolic::one()));
    auto& fill = add_store(builder, fill_loop.root(), "s", i, "1.0");
    auto& cores =
        builder
            .add_for(root, c, symbolic::Lt(c, symbolic::integer(2)), symbolic::zero(), symbolic::add(c, symbolic::one()));
    auto& rows = builder.add_for(
        cores.root(), r, symbolic::Lt(r, symbolic::integer(4)), symbolic::zero(), symbolic::add(r, symbolic::one())
    );
    auto element = symbolic::add(symbolic::mul(symbolic::integer(4), c), r);
    auto& copy = builder.add_block(rows.root());
    auto& assign = builder.add_tasklet(copy, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(copy, builder.add_access(copy, "s"), assign, "_in", {element}, f32_pointer);
    builder.add_computational_memlet(copy, assign, "_out", builder.add_access(copy, "out"), {element}, f32_pointer);

    analysis::AnalysisManager analysis_manager(builder.subject());
    scop::ScopBuilder scop_builder(builder.subject(), root);
    auto scop = scop_builder.build(analysis_manager);
    ASSERT_NE(scop, nullptr) << scop_builder.failure_reason();
    auto* store = find_statement(*scop, fill.element_id());
    auto* move = find_statement(*scop, assign.element_id());
    ASSERT_TRUE(store && move);
    auto* read = find_access(*move, "s", scop::AccessType::READ);
    ASSERT_NE(read, nullptr);
    EXPECT_TRUE(relates(*move, *read, "{ " + move->name() + "[c, r] -> [4c + r] }"));
    auto* written = find_access(*move, "out", scop::AccessType::WRITE);
    ASSERT_NE(written, nullptr);
    EXPECT_TRUE(relates(*move, *written, "{ " + move->name() + "[c, r] -> [c, r] }"));
}

TEST(ScopBuilderTest, ViewsOfFlatContainersResolveToTheirElements) {
    // s[i] = 1 for i < 8; out[2*r + c] = s viewed as a column-major 4 x 2 tensor at [r, c], as the expansion of a
    // transposing copy reads it. The view addresses s in two dimensions where its store does in one, so s stays flat,
    // and the view resolves to the element it addresses.
    builder::StructuredSDFGBuilder builder("view", FunctionType_CPU);
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer f32_pointer(f32);
    builder.add_container("out", f32_pointer, true);
    builder.add_container("s", f32_pointer);
    for (auto name : {"i", "c", "r"}) {
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
    }
    auto& root = builder.subject().root();
    auto i = symbolic::symbol("i");
    auto c = symbolic::symbol("c");
    auto r = symbolic::symbol("r");
    auto& fill_loop =
        builder
            .add_for(root, i, symbolic::Lt(i, symbolic::integer(8)), symbolic::zero(), symbolic::add(i, symbolic::one()));
    add_store(builder, fill_loop.root(), "s", i, "1.0");
    auto& cores =
        builder
            .add_for(root, c, symbolic::Lt(c, symbolic::integer(2)), symbolic::zero(), symbolic::add(c, symbolic::one()));
    auto& rows = builder.add_for(
        cores.root(), r, symbolic::Lt(r, symbolic::integer(4)), symbolic::zero(), symbolic::add(r, symbolic::one())
    );
    auto& copy = builder.add_block(rows.root());
    auto& assign = builder.add_tasklet(copy, data_flow::TaskletCode::assign, "_out", {"_in"});
    types::Tensor view(
        f32,
        math::tensor::TensorLayout(
            {symbolic::integer(4), symbolic::integer(2)}, {symbolic::one(), symbolic::integer(4)}, symbolic::zero()
        )
    );
    builder.add_computational_memlet(copy, builder.add_access(copy, "s"), assign, "_in", {r, c}, view);
    auto element = symbolic::add(symbolic::mul(symbolic::integer(2), r), c);
    builder.add_computational_memlet(copy, assign, "_out", builder.add_access(copy, "out"), {element}, f32_pointer);

    analysis::AnalysisManager analysis_manager(builder.subject());
    scop::ScopBuilder scop_builder(builder.subject(), root);
    auto scop = scop_builder.build(analysis_manager);
    ASSERT_NE(scop, nullptr) << scop_builder.failure_reason();
    auto* move = find_statement(*scop, assign.element_id());
    ASSERT_NE(move, nullptr);
    auto* read = find_access(*move, "s", scop::AccessType::READ);
    ASSERT_NE(read, nullptr);
    EXPECT_TRUE(relates(*move, *read, "{ " + move->name() + "[c, r] -> [4c + r] }"));
}

TEST(ScopBuilderTest, BranchConditionsRestrictTheDomains) {
    builder::StructuredSDFGBuilder builder("branches", FunctionType_CPU);
    builder.add_container("A", types::Pointer(types::Scalar(types::PrimitiveType::Float)), true);
    builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(10)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one())
    );

    // if (i < 4) A[i] = 0 else A[i] = 1
    auto& if_else = builder.add_if_else(loop.root());
    auto& then_store =
        add_store(builder, builder.add_case(if_else, symbolic::Lt(i, symbolic::integer(4))), "A", i, "0.0");
    auto& else_store = add_store(builder, builder.add_case(if_else, symbolic::__true__()), "A", i, "1.0");

    analysis::AnalysisManager analysis_manager(builder.subject());
    scop::ScopBuilder scop_builder(builder.subject(), loop);
    auto scop = scop_builder.build(analysis_manager);
    ASSERT_NE(scop, nullptr) << scop_builder.failure_reason();
    auto* then_statement = find_statement(*scop, then_store.element_id());
    auto* else_statement = find_statement(*scop, else_store.element_id());
    ASSERT_TRUE(then_statement && else_statement);
    EXPECT_TRUE(domain_is(*then_statement, "{ " + then_statement->name() + "[i] : 0 <= i < 4 }"));
    EXPECT_TRUE(domain_is(*else_statement, "{ " + else_statement->name() + "[i] : 4 <= i < 10 }"));
    EXPECT_TRUE(find_access(*then_statement, "A", scop::AccessType::WRITE)->is_must());

    scop::Dependences dependences(*scop);
    EXPECT_TRUE(dependences.dependencies(loop).empty());
}

TEST(ScopBuilderTest, ConditionsOnComputedScalarsMakeTheBranchesMayExecute) {
    builder::StructuredSDFGBuilder builder("data_dependent_branch", FunctionType_CPU);
    types::Scalar index(types::PrimitiveType::Int64);
    builder.add_container("A", types::Pointer(index), true);
    builder.add_container("B", types::Pointer(types::Scalar(types::PrimitiveType::Float)), true);
    builder.add_container("i", index);
    builder.add_container("k", index);
    auto i = symbolic::symbol("i");
    auto k = symbolic::symbol("k");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(10)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one())
    );

    // k = A[i]; if (k == 0) B[i] = 0
    auto& load_block = builder.add_block(loop.root());
    auto& load = builder.add_tasklet(load_block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        load_block, builder.add_access(load_block, "A"), load, "_in", {i}, types::Pointer(index)
    );
    builder.add_computational_memlet(load_block, load, "_out", builder.add_access(load_block, "k"), {});
    auto& if_else = builder.add_if_else(loop.root());
    auto& store = add_store(builder, builder.add_case(if_else, symbolic::Eq(k, symbolic::zero())), "B", i, "0.0");

    analysis::AnalysisManager analysis_manager(builder.subject());
    scop::ScopBuilder scop_builder(builder.subject(), loop);
    auto scop = scop_builder.build(analysis_manager);
    ASSERT_NE(scop, nullptr) << scop_builder.failure_reason();
    auto* loading = find_statement(*scop, load.element_id());
    auto* storing = find_statement(*scop, store.element_id());
    ASSERT_TRUE(loading && storing);

    // The store may run in every iteration, may write B[i], and reads the condition.
    EXPECT_TRUE(domain_is(*storing, "{ " + storing->name() + "[i] : 0 <= i < 10 }"));
    EXPECT_FALSE(find_access(*storing, "B", scop::AccessType::WRITE)->is_must());
    ASSERT_NE(find_access(*storing, "k", scop::AccessType::READ), nullptr);

    scop::Dependences dependences(*scop);
    EXPECT_TRUE(depends(dependences.dependences(scop::Dependences::TYPE_RAW), *loading, *storing));
}

TEST(ScopBuilderTest, TilesWithPartialTilesAndIntegerDivisionsAreQuasiAffine) {
    builder::StructuredSDFGBuilder builder("tiles", FunctionType_CPU);
    types::Pointer f32_pointer{types::Scalar(types::PrimitiveType::Float)};
    builder.add_container("A", f32_pointer, true);
    builder.add_container("B", f32_pointer, true);
    types::Scalar index(types::PrimitiveType::Int64);
    builder.add_container("t", index);
    builder.add_container("i", index);
    auto t = symbolic::symbol("t");
    auto i = symbolic::symbol("i");

    // for t in [0, 100) step 32: for i in [t, min(t + 32, 100)): B[i] = A[i / 4]
    auto& tiles = builder.add_for(
        builder.subject().root(),
        t,
        symbolic::Lt(t, symbolic::integer(100)),
        symbolic::zero(),
        symbolic::add(t, symbolic::integer(32))
    );
    auto& elements = builder.add_for(
        tiles.root(),
        i,
        symbolic::Lt(i, symbolic::min(symbolic::add(t, symbolic::integer(32)), symbolic::integer(100))),
        t,
        symbolic::add(i, symbolic::one())
    );
    auto& block = builder.add_block(elements.root());
    auto& assign = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        block, builder.add_access(block, "A"), assign, "_in", {symbolic::div(i, symbolic::integer(4))}, f32_pointer
    );
    builder.add_computational_memlet(block, assign, "_out", builder.add_access(block, "B"), {i}, f32_pointer);

    analysis::AnalysisManager analysis_manager(builder.subject());
    scop::ScopBuilder scop_builder(builder.subject(), tiles);
    auto scop = scop_builder.build(analysis_manager);
    ASSERT_NE(scop, nullptr) << scop_builder.failure_reason();
    ASSERT_EQ(scop->statements().size(), 1);
    auto& statement = *scop->statements().front();
    auto name = statement.name();
    EXPECT_TRUE(domain_is(
        statement, "{ " + name + "[t, i] : exists (q : t = 32q and 0 <= t < 100 and t <= i < 100 and i < t + 32) }"
    ));
    auto* read = find_access(statement, "A", scop::AccessType::READ);
    ASSERT_NE(read, nullptr);
    EXPECT_TRUE(relates(statement, *read, "{ " + name + "[t, i] -> [e] : 4e <= i < 4e + 4 }"));
}

TEST(ScopBuilderTest, RejectsParametersTheRegionComputes) {
    builder::StructuredSDFGBuilder builder("computed_bound", FunctionType_CPU);
    types::Scalar index(types::PrimitiveType::Int64);
    builder.add_container("A", types::Pointer(types::Scalar(types::PrimitiveType::Float)), true);
    builder.add_container("i", index);
    builder.add_container("n", index);
    auto i = symbolic::symbol("i");
    auto n = symbolic::symbol("n");
    auto& root = builder.subject().root();

    // n = 10; for i in [0, n): A[i] = 0
    builder.add_assignments(root, {{n, symbolic::integer(10)}});
    auto& loop = builder.add_for(root, i, symbolic::Lt(i, n), symbolic::zero(), symbolic::add(i, symbolic::one()));
    add_store(builder, loop.root(), "A", i, "0.0");

    analysis::AnalysisManager analysis_manager(builder.subject());
    scop::ScopBuilder scop_builder(builder.subject(), root);
    EXPECT_EQ(scop_builder.build(analysis_manager), nullptr);
    EXPECT_EQ(scop_builder.failure_reason(), "Parameter n is computed within the region.");
}
