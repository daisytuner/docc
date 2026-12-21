#include <gtest/gtest.h>

#include <sdfg/analysis/analysis.h>
#include <sdfg/analysis/loop_analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/data_flow/library_nodes/math/cmath/cmath_node.h>
#include <sdfg/scop/scop.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <sdfg/symbolic/symbolic.h>
#include <sdfg/visualizer/dot_visualizer.h>

#include <isl/ctx.h>
#include <isl/point.h>
#include <isl/set.h>
#include <isl/val.h>

#include <filesystem>
#include <iostream>

using namespace sdfg;

void check_domain(isl_set* domain, int expected_dim, const std::vector<std::string>& expected_names) {
    ASSERT_NE(domain, nullptr);
    ASSERT_EQ(isl_set_dim(domain, isl_dim_set), expected_dim);
    for (int i = 0; i < expected_dim; ++i) {
        const char* dim_name = isl_set_get_dim_name(domain, isl_dim_set, i);
        ASSERT_STREQ(dim_name, expected_names[i].c_str());
    }
}

TEST(ScopKernelsTest, GEMV) {
    builder::StructuredSDFGBuilder builder("gemv_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    auto i_sym = symbolic::symbol("i");
    auto j_sym = symbolic::symbol("j");
    auto m_sym = symbolic::symbol("M");
    auto n_sym = symbolic::symbol("N");

    auto A_extent = symbolic::mul(m_sym, n_sym);

    types::Scalar float_t(types::PrimitiveType::Float);
    types::Scalar index_t(types::PrimitiveType::Int64);
    types::Array matrix_t(float_t, A_extent);
    types::Array x_t(float_t, n_sym);
    types::Array y_t(float_t, m_sym);
    types::Pointer matrix_ptr(matrix_t);
    types::Pointer x_ptr(x_t);
    types::Pointer y_ptr(y_t);

    builder.add_container("A", matrix_ptr, true);
    builder.add_container("x", x_ptr, true);
    builder.add_container("y", y_ptr, true);

    builder.add_container("i", index_t);
    builder.add_container("j", index_t);

    auto& outer_loop = builder.add_for(
        root, i_sym, symbolic::Lt(i_sym, m_sym), symbolic::integer(0), symbolic::add(i_sym, symbolic::integer(1))
    );


    auto& inner_loop = builder.add_for(
        outer_loop.root(),
        j_sym,
        symbolic::Lt(j_sym, n_sym),
        symbolic::integer(0),
        symbolic::add(j_sym, symbolic::integer(1))
    );

    // Add body
    auto& block = builder.add_block(inner_loop.root());

    // Add tasklet
    auto& A = builder.add_access(block, "A");
    auto& x = builder.add_access(block, "x");
    auto& y_in = builder.add_access(block, "y");
    auto& y_out = builder.add_access(block, "y");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::fp_fma, "_out", {"_in1", "_in2", "_in3"});

    builder.add_computational_memlet(
        block, A, tasklet, "_in1", {symbolic::add(j_sym, symbolic::mul(i_sym, n_sym))}, matrix_ptr
    );
    builder.add_computational_memlet(block, x, tasklet, "_in2", {j_sym}, x_ptr);
    builder.add_computational_memlet(block, y_in, tasklet, "_in3", {i_sym}, y_ptr);
    builder.add_computational_memlet(block, tasklet, "_out", y_out, {i_sym}, y_ptr);

    // Run Analysis
    analysis::AnalysisManager am(sdfg);

    scop::ScopBuilder scop_builder(sdfg, root);
    auto scop = scop_builder.build(am);
    ASSERT_NE(scop, nullptr);

    // Check that there is one statement
    auto statements = scop->statements();
    ASSERT_EQ(statements.size(), 1);

    auto* stmt = statements[0];
    isl_set* domain = stmt->domain();
    check_domain(domain, 2, {"i", "j"});

    // Verify memory accesses
    auto reads = stmt->reads();
    ASSERT_EQ(reads.size(), 3);
    std::map<std::string, std::string> read_map;
    for (auto& r : reads) {
        ASSERT_EQ(r->access_type(), scop::AccessType::READ);
        char* relation_cstr = isl_map_to_str(r->relation());
        std::string relation = relation_cstr;
        free(relation_cstr);
        read_map[r->data()] = relation;
    }
    ASSERT_EQ(read_map["A"], "[M, N] -> { " + stmt->name() + "[i, j] -> [i, j] }");
    ASSERT_EQ(read_map["x"], "[M, N] -> { " + stmt->name() + "[i, j] -> [j] }");
    ASSERT_EQ(read_map["y"], "[M, N] -> { " + stmt->name() + "[i, j] -> [i] }");

    auto writes = stmt->writes();
    ASSERT_EQ(writes.size(), 1);
    auto write_access = *writes.begin();
    ASSERT_EQ(write_access->data(), "y");
    ASSERT_EQ(write_access->access_type(), scop::AccessType::WRITE);
    char* write_relation_cstr = isl_map_to_str(write_access->relation());
    std::string write_relation = write_relation_cstr;
    ASSERT_EQ(write_relation, "[M, N] -> { " + stmt->name() + "[i, j] -> [i] }");
    free(write_relation_cstr);

    // Verify Schedule
    isl_union_map* schedule = scop->schedule();
    ASSERT_TRUE(schedule != nullptr);
    std::string expected_str = "{ " + stmt->name() + "[i, j] -> [i, j] }";
    isl_union_map* expected = isl_union_map_read_from_str(scop->ctx(), expected_str.c_str());
    ASSERT_TRUE(isl_union_map_is_equal(schedule, expected) == isl_bool_true);
    isl_union_map_free(expected);

    ASSERT_TRUE(isl_union_map_is_injective(schedule) == isl_bool_true);

    // Verify AST
    std::string ast = scop->ast();
    ASSERT_TRUE(ast.find("for (int c0 = 0; c0 < M; c0 += 1)") != std::string::npos);
    ASSERT_TRUE(ast.find("for (int c1 = 0; c1 < N; c1 += 1)") != std::string::npos);

    // Verify dependences
    scop::Dependences deps(*scop);
    ASSERT_TRUE(deps.has_valid_dependences());
    ASSERT_TRUE(deps.is_valid(*scop, scop->schedule_tree()));

    // y[i] is a distinct cell per i, and A/x are read-only.
    ASSERT_EQ(deps.dependencies(outer_loop).size(), 0);

    // y[i] is accumulated across j.
    auto inner_deps = deps.dependencies(inner_loop);
    ASSERT_EQ(inner_deps.count("y"), 1);
    ASSERT_EQ(inner_deps.at("y"), reordering::LoopCarriedDependency::LOOP_CARRIED_DEPENDENCY_READ_WRITE);
}

TEST(ScopKernelsTest, Softmax) {
    builder::StructuredSDFGBuilder builder("softmax_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    auto i_sym = symbolic::symbol("i");
    auto j_sym = symbolic::symbol("j");
    auto k_sym = symbolic::symbol("k");
    auto m_sym = symbolic::symbol("M");
    auto n_sym = symbolic::symbol("N");

    auto A_extent = symbolic::mul(m_sym, n_sym);

    types::Scalar float_t(types::PrimitiveType::Float);
    types::Scalar index_t(types::PrimitiveType::Int64);
    types::Array matrix_t(float_t, A_extent);
    types::Pointer matrix_ptr(matrix_t);
    // Privatized per column of the outer map.
    types::Array exp_sum_t(float_t, n_sym);

    // Taking a matrix as input and computing softmax for each column
    builder.add_container("A", matrix_ptr, true);
    builder.add_container("B", matrix_ptr, true);

    builder.add_container("i", index_t);
    builder.add_container("j", index_t);
    builder.add_container("k", index_t);
    builder.add_container("exp_sum", exp_sum_t);

    auto& outer_loop = builder.add_map(
        root,
        i_sym,
        symbolic::Lt(i_sym, n_sym),
        symbolic::integer(0),
        symbolic::add(i_sym, symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& outer_block = builder.add_block(outer_loop.root());

    // Initialize sum to 0
    auto& exp_sum = builder.add_access(outer_block, "exp_sum");
    auto& const_0 = builder.add_constant(outer_block, "0.0", float_t);
    auto& assign_0_tasklet = builder.add_tasklet(outer_block, data_flow::TaskletCode::assign, "_out1", {"_in1"});
    builder.add_computational_memlet(outer_block, const_0, assign_0_tasklet, "_in1", {}, float_t);
    builder.add_computational_memlet(outer_block, assign_0_tasklet, "_out1", exp_sum, {i_sym}, exp_sum_t);


    auto& inner_loop = builder.add_for(
        outer_loop.root(),
        j_sym,
        symbolic::Lt(j_sym, m_sym),
        symbolic::integer(0),
        symbolic::add(j_sym, symbolic::integer(1))
    );

    auto& inner_block = builder.add_block(inner_loop.root());

    // Add tasklet
    auto& exp_sum_inner_in = builder.add_access(inner_block, "exp_sum");
    auto& exp_sum_inner_out = builder.add_access(inner_block, "exp_sum");
    auto& A = builder.add_access(inner_block, "A");
    auto& B_out = builder.add_access(inner_block, "B");
    // auto& B_in = builder.add_access(inner_block, "B");

    // Compute exp for the current element of the matrix and store it in B[j, i]
    auto& exp_node = builder.add_library_node<
        math::cmath::CMathNode>(inner_block, DebugInfo(), math::cmath::CMathFunction::exp, types::PrimitiveType::Float);

    builder.add_computational_memlet(
        inner_block, A, exp_node, "_in1", {symbolic::add(i_sym, symbolic::mul(j_sym, n_sym))}, matrix_ptr
    );
    builder.add_computational_memlet(
        inner_block, exp_node, "_out", B_out, {symbolic::add(i_sym, symbolic::mul(j_sym, n_sym))}, matrix_ptr
    );


    // Summing up column elements
    auto& tasklet = builder.add_tasklet(inner_block, data_flow::TaskletCode::fp_add, "_out2", {"_in2", "_in3"});

    builder.add_computational_memlet(
        inner_block, B_out, tasklet, "_in2", {symbolic::add(i_sym, symbolic::mul(j_sym, n_sym))}, matrix_ptr
    );
    builder.add_computational_memlet(inner_block, exp_sum_inner_in, tasklet, "_in3", {i_sym}, exp_sum_t);
    builder.add_computational_memlet(inner_block, tasklet, "_out2", exp_sum_inner_out, {i_sym}, exp_sum_t);

    auto& inner_loop2 = builder.add_for(
        outer_loop.root(),
        k_sym,
        symbolic::Lt(k_sym, m_sym),
        symbolic::integer(0),
        symbolic::add(k_sym, symbolic::integer(1))
    );
    auto& inner_block2 = builder.add_block(inner_loop2.root());

    auto& exp_sum_inner_in2 = builder.add_access(inner_block2, "exp_sum");
    auto& B_in2 = builder.add_access(inner_block2, "B");
    auto& B_out2 = builder.add_access(inner_block2, "B");

    auto& tasklet2 = builder.add_tasklet(inner_block2, data_flow::TaskletCode::fp_div, "_out3", {"_in4", "_in5"});
    builder.add_computational_memlet(
        inner_block2, B_in2, tasklet2, "_in4", {symbolic::add(i_sym, symbolic::mul(k_sym, n_sym))}, matrix_ptr
    );
    builder.add_computational_memlet(inner_block2, exp_sum_inner_in2, tasklet2, "_in5", {i_sym}, exp_sum_t);
    builder.add_computational_memlet(
        inner_block2, tasklet2, "_out3", B_out2, {symbolic::add(i_sym, symbolic::mul(k_sym, n_sym))}, matrix_ptr
    );

    // Run analysis
    analysis::AnalysisManager am(sdfg);
    scop::ScopBuilder scop_builder(sdfg, root);
    auto scop = scop_builder.build(am);
    ASSERT_NE(scop, nullptr);

    // Check that there are three statements
    auto statements = scop->statements();
    ASSERT_EQ(statements.size(), 4);

    check_domain(statements[0]->domain(), 1, {"i"});
    check_domain(statements[1]->domain(), 2, {"i", "j"});
    check_domain(statements[2]->domain(), 2, {"i", "j"});
    check_domain(statements[3]->domain(), 2, {"i", "k"});

    scop->schedule_tree();
    isl_union_map* schedule = scop->schedule();
    ASSERT_TRUE(schedule != nullptr);
    ASSERT_TRUE(isl_union_map_is_injective(schedule) == isl_bool_true);

    // Verify dependences
    scop::Dependences dependences(*scop);
    ASSERT_TRUE(dependences.has_valid_dependences());
    ASSERT_TRUE(dependences.is_valid(*scop, scop->schedule_tree()));

    // exp_sum[i] is private to each column and B[i + j*N] is a distinct cell,
    // so the outer map carries nothing.
    ASSERT_EQ(dependences.dependencies(outer_loop).size(), 0);

    // exp_sum is accumulated across j.
    auto j_deps = dependences.dependencies(inner_loop);
    ASSERT_EQ(j_deps.count("exp_sum"), 1);
    ASSERT_EQ(j_deps.at("exp_sum"), reordering::LoopCarriedDependency::LOOP_CARRIED_DEPENDENCY_READ_WRITE);

    // exp_sum is only read while normalizing, and B[i + k*N] is distinct per k.
    ASSERT_EQ(dependences.dependencies(inner_loop2).size(), 0);
}

TEST(ScopKernelsTest, Conv2D) {
    builder::StructuredSDFGBuilder builder("conv2d_test", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    // Out[i, j] += In[i + p, j + q] * Filt[p, q]
    auto i_sym = symbolic::symbol("i");
    auto j_sym = symbolic::symbol("j");
    auto p_sym = symbolic::symbol("p");
    auto q_sym = symbolic::symbol("q");

    // Using parameterized matrix sizes results in a non-affine access.
    // Therefore, we only test with constant sizes.
    const int OH = 62;
    const int OW = 62;
    const int KH = 3;
    const int KW = 3;
    const int IW = OW + KW - 1; // input row stride

    types::Scalar float_t(types::PrimitiveType::Float);
    types::Scalar index_t(types::PrimitiveType::Int64);

    types::Array in_t(float_t, symbolic::integer((OH + KH - 1) * IW));
    types::Array filt_t(float_t, symbolic::integer(KH * KW));
    types::Array out_t(float_t, symbolic::integer(OH * OW));
    types::Pointer in_ptr(in_t);
    types::Pointer filt_ptr(filt_t);
    types::Pointer out_ptr(out_t);

    builder.add_container("In", in_ptr, true);
    builder.add_container("Filt", filt_ptr, true);
    builder.add_container("Out", out_ptr, true);

    builder.add_container("i", index_t);
    builder.add_container("j", index_t);
    builder.add_container("p", index_t);
    builder.add_container("q", index_t);

    auto& loop_i = builder.add_for(
        root,
        i_sym,
        symbolic::Lt(i_sym, symbolic::integer(OH)),
        symbolic::integer(0),
        symbolic::add(i_sym, symbolic::integer(1))
    );
    auto& loop_j = builder.add_for(
        loop_i.root(),
        j_sym,
        symbolic::Lt(j_sym, symbolic::integer(OW)),
        symbolic::integer(0),
        symbolic::add(j_sym, symbolic::integer(1))
    );
    auto& loop_p = builder.add_for(
        loop_j.root(),
        p_sym,
        symbolic::Lt(p_sym, symbolic::integer(KH)),
        symbolic::integer(0),
        symbolic::add(p_sym, symbolic::integer(1))
    );
    auto& loop_q = builder.add_for(
        loop_p.root(),
        q_sym,
        symbolic::Lt(q_sym, symbolic::integer(KW)),
        symbolic::integer(0),
        symbolic::add(q_sym, symbolic::integer(1))
    );

    auto& block = builder.add_block(loop_q.root());

    auto& In = builder.add_access(block, "In");
    auto& Filt = builder.add_access(block, "Filt");
    auto& Out_in = builder.add_access(block, "Out");
    auto& Out_out = builder.add_access(block, "Out");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::fp_fma, "_out", {"_in1", "_in2", "_in3"});

    auto in_index =
        symbolic::add(symbolic::mul(symbolic::add(i_sym, p_sym), symbolic::integer(IW)), symbolic::add(j_sym, q_sym));
    auto filt_index = symbolic::add(symbolic::mul(p_sym, symbolic::integer(KW)), q_sym);
    auto out_index = symbolic::add(symbolic::mul(i_sym, symbolic::integer(OW)), j_sym);

    builder.add_computational_memlet(block, In, tasklet, "_in1", {in_index}, in_ptr);
    builder.add_computational_memlet(block, Filt, tasklet, "_in2", {filt_index}, filt_ptr);
    builder.add_computational_memlet(block, Out_in, tasklet, "_in3", {out_index}, out_ptr);
    builder.add_computational_memlet(block, tasklet, "_out", Out_out, {out_index}, out_ptr);

    // Run Analysis
    analysis::AnalysisManager am(sdfg);

    scop::ScopBuilder scop_builder(sdfg, root);
    auto scop = scop_builder.build(am);
    ASSERT_NE(scop, nullptr);

    auto statements = scop->statements();
    ASSERT_EQ(statements.size(), 1);

    auto* stmt = statements[0];
    check_domain(stmt->domain(), 4, {"i", "j", "p", "q"});

    // Verify memory accesses
    auto reads = stmt->reads();
    ASSERT_EQ(reads.size(), 3);
    std::map<std::string, std::string> read_map;
    for (auto& r : reads) {
        ASSERT_EQ(r->access_type(), scop::AccessType::READ);
        char* relation_cstr = isl_map_to_str(r->relation());
        read_map[r->data()] = relation_cstr;
        free(relation_cstr);
    }
    // Loop bounds are constants, so the relations carry no parameters.
    const std::string dom = "{ " + stmt->name() + "[i, j, p, q] -> ";
    ASSERT_EQ(read_map["In"], dom + "[i + p, j + q] }");
    ASSERT_EQ(read_map["Filt"], dom + "[p, q] }");
    ASSERT_EQ(read_map["Out"], dom + "[i, j] }");

    auto writes = stmt->writes();
    ASSERT_EQ(writes.size(), 1);
    auto write_access = *writes.begin();
    ASSERT_EQ(write_access->data(), "Out");
    ASSERT_EQ(write_access->access_type(), scop::AccessType::WRITE);
    char* write_relation_cstr = isl_map_to_str(write_access->relation());
    std::string write_relation = write_relation_cstr;
    free(write_relation_cstr);
    ASSERT_EQ(write_relation, dom + "[i, j] }");

    // Verify schedule
    isl_union_map* schedule = scop->schedule();
    ASSERT_TRUE(schedule != nullptr);
    std::string expected_str = "{ " + stmt->name() + "[i, j, p, q] -> [i, j, p, q] }";
    isl_union_map* expected = isl_union_map_read_from_str(scop->ctx(), expected_str.c_str());
    ASSERT_TRUE(isl_union_map_is_equal(schedule, expected) == isl_bool_true);
    isl_union_map_free(expected);

    ASSERT_TRUE(isl_union_map_is_injective(schedule) == isl_bool_true);

    // Verify AST
    std::string ast = scop->ast();
    ASSERT_TRUE(ast.find("for (int c0 = 0; c0 <= " + std::to_string(OH - 1) + "; c0 += 1)") != std::string::npos);
    ASSERT_TRUE(ast.find("for (int c1 = 0; c1 <= " + std::to_string(OW - 1) + "; c1 += 1)") != std::string::npos);
    ASSERT_TRUE(ast.find("for (int c2 = 0; c2 <= " + std::to_string(KH - 1) + "; c2 += 1)") != std::string::npos);
    ASSERT_TRUE(ast.find("for (int c3 = 0; c3 <= " + std::to_string(KW - 1) + "; c3 += 1)") != std::string::npos);

    // Verify dependences
    scop::Dependences deps(*scop);
    ASSERT_TRUE(deps.has_valid_dependences());
    ASSERT_TRUE(deps.is_valid(*scop, scop->schedule_tree()));

    // Out[i, j] is a distinct cell per output pixel, and In/Filt are read-only.
    ASSERT_EQ(deps.dependencies(loop_i).size(), 0);
    ASSERT_EQ(deps.dependencies(loop_j).size(), 0);

    // Out[i, j] is accumulated over the kernel window.
    auto p_deps = deps.dependencies(loop_p);
    ASSERT_EQ(p_deps.count("Out"), 1);
    ASSERT_EQ(p_deps.at("Out"), reordering::LoopCarriedDependency::LOOP_CARRIED_DEPENDENCY_READ_WRITE);
    auto q_deps = deps.dependencies(loop_q);
    ASSERT_EQ(q_deps.count("Out"), 1);
    ASSERT_EQ(q_deps.at("Out"), reordering::LoopCarriedDependency::LOOP_CARRIED_DEPENDENCY_READ_WRITE);
}
