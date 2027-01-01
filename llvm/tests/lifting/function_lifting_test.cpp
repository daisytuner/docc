#include <gtest/gtest.h>
#include <sdfg/codegen/code_generators/c_code_generator.h>
#include <sdfg/data_flow/library_nodes/mpi_node.h>
#include <sdfg/passes/pass.h>
#include <sdfg/visitor/for_each.h>
#include <set>
#include "docc/docc.h"

#include "docc/lifting/functions/function_lifting.h"
#include "docc/lifting/lifting.h"
#include "lifting/test_utils.h"

#include <sdfg/data_flow/library_nodes/call_node.h>
#include <sdfg/data_flow/library_nodes/invoke_node.h>

using namespace docc;

TEST(FunctionLiftingTest, VisitCall) {
    const std::string ir = R"(
; ModuleID = 'test'
source_filename = "test.ll"
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare ptr @_ZN4Foam5UListIfE5beginEv()

define void @foo() {
entry:
  %0 = tail call ptr @_ZN4Foam5UListIfE5beginEv()
  ret void
}
)";

    llvm::LLVMContext context;
    auto module = loadModuleFromIR(ir, context);
    ASSERT_NE(module, nullptr);

    // Construct the TargetLibraryInfo required by the lifting pass
    llvm::TargetLibraryInfoImpl TLIImpl(llvm::Triple(module->getTargetTriple()));
    llvm::TargetLibraryInfo TLI(TLIImpl);

    llvm::Function* function = module->getFunction("foo");
    ASSERT_NE(function, nullptr);

    // Run the lifting pass
    lifting::Lifting lifting(TLI, *function, sdfg::FunctionType_CPU);
    auto sdfg = lifting.run();

    EXPECT_EQ(sdfg->containers().size(), 2);
    EXPECT_TRUE(sdfg->exists("_0"));
    EXPECT_TRUE(sdfg->exists("_ZN4Foam5UListIfE5beginEv"));
    EXPECT_TRUE(sdfg->is_external("_ZN4Foam5UListIfE5beginEv"));

    bool found_call = false;
    for (auto& state : sdfg->states()) {
        if (state.dataflow().nodes().size() == 0) {
            continue;
        }
        EXPECT_FALSE(found_call);

        const sdfg::data_flow::CallNode* call_node = nullptr;
        for (auto& node : state.dataflow().nodes()) {
            if (auto lib_node = dynamic_cast<const sdfg::data_flow::CallNode*>(&node)) {
                call_node = lib_node;
                found_call = true;
                break;
            }
        }
        EXPECT_NE(call_node, nullptr);

        EXPECT_EQ(state.dataflow().in_degree(*call_node), 0);
        EXPECT_EQ(state.dataflow().out_degree(*call_node), 1);

        auto& oedge = *state.dataflow().out_edges(*call_node).begin();
        EXPECT_EQ(oedge.src_conn(), "_ret");
        EXPECT_EQ(oedge.dst_conn(), "void");
        EXPECT_EQ(oedge.subset().size(), 0);
        EXPECT_EQ(oedge.base_type(), sdfg::types::Pointer());

        auto& dst = static_cast<const sdfg::data_flow::AccessNode&>(oedge.dst());
        EXPECT_EQ(dst.data(), "_0");
    }
    EXPECT_TRUE(found_call);
}

TEST(FunctionLiftingTest, VisitCall_ReadonlyArgs) {
    const std::string ir = R"(
; ModuleID = 'test'
source_filename = "test.ll"
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare ptr @_ZN4Foam5UListIfE5beginEv(i32, ptr)

define void @foo(ptr %a, i32 %b) {
entry:
  %0 = tail call ptr @_ZN4Foam5UListIfE5beginEv(i32 %b, ptr %a)
  ret void
}
)";

    llvm::LLVMContext context;
    auto module = loadModuleFromIR(ir, context);
    ASSERT_NE(module, nullptr);

    // Construct the TargetLibraryInfo required by the lifting pass
    llvm::TargetLibraryInfoImpl TLIImpl(llvm::Triple(module->getTargetTriple()));
    llvm::TargetLibraryInfo TLI(TLIImpl);

    llvm::Function* function = module->getFunction("foo");
    ASSERT_NE(function, nullptr);

    // Run the lifting pass
    lifting::Lifting lifting(TLI, *function, sdfg::FunctionType_CPU);
    auto sdfg = lifting.run();

    EXPECT_EQ(sdfg->containers().size(), 4);
    EXPECT_TRUE(sdfg->exists("_0"));
    EXPECT_TRUE(sdfg->exists("a"));
    EXPECT_TRUE(sdfg->exists("b"));
    EXPECT_TRUE(sdfg->exists("_ZN4Foam5UListIfE5beginEv"));
    EXPECT_TRUE(sdfg->is_external("_ZN4Foam5UListIfE5beginEv"));

    bool found_call = false;
    for (auto& state : sdfg->states()) {
        if (state.dataflow().nodes().size() == 0) {
            continue;
        }
        EXPECT_FALSE(found_call);

        const sdfg::data_flow::CallNode* call_node = nullptr;
        for (auto& node : state.dataflow().nodes()) {
            if (auto lib_node = dynamic_cast<const sdfg::data_flow::CallNode*>(&node)) {
                call_node = lib_node;
                found_call = true;
                break;
            }
        }
        EXPECT_NE(call_node, nullptr);

        EXPECT_EQ(state.dataflow().in_degree(*call_node), 2);
        EXPECT_EQ(state.dataflow().out_degree(*call_node), 1);

        auto ret_edges = state.dataflow().out_edges_for_connector(*call_node, "_ret");
        EXPECT_EQ(ret_edges.size(), 1);
        auto ret_edge = ret_edges.at(0);
        EXPECT_EQ(ret_edge->src_conn(), "_ret");

        auto* ptr_edge = state.dataflow().in_edge_for_connector(*call_node, "_arg1");
        EXPECT_EQ(ptr_edge->src_conn(), "void");
        EXPECT_EQ(ptr_edge->dst_conn(), "_arg1");
        EXPECT_EQ(ptr_edge->subset().size(), 0);
        EXPECT_EQ(ptr_edge->base_type(), sdfg::types::Pointer());

        auto& dst = static_cast<const sdfg::data_flow::AccessNode&>(ret_edge->dst());
        EXPECT_EQ(dst.data(), "_0");

        auto& ptr_src = ptr_edge->src();
        EXPECT_EQ(static_cast<const sdfg::data_flow::AccessNode&>(ptr_src).data(), "a");
    }
    EXPECT_TRUE(found_call);
}

TEST(FunctionLiftingTest, VisitCall_alias) {
    const std::string ir = R"(
; ModuleID = 'test'
source_filename = "test.ll"
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare dso_local void @bar1(ptr)

@bar2 = dso_local unnamed_addr alias void (ptr), ptr @bar1

define void @foo(ptr %p) {
entry:
  tail call void @bar2(ptr %p)
  ret void
}
)";

    llvm::LLVMContext context;
    auto module = loadModuleFromIR(ir, context);
    ASSERT_NE(module, nullptr);

    // Construct the TargetLibraryInfo required by the lifting pass
    llvm::TargetLibraryInfoImpl TLIImpl(llvm::Triple(module->getTargetTriple()));
    llvm::TargetLibraryInfo TLI(TLIImpl);

    llvm::Function* function = module->getFunction("foo");
    ASSERT_NE(function, nullptr);

    // Run the lifting pass
    lifting::Lifting lifting(TLI, *function, sdfg::FunctionType_CPU);
    auto sdfg = lifting.run();

    EXPECT_EQ(sdfg->containers().size(), 2);
    EXPECT_TRUE(sdfg->exists("p"));
    EXPECT_TRUE(sdfg->exists("bar2"));
    EXPECT_TRUE(sdfg->is_external("bar2"));

    bool found_call = false;
    for (auto& state : sdfg->states()) {
        if (state.dataflow().nodes().size() == 0) {
            continue;
        }
        EXPECT_FALSE(found_call);

        const sdfg::data_flow::CallNode* call_node = nullptr;
        for (auto& node : state.dataflow().nodes()) {
            if (auto lib_node = dynamic_cast<const sdfg::data_flow::CallNode*>(&node)) {
                call_node = lib_node;
                found_call = true;
                break;
            }
        }
        EXPECT_NE(call_node, nullptr);
        EXPECT_EQ(call_node->callee_name(), "bar2");

        EXPECT_EQ(state.dataflow().in_degree(*call_node), 1);
        EXPECT_EQ(state.dataflow().out_degree(*call_node), 0);

        auto& iedge = *state.dataflow().in_edges(*call_node).begin();
        EXPECT_EQ(iedge.src_conn(), "void");
        EXPECT_EQ(iedge.dst_conn(), "_arg0");
        EXPECT_EQ(iedge.subset().size(), 0);
        EXPECT_EQ(iedge.base_type(), sdfg::types::Pointer());

        auto& src = static_cast<const sdfg::data_flow::AccessNode&>(iedge.src());
        EXPECT_EQ(src.data(), "p");
    }
    EXPECT_TRUE(found_call);
}

TEST(FunctionLiftingTest, VisitCall_alias_nounwind) {
    const std::string ir = R"(
; ModuleID = 'test'
source_filename = "test.ll"
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare dso_local void @bar1(ptr) nounwind

@bar2 = dso_local unnamed_addr alias void (ptr), ptr @bar1

define void @foo(ptr %p) {
entry:
  tail call void @bar2(ptr %p)
  ret void
}
)";

    llvm::LLVMContext context;
    auto module = loadModuleFromIR(ir, context);
    ASSERT_NE(module, nullptr);

    // Construct the TargetLibraryInfo required by the lifting pass
    llvm::TargetLibraryInfoImpl TLIImpl(llvm::Triple(module->getTargetTriple()));
    llvm::TargetLibraryInfo TLI(TLIImpl);

    llvm::Function* function = module->getFunction("foo");
    ASSERT_NE(function, nullptr);

    // Run the lifting pass
    lifting::Lifting lifting(TLI, *function, sdfg::FunctionType_CPU);
    auto sdfg = lifting.run();

    EXPECT_EQ(sdfg->containers().size(), 2);
    EXPECT_TRUE(sdfg->exists("p"));
    EXPECT_TRUE(sdfg->exists("bar1"));
    EXPECT_TRUE(sdfg->is_external("bar1"));

    bool found_call = false;
    for (auto& state : sdfg->states()) {
        if (state.dataflow().nodes().size() == 0) {
            continue;
        }
        EXPECT_FALSE(found_call);

        const sdfg::data_flow::CallNode* call_node = nullptr;
        for (auto& node : state.dataflow().nodes()) {
            if (auto lib_node = dynamic_cast<const sdfg::data_flow::CallNode*>(&node)) {
                call_node = lib_node;
                found_call = true;
                break;
            }
        }
        EXPECT_NE(call_node, nullptr);
        EXPECT_EQ(call_node->callee_name(), "bar1");

        EXPECT_EQ(state.dataflow().in_degree(*call_node), 1);
        EXPECT_EQ(state.dataflow().out_degree(*call_node), 0);

        auto& iedge = *state.dataflow().in_edges(*call_node).begin();
        EXPECT_EQ(iedge.src_conn(), "void");
        EXPECT_EQ(iedge.dst_conn(), "_arg0");
        EXPECT_EQ(iedge.subset().size(), 0);
        EXPECT_EQ(iedge.base_type(), sdfg::types::Pointer());

        auto& src = static_cast<const sdfg::data_flow::AccessNode&>(iedge.src());
        EXPECT_EQ(src.data(), "p");
    }
    EXPECT_TRUE(found_call);
}

TEST(FunctionLiftingTest, VisitInvoke) {
    const std::string ir = R"(
; ModuleID = 'test'
source_filename = "test.ll"
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare ptr @_ZN4Foam5UListIfE5beginEv()

define i1 @foo() personality ptr @__gxx_personality_v0 {
entry:
  %0 = invoke ptr @_ZN4Foam5UListIfE5beginEv()
          to label %normal unwind label %exception

normal:
  ret i1 true

exception:
  ret i1 false
}

declare i32 @__gxx_personality_v0(...)
)";

    llvm::LLVMContext context;
    auto module = loadModuleFromIR(ir, context);
    ASSERT_NE(module, nullptr);

    // Construct the TargetLibraryInfo required by the lifting pass
    llvm::TargetLibraryInfoImpl TLIImpl(llvm::Triple(module->getTargetTriple()));
    llvm::TargetLibraryInfo TLI(TLIImpl);

    llvm::Function* function = module->getFunction("foo");
    ASSERT_NE(function, nullptr);

    // Run the lifting pass
    lifting::Lifting lifting(TLI, *function, sdfg::FunctionType_CPU);
    auto sdfg = lifting.run();

    EXPECT_EQ(sdfg->containers().size(), 3);
    EXPECT_TRUE(sdfg->exists("_0"));
    EXPECT_TRUE(sdfg->exists("__unwind__0"));
    EXPECT_TRUE(sdfg->exists("_ZN4Foam5UListIfE5beginEv"));
    EXPECT_TRUE(sdfg->is_external("_ZN4Foam5UListIfE5beginEv"));

    bool found_call = false;
    bool found_unwind = false;
    for (auto& state : sdfg->states()) {
        if (state.dataflow().nodes().size() == 0) {
            continue;
        }

        const sdfg::data_flow::InvokeNode* invoke_node = nullptr;
        for (auto& node : state.dataflow().nodes()) {
            if (auto lib_node = dynamic_cast<const sdfg::data_flow::InvokeNode*>(&node)) {
                invoke_node = lib_node;
                found_call = true;
                break;
            }
        }

        if (invoke_node != nullptr) {
            EXPECT_EQ(state.dataflow().in_degree(*invoke_node), 0);
            EXPECT_EQ(state.dataflow().out_degree(*invoke_node), 2); // _ret and _unwind

            // Check for return value edge
            bool found_ret_edge = false;
            bool found_unwind_edge = false;
            for (auto& oedge : state.dataflow().out_edges(*invoke_node)) {
                if (oedge.src_conn() == "_ret") {
                    found_ret_edge = true;
                    EXPECT_EQ(oedge.dst_conn(), "void");
                    EXPECT_EQ(oedge.subset().size(), 0);
                    EXPECT_EQ(oedge.base_type(), sdfg::types::Pointer());
                    auto& dst = static_cast<const sdfg::data_flow::AccessNode&>(oedge.dst());
                    EXPECT_EQ(dst.data(), "_0");
                } else if (oedge.src_conn() == "_unwind") {
                    found_unwind_edge = true;
                    found_unwind = true;
                    EXPECT_EQ(oedge.base_type(), sdfg::types::Scalar(sdfg::types::PrimitiveType::Bool));
                    auto& dst = static_cast<const sdfg::data_flow::AccessNode&>(oedge.dst());
                    EXPECT_EQ(dst.data(), "__unwind__0");
                }
            }
            EXPECT_TRUE(found_ret_edge);
            EXPECT_TRUE(found_unwind_edge);
        }
    }
    EXPECT_TRUE(found_call);
    EXPECT_TRUE(found_unwind);
}

TEST(FunctionLiftingTest, VisitCall_ByVal) {
    const std::string ir = R"(
; ModuleID = 'test'
source_filename = "test.ll"
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.A = type { i32 }

declare void @bar(ptr byval(%struct.A))

define void @foo(ptr %a) {
entry:
  call void @bar(ptr byval(%struct.A) %a)
  ret void
}
)";

    llvm::LLVMContext context;
    auto module = loadModuleFromIR(ir, context);
    ASSERT_NE(module, nullptr);

    // Construct the TargetLibraryInfo required by the lifting pass
    llvm::TargetLibraryInfoImpl TLIImpl(llvm::Triple(module->getTargetTriple()));
    llvm::TargetLibraryInfo TLI(TLIImpl);

    llvm::Function* function = module->getFunction("foo");
    ASSERT_NE(function, nullptr);

    // Run the lifting pass
    lifting::Lifting lifting(TLI, *function, sdfg::FunctionType_CPU);
    auto sdfg = lifting.run();

    EXPECT_EQ(sdfg->containers().size(), 2);
    EXPECT_TRUE(sdfg->exists("a"));
    EXPECT_TRUE(sdfg->exists("bar"));

    auto& bar_type = sdfg->external_object_type("bar");
    EXPECT_EQ(bar_type.type_id(), sdfg::types::TypeID::Function);
    auto& func_type = static_cast<const sdfg::types::Function&>(bar_type);
    ASSERT_EQ(func_type.num_params(), 1);
    EXPECT_EQ(func_type.param_type(sdfg::symbolic::zero()).type_id(), sdfg::types::TypeID::Pointer);

    bool found_call = false;
    for (auto& state : sdfg->states()) {
        if (state.dataflow().nodes().size() == 0) {
            continue;
        }

        const sdfg::data_flow::CallNode* call_node = nullptr;
        for (auto& node : state.dataflow().nodes()) {
            if (auto lib_node = dynamic_cast<const sdfg::data_flow::CallNode*>(&node)) {
                call_node = lib_node;
                found_call = true;
                break;
            }
        }
        if (!call_node) {
            continue;
        }

        EXPECT_EQ(state.dataflow().in_degree(*call_node), 1);
        EXPECT_EQ(state.dataflow().out_degree(*call_node), 0);

        auto& iedge = *state.dataflow().in_edges(*call_node).begin();
        EXPECT_EQ(iedge.dst_conn(), "_arg0");
        EXPECT_EQ(iedge.subset().size(), 0);
        EXPECT_EQ(iedge.base_type().type_id(), sdfg::types::TypeID::Pointer);
    }
    EXPECT_TRUE(found_call);
}

TEST(FunctionLiftingTest, BlockingMPI) {
    register_sdfg_dispatchers();
    llvm::LLVMContext context;
    auto module = loadModuleFromIR(
        R"(
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
declare i32 @MPI_Send(ptr, i32, ptr, i32, i32, ptr)
declare i32 @PMPI_Barrier(ptr)
define i32 @foo(ptr %buf, ptr %dtype, ptr %comm) {
entry:
  %send = call i32 @MPI_Send(ptr %buf, i32 1, ptr %dtype, i32 2, i32 3, ptr %comm)
  %rc = call i32 @PMPI_Barrier(ptr %comm)
  ret i32 %rc
}
)",
        context
    );
    ASSERT_NE(module, nullptr);
    llvm::TargetLibraryInfoImpl impl(llvm::Triple(module->getTargetTriple()));
    llvm::TargetLibraryInfo tli(impl);
    lifting::Lifting lifting(tli, *module->getFunction("foo"), sdfg::FunctionType_CPU);
    auto graph = lifting.run();
    ASSERT_NE(graph, nullptr);
    sdfg::builder::StructuredSDFGBuilder builder(*graph);
    auto copy = builder.subject().clone();
    copy->validate();
    std::vector<std::string> calls;
    sdfg::visitor::for_each_block(copy->root(), [&](sdfg::structured_control_flow::Block& block) {
        for (auto* lib : block.dataflow().library_nodes()) {
            auto* mpi = dynamic_cast<sdfg::data_flow::MPINode*>(lib);
            ASSERT_NE(mpi, nullptr);
            EXPECT_TRUE(mpi->side_effect());
            EXPECT_EQ(mpi->inputs().size(), calls.empty() ? 6u : 1u);
            calls.push_back(mpi->callee_name());
        }
    });
    EXPECT_EQ(calls, (std::vector<std::string>{"MPI_Send", "PMPI_Barrier"}));

    sdfg::analysis::AnalysisManager copy_analyses(*copy);
    auto instrumentation = sdfg::codegen::InstrumentationPlan::none(*copy);
    auto capture = sdfg::codegen::ArgCapturePlan::none(*copy);
    sdfg::codegen::CCodeGenerator generator(*copy, copy_analyses, *instrumentation, *capture);
    generator.generate();
    const auto code = generator.main().str();
    const auto send = code.find("MPI_Send(");
    const auto barrier = code.find("PMPI_Barrier(");
    ASSERT_NE(barrier, std::string::npos) << code;
    ASSERT_LT(send, barrier) << code;
    EXPECT_EQ(code.find("MPI_Send(", send + 1), std::string::npos);
    EXPECT_EQ(code.find("PMPI_Barrier(", barrier + 1), std::string::npos);

    struct Probe : sdfg::passes::Pass {
        std::string name() override {
            return "Probe";
        }
        bool run_pass(sdfg::builder::StructuredSDFGBuilder&, sdfg::analysis::AnalysisManager&) override {
            ADD_FAILURE() << "Pass crossed a blocking MPI region";
            return true;
        }
    } probe;
    sdfg::analysis::AnalysisManager analyses(builder.subject());
    EXPECT_FALSE(probe.run(builder, analyses));
}

TEST(FunctionLiftingTest, BlockingMPIRecognition) {
    using sdfg::data_flow::is_blocking_mpi;
    EXPECT_TRUE(is_blocking_mpi("MPI_Recv"));
    EXPECT_TRUE(is_blocking_mpi("PMPI_Allreduce_c"));
    EXPECT_TRUE(is_blocking_mpi("MPI_Sendrecv_replace"));
    for (auto name : {"MPI_Isend", "MPI_Irecv", "MPI_Wait", "MPI_Ibarrier", "MPI_Send_init", "my_MPI_Send"}) {
        EXPECT_FALSE(is_blocking_mpi(name));
    }
}

TEST(FunctionLiftingTest, AArch64ArrayReturnStaysInLLVM) {
    llvm::LLVMContext context;
    auto module = loadModuleFromIR(
        R"(
target triple = "aarch64-unknown-linux-gnu"
declare [2 x i64] @insert(ptr, ptr)
declare i32 @MPI_Barrier(ptr)
define void @caller(ptr %map, ptr %entry, ptr %comm) {
  call [2 x i64] @insert(ptr %map, ptr %entry)
  call i32 @MPI_Barrier(ptr %comm)
  ret void
}
)",
        context
    );
    ASSERT_NE(module, nullptr);
    llvm::TargetLibraryInfoImpl impl(llvm::Triple(module->getTargetTriple()));
    llvm::TargetLibraryInfo tli(impl);
    auto& block = module->getFunction("caller")->getEntryBlock();
    auto inst = block.begin();
    EXPECT_FALSE(lifting::FunctionLifting::is_supported(tli, llvm::cast<llvm::CallBase>(&*inst)));
    ++inst;
    EXPECT_TRUE(lifting::FunctionLifting::is_supported(tli, llvm::cast<llvm::CallBase>(&*inst)));
}

TEST(FunctionLiftingTest, AggregateLiteralsInCallAndInvoke) {
    llvm::LLVMContext context;
    auto module = loadModuleFromIR(
        R"(
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
%Pair = type { i32, i32 }
declare void @consume(%Pair)
declare i32 @__gxx_personality_v0(...)
define void @foo() personality ptr @__gxx_personality_v0 {
entry:
  call void @consume(%Pair { i32 1, i32 2 })
  invoke void @consume(%Pair { i32 3, i32 4 })
          to label %normal unwind label %exception
normal:
  ret void
exception:
  ret void
}
)",
        context
    );
    ASSERT_NE(module, nullptr);
    llvm::TargetLibraryInfoImpl impl(llvm::Triple(module->getTargetTriple()));
    llvm::TargetLibraryInfo tli(impl);
    lifting::Lifting lifting(tli, *module->getFunction("foo"), sdfg::FunctionType_CPU);
    auto graph = lifting.run();
    ASSERT_NE(graph, nullptr);
    std::set<std::string> constants;
    for (auto& state : graph->states()) {
        for (auto& node : state.dataflow().nodes()) {
            if (auto* literal = dynamic_cast<const sdfg::data_flow::ConstantNode*>(&node)) {
                constants.insert(literal->data());
            }
        }
    }
    EXPECT_TRUE(constants.contains("{1, 2}"));
    EXPECT_TRUE(constants.contains("{3, 4}"));
}
