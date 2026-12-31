#include "docc/target/tenstorrent/plugin.h"

#include "docc/compile/src_file_compiler_builder.h"
#include "docc/target/tenstorrent/math_node_implementation_override_pass.h"
#include "docc/target/tenstorrent/target.h"
#include "docc/target/tenstorrent/tenstorrent_scheduler.h"
#include "docc/target/tenstorrent/ttnn/dispatcher.h"
#include "docc/target/tenstorrent/ttnn/mapper.h"
#include "sdfg/data_flow/library_nodes/math/blas/blas_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/abs_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/add_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/div_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/erf_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/exp_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/gelu_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/logical_not_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/maximum_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/minimum_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/mul_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/pow_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/relu_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/rsqrt_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/sigmoid_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/sqrt_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/sub_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/tanh_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/reduce_ops/max_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/reduce_ops/mean_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/reduce_ops/min_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/reduce_ops/softmax_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/reduce_ops/std_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/reduce_ops/sum_node.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/passes/offloading/offloading_cleanup_pass.h"
#include "sdfg/passes/targets/target_mapping_pass.h"
#include "sdfg/plugins/target_mapping.h"
#include "sdfg/plugins/targets.h"
#include "sdfg/scheduling/sdfg/a_priori_loop_nest_normalization.h"
#include "sdfg/visitor/for_each.h"

namespace sdfg::tenstorrent {
bool tt_emit_full_metrics = false;
bool tt_force_close_devices_after_kernel = false;

namespace {

/// Expands the BLAS nodes the Metalium mapper left on the CPU into loops: CPU BLAS cannot share a module with the
/// device runtime (both define bfloat16), and the loops remain for the device's loop scheduler.
bool expand_unmapped_blas(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    bool changed = false;
    for (;;) {
        structured_control_flow::Block* block = nullptr;
        data_flow::LibraryNode* rejected = nullptr;
        visitor::for_each_block(
            builder.subject().root(),
            [&](structured_control_flow::Block& candidate) {
                if (rejected) {
                    return;
                }
                for (auto* node : candidate.dataflow().library_nodes()) {
                    if (!dynamic_cast<math::blas::BLASNode*>(node) ||
                        std::as_const(*node).implementation_type() != math::blas::ImplementationType_BLAS) {
                        continue;
                    }
                    block = &candidate;
                    rejected = node;
                    return;
                }
            },
            true
        );
        if (!rejected) {
            return changed;
        }
        if (!passes::expansion::expand_single_math_node(builder, analysis_manager, *block, *rejected).expanded) {
            throw std::runtime_error("Cannot expand " + rejected->toStr() + " for the device");
        }
        analysis_manager.invalidate_all();
        changed = true;
    }
}

} // namespace

docc::target::DoccTarget tenstorrent_target = {
    .short_name = "tenstorrent",
    .apply_additional_compile_options = [](docc::compile::SrcFileCompilerBuilder& builder) -> bool {
        auto tt_metal_path = std::getenv("TT_METAL_HOME");
        if (!tt_metal_path) {
            throw std::runtime_error("TT_METAL_HOME not set");
        }
        std::filesystem::path tt_path = std::filesystem::path(tt_metal_path) / "build";
        auto lib_path = tt_path / "lib";
        builder.add_library_path(lib_path);
        builder.add_link_option("-ltt_metal");
        builder.add_link_option("-ltt_stl");
        builder.add_link_option("-lfmt");
        builder.add_link_option("-Wl,-rpath,\"" + lib_path.string() + "\"");
        builder.add_include_path(tt_path / "include");
        builder.add_include_path(tt_path / "include" / "metalium-thirdparty");
        builder.add_include_path(tt_path / "include" / "tracy");
        builder.add_compile_option("-DSPDLOG_FMT_EXTERNAL");
        // TT-NN, for library nodes of ImplementationType_TTNN. Its C++ library is named _ttnncpp.so, without the
        // "lib" prefix -l needs; only linked if the generated code uses TT-NN.
        builder.add_compile_option("-DDISABLE_NAMESPACE_STATIC_ASSERT");
        builder.add_link_option("-Wl,--push-state,--as-needed");
        builder.add_link_option((lib_path / "_ttnncpp.so").string());
        builder.add_link_option("-Wl,--pop-state");

        docc::compile::SrcFileCompilerBuilder sub;
        sub.inherit(builder);
        sub.set_src_extension(TTKernelManagementCodegen::TT_SNIPPET_EXT);
        sub.codegen_only();
        builder.redirect_snippet(TTKernelManagementCodegen::TT_SNIPPET_EXT, std::move(sub));
        return true;
    },
    .apply_expand_time_mapping = [](sdfg::builder::StructuredSDFGBuilder& builder,
                                    sdfg::analysis::AnalysisManager& analysis_manager,
                                    const docc::target::TargetOptions& options) -> bool {
        // TT-NN takes the tensor nodes it has ops for.
        passes::TargetMappingPass ttnn({std::make_shared<docc::target::tenstorrent::ttnn::TTNNMapper>()});
        bool changed = ttnn.run_pass(builder, analysis_manager);
        // The MatMuls left, as accumulating ones, become GEMM and DOT nodes for the Metalium kernels.
        sdfg::passes::LibraryNodeExpansionPass
            expansion(std::make_shared<sdfg::math::tensor::MatMulBlasExpander>(false, false, true), *options.options);
        changed |= expansion.run(builder, analysis_manager);
        passes::TargetMappingPass metalium({std::make_shared<TTLibNodeMapper>()});
        changed |= metalium.run_pass(builder, analysis_manager);
        analysis_manager.invalidate_all();
        changed |= expand_unmapped_blas(builder, analysis_manager);
        return changed;
    },
    .apply_sched_time_mapping = [](sdfg::builder::StructuredSDFGBuilder& builder,
                                   sdfg::analysis::AnalysisManager& analysis_manager,
                                   const docc::target::TargetOptions& options) -> bool {
        std::vector<std::shared_ptr<plugins::TargetMapper>> mappers{std::make_shared<TTLibNodeMapper>()};
        passes::TargetMappingPass mappingPass(mappers);
        bool changed = mappingPass.run_pass(builder, analysis_manager);
        analysis_manager.invalidate_all();
        passes::OffloadingCleanupPass cleanup;
        return cleanup.run(builder, analysis_manager) || changed;
    },
    .scheduling =
        {.create_sdfg_scheduler =
             [](const docc::target::TargetOptions&) -> std::unique_ptr<sdfg::passes::scheduler::SDFGScheduler> {
             return std::make_unique<sdfg::scheduling::sdfg::APrioriLoopNestNormalization>();
         },
         .create_loop_schedulers = [](const docc::target::TargetOptions& options)
             -> std::vector<std::shared_ptr<sdfg::passes::scheduler::LoopScheduler>> {
             return {std::make_shared<sdfg::passes::scheduler::TenstorrentScheduler>()};
         }}
};

void register_tenstorrent_plugin(bool emit_full_metrics, bool force_close_devices) {
    tt_emit_full_metrics = emit_full_metrics;
    tt_force_close_devices_after_kernel = force_close_devices;
    auto context = plugins::Context::global_context();
    docc::target::tenstorrent::register_plugin(context);
}

} // namespace sdfg::tenstorrent

namespace docc::target::tenstorrent {

using namespace sdfg::tenstorrent;
using namespace sdfg;

namespace {

template<typename Dispatcher>
void register_ttnn_dispatcher(plugins::Context& context, const data_flow::LibraryNodeCode& code) {
    context.library_node_dispatcher_registry.register_library_node_dispatcher(
        code,
        ImplementationType_TTNN,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<Dispatcher>(language_extension, function, analysis_manager, data_flow_graph, node);
        }
    );
}

} // namespace

void register_plugin(sdfg::plugins::Context& context) {
    context.map_dispatcher_registry.register_map_dispatcher(
        ScheduleType_Tenstorrent_Device::value(),
        [](codegen::LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           Map& node,
           codegen::InstrumentationPlan& instrumentation_plan,
           codegen::ArgCapturePlan& arg_capture_plan) {
            return std::make_unique<TenstorrentMapDispatcher>(
                language_extension, sdfg, analysis_manager, node, instrumentation_plan, arg_capture_plan
            );
        }
    );


    context.library_node_dispatcher_registry.register_library_node_dispatcher(
        LibraryNodeType_Tenstorrent_Offloading,
        data_flow::ImplementationType_NONE,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<
                TTDataOffloadingNodeDispatcher>(language_extension, function, analysis_manager, data_flow_graph, node);
        }
    );

    context.library_node_serializer_registry
        .register_library_node_serializer(LibraryNodeType_Tenstorrent_Offloading.value(), []() {
            return std::make_unique<TTDataOffloadingNodeSerializer>();
        });

    context.library_node_dispatcher_registry.register_library_node_dispatcher(
        LibraryNodeType_Tenstorrent_CreateDevice,
        data_flow::ImplementationType_NONE,
        [](codegen::LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<
                TTCreateDeviceDispatcher>(language_extension, function, analysis_manager, data_flow_graph, node);
        }
    );

    context.library_node_serializer_registry
        .register_library_node_serializer(LibraryNodeType_Tenstorrent_CreateDevice.value(), []() {
            return std::make_unique<TTCreateDeviceSerializer>();
        });

    // blas dispatchers
    for (const auto& impl :
         {ImplementationType_Tenstorrent_WithTransfers, ImplementationType_Tenstorrent_WithoutTransfers}) {
        context.library_node_dispatcher_registry.register_library_node_dispatcher(
            math::blas::LibraryNodeType_GEMM,
            impl,
            [](codegen::LanguageExtension& language_extension,
               const Function& function,
               analysis::AnalysisManager& analysis_manager,
               const data_flow::DataFlowGraph& data_flow_graph,
               const data_flow::LibraryNode& node) {
                return std::make_unique<blas::GEMMNodeDispatcher_Tenstorrent>(
                    language_extension,
                    function,
                    analysis_manager,
                    data_flow_graph,
                    dynamic_cast<const math::blas::GEMMNode&>(node)
                );
            }
        );

        context.library_node_dispatcher_registry.register_library_node_dispatcher(
            math::blas::LibraryNodeType_DOT,
            impl,
            [](codegen::LanguageExtension& language_extension,
               const Function& function,
               analysis::AnalysisManager& analysis_manager,
               const data_flow::DataFlowGraph& data_flow_graph,
               const data_flow::LibraryNode& node) {
                return std::make_unique<blas::DotNodeDispatcher_Tenstorrent>(
                    language_extension,
                    function,
                    analysis_manager,
                    data_flow_graph,
                    dynamic_cast<const math::blas::DotNode&>(node)
                );
            }
        );
    }
    // TT-NN dispatchers

    for (auto* code :
         {&math::tensor::LibraryNodeType_Abs,
          &math::tensor::LibraryNodeType_Exp,
          &math::tensor::LibraryNodeType_Erf,
          &math::tensor::LibraryNodeType_Sqrt,
          &math::tensor::LibraryNodeType_Rsqrt,
          &math::tensor::LibraryNodeType_ReLU,
          &math::tensor::LibraryNodeType_Sigmoid,
          &math::tensor::LibraryNodeType_Tanh,
          &math::tensor::LibraryNodeType_GELU,
          &math::tensor::LibraryNodeType_LogicalNot,
          &math::tensor::LibraryNodeType_Add,
          &math::tensor::LibraryNodeType_Sub,
          &math::tensor::LibraryNodeType_Mul,
          &math::tensor::LibraryNodeType_Div,
          &math::tensor::LibraryNodeType_Pow,
          &math::tensor::LibraryNodeType_Maximum,
          &math::tensor::LibraryNodeType_Minimum}) {
        register_ttnn_dispatcher<ttnn::ElementwiseDispatcher>(context, *code);
    }

    for (auto* code :
         {&math::tensor::LibraryNodeType_Sum,
          &math::tensor::LibraryNodeType_Mean,
          &math::tensor::LibraryNodeType_Max,
          &math::tensor::LibraryNodeType_Min,
          &math::tensor::LibraryNodeType_Std,
          &math::tensor::LibraryNodeType_Softmax}) {
        register_ttnn_dispatcher<ttnn::ReduceDispatcher>(context, *code);
    }

    register_ttnn_dispatcher<ttnn::MatMulDispatcher>(context, math::tensor::LibraryNodeType_MatMul);

    context.add_target(&tenstorrent_target);
}

} // namespace docc::target::tenstorrent
