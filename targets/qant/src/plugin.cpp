#include "docc/qant/plugin.h"
#include "docc/qant/blas/gemm.h"
#include "docc/qant/dataflow/library_nodes/math/tensor/conv_node.h"
#include "docc/qant/dataflow/library_nodes/math/tensor/elementwise_ops/qant_elementwise_base_serializer.h"
#include "docc/qant/dataflow/library_nodes/math/tensor/elementwise_ops/relu_node.h"
#include "docc/qant/dataflow/library_nodes/math/tensor/elementwise_ops/sigmoid_node.h"
#include "docc/qant/dataflow/library_nodes/math/tensor/matmul_node.h"
#include "docc/qant/dataflow/library_nodes/math/tensor/pooling_node.h"
#include "docc/qant/passes/remapping_pass.h"
#include "docc/qant/qant.h"
#include "docc/qant/qant_offloaded_visitor.h"
#include "docc/qant/tensor/conv.h"
#include "docc/qant/tensor/matmul.h"
#include "docc/qant/tensor/pooling.h"
#include "docc/qant/tensor/relu.h"
#include "docc/qant/toolkit_version.h"
#include "sdfg/codegen/code_generators/cpp_code_generator.h"
#include "sdfg/passes/pipeline.h"
#include "sdfg/scheduling/sdfg/passthrough_scheduler.h"
#include "sdfg/structured_sdfg.h"

#include <dlfcn.h>
#include <iomanip>
#include <optional>
#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/data_flow/library_nodes/math/blas/gemm_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/conv_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/relu_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/pooling_node.h>
#include <sdfg/passes/targets/target_mapping_pass.h>
#include <sdfg/plugins/targets.h>

#include "docc/qant/tensor/batchnorm_dispatcher.h"
#include "docc/qant/tensor/sigmoid_dispatcher.h"
#include "sdfg/data_flow/library_nodes/math/tensor/batchnorm_node.h"
#include "sdfg/visualizer/dot_visualizer.h"

#include <docc/compile/src_file_compiler_builder.h>
#include <docc/target/docc_target.h>


namespace docc {
namespace qant {

docc::target::DoccTarget qant_target{
    .api_ver = docc::target::DoccTarget::NEWEST_API_VER,
    .short_name = "qant",
    .apply_additional_compile_options = [](compile::SrcFileCompilerBuilder& builder) -> bool {
        warn_if_deprecated_toolkit();
        builder.set_compiler("g++");
        builder.add_compile_option("-std=c++23");
        builder.add_link_option("-lqant_native_computing_toolkit");
        return true;
    },
    .apply_expand_time_mapping = [](sdfg::builder::StructuredSDFGBuilder& builder,
                                    sdfg::analysis::AnalysisManager& analysis_manager,
                                    const docc::target::TargetOptions& options) -> bool {
        // Run expansion pass
        sdfg::passes::QantRemappingPass remapping;
        remapping.run(builder, analysis_manager);

        ReduceQuantizationPass reduceQuantizationPass;
        reduceQuantizationPass.run(builder, analysis_manager);
        return true;
    },
    .scheduling =
        {.create_sdfg_scheduler =
             [](const docc::target::TargetOptions&) -> std::unique_ptr<sdfg::passes::scheduler::SDFGScheduler> {
             return std::make_unique<sdfg::scheduling::sdfg::PassthroughScheduler>();
         },
         .create_loop_schedulers = [](const docc::target::TargetOptions&)
             -> std::vector<std::shared_ptr<sdfg::passes::scheduler::LoopScheduler>> {
             return {};
         }},
};

void register_plugin(sdfg::plugins::Context& context) {
    // Register Q.ANT GEMM dispatcher
    context.library_node_dispatcher_registry.register_library_node_dispatcher(
        sdfg::math::blas::LibraryNodeType_GEMM,
        ImplementationType_QANT,
        [](sdfg::codegen::LanguageExtension& language_extension,
           const sdfg::Function& function,
           sdfg::analysis::AnalysisManager& analysis_manager,
           const sdfg::data_flow::DataFlowGraph& data_flow_graph,
           const sdfg::data_flow::LibraryNode& node) {
            return std::make_unique<docc::qant::blas::GEMMNodeDispatcher_QANT>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const sdfg::math::blas::GEMMNode&>(node)
            );
        }
    );

    // Register Q.ANT MatMul dispatcher
    context.library_node_dispatcher_registry.register_library_node_dispatcher(
        sdfg::math::tensor::LibraryNodeType_QantMatMul,
        ImplementationType_QANT,
        [](sdfg::codegen::LanguageExtension& language_extension,
           const sdfg::Function& function,
           sdfg::analysis::AnalysisManager& analysis_manager,
           const sdfg::data_flow::DataFlowGraph& data_flow_graph,
           const sdfg::data_flow::LibraryNode& node) {
            return std::make_unique<docc::qant::tensor::MatMulNodeDispatcher_QANT>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const sdfg::math::tensor::QantMatMulNode&>(node)
            );
        }
    );

    // Register QantMatMul serializer
    context.library_node_serializer_registry
        .register_library_node_serializer(sdfg::math::tensor::LibraryNodeType_QantMatMul.value(), []() {
            return std::make_unique<sdfg::math::tensor::QantMatMulNodeSerializer>();
        });

    // Register Q.ANT Conv dispatcher
    context.library_node_dispatcher_registry.register_library_node_dispatcher(
        sdfg::math::tensor::LibraryNodeType_QantConv,
        ImplementationType_QANT,
        [](sdfg::codegen::LanguageExtension& language_extension,
           const sdfg::Function& function,
           sdfg::analysis::AnalysisManager& analysis_manager,
           const sdfg::data_flow::DataFlowGraph& data_flow_graph,
           const sdfg::data_flow::LibraryNode& node) {
            return std::make_unique<docc::qant::tensor::ConvNodeDispatcher_QANT>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const sdfg::math::tensor::QantConvNode&>(node)
            );
        }
    );

    // Register QantConv serializer
    context.library_node_serializer_registry
        .register_library_node_serializer(sdfg::math::tensor::LibraryNodeType_QantConv.value(), []() {
            return std::make_unique<sdfg::math::tensor::QantConvNodeSerializer>();
        });

    // Register Q.ANT Pooling dispatcher
    context.library_node_dispatcher_registry.register_library_node_dispatcher(
        sdfg::math::tensor::LibraryNodeType_QantPooling,
        ImplementationType_QANT,
        [](sdfg::codegen::LanguageExtension& language_extension,
           const sdfg::Function& function,
           sdfg::analysis::AnalysisManager& analysis_manager,
           const sdfg::data_flow::DataFlowGraph& data_flow_graph,
           const sdfg::data_flow::LibraryNode& node) {
            return std::make_unique<docc::qant::tensor::PoolingNodeDispatcher_QANT>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const sdfg::math::tensor::PoolingNode&>(node)
            );
        }
    );

    // Register QantPooling serializer
    context.library_node_serializer_registry
        .register_library_node_serializer(sdfg::math::tensor::LibraryNodeType_QantPooling.value(), []() {
            return std::make_unique<sdfg::math::tensor::QantPoolingNodeSerializer>();
        });

    // Register Q.ANT ReLU dispatcher
    context.library_node_dispatcher_registry.register_library_node_dispatcher(
        sdfg::math::tensor::LibraryNodeType_QantReLU,
        ImplementationType_QANT,
        [](sdfg::codegen::LanguageExtension& language_extension,
           const sdfg::Function& function,
           sdfg::analysis::AnalysisManager& analysis_manager,
           const sdfg::data_flow::DataFlowGraph& data_flow_graph,
           const sdfg::data_flow::LibraryNode& node) {
            return std::make_unique<docc::qant::tensor::ReLUNodeDispatcher_QANT>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const sdfg::math::tensor::QantReLUNode&>(node)
            );
        }
    );

    // Register Q.ANT Sigmoid dispatcher
    context.library_node_dispatcher_registry.register_library_node_dispatcher(
        sdfg::math::tensor::LibraryNodeType_QantSigmoid,
        ImplementationType_QANT,
        [](sdfg::codegen::LanguageExtension& language_extension,
           const sdfg::Function& function,
           sdfg::analysis::AnalysisManager& analysis_manager,
           const sdfg::data_flow::DataFlowGraph& data_flow_graph,
           const sdfg::data_flow::LibraryNode& node) {
            return std::make_unique<docc::qant::tensor::SigmoidNodeDispatcher_QANT>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const sdfg::math::tensor::QantSigmoidNode&>(node)
            );
        }
    );

    // Register Q.ANT Batchnorm dispatcher
    context.library_node_dispatcher_registry.register_library_node_dispatcher(
        sdfg::math::tensor::LibraryNodeType_BatchNorm,
        ImplementationType_QANT,
        [](sdfg::codegen::LanguageExtension& language_extension,
           const sdfg::Function& function,
           sdfg::analysis::AnalysisManager& analysis_manager,
           const sdfg::data_flow::DataFlowGraph& data_flow_graph,
           const sdfg::data_flow::LibraryNode& node) {
            return std::make_unique<docc::qant::tensor::BatchnormNodeDispatcher_QANT>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const sdfg::math::tensor::BatchNormNode&>(node)
            );
        }
    );

    // Register QantReLU serializer
    context.library_node_serializer_registry
        .register_library_node_serializer(sdfg::math::tensor::LibraryNodeType_QantReLU.value(), []() {
            return std::make_unique<
                sdfg::math::tensor::QantElementWiseBaseSerializer<sdfg::math::tensor::QantReLUNode>>();
        });

    // Register QantSigmoid serializer
    context.library_node_serializer_registry
        .register_library_node_serializer(sdfg::math::tensor::LibraryNodeType_QantSigmoid.value(), []() {
            return std::make_unique<
                sdfg::math::tensor::QantElementWiseBaseSerializer<sdfg::math::tensor::QantSigmoidNode>>();
        });

    context.add_target(&qant_target);
};

void expand(sdfg::StructuredSDFG& sdfg) {
}

void schedule(sdfg::StructuredSDFG& sdfg, const std::string& category) {
    sdfg::builder::StructuredSDFGBuilder builder(sdfg);
    sdfg::analysis::AnalysisManager analysis_manager(sdfg);
}

namespace fs = std::filesystem;

#define DOCC_CXX_COMPILER "g++"

namespace {
void _anchor() {
}
} // namespace

struct SnippetMetadata {
    std::string name;
    std::string extension;
};

void analyze_offloading(sdfg::StructuredSDFG& sdfg) {
    std::cout << "=== Offloading Analysis ===" << std::endl;

    // ── Collect Qant-offloaded nodes ────────────────────────────────────
    QantOffloadedVisitor visitor;
    visitor.dispatch(sdfg.root());

    const auto& offloaded = visitor.offloaded();
    if (offloaded.empty()) {
        std::cout << "  No Qant-offloaded library nodes found." << std::endl;
        std::cout << "===========================" << std::endl;
        return;
    }

    std::cout << "  Offloaded library nodes: " << offloaded.size() << std::endl;

    // ── Accumulate offloaded FLOPs, grouped by operator code ────────────
    // Preserves insertion order via a vector of keys.
    struct GroupAccum {
        sdfg::symbolic::Expression flops = sdfg::symbolic::zero();
        size_t count = 0;
        bool available = true;
    };
    std::vector<std::string> group_order;
    std::unordered_map<std::string, GroupAccum> groups;

    sdfg::symbolic::Expression offloaded_flops = sdfg::symbolic::zero();
    bool offloaded_available = true;

    for (const auto& info : offloaded) {
        std::string node_name = info.node->toStr();
        std::string op_code = info.node->code().value();

        // Flag loop nesting — we don't expect this yet and would need to
        // account for trip counts if it ever happens.
        if (info.enclosing_loop != nullptr) {
            std::cout << "    [WARN] " << node_name << "  — inside a loop; offloaded flop total may be inaccurate"
                      << std::endl;
        }

        // Ensure the group exists and track insertion order.
        if (groups.find(op_code) == groups.end()) {
            group_order.push_back(op_code);
        }
        auto& group = groups[op_code];
        group.count++;

        auto node_flops = info.node->flop();
        if (node_flops.is_null()) {
            std::cout << "    [!] " << node_name << "  — flop count unavailable" << std::endl;
            offloaded_available = false;
            group.available = false;
            continue;
        }

        offloaded_flops = sdfg::symbolic::add(offloaded_flops, node_flops);
        group.flops = sdfg::symbolic::add(group.flops, node_flops);
    }

    // ── Per-operator subtotals ──────────────────────────────────────────
    std::cout << "  Per-operator breakdown:" << std::endl;
    for (const auto& op_code : group_order) {
        const auto& group = groups.at(op_code);
        std::cout << "    " << op_code << " (" << group.count << " node" << (group.count != 1 ? "s" : "") << "): ";
        if (group.available) {
            std::cout << group.flops->__str__();
        } else {
            std::cout << "incomplete (" << group.flops->__str__() << " + unknown)";
        }
        std::cout << std::endl;
    }

    // ── Summary ─────────────────────────────────────────────────────────
    std::cout << "  Offloaded FLOPs: ";
    if (offloaded_available) {
        std::cout << offloaded_flops->__str__();
    } else {
        std::cout << "incomplete (" << offloaded_flops->__str__() << " + unknown contributions)";
    }
    std::cout << std::endl;

    std::cout << "===========================" << std::endl;
}

void before_compile_hook(
    sdfg::StructuredSDFG& sdfg,
    const std::string& output_folder,
    const std::string& target,
    const std::string& instrumentation_mode,
    bool capture_args
) {
    analyze_offloading(sdfg);
}


} // namespace qant
} // namespace docc
