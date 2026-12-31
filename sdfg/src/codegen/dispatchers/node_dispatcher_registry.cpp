#include "sdfg/codegen/dispatchers/node_dispatcher_registry.h"
#include "sdfg/data_flow/library_nodes/mpi_node.h"

#include <sdfg/data_flow/library_nodes/load_const_node.h>

#include "sdfg/codegen/dispatchers/block_dispatcher.h"
#include "sdfg/codegen/dispatchers/for_dispatcher.h"
#include "sdfg/codegen/dispatchers/if_else_dispatcher.h"
#include "sdfg/codegen/dispatchers/map_dispatcher.h"
#include "sdfg/codegen/dispatchers/reduce_dispatcher.h"
#include "sdfg/codegen/dispatchers/sequence_dispatcher.h"
#include "sdfg/codegen/dispatchers/while_dispatcher.h"

#include "sdfg/data_flow/library_nodes/atomic_op_node.h"
#include "sdfg/data_flow/library_nodes/barrier_local_node.h"
#include "sdfg/data_flow/library_nodes/call_node.h"
#include "sdfg/data_flow/library_nodes/invoke_node.h"
#include "sdfg/data_flow/library_nodes/math/math.h"
#include "sdfg/data_flow/library_nodes/metadata_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/stdlib.h"

namespace sdfg {
namespace codegen {

std::unique_ptr<NodeDispatcher> create_dispatcher(
    LanguageExtension& language_extension,
    StructuredSDFG& sdfg,
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::ControlFlowNode& node,
    InstrumentationPlan& instrumentation_plan,
    ArgCapturePlan& arg_capture_plan
) {
    auto dispatcher = NodeDispatcherRegistry::instance().get_dispatcher(typeid(node));
    if (dispatcher) {
        return dispatcher(language_extension, sdfg, analysis_manager, node, instrumentation_plan, arg_capture_plan);
    }

    throw std::runtime_error("Unsupported control flow node: " + std::string(typeid(node).name()));
};

void register_default_dispatchers() {
    auto& registry = NodeDispatcherRegistry::instance();

    /* Control flow dispatchers */
    registry.register_dispatcher(
        typeid(structured_control_flow::Block),
        [](LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::ControlFlowNode& node,
           InstrumentationPlan& instrumentation,
           ArgCapturePlan& arg_capture) {
            return std::make_unique<BlockDispatcher>(
                language_extension,
                sdfg,
                analysis_manager,
                static_cast<structured_control_flow::Block&>(node),
                instrumentation,
                arg_capture
            );
        }
    );
    registry.register_dispatcher(
        typeid(structured_control_flow::AssignmentBlock),
        [](LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::ControlFlowNode& node,
           InstrumentationPlan& instrumentation,
           ArgCapturePlan& arg_capture) {
            return std::make_unique<AssignmentDispatcher>(
                language_extension,
                sdfg,
                analysis_manager,
                static_cast<structured_control_flow::AssignmentBlock&>(node),
                instrumentation,
                arg_capture
            );
        }
    );
    registry.register_dispatcher(
        typeid(structured_control_flow::Sequence),
        [](LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::ControlFlowNode& node,
           InstrumentationPlan& instrumentation,
           ArgCapturePlan& arg_capture) {
            return std::make_unique<SequenceDispatcher>(
                language_extension,
                sdfg,
                analysis_manager,
                static_cast<structured_control_flow::Sequence&>(node),
                instrumentation,
                arg_capture
            );
        }
    );
    registry.register_dispatcher(
        typeid(structured_control_flow::IfElse),
        [](LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::ControlFlowNode& node,
           InstrumentationPlan& instrumentation,
           ArgCapturePlan& arg_capture) {
            return std::make_unique<IfElseDispatcher>(
                language_extension,
                sdfg,
                analysis_manager,
                static_cast<structured_control_flow::IfElse&>(node),
                instrumentation,
                arg_capture
            );
        }
    );
    registry.register_dispatcher(
        typeid(structured_control_flow::While),
        [](LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::ControlFlowNode& node,
           InstrumentationPlan& instrumentation,
           ArgCapturePlan& arg_capture) {
            return std::make_unique<WhileDispatcher>(
                language_extension,
                sdfg,
                analysis_manager,
                static_cast<structured_control_flow::While&>(node),
                instrumentation,
                arg_capture
            );
        }
    );
    registry.register_dispatcher(
        typeid(structured_control_flow::For),
        [](LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::ControlFlowNode& node,
           InstrumentationPlan& instrumentation,
           ArgCapturePlan& arg_capture) {
            return std::make_unique<ForDispatcher>(
                language_extension,
                sdfg,
                analysis_manager,
                static_cast<structured_control_flow::For&>(node),
                instrumentation,
                arg_capture
            );
        }
    );
    registry.register_dispatcher(
        typeid(structured_control_flow::Map),
        [](LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::ControlFlowNode& node,
           InstrumentationPlan& instrumentation,
           ArgCapturePlan& arg_capture) {
            return std::make_unique<MapDispatcher>(
                language_extension,
                sdfg,
                analysis_manager,
                static_cast<structured_control_flow::Map&>(node),
                instrumentation,
                arg_capture
            );
        }
    );
    registry.register_dispatcher(
        typeid(structured_control_flow::Reduce),
        [](LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::ControlFlowNode& node,
           InstrumentationPlan& instrumentation,
           ArgCapturePlan& arg_capture) {
            return std::make_unique<SchedTypeReduceDispatcher>(
                language_extension,
                sdfg,
                analysis_manager,
                static_cast<structured_control_flow::Reduce&>(node),
                instrumentation,
                arg_capture
            );
        }
    );
    registry.register_dispatcher(
        typeid(structured_control_flow::Return),
        [](LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::ControlFlowNode& node,
           InstrumentationPlan& instrumentation,
           ArgCapturePlan& arg_capture) {
            return std::make_unique<ReturnDispatcher>(
                language_extension,
                sdfg,
                analysis_manager,
                static_cast<structured_control_flow::Return&>(node),
                instrumentation,
                arg_capture
            );
        }
    );
    registry.register_dispatcher(
        typeid(structured_control_flow::Break),
        [](LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::ControlFlowNode& node,
           InstrumentationPlan& instrumentation,
           ArgCapturePlan& arg_capture) {
            return std::make_unique<BreakDispatcher>(
                language_extension,
                sdfg,
                analysis_manager,
                static_cast<structured_control_flow::Break&>(node),
                instrumentation,
                arg_capture
            );
        }
    );
    registry.register_dispatcher(
        typeid(structured_control_flow::Continue),
        [](LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::ControlFlowNode& node,
           InstrumentationPlan& instrumentation,
           ArgCapturePlan& arg_capture) {
            return std::make_unique<ContinueDispatcher>(
                language_extension,
                sdfg,
                analysis_manager,
                static_cast<structured_control_flow::Continue&>(node),
                instrumentation,
                arg_capture
            );
        }
    );

    /* Map dispatchers */
    MapDispatcherRegistry::instance().register_map_dispatcher(
        structured_control_flow::ScheduleType_Sequential::value(),
        [](LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::Map& node,
           InstrumentationPlan& instrumentation,
           ArgCapturePlan& arg_capture) {
            return std::make_unique<
                SequentialMapDispatcher>(language_extension, sdfg, analysis_manager, node, instrumentation, arg_capture);
        }
    );

    /* Reduce dispatchers */
    ReduceDispatcherRegistry::instance().register_reduce_dispatcher(
        structured_control_flow::ScheduleType_Sequential::value(),
        [](LanguageExtension& language_extension,
           StructuredSDFG& sdfg,
           analysis::AnalysisManager& analysis_manager,
           structured_control_flow::Reduce& node,
           InstrumentationPlan& instrumentation,
           ArgCapturePlan& arg_capture) {
            return std::make_unique<SequentialReduceDispatcher>(
                language_extension, sdfg, analysis_manager, node, instrumentation, arg_capture
            );
        }
    );

    // stdlib
    LibraryNodeDispatcherRegistry::instance().register_library_node_dispatcher(
        stdlib::LibraryNodeType_Alloca,
        data_flow::ImplementationType_NONE,
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<stdlib::AllocaNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const stdlib::AllocaNode&>(node)
            );
        }
    );
    LibraryNodeDispatcherRegistry::instance().register_library_node_dispatcher(
        stdlib::LibraryNodeType_Assert,
        data_flow::ImplementationType_NONE,
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<stdlib::AssertNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const stdlib::AssertNode&>(node)
            );
        }
    );
    LibraryNodeDispatcherRegistry::instance().register_library_node_dispatcher(
        stdlib::LibraryNodeType_Calloc,
        data_flow::ImplementationType_NONE,
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<stdlib::CallocNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const stdlib::CallocNode&>(node)
            );
        }
    );
    LibraryNodeDispatcherRegistry::instance().register_library_node_dispatcher(
        stdlib::LibraryNodeType_Free,
        data_flow::ImplementationType_NONE,
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<stdlib::FreeNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const stdlib::FreeNode&>(node)
            );
        }
    );
    LibraryNodeDispatcherRegistry::instance().register_library_node_dispatcher(
        stdlib::LibraryNodeType_Malloc,
        data_flow::ImplementationType_NONE,
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<stdlib::MallocNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const stdlib::MallocNode&>(node)
            );
        }
    );
    LibraryNodeDispatcherRegistry::instance().register_library_node_dispatcher(
        stdlib::LibraryNodeType_Memcpy,
        data_flow::ImplementationType_NONE,
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<stdlib::MemcpyNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const stdlib::MemcpyNode&>(node)
            );
        }
    );
    LibraryNodeDispatcherRegistry::instance().register_library_node_dispatcher(
        stdlib::LibraryNodeType_Memmove,
        data_flow::ImplementationType_NONE,
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<stdlib::MemmoveNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const stdlib::MemmoveNode&>(node)
            );
        }
    );
    LibraryNodeDispatcherRegistry::instance().register_library_node_dispatcher(
        stdlib::LibraryNodeType_Memset,
        data_flow::ImplementationType_NONE,
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<stdlib::MemsetNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const stdlib::MemsetNode&>(node)
            );
        }
    );
    LibraryNodeDispatcherRegistry::instance().register_library_node_dispatcher(
        stdlib::LibraryNodeType_Trap,
        data_flow::ImplementationType_NONE,
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<stdlib::TrapNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const stdlib::TrapNode&>(node)
            );
        }
    );
    LibraryNodeDispatcherRegistry::instance().register_library_node_dispatcher(
        stdlib::LibraryNodeType_Unreachable,
        data_flow::ImplementationType_NONE,
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<stdlib::UnreachableNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const stdlib::UnreachableNode&>(node)
            );
        }
    );

    // CallNode
    for (const auto& code : {data_flow::LibraryNodeType_Call, data_flow::MPINode::Code}) {
        LibraryNodeDispatcherRegistry::instance().register_library_node_dispatcher(
            code,
            data_flow::ImplementationType_NONE,
            [](LanguageExtension& language_extension,
               const Function& function,
               analysis::AnalysisManager& analysis_manager,
               const data_flow::DataFlowGraph& data_flow_graph,
               const data_flow::LibraryNode& node) {
                return std::make_unique<data_flow::CallNodeDispatcher>(
                    language_extension,
                    function,
                    analysis_manager,
                    data_flow_graph,
                    dynamic_cast<const data_flow::CallNode&>(node)
                );
            }
        );
    }
    for (const auto& code : {data_flow::LibraryNodeType_Invoke, data_flow::MPIInvokeNode::Code}) {
        LibraryNodeDispatcherRegistry::instance().register_library_node_dispatcher(
            code,
            data_flow::ImplementationType_NONE,
            [](LanguageExtension& language_extension,
               const Function& function,
               analysis::AnalysisManager& analysis_manager,
               const data_flow::DataFlowGraph& data_flow_graph,
               const data_flow::LibraryNode& node) {
                return std::make_unique<data_flow::InvokeNodeDispatcher>(
                    language_extension,
                    function,
                    analysis_manager,
                    data_flow_graph,
                    dynamic_cast<const data_flow::InvokeNode&>(node)
                );
            }
        );
    }


    auto& libNodeRegistry = LibraryNodeDispatcherRegistry::instance();
    libNodeRegistry.register_library_node_dispatcher(
        data_flow::LibraryNodeType_AtomicScalarOp,
        data_flow::AtomicScalarOpCPUImpl::implementation_type(),
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<data_flow::AtomicScalarOpCPUNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const data_flow::AtomicScalarOpNode&>(node)
            );
        }
    );

    libNodeRegistry.register_library_node_dispatcher(
        data_flow::LibraryNodeType_AtomicScalarOp,
        data_flow::AtomicScalarOpCudaImpl::implementation_type(),
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<data_flow::AtomicScalarOpGPUNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const data_flow::AtomicScalarOpNode&>(node)
            );
        }
    );

    libNodeRegistry.register_library_node_dispatcher(
        data_flow::LibraryNodeType_AtomicScalarOp,
        data_flow::AtomicScalarOpRocmImpl::implementation_type(),
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<data_flow::AtomicScalarOpGPUNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const data_flow::AtomicScalarOpNode&>(node)
            );
        }
    );

    // Metadata
    LibraryNodeDispatcherRegistry::instance().register_library_node_dispatcher(
        data_flow::LibraryNodeType_Metadata,
        data_flow::ImplementationType_NONE,
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<data_flow::MetadataDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const data_flow::MetadataNode&>(node)
            );
        }
    );

    // LoadConst
    LibraryNodeDispatcherRegistry::instance().register_library_node_dispatcher(
        data_flow::LibraryNodeType_LoadConst,
        data_flow::ImplementationType_NONE,
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<data_flow::LoadConstNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const data_flow::LoadConstNode&>(node)
            );
        }
    );

    // Math

    // CMath
    LibraryNodeDispatcherRegistry::instance().register_library_node_dispatcher(
        math::cmath::LibraryNodeType_CMath,
        data_flow::ImplementationType_NONE,
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<math::cmath::CMathNodeDispatcher>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const math::cmath::CMathNode&>(node)
            );
        }
    );

    // Dot - BLAS
    LibraryNodeDispatcherRegistry::instance().register_library_node_dispatcher(
        math::blas::LibraryNodeType_DOT,
        math::blas::ImplementationType_BLAS,
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<math::blas::DotNodeDispatcher_BLAS>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const math::blas::DotNode&>(node)
            );
        }
    );

    // GEMM - BLAS
    LibraryNodeDispatcherRegistry::instance().register_library_node_dispatcher(
        math::blas::LibraryNodeType_GEMM,
        math::blas::ImplementationType_BLAS,
        [](LanguageExtension& language_extension,
           const Function& function,
           analysis::AnalysisManager& analysis_manager,
           const data_flow::DataFlowGraph& data_flow_graph,
           const data_flow::LibraryNode& node) {
            return std::make_unique<math::blas::GEMMNodeDispatcher_BLAS>(
                language_extension,
                function,
                analysis_manager,
                data_flow_graph,
                dynamic_cast<const math::blas::GEMMNode&>(node)
            );
        }
    );
}

} // namespace codegen
} // namespace sdfg
