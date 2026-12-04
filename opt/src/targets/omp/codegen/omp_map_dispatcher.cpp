#include "sdfg/targets/omp/codegen/omp_map_dispatcher.h"

#include "sdfg/targets/omp/schedule.h"

#include <sdfg/analysis/arguments_analysis.h>
#include <sdfg/analysis/base_user_visitor.h>
#include <sdfg/analysis/loop_analysis.h>
#include <sdfg/analysis/users.h>
#include <sdfg/codegen/dispatchers/node_dispatcher_registry.h>
#include <sdfg/codegen/dispatchers/sequence_dispatcher.h>
#include <sdfg/codegen/instrumentation/instrumentation_info.h>
#include <sdfg/structured_control_flow/map.h>

#include <unordered_set>

namespace sdfg {
namespace omp {

namespace {

/**
 * The variables a loop body assigns or takes the address of, which each thread must therefore not copy. As
 * analysis::PointerOverwriteAnalyzer does for pointers, writing through a variable (a memlet into its elements) is no
 * assignment of it, and neither is taking the address of an element.
 */
class AssignedVariables : public analysis::BaseUserVisitor {
public:
    std::unordered_set<std::string> assigned;

    void use_as_dst_node(
        const std::string& container,
        const data_flow::AccessNode&,
        const data_flow::Memlet& edge,
        const structured_control_flow::Block&
    ) override {
        if (edge.is_dst_write()) {
            assigned.insert(container);
        }
    }

    void use_as_src_node(
        const std::string& container,
        const data_flow::AccessNode&,
        const data_flow::Memlet& edge,
        const structured_control_flow::Block&
    ) override {
        if (edge.is_src_address_leak()) {
            assigned.insert(container);
        }
    }

    void use_as_symbol_write(
        const symbolic::Symbol& container,
        const structured_control_flow::ControlFlowNode*,
        const Element*,
        SymbolWriteLocation
    ) override {
        assigned.insert(container->get_name());
    }

    void use_as_symbol_read(
        const std::string&,
        const structured_control_flow::ControlFlowNode*,
        const Element*,
        SymbolReadLocation,
        int,
        symbolic::Expression
    ) override {
    }

    void use_as_return_src(const std::string&, const structured_control_flow::Return&) override {
    }
};

} // namespace

OMPMapDispatcher::OMPMapDispatcher(
    codegen::LanguageExtension& language_extension,
    StructuredSDFG& sdfg,
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& node,
    codegen::InstrumentationPlan& instrumentation_plan,
    codegen::ArgCapturePlan& arg_capture_plan
)
    : NodeDispatcher(language_extension, sdfg, analysis_manager, node, instrumentation_plan, arg_capture_plan),
      node_(node) {

      };

void OMPMapDispatcher::dispatch_node(
    codegen::PrettyPrinter& main_stream,
    codegen::PrettyPrinter& globals_stream,
    codegen::CodeSnippetFactory& library_snippet_factory
) {
    // Mark written locals as private
    auto& analysis_manager = analysis_manager_;
    auto& users = analysis_manager.get<analysis::Users>();
    analysis::UsersView users_view(users, node_.root());

    std::vector<std::string> locals;
    for (auto& entry : users.locals(node_.root())) {
        if (users_view.writes(entry).size() > 0 || users_view.moves(entry).size() > 0) {
            locals.push_back(entry);
        }
    }

    // The scalars and pointers the body uses but neither assigns nor addresses are copied into each thread
    // (firstprivate), as the GPU dispatchers pass them to kernels by value, rather than shared: a shared variable is
    // accessed through its address, so that with -fno-strict-aliasing every store may change an array's pointer, and
    // the loops over the array do not vectorize. The arrays themselves stay shared.
    AssignedVariables assigned_variables;
    assigned_variables.visit(node_.root());
    auto& arguments_analysis = analysis_manager.get<analysis::ArgumentsAnalysis>();
    std::vector<std::string> copies;
    for (auto& [container, argument] : arguments_analysis.arguments(analysis_manager, node_)) {
        auto type = sdfg_.type(container).type_id();
        if (container == node_.indvar()->get_name() || sdfg_.is_external(container) ||
            assigned_variables.assigned.contains(container) ||
            (type != types::TypeID::Scalar && type != types::TypeID::Pointer)) {
            continue;
        }
        copies.push_back(container);
    }

    // Generate code
    main_stream << "// Map" << std::endl;
    main_stream << "#pragma omp parallel for";

    main_stream << " schedule(";
    if (ScheduleType_OMP::omp_schedule(node_.schedule_type()) == OpenMPSchedule::Static) {
        main_stream << "static)";
    } else if (ScheduleType_OMP::omp_schedule(node_.schedule_type()) == OpenMPSchedule::Dynamic) {
        main_stream << "dynamic)";
    } else if (ScheduleType_OMP::omp_schedule(node_.schedule_type()) == OpenMPSchedule::Guided) {
        main_stream << "guided)";
    } else {
        throw std::runtime_error("Unsupported OpenMP schedule type");
    }

    if (!ScheduleType_OMP::num_threads(node_.schedule_type()).is_null()) {
        main_stream << " num_threads(";
        main_stream << language_extension_.expression(ScheduleType_OMP::num_threads(node_.schedule_type()));
        main_stream << ")";
    }

    if (locals.size() > 0) {
        main_stream << " private(" << helpers::join(locals, ", ") << ")";
    }
    if (copies.size() > 0) {
        main_stream << " firstprivate(" << helpers::join(copies, ", ") << ")";
    }
    main_stream << std::endl;
    main_stream << "for";
    main_stream << "(";
    main_stream << node_.indvar()->get_name();
    main_stream << " = ";
    main_stream << language_extension_.expression(node_.init());
    main_stream << ";";

    // Default condition
    auto condition = node_.condition();

    // OpenMP requires the loop condition to be in a simple form (no && or ||), so we rely on canonical_bound()
    auto canonical_bound = node_.canonical_bound_upper();
    if (!canonical_bound.is_null()) {
        condition = symbolic::Lt(node_.indvar(), canonical_bound);
    }
    main_stream << language_extension_.expression(condition);
    main_stream << ";";
    main_stream << node_.indvar()->get_name();
    main_stream << " = ";
    main_stream << language_extension_.expression(node_.update());
    main_stream << ")" << std::endl;
    main_stream << "{" << std::endl;

    for (auto& local : locals) {
        auto& type = sdfg_.type(local);
        if (type.storage_type().allocation() == types::StorageType::AllocationType::Managed) {
            if (type.storage_type().is_cpu_stack()) {
                main_stream << local << " = ";
                main_stream << "alloca(" << language_extension_.expression(type.storage_type().allocation_size())
                            << ")";
                main_stream << ";" << std::endl;
            } else if (type.storage_type().is_cpu_heap()) {
                main_stream << local << " = ";
                main_stream << language_extension_.external_prefix() << "malloc("
                            << language_extension_.expression(type.storage_type().allocation_size()) << ")";
                main_stream << ";" << std::endl;
            }
        }
    }

    main_stream.setIndent(main_stream.indent() + 4);
    codegen::SequenceDispatcher
        dispatcher(language_extension_, sdfg_, analysis_manager_, node_.root(), instrumentation_plan_, arg_capture_plan_);
    dispatcher.dispatch(main_stream, globals_stream, library_snippet_factory);
    main_stream.setIndent(main_stream.indent() - 4);

    for (auto& local : locals) {
        auto& type = sdfg_.type(local);
        if (type.storage_type().deallocation() == types::StorageType::AllocationType::Managed) {
            if (type.storage_type().is_cpu_heap()) {
                main_stream << language_extension_.external_prefix() << "free(" << local << ");" << std::endl;
            }
        }
    }

    main_stream << "}" << std::endl;
};

codegen::InstrumentationInfo OMPMapDispatcher::instrumentation_info() const {
    auto& loop_analysis = analysis_manager_.get<analysis::LoopAnalysis>();
    analysis::LoopInfo loop_info = loop_analysis.loop_info(&node_);

    std::unordered_map<std::string, std::string> metrics;
    return codegen::InstrumentationInfo(
        node_.element_id(),
        node_.element_type(),
        codegen::TargetType_CPU_PARALLEL,
        codegen::InstrumentationEventType::CPU,
        loop_info,
        metrics
    );
};

} // namespace omp
} // namespace sdfg
