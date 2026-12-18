#include "sdfg/codegen/dispatchers/block_dispatcher.h"

#include "sdfg/analysis/type_analysis.h"

#include "sdfg/analysis/loop_analysis.h"
#include "sdfg/codegen/dispatchers/node_dispatcher_registry.h"
#include "sdfg/codegen/instrumentation/instrumentation_info.h"
#include "sdfg/types/structure.h"
#include "sdfg/types/utils.h"

namespace sdfg {
namespace codegen {

namespace {

// Native GPU half/bf16 types (e.g. hip_bfloat16) have no implicit conversion from a double (or float)
// literal, so low-precision floating-point constants are cast explicitly to the target type via float.
std::string constant_literal(LanguageExtension& lang, const std::string& literal, types::PrimitiveType type) {
    if (types::is_floating_point(type) && types::bit_width(type) <= 32) {
        return "(" + lang.primitive_type(type) + ")(" + literal + ")";
    }
    return literal;
}

/// Whether a pointer of type @p value (nullptr: unknown) assigned to a location of type @p target needs a cast:
/// @p target is a pointer with a pointee that @p value does not have.
bool needs_pointer_cast(const types::IType& target, const types::IType* value) {
    auto* to = dynamic_cast<const types::Pointer*>(&target);
    if (to == nullptr || !to->has_pointee_type()) {
        return false;
    }
    auto* from = dynamic_cast<const types::Pointer*>(value);
    return !(from && from->has_pointee_type() && from->pointee_type() == to->pointee_type());
}

} // namespace

BlockDispatcher::BlockDispatcher(
    LanguageExtension& language_extension,
    StructuredSDFG& sdfg,
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Block& node,
    InstrumentationPlan& instrumentation_plan,
    ArgCapturePlan& arg_capture_plan
)
    : sdfg::codegen::
          NodeDispatcher(language_extension, sdfg, analysis_manager, node, instrumentation_plan, arg_capture_plan),
      node_(node) {

      };

void BlockDispatcher::dispatch_node(
    PrettyPrinter& main_stream, PrettyPrinter& globals_stream, CodeSnippetFactory& library_snippet_factory
) {
    if (node_.dataflow().nodes().empty()) {
        return;
    }

    DataFlowDispatcher
        dispatcher(this->language_extension_, sdfg_, analysis_manager_, node_.dataflow(), instrumentation_plan_);
    dispatcher.dispatch(main_stream, globals_stream, library_snippet_factory);
}

AssignmentDispatcher::AssignmentDispatcher(
    LanguageExtension& language_extension,
    StructuredSDFG& sdfg,
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::AssignmentBlock& node,
    InstrumentationPlan& instrumentation_plan,
    ArgCapturePlan& arg_capture_plan
)
    : NodeDispatcher(language_extension, sdfg, analysis_manager, node, instrumentation_plan, arg_capture_plan),
      node_(node) {
}

void AssignmentDispatcher::dispatch_node(
    PrettyPrinter& main_stream, PrettyPrinter& globals_stream, CodeSnippetFactory& library_snippet_factory
) {
    auto& assignments = node_.assignments();
    if (!assignments.empty()) {
        auto scope = language_extension_.begin_scope(main_stream);
        for (auto assign : assignments) {
            auto lhs = language_extension_.expression(assign.first);
            auto rhs = language_extension_.expression(assign.second);
            if (sdfg_.kind(assign.first->get_name()) == types::TypeID::Scalar) {
                auto& scalar = sdfg_.scalar_type(assign.first->get_name());
                main_stream << language_extension_.converting_assignment(lhs, scalar, rhs) << std::endl;
            } else {
                main_stream << language_extension_.assignment(lhs, rhs) << std::endl;
            }
        }
        language_extension_.end(main_stream, scope);
    }
}

DataFlowDispatcher::DataFlowDispatcher(
    LanguageExtension& language_extension,
    const Function& sdfg,
    analysis::AnalysisManager& analysis_manager,
    const data_flow::DataFlowGraph& data_flow_graph,
    const InstrumentationPlan& instrumentation_plan
)
    : language_extension_(language_extension), function_(sdfg), analysis_manager_(analysis_manager),
      data_flow_graph_(data_flow_graph), instrumentation_plan_(instrumentation_plan) {

      };

void DataFlowDispatcher::
    dispatch(PrettyPrinter& stream, PrettyPrinter& globals_stream, CodeSnippetFactory& library_snippet_factory) {
    // Dispatch code nodes in topological order
    auto nodes = this->data_flow_graph_.topological_sort();
    for (auto& node : nodes) {
        if (auto tasklet = dynamic_cast<const data_flow::Tasklet*>(node)) {
            this->dispatch_tasklet(stream, *tasklet);
        } else if (auto libnode = dynamic_cast<const data_flow::LibraryNode*>(node)) {
            this->dispatch_library_node(stream, globals_stream, library_snippet_factory, *libnode);
        } else if (auto access_node = dynamic_cast<const data_flow::AccessNode*>(node)) {
            for (auto& edge : this->data_flow_graph_.out_edges(*access_node)) {
                if (edge.type() == data_flow::MemletType::Reference) {
                    this->dispatch_ref(stream, edge);
                } else if (edge.type() == data_flow::MemletType::Dereference_Src) {
                    this->dispatch_deref_src(stream, edge);
                } else if (edge.type() == data_flow::MemletType::Dereference_Dst) {
                    this->dispatch_deref_dst(stream, edge);
                }
            }
        } else {
            throw InvalidSDFGException("Codegen: Node type not supported");
        }
    }
};

void DataFlowDispatcher::dispatch_ref(PrettyPrinter& stream, const data_flow::Memlet& memlet) {
    auto scope = this->language_extension_.begin_scope(stream);

    auto& src = dynamic_cast<const data_flow::AccessNode&>(memlet.src());
    auto& dst = dynamic_cast<const data_flow::AccessNode&>(memlet.dst());

    auto& subset = memlet.subset();
    auto& base_type = memlet.base_type();

    std::string src_name = this->language_extension_.access_node(src);
    std::string value;
    if (dynamic_cast<const data_flow::ConstantNode*>(&src)) {
        value = src_name + this->language_extension_.subset(base_type, subset);
    } else if (base_type.type_id() == types::TypeID::Pointer && !subset.empty()) {
        value =
            this->language_extension_
                .element_address("(" + this->language_extension_.type_cast(src_name, base_type) + ")", base_type, subset);
    } else {
        value = this->language_extension_.element_address(src_name, base_type, subset);
    }
    if (!dynamic_cast<const data_flow::ConstantNode*>(&dst) && !this->function_.is_external(dst.data()) &&
        this->function_.kind(dst.data()) == types::TypeID::Pointer) {
        auto& declaration = this->analysis_manager_.get<analysis::TypeAnalysis>().declaration(dst.data());
        auto& declared = static_cast<const types::Pointer&>(declaration);
        if (declared.has_pointee_type() &&
            !(declared.pointee_type() == *types::infer_type(this->function_, base_type, subset))) {
            value = this->language_extension_.type_cast(value, declaration);
        }
    }
    stream << this->language_extension_.assignment(this->language_extension_.access_node(dst), value) << std::endl;

    this->language_extension_.end(stream, scope);
};

void DataFlowDispatcher::dispatch_deref_src(PrettyPrinter& stream, const data_flow::Memlet& memlet) {
    auto scope = this->language_extension_.begin_scope(stream);

    auto& src = dynamic_cast<const data_flow::AccessNode&>(memlet.src());
    auto& dst = dynamic_cast<const data_flow::AccessNode&>(memlet.dst());
    auto dst_kind = this->function_.kind(dst.data());
    auto& base_type = static_cast<const types::Pointer&>(memlet.base_type());

    std::string dst_name = this->language_extension_.access_node(dst);
    std::string src_name = this->language_extension_.access_node(src);
    switch (dst_kind) {
        // first-class values
        case types::TypeID::Scalar:
        case types::TypeID::Pointer: {
            std::string value = this->language_extension_
                                    .dereference("(" + this->language_extension_.type_cast(src_name, base_type) + ")");
            if (dst_kind == types::TypeID::Pointer && !this->function_.is_external(dst.data())) {
                auto& declaration = this->analysis_manager_.get<analysis::TypeAnalysis>().declaration(dst.data());
                auto* slot = base_type.has_pointee_type() ? &base_type.pointee_type() : nullptr;
                if (needs_pointer_cast(declaration, slot)) {
                    value = this->language_extension_.type_cast(value, declaration);
                }
            }
            stream << this->language_extension_.assignment(dst_name, value);
            break;
        }
        // composite values
        case types::TypeID::Array:
        case types::TypeID::Structure: {
            stream << this->language_extension_.copy_bytes(
                this->language_extension_.address_of(dst_name),
                "(" + src_name + ")",
                this->language_extension_.size_of(dst_name)
            );
            break;
        }
        case types::TypeID::Reference:
        case types::TypeID::Function: {
            throw InvalidSDFGException("Memlet: Dereference memlets cannot have reference or function destination types");
        }
        case types::TypeID::Tensor: {
            throw InvalidSDFGException(
                "Memlet: Dereference memlets cannot have tensor destination types. Tensors must be lowered to pointers "
                "before code generation."
            );
        }
    }
    stream << std::endl;

    this->language_extension_.end(stream, scope);
};

void DataFlowDispatcher::dispatch_deref_dst(PrettyPrinter& stream, const data_flow::Memlet& memlet) {
    auto scope = this->language_extension_.begin_scope(stream);

    auto& src = dynamic_cast<const data_flow::AccessNode&>(memlet.src());
    auto& dst = dynamic_cast<const data_flow::AccessNode&>(memlet.dst());
    types::TypeID src_kind;
    if (auto const_node = dynamic_cast<const data_flow::ConstantNode*>(&src)) {
        src_kind = const_node->type().type_id();
    } else {
        src_kind = this->function_.kind(src.data());
    }
    auto& base_type = static_cast<const types::Pointer&>(memlet.base_type());

    std::string src_name = this->language_extension_.access_node(src);
    std::string dst_name = this->language_extension_.access_node(dst);
    switch (src_kind) {
        // first-class values
        case types::TypeID::Scalar:
        case types::TypeID::Pointer: {
            std::string value = src_name;
            if (src_kind == types::TypeID::Pointer && base_type.has_pointee_type() &&
                !dynamic_cast<const data_flow::ConstantNode*>(&src)) {
                auto& declaration = this->analysis_manager_.get<analysis::TypeAnalysis>().declaration(src.data());
                if (needs_pointer_cast(base_type.pointee_type(), &declaration)) {
                    value = this->language_extension_.type_cast(value, base_type.pointee_type());
                }
            }
            stream << this->language_extension_.assignment(
                this->language_extension_
                    .dereference("(" + this->language_extension_.type_cast(dst_name, base_type) + ")"),
                value
            );
            break;
        }
        // composite values
        case types::TypeID::Array:
        case types::TypeID::Structure: {
            stream << this->language_extension_.copy_bytes(
                "(" + dst_name + ")",
                this->language_extension_.address_of(src_name),
                this->language_extension_.size_of(src_name)
            );
            break;
        }
        case types::TypeID::Function:
        case types::TypeID::Reference: {
            throw InvalidSDFGException("Memlet: Dereference memlets cannot have source of type Function or Reference");
        }
        case types::TypeID::Tensor: {
            throw InvalidSDFGException(
                "Memlet: Dereference memlets cannot have tensor source types. Tensors must be lowered to pointers "
                "before code generation."
            );
        }
    }
    stream << std::endl;

    this->language_extension_.end(stream, scope);
};

void DataFlowDispatcher::dispatch_tasklet(PrettyPrinter& stream, const data_flow::Tasklet& tasklet) {
    auto scope = this->language_extension_.begin_scope(stream);

    bool is_unsigned = data_flow::is_unsigned(tasklet.code());

    for (auto* iedge : this->data_flow_graph_.in_edges_by_connector(tasklet)) {
        auto& src = dynamic_cast<const data_flow::AccessNode&>(iedge->src());
        std::string src_name = this->language_extension_.access_node(src);

        std::string conn = this->language_extension_.identifier(iedge->dst_conn());
        auto conn_type = iedge->result_type(this->function_);
        auto& conn_type_scalar = dynamic_cast<const types::Scalar&>(*conn_type);

        // Reinterpret cast for opaque pointers
        std::string value;
        if (dynamic_cast<const data_flow::ConstantNode*>(&src) &&
            types::is_floating_point(conn_type_scalar.primitive_type())) {
            value = constant_literal(this->language_extension_, src_name, conn_type_scalar.primitive_type());
        } else if (iedge->base_type().type_id() == types::TypeID::Pointer) {
            value = "(" + this->language_extension_.type_cast(src_name, iedge->base_type()) + ")";
        } else {
            value = src_name;
        }
        value += this->language_extension_.subset(iedge->base_type(), iedge->subset());

        if (is_unsigned) {
            types::Scalar conn_type_unsigned(types::as_unsigned(conn_type_scalar.primitive_type()));
            stream << this->language_extension_.local_declaration(conn, conn_type_unsigned, value) << std::endl;
        } else {
            types::Scalar conn_type_compute(this->language_extension_.compute_type(conn_type_scalar.primitive_type()));
            stream << this->language_extension_.local_declaration(conn, conn_type_compute, value) << std::endl;
        }
    }

    auto& oedge = *this->data_flow_graph_.out_edges(tasklet).begin();
    std::string out_conn = this->language_extension_.identifier(oedge.src_conn());
    auto out_conn_type = oedge.result_type(this->function_);
    auto& out_conn_type_scalar = dynamic_cast<const types::Scalar&>(*out_conn_type);
    std::string out_decl;
    if (is_unsigned) {
        types::Scalar out_conn_type_unsigned(types::as_unsigned(out_conn_type_scalar.primitive_type()));
        out_decl = this->language_extension_.local_declaration(out_conn, out_conn_type_unsigned);
    } else {
        types::Scalar out_conn_type_compute(this->language_extension_
                                                .compute_type(out_conn_type_scalar.primitive_type()));
        out_decl = this->language_extension_.local_declaration(out_conn, out_conn_type_compute);
    }
    if (!out_decl.empty()) {
        stream << out_decl << std::endl;
    }


    stream << std::endl;
    stream << this->language_extension_.assignment(out_conn, this->language_extension_.tasklet(tasklet)) << std::endl;
    stream << std::endl;

    // Write back
    for (auto& oedge : this->data_flow_graph_.out_edges_by_connector(tasklet)) {
        auto& dst = dynamic_cast<const data_flow::AccessNode&>(oedge->dst());

        std::string dst_name = this->language_extension_.access_node(dst);

        // Reinterpret cast for opaque pointers
        std::string target;
        if (oedge->base_type().type_id() == types::TypeID::Pointer) {
            target = "(" + this->language_extension_.type_cast(dst_name, oedge->base_type()) + ")";
        } else {
            target = dst_name;
        }
        target += this->language_extension_.subset(oedge->base_type(), oedge->subset());

        stream << this->language_extension_.assignment(target, this->language_extension_.identifier(oedge->src_conn()))
               << std::endl;
    }

    this->language_extension_.end(stream, scope);
};

void DataFlowDispatcher::dispatch_library_node(
    PrettyPrinter& stream,
    PrettyPrinter& globals_stream,
    CodeSnippetFactory& library_snippet_factory,
    const data_flow::LibraryNode& libnode
) {
    auto dispatcher_id = libnode.code().value() + "::" + this->language_extension_.library_node_implementation(libnode);
    auto dispatcher_fn = LibraryNodeDispatcherRegistry::instance().get_library_node_dispatcher(dispatcher_id);
    if (dispatcher_fn) {
        auto dispatcher = dispatcher_fn(
            this->language_extension_, this->function_, this->analysis_manager_, this->data_flow_graph_, libnode
        );
        auto applied = dispatcher->begin_node(stream);

        bool should_instrument = this->instrumentation_plan_.should_instrument(libnode);
        std::optional<InstrumentationInfo> instrument_info;
        if (should_instrument) {
            instrument_info = dispatcher->instrumentation_info();
            instrument_info->set_sampling(this->instrumentation_plan_.sampling());
            this->instrumentation_plan_
                .begin_instrumentation(libnode, stream, language_extension_, instrument_info.value());
        }

        dispatcher->dispatch(stream, globals_stream, library_snippet_factory);

        if (should_instrument) {
            this->instrumentation_plan_
                .end_instrumentation(libnode, stream, language_extension_, instrument_info.value());
        }
        dispatcher->end_node(stream, applied);
    } else {
        throw std::runtime_error("No library node dispatcher found for library node id: " + dispatcher_id);
    }
};

/// @brief The expression a library node reads input @p iedge with: the access, cast to the memlet's pointer type if
/// that differs from the declaration of the accessed container (analysis::TypeAnalysis::declaration).
std::string resolve_input_edge_to_expression(
    const data_flow::Memlet& iedge,
    const Function& function,
    const analysis::TypeAnalysis& type_analysis,
    LanguageExtension& language_extension
) {
    auto& src = iedge.src();
    std::string src_name;
    if (auto* access_node = dynamic_cast<const data_flow::AccessNode*>(&src)) {
        src_name = language_extension.access_node(*access_node);
    } else {
        throw InvalidSDFGException(
            "Edge does not start at access-node: " + std::to_string(iedge.element_id()) + ", but #" +
            std::to_string(src.element_id())
        );
    }
    std::string expr;
    if (auto* const_node = dynamic_cast<const data_flow::ConstantNode*>(&src)) {
        expr = constant_literal(language_extension, src_name, const_node->type().primitive_type());
    } else if (iedge.base_type().type_id() == types::TypeID::Pointer &&
               (!function.exists(src_name) || iedge.base_type() != type_analysis.declaration(src_name))) {
        expr = "(" + language_extension.type_cast(src_name, iedge.base_type()) + ")";
    } else {
        expr = src_name;
    }
    expr += language_extension.subset(iedge.base_type(), iedge.subset());
    return expr;
}

LibraryNodeDispatcher::LibraryNodeDispatcher(
    LanguageExtension& language_extension,
    const Function& function,
    analysis::AnalysisManager& analysis_manager,
    const data_flow::DataFlowGraph& data_flow_graph,
    const data_flow::LibraryNode& node
)
    : language_extension_(language_extension), function_(function), analysis_manager_(analysis_manager),
      data_flow_graph_(data_flow_graph), node_(node) {};

void LibraryNodeDispatcher::
    dispatch(PrettyPrinter& stream, PrettyPrinter& globals_stream, CodeSnippetFactory& library_snippet_factory) {
    auto& graph = this->node_.get_parent();

    auto scope = language_extension_.begin_scope(stream);

    std::vector<DispatchInput> inputs;
    auto input_count = node_.inputs().size();
    inputs.reserve(input_count);
    auto in_edges = data_flow_graph_.in_edges_by_connector(node_);
    for (auto i = 0; i < input_count; ++i) {
        auto* iedge = in_edges.at(i);
        if (!iedge) {
            throw InvalidSDFGException(
                "On libNode #" + std::to_string(node_.element_id()) + ", input " + std::to_string(i) + ":" +
                node_.input(i) + " is unconnected!"
            );
        }
        auto expr = resolve_input_edge_to_expression(
            *iedge, this->function_, analysis_manager_.get<analysis::TypeAnalysis>(), language_extension_
        );
        inputs.emplace_back(expr, *iedge, false);
    }

    std::vector<DispatchOutput> outputs;
    outputs.reserve(this->node_.outputs().size());

    // Define outputs
    for (auto i = 0; i < this->node_.outputs().size(); ++i) {
        auto& oconn = this->node_.output(i);
        auto oedges = data_flow_graph_.out_edges_for_connector(node_, oconn);
        std::unique_ptr<types::IType> oconn_type;
        for (auto& oedge : oedges) {
            auto edge_type = oedge->result_type(this->function_);
            if (!oconn_type) {
                oconn_type = std::move(edge_type);
            } else {
                if (oconn_type != edge_type) {
                    throw InvalidSDFGException(
                        "Output connector " + oconn + " on #" + std::to_string(node_.element_id()) +
                        " has different types"
                    );
                }
            }
        }
        outputs.emplace_back(nullptr, std::move(oconn_type), oedges.size() > 0);
    }

    CodegenOutput codegen = {
        stream,
        globals_stream,
        library_snippet_factory,
        language_extension_,
    };
    this->dispatch_code_with_edges(codegen, inputs, outputs);

    int i = 0;
    for (auto o_idx = 0; o_idx < node_.outputs().size(); o_idx++) {
        auto& oconn = node_.output(o_idx);
        auto oedges = data_flow_graph_.out_edges_for_connector(node_, oconn);
        auto& output = outputs.at(o_idx);
        if (output.local_name) {
            for (auto* edge : oedges) {
                copy_output(codegen, output, *edge);
            }
        } else if (oedges.size() > 0) {
            throw InvalidSDFGException(
                "Output connector " + oconn + " on #" + std::to_string(node_.element_id()) +
                " has no output, but out-edges"
            );
        }
    }

    language_extension_.end(stream, scope);
}

void LibraryNodeDispatcher::require_locally_modifiable_var(CodegenOutput& out, DispatchInput& input) const {
    if (input.is_locally_modifiable) {
        return;
    }

    // create a local copy, if not already done

    auto& iedge = input.edge;
    std::string conn = iedge.dst_conn();
    auto conn_type = iedge.result_type(this->function_);
    auto& lang = out.language_extension;

    if (conn_type->type_id() == types::TypeID::Array ||
        (conn_type->type_id() == types::TypeID::Structure &&
         !static_cast<const types::Structure&>(*conn_type).is_pointer_like())) {
        // Handle array and structure types
        out.stream << lang.local_declaration(conn, *conn_type) << std::endl;
        out.stream << lang.copy_bytes(lang.address_of(conn), lang.address_of(input.expr), lang.size_of(conn))
                   << std::endl;
    } else {
        out.stream << lang.local_declaration(conn, *conn_type, input.expr) << std::endl;
    }
    input.is_locally_modifiable = true;
}

void LibraryNodeDispatcher::
    pre_allocate_output(CodegenOutput& out, DispatchOutput& output, const std::string& var_name) const {
    auto decl = out.language_extension.local_declaration(var_name, *output.out_type);
    if (!decl.empty()) {
        out.stream << decl << std::endl;
    }
    output.local_name = &var_name;
}

void LibraryNodeDispatcher::register_output(DispatchOutput& output, const std::string& result_identifier) const {
    output.local_name = &result_identifier;
}

void LibraryNodeDispatcher::
    copy_output(CodegenOutput& out, const DispatchOutput& output, const data_flow::Memlet& oedge) const {
    auto* dst = dynamic_cast<const data_flow::AccessNode*>(&oedge.dst());
    if (!dst) {
        throw InvalidSDFGException(
            "Output " + oedge.src_conn() + " does not end at access-node: " + std::to_string(oedge.element_id()) +
            ", but #" + std::to_string(dst->element_id())
        );
    }
    auto dst_name = this->language_extension_.access_node(*dst);

    auto& conn_type = output.out_type;
    auto conn = output.local_name;
    if (!conn) {
        throw InvalidSDFGException(
            "Output " + oedge.src_conn() + " does not exist on #" + std::to_string(node_.element_id())
        );
    }

    auto expr = dst_name;
    expr += this->language_extension_.subset(oedge.base_type(), oedge.subset());

    if (conn_type->type_id() == types::TypeID::Array ||
        (conn_type->type_id() == types::TypeID::Structure &&
         !static_cast<const types::Structure&>(*conn_type).is_pointer_like())) {
        // Handle array and structure types
        out.stream << out.language_extension.copy_bytes(
                          out.language_extension.address_of(expr),
                          out.language_extension.address_of(*conn),
                          out.language_extension.size_of(*conn)
                      )
                   << std::endl;
    } else {
        std::string value = *conn;
        if (oedge.subset().empty() && !dynamic_cast<const data_flow::ConstantNode*>(dst) &&
            !this->function_.is_external(dst->data()) && this->function_.kind(dst->data()) == types::TypeID::Pointer) {
            auto& declaration = this->analysis_manager_.get<analysis::TypeAnalysis>().declaration(dst->data());
            auto& declared = static_cast<const types::Pointer&>(declaration);
            auto* connector = dynamic_cast<const types::Pointer*>(conn_type.get());
            if (declared.has_pointee_type() &&
                !(connector && connector->has_pointee_type() && connector->pointee_type() == declared.pointee_type())) {
                value = out.language_extension.type_cast(value, declaration);
            }
        }
        out.stream << out.language_extension.assignment(expr, value) << std::endl;
    }
}

void LibraryNodeDispatcher::dispatch_code_with_edges(
    CodegenOutput& out, std::vector<DispatchInput>& inputs, std::vector<DispatchOutput>& outputs
) {
    for (auto& in : inputs) {
        require_locally_modifiable_var(out, in);
    }

    for (auto o_idx = 0; o_idx < node_.outputs().size(); o_idx++) {
        auto& output = outputs.at(o_idx);
        auto& oconn = node_.output(o_idx);
        pre_allocate_output(out, output, oconn);
    }
    if (!inputs.empty() || !outputs.empty()) {
        out.stream << std::endl;
    }

    this->dispatch_code(out.stream, out.globals_stream, out.library_snippet_factory);

    out.stream << std::endl;
}

InstrumentationInfo LibraryNodeDispatcher::instrumentation_info() const {
    return InstrumentationInfo(
        node_.element_id(),
        std::string(node_.element_type()) + ":::" + node_.code().value(),
        TargetType_SEQUENTIAL,
        InstrumentationEventType::NONE
    );
};


} // namespace codegen
} // namespace sdfg
