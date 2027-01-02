#include "sdfg/einsum/einsum_detection.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/data_flow_graph.h"
#include "sdfg/data_flow/data_flow_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/data_flow/memlet.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/einsum/einsum_node.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/symbolic/conjunctive_normal_form.h"
#include "sdfg/symbolic/polynomials.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/type.h"
#include "symengine/logic.h"
#include "symengine/symengine_rcp.h"

namespace sdfg::einsum {

namespace {

bool is_constant(const data_flow::DataFlowNode* node) {
    return dynamic_cast<const data_flow::ConstantNode*>(node) != nullptr;
}

/// Bits of precision a floating-point type carries, its significand's with the implicit bit; 0 for other types.
int precision(types::PrimitiveType type) {
    switch (type) {
        case types::PrimitiveType::Half:
            return 11;
        case types::PrimitiveType::BFloat:
            return 8;
        case types::PrimitiveType::Float:
            return 24;
        case types::PrimitiveType::Double:
            return 53;
        case types::PrimitiveType::X86_FP80:
            return 64;
        case types::PrimitiveType::FP128:
            return 113;
        default:
            return 0;
    }
}

/// Bits of exponent a floating-point type carries; 0 for other types.
int exponent_bits(types::PrimitiveType type) {
    switch (type) {
        case types::PrimitiveType::Half:
            return 5;
        case types::PrimitiveType::BFloat:
        case types::PrimitiveType::Float:
            return 8;
        case types::PrimitiveType::Double:
            return 11;
        case types::PrimitiveType::X86_FP80:
        case types::PrimitiveType::FP128:
            return 15;
        default:
            return 0;
    }
}

/// Whether converting @p from to @p to keeps every value: a wider integer of a sign that holds it, a floating-point
/// type whose precision holds an integer's bits, or a floating-point type at least as precise and wide.
bool widens_exactly(types::PrimitiveType from, types::PrimitiveType to) {
    if (types::is_integer(from)) {
        int bits = static_cast<int>(types::bit_width(from)) - (types::is_signed(from) ? 1 : 0);
        if (types::is_integer(to)) {
            int room = static_cast<int>(types::bit_width(to)) - (types::is_signed(to) ? 1 : 0);
            return room >= bits && (types::is_signed(to) || !types::is_signed(from));
        }
        return precision(to) >= bits;
    }
    return precision(from) > 0 && precision(to) >= precision(from) && exponent_bits(to) >= exponent_bits(from);
}

bool is_integer_code(data_flow::TaskletCode code) {
    return code == data_flow::TaskletCode::int_add || code == data_flow::TaskletCode::int_mul;
}

// Determine how `indvar` contributes to a single operand's access subset. It contributes
// iff it appears in exactly one index position as an integer-scaled linear term.
struct Contribution {
    enum class Kind { Absent, Invalid, Valid };
    Kind kind = Kind::Absent;
    size_t index = 0;
    int64_t factor = 1;
};

Contribution contribution_of(const data_flow::Subset& subset, const symbolic::Symbol& indvar) {
    for (size_t p = 0; p < subset.size(); p++) {
        if (!symbolic::uses(subset.at(p), indvar)) {
            continue;
        }
        auto decomp = symbolic::affine_decomposition(subset.at(p), indvar);
        if (!decomp.success || !SymEngine::is_a<SymEngine::Integer>(*decomp.coeff)) {
            return {Contribution::Kind::Invalid, 0, 1};
        }
        int64_t factor = SymEngine::rcp_static_cast<const SymEngine::Integer>(decomp.coeff)->as_int();
        return {Contribution::Kind::Valid, p, factor};
    }
    return {};
}

// Count how many index positions, from the innermost outward, are fully reconstructed by the
// recorded contributions to them.
size_t compute_covered(const data_flow::Subset& subset, const std::vector<EinsumIndexContribution>& contributions) {
    size_t covered = 0;
    for (size_t back = 0; back < subset.size(); back++) {
        size_t p = subset.size() - 1 - back;
        symbolic::Expression acc = symbolic::zero();
        bool any = false;
        for (const auto& c : contributions) {
            if (c.index == p) {
                any = true;
                acc = symbolic::add(acc, symbolic::mul(symbolic::integer(c.factor), c.indvar));
            }
        }
        // A position the dims reach up to a constant offset, as `1 + i`, is theirs.
        auto rest = any ? symbolic::expand(symbolic::sub(subset.at(p), acc)) : SymEngine::null;
        if (any && SymEngine::is_a<SymEngine::Integer>(*rest)) {
            covered++;
        } else {
            break;
        }
    }
    return covered;
}

// Add a contribution to an operand's indexing, keeping contributions ordered by subset index
// and refreshing how many innermost positions are fully covered.
void add_contribution(
    EinsumIndexing& indexing, const data_flow::Subset& subset, const EinsumIndexContribution& contribution
) {
    indexing.contributions.push_back(contribution);
    std::sort(
        indexing.contributions.begin(),
        indexing.contributions.end(),
        [](const EinsumIndexContribution& a, const EinsumIndexContribution& b) {
            auto outer = static_cast<int>(a.index) - static_cast<int>(b.index);
            if (outer == 0) {
                return a.factor > b.factor;
            }
            return outer < 0;
        }
    );
    indexing.covered = compute_covered(subset, indexing.contributions);
}

// Build the inner-index mapping of a single operand's subset from the cluster's dimensions.
EinsumIndexing compute_indexing(const data_flow::Subset& subset, const std::vector<EinsumDimension>& dims) {
    EinsumIndexing indexing;
    for (const auto& dim : dims) {
        auto contrib = contribution_of(subset, dim.indvar);
        if (contrib.kind == Contribution::Kind::Valid) {
            indexing.contributions.push_back({dim.indvar, contrib.index, contrib.factor});
        }
    }
    indexing.covered = compute_covered(subset, indexing.contributions);
    return indexing;
}

} // namespace

symbolic::Expression EinsumIndexContribution::factor_expr() const {
    return symbolic::integer(this->factor);
}

std::pair<data_flow::AccessNode*, const data_flow::Subset&> EinsumCluster::get_input_for(size_t input_idx) {
    auto* input_src = dyn_cast<data_flow::AccessNode*>(input_nodes.at(inputs.at(input_idx)));
    return {input_src, get_input_subset(input_idx)};
}

const data_flow::Subset& EinsumCluster::get_input_subset(size_t input_idx) const {
    static const data_flow::Subset scalar_indices;
    auto& edge = in_edges.at(input_idx);
    return edge ? edge->indices() : scalar_indices;
}

const EinsumIndexing& EinsumCluster::get_output_indexing() const {
    return this->einsum_out_indices;
}

// Infer an element-wise TensorLayout for a type, if one is well-defined. Supports actual tensors
// and nested c-style arrays of scalars; returns nullopt otherwise.
std::optional<math::tensor::TensorLayout> try_infer_tensor_layout(const types::IType& type) {
    if (type.type_id() == types::TypeID::Tensor) {
        return static_cast<const types::Tensor&>(type).layout();
    }
    if (type.type_id() == types::TypeID::Array) {
        // Collect the shape of the nested c-style arrays (outermost first).
        symbolic::MultiExpression shape;
        const types::IType* current = &type;
        while (current->type_id() == types::TypeID::Array) {
            const auto& array = static_cast<const types::Array&>(*current);
            shape.push_back(array.num_elements());
            current = &array.element_type();
        }

        // Only scalar element types have a well-defined linear element offset.
        if (current->primitive_type() == types::PrimitiveType::Void) {
            return std::nullopt;
        }
        return math::tensor::TensorLayout(shape);
    }
    return std::nullopt;
}

namespace {

/// The element of @p type that @p subset addresses, counted from the start of the container; null if the type has no
/// element layout.
symbolic::Expression flat_index(const types::IType& type, const data_flow::Subset& subset) {
    if (type.type_id() == types::TypeID::Scalar) {
        return subset.empty() ? symbolic::zero() : SymEngine::null;
    }
    if (type.type_id() == types::TypeID::Pointer) {
        auto& pointer = static_cast<const types::Pointer&>(type);
        if (subset.empty() || !pointer.has_pointee_type()) {
            return SymEngine::null;
        }
        data_flow::Subset rest(subset.begin() + 1, subset.end());
        auto& pointee = pointer.pointee_type();
        if (pointee.type_id() == types::TypeID::Scalar) {
            return rest.empty() ? subset.at(0) : SymEngine::null;
        }
        auto layout = try_infer_tensor_layout(pointee);
        if (!layout || rest.size() != layout->shape().size()) {
            return SymEngine::null;
        }
        return symbolic::add(symbolic::mul(subset.at(0), layout->total_elements()), layout->resolve_element(rest));
    }
    auto layout = try_infer_tensor_layout(type);
    if (!layout || subset.size() != layout->shape().size()) {
        return SymEngine::null;
    }
    return layout->resolve_element(subset);
}

} // namespace

bool LinearAccess::uses(size_t dim) const {
    return !symbolic::eq(strides.at(dim), symbolic::zero());
}

std::optional<LinearAccess> EinsumCluster::linear_access(int input_idx) const {
    auto& edge = input_idx >= 0 ? in_edges.at(input_idx) : output_edge;
    symbolic::Expression element = symbolic::zero();
    if (edge && edge->layout()) {
        if (edge->indices().size() != edge->layout()->shape().size()) {
            return std::nullopt;
        }
        element = edge->layout()->resolve_element(edge->indices());
    } else if (edge) {
        element = flat_index(edge->base_type(), edge->subset());
    }
    if (element.is_null()) {
        return std::nullopt;
    }
    element = symbolic::expand(element);

    LinearAccess access;
    symbolic::ExpressionMapping first;
    for (auto& dim : dims) {
        first[dim.indvar] = dim.init;
    }
    // The element must be affine in the dims, with strides independent of them.
    symbolic::Expression rest = element;
    for (auto& dim : dims) {
        symbolic::Expression stride;
        try {
            stride = symbolic::expand(element->diff(dim.indvar));
        } catch (const SymEngine::SymEngineException&) {
            return std::nullopt;
        }
        for (auto& other : dims) {
            if (symbolic::uses(stride, other.indvar)) {
                return std::nullopt;
            }
        }
        access.strides.push_back(stride);
        rest = symbolic::sub(rest, symbolic::mul(stride, dim.indvar));
    }
    rest = symbolic::expand(rest);
    for (auto& dim : dims) {
        if (symbolic::uses(rest, dim.indvar)) {
            return std::nullopt;
        }
    }
    access.offset = symbolic::expand(symbolic::subs(element, first));
    return access;
}

const data_flow::Subset& EinsumCluster::out_indices() const {
    return output_edge->subset();
}

const data_flow::Subset& EinsumCluster::output_indices() const {
    return output_edge->indices();
}


const std::vector<EinsumIndexing>& EinsumCluster::get_input_indexings() const {
    return this->einsum_in_indices;
}

std::string EinsumCluster::toStr() const {
    std::stringstream stream;

    // The innermost `covered` positions are "inside" the einsum ([...]); the outer positions
    // are irrelevant to the operation and shown wrapped in {...}.
    auto print_subset = [&stream](const data_flow::Subset& subset, size_t covered) {
        size_t inner_start = subset.size() - std::min(covered, subset.size());
        for (size_t p = 0; p < subset.size(); p++) {
            bool inside = p >= inner_start;
            stream << (inside ? "[" : "{") << subset.at(p)->__str__() << (inside ? "]" : "}");
        }
    };

    print_subset(this->output_indices(), this->einsum_out_indices.covered);
    stream << " = ";
    size_t num_inputs = this->inputs.size();
    if (num_inputs > 1) {
        for (size_t i = 0; i < num_inputs - 1; i++) {
            if (i > 0) {
                stream << " * ";
            }
            stream << this->inputs.at(i);
            auto& edge = this->in_edges.at(i);
            print_subset(edge->indices(), i < this->einsum_in_indices.size() ? this->einsum_in_indices.at(i).covered : 0);
        }
        stream << " + ";
    }
    stream << this->inputs.at(num_inputs - 1);
    if (auto& edge = this->in_edges.at(num_inputs - 1)) {
        size_t last = num_inputs - 1;
        print_subset(edge->indices(), last < this->einsum_in_indices.size() ? this->einsum_in_indices.at(last).covered : 0);
    }

    for (auto& dim : this->dims) {
        stream << " for " << dim.indvar->__str__() << " = " << dim.init->__str__() << " : " << dim.bound->__str__();
    }

    return stream.str();
}

bool EinsumDetection::subsets_eq(const data_flow::Subset& subset1, const data_flow::Subset& subset2) {
    if (subset1.size() != subset2.size()) {
        return false;
    }
    for (size_t i = 0; i < subset1.size(); i++) {
        if (!symbolic::eq(subset1.at(i), subset2.at(i))) {
            return false;
        }
    }
    return true;
}

EinsumCluster& EinsumDetection::new_cluster(structured_control_flow::Block& block) {
    this->all_einsums_.push_back(std::make_unique<EinsumCluster>());
    auto& cluster = *this->all_einsums_.back();
    cluster.block = &block;
    return cluster;
}

EinsumCluster* EinsumDetection::try_lift(structured_control_flow::Block& block, data_flow::Tasklet& tasklet) {
    auto& dfg = block.dataflow();

    std::vector<std::string> inputs;
    std::vector<std::unique_ptr<EinsumEdge>> in_edges;
    std::unordered_map<std::string, data_flow::DataFlowNode*> input_nodes;
    data_flow::AccessNode* output_node = nullptr;
    data_flow::Memlet* out_edge = nullptr;
    bool subtraction = false;

    if (tasklet.code() == data_flow::TaskletCode::fp_add || tasklet.code() == data_flow::TaskletCode::int_add) {
        auto& oedge = *dfg.out_edges(tasklet).begin();
        auto& out = static_cast<data_flow::AccessNode&>(oedge.dst());
        output_node = &out;
        out_edge = &oedge;

        bool found_reduction = false;
        for (auto& iedge : dfg.in_edges(tasklet)) {
            if (!found_reduction && !is_constant(&iedge.src())) {
                auto& in = static_cast<data_flow::AccessNode&>(iedge.src());
                if (in.data() == out.data() && this->subsets_eq(oedge.subset(), iedge.subset())) {
                    found_reduction = true;
                    continue;
                }
            }
            inputs.push_back(iedge.dst_conn());
            in_edges.push_back(std::make_unique<EinsumEdgeOriginal>(&iedge));
            input_nodes.insert({iedge.dst_conn(), &iedge.src()});
        }
        if (!found_reduction) {
            return nullptr;
        }
    } else if (tasklet.code() == data_flow::TaskletCode::fp_fma) {
        auto& oedge = *dfg.out_edges(tasklet).begin();
        auto& out = static_cast<data_flow::AccessNode&>(oedge.dst());
        output_node = &out;
        out_edge = &oedge;

        const std::string& reduction_conn = tasklet.inputs().back();
        bool found_reduction = false;
        for (auto& iedge : dfg.in_edges(tasklet)) {
            if (iedge.dst_conn() == reduction_conn && this->subsets_eq(oedge.subset(), iedge.subset())) {
                if (!is_constant(&iedge.src()) &&
                    static_cast<data_flow::AccessNode&>(iedge.src()).data() == out.data()) {
                    found_reduction = true;
                    continue;
                }
            }
            inputs.push_back(iedge.dst_conn());
            in_edges.push_back(std::make_unique<EinsumEdgeOriginal>(&iedge));
            input_nodes.insert({iedge.dst_conn(), &iedge.src()});
        }
        if (!found_reduction) {
            return nullptr;
        }
    } else if (tasklet.code() == data_flow::TaskletCode::fp_sub) {
        auto& oedge = *dfg.out_edges(tasklet).begin();
        auto& out = static_cast<data_flow::AccessNode&>(oedge.dst());
        output_node = &out;
        out_edge = &oedge;

        const std::string& reduction_conn = tasklet.inputs().front();
        bool found_reduction = false;
        for (auto& iedge : dfg.in_edges(tasklet)) {
            if (iedge.dst_conn() == reduction_conn && this->subsets_eq(oedge.subset(), iedge.subset())) {
                if (!is_constant(&iedge.src()) &&
                    static_cast<data_flow::AccessNode&>(iedge.src()).data() == out.data()) {
                    found_reduction = true;
                    continue;
                }
            }
            inputs.push_back(iedge.dst_conn());
            in_edges.push_back(std::make_unique<EinsumEdgeOriginal>(&iedge));
            input_nodes.insert({iedge.dst_conn(), &iedge.src()});
        }
        if (!found_reduction) {
            return nullptr;
        }

        // Implicit multiplication with -1
        inputs.emplace_back("__einsum_const");
        in_edges.push_back(nullptr);
        input_nodes.insert({"__einsum_const", nullptr});
        subtraction = true;
    } else {
        return nullptr;
    }

    auto& cluster = this->new_cluster(block);
    cluster.in_edges = std::move(in_edges);
    cluster.inputs = inputs;
    cluster.input_nodes = input_nodes;
    cluster.output_node = output_node;
    cluster.output_edge = std::make_unique<EinsumEdgeOriginal>(out_edge);
    cluster.subtraction = subtraction;
    cluster.consumed_nodes.push_back(&tasklet);
    return &cluster;
}

EinsumCluster* EinsumDetection::from_einsum_node(structured_control_flow::Block& block, EinsumNode& einsum_node) {
    auto& dfg = block.dataflow();

    auto& cluster = this->new_cluster(block);
    auto out_edges = dfg.out_edges_for_connector(einsum_node, einsum_node.output(0));
    if (out_edges.size() != 1) {
        return nullptr;
    }
    cluster.output_edge = std::make_unique<EinsumEdgeVirtual>(out_edges.at(0), einsum_node.out_indices());
    cluster.output_node = &dyn_cast<data_flow::AccessNode&>(out_edges.at(0)->dst());

    // Drop the trailing implicit reduction input ("__einsum_out")
    const auto& node_inputs = einsum_node.inputs();
    const auto& node_in_indices = einsum_node.in_indices();
    for (size_t i = 0; i + 1 < node_inputs.size(); i++) {
        auto& input_conn = node_inputs.at(i);
        cluster.inputs.push_back(input_conn);
        auto* iedge = dfg.in_edge_for_connector(einsum_node, input_conn);
        cluster.in_edges.push_back(std::make_unique<EinsumEdgeVirtual>(iedge, node_in_indices.at(i)));
        cluster.input_nodes.insert({input_conn, &iedge->src()});
    }

    for (const auto& dim : einsum_node.dims()) {
        cluster.dims.push_back(dim);
    }

    this->recompute_einsum_indices(cluster);
    cluster.consumed_nodes.push_back(&einsum_node);
    return &cluster;
}

void EinsumDetection::find_einsum_core_ops(BlockState& state, structured_control_flow::Block& block) {
    auto& dfg = block.dataflow();

    // Lift reduction tasklets into fresh einsum cluster cores
    for (auto* tasklet : dfg.tasklets()) {
        if (auto* cluster = this->try_lift(block, *tasklet)) {
            state.clusters.push_back(cluster);
            state.consumed_nodes.insert(tasklet);
        }
    }

    // Mirror already existing einsum nodes
    for (auto* libnode : dfg.library_nodes()) {
        if (auto* einsum_node = dynamic_cast<EinsumNode*>(libnode)) {
            if (auto* cluster = this->from_einsum_node(block, *einsum_node)) {
                state.clusters.push_back(cluster);
                state.consumed_nodes.insert(einsum_node);
            }
        }
    }
}

bool EinsumDetection::try_extend(BlockState& state, EinsumCluster& cluster) {
    // Extension only applies to the plain reduction core, before any loop was consumed
    if (!cluster.dims.empty()) {
        return false;
    }

    auto& dfg = cluster.block->dataflow();
    auto* core = dynamic_cast<data_flow::Tasklet*>(cluster.consumed_nodes.front());
    bool integer = core && is_integer_code(core->code());

    bool applied = false;

    for (int i = cluster.inputs.size() - 1; i >= 0; --i) {
        const std::string conn = cluster.inputs.at(i);
        auto* node = cluster.input_nodes.at(conn);
        auto* access = dynamic_cast<data_flow::AccessNode*>(node);

        data_flow::Tasklet* mul = nullptr;
        if (access && !is_constant(access) && dfg.in_degree(*access) == 1 && dfg.out_degree(*access) == 1 &&
            !state.consumed_nodes.contains(access)) {
            for (auto& aedge : dfg.in_edges(*access)) {
                auto* tasklet = dynamic_cast<data_flow::Tasklet*>(&aedge.src());
                // The product is of the core's kind: integer products feed integer sums.
                auto mul_code = integer ? data_flow::TaskletCode::int_mul : data_flow::TaskletCode::fp_mul;
                if (tasklet && tasklet->code() == mul_code && dfg.out_degree(*tasklet) == 1) {
                    mul = tasklet;
                    break;
                }
            }
        }

        if (mul) {
            applied = true;
            int new_edge_count = 0;
            cluster.input_nodes.erase(conn);
            for (auto& medge : dfg.in_edges(*mul)) {
                std::string new_conn = conn + medge.dst_conn();
                if (new_edge_count == 0) {
                    cluster.inputs[i] = new_conn;
                    cluster.in_edges[i] = std::make_unique<EinsumEdgeOriginal>(&medge);
                    ++new_edge_count;
                } else {
                    cluster.inputs.insert(cluster.inputs.begin() + i + new_edge_count, new_conn);
                    cluster.in_edges.insert(
                        cluster.in_edges.begin() + i + new_edge_count, std::make_unique<EinsumEdgeOriginal>(&medge)
                    );
                }
                // map. we always insert with new keys. just need to ensure the original one was removed as well
                cluster.input_nodes.insert({new_conn, &medge.src()});
            }
            cluster.consumed_nodes.push_back(mul);
            state.consumed_nodes.insert(mul);
            cluster.consumed_nodes.push_back(access);
            state.consumed_nodes.insert(access);
            continue;
        }

        // An operand widened from an element without losing its value, e.g. Int8 to Int32, multiplies as the
        // element does in the wider type.
        data_flow::Memlet* converted = nullptr;
        data_flow::Tasklet* assign = nullptr;
        if (access && !is_constant(access) && dfg.in_degree(*access) == 1 && dfg.out_degree(*access) == 1 &&
            !state.consumed_nodes.contains(access)) {
            auto& aedge = *dfg.in_edges(*access).begin();
            auto* tasklet = dynamic_cast<data_flow::Tasklet*>(&aedge.src());
            if (tasklet && tasklet->code() == data_flow::TaskletCode::assign && dfg.in_degree(*tasklet) == 1 &&
                dfg.out_degree(*tasklet) == 1) {
                auto& source = *dfg.in_edges(*tasklet).begin();
                auto from = source.base_type().primitive_type();
                auto to = aedge.base_type().primitive_type();
                bool agrees = cluster.compute_type == types::PrimitiveType::Void || cluster.compute_type == to;
                if (dynamic_cast<data_flow::AccessNode*>(&source.src()) && !is_constant(&source.src()) &&
                    from != types::PrimitiveType::Void && from != to && widens_exactly(from, to) && agrees) {
                    converted = &source;
                    assign = tasklet;
                    cluster.compute_type = to;
                }
            }
        }
        if (converted) {
            applied = true;
            cluster.in_edges[i] = std::make_unique<EinsumEdgeOriginal>(converted);
            cluster.input_nodes[conn] = &converted->src();
            cluster.consumed_nodes.push_back(assign);
            state.consumed_nodes.insert(assign);
            cluster.consumed_nodes.push_back(access);
            state.consumed_nodes.insert(access);
        }
    }

    return applied;
}

void EinsumDetection::consume_input_operations(BlockState& state) {
    for (auto* cluster : state.clusters) {
        while (this->try_extend(state, *cluster)) {
        }
        this->recompute_einsum_indices(*cluster);
    }
}

symbolic::Expression EinsumDetection::cnf_to_upper_bound(const symbolic::CNF& cnf, const symbolic::Symbol indvar) {
    std::vector<symbolic::Expression> candidates;

    for (const auto& clause : cnf) {
        for (const auto& literal : clause) {
            if (SymEngine::is_a<SymEngine::StrictLessThan>(*literal)) {
                auto lt = SymEngine::rcp_static_cast<const SymEngine::StrictLessThan>(literal);
                if (symbolic::eq(lt->get_arg1(), indvar) && !symbolic::uses(lt->get_arg2(), indvar)) {
                    candidates.push_back(lt->get_arg2());
                }
            } else if (SymEngine::is_a<SymEngine::LessThan>(*literal)) {
                auto le = SymEngine::rcp_static_cast<const SymEngine::LessThan>(literal);
                if (symbolic::eq(le->get_arg1(), indvar) && !symbolic::uses(le->get_arg2(), indvar)) {
                    candidates.push_back(symbolic::add(le->get_arg2(), symbolic::one()));
                }
            } else if (SymEngine::is_a<SymEngine::Equality>(*literal)) {
                auto eq = SymEngine::rcp_static_cast<const SymEngine::Equality>(literal);
                if (symbolic::eq(eq->get_arg1(), indvar) && !symbolic::uses(eq->get_arg2(), indvar)) {
                    candidates.push_back(symbolic::add(eq->get_arg2(), symbolic::one()));
                }
            }
        }
    }

    if (candidates.empty()) {
        return SymEngine::null;
    }

    symbolic::Expression result = candidates[0];
    for (size_t i = 1; i < candidates.size(); ++i) {
        result = symbolic::min(result, candidates[i]);
    }
    return result;
}

bool EinsumDetection::subset_contains_symbol(const data_flow::Subset& subset, const symbolic::Symbol& symbol) {
    for (auto& expr : subset) {
        if (symbolic::uses(expr, symbol)) {
            return true;
        }
    }
    return false;
}

PromotionCheck EinsumDetection::can_promote(EinsumCluster& cluster, structured_control_flow::StructuredLoop& loop) {
    symbolic::Symbol indvar = loop.indvar();

    // Loop must be of a sufficiently simple form
    try {
        auto cnf = symbolic::conjunctive_normal_form(loop.condition());
        auto ub = this->cnf_to_upper_bound(cnf, indvar);
        if (ub.is_null()) {
            return {};
        }
    } catch (const symbolic::CNFException&) {
        return {};
    }
    if (!symbolic::eq(loop.update(), symbolic::add(indvar, symbolic::one()))) {
        return {};
    }

    // Prevent one of the input containers to be the index variable
    for (auto& [conn, node] : cluster.input_nodes) {
        auto* access = dynamic_cast<data_flow::AccessNode*>(node);
        if (access && access->data() == indvar->get_name()) {
            return {};
        }
    }

    // Check that the index variable does not collide with an existing dimension index and that the iteration space
    // stays rectangular: a triangular loop around a contraction remains a loop around the contraction.
    for (auto& dim : cluster.dims) {
        if (symbolic::eq(indvar, dim.indvar)) {
            return {};
        }
        if (symbolic::uses(dim.init, indvar) || symbolic::uses(dim.bound, indvar)) {
            return {};
        }
    }

    const std::string& out_container = cluster.output_node->data();

    PromotionCheck result;
    bool any_contribution = false;

    // Output contribution: must match the integer-affine index pattern if the indvar appears.
    {
        auto contrib = contribution_of(cluster.output_indices(), indvar);
        if (contrib.kind == Contribution::Kind::Invalid) {
            return {};
        }
        bool contributes = contrib.kind == Contribution::Kind::Valid;
        result.output = {contributes, contrib.index, contrib.factor};
        any_contribution |= contributes;
    }

    // Input contributions, verifying the pattern and guarding against self-references without
    // the index variable, e.g. x[i] += ... * x[j].
    result.inputs.resize(cluster.inputs.size());
    data_flow::Subset empty_subset;
    for (size_t i = 0; i < cluster.inputs.size(); i++) {
        auto [in_src, subset] = cluster.get_input_for(i);

        auto contrib = contribution_of(subset, indvar);
        if (contrib.kind == Contribution::Kind::Invalid) {
            return {};
        }
        bool contributes = contrib.kind == Contribution::Kind::Valid;

        if (in_src && !is_constant(in_src) && in_src->data() == out_container && !contributes) {
            return {};
        }

        result.inputs.at(i) = {contributes, contrib.index, contrib.factor};
        any_contribution |= contributes;
    }

    if (!any_contribution) {
        return {};
    }
    result.ok = true;
    return result;
}

void EinsumDetection::
    apply_promote(EinsumCluster& cluster, structured_control_flow::StructuredLoop& loop, const PromotionCheck& check) {
    symbolic::Symbol indvar = loop.indvar();
    symbolic::Expression init = loop.init();
    auto cnf = symbolic::conjunctive_normal_form(loop.condition());
    symbolic::Expression bound = this->cnf_to_upper_bound(cnf, indvar);

    cluster.dims.insert(cluster.dims.begin(), EinsumDimension{indvar, init, bound});
    cluster.consumed_loops.insert(cluster.consumed_loops.begin(), &loop);

    // Merge the verified contributions into each operand's indexing (kept ordered by index).
    if (cluster.einsum_in_indices.size() != cluster.inputs.size()) {
        cluster.einsum_in_indices.assign(cluster.inputs.size(), EinsumIndexing{});
    }
    data_flow::Subset empty_subset;
    for (size_t i = 0; i < cluster.inputs.size(); i++) {
        const auto& contrib = check.inputs.at(i);
        if (!contrib.contributes) {
            continue;
        }
        const data_flow::Subset& subset = cluster.get_input_subset(i);
        add_contribution(cluster.einsum_in_indices.at(i), subset, {indvar, contrib.index, contrib.factor});
    }
    if (check.output.contributes) {
        add_contribution(
            cluster.einsum_out_indices, cluster.output_indices(), {indvar, check.output.index, check.output.factor}
        );
    }
}

void EinsumDetection::recompute_einsum_indices(EinsumCluster& cluster) {
    cluster.einsum_in_indices.clear();
    cluster.einsum_in_indices.reserve(cluster.in_edges.size());
    data_flow::Subset empty_subset;
    for (auto& edge : cluster.in_edges) {
        const data_flow::Subset& subset = edge ? edge->indices() : empty_subset;
        cluster.einsum_in_indices.push_back(compute_indexing(subset, cluster.dims));
    }
    cluster.einsum_out_indices = compute_indexing(cluster.output_indices(), cluster.dims);
}

bool EinsumDetection::try_to_consume_loop(EinsumCluster& cluster, structured_control_flow::StructuredLoop& loop) {
    auto check = this->can_promote(cluster, loop);
    if (!check.ok) {
        return false;
    }
    this->apply_promote(cluster, loop, check);
    return true;
}

void EinsumDetection::filter_for_coverage() {
    std::vector<std::unique_ptr<EinsumCluster>> filtered;
    for (auto& cluster : this->all_einsums_) {
        bool keep = true;
        int out_coverage = cluster->einsum_out_indices.covered;
        if (!cluster->einsum_out_indices.contributions.empty() && out_coverage == 0) {
            keep = false;
        }
        for (size_t i = 0; i < cluster->inputs.size(); i++) {
            const auto& indexing = cluster->einsum_in_indices.at(i);
            if (!indexing.contributions.empty() && indexing.covered == 0) {
                keep = false;
                break;
            }
        }
        if (keep) {
            filtered.push_back(std::move(cluster));
        } else {
            DEBUG_PRINTLN("Einsum: " << cluster->toStr() << " filtered out due to no coverage");
        }
    }
    this->all_einsums_ = std::move(filtered);
}

bool EinsumDetection::block_fully_consumed(BlockState& state, structured_control_flow::Block& block) {
    auto& dfg = block.dataflow();
    for (auto* tasklet : dfg.tasklets()) {
        if (!state.consumed_nodes.count(tasklet)) {
            return false;
        }
    }
    for (auto* libnode : dfg.library_nodes()) {
        if (!state.consumed_nodes.count(libnode)) {
            return false;
        }
    }
    return true;
}

void EinsumDetection::register_cluster_in_scope(EinsumCluster* cluster) {
    if (this->loop_stack_.empty()) {
        return;
    }
    auto& scope = this->loop_stack_.back();
    if (scope.representing_last_block_ != nullptr) {
        scope.non_reducible = true;
    } else {
        scope.representing_last_block_ = cluster;
    }
}

bool EinsumDetection::visit(structured_control_flow::Block& node) {
    BlockState state;
    this->find_einsum_core_ops(state, node);
    this->consume_input_operations(state);
    this->delinearize(state);

    bool has_ops = !node.dataflow().tasklets().empty() || !node.dataflow().library_nodes().empty();
    if (!this->loop_stack_.empty() && has_ops) {
        auto& scope = this->loop_stack_.back();
        bool clean = state.clusters.size() == 1 && this->block_fully_consumed(state, node);
        if (clean) {
            this->register_cluster_in_scope(state.clusters.front());
        } else {
            scope.non_reducible = true;
        }
    }

    return false;
}

bool EinsumDetection::visit(structured_control_flow::AssignmentBlock& node) {
    if (!this->loop_stack_.empty() && !node.assignments().empty()) {
        this->loop_stack_.back().non_reducible = true;
    }
    return false;
}

bool EinsumDetection::visit(structured_control_flow::IfElse& node) {
    if (!this->loop_stack_.empty()) {
        this->loop_stack_.back().non_reducible = true;
    }
    // Still descend to detect any clusters nested inside the branches
    return visitor::ActualStructuredSDFGVisitor::visit(node);
}

bool EinsumDetection::visit(structured_control_flow::While& node) {
    if (!this->loop_stack_.empty()) {
        this->loop_stack_.back().non_reducible = true;
    }
    return visitor::ActualStructuredSDFGVisitor::visit(node);
}

bool EinsumDetection::visit(structured_control_flow::Return& node) {
    if (!this->loop_stack_.empty()) {
        this->loop_stack_.back().non_reducible = true;
    }
    return false;
}

bool EinsumDetection::handleStructuredLoop(structured_control_flow::StructuredLoop& loop) {
    this->loop_stack_.push_back(LoopScopeState{});
    visitor::ActualStructuredSDFGVisitor::visit(loop.root());
    LoopScopeState scope = this->loop_stack_.back();
    this->loop_stack_.pop_back();

    EinsumCluster* result = nullptr;
    if (!scope.non_reducible && scope.representing_last_block_ != nullptr && loop.root().size() == 1) {
        EinsumCluster* cluster = scope.representing_last_block_;
        if (cluster && this->try_to_consume_loop(*cluster, loop)) {
            result = scope.representing_last_block_;
        }
    }

    if (result) {
        this->register_cluster_in_scope(result);
    } else if (!this->loop_stack_.empty()) {
        this->loop_stack_.back().non_reducible = true;
    }

    return true;
}

EinsumDetection::EinsumDetection(analysis::AnalysisManager& analysis_manager) : analysis_manager_(analysis_manager) {
}

void EinsumDetection::delinearize(BlockState& state) {
    auto apply = [&](EinsumEdge* edge) {
        auto* original = dynamic_cast<EinsumEdgeOriginal*>(edge);
        if (!original) {
            return;
        }
        auto* access = layouts_->access(*original->original_edge());
        if (access && access->is_point() && access->min_subset.size() == access->layout.shape().size()) {
            original->delinearize(access->min_subset, access->layout);
        }
    };
    for (auto* cluster : state.clusters) {
        for (auto& edge : cluster->in_edges) {
            apply(edge.get());
        }
        apply(cluster->output_edge.get());
    }
}

size_t EinsumDetection::run(structured_control_flow::ControlFlowNode& start) {
    this->all_einsums_.clear();
    this->loop_stack_.clear();
    this->layouts_ = &this->analysis_manager_.get<memory::LayoutAnalysis>();
    this->visit(start);
    this->filter_for_coverage();
    return this->all_einsums_.size();
}

structured_control_flow::StructuredLoop* find_output_zero_fill(const EinsumCluster& cluster) {
    if (cluster.consumed_loops.empty() || !cluster.output_node || !cluster.output_edge) {
        return nullptr;
    }
    const auto& container = cluster.output_node->data();
    for (auto& [conn, node] : cluster.input_nodes) {
        auto* access = dynamic_cast<const data_flow::AccessNode*>(node);
        if (access && !is_constant(access) && access->data() == container) {
            return nullptr;
        }
    }

    auto& site = *cluster.consumed_loops.front();
    auto* parent = dynamic_cast<structured_control_flow::Sequence*>(site.get_parent());
    if (!parent || parent->index(site) < 1) {
        return nullptr;
    }
    auto* fill = dynamic_cast<structured_control_flow::StructuredLoop*>(&parent->at(parent->index(site) - 1));
    if (!fill) {
        return nullptr;
    }

    // A perfect nest of unit-stride loops around a single block.
    std::vector<EinsumDimension> fill_dims;
    structured_control_flow::ControlFlowNode* body = fill;
    while (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(body)) {
        if (loop->root().size() != 1 || !symbolic::eq(loop->update(), symbolic::add(loop->indvar(), symbolic::one()))) {
            return nullptr;
        }
        symbolic::Expression bound = SymEngine::null;
        try {
            bound =
                EinsumDetection::cnf_to_upper_bound(symbolic::conjunctive_normal_form(loop->condition()), loop->indvar());
        } catch (const symbolic::CNFException&) {
            return nullptr;
        }
        if (bound.is_null()) {
            return nullptr;
        }
        fill_dims.push_back({loop->indvar(), loop->init(), bound});
        body = &loop->root().at(0);
    }
    auto* block = dynamic_cast<structured_control_flow::Block*>(body);
    if (!block) {
        return nullptr;
    }

    // constant 0 -> assign -> output
    auto& dataflow = block->dataflow();
    if (dataflow.nodes().size() != 3 || dataflow.tasklets().size() != 1) {
        return nullptr;
    }
    auto* tasklet = *dataflow.tasklets().begin();
    if (tasklet->code() != data_flow::TaskletCode::assign || dataflow.in_degree(*tasklet) != 1 ||
        dataflow.out_degree(*tasklet) != 1) {
        return nullptr;
    }
    auto& value = *dataflow.in_edges(*tasklet).begin();
    if (!value.is_src_constant(0.0)) {
        return nullptr;
    }
    auto& store = *dataflow.out_edges(*tasklet).begin();
    auto& target = static_cast<const data_flow::AccessNode&>(store.dst());
    if (target.data() != container || !(store.base_type() == cluster.output_edge->base_type()) ||
        store.subset().size() != cluster.out_indices().size()) {
        return nullptr;
    }

    // The fill's loops iterate the cluster's output dimensions in some order.
    std::vector<const EinsumDimension*> out_dims;
    for (auto& dim : cluster.dims) {
        for (auto& contribution : cluster.get_output_indexing().contributions) {
            if (symbolic::eq(contribution.indvar, dim.indvar)) {
                out_dims.push_back(&dim);
                break;
            }
        }
    }
    if (out_dims.size() != fill_dims.size()) {
        return nullptr;
    }
    std::vector<size_t> order(out_dims.size());
    std::iota(order.begin(), order.end(), 0);
    do {
        symbolic::ExpressionMapping renaming;
        for (size_t d = 0; d < order.size(); ++d) {
            renaming[fill_dims[d].indvar] = out_dims[order[d]]->indvar;
        }
        bool matches = true;
        for (size_t d = 0; d < order.size() && matches; ++d) {
            auto& dim = *out_dims[order[d]];
            matches = symbolic::eq(symbolic::subs(fill_dims[d].init, renaming), dim.init) &&
                      symbolic::eq(symbolic::subs(fill_dims[d].bound, renaming), dim.bound);
        }
        for (size_t p = 0; p < store.subset().size() && matches; ++p) {
            auto difference =
                symbolic::sub(symbolic::subs(store.subset().at(p), renaming), cluster.out_indices().at(p));
            matches = symbolic::eq(symbolic::expand(difference), symbolic::zero());
        }
        if (matches) {
            return fill;
        }
    } while (std::next_permutation(order.begin(), order.end()));
    return nullptr;
}

} // namespace sdfg::einsum
