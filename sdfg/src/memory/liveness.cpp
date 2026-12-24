#include "sdfg/memory/liveness.h"

#include "sdfg/analysis/users.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/memory/pointer.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/reduce.h"
#include "sdfg/types/array.h"

namespace sdfg {
namespace memory {

namespace {

/// The elements of an array of scalars, nested arrays included; null for any other type.
symbolic::Expression elements_of(const types::IType& type) {
    if (dynamic_cast<const types::Scalar*>(&type)) {
        return symbolic::one();
    }
    if (auto* array = dynamic_cast<const types::Array*>(&type)) {
        auto inner = elements_of(array->element_type());
        return inner.is_null() ? inner : symbolic::mul(array->num_elements(), inner);
    }
    return SymEngine::null;
}

/// Whether @p layout lays out @p elements elements densely, in row-major order from the first.
bool spans(const math::tensor::TensorLayout& layout, const symbolic::Expression& elements) {
    auto equal = [](const symbolic::Expression& a, const symbolic::Expression& b) {
        return symbolic::eq(symbolic::expand(a), symbolic::expand(b));
    };
    math::tensor::TensorLayout dense(layout.shape());
    if (!equal(layout.offset(), symbolic::zero()) || layout.strides().size() != dense.strides().size()) {
        return false;
    }
    for (size_t d = 0; d < dense.strides().size(); ++d) {
        if (!equal(layout.strides()[d], dense.strides()[d])) {
            return false;
        }
    }
    return equal(layout.total_elements(), elements);
}

/// Whether a library node of @p block writes every element of the array @p container, of @p elements elements.
bool writes_whole(
    const structured_control_flow::Block& block, const std::string& container, const symbolic::Expression& elements
) {
    for (auto& memlet : block.dataflow().edges()) {
        auto* access = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
        auto* library = dynamic_cast<const data_flow::LibraryNode*>(&memlet.dst());
        if (!access || !library || access->data() != container || !memlet.subset().empty()) {
            continue;
        }
        auto meta = library->pointer_access_type(memlet);
        if (!meta || !meta->may_contain_writes()) {
            continue;
        }
        auto pattern = meta->access_write_pattern();
        if (pattern && pattern->every_element_accessed() && pattern->layout() && spans(*pattern->layout(), elements)) {
            return true;
        }
    }
    return false;
}

} // namespace

void Liveness::State::transfer(ExposedType& exposed) const {
    for (auto& container : kills) {
        exposed.erase(container);
    }
    exposed.insert(gens.begin(), gens.end());
}

class Liveness::Solver : public analysis::BackwardStructuredDataFlowAnalysis<Liveness::State> {
    StructuredSDFG& sdfg_;
    analysis::Users& users_;

    void read(State& state, const symbolic::Expression& expression) const {
        for (auto& atom : symbolic::atoms(expression)) {
            if (this->sdfg_.exists(atom->get_name())) {
                state.gens.insert(atom->get_name());
            }
        }
    }

    /// The reads and whole writes of a block or an assignment block.
    void leaf(State& state, structured_control_flow::ControlFlowNode& node) const {
        analysis::UsersView view(this->users_, node);
        for (auto* user : view.reads()) {
            state.gens.insert(user->container());
        }
        for (auto& [container, use] : memory::uses(this->sdfg_, node)) {
            if (use.reads || use.escapes || use.captured) {
                state.gens.insert(container);
            }
        }
        auto* block = dyn_cast<structured_control_flow::Block*>(&node);
        for (auto* user : view.writes()) {
            auto& container = user->container();
            if (state.gens.contains(container) || state.kills.contains(container)) {
                continue;
            }
            auto kind = this->sdfg_.kind(container);
            if (kind == types::TypeID::Scalar) {
                state.kills.insert(container);
            } else if (block && kind == types::TypeID::Array) {
                auto elements = elements_of(this->sdfg_.value_type(container));
                if (!elements.is_null() && writes_whole(*block, container, elements)) {
                    state.kills.insert(container);
                }
            }
        }
    }

protected:
    std::unique_ptr<State> create_initial_state(const structured_control_flow::ControlFlowNode& node) override {
        auto state = std::make_unique<State>();
        auto& mutable_node = const_cast<structured_control_flow::ControlFlowNode&>(node);
        if (dyn_cast<structured_control_flow::Block*>(&mutable_node) ||
            dyn_cast<structured_control_flow::AssignmentBlock*>(&mutable_node)) {
            leaf(*state, mutable_node);
        } else if (auto* ret = dyn_cast<structured_control_flow::Return*>(&mutable_node)) {
            if (ret->is_data() && this->sdfg_.exists(ret->data())) {
                state->gens.insert(ret->data());
            }
        } else if (auto* if_else = dyn_cast<structured_control_flow::IfElse*>(&mutable_node)) {
            for (size_t i = 0; i < if_else->size(); ++i) {
                read(*state, if_else->at(i).second);
            }
        } else if (auto* loop = dyn_cast<structured_control_flow::StructuredLoop*>(&mutable_node)) {
            read(*state, loop->init());
            read(*state, loop->condition());
            read(*state, loop->update());
            if (auto* reduce = dyn_cast<structured_control_flow::Reduce*>(&mutable_node)) {
                for (auto& reduction : reduce->reductions()) {
                    state->gens.insert(reduction.container);
                    if (!reduction.original_index.is_null()) {
                        read(*state, reduction.original_index);
                    }
                }
            }
        }
        return state;
    }

    ExposedType boundary() override {
        ExposedType live;
        for (auto& container : this->sdfg_.containers()) {
            if (!this->sdfg_.is_transient(container)) {
                live.insert(container);
            }
        }
        return live;
    }

public:
    Solver(StructuredSDFG& sdfg, analysis::Users& users) : sdfg_(sdfg), users_(users) {
    }
};

Liveness::Liveness(StructuredSDFG& sdfg) : analysis::Analysis(sdfg) {
}

Liveness::~Liveness() = default;

void Liveness::run(analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = static_cast<StructuredSDFG&>(this->sdfg_);
    this->aliased_.clear();
    for (auto& [container, use] : memory::uses(sdfg, sdfg.root())) {
        if (use.aliased()) {
            this->aliased_.insert(container);
        }
    }
    this->solver_ = std::make_unique<Solver>(sdfg, analysis_manager.get<analysis::Users>());
    this->solver_->run_backward(sdfg.root());
}

bool Liveness::live_after(const structured_control_flow::ControlFlowNode& node, const std::string& container) const {
    return this->aliased_.contains(container) || !this->solver_->has_state(node) ||
           this->solver_->state(node).outgoing.contains(container);
}

bool Liveness::live_before(const structured_control_flow::ControlFlowNode& node, const std::string& container) const {
    return this->aliased_.contains(container) || !this->solver_->has_state(node) ||
           this->solver_->state(node).backward_exposed.contains(container);
}

} // namespace memory
} // namespace sdfg
