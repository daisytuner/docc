#include "sdfg/structured_control_flow/structured_loop.h"

#include "docc/symbolic/loops/domain.h"
#include "sdfg/function.h"
#include "symengine/subs.h"

namespace sdfg {
namespace structured_control_flow {

StructuredLoop::StructuredLoop(
    size_t element_id,
    const DebugInfo& debug_info,
    ControlFlowNode* parent,
    symbolic::Symbol indvar,
    symbolic::Expression init,
    symbolic::Expression update,
    symbolic::Condition condition,
    const ScheduleType& schedule_type
)
    : ControlFlowNode(element_id, debug_info, parent), indvar_(indvar), init_(init), update_(update),
      condition_(condition), schedule_type_(schedule_type) {
    this->root_ = std::unique_ptr<Sequence>(new Sequence(++element_id, debug_info, this));
}

void StructuredLoop::validate(const Function& function) const {
    auto indvar = this->indvar_;
    if (indvar.is_null()) {
        throw InvalidSDFGException(
            "StructuredLoop: Induction variable cannot be null on #" + std::to_string(this->element_id())
        );
    }
    if (!function.exists(indvar->get_name())) {
        throw InvalidSDFGException(
            "StructuredLoop: Indvar '" + indvar->get_name() + "' must exist as container on #" +
            std::to_string(this->element_id())
        );
    }
    auto indvar_kind = function.kind(indvar->get_name());
    if (indvar_kind == types::TypeID::Scalar) {
        auto indvar_primitive = function.scalar_type(indvar->get_name()).primitive_type();
        if (types::is_unsigned(indvar_primitive)) {
            throw InvalidSDFGException(
                "StructuredLoop: Expressions must be signed: '" + indvar->get_name() + "' is " +
                types::primitive_type_to_string(indvar_primitive) + " on #" + std::to_string(this->element_id())
            );
        }
    } else if (indvar_kind != types::TypeID::Pointer && indvar_kind != types::TypeID::Reference) {
        throw InvalidSDFGException(
            "StructuredLoop: Expressions must be signed Scalars or Ptr: '" + indvar->get_name() + "' is " +
            function.value_type(indvar->get_name()).print() + " on #" + std::to_string(this->element_id())
        );
    }

    if (this->init_.is_null()) {
        throw InvalidSDFGException("StructuredLoop: Initialization expression cannot be null");
    }
    if (this->update_.is_null()) {
        throw InvalidSDFGException("StructuredLoop: Update expression cannot be null");
    }
    if (this->condition_.is_null()) {
        throw InvalidSDFGException("StructuredLoop: Condition expression cannot be null");
    }
    if (!SymEngine::is_a_Boolean(*this->condition_)) {
        throw InvalidSDFGException("StructuredLoop: Condition expression must be a boolean expression");
    }

    this->root_->validate(function);
};

const symbolic::Symbol StructuredLoop::indvar() const {
    return this->indvar_;
};

const symbolic::Expression StructuredLoop::init() const {
    return this->init_;
};

const symbolic::Expression StructuredLoop::update() const {
    return this->update_;
};

const symbolic::Condition StructuredLoop::condition() const {
    return this->condition_;
};

Sequence& StructuredLoop::root() const {
    return *this->root_;
};

const ScheduleType& StructuredLoop::schedule_type() const {
    return this->schedule_type_;
};

void StructuredLoop::replace(const symbolic::Expression old_expression, const symbolic::Expression new_expression) {
    if (symbolic::eq(this->indvar_, old_expression) && SymEngine::is_a<SymEngine::Symbol>(*new_expression)) {
        this->indvar_ = SymEngine::rcp_static_cast<const SymEngine::Symbol>(new_expression);
    }
    this->init_ = symbolic::subs(this->init_, old_expression, new_expression);
    this->update_ = symbolic::subs(this->update_, old_expression, new_expression);
    this->condition_ = symbolic::subs(this->condition_, old_expression, new_expression);
    this->reset_cache();

    this->root_->replace(old_expression, new_expression);
}

void StructuredLoop::replace(const symbolic::ExpressionMapping& replacements) {
    auto indvar_repl = replacements.find(this->indvar_);
    if (indvar_repl != replacements.end()) {
        this->indvar_ = SymEngine::rcp_static_cast<const SymEngine::Symbol>(indvar_repl->second);
    }

    this->init_ = SymEngine::subs(this->init_, replacements);
    this->update_ = SymEngine::subs(this->update_, replacements);
    this->condition_ = symbolic::subs(this->condition_, replacements);
    this->reset_cache();

    this->root_->replace(replacements);
}

void StructuredLoop::reset_cache() {
    stride_cache_.reset();
    canonical_bound_cache_.reset();
    num_iterations_cache_.reset();
}

symbolic::Integer StructuredLoop::stride() const {
    if (!stride_cache_) {
        stride_cache_ = compute_stride();
    }
    return *stride_cache_;
}

symbolic::Integer StructuredLoop::compute_stride() const {
    auto stride = ::docc::symbolic::loops::constant_stride({indvar_, init_, condition_, update_});
    return stride ? symbolic::integer(*stride) : symbolic::Integer(SymEngine::null);
};

bool StructuredLoop::is_contiguous() const {
    auto stride = this->stride();
    if (stride.is_null()) {
        return false;
    }
    auto stride_int = stride->as_int();
    return stride_int == 1;
}

bool StructuredLoop::is_monotonic() const {
    auto stride = this->stride();
    if (stride.is_null()) {
        return false;
    }
    auto stride_int = stride->as_int();
    return stride_int > 0;
}

symbolic::Expression StructuredLoop::canonical_bound() const {
    if (!canonical_bound_cache_) {
        canonical_bound_cache_ = compute_canonical_bound();
    }
    return *canonical_bound_cache_;
}

symbolic::Expression StructuredLoop::compute_canonical_bound() const {
    return ::docc::symbolic::loops::canonical_bound({indvar_, init_, condition_, update_});
}

symbolic::Expression StructuredLoop::canonical_bound_upper() const {
    return ::docc::symbolic::loops::upper_bound({indvar_, init_, condition_, update_});
}

symbolic::Expression StructuredLoop::canonical_bound_lower() const {
    return ::docc::symbolic::loops::lower_bound({indvar_, init_, condition_, update_});
}

symbolic::Expression StructuredLoop::num_iterations() const {
    if (!num_iterations_cache_) {
        num_iterations_cache_ = compute_num_iterations();
    }
    return *num_iterations_cache_;
}

symbolic::Expression StructuredLoop::compute_num_iterations() const {
    return ::docc::symbolic::loops::num_iterations({indvar_, init_, condition_, update_});
}

symbolic::Expression StructuredLoop::num_iterations_approx() const {
    // Conservative upper bound on the iteration count. Same formula as
    // num_iterations(), but the numerator (bound - init for positive stride,
    // init - bound for negative stride) is fed through symbolic::overapproximate
    // before the ceiling division. This distributes the init term inside any
    // top-level min/max in the bound, exposing tile-style cancellations such as
    // min(global, init + T) - init  --(distribute)-->  min(global - init, T)
    //                              --(overapproximate)-->  T
    // when T is a plain integer constant.
    auto stride = this->stride();
    if (stride.is_null()) {
        return SymEngine::null;
    }
    auto stride_int = stride->as_int();
    if (stride_int == 0) {
        return SymEngine::null;
    }

    auto bound = this->canonical_bound();
    if (bound.is_null()) {
        return SymEngine::null;
    }

    symbolic::Expression numerator;
    symbolic::Expression divisor;
    if (stride_int > 0) {
        numerator = symbolic::sub(bound, this->init());
        divisor = stride;
    } else {
        numerator = symbolic::sub(this->init(), bound);
        divisor = symbolic::integer(-stride_int);
    }
    numerator = symbolic::simplify(symbolic::expand(symbolic::overapproximate(numerator)));

    auto num_iters = symbolic::ceil_count(numerator, divisor);
    num_iters = symbolic::simplify(num_iters);
    return num_iters;
}

bool StructuredLoop::is_loop_normal_form() const {
    // Check if init is zero
    if (!symbolic::eq(this->init_, symbolic::zero())) {
        return false;
    }

    // Check if it has positive unit stride
    auto stride = this->stride();
    if (stride.is_null() || stride->as_int() != 1) {
        return false;
    }

    // Check if condition has a canonical bound
    auto bound = this->canonical_bound();
    if (bound.is_null()) {
        return false;
    }

    return true;
}

} // namespace structured_control_flow
} // namespace sdfg
