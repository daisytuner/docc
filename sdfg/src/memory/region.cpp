#include "sdfg/memory/region.h"

#include "sdfg/symbolic/maps.h"
#include "sdfg/types/scalar.h"

namespace sdfg {
namespace memory {

namespace {

/// @p box's elements, as an expression over fresh counters bounded in @p assumptions, in @p linear addresses or
/// indices.
symbolic::MultiExpression elements(const Box& box, bool linear, symbolic::Assumptions& assumptions, size_t& counters) {
    symbolic::MultiExpression indices;
    for (size_t d = 0; d < box.lower.size(); ++d) {
        auto counter = symbolic::symbol("__code_motion_element" + std::to_string(counters++));
        auto assumption = symbolic::Assumption::create(counter, types::Scalar(types::PrimitiveType::Int64));
        assumption.add_lower_bound(box.lower.at(d));
        assumption.add_upper_bound(box.upper.at(d));
        assumption.tight_lower_bound(box.lower.at(d));
        assumption.tight_upper_bound(box.upper.at(d));
        assumption.constant(false);
        assumptions.insert_or_assign(counter, std::move(assumption));
        indices.push_back(counter);
    }
    if (!linear) {
        return indices;
    }
    auto address = box.layout.offset();
    for (size_t d = 0; d < indices.size(); ++d) {
        address = symbolic::add(address, symbolic::mul(box.layout.strides().at(d), indices.at(d)));
    }
    return {address};
}

/// @p assumptions with an unbounded constant assumption on each symbol of @p expressions it lacks.
void complete(symbolic::Assumptions& assumptions, const symbolic::MultiExpression& expressions) {
    std::vector<symbolic::Expression> pending(expressions.begin(), expressions.end());
    while (!pending.empty()) {
        auto expression = pending.back();
        pending.pop_back();
        for (auto& atom : symbolic::atoms(expression)) {
            if (assumptions.contains(atom)) {
                continue;
            }
            auto assumption = symbolic::Assumption::create(atom, types::Scalar(types::PrimitiveType::Int64));
            assumption.constant(true);
            assumptions.insert_or_assign(atom, std::move(assumption));
        }
    }
    // The bounds of the fresh counters use symbols too.
    std::vector<symbolic::Expression> bounds;
    for (auto& [symbol, assumption] : assumptions) {
        for (auto& bound : assumption.lower_bounds()) {
            bounds.push_back(bound);
        }
        for (auto& bound : assumption.upper_bounds()) {
            bounds.push_back(bound);
        }
    }
    for (auto& bound : bounds) {
        for (auto& atom : symbolic::atoms(bound)) {
            if (!assumptions.contains(atom)) {
                auto assumption = symbolic::Assumption::create(atom, types::Scalar(types::PrimitiveType::Int64));
                assumption.constant(true);
                assumptions.insert_or_assign(atom, std::move(assumption));
            }
        }
    }
}

} // namespace

bool may_overlap(const Box& first, const Box& second, const symbolic::Assumptions& scope) {
    // Boxes of one index space compare per index; others by linear address.
    bool same_space = first.lower.size() == second.lower.size() &&
                      first.layout.shape().size() == second.layout.shape().size() &&
                      symbolic::eq(first.layout.offset(), second.layout.offset());
    for (size_t d = 0; same_space && d < first.layout.shape().size(); ++d) {
        same_space = symbolic::eq(first.layout.shape().at(d), second.layout.shape().at(d)) &&
                     symbolic::eq(first.layout.strides().at(d), second.layout.strides().at(d));
    }
    size_t counters = 0;
    auto first_assumptions = scope;
    auto second_assumptions = scope;
    auto first_elements = elements(first, !same_space, first_assumptions, counters);
    auto second_elements = elements(second, !same_space, second_assumptions, counters);
    // The dependence query compares instances at two values of an ordering symbol neither uses: with the other
    // symbols, its answer is whether the sets intersect.
    auto order = symbolic::symbol("__code_motion_order");
    auto ordering = symbolic::Assumption::create(order, types::Scalar(types::PrimitiveType::Int64));
    ordering.add_lower_bound(symbolic::zero());
    ordering.add_upper_bound(symbolic::one());
    ordering.tight_lower_bound(symbolic::zero());
    ordering.tight_upper_bound(symbolic::one());
    ordering.map(symbolic::add(order, symbolic::one()));
    ordering.constant(false);
    for (auto* assumptions : {&first_assumptions, &second_assumptions}) {
        assumptions->insert_or_assign(order, ordering);
    }
    complete(first_assumptions, first_elements);
    complete(first_assumptions, second_elements);
    complete(second_assumptions, first_elements);
    complete(second_assumptions, second_elements);
    for (auto& [symbol, assumption] : first_assumptions) {
        if (!second_assumptions.contains(symbol)) {
            second_assumptions.insert_or_assign(symbol, assumption);
        }
    }
    for (auto& [symbol, assumption] : second_assumptions) {
        if (!first_assumptions.contains(symbol)) {
            first_assumptions.insert_or_assign(symbol, assumption);
        }
    }
    try {
        return !symbolic::maps::
                    dependence_deltas(first_elements, second_elements, order, first_assumptions, second_assumptions)
                        .empty;
    } catch (...) {
        return true;
    }
}


} // namespace memory
} // namespace sdfg
