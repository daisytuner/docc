#include "sdfg/memory/region.h"

#include <isl/ctx.h>
#include <isl/options.h>
#include <isl/set.h>

#include <cstdlib>

#include "sdfg/symbolic/sets.h"
#include "sdfg/types/scalar.h"

namespace sdfg {
namespace memory {

namespace {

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

/// Whether @p first and @p second index one index space.
bool same_space(const Box& first, const Box& second) {
    bool same = first.lower.size() == second.lower.size() &&
                first.layout.shape().size() == second.layout.shape().size() &&
                symbolic::eq(first.layout.offset(), second.layout.offset());
    for (size_t d = 0; same && d < first.layout.shape().size(); ++d) {
        same = symbolic::eq(first.layout.shape().at(d), second.layout.shape().at(d)) &&
               symbolic::eq(first.layout.strides().at(d), second.layout.strides().at(d));
    }
    return same;
}

} // namespace

Elements elements(const Box& box, bool linear, const symbolic::Assumptions& scope, size_t& counters) {
    Elements result{{}, scope};
    for (size_t d = 0; d < box.lower.size(); ++d) {
        auto counter = symbolic::symbol("__memory_element" + std::to_string(counters++));
        auto assumption = symbolic::Assumption::create(counter, types::Scalar(types::PrimitiveType::Int64));
        assumption.add_lower_bound(box.lower.at(d));
        assumption.add_upper_bound(box.upper.at(d));
        assumption.tight_lower_bound(box.lower.at(d));
        assumption.tight_upper_bound(box.upper.at(d));
        assumption.constant(false);
        result.assumptions.insert_or_assign(counter, std::move(assumption));
        result.indices.push_back(counter);
    }
    if (!linear) {
        return result;
    }
    auto address = box.layout.offset();
    for (size_t d = 0; d < result.indices.size(); ++d) {
        address = symbolic::add(address, symbolic::mul(result.indices.at(d), box.layout.strides().at(d)));
    }
    result.indices = {address};
    return result;
}

Elements elements(const Layout& layout, size_t& counters) {
    Box box{layout, {}, {}};
    for (auto& extent : layout.shape()) {
        box.lower.push_back(symbolic::zero());
        box.upper.push_back(symbolic::sub(extent, symbolic::one()));
    }
    return elements(box, true, {}, counters);
}

void share(symbolic::Assumptions& first, symbolic::Assumptions& second) {
    for (auto& [symbol, assumption] : first) {
        if (!second.contains(symbol)) {
            second.insert_or_assign(symbol, assumption);
        }
    }
    for (auto& [symbol, assumption] : second) {
        if (!first.contains(symbol)) {
            first.insert_or_assign(symbol, assumption);
        }
    }
}

bool contains(const Box& outer, const Box& inner, const symbolic::Assumptions& scope) {
    auto le = [&](const symbolic::Expression& a, const symbolic::Expression& b) {
        return symbolic::is_le(a, b, {}, scope, true) || symbolic::is_le(a, b, {}, scope, false);
    };
    if (same_space(outer, inner)) {
        for (size_t d = 0; d < outer.lower.size(); ++d) {
            if (!le(outer.lower.at(d), inner.lower.at(d)) || !le(inner.upper.at(d), outer.upper.at(d))) {
                return false;
            }
        }
        return true;
    }
    // By linear address, only a dense outer box holds every address between its first and last.
    auto& layout = outer.layout;
    symbolic::Expression dense = symbolic::one();
    for (int d = static_cast<int>(layout.shape().size()) - 1; d >= 0; --d) {
        bool whole = symbolic::eq(outer.lower.at(d), symbolic::zero()) &&
                     symbolic::
                         eq(symbolic::expand(symbolic::sub(outer.upper.at(d), outer.lower.at(d))),
                            symbolic::expand(symbolic::sub(layout.shape().at(d), symbolic::one())));
        bool unit = symbolic::eq(layout.shape().at(d), symbolic::one());
        if (!unit && (!whole || !symbolic::eq(symbolic::expand(layout.strides().at(d)), symbolic::expand(dense)))) {
            return false;
        }
        dense = symbolic::mul(dense, layout.shape().at(d));
    }
    auto address = [](const Box& box, const data_flow::Subset& at) {
        auto result = box.layout.offset();
        for (size_t d = 0; d < at.size(); ++d) {
            result = symbolic::add(result, symbolic::mul(box.layout.strides().at(d), at.at(d)));
        }
        return symbolic::expand(result);
    };
    for (auto& stride : inner.layout.strides()) {
        if (!symbolic::is_nonneg(stride, {}, scope, false)) {
            return false;
        }
    }
    return le(address(outer, outer.lower), address(inner, inner.lower)) &&
           le(address(inner, inner.upper), address(outer, outer.upper));
}

bool may_overlap(const Box& first, const Box& second, const symbolic::Assumptions& scope) {
    // Boxes of one index space compare per index; others by linear address.
    bool same_space = memory::same_space(first, second);
    size_t counters = 0;
    auto first_elements = elements(first, !same_space, scope, counters);
    auto second_elements = elements(second, !same_space, scope, counters);
    return may_overlap(std::move(first_elements), std::move(second_elements));
}

bool may_overlap(Elements first, Elements second) {
    // The dependence query compares instances at two values of an ordering symbol neither uses: with the other
    // symbols, its answer is whether the sets intersect.
    auto order = symbolic::symbol("__memory_order");
    auto ordering = symbolic::Assumption::create(order, types::Scalar(types::PrimitiveType::Int64));
    ordering.add_lower_bound(symbolic::zero());
    ordering.add_upper_bound(symbolic::one());
    ordering.tight_lower_bound(symbolic::zero());
    ordering.tight_upper_bound(symbolic::one());
    ordering.map(symbolic::add(order, symbolic::one()));
    ordering.constant(false);
    for (auto* assumptions : {&first.assumptions, &second.assumptions}) {
        assumptions->insert_or_assign(order, ordering);
    }
    complete(first.assumptions, first.indices);
    complete(first.assumptions, second.indices);
    complete(second.assumptions, first.indices);
    complete(second.assumptions, second.indices);
    share(first.assumptions, second.assumptions);
    try {
        return !symbolic::maps::
                    dependence_deltas(first.indices, second.indices, order, first.assumptions, second.assumptions)
                        .empty;
    } catch (...) {
        return true;
    }
}

symbolic::maps::DependenceDeltas distances(const Elements& first, const Elements& second, const symbolic::Symbol& counter) {
    auto first_assumptions = first.assumptions;
    auto second_assumptions = second.assumptions;
    share(first_assumptions, second_assumptions);
    return symbolic::maps::dependence_deltas(first.indices, second.indices, counter, first_assumptions, second_assumptions);
}

symbolic::maps::DependenceDeltas distances(
    const std::vector<data_flow::Subset>& first,
    symbolic::AssumptionsBounds& first_bounds,
    const std::vector<data_flow::Subset>& second,
    symbolic::AssumptionsBounds& second_bounds,
    const symbolic::Symbol& counter
) {
    // Collect deltas across all subset pairs and union them.
    isl_ctx* union_ctx = nullptr;
    isl_set* accumulated = nullptr;
    std::vector<std::string> result_dimensions;

    for (auto& previous_subset : first) {
        for (auto& current_subset : second) {
            auto deltas =
                symbolic::maps::dependence_deltas(previous_subset, current_subset, counter, first_bounds, second_bounds);
            if (deltas.empty) {
                continue;
            }
            if (deltas.deltas_str.empty()) {
                if (accumulated) {
                    isl_set_free(accumulated);
                    isl_ctx_free(union_ctx);
                }
                return symbolic::maps::DependenceDeltas{false, "", {}};
            }
            if (!union_ctx) {
                union_ctx = isl_ctx_alloc();
                isl_options_set_on_error(union_ctx, ISL_ON_ERROR_CONTINUE);
                accumulated = isl_set_read_from_str(union_ctx, deltas.deltas_str.c_str());
                result_dimensions = deltas.dimensions;
            } else {
                isl_set* new_set = isl_set_read_from_str(union_ctx, deltas.deltas_str.c_str());
                if (new_set && accumulated) {
                    accumulated = isl_set_union(accumulated, new_set);
                } else if (new_set) {
                    isl_set_free(new_set);
                }
            }
        }
    }

    if (!accumulated) {
        if (union_ctx) {
            isl_ctx_free(union_ctx);
        }
        return symbolic::maps::DependenceDeltas{true, "", {}};
    }

    char* str = isl_set_to_str(accumulated);
    if (!str) {
        isl_set_free(accumulated);
        isl_ctx_free(union_ctx);
        return symbolic::maps::DependenceDeltas{false, "", {}};
    }
    std::string union_str(str);
    free(str);

    isl_set_free(accumulated);
    isl_ctx_free(union_ctx);

    return symbolic::maps::DependenceDeltas{false, union_str, result_dimensions};
}

bool intersects(
    const std::vector<data_flow::Subset>& first,
    symbolic::AssumptionsBounds& first_bounds,
    const std::vector<data_flow::Subset>& second,
    symbolic::AssumptionsBounds& second_bounds
) {
    for (auto& first_subset : first) {
        for (auto& second_subset : second) {
            if (!symbolic::is_disjoint(first_subset, second_subset, first_bounds, second_bounds)) {
                return true;
            }
        }
    }
    return false;
}

bool covers(
    const std::vector<data_flow::Subset>& outer,
    symbolic::AssumptionsBounds& outer_bounds,
    const std::vector<data_flow::Subset>& inner,
    symbolic::AssumptionsBounds& inner_bounds
) {
    for (auto& inner_subset : inner) {
        bool covered = false;
        for (auto& outer_subset : outer) {
            if (symbolic::is_subset(inner_subset, outer_subset, inner_bounds, outer_bounds)) {
                covered = true;
                break;
            }
        }
        if (!covered) {
            return false;
        }
    }
    return true;
}

} // namespace memory
} // namespace sdfg
