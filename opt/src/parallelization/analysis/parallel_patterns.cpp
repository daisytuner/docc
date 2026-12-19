#include "sdfg/parallelization/analysis/parallel_patterns.h"

#include <algorithm>
#include <cassert>
#include <limits>

#include "sdfg/analysis/users.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/memory/layout.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/utils.h"

namespace sdfg::parallelization {

namespace {

/// The perfect nest of maps @p map heads, outermost first: unit steps, and bounds that do not use the counters of the
/// maps around them.
std::optional<std::vector<structured_control_flow::Map*>> perfect_nest(structured_control_flow::Map& map) {
    std::vector<structured_control_flow::Map*> axes;
    auto* current = &map;
    while (true) {
        if (!current->is_monotonic() || !symbolic::eq(current->stride(), symbolic::one())) {
            return std::nullopt;
        }
        for (auto* outer : axes) {
            if (symbolic::uses(current->init(), outer->indvar()) ||
                symbolic::uses(current->condition(), outer->indvar())) {
                return std::nullopt;
            }
        }
        axes.push_back(current);
        auto& body = current->root();
        if (body.size() == 1) {
            if (auto* inner = dynamic_cast<structured_control_flow::Map*>(&body.at(0))) {
                current = inner;
                continue;
            }
        }
        return axes;
    }
}

/// The number of scalar elements of @p type.
symbolic::Expression elements_of(const types::IType& type) {
    if (auto* array = dynamic_cast<const types::Array*>(&type)) {
        auto inner = elements_of(array->element_type());
        return inner.is_null() ? inner : symbolic::mul(array->num_elements(), inner);
    }
    if (dynamic_cast<const types::Scalar*>(&type)) {
        return symbolic::one();
    }
    return SymEngine::null;
}

/// The position of the element @p subset selects in @p type, counted in scalar elements from the container's start.
symbolic::Expression flat_index(const types::IType& type, const data_flow::Subset& subset) {
    symbolic::Expression index = symbolic::zero();
    const types::IType* current = &type;
    for (auto& dimension : subset) {
        const types::IType* element = nullptr;
        if (auto* pointer = dynamic_cast<const types::Pointer*>(current); pointer && pointer->has_pointee_type()) {
            element = &pointer->pointee_type();
        } else if (auto* array = dynamic_cast<const types::Array*>(current)) {
            element = &array->element_type();
        }
        auto stride = element ? elements_of(*element) : SymEngine::null;
        if (stride.is_null()) {
            return SymEngine::null;
        }
        index = symbolic::add(index, symbolic::mul(dimension, stride));
        current = element;
    }
    if (!dynamic_cast<const types::Scalar*>(current)) {
        return SymEngine::null;
    }
    return symbolic::expand(index);
}

} // namespace

ParallelPatterns::ParallelPatterns(StructuredSDFG& sdfg) : Analysis(sdfg) {
}

void ParallelPatterns::run(analysis::AnalysisManager& analysis_manager) {
    analysis_manager_ = &analysis_manager;
    neighborhoods_.clear();
    copies_.clear();
}

const std::optional<CopyPattern>& ParallelPatterns::copy(structured_control_flow::Map& map) {
    assert(analysis_manager_ != nullptr && "ParallelPatterns: run() must be called before queries");
    auto it = copies_.find(&map);
    if (it == copies_.end()) {
        it = copies_.emplace(&map, detect_copy(map)).first;
    }
    return it->second;
}

const std::optional<StencilNeighborhood>& ParallelPatterns::stencil(structured_control_flow::Map& map) {
    assert(analysis_manager_ != nullptr && "ParallelPatterns: run() must be called before queries");
    auto it = neighborhoods_.find(&map);
    if (it == neighborhoods_.end()) {
        it = neighborhoods_.emplace(&map, detect(map)).first;
    }
    return it->second;
}

std::optional<StencilNeighborhood> ParallelPatterns::detect(structured_control_flow::Map& map) {
    StencilNeighborhood result;
    auto nest = perfect_nest(map);
    if (!nest) {
        return std::nullopt;
    }
    result.axes.assign(nest->begin(), nest->end());
    auto* current = nest->back();

    auto& users = analysis_manager_->get<analysis::Users>();
    auto locals = users.locals(map.root());
    analysis::UsersView body_users(users, map.root());
    auto& layout = analysis_manager_->get<memory::LayoutAnalysis>();
    struct Access {
        std::string container;
        data_flow::Subset index;
        bool write;
    };
    std::vector<Access> accesses;
    auto& body = current->root();
    for (size_t i = 0; i < body.size(); ++i) {
        auto* block = dynamic_cast<structured_control_flow::Block*>(&body.at(i));
        if (!block) {
            return std::nullopt;
        }
        for (auto& node : block->dataflow().nodes()) {
            if (!dynamic_cast<data_flow::AccessNode*>(&node) && !dynamic_cast<data_flow::Tasklet*>(&node)) {
                return std::nullopt;
            }
        }
        for (auto& edge : block->dataflow().edges()) {
            if (dynamic_cast<data_flow::ConstantNode*>(&edge.src())) {
                continue;
            }
            auto* source = dynamic_cast<data_flow::AccessNode*>(&edge.src());
            auto* destination = dynamic_cast<data_flow::AccessNode*>(&edge.dst());
            if ((source && destination) || edge.type() != data_flow::Computational) {
                return std::nullopt;
            }
            if (!source && !destination) {
                continue;
            }
            auto& container = source ? source->data() : destination->data();
            bool write = destination != nullptr;
            if (sdfg_.kind(container) == types::TypeID::Scalar) {
                if (write && !locals.count(container)) {
                    return std::nullopt;
                }
                continue;
            }
            auto* access = layout.access(edge);
            if (access && !access->is_point()) {
                return std::nullopt;
            }
            auto matches_axes = [&](const data_flow::Subset& index) {
                if (index.size() != result.axes.size()) {
                    return false;
                }
                for (size_t d = 0; d < index.size(); ++d) {
                    auto remainder = symbolic::expand(symbolic::sub(index[d], result.axes[d]->indvar()));
                    for (auto* axis : result.axes) {
                        if (symbolic::uses(remainder, axis->indvar())) {
                            return false;
                        }
                    }
                    for (const auto& symbol : SymEngine::free_symbols(*remainder)) {
                        if (!body_users.writes(symbol->__str__()).empty()) {
                            return false;
                        }
                    }
                }
                return true;
            };
            auto index = edge.subset();
            if (!matches_axes(index)) {
                if (!access || !matches_axes(access->min_subset)) {
                    return std::nullopt;
                }
                index = access->min_subset;
            }
            accesses.push_back({container, std::move(index), write});
        }
    }
    for (auto& access : accesses) {
        if (!access.write) {
            continue;
        }
        if (result.output_index.empty()) {
            result.output_index = access.index;
        }
        for (size_t d = 0; d < access.index.size(); ++d) {
            if (!symbolic::eq(access.index[d], result.output_index[d])) {
                return std::nullopt;
            }
        }
        result.outputs.insert(access.container);
    }
    if (result.outputs.empty()) {
        return std::nullopt;
    }
    for (auto& access : accesses) {
        if (access.write) {
            continue;
        }
        NeighborhoodOffset offset;
        for (size_t d = 0; d < access.index.size(); ++d) {
            auto difference = symbolic::expand(symbolic::sub(access.index[d], result.output_index[d]));
            if (!SymEngine::is_a<SymEngine::Integer>(*difference)) {
                return std::nullopt;
            }
            auto value = SymEngine::down_cast<const SymEngine::Integer&>(*difference).as_int();
            if (value == std::numeric_limits<int64_t>::min()) {
                return std::nullopt;
            }
            offset.push_back(value);
        }
        bool shifted = std::ranges::any_of(offset, [](int64_t value) {
            return value != 0;
        });
        if (result.outputs.count(access.container) && shifted) {
            return std::nullopt;
        }
        auto& reads = result.inputs[access.container];
        if (reads.offsets.empty()) {
            reads.lower_halo.assign(offset.size(), 0);
            reads.upper_halo.assign(offset.size(), 0);
        }
        reads.offsets.insert(offset);
        for (size_t d = 0; d < offset.size(); ++d) {
            reads.lower_halo[d] = std::max(reads.lower_halo[d], -offset[d]);
            reads.upper_halo[d] = std::max(reads.upper_halo[d], offset[d]);
        }
    }
    bool neighborhood = false;
    for (auto& [container, reads] : result.inputs) {
        neighborhood |= reads.offsets.size() > 1 &&
                        std::ranges::any_of(reads.offsets, [](const NeighborhoodOffset& offset) {
                            return std::ranges::any_of(offset, [](int64_t value) {
                                return value != 0;
                            });
                        });
    }
    return neighborhood ? std::optional(std::move(result)) : std::nullopt;
}

std::optional<CopyPattern> ParallelPatterns::detect_copy(structured_control_flow::Map& map) {
    auto nest = perfect_nest(map);
    if (!nest) {
        return std::nullopt;
    }
    auto& body = nest->back()->root();
    auto* block = body.size() == 1 ? dynamic_cast<structured_control_flow::Block*>(&body.at(0)) : nullptr;
    if (!block) {
        return std::nullopt;
    }
    auto& dataflow = block->dataflow();
    auto tasklets = dataflow.tasklets();
    if (dataflow.nodes().size() != 3 || dataflow.edges().size() != 2 || tasklets.size() != 1) {
        return std::nullopt;
    }
    auto* tasklet = *tasklets.begin();
    if (tasklet->code() != data_flow::TaskletCode::assign || dataflow.in_degree(*tasklet) != 1 ||
        dataflow.out_degree(*tasklet) != 1) {
        return std::nullopt;
    }
    auto& read = *dataflow.in_edges(*tasklet).begin();
    auto& write = *dataflow.out_edges(*tasklet).begin();
    auto* source = dynamic_cast<const data_flow::AccessNode*>(&read.src());
    auto* target = dynamic_cast<const data_flow::AccessNode*>(&write.dst());
    if (!source || !target || dynamic_cast<const data_flow::ConstantNode*>(source) ||
        source->data() == target->data()) {
        return std::nullopt;
    }

    // Each side's element, in scalars from the container's start, of the same type.
    auto element_of = [&](const data_flow::Memlet& memlet) -> const types::Scalar* {
        auto type = types::infer_type(sdfg_, memlet.base_type(), memlet.subset());
        auto* scalar = dynamic_cast<const types::Scalar*>(type.get());
        return scalar ? static_cast<const types::Scalar*>(type.release()) : nullptr;
    };
    std::unique_ptr<const types::Scalar> read_element(element_of(read));
    std::unique_ptr<const types::Scalar> write_element(element_of(write));
    if (!read_element || !write_element || read_element->primitive_type() != write_element->primitive_type()) {
        return std::nullopt;
    }
    auto read_index = flat_index(read.base_type(), read.subset());
    auto write_index = flat_index(write.base_type(), write.subset());
    if (read_index.is_null() || write_index.is_null()) {
        return std::nullopt;
    }

    // Each index is affine in the counters, offset by symbols the nest does not write.
    auto& users = analysis_manager_->get<analysis::Users>();
    analysis::UsersView inside(users, map);
    symbolic::MultiExpression shape;
    for (auto* axis : *nest) {
        auto count = symbolic::expand(axis->num_iterations());
        if (count.is_null()) {
            return std::nullopt;
        }
        for (auto* other : *nest) {
            if (symbolic::uses(count, other->indvar())) {
                return std::nullopt;
            }
        }
        shape.push_back(count);
    }
    auto layout_of = [&](const symbolic::Expression& index) -> std::optional<math::tensor::TensorLayout> {
        symbolic::MultiExpression strides;
        symbolic::Expression rest = index;
        symbolic::ExpressionMapping first;
        for (auto* axis : *nest) {
            auto stride = symbolic::expand(
                symbolic::sub(symbolic::subs(index, axis->indvar(), symbolic::add(axis->indvar(), symbolic::one())), index)
            );
            strides.push_back(stride);
            rest = symbolic::expand(symbolic::sub(rest, symbolic::mul(stride, axis->indvar())));
            first[axis->indvar()] = axis->init();
        }
        for (auto* axis : *nest) {
            if (symbolic::uses(rest, axis->indvar()) || std::ranges::any_of(strides, [&](auto& stride) {
                    return symbolic::uses(stride, axis->indvar());
                })) {
                return std::nullopt;
            }
        }
        auto offset = symbolic::expand(symbolic::subs(index, first));
        for (auto& symbol : symbolic::atoms(offset)) {
            if (!inside.writes(symbol->get_name()).empty()) {
                return std::nullopt;
            }
        }
        for (auto& stride : strides) {
            for (auto& symbol : symbolic::atoms(stride)) {
                if (!inside.writes(symbol->get_name()).empty()) {
                    return std::nullopt;
                }
            }
        }
        return math::tensor::TensorLayout(shape, strides, offset);
    };
    auto read_layout = layout_of(read_index);
    auto write_layout = layout_of(write_index);
    if (!read_layout || !write_layout) {
        return std::nullopt;
    }

    // Every iteration writes an element of its own: the target's strides, sorted by size, each at least as far apart
    // as the extent of the smaller ones.
    std::vector<std::pair<symbolic::Expression, symbolic::Expression>> dimensions;
    for (size_t d = 0; d < shape.size(); ++d) {
        auto stride = write_layout->strides()[d];
        if (SymEngine::is_a<SymEngine::Integer>(*shape[d]) &&
            SymEngine::down_cast<const SymEngine::Integer&>(*shape[d]).as_int() == 1) {
            continue;
        }
        if (!SymEngine::is_a<SymEngine::Integer>(*stride)) {
            // A symbolic stride only in the row-major order of a contiguous layout.
            dimensions.clear();
            symbolic::Expression expected = symbolic::one();
            for (size_t k = shape.size(); k-- > 0;) {
                if (!symbolic::eq(write_layout->strides()[k], expected)) {
                    return std::nullopt;
                }
                expected = symbolic::expand(symbolic::mul(expected, shape[k]));
            }
            break;
        }
        auto value = SymEngine::down_cast<const SymEngine::Integer&>(*stride).as_int();
        dimensions.emplace_back(symbolic::integer(value < 0 ? -value : value), shape[d]);
    }
    std::ranges::sort(dimensions, [](auto& a, auto& b) {
        return SymEngine::down_cast<const SymEngine::Integer&>(*a.first).as_int() <
               SymEngine::down_cast<const SymEngine::Integer&>(*b.first).as_int();
    });
    symbolic::Expression span = symbolic::one();
    for (auto& [stride, count] : dimensions) {
        if (!symbolic::is_true(symbolic::Ge(stride, span))) {
            return std::nullopt;
        }
        span = symbolic::expand(symbolic::mul(stride, count));
    }

    CopyPattern result{{}, source->data(), target->data(), *read_layout, *write_layout, read_element->primitive_type()};
    result.axes.assign(nest->begin(), nest->end());
    return result;
}

} // namespace sdfg::parallelization
