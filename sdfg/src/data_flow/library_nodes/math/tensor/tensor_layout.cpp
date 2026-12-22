#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"

#include <algorithm>
#include <memory>
#include <numeric>

#include <symengine/add.h>
#include <symengine/integer.h>
#include <symengine/mul.h>

#include "sdfg/serializer/json_serializer.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/utils.h"

namespace sdfg::math::tensor {

TensorLayout::TensorLayout(
    const symbolic::MultiExpression& shape, const symbolic::MultiExpression& strides, const symbolic::Expression offset
)
    : shape_(shape), strides_(strides), offset_(offset) {
    if (strides.empty()) {
        strides_ = linear_strides();
    }
}

void TensorLayout::serialize_to_json(nlohmann::json& j) const {
    nlohmann::json shape_arr = nlohmann::json::array();
    sdfg::serializer::JSONSerializer serializer;

    for (auto& dim : shape_) {
        shape_arr.push_back(serializer.expression(dim));
    }
    j["shape"] = shape_arr;

    nlohmann::json stride_arr = nlohmann::json::array();
    for (auto& stride : strides_) {
        stride_arr.push_back(serializer.expression(stride));
    }
    j["strides"] = stride_arr;

    j["offset"] = serializer.expression(offset_);
}

std::string TensorLayout::toStr() const {
    std::stringstream ss;
    ss << "TLayout(shape=[";
    for (auto& s : shape_) {
        ss << s->__str__() << ",";
    }
    ss << "], strides=[";
    for (auto& s : strides_) {
        ss << s->__str__() << ",";
    }
    ss << "]";
    if (!symbolic::eq(offset_, symbolic::zero())) {
        ss << ", offset=" << offset_->__str__();
    }
    ss << ")";
    return ss.str();
}

symbolic::MultiExpression TensorLayout::linear_strides(const symbolic::MultiExpression& shape) {
    symbolic::MultiExpression lin_strides;
    if (shape.empty()) {
        return lin_strides; // no shape -> no strides. Just a wrapper hiding a scalar
    }
    std::size_t dims = shape.size();
    lin_strides.resize(dims);
    lin_strides[dims - 1] = symbolic::integer(1);
    for (int i = static_cast<int>(dims) - 2; i >= 0; --i) {
        lin_strides[i] = symbolic::mul(lin_strides.at(i + 1), shape.at(i + 1));
    }

    return std::move(lin_strides);
}
void TensorLayout::collect_symbols(symbolic::SymbolSet& syms) const {
    for (const auto& dim : shape_) {
        for (auto& atom : symbolic::atoms(dim)) {
            syms.insert(atom);
        }
    }
    for (const auto& dim : strides_) {
        for (auto& atom : symbolic::atoms(dim)) {
            syms.insert(atom);
        }
    }
    for (auto& atom : symbolic::atoms(offset_)) {
        syms.insert(atom);
    }
}

void TensorLayout::replace_symbols(const symbolic::Expression& old, const symbolic::Expression& new_expr) {
    for (auto& dim : shape_) {
        dim = symbolic::subs(dim, old, new_expr);
    }
    for (auto& stride : strides_) {
        stride = symbolic::subs(stride, old, new_expr);
    }
    offset_ = symbolic::subs(offset_, old, new_expr);
}

void TensorLayout::replace_symbols(const symbolic::ExpressionMapping& replacements) {
    for (auto& dim : shape_) {
        dim = symbolic::subs(dim, replacements);
    }
    for (auto& stride : strides_) {
        stride = symbolic::subs(stride, replacements);
    }
    offset_ = symbolic::subs(offset_, replacements);
}

symbolic::Expression TensorLayout::total_elements() const {
    return SymEngine::mul(shape_);
}

symbolic::Expression TensorLayout::memory_span() const {
    // Highest addressed element + 1: offset + sum_d (shape[d]-1) * strides[d] + 1.
    // Assumes non-negative strides (true for all row/col-major and BLAS layouts).
    symbolic::Expression span = offset_;
    for (size_t d = 0; d < shape_.size(); ++d) {
        span = symbolic::add(span, symbolic::mul(symbolic::sub(shape_.at(d), symbolic::one()), strides_.at(d)));
    }
    return symbolic::add(span, symbolic::one());
}

symbolic::MultiExpression TensorLayout::linear_strides() const {
    return std::move(linear_strides(shape_));
}

symbolic::Expression TensorLayout::resolve_element(const symbolic::MultiExpression& indices, bool require_to_element) const {
    auto resolve_dims = indices.size();
    if (resolve_dims != shape_.size() && require_to_element) {
        throw std::invalid_argument(
            "TensorLayout::resolve_element: indices size (" + std::to_string(resolve_dims) +
            ") does not match shape size (" + std::to_string(shape_.size()) + ")"
        );
    } else if (resolve_dims > shape_.size()) {
        throw std::invalid_argument(
            "TensorLayout::resolve_element: indices size (" + std::to_string(resolve_dims) +
            ") is greater than shape size (" + std::to_string(shape_.size()) + ")"
        );
    }

    symbolic::Expression addr = offset_;
    for (size_t i = 0; i < indices.size(); ++i) {
        addr = symbolic::add(addr, symbolic::mul(indices.at(i), strides_.at(i)));
    }
    return addr;
}

std::optional<symbolic::MultiExpression> TensorLayout::partition_offset_into_dimensions() const {
    return partition_offset_into_dimensions(offset_, strides_);
}

std::optional<symbolic::MultiExpression> TensorLayout::partition_offset_into_dimensions(
    const symbolic::Expression& offset_expr, const symbolic::MultiExpression& strides
) {
    size_t n = strides.size();

    // Only attempt this if every stride is an integer immediate.
    std::vector<int64_t> stride_vals(n);
    for (size_t d = 0; d < n; d++) {
        auto stride = symbolic::constant(strides.at(d));
        if (!stride) {
            return std::nullopt;
        }
        stride_vals[d] = *stride;
    }
    bool positive = std::ranges::all_of(stride_vals, [](int64_t stride) {
        return stride > 0;
    });

    symbolic::MultiExpression dim_offsets(n, symbolic::zero());

    // Split the offset into its additive summands (a lone term or 0 are handled too).
    auto offset = symbolic::expand(offset_expr);
    symbolic::MultiExpression summands;
    if (!symbolic::eq(offset, symbolic::zero())) {
        summands = symbolic::summands(offset);
    }

    for (auto& term : summands) {
        // With positive strides, a constant spreads over the dimensions, largest stride first: 70 with strides
        // {64, 1} becomes {1, 6}. If that leaves a remainder, it goes to a single dimension below.
        if (auto value = symbolic::constant(term); value && positive) {
            std::vector<size_t> order(n);
            std::iota(order.begin(), order.end(), 0);
            std::ranges::stable_sort(order, std::greater<>(), [&](size_t d) {
                return stride_vals[d];
            });
            std::vector<int64_t> spread(n, 0);
            auto rest = *value;
            for (auto d : order) {
                spread[d] = rest / stride_vals[d];
                rest %= stride_vals[d];
            }
            if (rest == 0) {
                for (size_t d = 0; d < n; d++) {
                    dim_offsets[d] = symbolic::add(dim_offsets[d], symbolic::integer(spread[d]));
                }
                continue;
            }
        }
        // Each summand must be `imm * x` with `imm` an integer immediate.
        symbolic::Expression imm_expr;
        symbolic::Expression x;
        if (SymEngine::is_a<SymEngine::Integer>(*term)) {
            imm_expr = term;
            x = symbolic::one();
        } else if (SymEngine::is_a<SymEngine::Mul>(*term)) {
            auto coef = SymEngine::rcp_static_cast<const SymEngine::Mul>(term)->get_coef();
            if (!SymEngine::is_a<SymEngine::Integer>(*coef)) {
                return std::nullopt;
            }
            imm_expr = coef;
            x = SymEngine::div(term, imm_expr);
        } else {
            // Bare symbol / power / function: implicit coefficient of 1.
            imm_expr = symbolic::one();
            x = term;
        }

        int64_t imm = SymEngine::rcp_static_cast<const SymEngine::Integer>(imm_expr)->as_int();

        // Attribute the summand to the dimension with the largest |stride| dividing imm.
        int best_dim = -1;
        int64_t best_mag = 0;
        for (size_t d = 0; d < n; d++) {
            int64_t st = stride_vals[d];
            if (st == 0 || imm % st != 0) {
                continue;
            }
            int64_t mag = st < 0 ? -st : st;
            if (best_dim == -1 || mag > best_mag) {
                best_dim = static_cast<int>(d);
                best_mag = mag;
            }
        }
        if (best_dim == -1) {
            return std::nullopt;
        }

        auto contribution = symbolic::mul(symbolic::integer(imm / stride_vals[best_dim]), x);
        dim_offsets[best_dim] = symbolic::add(dim_offsets[best_dim], contribution);
    }

    return dim_offsets;
}

symbolic::Expression TensorLayout::max_accessed_byte_offset_from_ptr(types::PrimitiveType element_type) const {
    symbolic::Expression max_offset = offset_;
    for (size_t i = 0; i < shape_.size(); ++i) {
        max_offset =
            symbolic::add(max_offset, symbolic::mul(symbolic::sub(shape_.at(i), symbolic::integer(1)), strides_.at(i)));
    }
    return symbolic::mul(max_offset, symbolic::integer(types::bit_width(element_type) / 8));
}

bool TensorLayout::is_scalar() const {
    return shape_.empty();
}

TensorLayout TensorLayout::deserialize_from_json(const nlohmann::json& j) {
    symbolic::MultiExpression shape;
    for (const auto& dim : j["shape"]) {
        shape.push_back(symbolic::parse(dim.get<std::string>()));
    }

    symbolic::MultiExpression strides;
    for (const auto& stride : j["strides"]) {
        strides.push_back(symbolic::parse(stride.get<std::string>()));
    }

    symbolic::Expression offset = symbolic::parse(j["offset"].get<std::string>());

    return std::move(TensorLayout(shape, strides, offset));
}

std::ostream& TensorLayout::emit_symbolic_list(std::ostream& stream, const symbolic::MultiExpression& list) {
    stream << "[";
    for (size_t i = 0; i < list.size(); ++i) {
        if (i > 0) {
            stream << ", ";
        }
        stream << list.at(i)->__str__();
    }
    stream << "]";
    return stream;
}

std::ostream& operator<<(std::ostream& stream, const TensorLayout& layout) {
    stream << "{shape=";
    TensorLayout::emit_symbolic_list(stream, layout.shape());
    stream << ", strides=";
    TensorLayout::emit_symbolic_list(stream, layout.strides());
    if (SymEngine::neq(*layout.offset(), *symbolic::integer(0))) {
        stream << ", off=" << layout.offset()->__str__();
    }
    stream << "}";

    return stream;
}

bool TensorLayout::has_linear_accesses(symbolic::MultiExpression shape, symbolic::MultiExpression strides) {
    auto basic_strides = types::Tensor::strides_from_shape(shape);
    if (basic_strides.size() != strides.size()) {
        return false;
    }
    for (size_t i = 0; i < strides.size(); i++) {
        if (!symbolic::eq(basic_strides.at(i), strides.at(i)) && !symbolic::eq(shape.at(i), symbolic::one())) {
            return false;
        }
    }
    return true;
}

bool TensorLayout::has_linear_accesses_no_padding(
    symbolic::MultiExpression shape, symbolic::MultiExpression strides, symbolic::Expression offset
) {
    return has_linear_accesses(shape, strides) && symbolic::eq(offset, symbolic::zero());
}

bool TensorLayout::has_linear_accesses() const {
    return has_linear_accesses(shape_, strides_);
}

bool TensorLayout::has_linear_accesses_no_padding() const {
    return has_linear_accesses_no_padding(shape_, strides_, offset_);
}

bool TensorLayout::has_transposed_strides_no_padding() const {
    if (shape_.size() < 2) {
        return false;
    }
    symbolic::MultiExpression new_shape;
    new_shape.reserve(shape_.size());
    for (size_t i = 0; i < shape_.size() - 2; i++) {
        new_shape.push_back(shape_.at(i));
    }
    new_shape.push_back(shape_.at(shape_.size() - 1));
    new_shape.push_back(shape_.at(shape_.size() - 2));
    symbolic::MultiExpression transposed_strides(strides_);
    transposed_strides[strides_.size() - 2] = strides_.at(strides_.size() - 1);
    transposed_strides[strides_.size() - 1] = strides_.at(strides_.size() - 2);
    return TensorLayout::has_linear_accesses_no_padding(new_shape, transposed_strides, offset_);
}

bool TensorLayout::operator==(const TensorLayout& other) const {
    if (!symbolic::eq(this->offset_, other.offset_)) {
        return false;
    }

    if (this->shape_.size() != other.shape_.size()) {
        return false;
    }
    for (size_t i = 0; i < this->shape_.size(); ++i) {
        if (!symbolic::eq(this->get_dim(i), other.get_dim(i))) {
            return false;
        }
    }

    if (this->strides_.size() != other.strides_.size()) {
        return false;
    }
    for (size_t i = 0; i < this->strides_.size(); ++i) {
        if (!symbolic::eq(this->get_stride(i), other.get_stride(i))) {
            return false;
        }
    }

    return true;
};

std::unique_ptr<TensorLayout> TensorLayout::newaxis(size_t axis) const {
    if (axis > this->shape_.size()) {
        throw std::out_of_range("axis out of range for newaxis");
    }

    symbolic::MultiExpression new_shape = this->shape_;
    symbolic::MultiExpression new_strides = this->strides_;

    new_shape.insert(new_shape.begin() + axis, SymEngine::integer(1));
    new_strides.insert(new_strides.begin() + axis, SymEngine::integer(0));

    return std::make_unique<TensorLayout>(new_shape, new_strides, this->offset_);
}

std::unique_ptr<TensorLayout> TensorLayout::flip(size_t axis) const {
    if (axis >= shape_.size()) {
        throw std::out_of_range("axis out of range for flip");
    }

    symbolic::MultiExpression new_strides = this->strides_;

    // Negate the stride for the specified axis
    new_strides[axis] = SymEngine::neg(this->strides_[axis]);

    // Compute new offset: offset += stride * (shape - 1)
    auto shape_minus_one = SymEngine::sub(this->shape_[axis], SymEngine::integer(1));
    auto offset_adjustment = SymEngine::mul(this->strides_[axis], shape_minus_one);

    symbolic::Expression new_offset = SymEngine::add(this->offset_, offset_adjustment);

    return std::make_unique<TensorLayout>(this->shape_, new_strides, new_offset);
}

std::unique_ptr<TensorLayout> TensorLayout::unsqueeze(size_t axis) const {
    return this->newaxis(axis);
}

std::unique_ptr<TensorLayout> TensorLayout::squeeze(size_t axis) const {
    if (axis >= this->shape_.size()) {
        throw std::out_of_range("axis out of range for squeeze");
    }

    if (!SymEngine::is_a<SymEngine::Integer>(*this->shape_.at(axis))) {
        throw std::invalid_argument("cannot squeeze axis with symbolic size");
    }
    auto dim_size = SymEngine::rcp_dynamic_cast<const SymEngine::Integer>(this->shape_.at(axis))->as_int();
    if (dim_size != 1) {
        throw std::invalid_argument("cannot squeeze axis with size != 1");
    }

    symbolic::MultiExpression new_shape = this->shape_;
    symbolic::MultiExpression new_strides = this->strides_;

    new_shape.erase(new_shape.begin() + axis);
    new_strides.erase(new_strides.begin() + axis);

    return std::make_unique<TensorLayout>(new_shape, new_strides, this->offset_);
}

std::unique_ptr<TensorLayout> TensorLayout::squeeze() const {
    symbolic::MultiExpression new_shape;
    symbolic::MultiExpression new_strides;

    for (size_t i = 0; i < this->shape_.size(); ++i) {
        bool is_size_one = false;
        if (SymEngine::is_a<SymEngine::Integer>(*this->shape_.at(i))) {
            auto dim_size = SymEngine::rcp_dynamic_cast<const SymEngine::Integer>(this->shape_.at(i))->as_int();
            is_size_one = (dim_size == 1);
        }

        if (!is_size_one) {
            new_shape.push_back(this->shape_.at(i));
            new_strides.push_back(this->strides_.at(i));
        }
    }

    return std::make_unique<TensorLayout>(new_shape, new_strides, this->offset_);
}

std::unique_ptr<TensorLayout> TensorLayout::reshape(const symbolic::MultiExpression& new_shape) const {
    // Compute the total number of elements in the current shape
    symbolic::Expression total_elements = this->total_elements();

    // Compute the total number of elements in the new shape
    symbolic::Expression new_total_elements = symbolic::one();
    for (const auto& dim : new_shape) {
        new_total_elements = symbolic::mul(new_total_elements, dim);
    }

    // Check if the total number of elements matches
    if (!symbolic::eq(total_elements, new_total_elements)) {
        throw std::invalid_argument("total number of elements must match for reshape");
    }

    // Compute new strides based on the new shape
    symbolic::MultiExpression new_strides = linear_strides(new_shape);

    return std::make_unique<TensorLayout>(new_shape, new_strides, offset_);
}

std::unique_ptr<TensorLayout> TensorLayout::broadcast(const symbolic::MultiExpression& ref_shape) const {
    // Cannot broadcast
    if (this->shape_.size() > ref_shape.size()) {
        return nullptr;
    }

    long long offset = ref_shape.size() - this->shape_.size();
    symbolic::MultiExpression new_shape;
    symbolic::MultiExpression new_strides;
    for (long long i = 0; i < ref_shape.size(); i++) {
        // Matching extents keep their stride, also for extent 1: only a genuine broadcast (a missing leading
        // dimension or extent 1 against a larger extent) gets stride 0. Otherwise a unit dimension (e.g. a single
        // token) would index inputs with the folded constant 0 while outputs keep `stride * i`, and fusion of the
        // producer's write with the consumer's read would fail on the syntactically different subsets.
        if (i >= offset && symbolic::eq(this->shape_[i - offset], ref_shape[i])) {
            new_shape.push_back(this->shape_[i - offset]);
            new_strides.push_back(this->strides_[i - offset]);
        } else if (i < offset || symbolic::eq(this->shape_[i - offset], symbolic::one())) {
            new_shape.push_back(ref_shape[i]);
            new_strides.push_back(symbolic::zero());
        } else {
            // Incompatible shapes
            return nullptr;
        }
    }

    return std::make_unique<TensorLayout>(new_shape, new_strides, this->offset_);
}

types::PrimitiveType TensorLayout::get_tensor_indvar_type_for_shape(const std::vector<symbolic::Expression>& shape) {
    auto num_elems = SymEngine::mul(shape);
    return types::get_primitive_type_to_hold_upper_bound(num_elems);
}

TensorLayout::TensorLayoutType TensorLayout::is_2d_col_or_row_major() const {
    if (dims() != 2) {
        return TensorLayoutType::LAYOUT_OTHER;
    }
    return is_last_dims_col_or_row_major(strides_);
}

bool TensorLayout::is_last_dims_expressible_as_row_major() const {
    return strides_.size() >= 2 && symbolic::eq(strides_.back(), symbolic::integer(1));
}

TensorLayout::TensorLayoutType TensorLayout::is_last_dims_col_or_row_major(const symbolic::MultiExpression& strides) {
    if (strides.size() < 2) {
        return TensorLayoutType::LAYOUT_OTHER;
    }
    auto innermost_i = strides.size() - 1;
    auto outer_i = innermost_i - 1;
    auto outer = strides.at(outer_i);
    auto inner = strides.at(innermost_i);

    bool col_major = false;
    bool row_major = false;
    if (symbolic::eq(outer, symbolic::integer(1))) {
        col_major = true;
    }
    if (symbolic::eq(inner, symbolic::integer(1))) {
        if (col_major) {
            return TensorLayoutType::LAYOUT_ROW_OR_COL_MAJOR;
        } else {
            return TensorLayoutType::LAYOUT_ROW_MAJOR;
        }
    }
    if (col_major) {
        return TensorLayoutType::LAYOUT_COL_MAJOR;
    } else {
        return TensorLayoutType::LAYOUT_OTHER;
    }
}

} // namespace sdfg::math::tensor
