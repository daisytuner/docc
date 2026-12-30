#pragma once

#include <optional>
#include <string>

#include "sdfg/function.h"
#include "sdfg/transformations/transformation.h"

namespace docc::target::axelera::transformations {

using namespace sdfg;

/**
 * @brief Stores the rows of a transient apart by a pitch past their length.
 *
 * The transient, a pointer the program allocates once, is viewed as a row-major matrix of @p rows rows of @p length
 * elements. Every access to its elements must be affine in induction variables of constant ranges such that it stays
 * within a row (see ArrayPermute), and every library node's operand of it must stride across rows by whole rows and
 * stay within a row otherwise. Its rows are stored @p pitch elements apart instead: each access moves to its row's
 * new start, each operand strides by the pitch across rows (see LibraryNode::relocalize_operand), and the allocation
 * grows to `rows * pitch` elements. The elements past each row's length hold
 * nothing, which lets rows of whole PWORDs stream without crossing into the next row.
 *
 * The function records the length of the rows in its metadata (see row_length()).
 */
class ArrayPadding : public sdfg::transformations::Transformation {
    std::string container_;
    int64_t rows_;
    int64_t length_;
    int64_t pitch_;

public:
    ArrayPadding(const std::string& container, int64_t rows, int64_t length, int64_t pitch);

    std::string name() const override;

    bool can_be_applied(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;

    void apply(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;

    void to_json(nlohmann::json& j) const override;

    static ArrayPadding from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);
};

/// The length of the rows of @p container that ArrayPadding stored apart by a pitch past it, if it did.
std::optional<int64_t> row_length(const Function& function, const std::string& container);

} // namespace docc::target::axelera::transformations
