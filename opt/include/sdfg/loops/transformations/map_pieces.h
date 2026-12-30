#pragma once

#include <vector>

#include "sdfg/structured_control_flow/map.h"
#include "sdfg/transformations/transformation.h"

namespace sdfg {
namespace loops {
namespace transformations {

/**
 * @brief Index-set splitting of a map into pieces of iterations whose nested loops run alike.
 *
 * The bounds of the loops nested in a map may take the min or max of terms in the map's counter, as tiles at the edges
 * of a domain clip it: the first tile starts at the domain's start, the others at their own. Over the map's iterations,
 * which a constant start, stride and count give, each min and max takes one term on a run of iterations: a piece. The
 * map's body becomes a branch per piece on the counter's range, each a copy of the body whose bounds take the piece's
 * terms:
 *
 *     map c:                                      map c:
 *       for i = max(0, c - 16); i < c + 116:        if c == 0:      for i = 0; i < c + 116: ...
 *         ...                                       else:           for i = c - 16; i < c + 116: ...
 *
 * The selected symbolic bounds are identical within a piece; their values and
 * the loop extents can still vary with the counter. Undecidable min/max nodes
 * remain in the bounds.
 */
class MapPieces : public ::sdfg::transformations::Transformation {
    structured_control_flow::Map& map_;

    /// Per piece, its first and its end iteration value of the counter, and per nested loop (in depth-first order) its
    /// init and condition there.
    struct Piece {
        int64_t first;
        int64_t end;
        std::vector<std::pair<symbolic::Expression, symbolic::Condition>> bounds;
    };
    std::vector<Piece> pieces_;

public:
    explicit MapPieces(structured_control_flow::Map& map);

    std::string name() const override;

    /// Whether the map has a constant start, positive stride and constant count of at most 65536, and its nested
    /// loops' bounds specialize differently in different iterations.
    bool can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void to_json(nlohmann::json& j) const override;

    static MapPieces from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);

    /// The number of pieces (only valid after can_be_applied returned true).
    size_t pieces() const {
        return pieces_.size();
    }

    /// Per piece, in the order of the branches, its first and end value of the counter (only valid after
    /// can_be_applied returned true).
    std::vector<std::pair<int64_t, int64_t>> ranges() const;

    /// @p expression with each min and max the counter value @p value decides replaced by the term it takes there:
    /// the expression on the piece of @p value.
    static symbolic::Expression
    resolve(const symbolic::Expression& expression, const symbolic::Symbol& counter, int64_t value);
};

} // namespace transformations
} // namespace loops
} // namespace sdfg
