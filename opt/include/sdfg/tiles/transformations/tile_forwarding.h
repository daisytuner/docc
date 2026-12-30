#pragma once

#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/transformations/transformation.h"

namespace sdfg {
namespace transformations {

/**
 * @brief Lets a copy into a local buffer take the tile an earlier copy left in another buffer
 *
 * @p earlier and @p later are blocks of the same sequence, each a staging copy: one TileCopyNode between a local
 * buffer and a global container. After the earlier copy, in or out, its buffer holds the global tile; if nothing
 * changes either before the later copy reads the same tile in, the later copy is redundant, and its buffer can be
 * the earlier one. Legal if
 * - the later copy copies in, both copy whole tiles (no register phase, identity swizzle, trivial guard) of the same
 *   global container, region and buffer layout, and the buffers have the same type,
 * - no step between them writes what the earlier copy accesses: the global tile, its buffer or the symbols of its plan
 *   (see code_motion::may_conflict), and
 * - the later buffer is used in the sequence only, from the later copy on, and nothing from the later copy on writes
 *   the earlier buffer, nor the later one unless the earlier one is dead after the later copy (memory::Liveness: no
 *   path reads it before writing it whole, e.g. a tile copied out and back in to accumulate into), so that renaming
 *   one to the other changes no value read.
 *
 * Applied, the later copy goes and its buffer's uses become uses of the earlier buffer.
 */
class TileForwarding : public Transformation {
    structured_control_flow::Block& earlier_;
    structured_control_flow::Block& later_;

public:
    TileForwarding(structured_control_flow::Block& earlier, structured_control_flow::Block& later);

    std::string name() const override;

    bool can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void to_json(nlohmann::json& j) const override;

    static TileForwarding from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);
};

/**
 * @brief Forwards the rows that a loop's iterations copy into or out of a small tile to a whole tile beside the loop.
 *
 * @p part, a block of @p loop's body, is a whole staging copy (see TileForwarding) of rows of a global container that
 * @p whole, a block of the sequence holding @p loop, copies whole. Rows are the copies' first dimension; the others
 * match, and the part's rows lie within the whole tile in every iteration. Both buffers are local arrays.
 *
 * - Scatter (@p whole before the loop, @p part copies in): the part copy goes and the loop addresses its rows in the
 *   whole buffer. Legal if nothing writes the tile or the whole buffer in between; the loop does not use the whole
 *   buffer, writes the global container only by copying its rows back out, and does not use the part buffer before the
 *   part copy. If the loop changes the rows or the tile, iterations must not share rows, and if it changes the rows,
 *   the whole buffer is not used outside the steps from the whole copy to the loop.
 * - Gather (@p whole after the loop, @p part copies out last): the loop computes its rows in the whole buffer and the
 *   whole copy goes. Legal if the iterations' rows make up the whole tile, each once; nothing else writes the tile in
 *   the loop or between the loop and the whole copy; the whole buffer is used only from the whole copy on; and the part
 *   buffer only in the loop, written before it is read in each iteration.
 *   If the part buffer is like the whole one and holds the rows in place, the steps after use it instead; the loop
 *   must then write only the rows of its iteration (not checked).
 *
 * The loop's accesses of the forwarded buffer move by the rows the part's tile starts at within the whole.
 */
class SubtileForwarding : public Transformation {
    structured_control_flow::Block& whole_;
    structured_control_flow::StructuredLoop& loop_;
    structured_control_flow::Block& part_;

public:
    SubtileForwarding(
        structured_control_flow::Block& whole,
        structured_control_flow::StructuredLoop& loop,
        structured_control_flow::Block& part
    );

    std::string name() const override;

    bool can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void to_json(nlohmann::json& j) const override;

    static SubtileForwarding from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);
};

} // namespace transformations
} // namespace sdfg
