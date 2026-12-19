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
 *   either buffer, so that renaming one to the other changes no value read.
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
 * @brief Lets the tile copies of a loop's iterations take their rows from, or put them in, the tile of a step beside
 * the loop, which holds them all
 *
 * @p part is a block of @p loop's body, a whole staging copy (see TileForwarding) of rows of the global container that
 * @p whole, a block of the sequence holding @p loop, copies in or out whole too. Rows are the copies' first dimension:
 * the part's tile has the same extents and strides in the others, and its first row lies within the whole tile, for
 * every iteration of the loops around it with constant bounds.
 *
 * - Scatter: @p whole runs before the loop and @p part copies in. After the whole copy its buffer holds the rows each
 *   iteration copies, as long as nothing writes them or the buffer; the part copy goes, and the loop addresses its
 *   rows in the whole buffer. Legal if nothing between the copies writes the tile or the whole buffer, the loop does
 *   not use the whole buffer itself, and writes the global container only by copying out the rows it copied in. If
 *   the loop writes the rows, the whole buffer is not used after it.
 * - Gather: @p whole runs after the loop and copies in, @p part copies out last in its iteration. Copied out, each
 *   iteration's rows are in its buffer; if the iterations' rows make up the whole tile, each once, the loop computes
 *   them right in the whole buffer and the whole copy goes. Legal if nothing between the loop and the whole copy
 *   writes the tile, the whole buffer is used only from the whole copy on, and the part buffer only in the loop, which
 *   writes it in a step of its body before the steps that read it. If the part buffer already is a buffer like the
 *   whole one, holding each iteration's rows where the whole copy would, the steps from the whole copy on read the
 *   part buffer instead, if neither buffer changes after the loop.
 *
 * The buffers are local arrays of the same rows. The loop's accesses of the forwarded buffer, memlets, tile copies and
 * library-node operands alike, move by the rows the part's tile starts at within the whole.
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
