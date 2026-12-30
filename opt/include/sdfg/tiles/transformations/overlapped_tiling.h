#pragma once

#include <optional>

#include <map>
#include <string>
#include <vector>

#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/transformations/transformation.h"
#include "sdfg/types/type.h"

namespace sdfg {
namespace transformations {

/**
 * @brief Overlapped (trapezoid) time tiling of a time loop over stencil steps.
 *
 * The time loop's body is a sequence of steps, loop nests whose outermost loops run over one dimension of the
 * containers they write, the tiled dimension, and read them there at constant offsets. Bands of @p height time steps
 * then run tile by tile, each tile @p width elements of the tiled dimension:
 *
 *     for tb = t0; tb < T; tb += H:
 *       map k over the tiled dimension, in steps of W:
 *         copy the rows [k - H*R, k + W + H*R) of every container the steps write into a buffer of the tile
 *         for t = tb; t < min(tb + H, T); t++:
 *           every step over the rows of its output it must compute so that the tile's rows are exact after the band,
 *           [k - R_s(t), k + W + R_s(t)), in the buffers
 *         copy the tile's rows [k, k + W) of each buffer into a shadow of its container
 *       copy the shadows' rows back
 *
 * where R is the steps' radius per time step, the sum of the offsets at which they read what the steps write, and
 * R_s(t) the radius the steps after step s at time t still read. A tile recomputes the rows of its neighbours that it
 * reads, instead of waiting for them: the tiles of a band are independent, a map, and a tile's buffers hold all the
 * band accesses. The shadows keep every tile reading the band's initial rows of its neighbours.
 */
class OverlappedTiling : public Transformation {
public:
    /// A container the steps write, which every tile keeps a buffer of.
    struct Buffered {
        std::string container;
        /// The dimension of its delinearized layout the steps' outermost counters index.
        size_t dimension = 0;
        math::tensor::TensorLayout layout{symbolic::MultiExpression{}};
        types::PrimitiveType element = types::PrimitiveType::Void;
        /// The offset of the steps' writes in the tiled dimension, relative to their outermost counter.
        int64_t write_offset = 0;
        /// Per access, its step and offset in the tiled dimension: the rows the steps access.
        std::vector<std::pair<size_t, int64_t>> accesses;
    };

    /// The rows of a container a tile owns, which it writes back into the container's shadow after the band.
    struct Owned {
        std::string container;
        std::string shadow;
        size_t dimension = 0;
        /// In the tile map's counter: the first owned index of the dimension and the end.
        symbolic::Expression low;
        symbolic::Expression high;
        /// A constant bound on high - low: the tile's width.
        symbolic::Expression extent;
    };

    /// A step of the time loop's body.
    struct Step {
        structured_control_flow::StructuredLoop* loop = nullptr;
        /// The offset of its writes in the tiled dimension.
        int64_t write_offset = 0;
        /// The largest distance, in the tiled dimension, at which it reads what the steps write.
        int64_t radius = 0;
    };

private:
    structured_control_flow::StructuredLoop& time_loop_;
    size_t width_;
    size_t height_;
    bool uniform_;
    bool staged_;
    std::optional<int64_t> origin_;
    std::vector<Owned> owned_;

    std::vector<Step> steps_;
    std::vector<Buffered> buffered_;

    structured_control_flow::StructuredLoop* band_loop_ = nullptr;
    structured_control_flow::Map* tile_map_ = nullptr;

public:
    /**
     * @param time_loop The time loop, a For of stride 1 whose counter no step uses
     * @param width The elements of the tiled dimension per tile
     * @param height The time steps per band
     * @param uniform Run every time step of a band over the rows of its first, R_s(t) = R_s(tb), so that a band's
     *        steps are the same tasks, as targets that replay a loop's body need: the rows a step computes beyond those
     *        the band still reads grow stale from the buffer's edges inwards, R per time step, and never reach the
     *        tile's rows.
     * @param staged Leave the tiles' buffers to the target's staging: the steps keep accessing the containers, and a
     *        tile's copy of a container, staged around the band's time loop, writes back only its own rows into the
     *        container's shadow (see owned)
     * @param origin Where the tiles start in the tiled dimension, at most the first element the steps compute: tile k
     *        then holds [origin + k W, origin + (k + 1) W), as a target needs whose tiles' boundaries must fall on
     *        whole aligned vectors. By default, the first element the steps compute.
     */
    OverlappedTiling(
        structured_control_flow::StructuredLoop& time_loop,
        size_t width,
        size_t height,
        bool uniform = false,
        bool staged = false,
        std::optional<int64_t> origin = std::nullopt
    );

    std::string name() const override;

    bool can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    void to_json(nlohmann::json& j) const override;

    static OverlappedTiling from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);

    /// The loop over the bands (only valid after apply).
    structured_control_flow::StructuredLoop* band_loop() const;

    /// The map over a band's tiles (only valid after apply).
    structured_control_flow::Map* tile_map() const;

    /// Per container the steps write, the rows a tile owns and the shadow it writes them back into (only valid after
    /// apply).
    const std::vector<Owned>& owned() const {
        return owned_;
    }

    /// The steps' radius per time step (only valid after can_be_applied returned true).
    int64_t radius() const;
};

} // namespace transformations
} // namespace sdfg
