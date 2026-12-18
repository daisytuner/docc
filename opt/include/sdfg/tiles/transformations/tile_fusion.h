#pragma once

#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/symbolic/assumptions.h"
#include "sdfg/transformations/transformation.h"
#include "sdfg/types/type.h"

namespace sdfg {
namespace transformations {

/**
 * @brief Tile fusion transformation that merges two consecutive sibling tiled Maps
 *
 * Takes two consecutive tiled Maps (each the result of LoopTiling applied to a Map)
 * that communicate through an intermediate array and merges their outer tile loops
 * into a single For loop. The producer's inner iteration range is extended by the
 * computed stencil radius to cover cross-tile reads by the consumer.
 *
 * Before:
 *   map i_tile step S: map i: B[f(i)] = ...A...    // producer
 *   map j_tile step S: map j: A[g(j)] = ...B...    // consumer
 *
 * After:
 *   for tile step S:                                 // For (cross-tile deps)
 *     map i = max(0, tile-r)..min(tile+S+r, N): K1  // extended by radius r
 *     map j = tile..min(tile+S, N):              K2  // unchanged
 *
 * This is the structural enabler for diamond tiling on multi-kernel stencils.
 */
class TileFusion : public Transformation {
    structured_control_flow::StructuredLoop& first_map_;
    structured_control_flow::StructuredLoop& second_map_;
    bool applied_ = false;

    structured_control_flow::StructuredLoop* fused_loop_ = nullptr;
    int radius_ = 0;
    /// Whether a dependence crosses tiles in order, so that the fused loop runs its tiles in sequence.
    bool sequential_ = false;

    /// Shared containers and their computed radii
    struct TileFusionCandidate {
        std::string container;
        int radius;
    };
    std::vector<TileFusionCandidate> candidates_;

    /// Cyclic containers (K2 writes, K1 reads) requiring double buffering
    struct CyclicContainerInfo {
        std::string container;
        int min_offset; ///< Minimum stencil offset in tiled dimension (e.g., -1 for A[i-1])
        int max_offset; ///< Maximum stencil offset in tiled dimension (e.g., +1 for A[i+1])
        int tiled_dim; ///< Which delinearized dimension is tiled
        int tiled_dim_buf_size; ///< Buffer size in tiled dim: S + 2*radius + max_offset - min_offset

        /// Container geometry (shape/strides/offset) from MemoryLayoutAnalysis, used
        /// to re-linearize stencil accesses into the double buffer.
        math::tensor::TensorLayout layout{symbolic::MultiExpression{}};

        int buffer_size; ///< Total buffer elements: tiled_dim_buf_size * product(other_dims)

        /// Element of the double buffer: the scalar every K1 read of the container accesses.
        types::PrimitiveType element = types::PrimitiveType::Void;
    };
    std::vector<CyclicContainerInfo> cyclic_containers_;

public:
    /**
     * @brief Construct a tile fusion transformation
     * @param first_map The first (producer) outer tile loop
     * @param second_map The second (consumer) outer tile loop; a sequential loop on either side fuses into a sequential
     *        loop, which runs both in order, and only maps fuse with a halo
     */
    TileFusion(structured_control_flow::StructuredLoop& first_map, structured_control_flow::StructuredLoop& second_map);

    virtual std::string name() const override;

    /**
     * @brief Whether the two tile loops can be fused.
     *
     * With a halo, containers K2 writes and K1 reads (cyclic containers) are double-buffered; each needs delinearizable
     * unit-stride reads with constant offsets in the tiled dimension, all of the same scalar element.
     */
    virtual bool
    can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    /**
     * @brief Fuses the tile loops; K1's reads of cyclic containers are redirected to double buffers of the element
     * recorded by can_be_applied.
     */
    virtual void apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    virtual void to_json(nlohmann::json& j) const override;

    static TileFusion from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);

    /// Get the fused For loop (only valid after apply)
    structured_control_flow::StructuredLoop* fused_loop() const;

    /// Get the computed radius (only valid after can_be_applied returns true)
    int radius() const;

    /// Whether the fused loop runs its tiles in sequence, a For, rather than as a Map (only valid after
    /// can_be_applied returns true)
    bool sequential() const;

private:
    /// Fuses the two maps' bodies into one loop over their tiles, the first's body before the second's.
    void apply_aligned(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager);
};

} // namespace transformations
} // namespace sdfg
