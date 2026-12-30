#pragma once

#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "sdfg/analysis/analysis.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/data_flow_graph.h"
#include "sdfg/data_flow/memlet.h"
#include "sdfg/memory/layout.h"
#include "sdfg/structured_control_flow/control_flow_node.h"
#include "sdfg/structured_control_flow/reduce.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/targets/gpu/gpu_offload_schedule_type.h"
#include "sdfg/targets/gpu/gpu_types.h"
#include "sdfg/tiles/analysis/reduction_analysis.h"
#include "sdfg/tiles/analysis/tile_analysis.h"
#include "sdfg/tiles/buffer_layout.h"
#include "sdfg/tiles/locality.h"
#include "sdfg/tiles/tiled_copy.h"
#include "sdfg/transformations/transformation.h"
#include "sdfg/types/type.h"

namespace sdfg {
namespace transformations {

/**
 * @brief Local-storage transformation.
 *
 * Relocates a compile-time-bounded region (a *tile*) of a large pointer or array
 * container into a small, densely packed, contiguous local buffer whose storage
 * space is derived from the schedule (see @ref tiles::LocalityPlan::required_space)
 * unless given explicitly.
 *
 */
class LocalStorage : public Transformation {
public:
    /// Normalized tile description handed from can_be_applied() to apply().
    struct TileInfo {
        /// Overapproximated integer extents per delinearized dimension.
        std::vector<symbolic::Expression> dimensions;
        /// Tile min indices per dimension (bases for index subtraction).
        std::vector<symbolic::Expression> bases;
        /// Tile max valid indices per dimension (from MemoryTile::max_subset), e.g.
        /// min(_s0-1, base+extent-1, ...). Used to element-predicate global copies
        /// so the over-approximated tile never touches out-of-bounds memory.
        std::vector<symbolic::Expression> maxes;
        /// Layout strides from MemoryLayoutAnalysis (original re-linearization).
        std::vector<symbolic::Expression> strides;
        /// Layout offset from MemoryLayoutAnalysis.
        symbolic::Expression offset = symbolic::integer(0);

        /// Indices of the varying (extent > 1) dims, in dimension order. The
        /// degenerate extent-1 dims collapse to their base and carry no buffer axis.
        std::vector<size_t> varying_dims() const;
        /// Extents of the varying dims, in dimension order.
        std::vector<symbolic::Expression> varying_sizes() const;
        /// The source geometry as a tiles @ref tiles::Layout over the varying tile
        /// coordinate (shape = varying extents, strides = varying dims' strides,
        /// offset = layout offset with each dim's `base*stride` folded in). So
        /// `source_layout().apply_coords(tile_indices)` == @ref original_subset.
        tiles::Layout source_layout() const;
        /// Container linear address for per-varying-dim @p tile_indices (extent-1
        /// dims use their base). Pure; unit-testable.
        std::vector<symbolic::Expression> original_subset(const std::vector<symbolic::Expression>& tile_indices) const;
        /// Per-varying-dim local tile index (@p access_subset[d] - base[d]) for a
        /// body access. Pure; unit-testable.
        std::vector<symbolic::Expression> local_index(const std::vector<symbolic::Expression>& access_subset) const;
    };

    /// True if any library node in @p loop's body has side effects (may touch
    /// memory outside the tracked memlets, so localization must bail).
    static bool has_side_effect(structured_control_flow::StructuredLoop& loop);

private:
    structured_control_flow::StructuredLoop& loop_;
    const data_flow::AccessNode& access_node_;
    std::string container_;
    std::string local_name_; ///< Name of the created local buffer (valid after apply())
    types::StorageType storage_type_; ///< Storage type for the local buffer (derived by can_be_applied)
    TileInfo tile_info_; ///< Populated by can_be_applied()
    tiles::LocalityPlan plan_; ///< Schedule classification (populated by can_be_applied)
    bool swizzle_layout_ = false; ///< XOR-swizzle the NV_Shared inner index instead of padding it
    bool lane_contiguous_ = false; ///< Lay the NV_Shared tile thread-linearly (flat, no slots) for the CDNA async
    bool transpose_layout_ = false; ///< Store the (no-slot) NV_Shared tile column-major (reversed tile axes)
                                    ///< global->LDS DMA, which writes lane-contiguous from a wave-uniform base.
    std::optional<types::StorageType> storage_; ///< Explicit storage type of the local buffer
public:
    /// A region of the tile the copy-out writes back, into a container of the same layout, instead of all of it.
    struct WriteBack {
        std::string target; ///< The container written back to, laid out as the staged one
        size_t dimension; ///< The delinearized dimension the region bounds
        symbolic::Expression low; ///< Its first index there
        symbolic::Expression high; ///< Its end index there (exclusive)
        symbolic::Expression extent; ///< A constant bound on high - low
    };

    /// Writes back only @p region of the tile (see WriteBack); set before apply.
    void write_back(WriteBack region) {
        write_back_ = std::move(region);
    }

private:
    std::optional<WriteBack> write_back_;
    bool restricting_ = false; ///< Whether build_tiled_copy builds the copy-out of write_back_
    std::unordered_set<const data_flow::Memlet*> group_memlets_; ///< Memlets in the selected tile group
    /// Element of the local buffer: the scalar the container's memory holds within the loop (set by prepare)
    types::PrimitiveType element_ = types::PrimitiveType::Void;
    std::vector<structured_control_flow::Reduce*> reduce_retargets_; ///< non-cooperative Reduce nodes to retarget in
                                                                     ///< apply()
    std::vector<structured_control_flow::Reduce*> grid_reduce_owners_; ///< grid-parallel ancestor Reduce nodes to
                                                                       ///< demote to Map (atomic merge)
    bool atomic_merge_ = false; ///< copy-out atomically merges the per-block partial into the global accumulator
    bool container_read_ = false; ///< Container is read in the loop (set by can_be_applied)
    bool container_written_ = false; ///< Container is written in the loop (set by can_be_applied)

    /// Check localization preconditions and populate the tile, access group,
    /// storage plan, buffer element, and reduction-retargeting state without
    /// modifying the SDFG. The container's memory must hold one scalar element
    /// within the loop (accesses may differ only in signedness or same-width views).
    /// Returns false if localization is unsupported; does not preview reduction
    /// footprints (see @ref reduction_buffers_supported).
    bool prepare(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager);

    /// Set element_ to the scalar the container's memory holds within the loop; same-width views of it keep their own
    /// scalar (rewrite_body). Returns false if the memory holds no single scalar there.
    bool resolve_element(analysis::AnalysisManager& analysis_manager);

    /// Preview localization on a native nest copy and require exact affected reduction
    /// footprints. Rejects partial-buffer localization and materialized
    /// accumulator retargeting without modifying the original SDFG.
    bool reduction_buffers_supported(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager);

    /// Allocate the local buffer, emit copies, and rewrite accesses and reduction
    /// owners using state from a successful @ref prepare on the same graph.
    /// Skips applicability checks so the detached preview can use the same rewrite.
    void apply_prepared(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager);

    /// Copy the tile in before the loop iff the container is read there.
    bool needs_copy_in() const {
        return container_read_;
    }

    /// Copy the tile back after the loop iff the container is written there.
    bool needs_copy_out() const {
        return container_written_;
    }

    /// Hard capacity guard: max scalar slots the local buffer may occupy.
    size_t max_tile_elements() const {
        return 1u << 16;
    }

    /// Element-predicate a global copy: AND over varying dims of `base[d] +
    /// tile_index <= maxes[d]`, so the over-approximated tile skips out-of-bounds
    /// global elements. @p tile_indices are per varying dim. boolTrue if unbounded.
    /// Conjuncts provably always-true under @p assums (given @p params) are
    /// dropped, so a fully-covering tile emits no guard at all.
    symbolic::Condition boundary_guard(
        const data_flow::Subset& tile_indices,
        const symbolic::SymbolSet& params = {},
        const symbolic::Assumptions& assums = {}
    ) const;

    /// Private/CPU path: copy-in (when @p writeback is false) or copy-out (true).
    /// A plain copy routes through the unified TileCopyNode; a grid-reduction
    /// accumulator uses the atomic-merge nest.
    void emit_private_copy(
        builder::StructuredSDFGBuilder& builder,
        analysis::AnalysisManager& analysis_manager,
        structured_control_flow::Sequence& parent,
        const tiles::PackedBuffer& buffer,
        const types::IType& buffer_type,
        const types::IType& pointer_type,
        bool writeback
    );

    /// The realized movement plan for the staged tile: the value-level TiledCopy,
    /// the spatial axes that cooperatively split it (empty = whole-block), and the
    /// ragged-boundary guard over the dispatcher's flat index.
    struct BuiltCopy {
        tiles::TiledCopy plan;
        std::vector<int> coop_axes;
        tiles::TileGuard guard;
        symbolic::Expression coop_threads; ///< symbolic cooperating thread count (null = unknown)
        size_t coop_lanes = 1; ///< lanes of a wave-granular slot axis that join the copy
    };

    /// Build the complete movement plan for the staged tile from its geometry.
    /// The buffer placement selects the copy — dense whole-block (no slots),
    /// per-thread-slot (slots, the swizzle riding on the plan), or lane-contiguous
    /// flat (@ref tiles::Placement::Flat) — so this is the single place the copy's
    /// data-movement logic lives; callers only choose placement, direction, and
    /// barriers. @p guard_scope supplies the assumptions that discharge the guard.
    BuiltCopy build_tiled_copy(
        analysis::AnalysisManager& analysis_manager,
        structured_control_flow::Sequence& guard_scope,
        const tiles::PackedBuffer& buffer,
        const types::IType& pointer_type,
        const std::vector<symbolic::Expression>& slot_sizes,
        const std::vector<symbolic::Expression>& slot_indices,
        const std::vector<symbolic::Expression>& slot_indvars,
        const std::vector<symbolic::Expression>& slot_inits,
        const std::vector<symbolic::Expression>& slot_strides
    );

    /// Emit a built copy as a single TileCopyNode in a fresh block placed before
    /// (or, when @p after, after) @p anchor in @p scope, wiring _dst/_src per
    /// @p direction, with optional leading/trailing barriers.
    void emit_copy_node(
        builder::StructuredSDFGBuilder& builder,
        structured_control_flow::Sequence& scope,
        structured_control_flow::ControlFlowNode& anchor,
        bool after,
        const BuiltCopy& copy,
        const data_flow::ImplementationType& impl,
        const types::IType& pointer_type,
        tiles::CopyDirection direction,
        bool leading_barrier,
        bool trailing_barrier
    );

    /// Ragged-boundary guard for the tile @p vsizes: one @ref tiles::TileGuard::Dim
    /// per varying dim whose worst-case coordinate is not provably in bounds.
    tiles::TileGuard tile_boundary_guard(
        analysis::AnalysisManager& analysis_manager,
        structured_control_flow::Sequence& guard_scope,
        const std::vector<symbolic::Expression>& vsizes
    );

    /// Redirect every container access in the loop body to the local buffer,
    /// prefixed by the per-thread @p slot_indices. An access that views the
    /// memory as another scalar of the same width keeps its scalar.
    void rewrite_body(
        builder::StructuredSDFGBuilder& builder,
        analysis::AnalysisManager& analysis_manager,
        const tiles::PackedBuffer& buffer,
        const types::IType& buffer_type,
        const std::vector<symbolic::Expression>& slot_indices
    );

    /// A library-node operand's own view of @p buffer: its shape, the buffer's tile
    /// strides, and the buffer offset of its origin (slot + position within the tile).
    std::optional<math::tensor::TensorLayout> operand_view(
        const memory::Access& access,
        const tiles::PackedBuffer& buffer,
        const std::vector<symbolic::Expression>& slot_indices
    ) const;

    /// Choose the bank-conflict policy of @p buffer staged in banked memory: pad per-thread
    /// slots for the cooperative stores, or pad rows for the subgroup reads library nodes
    /// declare on their operands.
    void choose_conflict_policy(
        analysis::AnalysisManager& analysis_manager, tiles::PackedBuffer& buffer, types::PrimitiveType element_type
    );

public:
    /**
     * @brief Construct a local-storage transformation for @p access_node's
     *        container within @p loop. Direction and storage space are derived by
     *        can_be_applied().
     *
     * @param swizzle_layout A bank-conflict-free NV_Shared tile uses an XOR
     *        *swizzle* of the inner index instead of *padding* — no wasted columns
     *        and the layout `ldmatrix` needs. Requires a power-of-two inner block;
     *        falls back to padding otherwise.
     * @param lane_contiguous The NV_Shared tile is laid out flat and thread-linear
     *        (slots folded, no padding), staged by a full-block cooperative copy.
     *        Required by the CDNA async global->LDS DMA (`global_load_lds`).
     * @param transpose_layout Store a cooperative (no-slot) NV_Shared tile
     *        column-major (its tile axes reversed), so consumers read it transposed
     *        without a separate pass. A pure affine relabelling of storage.
     * @param storage Storage type of the local buffer, overriding the one derived
     *        from the schedule, which still decides whether and how the tile is staged.
     */
    LocalStorage(
        structured_control_flow::StructuredLoop& loop,
        const data_flow::AccessNode& access_node,
        bool swizzle_layout = false,
        bool lane_contiguous = false,
        bool transpose_layout = false,
        std::optional<types::StorageType> storage = std::nullopt
    )
        : loop_(loop), access_node_(access_node), container_(access_node.data()),
          storage_type_(types::StorageType::CPU_Stack()), swizzle_layout_(swizzle_layout),
          lane_contiguous_(lane_contiguous), transpose_layout_(transpose_layout), storage_(std::move(storage)) {
    }

    std::string name() const override {
        return "LocalStorage";
    }

    /**
     * @brief Precondition check: verifies the container is a pointer used in the
     *        loop, resolves a single tile group with integer extents, derives the
     *        storage space, and populates tile_info_ — rejecting any schedule the
     *        apply path cannot yet handle.
     */
    bool can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    /// Allocate the buffer, emit the derived copies, and redirect loop-body
    /// accesses to the buffer.
    void apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;

    /// JSON serialization.
    void to_json(nlohmann::json& j) const override;

    /// JSON deserialization.
    static LocalStorage from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);

    /// Name of the created local buffer (valid after apply()).
    const std::string& local_container() const {
        return local_name_;
    }

    /// Tile info (valid after can_be_applied() returns true).
    const TileInfo& tile_info() const {
        return tile_info_;
    }

    /// Storage type of the local buffer.
    const types::StorageType& storage_type() const {
        return storage_type_;
    }
};

} // namespace transformations
} // namespace sdfg
