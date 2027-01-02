#pragma once

#include <functional>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include <sdfg/analysis/analysis.h>
#include <sdfg/codegen/utils.h>
#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_sdfg.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>

#include "docc/target/axelera/analysis/row_program.h"
#include "docc/target/axelera/codegen/language_extension.h"

namespace docc::target::axelera::codegen {

using namespace sdfg;

/// A buffer as AxScript sees it: rows of PWORD blocks, possibly several slots of them (e.g. pipeline stages).
struct BufferShape {
    types::PrimitiveType element;
    int64_t rows;
    int64_t row_length; ///< elements per row, a multiple of the PWORD lanes
    std::vector<int64_t> slots = {}; ///< extents of the dimensions above the rows, outermost first
    /// Other row lengths the module views the buffer in, each as `<name>_r<length>` (see @ref view_name).
    std::vector<int64_t> views = {};
    /// Rows and elements per row of the tiles a constant argument is stored in one after the other, else 0; the
    /// buffer then holds `rows * row_length / tile_length` rows of `tile_length` elements.
    int64_t tile_rows = 0;
    int64_t tile_length = 0;
};

/**
 * A block of a constant at an offset data selects, such as a selected expert's weights, whose copy into a transient
 * buffer the module leaves out: each core's tile copies of the transient instead copy their tile from the constant,
 * through the RISC-V's DMA (`_docc_indexed_copy`), at `constant + scale * selector` plus the tile's offset in the
 * block. Both are stored tile after tile (see AxScriptCodeGenerator::tile_constants), so a tile is one contiguous
 * block.
 */
struct DirectGather {
    std::string source;
    std::string selector; ///< the loaded scalar's buffer
    int64_t constant;
    int64_t scale;
    int64_t limit; ///< the source's elements
};

/// The view of @p buffer in rows of @p row_length elements that the module declares with atomic.reshape.
std::string view_name(const std::string& buffer, int64_t row_length);

/// The kernel's L1 and IMC buffers as the programs declare them, the same for every program of the kernel.
struct LocalBuffers {
    std::map<std::string, BufferShape> shapes;
    /// L1 vectors and their elements: results per row, a PWORD each, or whole PWORDs of lanes.
    std::map<std::string, std::pair<types::PrimitiveType, int64_t>> vectors;
};

/// The local buffers of @p sdfg; an L1 buffer is a vector unless it is a matrix operand of an MVM.
LocalBuffers local_buffers(const StructuredSDFG& sdfg);

/**
 * Ends an `atomic.copy(...` statement. A copy between DDR or L2 buffers is @p pin ned in program order with an id and
 * an immediate wait for it: alto otherwise schedules such a copy just before the first read of its destination, past
 * other writes to it in between (such as a store into the interior of an output it initializes) and past the markers
 * of sequential loops.
 */
void end_copy(sdfg::codegen::PrettyPrinter& out, AxScriptLanguageExtension& lang, bool pin);

/// The C function, run on an AI core's RISC-V, that copies a rectangle of 32-bit elements between two L1 buffers:
/// (source, target, rows, width, source offset, source row stride, target offset, target row stride), in elements.
inline constexpr const char* COPY_ROWS = "_docc_copy_rows";

/// The C source of COPY_ROWS, which a module using it registers with alto.
inline constexpr const char* COPY_ROWS_SOURCE = R"(
#include <stdint.h>
#include <cache.h>

/* DMAs move data in L1 behind the core's data cache: flushing the rows it reads drops stale lines of what they wrote,
   and flushing the rows it writes writes them back before a DMA reads them (see _docc_flush). */
static int _docc_copy_rows(cfunc_ctx_t* ctx) {
    cfunc_dltensor_t source, target;
    ctx->api->get_dltensor_arg(ctx, 0, &source);
    ctx->api->get_dltensor_arg(ctx, 1, &target);
    uint64_t rows = ctx->api->get_uint64_arg(ctx, 2);
    uint64_t width = ctx->api->get_uint64_arg(ctx, 3);
    uint64_t from = ctx->api->get_uint64_arg(ctx, 4);
    uint64_t from_stride = ctx->api->get_uint64_arg(ctx, 5);
    uint64_t to = ctx->api->get_uint64_arg(ctx, 6);
    uint64_t to_stride = ctx->api->get_uint64_arg(ctx, 7);
    if (ctx->api->has_error(ctx)) return -1;
    const uint32_t* s = (const uint32_t*)source.data + from;
    uint32_t* d = (uint32_t*)target.data + to;
    int64_t read = rows > 0 ? (int64_t)((rows - 1) * from_stride + width) * 4 : 0;
    int64_t written = rows > 0 ? (int64_t)((rows - 1) * to_stride + width) * 4 : 0;
    _docc_flush(s, read);
    uint32_t* first = d;
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t c = 0; c < width; ++c) d[c] = s[c];
        s += from_stride;
        d += to_stride;
    }
    _docc_flush(first, written);
    return 0;
}
)";

/// The C function, run on an AI core's RISC-V, that zeroes rows of bytes of an L1 buffer:
/// (target, rows, width, offset, row stride), in bytes. Guarded tile copies into L1 zero what their clip leaves out.
inline constexpr const char* ZERO_ROWS = "_docc_zero_rows";

/// The C source of ZERO_ROWS, which a module using it registers with alto.
inline constexpr const char* ZERO_ROWS_SOURCE = R"(
#include <stdint.h>
#include <cache.h>

static int _docc_zero_rows(cfunc_ctx_t* ctx) {
    cfunc_dltensor_t target;
    ctx->api->get_dltensor_arg(ctx, 0, &target);
    uint64_t rows = ctx->api->get_uint64_arg(ctx, 1);
    uint64_t width = ctx->api->get_uint64_arg(ctx, 2);
    uint64_t offset = ctx->api->get_uint64_arg(ctx, 3);
    uint64_t stride = ctx->api->get_uint64_arg(ctx, 4);
    if (ctx->api->has_error(ctx)) return -1;
    uint8_t* d = (uint8_t*)target.data + offset;
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t c = 0; c < width; ++c) d[r * stride + c] = 0;
    }
    _docc_flush(d, rows > 0 ? (int64_t)((rows - 1) * stride + width) : 0);
    return 0;
}
)";

/// Emits the begin (@p kind 0) or end (1) marker of a sequential loop whose body the AI cores' RISC-V replays, for the
/// core @p core inside its region (see AxScriptCodeGenerator::emit_loop_marker); returns the loop's number, which
/// the cores' C functions index its trip by.
using LoopMarker = std::function<int64_t(
    sdfg::codegen::PrettyPrinter& out, const structured_control_flow::StructuredLoop& loop, int64_t kind, int64_t core
)>;

/// Whether @p loop, inside a program, is a sequential loop around the program's steps, such as a time loop, which the
/// cores may replay, rather than a loop of the program's own, such as the MVM's over panels.
/// The code generator replays it only if the loop's trips can be counted (see legality::sequential_loop_obstacle).
bool replayed_loop(const structured_control_flow::StructuredLoop& loop);

/**
 * Emits an AI-core region holding explicit memory management: L1 and IMC allocations, serial tile loops, DMA copies
 * between memory levels (`atomic.copy`), local transposes (`atomic.vector_transpose`), IMC loads (`atomic.load_imc`),
 * matmuls (`atomic.matmul`) and datapaths over the region's L1 tiles. A loop of single-row matmuls becomes one matmul
 * over its rows.
 *
 * Branches are predicated rather than emitted as control flow: their operations carry the branch condition as
 * `where=`. Asynchronous copies (a software pipeline's prefetches) carry an id that `A.waits` waits on. AxScript needs
 * each copy waited on in the loop iteration that issued it, so pending copies are waited on at the latest at the end
 * of the iteration and before entering a loop; a pipeline wait waits on all but its most recent commit groups.
 */

class ProgramEmitter {
    /// An asynchronous copy, with the predicate it was issued under.
    struct Transfer {
        std::string id;
        std::string predicate;
    };

    /// The copies a pipeline commit closed.
    struct Group {
        size_t number;
        std::vector<Transfer> transfers;
    };

    const StructuredSDFG& sdfg_;
    AxScriptLanguageExtension& lang_;
    sdfg::codegen::PrettyPrinter& out_;
    std::map<std::string, BufferShape> shapes_;
    /// L1 vectors and their elements: results per row, a PWORD each, or whole PWORDs of lanes.
    std::map<std::string, std::pair<types::PrimitiveType, int64_t>> vectors_;
    /// The region's vectors that row programs stream packed (see analysis::RowProgram::packed): each with the
    /// vector holding it and the PWORD it starts at, and the PWORDs of each vector holding others.
    std::map<std::string, std::pair<std::string, int64_t>> packed_;
    std::map<std::string, int64_t> packed_pwords_;
    sdfg::symbolic::ExpressionMapping counters_;
    std::vector<sdfg::symbolic::Condition> predicates_;

    const std::map<std::string, DirectGather>* direct_gathers_ = nullptr;
    /// A tile copy from a transient of @ref direct_gathers_, as a copy of the tile from the selected block.
    void emit_direct_gather(
        const DirectGather& gather,
        const std::string& container,
        const std::string& local,
        const math::tensor::TensorLayout& src,
        const math::tensor::TensorLayout& dst
    );

    std::vector<Group> committed_; ///< oldest first
    std::vector<Transfer> open_; ///< issued since the last commit
    std::set<size_t> waited_;
    size_t groups_ = 0;
    size_t transfers_ = 0;
    /// Per guarded copy, the dimensions of its guard the device loops being emitted copy whole (see clip).
    std::map<const sdfg::tiles::TileCopyNode*, std::set<size_t>> whole_dims_;
    /// Appended to local buffer names in the region of one of several cores.
    std::string core_suffix_;
    /// The core whose region is being emitted.
    int64_t core_ = 0;
    /// The loops around the program's steps that the cores replay, and their markers.
    std::function<bool(const structured_control_flow::For&)> replays_;
    /// The replayed loops around what is emitted, innermost last: each one's trip symbol and number.
    std::vector<std::pair<sdfg::symbolic::Symbol, int64_t>> replayed_;
    /// The L1 buffers of the core's region: alto, which sees a replayed body once, would otherwise reuse the space of
    /// those the body reads last for buffers it allocates later in the body.
    std::vector<std::string> region_buffers_;
    LoopMarker loop_marker_;
    /// For reductions in datapath loops.
    sdfg::analysis::AnalysisManager* analysis_manager_;

    std::string name(const std::string& container) const;
    std::string expression(const sdfg::symbolic::Expression& expr) const;
    /// The rows @p layout, contiguous rows of whole PWORDs, takes of the local buffer @p local, through a view of it in
    /// rows that long; none if they are not whole rows of such a view.
    std::optional<std::string> merged_rows(const std::string& local, const math::tensor::TensorLayout& layout) const;
    /// Whether each row of @p layout lies within a row of the view of @p container that region() addresses it through.
    bool within_rows(const std::string& container, const math::tensor::TensorLayout& layout) const;
    /// Whether @p copy in @p block, from @p src to @p dst, moves parts of PWORDs, which an exact copy through scratch
    /// does.
    bool exact(
        structured_control_flow::Block& block,
        const sdfg::tiles::TileCopyNode& copy,
        const math::tensor::TensorLayout& src,
        const math::tensor::TensorLayout& dst
    ) const;
    /// Whether the one-dimensional @p layout ends where @p container's elements do.
    bool ends_buffer(const std::string& container, const math::tensor::TensorLayout& layout) const;
    std::string region(
        const std::string& container,
        const math::tensor::TensorLayout& layout,
        sdfg::symbolic::Expression rows = SymEngine::null,
        bool clamp = false
    ) const;
    std::string scope(const std::string& container) const;
    /// Conjunction of the enclosing branch conditions and @p extra, if any.
    std::string predicate(const sdfg::symbolic::Condition& extra = SymEngine::null) const;
    std::string where(const sdfg::symbolic::Condition& extra = SymEngine::null) const;

    /// The row program the Row loop at @p index of @p sequence holds, if it holds one.
    std::optional<analysis::RowProgram> row_program_at(structured_control_flow::Sequence& sequence, size_t index);
    /// The buffers @p region reads or writes in memory; records the vectors its row programs stream packed.
    std::set<std::string> used_buffers(structured_control_flow::ControlFlowNode& region);
    void emit_allocations(const std::set<std::string>& used);
    void emit_sequence(structured_control_flow::Sequence& sequence);
    void emit_branches(structured_control_flow::IfElse& branches);
    void emit_loop(structured_control_flow::StructuredLoop& loop);
    void emit_block(structured_control_flow::Block& block);
    /// Widens a copy of rows of @p global, a transient stored with padded rows, to whole PWORDs.
    void widen_into_padding(sdfg::tiles::TiledCopy& plan, const std::string& global) const;
    /// The plan of @p copy clipped to its guard at the current counters, but for the guard's dimensions a device
    /// loop around copies whole in every iteration (see emit_loop); none if it copies nothing.
    std::optional<sdfg::tiles::TiledCopy> clip(const sdfg::tiles::TileCopyNode& copy) const;
    /// Emits @p copy as a copy of the cores' RISC-V if its global offset moves with the trips of the replayed loops
    /// around (see ScheduleType_AxeleraReplay); whether it did.
    bool emit_tile_copy(structured_control_flow::Block& block, const sdfg::tiles::TileCopyNode& copy);
    /// Whether every dimension of @p copy's guard is whole in the device loops around (see clip).
    bool fully_whole(const sdfg::tiles::TileCopyNode& copy) const;
    /// Zeroes the elements of @p copy's tile in @p local that its clipped plan @p clipped does not copy, none if it
    /// copies nothing: a guarded copy into L1 fills the tile past the global's end with zeros (see TileCopyNode).
    void zero_past_clip(
        const sdfg::tiles::TileCopyNode& copy, const std::optional<sdfg::tiles::TiledCopy>& clipped, const std::string& local
    );
    void emit_tensor_copy(structured_control_flow::Block& block, const math::tensor::TensorCopyNode& copy);
    /// Whether a copy from @p source to @p target is pinned; see end_copy.
    bool pins(const std::string& source, const std::string& target) const;
    /// The L1 scratch span and the scalar views exact copies in @p cores use, allocated once per core.
    void emit_exact_buffers(structured_control_flow::Map& cores);
    /**
     * A tile copy between @p global and the L1 tile @p local whose rows do not start at, or are not, whole PWORDs: a
     * DMA moves the whole PWORDs covering @p global_layout (exact_span) into an L1 scratch span, the AI core's RISC-V
     * copies the rectangle element by element between it and @p local_layout, and a store DMAs the span back. Bits
     * outside the rectangle stay as they were, whatever they encode.
     */
    void emit_exact_copy(
        const std::string& global,
        const std::string& local,
        const math::tensor::TensorLayout& global_layout,
        const math::tensor::TensorLayout& local_layout,
        bool in
    );
    std::string flat_buffer(const std::string& container) const;
    /// The scalar float32 view of an L1 buffer that the RISC-V's C functions take.
    std::string scalar_view(const std::string& buffer) const;
    /// PWORDs of the core's scratch span; 0 if its program has no exact copies.
    int64_t scratch_pwords_ = 0;
    void emit_waits(const std::vector<Transfer>& transfers);
    void wait_all();

public:
    ProgramEmitter(
        const StructuredSDFG& sdfg,
        AxScriptLanguageExtension& lang,
        sdfg::codegen::PrettyPrinter& out,
        std::map<std::string, BufferShape> argument_shapes,
        sdfg::analysis::AnalysisManager* analysis_manager = nullptr
    );
    /// With the kernel's @p locals computed once for all its programs.
    ProgramEmitter(
        const StructuredSDFG& sdfg,
        AxScriptLanguageExtension& lang,
        sdfg::codegen::PrettyPrinter& out,
        std::map<std::string, BufferShape> argument_shapes,
        const LocalBuffers& locals,
        sdfg::analysis::AnalysisManager* analysis_manager = nullptr
    );

    void emit_cores(structured_control_flow::Map& cores);

    /// The transient buffers whose tiles the cores copy straight from a selected block of a constant.
    void set_direct_gathers(const std::map<std::string, DirectGather>* gathers) {
        direct_gathers_ = gathers;
    }

    /// How the sequential loops around the steps of a program are marked for replay.
    void set_loop_marker(std::function<bool(const structured_control_flow::For&)> replays, LoopMarker marker) {
        replays_ = std::move(replays);
        loop_marker_ = std::move(marker);
    }
};

} // namespace docc::target::axelera::codegen
