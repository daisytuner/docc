#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <sdfg/analysis/analysis.h>
#include <sdfg/data_flow/library_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/sequence.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <sdfg/structured_sdfg.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>

/**
 * @file
 * The steps of an AxScript program beyond datapath loops: AI-core programs holding explicit memory management, the
 * matrices they address, and the transposes the device's transposer runs.
 */

namespace docc::target::axelera::analysis {

using namespace sdfg;

/**
 * The whole PWORDs a DMA moves for an exact copy of the scalar row rectangle @p layout, which an AI core's RISC-V then
 * reads or overlays element by element: they start at PWORD @ref first (affine in the tile counters) and cover the
 * rectangle from element @ref residue on.
 */
/// The PWORDs of a buffer an exact copy moves its rectangle through: @p pwords from @p first on, the rectangle
/// starting @p residue lanes in.
struct ExactSpan {
    sdfg::symbolic::Expression first;
    int64_t pwords;
    sdfg::symbolic::Expression residue;
};
/**
 * The span of @p layout's rectangle: its first PWORD and lane are constants if its tile origins vary by whole PWORDs,
 * else expressions of the counters, as rows of other than whole PWORDs give, over the most PWORDs any covers.
 * @throws std::runtime_error unless @p layout is a scalar row rectangle of compile-time extents
 */
ExactSpan exact_span(const math::tensor::TensorLayout& layout);
/// The most PWORDs exact_span covers for @p layout, wherever it starts.
int64_t exact_span_bound(const math::tensor::TensorLayout& layout);
/// Whether a copy of @p layout needs exact_span: rows that are not whole PWORDs or do not start at one.
bool needs_exact_copy(const math::tensor::TensorLayout& layout);

/**
 * The rectangle a tile copy moves with the loop counters bound by @p counters: its plan, restricted along every
 * dimension of its ragged-tile guard to the elements up to the guard's bound. The guard's base and bound must then be
 * constants (e.g. tile loops unrolled), as the device's copies have static extents.
 * @return nullopt if the tile lies wholly out of bounds, so nothing is copied
 */
std::optional<sdfg::tiles::TiledCopy>
clipped(const sdfg::tiles::TileCopyNode& copy, const sdfg::symbolic::ExpressionMapping& counters);

/// The rectangle @p plan moves, restricted to @p guard at @p counters (see clipped).
std::optional<sdfg::tiles::TiledCopy> clipped(
    sdfg::tiles::TiledCopy plan, const sdfg::tiles::TileGuard& guard, const sdfg::symbolic::ExpressionMapping& counters
);

/// True if @p loop holds explicit memory management (tile copies, IMC loads, matmuls) rather than datapaths.
bool is_program(structured_control_flow::StructuredLoop& loop);

/// The sequences of @p sequence whose children run one after the other as a program's steps: @p sequence itself and,
/// recursively, the bodies of its sequential loops, such as a scan's over its layers, whose steps the AI cores replay.
std::vector<structured_control_flow::Sequence*> sequential_scopes(structured_control_flow::Sequence& sequence);

/// Container feeding @p connector of @p node in @p block.
/// @throws std::runtime_error if none does
std::string
operand(structured_control_flow::Block& block, const data_flow::LibraryNode& node, const std::string& connector);

struct MatrixArgument {
    int64_t row_length; ///< 0 for a vector; the longest rows it is accessed in
    int64_t elements;
    /// Every row length it is accessed in, such as a matrix of heads written per head and read per token.
    std::set<int64_t> row_lengths = {};
};

/// Pointers that tile copies address as matrices or vectors, with the extent the copies reach over all iterations.
std::map<std::string, MatrixArgument> matrix_arguments(StructuredSDFG& sdfg);

/// A @ref math::tensor::TensorCopyNode writing the `rows x columns` matrix that @ref source stores transposed
/// (`columns x rows`, row-major) into @ref target in row-major order, or @ref matrices such matrices one after the
/// other in the target. The source's rows may be longer, @ref source_row_length elements, and its matrices start
/// @ref source_stride elements apart, as the heads of attention lie side by side in each row of a projection.
struct Transpose {
    std::string source;
    std::string target;
    int64_t rows;
    int64_t columns;
    int64_t matrices = 1;
    int64_t source_row_length = 0;
    int64_t source_stride = 0;
};

/// The transpose @p block consists of, if it is one.
std::optional<Transpose> transpose_of(structured_control_flow::Block& block);

/// A copy of `count` elements of a float vector, from `first`, into a vector of results per row, each element into
/// every lane of its own PWORD: what rows of fewer than a PWORD's lanes read per row (see
/// passes::ColumnBroadcastPass).
struct RowSpread {
    std::string source;
    std::string target;
    int64_t first;
    int64_t count;
};

/// The row spread @p block consists of, if it is one.
std::optional<RowSpread> row_spread(structured_control_flow::Block& block);

/// The arrays of results per row, a PWORD per element: what reductions per row store, and what tile copies move them
/// to.
std::set<std::string> row_results(StructuredSDFG& sdfg, sdfg::analysis::AnalysisManager& analysis_manager);

/// The AI-core program at @p index of @p root, if any.
structured_control_flow::Map* program_at(structured_control_flow::Sequence& root, size_t index);

/// The scalars @p block reads as symbols: in the elements its memlets address and its library nodes' parameters.
std::set<std::string> symbol_reads(structured_control_flow::Block& block);

/// Containers the blocks under @p node read, as data or as symbols (`x[idx]` reads idx), and write.
void accesses(structured_control_flow::ControlFlowNode& node, std::set<std::string>& reads, std::set<std::string>& writes);

/// Whether a block under @p node accesses @p container.
bool touches(structured_control_flow::ControlFlowNode& node, const std::string& container);

} // namespace docc::target::axelera::analysis
