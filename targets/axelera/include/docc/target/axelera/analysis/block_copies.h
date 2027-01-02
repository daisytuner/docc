#pragma once

#include <memory>
#include <optional>
#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/parallelization/analysis/parallel_patterns.h>
#include <sdfg/passes/pass.h>
#include <sdfg/passes/pipeline.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <string>
#include <vector>

namespace docc::target::axelera::analysis {

using namespace sdfg;

/// A contiguous block of elements that both sides of a copy step through in the same order: `extent` elements from
/// `from` in the source to `to` in the target.
struct BlockCopy {
    sdfg::symbolic::Expression from;
    sdfg::symbolic::Expression to;
    int64_t extent;
};

/// The block @p copy moves, if its counters step through both sides alike, as mixed-radix digits (1, then each the
/// span of the ones before), so that every element of the block is copied once and in order.
std::optional<BlockCopy> block_copy(const parallelization::CopyPattern& copy);

/// The scalar element of the pointer @p name, if it is one.
std::unique_ptr<types::Scalar> pointer_element(const StructuredSDFG& sdfg, const std::string& name);

/// The array @p map's nest writes, if the nest only copies the block of @p extent elements at @p offset of @p source
/// (see IndirectStagingPass) to the start of a different transient array of @p element, so that one copy of the block
/// writes what it does.
std::optional<std::string> copied_block(
    const StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& map,
    const std::string& source,
    const sdfg::symbolic::Expression& offset,
    int64_t extent,
    types::PrimitiveType element
);

/// A block copy a sequential loop's counter places: `extent` contiguous elements from `source` at `from` to
/// `target` at `to`, one of the offsets depending on the counter alone and the other zero.
struct PlacedCopy {
    std::string source;
    std::string target;
    sdfg::symbolic::Expression from;
    sdfg::symbolic::Expression to;
    int64_t extent;
    types::PrimitiveType element;
};

/// The copy @p map's nest makes, if it only copies a contiguous block of one pointer to another of the same element
/// type, at an offset in @p counter on one side and from the start on the other, as `y[n*i + j] = row[j]` copies a row
/// a loop over `i` computed into its place.
std::optional<PlacedCopy> placed_copy(
    const StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& map,
    const sdfg::symbolic::Symbol& counter
);

/// The maps of @p loop's body that are block copies its counter places (see placed_copy).
std::vector<structured_control_flow::Map*> placed_copies(
    const StructuredSDFG& sdfg, sdfg::analysis::AnalysisManager& analysis_manager, structured_control_flow::For& loop
);

/// Whether @p loop's body loads a scalar from an array at a position its counter gives and addresses an element by
/// that scalar, as `a[sel[i]]` does: a selection per iteration, which no staging before the loop covers.
bool selects_by_counter(const StructuredSDFG& sdfg, structured_control_flow::StructuredLoop& loop);

/// Whether the AI cores should replay @p loop rather than have it unrolled: its body multiplies matrices, whose
/// datapaths and MVM loads make every unrolled copy large (a SwiGLU expert is some 60 datapaths), and it uses its
/// counter only to load scalars and to place block copies, as the replay requires (see
/// legality::sequential_loop_obstacle), such as the selections of a mixture-of-experts layer's top k experts and the
/// rows of its gathered contractions. Block fusion may have merged such a load with other work of the body, which
/// LoadSplitPass moves out again after the pipeline.
bool replays_better(
    const StructuredSDFG& sdfg, sdfg::analysis::AnalysisManager& analysis_manager, structured_control_flow::For& loop
);

/// The number of iterations of @p loop if constant, and if its init and stride are.
std::optional<int64_t> constant_trips(structured_control_flow::StructuredLoop& loop);

/// The most iterations a loop is unrolled to (see unrolls).
inline constexpr int64_t MAX_UNROLL = 64;

/**
 * The target's unroll policy (TargetScheduling::unroll), by which docc unrolls loops before the SDFG scheduler:
 * sequential loops of a fixed, small number of iterations whose body uses the counter, one copy of the body per
 * iteration, the counter replaced by its value. The AI cores replay a sequential loop's body as the same tasks every
 * iteration (see codegen::AxScriptCodeGenerator), which a body addressing by its counter is not; alto unrolls loops
 * around several datapaths anyway. Maps and reductions are datapaths, unless the elements they read are selected by
 * values loaded at their counter; loops PlacedCopyPass replays stay.
 */
bool unrolls(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop
);

/// The scalars that @p block loads from array elements, if it consists of only such independent loads; none otherwise.
std::vector<std::string> loaded_scalars(const StructuredSDFG& sdfg, structured_control_flow::Block& block);

} // namespace docc::target::axelera::analysis
