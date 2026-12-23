#pragma once

/**
 * @file utils.h
 * @brief Rewrites of loop nests the Axelera scheduler composes from docc's transformations: flattening dense nests,
 *        distributing and fusing the steps over rows, and splitting nests that stream more arrays than a datapath
 *        reads.
 */

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <vector>

namespace docc::target::axelera::transformations {

using namespace sdfg;

/**
 * Collapses the perfect nest of maps at @p outer into one map over their linear index (docc's MapCollapse) if the
 * counters only index memlets, each index then an affine function of the linear one, as `x[i * n + j]` is under maps
 * over i < m and j < n (docc's MemletSimplification proves it, extents symbolic or not). Datapaths stream a single
 * dimension.
 * @return the flat map, or nullptr if the nest is not such a nest, which it then leaves as it is
 */
structured_control_flow::Map* flatten_dense_nest(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& outer
);

/**
 * Distributes the body of @p map, which fusion may have filled with several steps over the same rows (e.g. a relu,
 * the absmax of each row, and its quantization), into one map per step. A step is a reduction with the block
 * initializing its accumulator and the blocks after it that compute from its result, or any other child. This is
 * legal if no iteration touches array elements another writes, and no scalar passes from one step to another;
 * accumulators that later steps read go to an array first. A body that is a map over the elements of each row, which
 * fusion may have filled with several nests' bodies, is first distributed with docc's LoopDistribute, each part a
 * step. Maps around the map over rows, as over the heads of attention, are distributed with it, so accumulators take
 * an element per iteration of all of them.
 * @return the maps in order, ending with @p map
 */
std::vector<structured_control_flow::Map*> distribute_rows(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& map
);

/// fuse_rows within the AI-core loop @p cores alone.
bool fuse_rows(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& cores
);

/**
 * Splits the nest at @p map (a perfect nest of maps counting from zero in unit steps around one block) whose body
 * streams more arrays than a datapath has IFDs into nests that each stream at most that many. The
 * first nest computes a value of the body from at most two arrays into a new array, one element per iteration,
 * which the rest of the body then streams instead; the rest is split again as long as it needs to. With @p local,
 * the new arrays are L1 buffers of the nest's rows, as in an MVM loop; otherwise they are flat arrays in memory. The
 * target picks the value and the array; docc's MapFission splits the nest there.
 * @return the nests in order, ending with @p map; only @p map if it needs no split or its body cannot be split
 */
std::vector<structured_control_flow::Map*> split_streams(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& map,
    bool local
);

} // namespace docc::target::axelera::transformations
