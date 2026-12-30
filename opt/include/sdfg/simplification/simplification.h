#pragma once

#include <functional>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/plugins/plugins.h"
#include "sdfg/plugins/targets.h"
#include "sdfg/structured_sdfg.h"

namespace sdfg {
namespace simplification {

struct SimplifyConfig {
    /// If enabled, the constant elimnation pipeline is run after every dead data and dead code elimination
    bool use_const_elimination = true;
    /// If enabled, runs the symbol evolution pass which eliminates symbols correlated to loop iterators
    bool run_symbol_evolution = false;
    /// If enabled, runs the old map fusion (by access) and additional passes
    bool run_old_map_fusion = true;
    /// Called with the SDFG directly before running the new loop fusion (if enabled)
    std::function<void(const StructuredSDFG&)> on_pre_new_fusion;
    /// Called with the SDFG directly after running the new loop fusion (if enabled)
    std::function<void(const StructuredSDFG&)> on_post_new_fusion;
};

/**
 * @brief Simplifies a structured SDFG by running the default optimization pipeline.
 *
 * Applies a fixed sequence of passes that bring the SDFG into a canonical, data-parallel form:
 *  1. Symbol promotion, followed by dataflow and symbolic simplification.
 *  2. Structured control flow cleanup: common assignment elimination, while-to-for conversion,
 *     condition elimination and loop normalization (optionally followed by symbol evolution).
 *  3. Memlet combination, scalar replacement, code motion and pointer evolution.
 *  4. Auto-parallelization, converting for loops into maps and reductions.
 *  5. Optional new loop fusion (if @p options.use_new_fusion_in_simplify is set).
 *  6. Optional old map fusion, followed by code motion, FMA fusion/splitting and reciprocal math
 *     (if @p config.run_old_map_fusion is set).
 *
 * Dead data elimination, dead code elimination and (if @p config.use_const_elimination is set)
 * constant elimination are interleaved between the stages to clean up intermediate artifacts.
 *
 * @param context          Plugin context, used to look up the target handler for target-dependent
 *                         decisions (e.g. FMA fusion and reciprocal math).
 * @param builder          Builder owning the SDFG to simplify; the SDFG is modified in place.
 * @param analysis_manager Analysis manager for the SDFG; analyses are invalidated by the passes as needed.
 * @param options          Target options selecting the target and controlling target-dependent behavior,
 *                         such as whether the new loop fusion is run.
 * @param config           Fine-grained control over which optional stages are run and hooks invoked
 *                         around the new loop fusion. See SimplifyConfig.
 * @return true if any pass modified the SDFG, false otherwise.
 */
bool simplify(
    const plugins::Context& context,
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    const docc::target::TargetOptions& options,
    const SimplifyConfig& config = {}
);

} // namespace simplification
} // namespace sdfg
