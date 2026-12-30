#include "docc/target/axelera/legality/datapath.h"
#include <cstdlib>

#include <sdfg/analysis/loop_analysis.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>

#include "docc/target/axelera/analysis/container_elements.h"
#include "docc/target/axelera/analysis/datapath_nest.h"
#include "docc/target/axelera/codegen/datapath.h"
#include "docc/target/axelera/legality/legality.h"
#include "docc/target/axelera/machine.h"
#include "docc/target/axelera/options.h"

namespace docc::target::axelera::legality {

using namespace sdfg;

int64_t datapath_cores(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop,
    int64_t cores
) {
    for (auto count = cores; count > 1; --count) {
        if (datapath_obstacle(sdfg, analysis_manager, loop, count).empty()) {
            return count;
        }
    }
    return 1;
}

std::string datapath_obstacle(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop,
    int64_t cores,
    const std::set<std::string>& staged
) {
    if (auto access = legality::data_selected_access(sdfg, loop); !access.empty()) {
        return "it accesses " + access +
               ", an element that data selects, which only the RISC-V reads, and only when "
               "the selected block is neither written in the loop nor selected by values it computes";
    }
    auto batched = analysis::batched_nest(loop);
    if (!batched.batch.empty()) {
        for (auto* map : batched.batch) {
            if (!SymEngine::is_a<SymEngine::Integer>(*map->num_iterations()) ||
                !sdfg::symbolic::eq(map->stride(), sdfg::symbolic::one())) {
                return "its loop over " + map->indvar()->get_name() + " does not take a fixed number of unit steps";
            }
        }
        auto nest = analysis::datapath_nest(sdfg, analysis_manager, *batched.nest);
        auto map = dynamic_cast<structured_control_flow::Map*>(batched.nest);
        auto reduce = map && !nest.rows ? analysis::nested_reduction(*map) : nullptr;
        if (!reduce && (!nest.rows || analysis::staged_matrices(sdfg, nest).empty())) {
            return "its innermost loops are not the rows and lanes of a matrix";
        }
        auto split = analysis::batch_split(batched, cores);
        if (reduce) {
            // Each core folds whole matrices, each in L1 at once.
            if (cores > 1 && !split) {
                return "its matrices do not split over " + std::to_string(cores) + " cores";
            }
            auto elements = sdfg::symbolic::mul(map->num_iterations(), reduce->num_iterations());
            if (!SymEngine::is_a<SymEngine::Integer>(*elements) ||
                SymEngine::down_cast<const SymEngine::Integer&>(*elements).as_int() * 4 >
                    arch(analysis_manager.options()).l1_bytes()) {
                return "each matrix it folds per column does not fit L1";
            }
        }
        return datapath_obstacle(sdfg, analysis_manager, *batched.nest, split || reduce ? 1 : cores, staged);
    }
    auto reduce = dynamic_cast<structured_control_flow::Reduce*>(&loop);
    auto map = dynamic_cast<structured_control_flow::Map*>(&loop);
    if (!map && !reduce) {
        return "it is neither a map nor a reduction";
    }
    legality::LaneSpace space;
    structured_control_flow::Sequence* body = nullptr;
    bool rows = false;
    auto nested = map ? analysis::nested_reduction(*map) : nullptr;
    if (nested) {
        legality::ReductionNest nest;
        if (auto obstacle = legality::reduction_nest_obstacle(sdfg, analysis_manager, *map, nest, space, staged);
            !obstacle.empty()) {
            return obstacle;
        }
        reduce = nested;
        body = &reduce->root();
        rows = nest == legality::ReductionNest::Row;
    } else {
        auto& loops = analysis_manager.get<sdfg::analysis::LoopAnalysis>();
        size_t depth = 1;
        structured_control_flow::StructuredLoop* lanes = &loop;
        if (!loops.children(&loop).empty()) {
            auto inner = analysis::row_body(loop);
            if (reduce || !inner || !loops.children(inner).empty()) {
                return "it contains loops";
            }
            depth = 2;
            lanes = inner;
        }
        if (auto obstacle = legality::lane_obstacle(sdfg, analysis_manager, loop, depth, space, staged);
            !obstacle.empty()) {
            return obstacle;
        }
        body = &lanes->root();
        rows = depth == 2;
    }
    // A flat datapath may end in a partial PWORD, which runs whole (see AxeleraTransform): the movement units read
    // the padding of the buffers, which hold whole PWORDs, a reduction masks it, and a map's output must end there.
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    bool partial = space.lanes % lanes != 0;
    bool flat = !rows && !nested;
    // Rows of whole PWORDs past the lanes, realigned tiles' or L1 buffers', stream whole: copies take the elements. So
    // do a column reduction's rows.
    bool padded = (rows || nested) && space.whole_rows;
    if (partial && !flat && !padded) {
        return "its " + std::string(rows ? "rows of " : "") + std::to_string(space.lanes) +
               " iterations are not whole PWORDs of " + std::to_string(PWORD_LANES) + " lanes";
    }
    if (partial && cores != 1) {
        return "its partial PWORD of " + std::to_string(space.lanes % lanes) + " lanes runs on one core";
    }
    if (partial && !padded) {
        // The ODR stores the last PWORD whole, so its padding must lie past the end of every output's buffer.
        for (auto& [container, first] : space.writes) {
            auto elements = analysis::container_elements(sdfg, analysis_manager, container);
            if (!first || !elements || *first + space.lanes != *elements) {
                return "it stores a partial PWORD to " + container + " other than at the end of its elements";
            }
        }
    }
    auto pwords = (space.lanes + lanes - 1) / lanes;
    auto min_core_pwords = analysis_manager.options().get(MIN_CORE_PWORDS, DEFAULT_MIN_CORE_PWORDS);
    if (rows) {
        if (cores < 1 || space.rows % cores != 0) {
            return "its " + std::to_string(space.rows) + " rows do not split over " + std::to_string(cores) + " cores";
        }
        // The cores' chunks are tiles of the row loop, which hold two rows at least.
        if (cores > 1 && space.rows / cores < 2) {
            return "its " + std::to_string(space.rows) + " rows split over " + std::to_string(cores) +
                   " cores leave a core a single row";
        }
    } else if (cores < 1 || pwords % cores != 0 || (cores > 1 && pwords / cores < min_core_pwords)) {
        return "its " + std::to_string(pwords) + " PWORDs do not split into chunks of at least " +
               std::to_string(min_core_pwords) + " over " + std::to_string(cores) + " cores";
    }

    try {
        std::string accumulator;
        std::optional<codegen::DpuOp> combine;
        if (reduce) {
            auto kernel = codegen::match_reduction(sdfg, analysis_manager, *reduce);
            accumulator = kernel.accumulator;
            combine = kernel.combine;
        }
        auto plan = codegen::plan_datapath(sdfg, *body, arch(analysis_manager.options()), accumulator);
        if (plan.combine != combine) {
            return "its accumulator update does not match the reduction operation";
        }
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

} // namespace docc::target::axelera::legality
