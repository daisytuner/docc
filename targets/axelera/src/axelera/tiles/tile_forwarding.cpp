#include "docc/target/axelera/tiles/tile_forwarding.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <sdfg/analysis/assumptions_analysis.h>
#include <sdfg/code_motion/movable.h>
#include <sdfg/code_motion/transformations/move_child.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/exceptions.h>
#include <sdfg/memory/accesses.h>
#include <sdfg/passes/dataflow/dead_data_elimination.h>
#include <sdfg/passes/structured_control_flow/dead_cfg_elimination.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/tiles/transformations/tile_forwarding.h>
#include <sdfg/tiles/transformations/tile_fusion.h>
#include <sdfg/types/array.h>
#include <sdfg/types/utils.h>
#include <sdfg/visitor/for_each.h>
#include <unordered_map>
#include <vector>
#include "docc/target/axelera/analysis/programs.h"
#include "docc/target/axelera/analysis/staging_copy.h"

namespace docc::target::axelera::tiles {

using namespace sdfg;

/// Lets copies into L1 in @p body take the tile the latest earlier copy of the same container left in L1 (see
/// TileForwarding).
void forward_tiles(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Sequence& body
) {
    for (size_t j = 0; j < body.size(); ++j) {
        auto in = analysis::staging_copy(body.at(j));
        if (!in || in->node->direction() != sdfg::tiles::CopyDirection::In) {
            continue;
        }
        for (size_t i = j; i-- > 0;) {
            auto earlier = analysis::staging_copy(body.at(i));
            if (!earlier || earlier->global != in->global) {
                continue;
            }
            sdfg::transformations::TileForwarding forwarding(
                static_cast<structured_control_flow::Block&>(body.at(i)),
                static_cast<structured_control_flow::Block&>(body.at(j))
            );
            if (forwarding.can_be_applied(builder, analysis_manager)) {
                forwarding.apply(builder, analysis_manager);
                --j;
            }
            break;
        }
    }
}

} // namespace docc::target::axelera::tiles
