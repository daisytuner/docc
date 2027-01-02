#include "docc/target/axelera/analysis/staging_copy.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/loops/transformations/loop_tiling.h>
#include <sdfg/reordering/transformations/loop_interchange.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/tiles/transformations/local_storage.h>
#include <sdfg/tiles/transformations/software_pipelining.h>
#include <sdfg/types/array.h>
#include <sdfg/types/pointer.h>
#include <sdfg/visitor/for_each.h>
#include <set>
#include <vector>

namespace docc::target::axelera::analysis {

using namespace sdfg;

std::optional<StagingCopy> staging_copy(structured_control_flow::ControlFlowNode& node) {
    auto block = dynamic_cast<structured_control_flow::Block*>(&node);
    if (!block || block->dataflow().library_nodes().size() != 1) {
        return std::nullopt;
    }
    auto copy = dynamic_cast<const sdfg::tiles::TileCopyNode*>(*block->dataflow().library_nodes().begin());
    if (!copy) {
        return std::nullopt;
    }
    bool in = copy->direction() == sdfg::tiles::CopyDirection::In;
    StagingCopy result{copy};
    for (auto& memlet : block->dataflow().in_edges(*copy)) {
        auto& data = static_cast<const data_flow::AccessNode&>(memlet.src()).data();
        ((memlet.dst_conn() == "_src") == in ? result.global : result.local) = data;
    }
    return result;
}

} // namespace docc::target::axelera::analysis
