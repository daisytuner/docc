#include "docc/target/axelera/passes/row_fusion.h"

#include <algorithm>
#include <functional>
#include <map>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/types/array.h>
#include <sdfg/types/pointer.h>
#include <sdfg/types/scalar.h>
#include <sdfg/visitor/for_each.h>
#include <set>
#include <stdexcept>
#include "docc/target/axelera/analysis/stencils.h"
#include "docc/target/axelera/plugin.h"
#include "docc/target/axelera/transformations/utils.h"

namespace docc::target::axelera::passes {

using namespace sdfg;

bool RowFusionPass::run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    auto& root = builder.subject().root();
    bool fused = false;
    for (size_t r = 0; r < root.size(); ++r) {
        if (is_level(root.at(r), Level::Core) &&
            !analysis::is_stencil(static_cast<structured_control_flow::StructuredLoop&>(root.at(r)))) {
            fused |= transformations::
                fuse_rows(builder, analysis_manager, static_cast<structured_control_flow::StructuredLoop&>(root.at(r)));
        }
    }
    return fused;
}

} // namespace docc::target::axelera::passes
