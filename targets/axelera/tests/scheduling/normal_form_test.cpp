#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <functional>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/codegen/dispatchers/node_dispatcher_registry.h>
#include <sdfg/data_flow/library_nodes/math/cmath/cmath_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/reordering/passes/loop_fusion/loop_fusion_pass.h>
#include <sdfg/scheduling/loops/loop_scheduling_pass.h>
#include <sdfg/serializer/json_serializer.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/tiles/plugin.h>

#include "docc/target/axelera/scheduling/normal_form.h"
#include "testing.h"

using namespace sdfg;
using namespace docc::target::axelera::test;
namespace axelera = docc::target::axelera;

TEST(AxeleraNormalFormTest, SplitsLoopsWhereBranchesOnTheirPositionChange) {
    auto sdfg = rotate_half();
    builder::StructuredSDFGBuilder builder(*sdfg);
    sdfg::analysis::AnalysisManager analysis_manager(*sdfg);
    EXPECT_TRUE(axelera::scheduling::NormalFormPass().run_pass(builder, analysis_manager));
    // The loop over a head's elements becomes one loop per half, each from 0, without branches; distribution may give
    // each half a nest of its own.
    std::vector<structured_control_flow::Map*> halves;
    std::function<void(structured_control_flow::ControlFlowNode&)> collect = [&](auto& node) {
        if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
            for (size_t i = 0; i < sequence->size(); ++i) {
                collect(sequence->at(i));
            }
        } else if (auto* map = dynamic_cast<structured_control_flow::Map*>(&node)) {
            if (map->root().size() == 1 && dynamic_cast<structured_control_flow::Block*>(&map->root().at(0))) {
                halves.push_back(map);
            } else {
                collect(map->root());
            }
        } else {
            EXPECT_EQ(dynamic_cast<structured_control_flow::IfElse*>(&node), nullptr);
        }
    };
    collect(builder.subject().root());
    ASSERT_EQ(halves.size(), 2);
    for (auto* half : halves) {
        EXPECT_TRUE(sdfg::symbolic::eq(half->init(), sdfg::symbolic::zero()));
        EXPECT_TRUE(sdfg::symbolic::eq(half->canonical_bound(), sdfg::symbolic::integer(32)));
    }
}
