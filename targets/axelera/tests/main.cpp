#include <gtest/gtest.h>

#include <sdfg/codegen/dispatchers/node_dispatcher_registry.h>
#include <sdfg/plugins/plugins.h>
#include <sdfg/serializer/json_serializer.h>
#include <sdfg/tiles/plugin.h>

#include "docc/target/axelera/target.h"

using namespace sdfg;

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    auto context = plugins::Context::global_context();
    sdfg::codegen::register_default_dispatchers();
    serializer::register_default_serializers();
    sdfg::tiles::register_tiles_plugin(context);
    docc::target::axelera::register_plugin(context);
    return RUN_ALL_TESTS();
}
