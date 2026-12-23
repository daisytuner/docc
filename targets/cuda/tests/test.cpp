#include <gtest/gtest.h>

#include "docc/target/cuda/target.h"
#include "sdfg/codegen/dispatchers/node_dispatcher_registry.h"
#include "sdfg/opt/plugin.h"
#include "sdfg/plugins/plugins.h"
#include "sdfg/serializer/json_serializer.h"

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    auto context = sdfg::plugins::Context::global_context();
    sdfg::codegen::register_default_dispatchers();
    sdfg::serializer::register_default_serializers();
    sdfg::register_opt_plugins(context);
    docc::target::cuda::register_plugin(context);
    return RUN_ALL_TESTS();
}
