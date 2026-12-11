#include <gtest/gtest.h>

#include "docc/target/omp/target.h"
#include "sdfg/codegen/dispatchers/node_dispatcher_registry.h"
#include "sdfg/einsum/einsum.h"
#include "sdfg/parallelization/parallelization.h"
#include "sdfg/plugins/plugins.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/tiles/plugin.h"

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    auto context = sdfg::plugins::Context::global_context();
    sdfg::codegen::register_default_dispatchers();
    sdfg::serializer::register_default_serializers();
    sdfg::einsum::register_einsum_plugin();
    sdfg::parallelization::register_parallelization_plugin(context);
    sdfg::tiles::register_tiles_plugin(context);
    docc::target::omp::register_plugin(context);
    return RUN_ALL_TESTS();
}
