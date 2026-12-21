#include <gtest/gtest.h>

#include <llvm/Support/TargetSelect.h>

#include "mlir/Dialect/Linalg/CustomPasses.h"

#include "sdfg/codegen/dispatchers/node_dispatcher_registry.h"
#include "sdfg/serializer/json_serializer.h"

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);

    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();

    mlir::registerLinalgCustomPasses();

    sdfg::codegen::register_default_dispatchers();
    sdfg::serializer::register_default_serializers();

    return RUN_ALL_TESTS();
}
