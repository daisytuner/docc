#include "mlir/Target/SDFG/BuiltinToSDFGTranslator.h"

#include <llvm/ADT/TypeSwitch.h>
#include <llvm/Support/LogicalResult.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/Target/SDFG/SDFGTranslator.h"
#include "mlir/Target/SDFG/helper.h"

namespace mlir {
namespace sdfg {

LogicalResult translateBuiltinModuleOp(SDFGTranslator& translator, ModuleOp* module_op) {
    for (auto& op : module_op->getRegion().getOps()) {
        LogicalResult status = translateOp(translator, &op);
        if (failed(status)) {
            return failure();
        }
    }
    return success();
}

LogicalResult translateUnrealizedConversionCastOp(SDFGTranslator& translator, UnrealizedConversionCastOp* cast_op) {
    if (cast_op->getInputs().size() != 1 || cast_op->getResults().size() != 1) {
        return cast_op->emitOpError("Only translation of exactly one input to exactly one output supported");
    }
    Value input = cast_op->getInputs()[0];
    Value result = cast_op->getResults()[0];
    auto deb_info = translator.get_debug_info(cast_op->getOperationName(), cast_op->getLoc());

    // Types must be primitive for now
    if (!is_sdfg_primitive(input.getType()) || !is_sdfg_primitive(result.getType())) {
        return cast_op->emitOpError("Only SDFG primitive types are supported");
    }

    auto& builder = translator.builder();
    auto& block = builder.add_block(translator.insertion_point(), deb_info);
    auto& in_access = builder.add_access(block, translator.get_or_create_container(input), deb_info);
    auto& result_access = builder.add_access(block, translator.get_or_create_container(result), deb_info);
    auto& tasklet = builder.add_tasklet(block, ::sdfg::data_flow::TaskletCode::assign, "_out", {"_in"}, deb_info);
    builder.add_computational_memlet(block, in_access, tasklet, "_in", {}, deb_info);
    builder.add_computational_memlet(block, tasklet, "_out", result_access, {}, deb_info);

    return success();
}

LogicalResult translateBuiltinOp(SDFGTranslator& translator, Operation* op) {
    return llvm::TypeSwitch<Operation*, LogicalResult>(op)
        .Case<ModuleOp>([&](ModuleOp module_op) {
            return translateBuiltinModuleOp(translator, &module_op);
        })
        .Case<UnrealizedConversionCastOp>([&](UnrealizedConversionCastOp cast_op) {
            return translateUnrealizedConversionCastOp(translator, &cast_op);
        })
        .Default([&](Operation* op) {
            return op->emitError("Unknown operation from builtin dialect encountered: ") << op->getName();
        });
}

} // namespace sdfg
} // namespace mlir
