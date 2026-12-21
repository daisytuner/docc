#include "docc/lifting/module_to_sdfg.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <llvm/ADT/StringRef.h>
#include <llvm/Support/raw_ostream.h>

#include "mlir/Dialect/Linalg/CustomPasses.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/SDFG/SDFGTranslator.h"
#include "mlir/Target/SDFG/TranslateToSDFG.h"

#include "sdfg/structured_sdfg.h"

namespace docc {
namespace lifting {

static mlir::DialectRegistry create_dialect_registry() {
    mlir::DialectRegistry registry;
    mlir::sdfg::dialectRegistration(registry);
    return registry;
}

ModuleToSDFG::ModuleToSDFG(llvm::StringRef module_str)
    : mlir_context_(create_dialect_registry()),
      module_op_(mlir::parseSourceString<mlir::ModuleOp>(module_str, &mlir_context_)) {
    if (!this->module_op_) {
        throw std::runtime_error("Failed to parse MLIR module");
    }
}

ModuleToSDFG::ModuleToSDFG(const mlir::ModuleOp& module_op) : ModuleToSDFG(module_op_to_str(module_op)) {
}

std::vector<std::unique_ptr<sdfg::StructuredSDFG>> ModuleToSDFG::run() {
    std::vector<std::unique_ptr<sdfg::StructuredSDFG>> results;

    mlir::PassManager pass_manager(&this->mlir_context_);
    pass_manager.addPass(mlir::createLinalgCustomSpecializeGenericOpsPass());
    pass_manager.addPass(mlir::createLinalgCustomRemoveRedundantOpsPass());
    pass_manager.addPass(mlir::createLinalgCustomFusePaddingPass());
    if (failed(pass_manager.run(*this->module_op_))) {
        throw std::runtime_error("Failed to run linalg custom passes on MLIR module");
    }

    mlir::sdfg::SDFGTranslator translator;
    if (failed(mlir::sdfg::translateOp(translator, *this->module_op_))) {
        throw std::runtime_error("Failed to translate MLIR module to Structured SDFG");
    }
    results.push_back(translator.builder().move());

    return results;
}

std::string ModuleToSDFG::module_op_to_str(const mlir::ModuleOp& module_op) {
    std::string module_str;
    llvm::raw_string_ostream output(module_str);
    module_op->print(output);
    output.flush();
    return module_str;
}

} // namespace lifting
} // namespace docc
