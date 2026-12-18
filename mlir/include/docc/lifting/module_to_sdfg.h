#pragma once

#include <memory>
#include <vector>

#include <llvm/ADT/StringRef.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"

#include "sdfg/structured_sdfg.h"

namespace docc {
namespace lifting {

class ModuleToSDFG {
private:
    ::mlir::MLIRContext mlir_context_;
    ::mlir::OwningOpRef<::mlir::ModuleOp> module_op_;

public:
    ModuleToSDFG(llvm::StringRef module_str);
    ModuleToSDFG(const ::mlir::ModuleOp& module_op);

    std::vector<std::unique_ptr<sdfg::StructuredSDFG>> run();

    static std::string module_op_to_str(const ::mlir::ModuleOp& module_op);
};

} // namespace lifting
} // namespace docc
