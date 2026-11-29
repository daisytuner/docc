#pragma once

#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>

#include "docc/analysis/analysis.h"

namespace docc::passes {

class ContractionPrecisionPass : public llvm::PassInfoMixin<ContractionPrecisionPass> {
public:
    static bool available(analysis::AnalysisManager&) {
        return true;
    }

    llvm::PreservedAnalyses run(llvm::Module& module, llvm::ModuleAnalysisManager& mam, analysis::AnalysisManager& am);
};

} // namespace docc::passes
