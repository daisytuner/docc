#include "docc/passes/scheduling/einsum_pass.h"

#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>

#include "docc/analysis/analysis.h"
#include "docc/analysis/sdfg_registry.h"
#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/einsum/einsum.h"
#include "sdfg/parallelization/parallelization.h"
#include "sdfg/passes/pipeline.h"

namespace docc {
namespace passes {

llvm::PreservedAnalyses EinsumPass::
    run(llvm::Module& Module, llvm::ModuleAnalysisManager& MAM, analysis::AnalysisManager& AM) {
    auto& registry = AM.get<analysis::SDFGRegistry>();
    if (!registry.has_module(Module)) {
        return llvm::PreservedAnalyses::all();
    }

    registry.for_each_sdfg_modifiable(Module, [&](sdfg::StructuredSDFG& sdfg) {
        sdfg::builder::StructuredSDFGBuilder builder(sdfg);
        sdfg::analysis::AnalysisManager analysis_manager(builder.subject());
        if (report_) {
            report_->in_scope(&sdfg);
        }

        sdfg::einsum::lift_contractions(builder, analysis_manager);

        // Einsums that are no BLAS nodes become loops again
        sdfg::passes::Pipeline lower("EinsumLower");
        lower.register_pass<sdfg::einsum::EinsumLowerPass>();
        lower.run(builder, analysis_manager);

        sdfg::passes::Pipeline data_parallelism = sdfg::parallelization::data_parallelism();
        data_parallelism.run(builder, analysis_manager);
    });

    if (report_) {
        report_->no_scope();
    }

    return llvm::PreservedAnalyses::all();
}

} // namespace passes
} // namespace docc
