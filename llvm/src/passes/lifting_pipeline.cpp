#include "docc/passes/lifting_pipeline.h"

#include <llvm/Analysis/GlobalsModRef.h>
#include <llvm/Analysis/InlineAdvisor.h>
#include <llvm/Analysis/ProfileSummaryInfo.h>
#include <llvm/Transforms/IPO/FunctionAttrs.h>
#include <llvm/Transforms/IPO/Inliner.h>
#include <llvm/Transforms/IPO/ModuleInliner.h>
#include <llvm/Transforms/InstCombine/InstCombine.h>
#include <llvm/Transforms/Scalar/EarlyCSE.h>
#include <llvm/Transforms/Scalar/IndVarSimplify.h>
#include <llvm/Transforms/Scalar/LoopPassManager.h>
#include <llvm/Transforms/Scalar/LoopSimplifyCFG.h>
#include <llvm/Transforms/Scalar/Reassociate.h>
#include <llvm/Transforms/Scalar/SimpleLoopUnswitch.h>
#include <llvm/Transforms/Scalar/SimplifyCFG.h>
#include <llvm/Transforms/Scalar/TailRecursionElimination.h>
#include <llvm/Transforms/Utils/LoopSimplify.h>
#include <llvm/Transforms/Utils/LowerInvoke.h>
#include <llvm/Transforms/Utils/LowerSwitch.h>
#include <llvm/Transforms/Utils/Mem2Reg.h>

#include "docc/docc.h"
#include "docc/passes/docc_pass.h"
#include "docc/passes/function_to_sdfg_pass.h"
#include "docc/passes/scheduling/contraction_precision_pass.h"
#include "docc/passes/scheduling/einsum_pass.h"

namespace docc::passes {

void add_lifting_passes(llvm::ModulePassManager& MPM, analysis::AnalysisManager& AM, bool einsum, bool lower_invoke) {
    // Simplification
    {
        llvm::FunctionPassManager FPM;
        FPM.addPass(llvm::PromotePass());
        FPM.addPass(llvm::EarlyCSEPass(true));
        FPM.addPass(llvm::InstCombinePass());
        FPM.addPass(llvm::SimplifyCFGPass());
        FPM.addPass(llvm::TailCallElimPass());
        FPM.addPass(llvm::SimplifyCFGPass());
        FPM.addPass(llvm::ReassociatePass());
        MPM.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(FPM)));
    }

    // Inlining
    {
        llvm::ModuleInlinerWrapperPass MIWP(llvm::getInlineParams());
        MIWP.addModulePass(llvm::RequireAnalysisPass<llvm::GlobalsAA, llvm::Module>());
        auto aa = llvm::InvalidateAnalysisPass<llvm::AAManager>();
        MIWP.addModulePass(llvm::createModuleToFunctionPassAdaptor(std::move(aa)));
        MIWP.addModulePass(llvm::RequireAnalysisPass<llvm::ProfileSummaryAnalysis, llvm::Module>());
        llvm::CGSCCPassManager& MainCGPipeline = MIWP.getPM();
        MainCGPipeline.addPass(llvm::PostOrderFunctionAttrsPass());

        MPM.addPass(std::move(MIWP));
    }

    // Simplification
    {
        llvm::FunctionPassManager FPM;
        FPM.addPass(llvm::PromotePass());
        FPM.addPass(llvm::EarlyCSEPass(true));
        FPM.addPass(llvm::InstCombinePass());
        FPM.addPass(llvm::SimplifyCFGPass());
        FPM.addPass(llvm::TailCallElimPass());
        FPM.addPass(llvm::SimplifyCFGPass());
        FPM.addPass(llvm::ReassociatePass());
        MPM.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(FPM)));
    }

    // Loop rotation
    {
        llvm::LoopPassManager LPM;
        LPM.addPass(llvm::LoopSimplifyCFGPass());
        LPM.addPass(llvm::SimpleLoopUnswitchPass(true));

        llvm::FunctionPassManager FPM;
        FPM.addPass(llvm::createFunctionToLoopPassAdaptor<llvm::LoopPassManager>(std::move(LPM), false, false));
        MPM.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(FPM)));
    }

    // Loop simplification
    {
        llvm::FunctionPassManager FPM;

        llvm::LoopPassManager LPM;
        LPM.addPass(llvm::IndVarSimplifyPass());
        FPM.addPass(llvm::createFunctionToLoopPassAdaptor<llvm::LoopPassManager>(std::move(LPM), false, true));
        MPM.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(FPM)));
    }

    // Simplification
    {
        llvm::FunctionPassManager FPM;
        FPM.addPass(llvm::PromotePass());
        FPM.addPass(llvm::EarlyCSEPass(true));
        FPM.addPass(llvm::InstCombinePass());
        FPM.addPass(llvm::SimplifyCFGPass());
        FPM.addPass(llvm::TailCallElimPass());
        FPM.addPass(llvm::SimplifyCFGPass());
        FPM.addPass(llvm::ReassociatePass());
        MPM.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(FPM)));
    }

    // CFG Simplifications
    {
        llvm::FunctionPassManager FPM;
        if (lower_invoke) {
            FPM.addPass(llvm::LowerInvokePass());
            FPM.addPass(llvm::SimplifyCFGPass());
        }
        FPM.addPass(llvm::LowerSwitchPass());
        FPM.addPass(llvm::LoopSimplifyPass());
        MPM.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(FPM)));
    }

    // Lift SDFGs from functions
    MPM.addPass(createDOCCPass(FunctionToSDFGPass(docc::docc_context(), docc::plugin_registry), AM));

    if (einsum) {
        MPM.addPass(createDOCCPass(EinsumPass(), AM));
    }
    // Lower contractions to required precision and emulate if necessary
    MPM.addPass(createDOCCPass(ContractionPrecisionPass(), AM));
}

} // namespace docc::passes
