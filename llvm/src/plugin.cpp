
#include "sdfg/targets/memory/plugin.h"

#include <dlfcn.h>
#include <docc/target/tenstorrent/plugin.h>
#include <llvm/Analysis/GlobalsModRef.h>
#include <llvm/Analysis/ProfileSummaryInfo.h>
#include <llvm/Analysis/RegionInfo.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Passes/PassPlugin.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Transforms/IPO.h>
#include <llvm/Transforms/IPO/DeadArgumentElimination.h>
#include <llvm/Transforms/IPO/FunctionAttrs.h>
#include <llvm/Transforms/InstCombine/InstCombine.h>
#include <llvm/Transforms/Scalar.h>
#include <llvm/Transforms/Scalar/EarlyCSE.h>
#include <llvm/Transforms/Scalar/IndVarSimplify.h>
#include <llvm/Transforms/Scalar/LICM.h>
#include <llvm/Transforms/Scalar/LoopRotation.h>
#include <llvm/Transforms/Scalar/LoopSimplifyCFG.h>
#include <llvm/Transforms/Scalar/Reassociate.h>
#include <llvm/Transforms/Scalar/SimpleLoopUnswitch.h>
#include <llvm/Transforms/Scalar/SimplifyCFG.h>
#include <llvm/Transforms/Scalar/TailRecursionElimination.h>
#include <llvm/Transforms/Utils.h>
#include <llvm/Transforms/Utils/FixIrreducible.h>
#include <llvm/Transforms/Utils/LoopSimplify.h>
#include <llvm/Transforms/Utils/LowerInvoke.h>
#include <llvm/Transforms/Utils/LowerSwitch.h>
#include <llvm/Transforms/Utils/Mem2Reg.h>
#include <sdfg/codegen/dispatchers/node_dispatcher_registry.h>
#include <sdfg/optimization_report/optimization_report.h>
#include <sdfg/plugins/plugins.h>
#include <sdfg/targets/cuda/plugin.h>

#include <cstdlib>
#include <memory>
#include <mutex>

#include "docc/cmd_args.h"
#include "docc/docc.h"
#include "docc/passes/code_generation/code_generation_pass.h"
#include "docc/passes/docc_pass.h"
#include "docc/passes/dumps/dump_attributes_pass.h"
#include "docc/passes/dumps/dump_sdfg_pass.h"
#include "docc/passes/dumps/global_cfg_dump_pass.h"
#include "docc/passes/dumps/opt_report_pass.h"
#include "docc/passes/dumps/pass_report_collector.h"
#include "docc/passes/function_to_sdfg_pass.h"
#include "docc/passes/lifting_pipeline.h"
#include "docc/passes/scheduling/contraction_precision_pass.h"
#include "docc/passes/scheduling/einsum_pass.h"
#include "docc/passes/scheduling/scheduling_pass.h"
#include "docc/passes/sdfg_simplify_pass.h"
#include "docc/plugin_registry.h"

llvm::cl::opt<bool> DOCC_LowerInvoke(
    "docc-lower-invoke", llvm::cl::desc("Lowers invoke instructions before DOCC processing"), llvm::cl::init(false)
);

llvm::cl::opt<bool> DOCC_Einsum("docc-einsum", llvm::cl::desc("Enables lifting Einstein notation."), llvm::cl::init(false));

static docc::analysis::AnalysisManager AM;

#ifdef NDEBUG
inline constexpr bool debug_print = false;
#else
inline constexpr bool debug_print = true;
#endif

#if LLVM_PLUGIN_API_VERSION >= 3
// Receives the <arg> of each --pass-plugin-arg=DOCC,<arg> given to lld (LLVM 24+), see llvm/driver/linker.cpp
static llvm::Error parse_plugin_arguments(llvm::ArrayRef<const char*> args) {
    llvm::SmallVector<const char*, 0> argv = {"DOCC"};
    llvm::append_range(argv, args);
    std::string error;
    llvm::raw_string_ostream error_stream(error);
    if (!llvm::cl::ParseCommandLineOptions(argv.size(), argv.data(), "", &error_stream)) {
        return llvm::createStringError(llvm::StringRef(error).trim());
    }
    return llvm::Error::success();
}
#endif

extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo llvmGetPassPluginInfo() {
    ::llvm::PassPluginLibraryInfo info = {
        .APIVersion = LLVM_PLUGIN_API_VERSION,
        .PluginName = "DOCC",
        .PluginVersion = "v0.0.1",
        .RegisterPassBuilderCallbacks = [](llvm::PassBuilder& PB) {
            docc::register_sdfg_dispatchers();

            // Compile-Time Pass Registration
            PB.registerPipelineStartEPCallback([](llvm::ModulePassManager& MPM, llvm::OptimizationLevel Level) {
                auto* target = docc::docc_context().get_target_handler(docc::DOCC_TUNE.getValue());
                // Lift contractions before choosing their precision.
                bool einsum = DOCC_Einsum.getNumOccurrences() ? DOCC_Einsum.getValue()
                                                              : target && target->safe_get_lift_einsums();
                docc::passes::add_lifting_passes(MPM, AM, einsum, DOCC_LowerInvoke.getValue());

                std::shared_ptr<docc::passes::PassReportCollector> report_consumer =
                    std::make_shared<docc::passes::PassReportCollector>();
                bool generate_opt_report_file = true;

                bool enable_offloading_transfer_opt = !docc::args::DOCC_NO_OFFLOADING_TRANSFER_OPT.getValue();

                if (docc::DOCC_TUNE != "none") {
                    // Also records each SDFG in the target's normal form, before offloading
                    MPM.addPass(
                        docc::passes::createDOCCPass(
                            docc::passes::SchedulingPass(
                                docc::docc_context(), false, false, enable_offloading_transfer_opt, report_consumer.get()
                            ),
                            AM
                        )
                    );
                }

                if (generate_opt_report_file) {
                    MPM.addPass(docc::passes::createDOCCPass(docc::passes::OPTReportPass(report_consumer), AM));
                }

                MPM.addPass(
                    docc::passes::createDOCCPass(
                        docc::passes::DumpSDFGPass("scheduled", docc::args::DOCC_DOT_DUMP_SCHEDULED.getValue()), AM
                    )
                );
                if (enable_offloading_transfer_opt) {
                    MPM.addPass(docc::passes::createDOCCPass(docc::passes::DumpAttributesPass(), AM));
                }
            });

            // Link-Time Pass Registration (Early and Late)
            PB.registerOptimizerLastEPCallback([](llvm::ModulePassManager& MPM,
                                                  llvm::OptimizationLevel Level,
                                                  llvm::ThinOrFullLTOPhase) {
                if (docc::DOCC_DUMP_GLBL_CFG_EN) {
                    std::string* path_opt = docc::DOCC_DUMP_GLBL_CFG.getValue().empty()
                                                ? nullptr
                                                : &docc::DOCC_DUMP_GLBL_CFG.getValue();
                    MPM.addPass(docc::passes::createDOCCPass(docc::passes::GlobalCFGPrinterPass(path_opt), AM));
                }

                // Code Generation Passes
                MPM.addPass(docc::passes::createDOCCPass(docc::passes::CodeGenerationPass(), AM));
            });
        }
    };
#if LLVM_PLUGIN_API_VERSION >= 3
    info.ParseArguments = parse_plugin_arguments;
#endif
    return info;
}
