#include "docc/passes/scheduling/contraction_precision_pass.h"

#include <stdexcept>
#include <utility>

#include "docc/analysis/sdfg_registry.h"
#include "docc/cmd_args.h"
#include "docc/docc.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/fp_math/passes/contraction_precision.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/visitor/for_each.h"

namespace docc::passes {

llvm::PreservedAnalyses ContractionPrecisionPass::
    run(llvm::Module& module, llvm::ModuleAnalysisManager&, analysis::AnalysisManager& am) {
    auto& registry = am.get<analysis::SDFGRegistry>();
    if (!registry.has_module(module)) {
        return llvm::PreservedAnalyses::all();
    }

    auto* target = docc_context().get_target_handler(DOCC_TUNE.getValue());
    if (!target && DOCC_TUNE != "none") {
        throw std::invalid_argument("Unknown target '" + DOCC_TUNE.getValue() + "'");
    }
    static const docc::target::TargetPrecision native;
    const auto& target_precision = target ? target->safe_get_precision() : native;
    const auto& spec = DOCC_CONTRACTION_PRECISION.empty() ? target_precision.default_contraction
                                                          : DOCC_CONTRACTION_PRECISION.getValue();

    registry.for_each_sdfg_modifiable(module, [&](sdfg::StructuredSDFG& sdfg) {
        sdfg::builder::StructuredSDFGBuilder builder(sdfg);
        sdfg::analysis::AnalysisManager analysis_manager(sdfg);
        if (!sdfg::fp_math::lower_contractions(builder, analysis_manager, spec, target_precision)) {
            return;
        }

        docc::target::TargetOptions options{
            .target = DOCC_TUNE.getValue(),
            .category = DOCC_TRANSFERTUNE_CATEGORY.getValue(),
            .remote_tuning = DOCC_TRANSFERTUNE.getValue(),
            .contraction_precision = spec
        };
        if (target) {
            if (auto mapping = target->safe_apply_expand_time_mapping_fn_get()) {
                mapping(builder, analysis_manager, options);
            }
        }

        // The LLVM frontend otherwise has no tensor-node expansion before code generation.
        for (;;) {
            sdfg::structured_control_flow::Block* block = nullptr;
            sdfg::math::tensor::MatMulNode* matmul = nullptr;
            sdfg::visitor::for_each_block(sdfg.root(), [&](sdfg::structured_control_flow::Block& candidate) {
                if (matmul) {
                    return;
                }
                for (auto* node : candidate.dataflow().library_nodes()) {
                    auto* found = dynamic_cast<sdfg::math::tensor::MatMulNode*>(node);
                    if (found && found->input_type() == sdfg::types::PrimitiveType::Int8 &&
                        std::as_const(*found).implementation_type() == sdfg::data_flow::ImplementationType_NONE) {
                        block = &candidate;
                        matmul = found;
                        break;
                    }
                }
            });
            if (!matmul) {
                break;
            }
            if (!sdfg::passes::expansion::expand_single_math_node(builder, *block, *matmul).expanded) {
                throw std::runtime_error("Cannot expand an Int8 matmul produced by contraction precision lowering");
            }
            analysis_manager.invalidate_all();
        }
    });
    return llvm::PreservedAnalyses::all();
}

} // namespace docc::passes
