#include "docc/passes/scheduling/contraction_precision_pass.h"

#include <stdexcept>
#include <utility>

#include "docc/analysis/sdfg_registry.h"
#include "docc/cmd_args.h"
#include "docc/docc.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_node.h"
#include "sdfg/fp_math/passes/contraction_precision.h"
#include "sdfg/passes/dataflow/tensor_to_pointer_conversion.h"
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
    docc::target::TargetOptions options{
        .target = DOCC_TUNE.getValue(),
        .category = DOCC_TRANSFERTUNE_CATEGORY.getValue(),
        .remote_tuning = DOCC_TRANSFERTUNE.getValue(),
        .contraction_precision =
            sdfg::fp_math::resolve_contraction_precision(target, DOCC_CONTRACTION_PRECISION.getValue())
    };

    registry.for_each_sdfg_modifiable(module, [&](sdfg::StructuredSDFG& sdfg) {
        sdfg::builder::StructuredSDFGBuilder builder(sdfg);
        sdfg::analysis::AnalysisManager analysis_manager(sdfg);
        // Nothing converts the arguments of a C function, so its float types stay as the caller stores them.
        sdfg::fp_math::lower_precision(builder, analysis_manager, options, target, /*widen_floats=*/false);

        if (target) {
            if (auto mapping = target->safe_apply_expand_time_mapping_fn_get()) {
                mapping(builder, analysis_manager, options);
            }
        }

        // The LLVM frontend otherwise has no tensor-node expansion before code generation: tensor nodes the target did
        // not take, as the Int8 MatMuls of precision lowering or what einsum lifting made, become loops again.
        for (;;) {
            sdfg::structured_control_flow::Block* block = nullptr;
            sdfg::math::tensor::TensorNode* node = nullptr;
            sdfg::visitor::for_each_block(
                sdfg.root(),
                [&](sdfg::structured_control_flow::Block& candidate) {
                    if (node) {
                        return;
                    }
                    for (auto* library_node : candidate.dataflow().library_nodes()) {
                        auto* found = dynamic_cast<sdfg::math::tensor::TensorNode*>(library_node);
                        if (found &&
                            std::as_const(*found).implementation_type() == sdfg::data_flow::ImplementationType_NONE) {
                            block = &candidate;
                            node = found;
                            break;
                        }
                    }
                },
                true
            );
            if (!node) {
                break;
            }
            if (!sdfg::passes::expansion::expand_single_math_node(builder, analysis_manager, *block, *node).expanded) {
                throw std::runtime_error("Cannot expand " + node->toStr() + " for code generation");
            }
            analysis_manager.invalidate_all();
        }
        // As in the other frontends: code generation indexes pointers, not the tensors expansions address.
        sdfg::passes::TensorToPointerConversionPass tensor_to_pointer;
        tensor_to_pointer.run(builder, analysis_manager);
    });
    return llvm::PreservedAnalyses::all();
}

} // namespace docc::passes
