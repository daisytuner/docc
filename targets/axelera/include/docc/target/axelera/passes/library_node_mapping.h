#pragma once

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/data_flow/library_node.h>
#include <sdfg/passes/pass.h>
#include <sdfg/plugins/target_mapping.h>

namespace docc::target::axelera::passes {

using namespace sdfg;

/**
 * Marks the library nodes the Axelera target runs itself rather than as the generic expansion's loops with
 * ImplementationType_Axelera (see docc's TargetMappingPass):
 * - Int8 MatMuls, which docc's contraction precision computes float matmuls with, for the MVM (see
 *   einsum::MvmEinsumTransform);
 * - TensorCopy nodes at the top level or in a sequential loop's body that transpose (see analysis::transpose_of) whole
 *   PWORDs of int8 or float matrices, for the device's transposer;
 * - ArgMax and ArgSort nodes outside maps, for the AI cores' RISC-V, which runs each as a step (see the code
 *   generator's arg steps). Inside a map it rejects them: the vector unit cannot compare and select.
 */
class LibraryNodeMappingPass : public sdfg::passes::Pass {
public:
    std::string name() override {
        return "AxeleraLibraryNodeMapping";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) override;
};

} // namespace docc::target::axelera::passes
