#pragma once

#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/plugins/target_mapping.h>

namespace docc::target::tenstorrent::ttnn {

/**
 * Marks the library nodes TT-NN has an op for with ImplementationType_TTNN, before the generic expansion:
 * elementwise ops, reductions and softmax and MatMul on Float or BFloat tensors. BLAS nodes stay with the Metalium
 * kernels of the target (TTLibNodeMapper).
 *
 * The nodes' tensors must be dense and row-major from their first element (MatMul operands may also be transposed),
 * since the dispatchers copy them to the device as they are.
 */
class TTNNMapper : public sdfg::plugins::TargetMapper {
public:
    bool try_map(
        sdfg::builder::StructuredSDFGBuilder& builder,
        sdfg::analysis::AnalysisManager& analysis_manager,
        sdfg::data_flow::LibraryNode& node
    ) const override;
};

} // namespace docc::target::tenstorrent::ttnn
