#include "docc/target/et/et_lib_node_mapper.h"

#include <docc/target/et/target.h>
#include <sdfg/data_flow/library_nodes/math/blas/gemm_node.h>

namespace docc::target::et {

using namespace sdfg;

bool EtLibNodeMapper::try_map(
    builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager, data_flow::LibraryNode& node
) const {
    if (node.code() == math::blas::LibraryNodeType_GEMM.value()) {
        auto* gemm_node = dynamic_cast<math::blas::GEMMNode*>(&node);

        auto data_type = gemm_node->scalar_primitive();
        // The device kernel overwrites C: it computes C = alpha A B.
        auto* beta = node.get_parent().in_edge_for_connector(node, "__beta");
        if (data_type == types::PrimitiveType::Float && gemm_node->trans_a() == math::blas::No &&
            gemm_node->trans_b() == math::blas::No && gemm_node->layout() == math::blas::RowMajor && beta &&
            beta->is_src_constant(0.0)) {
            gemm_node->implementation_type() = ImplementationType_ETSOC_WithTransfers;
            return true;
        }
    }

    return false;
}

} // namespace docc::target::et
