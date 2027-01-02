#include "docc/target/axelera/passes/float_contraction_check.h"

#include <filesystem>
#include <fstream>
#include <sdfg/data_flow/library_nodes/math/blas/blas_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>
#include <sdfg/plugins/targets.h>
#include <sdfg/types/utils.h>
#include <sdfg/visitor/for_each.h>
#include <stdexcept>

namespace docc::target::axelera::passes {

using namespace sdfg;

bool FloatContractionCheckPass::
    run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    sdfg::visitor::for_each_block(builder.subject().root(), [&](sdfg::structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            auto* matmul = dynamic_cast<sdfg::math::tensor::MatMulNode*>(node);
            auto* blas = dynamic_cast<sdfg::math::blas::BLASNode*>(node);
            auto type = matmul ? matmul->input_type()
                        : blas ? blas->scalar_primitive()
                               : sdfg::types::PrimitiveType::Int8;
            if (sdfg::types::is_floating_point(type)) {
                throw std::runtime_error(
                    "The Axelera MVM multiplies int8 only: " + node->toStr() +
                    " needs a contraction precision, ozaki1 "
                    "(the default) or int8, not " +
                    contraction_precision_
                );
            }
        }
    });
    return false;
}

} // namespace docc::target::axelera::passes
