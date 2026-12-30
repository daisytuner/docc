#ifndef DOCC_QANT_TENSOR_MATMUL_H
#define DOCC_QANT_TENSOR_MATMUL_H

#include "docc/qant/dataflow/library_nodes/math/tensor/matmul_node.h"
#include "docc/qant/passes/reduce_quantization_pass.h"
#include "docc/qant/tensor/qant_tensor_dispatcher.h"
#include "sdfg/codegen/dispatchers/block_dispatcher.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"

namespace docc {
namespace qant {
namespace tensor {

class MatMulNodeDispatcher_QANT : public QantTensorLibNodeDispatcher {
public:
    MatMulNodeDispatcher_QANT(
        sdfg::codegen::LanguageExtension& language_extension,
        const sdfg::Function& function,
        sdfg::analysis::AnalysisManager& analysis_manager,
        const sdfg::data_flow::DataFlowGraph& data_flow_graph,
        const sdfg::math::tensor::QantMatMulNode& node
    );

    void dispatch_code(
        sdfg::codegen::PrettyPrinter& stream,
        sdfg::codegen::PrettyPrinter& globals_stream,
        sdfg::codegen::CodeSnippetFactory& library_snippet_factory
    ) override;

private:
    const sdfg::math::tensor::QantMatMulNode& matmul_node_;
};

} // namespace tensor
} // namespace qant
} // namespace docc

#endif // DOCC_QANT_TENSOR_MATMUL_H
