#include "docc/target/axelera/passes/gemm_batching.h"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <sdfg/analysis/users.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/math/blas/gemm_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/fp_math/contractions/row_major_operand.h>
#include <sdfg/fp_math/transformations/quantize_contraction.h>
#include <sdfg/passes/structured_control_flow/sequence_fusion.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/for.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/types/array.h>
#include <sdfg/types/pointer.h>
#include <sdfg/types/scalar.h>
#include <sdfg/visitor/for_each.h>
#include <set>
#include <utility>

namespace docc::target::axelera::passes {

using namespace sdfg;

bool GemmBatchingPass::run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    using namespace math::blas;
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();
    bool changed = false;
    for (size_t i = 0; i < root.size(); ++i) {
        auto loop = dynamic_cast<structured_control_flow::For*>(&root.at(i));
        if (!loop || !sdfg::symbolic::eq(loop->init(), sdfg::symbolic::zero()) || !loop->is_contiguous() ||
            loop->root().size() != 2) {
            continue;
        }
        auto batch = sdfg::symbolic::constant(loop->num_iterations());
        auto views = dynamic_cast<structured_control_flow::Block*>(&loop->root().at(0));
        // The frontend may wrap the GEMM's block in sequences of their own.
        structured_control_flow::ControlFlowNode* inner = &loop->root().at(1);
        while (auto sequence = dynamic_cast<structured_control_flow::Sequence*>(inner)) {
            inner = sequence->size() == 1 ? &sequence->at(0) : nullptr;
        }
        auto body = dynamic_cast<structured_control_flow::Block*>(inner);
        if (!batch || *batch < 2 || !views || !body) {
            continue;
        }
        // The views the loop takes of each matrix: view -> (array, elements it steps per iteration).
        std::map<std::string, std::pair<std::string, int64_t>> stepped;
        bool views_only = views->dataflow().library_nodes().empty();
        for (auto& edge : views->dataflow().edges()) {
            auto src = dynamic_cast<const data_flow::AccessNode*>(&edge.src());
            auto dst = dynamic_cast<const data_flow::AccessNode*>(&edge.dst());
            std::optional<int64_t> step;
            if (edge.subset().size() == 1) {
                auto offset = sdfg::symbolic::expand(edge.subset()[0]);
                auto factor = sdfg::symbolic::integer_coefficient(offset);
                if (sdfg::symbolic::eq(offset, sdfg::symbolic::mul(sdfg::symbolic::integer(factor), loop->indvar()))) {
                    step = factor;
                }
            }
            if (edge.type() != data_flow::MemletType::Reference || !src || !dst || !step ||
                !sdfg.is_transient(dst->data())) {
                views_only = false;
                break;
            }
            stepped[dst->data()] = {src->data(), *step};
        }
        auto gemms = body->dataflow().library_nodes();
        auto gemm = gemms.size() == 1 ? dynamic_cast<GEMMNode*>(*gemms.begin()) : nullptr;
        if (!views_only || !gemm) {
            continue;
        }
        auto m = sdfg::symbolic::constant(gemm->m());
        auto n = sdfg::symbolic::constant(gemm->n());
        auto k = sdfg::symbolic::constant(gemm->k());
        bool b_transposed = gemm->trans_b() == BLAS_Transpose::Trans;
        if (!m || !n || !k || gemm->precision() != BLAS_Precision::s || gemm->layout() != BLAS_Layout::RowMajor ||
            gemm->trans_a() != BLAS_Transpose::No || sdfg::symbolic::constant(gemm->lda()) != *k ||
            sdfg::symbolic::constant(gemm->ldb()) != (b_transposed ? *k : *n) || sdfg::symbolic::constant(gemm->ldc()) != *n ||
            gemm->constant_input("__alpha") != 1.0 || gemm->constant_input("__beta") != 0.0) {
            continue;
        }
        std::map<std::string, std::string> arrays;
        bool dense = true;
        for (auto& edge : body->dataflow().in_edges(*gemm)) {
            auto& connector = edge.dst_conn();
            if (connector != "__A" && connector != "__B" && connector != "__C") {
                continue;
            }
            auto access = dynamic_cast<const data_flow::AccessNode*>(&edge.src());
            auto view = access ? stepped.find(access->data()) : stepped.end();
            auto elements = connector == "__A" ? *m * *k : connector == "__B" ? *k * *n : *m * *n;
            if (view == stepped.end() || view->second.second != elements || !edge.subset().empty()) {
                dense = false;
                break;
            }
            arrays[connector] = view->second.first;
        }
        // The views must not be used anywhere else, as the batched matmul no longer sets them.
        auto& users = analysis_manager.get<sdfg::analysis::Users>();
        for (auto& [view, source] : stepped) {
            for (auto* use : users.uses(view)) {
                auto node = dynamic_cast<const data_flow::AccessNode*>(use->element());
                dense &= node &&
                         (&node->get_parent() == &views->dataflow() || &node->get_parent() == &body->dataflow());
            }
        }
        if (!dense || arrays.size() != 3) {
            continue;
        }
        sdfg::symbolic::Expression B = sdfg::symbolic::integer(*batch);
        sdfg::symbolic::Expression M = sdfg::symbolic::integer(*m);
        sdfg::symbolic::Expression N = sdfg::symbolic::integer(*n);
        sdfg::symbolic::Expression K = sdfg::symbolic::integer(*k);
        sdfg::symbolic::Expression one = sdfg::symbolic::one();
        math::tensor::TensorLayout layout_a({B, M, K}, {sdfg::symbolic::integer(*m * *k), K, one}, sdfg::symbolic::zero());
        math::tensor::TensorLayout layout_b(
            {B, K, N},
            b_transposed ? sdfg::symbolic::MultiExpression{sdfg::symbolic::integer(*k * *n), one, K}
                         : sdfg::symbolic::MultiExpression{sdfg::symbolic::integer(*k * *n), N, one},
            sdfg::symbolic::zero()
        );
        math::tensor::TensorLayout layout_y({B, M, N}, {sdfg::symbolic::integer(*m * *n), N, one}, sdfg::symbolic::zero());
        auto debug_info = gemm->debug_info();
        auto& block = builder.add_block_before(root, *loop, debug_info);
        auto& matmul = builder.add_library_node<
            math::tensor::MatMulNode>(block, debug_info, layout_a, layout_b, types::PrimitiveType::Float, &layout_y);
        types::Pointer pointer{types::Scalar(types::PrimitiveType::Float)};
        auto& y = builder.add_access(block, arrays.at("__C"), debug_info);
        auto& a = builder.add_access(block, arrays.at("__A"), debug_info);
        auto& b = builder.add_access(block, arrays.at("__B"), debug_info);
        builder.add_computational_memlet(block, y, matmul, "Y", {}, pointer, debug_info);
        builder.add_computational_memlet(block, a, matmul, "A", {}, pointer, debug_info);
        builder.add_computational_memlet(block, b, matmul, "B", {}, pointer, debug_info);
        builder.remove_child(root, root.index(*loop));
        analysis_manager.invalidate_all();
        changed = true;
    }
    return changed;
}

} // namespace docc::target::axelera::passes
