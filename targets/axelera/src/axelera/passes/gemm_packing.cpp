#include "docc/target/axelera/passes/gemm_packing.h"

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
#include "docc/target/axelera/machine.h"
#include "docc/target/axelera/plugin.h"

namespace docc::target::axelera::passes {

using namespace sdfg;

bool GemmPackingPass::run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    using namespace math::blas;
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();
    auto& users = analysis_manager.get<sdfg::analysis::Users>();
    auto packing = nlohmann::json::object();
    if (auto found = sdfg.metadata().find(INPUT_PACKING); found != sdfg.metadata().end()) {
        packing = nlohmann::json::parse(found->second);
    }
    bool changed = false;
    for (size_t i = 0; i < root.size(); ++i) {
        auto* block = dynamic_cast<structured_control_flow::Block*>(&root.at(i));
        if (!block) {
            continue;
        }
        std::vector<GEMMNode*> candidates;
        for (auto* node : block->dataflow().library_nodes()) {
            if (auto* gemm = dynamic_cast<GEMMNode*>(node)) {
                candidates.push_back(gemm);
            }
        }
        for (auto* gemm : candidates) {
            auto m = sdfg::symbolic::constant(gemm->m());
            auto n = sdfg::symbolic::constant(gemm->n());
            auto k = sdfg::symbolic::constant(gemm->k());
            auto lanes = static_cast<int64_t>(PWORD_LANES);
            if (!m || !n || !k || *m <= 0 || *n <= 0 || *k <= 0 || *k % lanes == 0 || *n % lanes != 0 ||
                gemm->precision() != BLAS_Precision::s || gemm->layout() != BLAS_Layout::RowMajor ||
                gemm->trans_a() != BLAS_Transpose::No || gemm->trans_b() != BLAS_Transpose::No ||
                sdfg::symbolic::constant(gemm->lda()) != k || sdfg::symbolic::constant(gemm->ldb()) != n ||
                sdfg::symbolic::constant(gemm->ldc()) != n || gemm->constant_input("__alpha") != 1.0 ||
                gemm->constant_input("__beta") != 0.0) {
                continue;
            }
            data_flow::AccessNode *a = nullptr, *b = nullptr;
            bool compatible = true;
            for (auto& edge : block->dataflow().in_edges(*gemm)) {
                if (edge.dst_conn() != "__A" && edge.dst_conn() != "__B") {
                    continue;
                }
                auto* source = dynamic_cast<data_flow::AccessNode*>(&edge.src());
                if (!source || sdfg.is_transient(source->data()) ||
                    std::ranges::find(sdfg.arguments(), source->data()) == sdfg.arguments().end() ||
                    (!edge.subset().empty() &&
                     (edge.subset().size() != 1 || !sdfg::symbolic::eq(edge.subset()[0], sdfg::symbolic::zero())))) {
                    compatible = false;
                    break;
                }
                for (auto* use : users.uses(source->data())) {
                    compatible &= use->use() == sdfg::analysis::READ && use->element() == source;
                }
                compatible &= block->dataflow().out_degree(*source) == 1;
                (edge.dst_conn() == "__A" ? a : b) = source;
            }
            if (!compatible || !a || !b || a->data() == b->data()) {
                continue;
            }
            auto padded = sdfg::symbolic::integer((*k + lanes - 1) / lanes * lanes);
            auto& replacement = builder.add_library_node<GEMMNode>(
                *block,
                gemm->debug_info(),
                std::as_const(*gemm).implementation_type(),
                gemm->precision(),
                gemm->layout(),
                gemm->trans_a(),
                gemm->trans_b(),
                gemm->m(),
                gemm->n(),
                padded,
                padded,
                gemm->ldb(),
                gemm->ldc()
            );
            std::vector<data_flow::Memlet*> edges;
            for (auto& edge : block->dataflow().in_edges(*gemm)) {
                edges.push_back(&edge);
            }
            for (auto* edge : edges) {
                builder.add_memlet(
                    *block,
                    edge->src(),
                    edge->src_conn(),
                    replacement,
                    edge->dst_conn(),
                    edge->subset(),
                    edge->base_type(),
                    edge->debug_info()
                );
                builder.remove_memlet(*block, *edge);
            }
            builder.remove_node(*block, *gemm);
            auto width = sdfg::symbolic::constant(padded).value();
            packing[a->data()] = {{*m, *k}, {*m, width}};
            packing[b->data()] = {{*k, *n}, {width, *n}};
            changed = true;
        }
    }
    if (changed) {
        sdfg.add_metadata(INPUT_PACKING, packing.dump());
        analysis_manager.invalidate_all();
    }
    return changed;
}

} // namespace docc::target::axelera::passes
