#include "docc/target/axelera/passes/matvec_expansion.h"

#include <set>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/math/blas/gemm_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/passes/expansion/library_node_expansion_pass.h>
#include <sdfg/structured_control_flow/for.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/types/array.h>
#include <sdfg/types/scalar.h>
#include <sdfg/types/pointer.h>
#include <sdfg/types/tensor.h>
#include "docc/target/axelera/plugin.h"
#include <sdfg/types/utils.h>
#include <sdfg/visitor/for_each.h>
#include <optional>
#include <utility>
#include <vector>

namespace docc::target::axelera::passes {

namespace {

/// The container @p loop sums into, if its body is one block that adds each iteration's value to one element its
/// counter does not select, which it also reads, and writes nothing else but scalars: the accumulation of a product's
/// expansion, with its products.
std::optional<std::string> accumulator(const StructuredSDFG& sdfg, structured_control_flow::For& loop) {
    if (loop.root().size() != 1) {
        return std::nullopt;
    }
    auto* block = dynamic_cast<structured_control_flow::Block*>(&loop.root().at(0));
    if (!block) {
        return std::nullopt;
    }
    auto& dataflow = block->dataflow();
    std::optional<std::string> sum;
    for (auto* node : dataflow.data_nodes()) {
        for (auto& written : dataflow.in_edges(*node)) {
            auto* tasklet = dynamic_cast<const data_flow::Tasklet*>(&written.src());
            // The addition reads the element it writes.
            bool accumulates = tasklet && tasklet->code() == data_flow::TaskletCode::fp_add &&
                               std::ranges::none_of(written.subset(), [&](auto& index) {
                                   return sdfg::symbolic::uses(index, loop.indvar());
                               });
            if (accumulates) {
                accumulates = false;
                for (auto& read : dataflow.in_edges(*tasklet)) {
                    auto* source = dynamic_cast<const data_flow::AccessNode*>(&read.src());
                    accumulates |= source && source->data() == node->data() &&
                                   std::ranges::equal(read.subset(), written.subset(), [](auto& x, auto& y) {
                                       return sdfg::symbolic::eq(x, y);
                                   });
                }
            }
            if (accumulates && (!sum || *sum == node->data())) {
                sum = node->data();
            } else if (accumulates || !dynamic_cast<const types::Scalar*>(&sdfg.type(node->data()))) {
                return std::nullopt;
            }
        }
    }
    return sum;
}

/// Turns the accumulating loops in @p node, the expansion of a product, into reductions over their accumulators,
/// whose iterations may be summed in any order, as datapaths do.
bool reduce_accumulations(builder::StructuredSDFGBuilder& builder, structured_control_flow::ControlFlowNode& node) {
    auto& sdfg = builder.subject();
    bool changed = false;
    if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        changed |= reduce_accumulations(builder, loop->root());
    } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t k = 0; k < sequence->size(); ++k) {
            auto* loop = dynamic_cast<structured_control_flow::For*>(&sequence->at(k));
            auto sum = loop ? accumulator(sdfg, *loop) : std::nullopt;
            if (!sum) {
                changed |= reduce_accumulations(builder, sequence->at(k));
                continue;
            }
            auto& reduce = builder.add_reduce_before(
                *sequence,
                *loop,
                loop->indvar(),
                loop->condition(),
                loop->init(),
                loop->update(),
                {structured_control_flow::ReductionInfo{structured_control_flow::ReductionOperation::Add, *sum}},
                loop->schedule_type(),
                loop->debug_info()
            );
            builder.move_children(loop->root(), reduce.root());
            builder.remove_child(*sequence, sequence->index(*loop));
            changed = true;
        }
    }
    return changed;
}

/// Has @p gemm, of one row (M = 1), read its vector, A, from a vector of results per row its RISC-V spreads it into, an
/// element in every lane of its own PWORD (see ImplementationType_AxeleraRowSpread): the fold of the matrix's rows
/// into its columns multiplies each row with one element, in all lanes. A must be contiguous, as a row is, or its
/// transpose with a leading dimension of one.
void spread_vector(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& parent,
    structured_control_flow::Block& block,
    math::blas::GEMMNode& gemm
) {
    auto k = sdfg::symbolic::constant(sdfg::symbolic::expand(gemm.k()));
    auto lda = sdfg::symbolic::constant(gemm.lda());
    if (!k || (gemm.trans_a() == math::blas::BLAS_Transpose::Trans && lda != 1)) {
        return;
    }
    data_flow::Memlet* operand = nullptr;
    for (auto& edge : block.dataflow().in_edges(gemm)) {
        if (edge.dst_conn() == "__A") {
            operand = &edge;
        }
    }
    auto* source = operand ? dynamic_cast<data_flow::AccessNode*>(&operand->src()) : nullptr;
    if (!source || dynamic_cast<data_flow::ConstantNode*>(source) || operand->subset().size() > 1) {
        return;
    }
    sdfg::symbolic::Expression first = sdfg::symbolic::zero();
    if (!operand->subset().empty()) {
        first = operand->subset().front();
    }
    types::Scalar element(types::PrimitiveType::Float);
    auto count = sdfg::symbolic::integer(*k);
    auto spread = builder.find_new_name(source->data() + "_per_row");
    builder.add_container(spread, types::Array(element, count));
    auto& stage = builder.add_block_before(parent, block, gemm.debug_info());
    math::tensor::TensorLayout from({count}, {sdfg::symbolic::one()}, first), to({count});
    auto& copy = builder.add_library_node<math::tensor::TensorCopyNode>(stage, gemm.debug_info(), from, to);
    copy.set_implementation_type(ImplementationType_AxeleraRowSpread);
    builder.add_computational_memlet(
        stage, builder.add_access(stage, source->data()), copy, "X", {}, types::Tensor(element, from)
    );
    builder.add_computational_memlet(stage, builder.add_access(stage, spread), copy, "Y", {}, types::Tensor(element, to));
    auto& input = builder.add_access(block, spread);
    builder.add_memlet(
        block, input, operand->src_conn(), gemm, "__A", {}, types::Pointer(element), operand->debug_info()
    );
    builder.remove_memlet(block, *operand);
    if (block.dataflow().out_degree(*source) == 0) {
        builder.remove_node(block, *source);
    }
}

} // namespace

bool MatVecExpansionPass::
    run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    std::vector<std::pair<structured_control_flow::Block*, data_flow::LibraryNode*>> matvecs;
    sdfg::visitor::for_each_block(builder.subject().root(), [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            sdfg::symbolic::Expression m, n;
            types::PrimitiveType type;
            if (auto* matmul = dynamic_cast<math::tensor::MatMulNode*>(node)) {
                m = matmul->m(), n = matmul->n(), type = matmul->input_type();
            } else if (auto* gemm = dynamic_cast<math::blas::GEMMNode*>(node)) {
                m = gemm->m(), n = gemm->n(), type = gemm->scalar_primitive();
            } else {
                continue;
            }
            auto one = [](const sdfg::symbolic::Expression& extent) {
                return sdfg::symbolic::constant(sdfg::symbolic::expand(extent)) == 1;
            };
            if (types::is_floating_point(type) && (one(m) || one(n))) {
                matvecs.emplace_back(&block, node);
            }
        }
    });
    bool changed = false;
    for (auto [block, node] : matvecs) {
        // The expansion replaces the block in its sequence: its loops are the sequence's new children.
        auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(block->get_parent());
        if (!sequence) {
            continue;
        }
        if (auto* gemm = dynamic_cast<math::blas::GEMMNode*>(node);
            gemm && sdfg::symbolic::constant(sdfg::symbolic::expand(gemm->m())) == 1) {
            spread_vector(builder, *sequence, *block, *gemm);
        }
        std::set<size_t> before;
        for (size_t k = 0; k < sequence->size(); ++k) {
            before.insert(sequence->at(k).element_id());
        }
        if (!sdfg::passes::expansion::expand_single_math_node(builder, analysis_manager, *block, *node).expanded) {
            continue;
        }
        changed = true;
        for (size_t k = 0; k < sequence->size(); ++k) {
            if (!before.contains(sequence->at(k).element_id())) {
                reduce_accumulations(builder, sequence->at(k));
            }
        }
    }
    if (changed) {
        analysis_manager.invalidate_all();
    }
    return changed;
}

} // namespace docc::target::axelera::passes
