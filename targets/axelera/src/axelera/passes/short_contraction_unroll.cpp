#include "docc/target/axelera/passes/short_contraction_unroll.h"
#include "docc/target/axelera/analysis/declarations.h"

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
#include "docc/target/axelera/analysis/block_copies.h"
#include "docc/target/axelera/analysis/mvm.h"
#include "docc/target/axelera/machine.h"

namespace docc::target::axelera::passes {

using namespace sdfg;

bool ShortContractionUnrollPass::
    run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    // Blocks outside loops, in the sequences the frontend nests its operations in.
    std::vector<std::pair<structured_control_flow::Sequence*, structured_control_flow::Block*>> blocks;
    std::function<void(structured_control_flow::Sequence&)> collect = [&](structured_control_flow::Sequence& sequence) {
        for (size_t i = 0; i < sequence.size(); ++i) {
            if (auto* block = dynamic_cast<structured_control_flow::Block*>(&sequence.at(i))) {
                blocks.emplace_back(&sequence, block);
            } else if (auto* nested = dynamic_cast<structured_control_flow::Sequence*>(&sequence.at(i))) {
                collect(*nested);
            }
        }
    };
    collect(sdfg.root());
    bool changed = false;
    for (auto [parent, block] : blocks) {
        auto& root = *parent;
        if (block->dataflow().library_nodes().size() != 1) {
            continue;
        }
        auto* node = *block->dataflow().library_nodes().begin();
        auto* matmul = dynamic_cast<math::tensor::MatMulNode*>(node);
        auto* gemm = dynamic_cast<math::blas::GEMMNode*>(node);
        // The frontend leaves a tensor contraction's types to the operands it reads and writes.
        if ((!matmul && !gemm) || std::ranges::any_of(block->dataflow().in_edges(*node), [](auto& edge) {
                auto* source = dynamic_cast<const data_flow::AccessNode*>(&edge.src());
                return !dynamic_cast<const data_flow::ConstantNode*>(source) &&
                       edge.base_type().primitive_type() != types::PrimitiveType::Float;
            })) {
            continue;
        }
        auto m = sdfg::symbolic::constant(matmul ? matmul->m() : gemm->m()),
             n = sdfg::symbolic::constant(matmul ? matmul->n() : gemm->n()),
             k = sdfg::symbolic::constant(matmul ? matmul->k() : gemm->k());
        if (!m || !n || !k || *k >= lanes || *k < 1 || *m < 1 || *n < 1) {
            continue;
        }
        // A BLAS GEMM overwrites C with A @ B (beta 0, alpha 1), row-major, A as stored and B possibly transposed.
        std::optional<int64_t> lda, ldb, ldc;
        if (gemm) {
            using math::blas::BLAS_Transpose;
            lda = sdfg::symbolic::constant(gemm->lda()), ldb = sdfg::symbolic::constant(gemm->ldb()),
            ldc = sdfg::symbolic::constant(gemm->ldc());
            if (gemm->precision() != math::blas::BLAS_Precision::s ||
                gemm->layout() != math::blas::BLAS_Layout::RowMajor || gemm->trans_a() != BLAS_Transpose::No ||
                gemm->constant_input("__alpha") != 1.0 || gemm->constant_input("__beta") != 0.0 || !lda || !ldb ||
                !ldc) {
                continue;
            }
        }
        // Each operand's container, addressed by one flat index, and its layout's constant strides.
        struct Operand {
            std::string container;
            std::vector<int64_t> shape, strides;
            int64_t offset = 0;
        };
        std::map<std::string, Operand> operands;
        bool flat = true;
        for (auto& edge : block->dataflow().in_edges(*node)) {
            auto* source = dynamic_cast<data_flow::AccessNode*>(&edge.src());
            auto role = edge.dst_conn() == "A" || edge.dst_conn() == "__A"   ? "A"
                        : edge.dst_conn() == "B" || edge.dst_conn() == "__B" ? "B"
                        : edge.dst_conn() == "Y" || edge.dst_conn() == "__C" ? "Y"
                                                                             : "";
            if (std::string(role).empty()) {
                continue;
            }
            if (!source || dynamic_cast<data_flow::ConstantNode*>(source)) {
                flat = false;
                break;
            }
            auto type_declaration = analysis::declaration(sdfg, source->data());
            const auto& type = *type_declaration;
            auto* array = dynamic_cast<const types::Array*>(&type);
            if (!(dynamic_cast<const types::Pointer*>(&type) ||
                  (array && !dynamic_cast<const types::Array*>(&array->element_type())))) {
                flat = false;
                break;
            }
            Operand operand{source->data()};
            // A GEMM's operands start where their memlet points; a tensor's where its layout's offset does.
            std::optional<int64_t> start = 0;
            if (edge.subset().size() == 1) {
                start = sdfg::symbolic::constant(edge.subset()[0]);
            } else if (!edge.subset().empty()) {
                start = std::nullopt;
            }
            if (matmul) {
                auto& layout = std::string(role) == "A"   ? matmul->layout_a()
                               : std::string(role) == "B" ? matmul->layout_b()
                                                          : matmul->layout_y();
                auto offset = sdfg::symbolic::constant(layout.offset());
                start = start && offset ? std::optional<int64_t>(*start + *offset) : std::nullopt;
                for (size_t d = 0; d < layout.dims(); ++d) {
                    auto extent = sdfg::symbolic::constant(layout.get_dim(d));
                    auto stride = sdfg::symbolic::constant(layout.get_stride(d));
                    flat &= extent && stride;
                    operand.shape.push_back(extent.value_or(0));
                    operand.strides.push_back(stride.value_or(0));
                }
            } else if (std::string(role) == "A") {
                operand.shape = {*m, *k}, operand.strides = {*lda, 1};
            } else if (std::string(role) == "B") {
                bool transposed = gemm->trans_b() == math::blas::BLAS_Transpose::Trans;
                operand.shape = {*k, *n};
                operand.strides = transposed ? std::vector<int64_t>{1, *ldb} : std::vector<int64_t>{*ldb, 1};
            } else {
                operand.shape = {*m, *n}, operand.strides = {*ldc, 1};
            }
            flat &= start.has_value();
            operand.offset = start.value_or(0);
            operands[role] = operand;
        }
        if (!flat || operands.size() != 3) {
            continue;
        }
        // Arguments are packed to whole PWORDs of K by the host instead (see GemmPackingPass).
        if (!sdfg.is_transient(operands.at("A").container) && !sdfg.is_transient(operands.at("B").container)) {
            continue;
        }
        auto& y = operands.at("Y");
        auto batch_dims = y.shape.size() - 2;
        int64_t matrices = 1;
        for (size_t d = 0; d < batch_dims; ++d) {
            matrices *= y.shape[d];
        }
        if (matrices * *m > analysis::MAX_UNROLL) {
            continue;
        }

        // for each batch index and row: a_k = A[..., row, k]; for each column: Y[..., row, n] = sum_k a_k * B[..., k,
        // n]
        auto debug_info = node->debug_info();
        auto counter = [&](const std::string& base) {
            auto name = builder.find_new_name(base);
            builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
            return sdfg::symbolic::symbol(name);
        };
        // The rows, at most analysis::MAX_UNROLL, unrolled: every address is fixed.
        auto& scope_sequence = builder.add_sequence_before(root, *block, debug_info);
        auto* scope = &scope_sequence;
        std::vector<sdfg::symbolic::Expression> batch;
        // The flat index of element (batch..., r, c) of an operand, its batch dimensions aligned with Y's from the
        // right and broadcast where they have one matrix.
        auto index = [&](const Operand& operand, const sdfg::symbolic::Expression& r, const sdfg::symbolic::Expression& c) {
            sdfg::symbolic::Expression flat_index = sdfg::symbolic::integer(operand.offset);
            auto dims = operand.shape.size();
            for (size_t d = 0; d + 2 < dims; ++d) {
                auto& b = batch[batch.size() - (dims - 2) + d];
                if (operand.shape[d] != 1) {
                    flat_index = sdfg::symbolic::add(flat_index, sdfg::symbolic::mul(b, sdfg::symbolic::integer(operand.strides[d])));
                }
            }
            flat_index = sdfg::symbolic::add(flat_index, sdfg::symbolic::mul(r, sdfg::symbolic::integer(operand.strides[dims - 2])));
            flat_index = sdfg::symbolic::add(flat_index, sdfg::symbolic::mul(c, sdfg::symbolic::integer(operand.strides[dims - 1])));
            return data_flow::Subset{sdfg::symbolic::expand(flat_index)};
        };
        types::Scalar element(types::PrimitiveType::Float);
        auto scalar = [&](const std::string& base) {
            auto name = builder.find_new_name(base);
            builder.add_container(name, element);
            return name;
        };
        auto assign = [&](structured_control_flow::Block& at,
                          const std::string& from,
                          const data_flow::Subset& from_subset,
                          const std::string& to,
                          const data_flow::Subset& to_subset) {
            auto& tasklet = builder.add_tasklet(at, data_flow::TaskletCode::assign, "_out", {"_in"}, debug_info);
            builder.add_computational_memlet(
                at,
                builder.add_access(at, from, debug_info),
                tasklet,
                "_in",
                from_subset,
                *analysis::declaration(sdfg, from),
                debug_info
            );
            builder.add_computational_memlet(
                at,
                tasklet,
                "_out",
                builder.add_access(at, to, debug_info),
                to_subset,
                *analysis::declaration(sdfg, to),
                debug_info
            );
        };

        auto emit_row = [&](const sdfg::symbolic::Expression& row) {
            auto& a = operands.at("A");
            auto& loads = builder.add_block(*scope, debug_info);
            std::vector<std::string> coefficients;
            for (int64_t c = 0; c < *k; ++c) {
                coefficients.push_back(scalar("_mm_a"));
                assign(loads, a.container, index(a, row, sdfg::symbolic::integer(c)), coefficients.back(), {});
            }
            auto column = counter("_mm_col");
            auto& map = builder.add_map(
                *scope,
                column,
                sdfg::symbolic::Lt(column, sdfg::symbolic::integer(*n)),
                sdfg::symbolic::zero(),
                sdfg::symbolic::add(column, sdfg::symbolic::one()),
                structured_control_flow::ScheduleType_Sequential::create(),
                debug_info
            );
            auto& sums = builder.add_block(map.root(), debug_info);
            auto& b = operands.at("B");
            // Each partial sum is written to and read from one access node, which orders the chain.
            data_flow::AccessNode* sum = nullptr;
            for (int64_t c = 0; c < *k; ++c) {
                // The DPU rounds the product and the sum: a multiplication feeding an addition, not an fp_fma.
                bool first = c == 0;
                data_flow::Tasklet* multiply = nullptr;
                data_flow::Tasklet* add = nullptr;
                if (first) {
                    multiply =
                        &builder.add_tasklet(sums, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"}, debug_info);
                } else {
                    auto [product, addition] = builder.add_multiply_add(sums, element.primitive_type(), debug_info);
                    multiply = &product;
                    add = &addition;
                }
                builder.add_computational_memlet(
                    sums,
                    builder.add_access(sums, coefficients[c], debug_info),
                    *multiply,
                    "_in1",
                    {},
                    element,
                    debug_info
                );
                builder.add_computational_memlet(
                    sums,
                    builder.add_access(sums, b.container, debug_info),
                    *multiply,
                    "_in2",
                    index(b, sdfg::symbolic::integer(c), column),
                    *analysis::declaration(sdfg, b.container),
                    debug_info
                );
                if (add) {
                    builder.add_computational_memlet(sums, *sum, *add, "_in2", {}, element, debug_info);
                }
                auto& result = add ? *add : *multiply;
                sum = &builder.add_access(sums, scalar("_mm_sum"), debug_info);
                builder.add_computational_memlet(sums, result, "_out", *sum, {}, element, debug_info);
            }
            auto& store = builder.add_tasklet(sums, data_flow::TaskletCode::assign, "_out", {"_in"}, debug_info);
            builder.add_computational_memlet(sums, *sum, store, "_in", {}, element, debug_info);
            builder.add_computational_memlet(
                sums,
                store,
                "_out",
                builder.add_access(sums, y.container, debug_info),
                index(y, row, column),
                *analysis::declaration(sdfg, y.container),
                debug_info
            );
        };
        for (int64_t matrix = 0; matrix < matrices; ++matrix) {
            batch.clear();
            int64_t rest = matrix;
            for (size_t d = 0; d < batch_dims; ++d) {
                int64_t below = 1;
                for (size_t e = d + 1; e < batch_dims; ++e) {
                    below *= y.shape[e];
                }
                batch.push_back(sdfg::symbolic::integer(rest / below));
                rest %= below;
            }
            for (int64_t r = 0; r < *m; ++r) {
                emit_row(sdfg::symbolic::integer(r));
            }
        }
        builder.remove_child(root, root.index(*block));
        changed = true;
    }
    if (changed) {
        analysis_manager.invalidate_all();
    }
    return changed;
}

} // namespace docc::target::axelera::passes
