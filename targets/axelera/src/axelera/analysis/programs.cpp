#include "docc/target/axelera/analysis/programs.h"
#include "docc/target/axelera/analysis/datapath_nest.h"
#include "docc/target/axelera/analysis/mvm.h"

#include "docc/target/axelera/legality/unsupported.h"

#include <sdfg/structured_control_flow/for.h>

#include <algorithm>
#include <functional>
#include <iterator>

#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/visitor/for_each.h>

#include "docc/target/axelera/analysis/row_program.h"
#include "docc/target/axelera/codegen/datapath.h"
#include "docc/target/axelera/legality/legality.h"
#include "docc/target/axelera/library_nodes/imc_load_node.h"
#include "docc/target/axelera/plugin.h"

namespace docc::target::axelera::analysis {

namespace {

bool is_program_node(const data_flow::LibraryNode& node) {
    return dynamic_cast<const sdfg::tiles::TileCopyNode*>(&node) || mvm_node(node) ||
           dynamic_cast<const library_nodes::ImcLoadNode*>(&node) ||
           dynamic_cast<const math::tensor::TensorCopyNode*>(&node);
}

} // namespace

ExactSpan exact_span(const math::tensor::TensorLayout& layout) {
    if (layout.dims() != 2 || !sdfg::symbolic::eq(layout.get_stride(1), sdfg::symbolic::one())) {
        legality::unsupported("an exact copy other than a scalar row rectangle");
    }
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    auto offset = layout.offset();
    sdfg::symbolic::ExpressionMapping zeros;
    for (auto& symbol : SymEngine::free_symbols(*offset)) {
        zeros[symbol] = sdfg::symbolic::zero();
    }
    auto origin = sdfg::symbolic::constant(sdfg::symbolic::subs(offset, zeros));
    auto rows = sdfg::symbolic::constant(layout.get_dim(0));
    auto width = sdfg::symbolic::constant(layout.get_dim(1));
    auto stride = sdfg::symbolic::constant(layout.get_stride(0));
    if (!origin || !rows || !width || !stride) {
        legality::
            unsupported("an exact copy " + layout.toStr() + " whose extents or origin are not compile-time constants");
    }
    // The lane the rectangle starts at is the same for every tile if every term but the constant one steps in whole
    // PWORDs.
    bool invariant = std::ranges::all_of(sdfg::symbolic::summands(sdfg::symbolic::expand(offset)), [&](auto& term) {
        return sdfg::symbolic::constant(term) || sdfg::symbolic::integer_coefficient(term) % lanes == 0;
    });
    if (invariant) {
        auto residue = (*origin % lanes + lanes) % lanes;
        auto first =
            sdfg::symbolic::expand(sdfg::symbolic::div(sdfg::symbolic::sub(offset, sdfg::symbolic::integer(residue)), sdfg::symbolic::integer(lanes)));
        return {first, (residue + (*rows - 1) * *stride + *width + lanes - 1) / lanes, sdfg::symbolic::integer(residue)};
    }
    // Tile origins are elements, which are not negative: the truncating division and remainder floor them.
    auto pwords = sdfg::symbolic::integer(lanes);
    return {sdfg::symbolic::div(offset, pwords), exact_span_bound(layout), sdfg::symbolic::mod(offset, pwords)};
}

int64_t exact_span_bound(const math::tensor::TensorLayout& layout) {
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    auto rows = sdfg::symbolic::constant(layout.get_dim(0));
    auto width = sdfg::symbolic::constant(layout.get_dim(1));
    auto stride = sdfg::symbolic::constant(layout.get_stride(0));
    if (!rows || !width || !stride) {
        legality::unsupported("an exact copy " + layout.toStr() + " whose extents are not compile-time constants");
    }
    return (lanes - 1 + (*rows - 1) * *stride + *width + lanes - 1) / lanes;
}

std::optional<sdfg::tiles::TiledCopy>
clipped(const sdfg::tiles::TileCopyNode& copy, const sdfg::symbolic::ExpressionMapping& counters) {
    return clipped(copy.plan(), copy.guard(), counters);
}

std::optional<sdfg::tiles::TiledCopy> clipped(
    sdfg::tiles::TiledCopy plan, const sdfg::tiles::TileGuard& guard, const sdfg::symbolic::ExpressionMapping& counters
) {
    if (guard.trivial()) {
        return plan;
    }
    auto src_shape = plan.src.shape();
    auto dst_shape = plan.dst.shape();
    for (auto& dim : guard.dims) {
        auto valid = sdfg::symbolic::fold_integer_divisions(
            sdfg::symbolic::expand(sdfg::symbolic::subs(sdfg::symbolic::add(sdfg::symbolic::sub(dim.max, dim.base), sdfg::symbolic::one()), counters))
        );
        auto extent = sdfg::symbolic::constant(valid);
        auto size = sdfg::symbolic::constant(src_shape.at(dim.axis));
        if (!extent || !size) {
            legality::
                unsupported("a ragged tile bounded by " + valid->__str__() + ", which is not a compile-time constant,");
        }
        if (*extent <= 0) {
            return std::nullopt;
        }
        src_shape[dim.axis] = sdfg::symbolic::integer(std::min(*extent, *size));
        dst_shape[dim.axis] = sdfg::symbolic::integer(std::min(*extent, *size));
    }
    plan.src = math::tensor::TensorLayout(src_shape, plan.src.strides(), plan.src.offset());
    plan.dst = math::tensor::TensorLayout(dst_shape, plan.dst.strides(), plan.dst.offset());
    return plan;
}

bool needs_exact_copy(const math::tensor::TensorLayout& layout) {
    if (layout.dims() != 2) {
        return false;
    }
    auto width = sdfg::symbolic::constant(layout.get_dim(1));
    auto stride = sdfg::symbolic::constant(layout.get_stride(0));
    if (!width || !stride) {
        legality::unsupported("a copy " + layout.toStr() + " whose extents are not compile-time constants");
    }
    return *width % 64 != 0 || *stride % 64 != 0 ||
           !sdfg::symbolic::has_integer_coefficients(sdfg::symbolic::expand(sdfg::symbolic::div(layout.offset(), sdfg::symbolic::integer(64))));
}

/// Container feeding @p connector of @p node.
std::string
operand(structured_control_flow::Block& block, const data_flow::LibraryNode& node, const std::string& connector) {
    for (auto& memlet : block.dataflow().in_edges(node)) {
        if (memlet.dst_conn() == connector) {
            return static_cast<const data_flow::AccessNode&>(memlet.src()).data();
        }
    }
    legality::unsupported("a " + node.code().value() + " node without operand " + connector);
}

std::vector<structured_control_flow::Sequence*> sequential_scopes(structured_control_flow::Sequence& sequence) {
    std::vector<structured_control_flow::Sequence*> scopes{&sequence};
    for (size_t i = 0; i < sequence.size(); ++i) {
        if (auto* loop = dynamic_cast<structured_control_flow::For*>(&sequence.at(i))) {
            auto inner = sequential_scopes(loop->root());
            scopes.insert(scopes.end(), inner.begin(), inner.end());
        }
    }
    return scopes;
}

bool is_program(structured_control_flow::StructuredLoop& loop) {
    bool found = false;
    visitor::for_each_block(loop.root(), [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            found |= is_program_node(*node);
        }
    });
    return found;
}

std::map<std::string, MatrixArgument> matrix_arguments(StructuredSDFG& sdfg) {
    std::map<std::string, MatrixArgument> matrices;
    visitor::for_each_block(sdfg.root(), [&](structured_control_flow::Block& block) {
        if (auto transpose = transpose_of(block)) {
            auto elements = transpose->rows * transpose->columns * transpose->matrices;
            // The source's matrices lie below one another, or side by side in the same rows.
            auto source_rows = transpose->columns;
            if (transpose->source_stride % transpose->source_row_length == 0) {
                source_rows += (transpose->matrices - 1) * (transpose->source_stride / transpose->source_row_length);
            }
            auto& source = matrices[transpose->source];
            source.row_lengths.insert(transpose->source_row_length);
            source.elements = std::max(source.elements, source_rows * transpose->source_row_length);
            auto& target = matrices[transpose->target];
            target.row_lengths.insert(transpose->columns);
            target.elements = std::max(target.elements, elements);
            return;
        }
        for (auto* node : block.dataflow().library_nodes()) {
            std::vector<std::pair<std::string, const math::tensor::TensorLayout*>> layouts;
            auto guarded = dynamic_cast<const sdfg::tiles::TileCopyNode*>(node);
            if (guarded && guarded->guard().trivial()) {
                guarded = nullptr;
            }
            if (auto copy = dynamic_cast<const sdfg::tiles::TileCopyNode*>(node)) {
                layouts.emplace_back(
                    operand(block, *copy, copy->direction() == sdfg::tiles::CopyDirection::In ? "_src" : "_dst"),
                    &copy->plan().src
                );
            } else if (auto copy = dynamic_cast<const math::tensor::TensorCopyNode*>(node)) {
                layouts.emplace_back(operand(block, *copy, "X"), &copy->layout_x());
                layouts.emplace_back(operand(block, *copy, "Y"), &copy->layout_y());
            }
            for (auto& [global, descriptor] : layouts) {
                auto& layout = *descriptor;
                bool vector = layout.dims() == 1 && sdfg::symbolic::eq(layout.get_stride(0), sdfg::symbolic::one());
                // A batch of matrices copies matrix by matrix (see ProgramEmitter).
                if (!vector && ((layout.dims() != 2 && layout.dims() != 3) ||
                                !sdfg::symbolic::eq(layout.get_stride(layout.dims() - 1), sdfg::symbolic::one()))) {
                    continue;
                }
                auto row_stride = layout.get_stride(vector ? 0 : layout.dims() - 2);
                // The last iteration of every enclosing loop reaches furthest, unless the conditions of the branches
                // in between (e.g. a pipeline's prefetch guard) exclude it; then the last iteration they admit does.
                auto end = layout.memory_span();
                sdfg::symbolic::ExpressionMapping last_iteration;
                std::vector<sdfg::symbolic::Condition> conditions;
                structured_control_flow::ControlFlowNode* child = &block;
                bool runs = true;
                for (auto* ancestor : structured_control_flow::ControlFlowNode::parent_chain(block)) {
                    if (auto branches = dynamic_cast<structured_control_flow::IfElse*>(ancestor)) {
                        for (size_t k = 0; k < branches->size(); ++k) {
                            if (&branches->at(k).first == child) {
                                conditions.push_back(branches->at(k).second);
                            }
                        }
                    } else if (auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(ancestor)) {
                        auto iterations = loop->num_iterations();
                        auto attempts = sdfg::symbolic::constant(iterations).value_or(1);
                        runs = false;
                        for (int64_t back = 1; back <= attempts && !runs; ++back) {
                            auto last = sdfg::symbolic::
                                add(loop->init(),
                                    sdfg::symbolic::mul(loop->stride(), sdfg::symbolic::sub(iterations, sdfg::symbolic::integer(back))));
                            runs = std::none_of(conditions.begin(), conditions.end(), [&](auto& condition) {
                                return sdfg::symbolic::is_false(sdfg::symbolic::subs(condition, loop->indvar(), last));
                            });
                            if (runs) {
                                end = sdfg::symbolic::subs(end, loop->indvar(), last);
                                last_iteration[loop->indvar()] = last;
                                for (auto& condition : conditions) {
                                    condition = sdfg::symbolic::subs(condition, loop->indvar(), last);
                                }
                            }
                        }
                        if (!runs) {
                            break;
                        }
                    }
                    child = ancestor;
                }
                if (!runs) {
                    continue;
                }
                // A ragged last tile reaches only as far as its guard lets it.
                if (guarded) {
                    for (auto& [counter, value] : last_iteration) {
                        value = sdfg::symbolic::subs(value, last_iteration);
                    }
                    auto plan = clipped(*guarded, last_iteration);
                    if (!plan) {
                        continue;
                    }
                    end = sdfg::symbolic::subs(plan->src.memory_span(), last_iteration);
                }
                auto& matrix = matrices[global];
                if (!vector) {
                    auto row_length = sdfg::symbolic::constant(row_stride);
                    if (!row_length) {
                        legality::unsupported(
                            "the row length " + row_stride->__str__() + ", which is not a compile-time constant,"
                        );
                    }
                    if (*row_length % static_cast<int64_t>(PWORD_LANES) == 0) {
                        matrix.row_lengths.insert(*row_length);
                    }
                }
                // Copies at offsets data selects (staged gathers) bound no extent.
                auto reach = sdfg::symbolic::constant(sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(end)));
                if (!reach) {
                    continue;
                }
                matrix.elements = std::max(matrix.elements, *reach);
            }
        }
    });
    for (auto& [name, matrix] : matrices) {
        matrix.row_length = matrix.row_lengths.empty() ? 0 : *matrix.row_lengths.rbegin();
    }
    return matrices;
}

std::optional<Transpose> transpose_of(structured_control_flow::Block& block) {
    auto nodes = block.dataflow().library_nodes();
    auto copy = nodes.size() == 1 ? dynamic_cast<const math::tensor::TensorCopyNode*>(*nodes.begin()) : nullptr;
    if (!copy) {
        return std::nullopt;
    }
    auto& x = copy->layout_x();
    auto& y = copy->layout_y();
    auto is = [](const sdfg::symbolic::Expression& expr, const sdfg::symbolic::Expression& value) {
        return sdfg::symbolic::eq(expr, value);
    };
    // The last two dimensions hold a matrix, those before it count matrices: one after the other in the target, a
    // fixed stride apart in the source, whose rows may be longer.
    auto d = x.dims() - 2;
    if (d < 0 || y.dims() != x.dims() || !is(x.get_dim(d), y.get_dim(d)) || !is(x.get_dim(d + 1), y.get_dim(d + 1)) ||
        !is(x.get_stride(d), sdfg::symbolic::one()) || !is(y.get_stride(d), y.get_dim(d + 1)) ||
        !is(y.get_stride(d + 1), sdfg::symbolic::one()) || !is(x.offset(), sdfg::symbolic::zero()) ||
        !is(y.offset(), sdfg::symbolic::zero())) {
        return std::nullopt;
    }
    auto constant = [](const sdfg::symbolic::Expression& expr) -> std::optional<int64_t> {
        auto expanded = sdfg::symbolic::expand(expr);
        if (!SymEngine::is_a<SymEngine::Integer>(*expanded)) {
            return std::nullopt;
        }
        return SymEngine::down_cast<const SymEngine::Integer&>(*expanded).as_int();
    };
    auto rows = sdfg::symbolic::constant(x.get_dim(d));
    auto columns = sdfg::symbolic::constant(x.get_dim(d + 1));
    auto row_length = sdfg::symbolic::constant(x.get_stride(d + 1));
    if (!rows || !columns || !row_length || *row_length < *rows) {
        return std::nullopt;
    }
    int64_t matrices = 1;
    std::optional<int64_t> source_stride;
    for (int b = d - 1; b >= 0; --b) {
        auto extent = sdfg::symbolic::constant(x.get_dim(b));
        auto stride = sdfg::symbolic::constant(x.get_stride(b));
        if (!extent || !is(x.get_dim(b), y.get_dim(b)) ||
            sdfg::symbolic::constant(y.get_stride(b)) != *rows * *columns * matrices || !stride ||
            (source_stride && *stride != *source_stride * matrices)) {
            return std::nullopt;
        }
        if (!source_stride) {
            source_stride = *stride;
        }
        matrices *= *extent;
    }
    return Transpose{
        operand(block, *copy, "X"),
        operand(block, *copy, "Y"),
        *rows,
        *columns,
        matrices,
        *row_length,
        source_stride.value_or(*rows * *columns),
    };
}

std::optional<RowSpread> row_spread(structured_control_flow::Block& block) {
    auto nodes = block.dataflow().library_nodes();
    auto copy = nodes.size() == 1 ? dynamic_cast<const math::tensor::TensorCopyNode*>(*nodes.begin()) : nullptr;
    if (!copy || copy->implementation_type() != ImplementationType_AxeleraRowSpread) {
        return std::nullopt;
    }
    auto& x = copy->layout_x();
    auto first = sdfg::symbolic::expand(x.offset());
    auto count = sdfg::symbolic::expand(x.get_dim(0));
    if (x.dims() != 1 || !sdfg::symbolic::eq(x.get_stride(0), sdfg::symbolic::one()) ||
        !SymEngine::is_a<SymEngine::Integer>(*first) || !SymEngine::is_a<SymEngine::Integer>(*count)) {
        throw std::runtime_error("a row spread of other than a fixed number of contiguous elements");
    }
    return RowSpread{
        operand(block, *copy, "X"),
        operand(block, *copy, "Y"),
        SymEngine::down_cast<const SymEngine::Integer&>(*first).as_int(),
        SymEngine::down_cast<const SymEngine::Integer&>(*count).as_int(),
    };
}

std::set<std::string> row_results(StructuredSDFG& sdfg, sdfg::analysis::AnalysisManager& analysis_manager) {
    std::set<std::string> results;
    visitor::for_each_block(sdfg.root(), [&](structured_control_flow::Block& block) {
        if (auto spread = row_spread(block)) {
            results.insert(spread->target);
        }
    });
    std::function<void(structured_control_flow::ControlFlowNode&)> find =
        [&](structured_control_flow::ControlFlowNode& node) {
            if (auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
                auto map = ScheduleType_Axelera::is(loop->schedule_type(), Level::Row)
                               ? dynamic_cast<structured_control_flow::Map*>(loop)
                               : nullptr;
                if (auto reduce = map ? nested_reduction(*map) : nullptr) {
                    results.insert(codegen::match_reduction(sdfg, analysis_manager, *reduce).output.container);
                    return;
                }
                // A reduction of all lanes outside a row map, a single row's, stores its result broadcast across the
                // PWORD (the lane reductions broadcast) to element 0 of a local array.
                if (auto reduce = dynamic_cast<structured_control_flow::Reduce*>(loop);
                    reduce && !dynamic_cast<structured_control_flow::Map*>(reduce->get_parent()->get_parent())) {
                    try {
                        auto output = codegen::match_reduction(sdfg, analysis_manager, *reduce).output.container;
                        if (sdfg.is_transient(output) && !dynamic_cast<const types::Scalar*>(&sdfg.type(output))) {
                            results.insert(output);
                        }
                    } catch (const std::runtime_error&) {
                        // Not a reduction datapaths run; codegen names why.
                    }
                    return;
                }
                auto parent = map ? dynamic_cast<structured_control_flow::Sequence*>(map->get_parent()) : nullptr;
                if (parent && map->root().size() > 1) {
                    auto position = parent->index(*map);
                    try {
                        auto program = row_program(sdfg, analysis_manager, *parent, position, position + 1);
                        auto& phase = program.phases[program.output.phase];
                        if (phase.reduction) {
                            results.insert(phase.reduction->stores[*program.output.store].first);
                        }
                        return;
                    } catch (const std::runtime_error&) {
                        // Not a row program; codegen names what it cannot run.
                    }
                }
                find(loop->root());
            } else if (auto sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                for (size_t k = 0; k < sequence->size(); ++k) {
                    find(sequence->at(k));
                }
            } else if (auto branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
                for (size_t k = 0; k < branches->size(); ++k) {
                    find(branches->at(k).first);
                }
            }
        };
    find(sdfg.root());
    for (bool grew = true; grew;) {
        grew = false;
        visitor::for_each_block(sdfg.root(), [&](structured_control_flow::Block& block) {
            // A datapath that reads arrays only of results per row computes results per row (see
            // spread_over_row_results).
            auto* lane = dynamic_cast<structured_control_flow::Map*>(block.get_parent()->get_parent());
            if (lane && ScheduleType_Axelera::is(lane->schedule_type(), Level::Lane)) {
                bool reads = false, others = false;
                std::set<std::string> writes;
                for (auto* access : block.dataflow().data_nodes()) {
                    if (dynamic_cast<const data_flow::ConstantNode*>(access) ||
                        dynamic_cast<const types::Scalar*>(&sdfg.type(access->data()))) {
                        continue;
                    }
                    if (block.dataflow().in_degree(*access) > 0) {
                        writes.insert(access->data());
                    } else if (results.contains(access->data())) {
                        reads = true;
                    } else {
                        others = true;
                    }
                }
                for (auto& written : writes) {
                    if (reads && !others && results.insert(written).second) {
                        grew = true;
                    }
                }
            }
            for (auto* node : block.dataflow().library_nodes()) {
                if (auto copy = dynamic_cast<const sdfg::tiles::TileCopyNode*>(node)) {
                    auto source = operand(block, *copy, "_src");
                    auto target = operand(block, *copy, "_dst");
                    if (results.contains(source) != results.contains(target)) {
                        results.insert(source);
                        results.insert(target);
                        grew = true;
                    }
                }
            }
        });
    }
    return results;
}

/// The AI-core program at @p index of @p root, if any.
structured_control_flow::Map* program_at(structured_control_flow::Sequence& root, size_t index) {
    auto map = dynamic_cast<structured_control_flow::Map*>(&root.at(index));
    if (!map || !ScheduleType_Axelera::is(map->schedule_type(), Level::Core) || !is_program(*map)) {
        return nullptr;
    }
    return map;
}

/// The scalars @p block reads as symbols: in the elements its memlets address and its library nodes' parameters.
std::set<std::string> symbol_reads(structured_control_flow::Block& block) {
    std::set<std::string> names;
    for (auto& memlet : block.dataflow().edges()) {
        for (auto& index : memlet.subset()) {
            for (auto& symbol : SymEngine::free_symbols(*index)) {
                names.insert(SymEngine::rcp_static_cast<const SymEngine::Symbol>(symbol)->get_name());
            }
        }
    }
    for (auto* library : block.dataflow().library_nodes()) {
        for (auto& symbol : library->symbols()) {
            names.insert(symbol->get_name());
        }
    }
    return names;
}

/// Containers the blocks under @p node read, as data or as symbols (`x[idx]` reads idx), and write.
void accesses(structured_control_flow::ControlFlowNode& node, std::set<std::string>& reads, std::set<std::string>& writes) {
    visitor::for_each_block(node, [&](structured_control_flow::Block& block) {
        for (auto* access : block.dataflow().data_nodes()) {
            if (block.dataflow().out_degree(*access) > 0) {
                reads.insert(access->data());
            }
            if (block.dataflow().in_degree(*access) > 0) {
                writes.insert(access->data());
            }
        }
        reads.merge(symbol_reads(block));
    });
}

/// Whether a block under @p node accesses @p container.
bool touches(structured_control_flow::ControlFlowNode& node, const std::string& container) {
    std::set<std::string> reads, writes;
    accesses(node, reads, writes);
    return reads.contains(container) || writes.contains(container);
}

} // namespace docc::target::axelera::analysis
