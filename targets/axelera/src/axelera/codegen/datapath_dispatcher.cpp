#include "docc/target/axelera/codegen/datapath_dispatcher.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <map>
#include <ranges>
#include <set>

#include <sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h>
#include <sdfg/symbolic/polynomials.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/visitor/for_each.h>

#include "docc/target/axelera/analysis/datapath_nest.h"
#include "docc/target/axelera/analysis/declarations.h"
#include "docc/target/axelera/analysis/programs.h"
#include "docc/target/axelera/analysis/row_program.h"
#include "docc/target/axelera/codegen/datapath.h"
#include "docc/target/axelera/codegen/language_extension.h"
#include "docc/target/axelera/legality/legality.h"
#include "docc/target/axelera/legality/unsupported.h"
#include "docc/target/axelera/machine.h"
#include "docc/target/axelera/plugin.h"

namespace docc::target::axelera::codegen {

using namespace sdfg;

namespace {


AxScriptLanguageExtension& axscript(sdfg::codegen::LanguageExtension& language_extension) {
    auto lang = dynamic_cast<AxScriptLanguageExtension*>(&language_extension);
    if (!lang) {
        throw std::runtime_error("AXELERA loops require the axscript codegen, not " + language_extension.language());
    }
    return *lang;
}

structured_control_flow::StructuredLoop* only_child_loop(structured_control_flow::StructuredLoop& loop, Level level) {
    if (loop.root().size() != 1) {
        return nullptr;
    }
    auto child = dynamic_cast<structured_control_flow::StructuredLoop*>(&loop.root().at(0));
    return child && ScheduleType_Axelera::is(child->schedule_type(), level) ? child : nullptr;
}

std::string join_cores(int64_t cores) {
    std::string result;
    for (int64_t c = 0; c < cores; ++c) {
        result += (c > 0 ? ", " : "") + std::to_string(c);
    }
    return result;
}

/// A Stream loop over PWORDs whose body is one Lane loop, with the element offset of its first PWORD resolved, and
/// the Row loop around it if the datapath walks rows, its counter standing for rows from @ref first_row on. A
/// reduction per column folds @ref folds rows from @ref first_fold on by its own counter @ref fold.
struct PwordLoop {
    sdfg::symbolic::Symbol block;
    int64_t count;
    sdfg::symbolic::Expression first_element;
    structured_control_flow::StructuredLoop* lanes;
    sdfg::symbolic::Symbol row = SymEngine::null;
    int64_t rows = 0;
    sdfg::symbolic::Expression first_row = sdfg::symbolic::zero();
    sdfg::symbolic::Symbol fold = SymEngine::null;
    int64_t folds = 0;
    sdfg::symbolic::Expression first_fold = sdfg::symbolic::zero();
    /// Lanes computed from `first_element` on, if the last PWORD is partial (see ScheduleType_Axelera::valid_lanes);
    /// 0 if all are.
    int64_t valid = 0;
};

PwordLoop pword_loop(structured_control_flow::StructuredLoop& stream_loop, const sdfg::symbolic::Expression& first_element) {
    auto block = stream_loop.indvar();
    auto count = stream_loop.num_iterations();
    auto lanes = only_child_loop(stream_loop, Level::Lane);
    // A partial loop's last lane tile is shorter, which its datapath runs whole.
    auto valid = ScheduleType_Axelera::valid_lanes(stream_loop.schedule_type());
    if (valid) {
        count = sdfg::symbolic::integer((*valid + PWORD_LANES - 1) / PWORD_LANES);
    }
    if (sdfg::symbolic::constant(stream_loop.stride()) != PWORD_LANES || !sdfg::symbolic::constant(count) || !lanes ||
        !sdfg::symbolic::eq(lanes->init(), block) || sdfg::symbolic::constant(lanes->stride()) != 1 ||
        (!valid && sdfg::symbolic::constant(lanes->num_iterations()) != PWORD_LANES)) {
        legality::unsupported("a datapath loop that is not a whole number of PWORDs around one lane loop");
    }
    PwordLoop loop{block, *sdfg::symbolic::constant(count), first_element, lanes};
    loop.valid = valid.value_or(0);
    return loop;
}

/// Lanes of the last PWORD of @p loop that are computed, PWORD_LANES if all are.
int64_t last_pword_lanes(const PwordLoop& loop) {
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    return loop.valid == 0 ? lanes : loop.valid - (loop.count - 1) * lanes;
}

/// @p plan, whose result then goes into a reduction combining with @p combine, with the lanes from @p valid on set to
/// the combination's identity, whatever they computed: a partial PWORD's padding. The DPU has no select, so the
/// result is clamped per lane between bounds, which leave the valid lanes' values alone.
codegen::DatapathPlan masked(const codegen::DatapathPlan& plan, codegen::DpuOp combine, int64_t valid) {
    auto result = plan;
    auto infinity = std::numeric_limits<double>::infinity();
    auto bound = [&](double inside, double outside) {
        std::vector<double> lanes(PWORD_LANES, outside);
        std::fill(lanes.begin(), lanes.begin() + valid, inside);
        auto reg = result.num_registers++;
        result.program.push_back({.destination = reg, .table = lanes});
        return reg;
    };
    auto apply = [&](codegen::DpuOp op, size_t bound) {
        auto reg = result.num_registers++;
        result.program.push_back({.destination = reg, .op = op, .operands = {result.result, bound}});
        result.result = reg;
    };
    switch (combine) {
        case codegen::DpuOp::Add:
            apply(codegen::DpuOp::Max, bound(-infinity, 0.0));
            apply(codegen::DpuOp::Min, bound(infinity, 0.0));
            break;
        case codegen::DpuOp::Max:
            apply(codegen::DpuOp::Min, bound(infinity, -infinity));
            break;
        case codegen::DpuOp::Min:
            apply(codegen::DpuOp::Max, bound(-infinity, infinity));
            break;
        default:
            legality::unsupported("a reduction of a partial PWORD by this operation");
    }
    return result;
}

/// The rows a Row loop walks from @p first_row on, around the Stream loop @p stream_loop.
PwordLoop row_pword_loop(
    structured_control_flow::StructuredLoop& row_loop,
    structured_control_flow::StructuredLoop* stream_loop,
    const sdfg::symbolic::Expression& first_row
) {
    if (sdfg::symbolic::constant(row_loop.stride()) != 1 || !sdfg::symbolic::constant(row_loop.num_iterations()) || !stream_loop ||
        !ScheduleType_Axelera::is(stream_loop->schedule_type(), Level::Stream) ||
        sdfg::symbolic::constant(stream_loop->init()) != 0) {
        legality::unsupported("a row loop that does not count rows in unit steps around one datapath loop");
    }
    auto loop = pword_loop(*stream_loop, stream_loop->init());
    loop.row = row_loop.indvar();
    loop.rows = *sdfg::symbolic::constant(row_loop.num_iterations());
    loop.first_row = first_row;
    return loop;
}

/// @p index with the row and fold counters standing for rows from the loop's first ones on, as AxScript counts them
/// from 0.
sdfg::symbolic::Expression located(const PwordLoop& loop, sdfg::symbolic::Expression index) {
    if (!loop.row.is_null()) {
        index = sdfg::symbolic::subs(index, loop.row, sdfg::symbolic::add(loop.first_row, loop.row));
    }
    if (!loop.fold.is_null()) {
        index = sdfg::symbolic::subs(index, loop.fold, sdfg::symbolic::add(loop.first_fold, loop.fold));
    }
    return index;
}


/// The PWORD a stream accesses as `step * block + offset` in the iteration of the loop's block variable.
std::pair<int64_t, sdfg::symbolic::Expression> pword_index(const PwordLoop& loop, const codegen::DatapathStream& access) {
    auto pwords = sdfg::symbolic::integer(PWORD_LANES);
    auto element_offset = sdfg::symbolic::add(loop.first_element, sdfg::symbolic::mul(pwords, loop.block));
    auto first = sdfg::symbolic::
        subs(sdfg::symbolic::subs(located(loop, access.index), loop.lanes->indvar(), loop.block), loop.block, element_offset);
    auto index = sdfg::symbolic::expand(SymEngine::div(first, pwords));
    auto decomposed = sdfg::symbolic::affine_decomposition(index, loop.block, true);
    auto step = sdfg::symbolic::constant(decomposed.coeff);
    if (!step || !sdfg::symbolic::is_integer_affine(decomposed.offset)) {
        legality::unsupported(
            "access " + access.container + "[" + access.index->__str__() + "], which is not PWORD-aligned,"
        );
    }
    return {*step, sdfg::symbolic::expand(decomposed.offset)};
}

/// @p pword split into the row and the PWORD within the row of a matrix buffer of @p row_pwords PWORDs per row: terms
/// whose coefficient @p row_pwords divides select rows, the others PWORDs.
std::pair<sdfg::symbolic::Expression, sdfg::symbolic::Expression> matrix_index(const sdfg::symbolic::Expression& pword, int64_t row_pwords) {
    auto index = math::tensor::TensorLayout::
                     partition_offset_into_dimensions(pword, {sdfg::symbolic::integer(row_pwords), sdfg::symbolic::one()})
                         .value();
    return {index[0], index[1]};
}

/// The PWORDs of a datapath loop as AxScript iterates them: one flat grid, rows of a matrix buffer's PWORDs when
/// the datapath touches one, since matrix buffers take a (row, PWORD) index, or the rows the datapath walks itself.
struct PwordGrid {
    const PwordLoop& loop;
    int64_t row_pwords = 0;
    /// Whether the loop walks part of one row of its matrices, as a core's share of a row does.
    bool within_rows = false;
    /// Whether every array the datapath streams holds results per row: it runs over their PWORDs.
    bool over_row_results = false;

    std::string row() const {
        return loop.rows != 0 ? loop.row->get_name() : loop.block->get_name() + "_row";
    }

    std::string column() const {
        return loop.rows != 0 ? loop.block->get_name() : loop.block->get_name() + "_col";
    }

    std::string header(const std::string& kind) const {
        if (loop.rows != 0) {
            return "for " + row() + ", " + column() + " in A." + kind + "(" + std::to_string(loop.rows) + ", " +
                   std::to_string(loop.count) + "):";
        }
        if (row_pwords == 0) {
            return "for " + loop.block->get_name() + " in A." + kind + "(" + std::to_string(loop.count) + "):";
        }
        return "for " + row() + ", " + column() + " in A." + kind + "(" + std::to_string(loop.count / row_pwords) +
               ", " + std::to_string(row_pwords) + "):";
    }

    std::string access(AxScriptLanguageExtension& lang, const codegen::DatapathStream& unbound) const {
        auto stream = unbound;
        stream.index = lang.bound(unbound.index);
        // The index is bound once here; printing it must not bind the counters again.
        struct Unbound {
            AxScriptLanguageExtension& lang;
            sdfg::symbolic::ExpressionMapping bindings;
            ~Unbound() {
                lang.set_bindings(bindings);
            }
        } unbound_lang{lang, lang.bindings()};
        lang.set_bindings({});
        return access_bound(lang, stream);
    }

    std::string access_bound(AxScriptLanguageExtension& lang, const codegen::DatapathStream& stream) const {
        auto name = lang.buffer_name(stream.container);
        bool shared = !sdfg::symbolic::uses(stream.index, loop.lanes->indvar());
        if (shared && !lang.is_row_results(stream.container)) {
            legality::unsupported(
                "reading one element of " + stream.container + ", which no reduction per row stores, in all lanes"
            );
        }
        // Read across lanes, results per row are a PWORD per element: only a datapath over those PWORDs reads them
        // so (see spread_over_row_results), at elements whose lanes count within one PWORD.
        if (!shared && lang.is_row_results(stream.container) && !over_row_results) {
            legality::unsupported("reading the results per row in " + stream.container + " across lanes");
        }
        // A reduction per row stores each result as a PWORD of its own.
        if (shared) {
            return name + "[" + lang.expression(located(loop, stream.index)) + "]";
        }
        auto [step, offset] = pword_index(loop, stream);
        auto pword = [&](const sdfg::symbolic::Expression& block) {
            return sdfg::symbolic::expand(sdfg::symbolic::add(sdfg::symbolic::mul(sdfg::symbolic::integer(step), block), offset));
        };
        auto matrix = lang.matrix_pwords(stream.container);
        if (loop.rows != 0 || !loop.fold.is_null() || within_rows) {
            if (matrix == 0) {
                return name + "[" + lang.expression(pword(loop.block)) + "]";
            }
            auto [matrix_row, matrix_column] = matrix_index(offset, matrix);
            if (step != 1 || loop.count > matrix || !sdfg::symbolic::is_integer_affine(matrix_row)) {
                legality::unsupported("access to " + stream.container + " other than along whole rows");
            }
            if (within_rows) {
                auto column = sdfg::symbolic::expand(matrix_column);
                if (!SymEngine::is_a<SymEngine::Integer>(*column) ||
                    SymEngine::down_cast<const SymEngine::Integer&>(*column).as_int() + loop.count > matrix) {
                    legality::unsupported("access to " + stream.container + " across the end of a row");
                }
            }
            return name + "[" + lang.expression(matrix_row) + ", " +
                   lang.expression(sdfg::symbolic::add(matrix_column, loop.block)) + "]";
        }
        if (row_pwords == 0) {
            return name + "[" + lang.expression(pword(loop.block)) + "]";
        }
        auto row_symbol = sdfg::symbolic::symbol(row());
        auto column_symbol = sdfg::symbolic::symbol(column());
        if (matrix == 0) {
            auto block = sdfg::symbolic::add(sdfg::symbolic::mul(sdfg::symbolic::integer(row_pwords), row_symbol), column_symbol);
            return name + "[" + lang.expression(pword(block)) + "]";
        }
        auto [first_row, first_column] = matrix_index(offset, matrix);
        if (step != 1 || !sdfg::symbolic::is_integer_affine(first_row) || !sdfg::symbolic::eq(first_column, sdfg::symbolic::zero())) {
            legality::unsupported("access to " + stream.container + " other than along whole rows");
        }
        return name + "[" + lang.expression(sdfg::symbolic::add(first_row, row_symbol)) + ", " + column() + "]";
    }
};

PwordGrid pword_grid(AxScriptLanguageExtension& lang, const PwordLoop& loop, const codegen::DatapathPlan& plan) {
    PwordGrid grid{loop};
    if (loop.rows != 0 || !loop.fold.is_null()) {
        return grid;
    }
    auto streams = plan.inputs;
    if (plan.output) {
        streams.push_back(*plan.output);
    }
    grid.over_row_results = !streams.empty() && std::ranges::all_of(streams, [&](auto& stream) {
        return lang.is_row_results(stream.container);
    });
    for (auto& stream : streams) {
        auto matrix = lang.matrix_pwords(stream.container);
        if (matrix == 0) {
            continue;
        }
        if (loop.count < matrix) {
            // Part of a row; each access checks that it stays within one.
            grid.within_rows = true;
            continue;
        }
        if ((grid.row_pwords != 0 && grid.row_pwords != matrix) || loop.count % matrix != 0) {
            legality::unsupported("a datapath over matrices of different row lengths or partial rows");
        }
        grid.row_pwords = matrix;
    }
    if (grid.within_rows) {
        grid.row_pwords = 0;
    }
    return grid;
}

/// Names of one datapath's streams and register file.
struct DatapathNames {
    std::string id;
    bool multiplexed = false;

    std::string input(size_t k) const {
        return "s" + id + "_" + std::to_string(multiplexed ? 0 : k);
    }
    std::string output() const {
        return "s" + id + "_out";
    }
    std::string registers() const {
        return "r" + id;
    }
    std::string reg(size_t r) const {
        return registers() + "[" + std::to_string(r) + "]";
    }
};

std::string quoted(const std::string& text) {
    return "\"" + text + "\"";
}

/// Declares the streams of a datapath: one per input, of the elements it streams, and the output stream.
void declare_streams(
    AxScriptLanguageExtension& lang,
    sdfg::codegen::PrettyPrinter& out,
    const DatapathNames& names,
    const std::vector<codegen::DatapathStream>& inputs,
    types::PrimitiveType output = types::PrimitiveType::Float
) {
    for (size_t k = 0; k < (names.multiplexed ? 1 : inputs.size()); ++k) {
        out << names.input(k) << " = A.decl_stream(" << quoted(lang.vector_type(inputs[k].element)) << ")" << std::endl;
    }
    out << names.output() << " = A.decl_stream(" << quoted(lang.vector_type(output)) << ")" << std::endl;
}

void emit_program(
    AxScriptLanguageExtension& lang,
    sdfg::codegen::PrettyPrinter& out,
    const DatapathNames& names,
    const codegen::DatapathPlan& plan,
    const std::vector<bool>& selected = {},
    bool select = true
) {
    for (size_t i = 0; i < plan.program.size(); ++i) {
        auto& instruction = plan.program[i];
        if (!selected.empty() && selected[i] != select) {
            continue;
        }
        std::vector<std::string> operands;
        for (auto operand : instruction.operands) {
            operands.push_back(names.reg(operand));
        }
        auto input = instruction.input_stream ? names.input(*instruction.input_stream) : "";
        out << names.reg(instruction.destination) << " = " << lang.dpu_instruction(instruction, input, operands)
            << std::endl;
    }
}

/// Whether @p stream reads one value per row of the rows @p loop walks, the same for all of the row's PWORDs.
bool per_row(const PwordLoop& loop, const codegen::DatapathStream& stream) {
    return loop.rows != 0 && !sdfg::symbolic::uses(stream.index, loop.lanes->indvar()) &&
           !sdfg::symbolic::uses(stream.index, loop.block);
}

/// Per instruction of @p plan, whether it computes the same for all PWORDs of a row of @p loop: it loads a constant,
/// a table, a uniform or a value per row, or computes from such instructions only. Empty unless every register is
/// written once, so that the row's instructions can run before its PWORDs'.
std::vector<bool> row_invariant(const PwordLoop& loop, const codegen::DatapathPlan& plan) {
    std::vector<bool> invariant_register(plan.num_registers, false);
    std::vector<bool> written(plan.num_registers, false);
    std::vector<bool> invariant;
    for (auto& instruction : plan.program) {
        if (written.at(instruction.destination)) {
            return {};
        }
        written[instruction.destination] = true;
        bool row = instruction.constant || !instruction.table.empty() || instruction.uniform;
        if (instruction.input_stream) {
            row = per_row(loop, plan.inputs.at(*instruction.input_stream));
        } else if (instruction.computes()) {
            row = std::ranges::all_of(instruction.operands, [&](size_t operand) {
                return invariant_register.at(operand);
            });
        }
        invariant_register[instruction.destination] = row;
        invariant.push_back(row);
    }
    // alto's register allocation fails on programs that keep many constants and tables live ("LUT destination is the
    // same as the source"), so a load that the PWORDs' instructions use stays among them, right before its use, and
    // so does what the row computes from it.
    std::vector<size_t> producer(plan.num_registers);
    for (size_t i = 0; i < plan.program.size(); ++i) {
        producer[plan.program[i].destination] = i;
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = 0; i < plan.program.size(); ++i) {
            auto& instruction = plan.program[i];
            for (auto operand : instruction.operands) {
                auto& source = plan.program[producer[operand]];
                bool load = source.constant || !source.table.empty() || source.uniform;
                if (invariant[producer[operand]] && (load && !invariant[i])) {
                    invariant[producer[operand]] = false;
                    changed = true;
                }
                if (invariant[i] && !invariant[producer[operand]]) {
                    invariant[i] = false;
                    changed = true;
                }
            }
        }
    }
    return invariant;
}

void emit_map_datapath(
    AxScriptLanguageExtension& lang,
    sdfg::codegen::PrettyPrinter& out,
    const StructuredSDFG& sdfg,
    const PwordLoop& loop,
    bool whole_tile = false,
    const std::string& input_order = ""
) {
    if (!input_order.empty() && !whole_tile) {
        legality::unsupported("multiplexed inputs outside a whole-tile datapath");
    }
    auto plan = codegen::plan_datapath(
        sdfg,
        loop.lanes->root(),
        lang.generation(),
        "",
        input_order.empty() ? DATAPATH_IFDS : std::numeric_limits<size_t>::max()
    );
    auto grid = pword_grid(lang, loop, plan);
    if (loop.valid != 0) {
        // The ODR stores the last PWORD whole: its padding must lie past the end of the output.
        auto first = sdfg::symbolic::expand(sdfg::symbolic::subs(plan.output->index, loop.lanes->indvar(), loop.first_element));
        // Counters of loops around that run once, such as a block loop over one core, are their start.
        for (auto* node : structured_control_flow::ControlFlowNode::parent_chain(*loop.lanes)) {
            auto* outer = dynamic_cast<const structured_control_flow::StructuredLoop*>(node);
            auto once = outer ? sdfg::symbolic::constant(sdfg::symbolic::expand(outer->num_iterations())) : std::nullopt;
            if (once == 1) {
                first = sdfg::symbolic::expand(sdfg::symbolic::subs(first, outer->indvar(), outer->init()));
            }
        }
        auto elements = lang.elements(plan.output->container);
        auto declared = analysis::declaration(sdfg, plan.output->container);
        // A tile in L1 holds whole PWORDs past its elements, as many as it declares.
        if (auto* array = dynamic_cast<const types::Array*>(&*declared);
            !elements && array && declared->storage_type() == StorageType_L1() &&
            !dynamic_cast<const types::Array*>(&array->element_type())) {
            elements = sdfg::symbolic::constant(sdfg::symbolic::expand(array->num_elements()));
        }
        // A row of an L1 buffer whose rows hold whole PWORDs past it takes it in its own padding.
        bool in_row = false;
        if (!loop.row.is_null() && declared->storage_type() == StorageType_L1()) {
            auto strides = element_strides(*declared);
            auto row = strides.size() >= 2 ? strides[strides.size() - 2] : 0;
            // Where in its row the first row's PWORDs start: terms stepping over whole rows, as planes do, drop out.
            std::optional<int64_t> at = 0;
            for (auto& term : sdfg::symbolic::summands(sdfg::symbolic::expand(sdfg::symbolic::subs(first, loop.row, sdfg::symbolic::zero()))
                 )) {
                if (auto value = sdfg::symbolic::constant(term)) {
                    *at += *value;
                } else if (row <= 0 || sdfg::symbolic::integer_coefficient(term) % row != 0) {
                    at.reset();
                    break;
                }
            }
            auto lanes = static_cast<int64_t>(PWORD_LANES);
            in_row = at && row % lanes == 0 && row > 0 && sdfg::symbolic::uses(first, loop.row) &&
                     *at % row + (loop.valid + lanes - 1) / lanes * lanes <= row;
            // The lanes past the valid ones are padding only if no tile copy moves them and no other loop writes the
            // buffer: then nothing holds a value there.
            if (in_row) {
                auto end = *at % row + loop.valid;
                size_t writers = 0;
                visitor::for_each_block(const_cast<StructuredSDFG&>(sdfg).root(), [&](structured_control_flow::Block& block) {
                    for (auto* node : block.dataflow().library_nodes()) {
                        auto* copy = dynamic_cast<const sdfg::tiles::TileCopyNode*>(node);
                        if (!copy || analysis::operand(block, *copy, copy->direction() == sdfg::tiles::CopyDirection::In
                                                                         ? "_dst"
                                                                         : "_src") != plan.output->container) {
                            continue;
                        }
                        auto& local = copy->plan().dst;
                        auto offset = sdfg::symbolic::constant(sdfg::symbolic::expand(local.offset()));
                        auto width = sdfg::symbolic::constant(local.get_dim(local.dims() - 1));
                        in_row &= offset && width && *offset % row + *width <= end;
                    }
                    for (auto& memlet : block.dataflow().edges()) {
                        auto* access = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
                        if (access && access->data() == plan.output->container &&
                            !dynamic_cast<const data_flow::LibraryNode*>(&memlet.src())) {
                            ++writers;
                            break;
                        }
                    }
                });
                in_row &= writers == 1;
            }
        }
        if (!in_row &&
            (!sdfg::symbolic::constant(first) || !elements || *sdfg::symbolic::constant(first) + loop.valid != *elements)) {
            legality::unsupported(
                "storing a partial PWORD to " + plan.output->container + " (from " + first->__str__() + ", " +
                std::to_string(loop.valid) + " lanes, " + (elements ? std::to_string(*elements) : "unknown") +
                " elements) other than at the end of its elements"
            );
        }
    }
    DatapathNames names{std::to_string(lang.next_datapath()), !input_order.empty()};
    auto result = names.reg(plan.result);
    if (plan.output->element != types::PrimitiveType::Float) {
        result = "A.cast(" + result + ", " + quoted(lang.vector_type(plan.output->element)) + ")";
    }
    // alto requires a datapath to stream an input, which a fill (`x[0, :] = c`) has none of: its first load of a
    // constant, table or uniform streams that PWORD instead, the same in every iteration, which computes the same.
    if (plan.inputs.empty()) {
        auto fed = plan;
        std::string source;
        for (auto& instruction : fed.program) {
            if (instruction.constant) {
                source = lang.constant_buffer(*instruction.constant);
            } else if (!instruction.table.empty()) {
                source = lang.lane_buffer(instruction.table);
            } else if (instruction.uniform) {
                source = lang.buffer_name(*instruction.uniform);
            } else {
                continue;
            }
            instruction.constant.reset();
            instruction.table.clear();
            instruction.uniform.reset();
            instruction.input_stream = 0;
            break;
        }
        if (source.empty()) {
            legality::unsupported("a datapath that loads no value");
        }
        out << grid.header("grid") << std::endl;
        out.changeIndent(+4);
        out << "with A.Datapath():" << std::endl;
        out.changeIndent(+4);
        out << names.input(0) << " = A.decl_stream(" << quoted(lang.vector_type(types::PrimitiveType::Float)) << ")"
            << std::endl;
        out << names.output() << " = A.decl_stream(" << quoted(lang.vector_type(plan.output->element)) << ")"
            << std::endl;
        out << "with A.IFD(num=0):" << std::endl;
        out << "    " << names.input(0) << ".push(" << source << "[0])" << std::endl;
        out << "with A.DPU():" << std::endl;
        out.changeIndent(+4);
        out << names.registers() << " = A.array(" << quoted(AxScriptLanguageExtension::dpu_type())
            << ", size=" << fed.num_registers << ")" << std::endl;
        emit_program(lang, out, names, fed);
        out << names.output() << ".push(" << result << ")" << std::endl;
        out.changeIndent(-4);
        out << "with A.ODR():" << std::endl;
        out << "    " << grid.access(lang, *plan.output) << " = " << names.output() << ".pop()" << std::endl;
        out.changeIndent(-8);
        return;
    }
    if (whole_tile) {
        std::string input_access;
        auto neighbor = loop.block->get_name() + "_input";
        if (names.multiplexed) {
            if (loop.rows == 0 || !loop.fold.is_null() || plan.inputs.empty() ||
                !sdfg::symbolic::eq(loop.first_row, sdfg::symbolic::zero()) ||
                (input_order != "interleaved" && input_order != "stacked")) {
                legality::unsupported("a multiplexed datapath without a from-zero rectangular input layout");
            }
            auto elements = loop.count * static_cast<int64_t>(PWORD_LANES);
            auto inputs = static_cast<int64_t>(plan.inputs.size());
            auto packed_stride = input_order == "interleaved" ? inputs * elements : elements;
            for (size_t k = 0; k < plan.inputs.size(); ++k) {
                auto row = input_order == "interleaved" ? sdfg::symbolic::Expression(loop.row)
                                                        : sdfg::symbolic::add(loop.row, sdfg::symbolic::integer(k * loop.rows));
                auto column = input_order == "interleaved"
                                  ? sdfg::symbolic::add(loop.lanes->indvar(), sdfg::symbolic::integer(k * elements))
                                  : sdfg::symbolic::Expression(loop.lanes->indvar());
                auto expected =
                    sdfg::symbolic::expand(sdfg::symbolic::add(sdfg::symbolic::mul(sdfg::symbolic::integer(packed_stride), row), column));
                if (plan.inputs[k].container != plan.inputs.front().container ||
                    plan.inputs[k].element != plan.inputs.front().element ||
                    !sdfg::symbolic::eq(plan.inputs[k].index, expected)) {
                    legality::unsupported("a multiplexed input whose accesses do not follow its declared order");
                }
            }
            if (lang.matrix_pwords(plan.inputs.front().container) !=
                packed_stride / static_cast<int64_t>(PWORD_LANES)) {
                legality::unsupported("a multiplexed input with an incompatible physical row length");
            }
            input_access =
                lang.buffer_name(plan.inputs.front().container) + "[" +
                (input_order == "interleaved"
                     ? grid.row() + ", " + neighbor + " * " + std::to_string(loop.count) + " + " + grid.column()
                     : neighbor + " * " + std::to_string(loop.rows) + " + " + grid.row() + ", " + grid.column()) +
                "]";
        }
        out << "with A.Datapath():" << std::endl;
        out.changeIndent(+4);
        declare_streams(lang, out, names, plan.inputs, plan.output->element);
        for (size_t k = 0; k < (names.multiplexed ? 1 : plan.inputs.size()); ++k) {
            out << "with A.IFD(num=" << k << "):" << std::endl;
            out.changeIndent(+4);
            if (names.multiplexed) {
                out << "for " << grid.row() << ", " << grid.column() << ", " << neighbor << " in A.grid(" << loop.rows
                    << ", " << loop.count << ", " << plan.inputs.size() << "):" << std::endl;
            } else {
                out << grid.header("grid") << std::endl;
            }
            out.changeIndent(+4);
            out << names.input(k) << ".push(" << (names.multiplexed ? input_access : grid.access(lang, plan.inputs[k]))
                << ")" << std::endl;
            out.changeIndent(-8);
        }
        out << "with A.DPU():" << std::endl;
        out.changeIndent(+4);
        out << names.registers() << " = A.array(" << quoted(AxScriptLanguageExtension::dpu_type())
            << ", size=" << plan.num_registers << ")" << std::endl;
        out << grid.header("grid") << std::endl;
        out.changeIndent(+4);
        emit_program(lang, out, names, plan);
        out << names.output() << ".push(" << result << ")" << std::endl;
        out.changeIndent(-8);
        out << "with A.ODR():" << std::endl;
        out.changeIndent(+4);
        out << grid.header("grid") << std::endl;
        out.changeIndent(+4);
        out << grid.access(lang, *plan.output) << " = " << names.output() << ".pop()" << std::endl;
        out.changeIndent(-12);
        return;
    }

    // A datapath walking rows runs one datapath per row, rather than per PWORD: a dependent DPU instruction costs
    // about 2.7 cycles per PWORD, so what is the same for the whole row, such as the reciprocal of a row's scale, runs
    // once before the row's PWORDs, and the row's values stream in once.
    auto invariant = loop.rows != 0 ? row_invariant(loop, plan) : std::vector<bool>{};
    if (!invariant.empty()) {
        auto columns = "for " + grid.column() + " in A.serial(" + std::to_string(loop.count) + "):";
        out << "for " << grid.row() << " in A.grid(" << loop.rows << "):" << std::endl;
        out.changeIndent(+4);
        out << "with A.Datapath():" << std::endl;
        out.changeIndent(+4);
        declare_streams(lang, out, names, plan.inputs, plan.output->element);
        for (size_t k = 0; k < plan.inputs.size(); ++k) {
            out << "with A.IFD(num=" << k << "):" << std::endl;
            out.changeIndent(+4);
            bool once = per_row(loop, plan.inputs[k]);
            if (!once) {
                out << columns << std::endl;
                out.changeIndent(+4);
            }
            out << names.input(k) << ".push(" << grid.access(lang, plan.inputs[k]) << ")" << std::endl;
            out.changeIndent(once ? -4 : -8);
        }
        out << "with A.DPU():" << std::endl;
        out.changeIndent(+4);
        out << names.registers() << " = A.array(" << quoted(AxScriptLanguageExtension::dpu_type())
            << ", size=" << plan.num_registers << ")" << std::endl;
        emit_program(lang, out, names, plan, invariant, true);
        out << columns << std::endl;
        out.changeIndent(+4);
        emit_program(lang, out, names, plan, invariant, false);
        out << names.output() << ".push(" << result << ")" << std::endl;
        out.changeIndent(-8);
        out << "with A.ODR():" << std::endl;
        out.changeIndent(+4);
        out << columns << std::endl;
        out.changeIndent(+4);
        out << grid.access(lang, *plan.output) << " = " << names.output() << ".pop()" << std::endl;
        out.changeIndent(-16);
        return;
    }

    out << grid.header("grid") << std::endl;
    out.changeIndent(+4);
    out << "with A.Datapath():" << std::endl;
    out.changeIndent(+4);
    declare_streams(lang, out, names, plan.inputs, plan.output->element);
    for (size_t k = 0; k < plan.inputs.size(); ++k) {
        out << "with A.IFD(num=" << k << "):" << std::endl;
        out.changeIndent(+4);
        out << names.input(k) << ".push(" << grid.access(lang, plan.inputs[k]) << ")" << std::endl;
        out.changeIndent(-4);
    }
    out << "with A.DPU():" << std::endl;
    out.changeIndent(+4);
    out << names.registers() << " = A.array(" << quoted(AxScriptLanguageExtension::dpu_type())
        << ", size=" << plan.num_registers << ")" << std::endl;
    emit_program(lang, out, names, plan);
    out << names.output() << ".push(" << result << ")" << std::endl;
    out.changeIndent(-4);
    out << "with A.ODR():" << std::endl;
    out.changeIndent(+4);
    out << grid.access(lang, *plan.output) << " = " << names.output() << ".pop()" << std::endl;
    out.changeIndent(-12);
}

/// Registers after the folding ones that the epilogue of @p kernel takes in a datapath storing its result if @p finish.
size_t epilogue_registers(const codegen::ReductionKernel& kernel, bool finish) {
    return finish && !kernel.epilogue.program.empty() ? kernel.epilogue.num_registers - 1 : 0;
}

/// Pushes the reduced value in register @p value, first computing the stored value from it if @p finish, in
/// registers from @p base on.
void push_result(
    AxScriptLanguageExtension& lang,
    sdfg::codegen::PrettyPrinter& out,
    const DatapathNames& names,
    const codegen::ReductionKernel& kernel,
    size_t value,
    size_t base,
    bool finish
) {
    auto result = value;
    if (epilogue_registers(kernel, finish) > 0) {
        auto at = [&](size_t reg) {
            return reg == 0 ? value : base + reg - 1;
        };
        codegen::DatapathPlan epilogue;
        for (auto instruction : kernel.epilogue.program) {
            instruction.destination = at(instruction.destination);
            for (auto& operand : instruction.operands) {
                operand = at(operand);
            }
            epilogue.program.push_back(instruction);
        }
        emit_program(lang, out, names, epilogue);
        result = at(kernel.epilogue.result);
    }
    out << names.output() << ".push(" << names.reg(result) << ")" << std::endl;
}

/// One datapath folding all PWORDs of the loop into a DPU register, optionally reducing its lanes, stored to @p store
/// after the reduction's epilogue if it stores the final result (@p finish). A reduction per column folds the rows
/// of its PWORD instead.
void emit_reduction_datapath(
    AxScriptLanguageExtension& lang,
    sdfg::codegen::PrettyPrinter& out,
    const StructuredSDFG& sdfg,
    const PwordLoop& loop,
    const codegen::ReductionKernel& kernel,
    bool reduce_lanes,
    bool finish,
    const std::string& store
) {
    auto* body = &loop.lanes->root();
    if (!loop.fold.is_null()) {
        body = &analysis::nested_reduction(static_cast<structured_control_flow::Map&>(*loop.lanes))->root();
    }
    auto plan = codegen::plan_datapath(sdfg, *body, lang.generation(), kernel.accumulator);
    auto grid = pword_grid(lang, loop, plan);
    DatapathNames names{std::to_string(lang.next_datapath())};
    bool folds_rows = !loop.fold.is_null();
    // The last PWORD of a partial loop is masked to the identity past its valid lanes.
    bool partial = loop.valid != 0 && !folds_rows;
    auto last = partial ? masked(plan, kernel.combine, last_pword_lanes(loop)) : plan;
    auto accumulator = last.num_registers;
    auto walk = folds_rows ? loop.fold->get_name() : loop.block->get_name();
    auto steps = folds_rows ? loop.folds : loop.count;

    out << "with A.Datapath():" << std::endl;
    out.changeIndent(+4);
    declare_streams(lang, out, names, plan.inputs);
    for (size_t k = 0; k < plan.inputs.size(); ++k) {
        out << "with A.IFD(num=" << k << "):" << std::endl;
        out.changeIndent(+4);
        // A matrix buffer is fed row by row.
        if (grid.row_pwords == 0) {
            out << "for " << walk << " in A.serial(" << steps << "):" << std::endl;
        } else {
            out << "for " << grid.row() << " in A.serial(" << loop.count / grid.row_pwords << "):" << std::endl;
            out << "    for " << grid.column() << " in A.serial(" << grid.row_pwords << "):" << std::endl;
            out.changeIndent(+4);
        }
        out << "    " << names.input(k) << ".push(" << grid.access(lang, plan.inputs[k]) << ")" << std::endl;
        out.changeIndent(grid.row_pwords == 0 ? -4 : -8);
    }

    out << "with A.DPU():" << std::endl;
    out.changeIndent(+4);
    out << names.registers() << " = A.array(" << quoted(AxScriptLanguageExtension::dpu_type())
        << ", size=" << accumulator + 1 + epilogue_registers(kernel, finish) << ")" << std::endl;
    // There are no float18 literals to start from the identity, so the first PWORD seeds the accumulator.
    emit_program(lang, out, names, steps == 1 ? last : plan);
    out << names.reg(accumulator) << " = " << names.reg(steps == 1 ? last.result : plan.result) << std::endl;
    auto folded = partial ? steps - 2 : steps - 1;
    if (folded > 0) {
        out << "for " << walk << " in A.serial(" << folded << "):" << std::endl;
        out.changeIndent(+4);
        emit_program(lang, out, names, plan);
        out << names.reg(accumulator) << " = "
            << lang.dpu_operation(kernel.combine, {names.reg(accumulator), names.reg(plan.result)}) << std::endl;
        out.changeIndent(-4);
    }
    if (partial && steps > 1) {
        emit_program(lang, out, names, last);
        out << names.reg(accumulator) << " = "
            << lang.dpu_operation(kernel.combine, {names.reg(accumulator), names.reg(last.result)}) << std::endl;
    }
    if (reduce_lanes) {
        out << names.reg(accumulator) << " = " << lang.lane_reduction(kernel.combine, names.reg(accumulator))
            << std::endl;
    }
    push_result(lang, out, names, kernel, accumulator, accumulator + 1, finish);
    out.changeIndent(-4);

    out << "with A.ODR():" << std::endl;
    out.changeIndent(+4);
    out << store << " = " << names.output() << ".pop()" << std::endl;
    out.changeIndent(-8);
}

/// One datapath folding the @p count partial PWORDs from `partials[first]` on, optionally reducing their lanes,
/// stored to @p store after the reduction's epilogue.
void emit_combine_datapath(
    AxScriptLanguageExtension& lang,
    sdfg::codegen::PrettyPrinter& out,
    const std::string& partials,
    const std::string& first,
    int64_t count,
    const codegen::ReductionKernel& kernel,
    bool reduce_lanes,
    const std::string& store
) {
    DatapathNames names{std::to_string(lang.next_datapath())};
    auto dpu_dtype = quoted(AxScriptLanguageExtension::dpu_type());
    auto pop = "A.cast(" + names.input(0) + ".pop(), " + dpu_dtype + ")";
    auto core = "c" + names.id;
    // A seeded reduction folds in what the element it stores held, which a second IFD feeds.

    out << "with A.Datapath():" << std::endl;
    out.changeIndent(+4);
    std::vector<codegen::DatapathStream> streams{codegen::DatapathStream{.container = partials}};
    if (kernel.seeded) {
        streams.push_back(codegen::DatapathStream{.container = kernel.output.container});
    }
    declare_streams(lang, out, names, streams);
    out << "with A.IFD(num=0):" << std::endl;
    out << "    for " << core << " in A.serial(" << count << "):" << std::endl;
    out << "        " << names.input(0) << ".push(" << partials << "[" << (first.empty() ? "" : first + " + ") << core
        << "])" << std::endl;
    if (kernel.seeded) {
        out << "with A.IFD(num=1):" << std::endl;
        out << "    " << names.input(1) << ".push(" << store << ")" << std::endl;
    }
    out << "with A.DPU():" << std::endl;
    out.changeIndent(+4);
    out << names.registers() << " = A.array(" << dpu_dtype << ", size=" << 2 + epilogue_registers(kernel, true) << ")"
        << std::endl;
    out << names.reg(0) << " = " << pop << std::endl;
    out << "for " << core << " in A.serial(" << count - 1 << "):" << std::endl;
    out << "    " << names.reg(1) << " = " << pop << std::endl;
    out << "    " << names.reg(0) << " = " << lang.dpu_operation(kernel.combine, {names.reg(0), names.reg(1)})
        << std::endl;
    if (kernel.seeded) {
        out << names.reg(1) << " = A.cast(" << names.input(1) << ".pop(), " << dpu_dtype << ")" << std::endl;
        out << names.reg(0) << " = " << lang.dpu_operation(kernel.combine, {names.reg(0), names.reg(1)}) << std::endl;
    }
    if (reduce_lanes) {
        out << names.reg(0) << " = " << lang.lane_reduction(kernel.combine, names.reg(0)) << std::endl;
    }
    push_result(lang, out, names, kernel, 0, 2, true);
    out.changeIndent(-4);
    out << "with A.ODR():" << std::endl;
    out << "    " << store << " = " << names.output() << ".pop()" << std::endl;
    out.changeIndent(-4);
}

/// Datapaths a reduction over @p count PWORDs is split into.
int64_t reduction_chunks(int64_t count) {
    int64_t chunk = std::min(count, REDUCTION_CHUNK);
    while (count % chunk != 0) {
        --chunk;
    }
    return count / chunk;
}

/// Folds the PWORDs of @p loop into @p chunks partial PWORDs, `partials[first + c]` for chunk c.
void emit_partial_reductions(
    AxScriptLanguageExtension& lang,
    sdfg::codegen::PrettyPrinter& out,
    const StructuredSDFG& sdfg,
    const PwordLoop& loop,
    int64_t chunks,
    const codegen::ReductionKernel& kernel,
    const std::string& partials,
    int64_t first
) {
    if (chunks == 1) {
        emit_reduction_datapath(lang, out, sdfg, loop, kernel, false, false, partials + "[" + std::to_string(first) + "]");
        return;
    }
    auto chunk = loop.block->get_name() + "_chunk";
    PwordLoop part = loop;
    part.count = loop.count / chunks;
    // The chunks run one datapath, which masks none: a partial last PWORD is the last chunk's, which runs on its own.
    part.valid = 0;
    auto whole = loop.valid != 0 ? chunks - 1 : chunks;
    part.first_element = sdfg::symbolic::
        add(loop.first_element, sdfg::symbolic::mul(sdfg::symbolic::integer(part.count * PWORD_LANES), sdfg::symbolic::symbol(chunk)));
    if (whole > 0) {
        out << "for " << chunk << " in A.grid(" << whole << "):" << std::endl;
        out.changeIndent(+4);
        auto index = first == 0 ? chunk : std::to_string(first) + " + " + chunk;
        emit_reduction_datapath(lang, out, sdfg, part, kernel, false, false, partials + "[" + index + "]");
        out.changeIndent(-4);
    }
    if (loop.valid != 0) {
        PwordLoop last = loop;
        last.count = part.count;
        auto skipped = whole * part.count * static_cast<int64_t>(PWORD_LANES);
        last.first_element = sdfg::symbolic::add(loop.first_element, sdfg::symbolic::integer(skipped));
        last.valid = loop.valid - skipped;
        emit_reduction_datapath(
            lang, out, sdfg, last, kernel, false, false, partials + "[" + std::to_string(first + whole) + "]"
        );
    }
}

/// The single Stream or Row loop of a Core loop of @p cores contiguous chunks.
structured_control_flow::StructuredLoop& core_chunks(structured_control_flow::StructuredLoop& loop, int64_t cores) {
    auto chunk_loop = only_child_loop(loop, Level::Stream);
    if (!chunk_loop) {
        chunk_loop = only_child_loop(loop, Level::Row);
    }
    if (sdfg::symbolic::constant(loop.init()) != 0 || !sdfg::symbolic::constant(loop.stride()) ||
        sdfg::symbolic::constant(loop.num_iterations()) != cores || !chunk_loop) {
        legality::unsupported("a core loop that is not one contiguous chunk per core around one datapath loop");
    }
    return *chunk_loop;
}

sdfg::symbolic::Expression chunk_start(
    structured_control_flow::StructuredLoop& core_loop, structured_control_flow::StructuredLoop& chunk_loop, int64_t c
) {
    auto chunk = *sdfg::symbolic::constant(core_loop.stride());
    return sdfg::symbolic::subs(chunk_loop.init(), core_loop.indvar(), sdfg::symbolic::integer(c * chunk));
}

/// The buffer of a reduction's partial PWORDs, named apart from those of other emissions of it, as an unrolled loop
/// makes.
std::string partials_of(AxScriptLanguageExtension& lang, const codegen::ReductionKernel& kernel) {
    return kernel.accumulator + "_partials" + std::to_string(lang.next_partials());
}

void allocate_partials(
    AxScriptLanguageExtension& lang, sdfg::codegen::PrettyPrinter& out, const std::string& partials, int64_t count
) {
    out << partials << " = A.alloc_buffer((" << count << ",), " << quoted(lang.vector_type(types::PrimitiveType::Float))
        << ", scope=A.L2)" << std::endl;
}

/// The reduction a map around one consists of, if @p loop is one.
structured_control_flow::Reduce* reduction_in(structured_control_flow::StructuredLoop& loop) {
    auto map = dynamic_cast<structured_control_flow::Map*>(&loop);
    return map ? analysis::nested_reduction(*map) : nullptr;
}

sdfg::analysis::AnalysisManager& analyses(sdfg::analysis::AnalysisManager* analysis_manager) {
    if (!analysis_manager) {
        legality::unsupported("a reduction per row or column in a memory-managed region");
    }
    return *analysis_manager;
}

/// A reduction per row: per row from @p first_row on, one datapath folds the row's PWORDs and reduces their lanes into
/// the row's result, a PWORD of its own.
void emit_row_reductions(
    AxScriptLanguageExtension& lang,
    sdfg::codegen::PrettyPrinter& out,
    const StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& row_loop,
    const sdfg::symbolic::Expression& first_row
) {
    auto& reduce = *reduction_in(row_loop);
    auto kernel = codegen::match_reduction(sdfg, analysis_manager, reduce);
    if (kernel.seeded) {
        legality::unsupported("a reduction per row that starts from an element");
    }
    auto loop = row_pword_loop(row_loop, &reduce, first_row);
    if (!lang.is_row_results(kernel.output.container)) {
        legality::unsupported("storing results per row into " + kernel.output.container + ", which is not a local array,");
    }
    auto index = lang.expression(located(loop, kernel.output.index));
    auto store = lang.buffer_name(kernel.output.container) + "[" + index + "]";
    auto row = loop.row->get_name();
    auto chunks = reduction_chunks(loop.count);
    if (chunks == 1) {
        out << "for " << row << " in A.grid(" << loop.rows << "):" << std::endl;
        out.changeIndent(+4);
        emit_reduction_datapath(lang, out, sdfg, loop, kernel, true, true, store);
        out.changeIndent(-4);
        return;
    }
    auto partials = partials_of(lang, kernel);
    allocate_partials(lang, out, partials, chunks);
    // The rows share the partials, so they take turns.
    out << "for " << row << " in A.serial(" << loop.rows << "):" << std::endl;
    out.changeIndent(+4);
    emit_partial_reductions(lang, out, sdfg, loop, chunks, kernel, partials, 0);
    emit_combine_datapath(lang, out, partials, "", chunks, kernel, true, store);
    out.changeIndent(-4);
}

/// A reduction per column: per PWORD of columns, one datapath folds the rows into the PWORD of their results.
void emit_column_reductions(
    AxScriptLanguageExtension& lang,
    sdfg::codegen::PrettyPrinter& out,
    const StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& stream_loop,
    const sdfg::symbolic::Expression& first_element
) {
    auto loop = pword_loop(stream_loop, first_element);
    auto& reduce = *reduction_in(*loop.lanes);
    if (sdfg::symbolic::constant(reduce.init()) != 0 || sdfg::symbolic::constant(reduce.stride()) != 1 ||
        !sdfg::symbolic::constant(reduce.num_iterations())) {
        legality::unsupported("a reduction per column that does not fold rows from zero in unit steps");
    }
    auto kernel = codegen::match_reduction(sdfg, analysis_manager, reduce);
    loop.fold = reduce.indvar();
    loop.folds = *sdfg::symbolic::constant(reduce.num_iterations());
    auto store = PwordGrid{loop}.access(lang, kernel.output);
    auto block = loop.block->get_name();
    auto chunks = reduction_chunks(loop.folds);
    if (chunks == 1 && !kernel.seeded) {
        out << "for " << block << " in A.grid(" << loop.count << "):" << std::endl;
        out.changeIndent(+4);
        emit_reduction_datapath(lang, out, sdfg, loop, kernel, false, true, store);
        out.changeIndent(-4);
        return;
    }
    auto partials = partials_of(lang, kernel);
    allocate_partials(lang, out, partials, loop.count * chunks);
    auto chunk = loop.fold->get_name() + "_chunk";
    PwordLoop part = loop;
    part.folds = loop.folds / chunks;
    part.first_fold = sdfg::symbolic::mul(sdfg::symbolic::integer(part.folds), sdfg::symbolic::symbol(chunk));
    auto first = std::to_string(chunks) + "*" + block;
    out << "for " << block << ", " << chunk << " in A.grid(" << loop.count << ", " << chunks << "):" << std::endl;
    out.changeIndent(+4);
    emit_reduction_datapath(lang, out, sdfg, part, kernel, false, false, partials + "[" + first + " + " + chunk + "]");
    out.changeIndent(-4);
    out << "for " << block << " in A.grid(" << loop.count << "):" << std::endl;
    out.changeIndent(+4);
    emit_combine_datapath(lang, out, partials, first, chunks, kernel, false, store);
    out.changeIndent(-4);
}

/// Lines of AxScript at relative indentation, written once what precedes them is known.
struct Lines {
    std::vector<std::pair<int, std::string>> lines;
    int indent = 0;

    void add(const std::string& line) {
        lines.emplace_back(indent, line);
    }

    void write(sdfg::codegen::PrettyPrinter& out) const {
        for (auto& [depth, line] : lines) {
            out.changeIndent(4 * depth);
            out << line << std::endl;
            out.changeIndent(-4 * depth);
        }
    }
};

/**
 * A row program (see analysis::row_program): per row from @p first_row on, one datapath runs the phases of
 * @p row_loop in turn. Each value lives in registers, per PWORD in a run of registers the PWORD counter indexes, so
 * that later phases read the values earlier ones computed or popped; each IFD feeds a value from memory once, at its
 * first use, and the ODR stores the one value read elsewhere.
 */
void emit_row_program(
    AxScriptLanguageExtension& lang,
    sdfg::codegen::PrettyPrinter& out,
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& row_loop,
    const sdfg::symbolic::Expression& first_row
) {
    using analysis::RowProgram;
    auto& parent = static_cast<structured_control_flow::Sequence&>(*row_loop.get_parent());
    auto position = parent.index(row_loop);
    auto program = analysis::row_program(sdfg, analysis_manager, parent, position, position + 1);
    std::vector<PwordLoop> loops;
    for (auto& phase : program.phases) {
        loops.push_back(row_pword_loop(row_loop, phase.stream, first_row));
    }
    DatapathNames names{std::to_string(lang.next_datapath())};
    auto file = names.registers();
    auto count = program.pwords;
    auto dpu_dtype = quoted(AxScriptLanguageExtension::dpu_type());

    // Values later phases read keep registers of their own.
    std::set<std::string> handed_on;
    {
        std::set<std::string> produced;
        for (auto& phase : program.phases) {
            for (auto& key : phase.inputs) {
                if (produced.contains(key)) {
                    handed_on.insert(key);
                }
            }
            produced.insert(phase.outputs.begin(), phase.outputs.end());
        }
    }

    // Each IFD streams one feed, or several packed (see analysis::RowProgram::ifds).
    auto feed_key = [&](size_t f) -> const std::string& {
        return program.phases[program.feeds[f].phase].inputs[program.feeds[f].input];
    };
    auto feed_stream = [&](size_t f) -> const codegen::DatapathStream& {
        return program.phases[program.feeds[f].phase].plan.inputs[program.feeds[f].input];
    };
    std::map<std::string, size_t> feed_of;
    std::vector<size_t> ifd_of(program.feeds.size());
    std::vector<codegen::DatapathStream> inputs;
    for (size_t i = 0; i < program.ifds.size(); ++i) {
        for (auto f : program.ifds[i]) {
            feed_of[feed_key(f)] = f;
            ifd_of[f] = i;
        }
        inputs.push_back(feed_stream(program.ifds[i].front()));
    }

    // The first register of each value's run, or its register if per row (see analysis::RowRegisters).
    auto& values = program.registers.values;
    auto value_register = [&](const std::string& key, const std::string& pword) {
        auto base = std::to_string(values.at(key));
        return file + "[" + (RowProgram::per_row(key) ? base : base + " + " + pword) + "]";
    };
    auto reg = [&](size_t r) {
        return file + "[" + std::to_string(r) + "]";
    };
    auto result_of = [&](const std::string& value, types::PrimitiveType element) {
        if (element == types::PrimitiveType::Float) {
            return value;
        }
        return "A.cast(" + value + ", " + quoted(lang.vector_type(element)) + ")";
    };

    Lines dpu;
    // Per phase, the feeds it pops first: those per row once before its PWORDs, those per PWORD as each needs them.
    std::vector<std::vector<size_t>> row_feeds(program.phases.size()), streamed(program.phases.size());
    for (size_t f = 0; f < program.feeds.size(); ++f) {
        auto p = program.feeds[f].phase;
        (RowProgram::per_row(feed_key(f)) ? row_feeds[p] : streamed[p]).push_back(f);
    }
    auto pop = [&](size_t f, const std::string& pword) {
        dpu.add(value_register(feed_key(f), pword) + " = A.cast(" + names.input(ifd_of[f]) + ".pop(), " + dpu_dtype + ")");
    };

    /// Emits the program of phase @p p for the PWORD @p pword, its own registers from @p base on, and returns the
    /// register holding its result.
    auto emit_pword = [&](size_t p, const std::string& pword, size_t base) {
        auto& phase = program.phases[p];
        auto& plan = phase.plan;
        std::vector<size_t> writes(plan.num_registers, 0);
        for (auto& instruction : plan.program) {
            ++writes[instruction.destination];
        }
        std::map<size_t, std::string> aliased;
        std::set<std::string> popped;
        auto name = [&](size_t r) {
            auto known = aliased.find(r);
            return known != aliased.end() ? known->second : reg(base + r);
        };
        bool stores = !phase.reduction;
        std::string output = stores ? phase.outputs.front() : "";
        bool loaded = std::ranges::any_of(plan.program, [&](auto& instruction) {
            return instruction.input_stream && instruction.destination == plan.result;
        });
        // A result computed once goes straight into the registers handing it on.
        bool direct = stores && handed_on.contains(output) && writes[plan.result] == 1 && !loaded;
        if (direct) {
            aliased[plan.result] = value_register(output, pword);
        }
        for (auto& instruction : plan.program) {
            if (instruction.input_stream) {
                // The feed this phase streams pops for each PWORD, the seed of a reduction's and the others alike.
                auto& key = phase.inputs[*instruction.input_stream];
                auto feed = feed_of.find(key);
                if (feed != feed_of.end() && std::ranges::find(streamed[p], feed->second) != streamed[p].end() &&
                    !popped.contains(key)) {
                    pop(feed->second, pword);
                    popped.insert(key);
                }
                if (writes[instruction.destination] == 1) {
                    aliased[instruction.destination] = value_register(key, pword);
                } else {
                    dpu.add(name(instruction.destination) + " = " + value_register(key, pword));
                }
                continue;
            }
            std::vector<std::string> operands;
            for (auto operand : instruction.operands) {
                operands.push_back(name(operand));
            }
            dpu.add(name(instruction.destination) + " = " + lang.dpu_instruction(instruction, "", operands));
        }
        if (stores && handed_on.contains(output) && !direct) {
            dpu.add(value_register(output, pword) + " = " + name(plan.result));
        }
        return name(plan.result);
    };

    for (size_t p = 0; p < program.phases.size(); ++p) {
        auto& phase = program.phases[p];
        auto column = PwordGrid{loops[p]}.column();
        for (auto f : row_feeds[p]) {
            pop(f, "");
        }
        auto& own = program.registers.phases[p];
        auto base = own.program;
        if (!phase.reduction) {
            dpu.add("for " + column + " in A.serial(" + std::to_string(count) + "):");
            ++dpu.indent;
            auto result = emit_pword(p, column, base);
            if (program.output.phase == p) {
                dpu.add(names.output() + ".push(" + result_of(result, phase.plan.output->element) + ")");
            }
            --dpu.indent;
            continue;
        }
        // There are no float18 literals to start from the identity, so the first PWORD seeds the accumulator.
        auto& kernel = *phase.reduction;
        auto accumulator = own.accumulator;
        dpu.add(reg(accumulator) + " = " + emit_pword(p, "0", base));
        if (count > 1) {
            dpu.add("for " + column + " in A.serial(" + std::to_string(count - 1) + "):");
            ++dpu.indent;
            auto value = emit_pword(p, column + " + 1", base);
            dpu.add(reg(accumulator) + " = " + lang.dpu_operation(kernel.combine, {reg(accumulator), value}));
            --dpu.indent;
        }
        dpu.add(reg(accumulator) + " = " + lang.lane_reduction(kernel.combine, reg(accumulator)));

        // The epilogue computes, from the reduced value in its register 0, what later phases read or the ODR stores.
        auto& epilogue = kernel.epilogue;
        auto epilogue_base = own.epilogue;
        auto at = [&](size_t r) {
            return r == 0 ? accumulator : epilogue_base + r;
        };
        std::vector<bool> needed(epilogue.num_registers, false);
        for (size_t s = 0; s < kernel.stores.size(); ++s) {
            if (handed_on.contains(phase.outputs[s]) || (program.output.phase == p && program.output.store == s)) {
                needed[kernel.stores[s].second] = true;
            }
        }
        for (auto& instruction : std::ranges::reverse_view(epilogue.program)) {
            if (needed[instruction.destination]) {
                for (auto operand : instruction.operands) {
                    needed[operand] = true;
                }
            }
        }
        for (auto& instruction : epilogue.program) {
            if (!needed[instruction.destination]) {
                continue;
            }
            std::vector<std::string> operands;
            for (auto operand : instruction.operands) {
                operands.push_back(reg(at(operand)));
            }
            dpu.add(reg(at(instruction.destination)) + " = " + lang.dpu_instruction(instruction, "", operands));
        }
        for (size_t s = 0; s < kernel.stores.size(); ++s) {
            auto value = at(kernel.stores[s].second);
            if (program.output.phase == p && program.output.store == s) {
                dpu.add(names.output() + ".push(" + reg(value) + ")");
            }
        }
    }

    auto& stored_phase = program.phases[program.output.phase];
    auto stored_element = stored_phase.reduction ? types::PrimitiveType::Float : stored_phase.plan.output->element;
    out << "for " << loops.front().row->get_name() << " in A.grid(" << loops.front().rows << "):" << std::endl;
    out.changeIndent(+4);
    out << "with A.Datapath():" << std::endl;
    out.changeIndent(+4);
    declare_streams(lang, out, names, inputs, stored_element);
    for (size_t i = 0; i < program.ifds.size(); ++i) {
        auto f = program.ifds[i].front();
        auto p = program.feeds[f].phase;
        auto grid = pword_grid(lang, loops[p], program.phases[p].plan);
        out << "with A.IFD(num=" << i << "):" << std::endl;
        out.changeIndent(+4);
        if (program.ifds[i].size() > 1) {
            // Packed feeds lie one after another in the first's buffer, each a row's PWORDs.
            auto total = static_cast<int64_t>(program.ifds[i].size()) * count;
            out << "for " << grid.column() << " in A.serial(" << total << "):" << std::endl;
            out << "    " << names.input(i) << ".push(" << lang.buffer_name(feed_stream(f).container) << "["
                << grid.column() << "])" << std::endl;
            out.changeIndent(-4);
            continue;
        }
        if (!RowProgram::per_row(feed_key(f))) {
            out << "for " << grid.column() << " in A.serial(" << count << "):" << std::endl;
            out << "    ";
        }
        out << names.input(i) << ".push(" << grid.access(lang, feed_stream(f)) << ")" << std::endl;
        out.changeIndent(-4);
    }
    out << "with A.DPU():" << std::endl;
    out.changeIndent(+4);
    out << file << " = A.array(" << dpu_dtype << ", size=" << program.registers.count << ")" << std::endl;
    dpu.write(out);
    out.changeIndent(-4);
    out << "with A.ODR():" << std::endl;
    out.changeIndent(+4);
    auto& stored_loop = loops[program.output.phase];
    if (stored_phase.reduction) {
        auto& kernel = *stored_phase.reduction;
        auto& container = kernel.stores[*program.output.store].first;
        if (!lang.is_row_results(container)) {
            legality::unsupported("storing results per row into " + container + ", which is not a local array,");
        }
        out << lang.buffer_name(container) << "[" << lang.expression(located(stored_loop, kernel.element))
            << "] = " << names.output() << ".pop()" << std::endl;
    } else {
        auto grid = pword_grid(lang, stored_loop, stored_phase.plan);
        out << "for " << grid.column() << " in A.serial(" << count << "):" << std::endl;
        out << "    " << grid.access(lang, *stored_phase.plan.output) << " = " << names.output() << ".pop()"
            << std::endl;
    }
    out.changeIndent(-12);
}

/// Whether @p loop over rows holds a row program: more than a pass over its PWORDs or one reduction.
bool holds_row_program(structured_control_flow::StructuredLoop& loop) {
    return !only_child_loop(loop, Level::Stream) && !reduction_in(loop) && loop.root().size() > 1;
}

/// The datapath of a Row or Stream loop whose rows or elements start at @p first.
void emit_chunk(
    AxScriptLanguageExtension& lang,
    sdfg::codegen::PrettyPrinter& out,
    const StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager* analysis_manager,
    structured_control_flow::StructuredLoop& loop,
    const sdfg::symbolic::Expression& first
) {
    auto& schedule = loop.schedule_type();
    if (ScheduleType_Axelera::is(schedule, Level::Row)) {
        if (holds_row_program(loop)) {
            emit_row_program(lang, out, const_cast<StructuredSDFG&>(sdfg), analyses(analysis_manager), loop, first);
        } else if (reduction_in(loop)) {
            emit_row_reductions(lang, out, sdfg, analyses(analysis_manager), loop, first);
        } else {
            auto order = schedule.properties().find("input_order");
            emit_map_datapath(
                lang,
                out,
                sdfg,
                row_pword_loop(loop, only_child_loop(loop, Level::Stream), first),
                schedule.properties().contains("whole_tile") && schedule.properties().at("whole_tile") == "true",
                order == schedule.properties().end() ? "" : order->second
            );
        }
    } else if (ScheduleType_Axelera::is(schedule, Level::Stream)) {
        auto lanes = only_child_loop(loop, Level::Lane);
        if (lanes && reduction_in(*lanes)) {
            emit_column_reductions(lang, out, sdfg, analyses(analysis_manager), loop, first);
        } else {
            emit_map_datapath(lang, out, sdfg, pword_loop(loop, first));
        }
    } else {
        legality::unsupported("a datapath loop that is neither a Row nor a Stream loop");
    }
}

} // namespace

void emit_scalar_datapath(
    AxScriptLanguageExtension& lang,
    sdfg::codegen::PrettyPrinter& out,
    const StructuredSDFG& sdfg,
    structured_control_flow::Block& block,
    const std::string& scalar
) {
    std::vector<structured_control_flow::ControlFlowNode*> body{&block};
    auto plan = codegen::plan_datapath(sdfg, body, lang.generation(), "", DATAPATH_IFDS, scalar);
    if (!plan.inputs.empty() || !plan.output) {
        legality::unsupported("computing " + scalar + " from anything but constants and scalars");
    }
    // The block computes other scalars too, which their own datapaths store: only what this one's result depends on
    // stays. alto's register allocation also fails on unused lookup-table results.
    std::vector<bool> needed(plan.num_registers, false);
    needed.at(plan.result) = true;
    for (auto instruction = plan.program.rbegin(); instruction != plan.program.rend(); ++instruction) {
        if (needed.at(instruction->destination)) {
            for (auto operand : instruction->operands) {
                needed.at(operand) = true;
            }
        }
    }
    std::erase_if(plan.program, [&](auto& instruction) {
        return !needed.at(instruction.destination);
    });
    // alto requires a datapath to stream an input: the first constant or uniform the program loads streams in.
    std::string source;
    for (auto& instruction : plan.program) {
        if (instruction.constant) {
            source = lang.constant_buffer(*instruction.constant);
        } else if (instruction.uniform) {
            source = lang.buffer_name(*instruction.uniform);
        } else if (!instruction.table.empty()) {
            source = lang.lane_buffer(instruction.table);
        } else {
            continue;
        }
        instruction.constant.reset();
        instruction.uniform.reset();
        instruction.table.clear();
        instruction.input_stream = 0;
        break;
    }
    if (source.empty()) {
        legality::unsupported("computing " + scalar + " from no value");
    }
    DatapathNames names{std::to_string(lang.next_datapath())};
    out << "# docc: " << scalar << " computed from scalars, in every lane of a PWORD" << std::endl;
    out << "with A.AICore(core=0):" << std::endl;
    out.changeIndent(+4);
    out << "with A.Datapath():" << std::endl;
    out.changeIndent(+4);
    out << names.input(0) << " = A.decl_stream(" << quoted(lang.vector_type(types::PrimitiveType::Float)) << ")"
        << std::endl;
    out << names.output() << " = A.decl_stream(" << quoted(lang.vector_type(types::PrimitiveType::Float)) << ")"
        << std::endl;
    // Each unit runs in a loop of one iteration, as datapaths over PWORDs do: alto's register allocation of a DPU
    // program outside a loop gives a lookup table's result the register of its source ("LUT destination is the same
    // as the source").
    auto once = "for " + names.registers() + "_once in A.serial(1):";
    out << "with A.IFD(num=0):" << std::endl;
    out << "    " << once << std::endl;
    out << "        " << names.input(0) << ".push(" << source << "[0])" << std::endl;
    out << "with A.DPU():" << std::endl;
    out.changeIndent(+4);
    out << names.registers() << " = A.array(" << quoted(AxScriptLanguageExtension::dpu_type())
        << ", size=" << plan.num_registers << ")" << std::endl;
    out << once << std::endl;
    out.changeIndent(+4);
    emit_program(lang, out, names, plan);
    out << names.output() << ".push(" << names.reg(plan.result) << ")" << std::endl;
    out.changeIndent(-8);
    out << "with A.ODR():" << std::endl;
    out << "    " << once << std::endl;
    out << "        " << lang.buffer_name(scalar) << "[0] = " << names.output() << ".pop()" << std::endl;
    out.changeIndent(-8);
}

void emit_datapath(
    AxScriptLanguageExtension& lang,
    sdfg::codegen::PrettyPrinter& out,
    const StructuredSDFG& sdfg,
    structured_control_flow::StructuredLoop& map,
    sdfg::analysis::AnalysisManager* analysis_manager
) {
    emit_chunk(lang, out, sdfg, analysis_manager, map, map.init());
}

MapDispatcher::MapDispatcher(
    sdfg::codegen::LanguageExtension& language_extension,
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& node,
    sdfg::codegen::InstrumentationPlan& instrumentation_plan,
    sdfg::codegen::ArgCapturePlan& arg_capture_plan
)
    : NodeDispatcher(language_extension, sdfg, analysis_manager, node, instrumentation_plan, arg_capture_plan),
      map_(node) {
}

void MapDispatcher::dispatch_node(
    sdfg::codegen::PrettyPrinter& main_stream,
    sdfg::codegen::PrettyPrinter& globals_stream,
    sdfg::codegen::CodeSnippetFactory& library_snippet_factory
) {
    auto& lang = axscript(language_extension_);
    auto& schedule = map_.schedule_type();
    if (ScheduleType_Axelera::is(schedule, Level::Row) || ScheduleType_Axelera::is(schedule, Level::Stream)) {
        emit_datapath(lang, main_stream, sdfg_, map_, &analysis_manager_);
        return;
    }
    if (!ScheduleType_Axelera::is(schedule, Level::Core)) {
        legality::unsupported("a lane loop outside a datapath loop");
    }
    auto cores = ScheduleType_Axelera::num_cores(schedule);
    auto& chunk_loop = core_chunks(map_, cores);
    for (int64_t c = 0; c < cores; ++c) {
        main_stream << "with A.AICore(core=" << c << "):" << std::endl;
        main_stream.changeIndent(+4);
        // The core's counter is its own, as a collapsed map's quotients and remainders of it.
        lang.set_bindings(
            {{map_.indvar(), sdfg::symbolic::add(map_.init(), sdfg::symbolic::mul(map_.stride(), sdfg::symbolic::integer(c)))}}
        );
        emit_chunk(lang, main_stream, sdfg_, &analysis_manager_, chunk_loop, chunk_start(map_, chunk_loop, c));
        lang.set_bindings({});
        // alto only accepts barriers inside core regions; each core waits for all others.
        main_stream << "A.barrier(" << join_cores(cores) << ")" << std::endl;
        main_stream.changeIndent(-4);
    }
}

ReduceDispatcher::ReduceDispatcher(
    sdfg::codegen::LanguageExtension& language_extension,
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Reduce& node,
    sdfg::codegen::InstrumentationPlan& instrumentation_plan,
    sdfg::codegen::ArgCapturePlan& arg_capture_plan
)
    : NodeDispatcher(language_extension, sdfg, analysis_manager, node, instrumentation_plan, arg_capture_plan),
      reduce_(node) {
}

void ReduceDispatcher::dispatch_node(
    sdfg::codegen::PrettyPrinter& main_stream,
    sdfg::codegen::PrettyPrinter& globals_stream,
    sdfg::codegen::CodeSnippetFactory& library_snippet_factory
) {
    auto& lang = axscript(language_extension_);
    auto kernel = codegen::match_reduction(sdfg_, analysis_manager_, reduce_);
    if (kernel.seeded) {
        legality::unsupported("a whole reduction that starts from an element");
    }
    auto store = kernel.output.container + "[0]";
    auto partials = partials_of(lang, kernel);
    auto& schedule = reduce_.schedule_type();
    if (ScheduleType_Axelera::is(schedule, Level::Stream)) {
        auto loop = pword_loop(reduce_, reduce_.init());
        auto chunks = reduction_chunks(loop.count);
        if (chunks == 1) {
            emit_reduction_datapath(lang, main_stream, sdfg_, loop, kernel, true, true, store);
            return;
        }
        allocate_partials(lang, main_stream, partials, chunks);
        emit_partial_reductions(lang, main_stream, sdfg_, loop, chunks, kernel, partials, 0);
        emit_combine_datapath(lang, main_stream, partials, "", chunks, kernel, true, store);
        return;
    }
    if (!ScheduleType_Axelera::is(schedule, Level::Core)) {
        legality::unsupported("a lane loop outside a datapath loop");
    }

    auto cores = ScheduleType_Axelera::num_cores(schedule);
    auto& stream_loop = core_chunks(reduce_, cores);
    auto chunks = reduction_chunks(pword_loop(stream_loop, stream_loop.init()).count);
    allocate_partials(lang, main_stream, partials, cores * chunks);
    for (int64_t c = 0; c < cores; ++c) {
        main_stream << "with A.AICore(core=" << c << "):" << std::endl;
        main_stream.changeIndent(+4);
        auto loop = pword_loop(stream_loop, chunk_start(reduce_, stream_loop, c));
        emit_partial_reductions(lang, main_stream, sdfg_, loop, chunks, kernel, partials, c * chunks);
        main_stream << "A.barrier(" << join_cores(cores) << ")" << std::endl;
        // Any core could combine after the barrier; the last one does. The cores run concurrently, so all of them
        // wait for the combined result before any later step reads it.
        if (c + 1 == cores) {
            emit_combine_datapath(lang, main_stream, partials, "", cores * chunks, kernel, true, store);
        }
        main_stream << "A.barrier(" << join_cores(cores) << ")" << std::endl;
        main_stream.changeIndent(-4);
    }
}

} // namespace docc::target::axelera::codegen
