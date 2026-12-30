#include "docc/target/axelera/codegen/program_emitter.h"
#include <optional>
#include "sdfg/symbolic/polynomials.h"
#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>
#include "docc/target/axelera/analysis/container_elements.h"
#include "docc/target/axelera/analysis/datapath_nest.h"
#include "docc/target/axelera/analysis/declarations.h"
#include "docc/target/axelera/analysis/mvm.h"
#include "docc/target/axelera/legality/unsupported.h"

#include <algorithm>
#include <functional>
#include <iterator>
#include <set>

#include <sdfg/data_flow/access_node.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/tiles/library_nodes/pipeline_node.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/types/array.h>
#include <sdfg/types/utils.h>
#include <sdfg/visitor/for_each.h>

#include "docc/target/axelera/analysis/programs.h"
#include "docc/target/axelera/codegen/datapath_dispatcher.h"
#include "docc/target/axelera/legality/legality.h"
#include "docc/target/axelera/library_nodes/imc_load_node.h"
#include "docc/target/axelera/plugin.h"
#include "docc/target/axelera/transformations/array_padding.h"

namespace docc::target::axelera::codegen {

namespace {

/// The single-row matmul a loop over its rows consists of, if any.
const math::tensor::MatMulNode* row_matmul(structured_control_flow::StructuredLoop& loop) {
    if (loop.root().size() != 1) {
        return nullptr;
    }
    auto block = dynamic_cast<structured_control_flow::Block*>(&loop.root().at(0));
    if (!block || block->dataflow().library_nodes().size() != 1) {
        return nullptr;
    }
    auto matmul = analysis::mvm_node(**block->dataflow().library_nodes().begin());
    return matmul && sdfg::symbolic::eq(matmul->layout_a().get_dim(0), sdfg::symbolic::one()) ? matmul : nullptr;
}

std::string quoted(const std::string& text) {
    return "\"" + text + "\"";
}

/// A contiguous vector of @p layout as a rectangle of one row, its row stride whole PWORDs; other layouts as they are.
math::tensor::TensorLayout as_rows(const math::tensor::TensorLayout& layout) {
    auto width = sdfg::symbolic::constant(layout.get_dim(0));
    if (layout.dims() != 1 || !sdfg::symbolic::eq(layout.get_stride(0), sdfg::symbolic::one()) || !width) {
        return layout;
    }
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    return math::tensor::TensorLayout(
        {sdfg::symbolic::one(), sdfg::symbolic::integer(*width)},
        {sdfg::symbolic::integer((*width + lanes - 1) / lanes * lanes), sdfg::symbolic::one()},
        layout.offset()
    );
}

/// Whether @p layout is a contiguous vector that starts inside a PWORD.
bool misaligned_vector(const math::tensor::TensorLayout& layout) {
    return layout.dims() == 1 && sdfg::symbolic::eq(layout.get_stride(0), sdfg::symbolic::one()) &&
           !sdfg::symbolic::has_integer_coefficients(
               sdfg::symbolic::expand(SymEngine::div(layout.offset(), sdfg::symbolic::integer(static_cast<int64_t>(PWORD_LANES))))
           );
}

} // namespace

std::string view_name(const std::string& buffer, int64_t row_length) {
    return buffer + "_r" + std::to_string(row_length);
}

LocalBuffers local_buffers(const StructuredSDFG& sdfg) {
    LocalBuffers locals;
    // The MVM addresses its operands as matrices: a tile of a single row, such as a token's, is a matrix of one row.
    std::set<std::string> mvm_operands;
    visitor::for_each_block(const_cast<StructuredSDFG&>(sdfg).root(), [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            if (auto matmul = analysis::mvm_node(*node)) {
                mvm_operands.insert(analysis::operand(block, *matmul, "A"));
                mvm_operands.insert(analysis::operand(block, *matmul, "Y"));
            }
        }
    });
    // Datapaths stream (row, PWORD) matrices: a tile of a batch of matrices they access is one matrix of all their
    // rows.
    std::set<std::string> streamed;
    std::function<void(structured_control_flow::ControlFlowNode&, bool)> visit = [&](auto& node, bool datapath) {
        if (auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
            auto& schedule = loop->schedule_type();
            visit(
                loop->root(),
                datapath || ScheduleType_Axelera::is(schedule, Level::Row) ||
                    ScheduleType_Axelera::is(schedule, Level::Stream)
            );
        } else if (auto sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
            for (size_t k = 0; k < sequence->size(); ++k) {
                visit(sequence->at(k), datapath);
            }
        } else if (auto branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
            for (size_t k = 0; k < branches->size(); ++k) {
                visit(branches->at(k).first, datapath);
            }
        } else if (auto block = dynamic_cast<structured_control_flow::Block*>(&node); block && datapath) {
            for (auto* access : block->dataflow().data_nodes()) {
                streamed.insert(access->data());
            }
        }
    };
    visit(const_cast<StructuredSDFG&>(sdfg).root(), false);
    for (auto& container : sdfg.containers()) {
        auto type_declaration = analysis::declaration(sdfg, container);
        const auto& type = *type_declaration;
        if (type.storage_type() != StorageType_L1() && type.storage_type() != StorageType_IMC()) {
            continue;
        }
        std::vector<int64_t> extents;
        const types::IType* level = &type;
        while (auto array = dynamic_cast<const types::Array*>(level)) {
            auto extent = sdfg::symbolic::constant(array->num_elements());
            if (!extent) {
                legality::unsupported(
                    "the extent " + array->num_elements()->__str__() + " of " + container +
                    ", which is not a compile-time constant,"
                );
            }
            extents.push_back(*extent);
            level = &array->element_type();
        }
        if (extents.size() == 1 && type.storage_type() == StorageType_L1() && !mvm_operands.contains(container)) {
            locals.vectors[container] = {level->primitive_type(), extents.front()};
            continue;
        }
        if (extents.size() == 1 && type.storage_type() == StorageType_L1()) {
            extents.insert(extents.begin(), 1);
        }
        if (extents.size() < 2 || (type.storage_type() == StorageType_IMC() && extents.size() != 2)) {
            legality::unsupported("local buffer " + container + " of type " + type.print());
        }
        auto rows = extents[extents.size() - 2];
        auto row_length = extents.back();
        extents.resize(extents.size() - 2);
        if (streamed.contains(container)) {
            for (auto extent : extents) {
                rows *= extent;
            }
            extents.clear();
        }
        locals.shapes[container] = {level->primitive_type(), rows, row_length, std::move(extents)};
    }
    return locals;
}

ProgramEmitter::ProgramEmitter(
    const StructuredSDFG& sdfg,
    AxScriptLanguageExtension& lang,
    sdfg::codegen::PrettyPrinter& out,
    std::map<std::string, BufferShape> argument_shapes,
    sdfg::analysis::AnalysisManager* analysis_manager
)
    : ProgramEmitter(sdfg, lang, out, std::move(argument_shapes), local_buffers(sdfg), analysis_manager) {
}

ProgramEmitter::ProgramEmitter(
    const StructuredSDFG& sdfg,
    AxScriptLanguageExtension& lang,
    sdfg::codegen::PrettyPrinter& out,
    std::map<std::string, BufferShape> argument_shapes,
    const LocalBuffers& locals,
    sdfg::analysis::AnalysisManager* analysis_manager
)
    : sdfg_(sdfg), lang_(lang), out_(out), shapes_(std::move(argument_shapes)), vectors_(locals.vectors),
      analysis_manager_(analysis_manager) {
    for (auto& [container, shape] : locals.shapes) {
        // Results per row hold a PWORD per element, so a tile of them is a vector of all its rows, such as of each
        // matrix of a batch, whatever their lengths.
        if (lang_.is_row_results(container) && sdfg_.type(container).storage_type() == StorageType_L1()) {
            int64_t elements = shape.rows * shape.row_length;
            for (auto slots : shape.slots) {
                elements *= slots;
            }
            vectors_[container] = {shape.element, elements};
            continue;
        }
        shapes_[container] = shape;
    }
}

std::string ProgramEmitter::name(const std::string& container) const {
    auto storage = sdfg_.type(container).storage_type();
    // The module declares DDR buffers by their container names; the program declares L1 and IMC buffers per core.
    if (storage != StorageType_L1() && storage != StorageType_IMC()) {
        return container;
    }
    auto start = container.find_first_not_of('_');
    auto stripped = start == std::string::npos || start == 0 ? container : container.substr(start);
    return stripped + core_suffix_;
}

std::string ProgramEmitter::expression(const sdfg::symbolic::Expression& expr) const {
    return lang_.expression(sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(sdfg::symbolic::subs(expr, counters_))));
}

std::string ProgramEmitter::scope(const std::string& container) const {
    auto storage = sdfg_.type(container).storage_type();
    return storage == StorageType_L1()    ? "A.L1"
           : storage == StorageType_L2()  ? "A.L2"
           : storage == StorageType_IMC() ? "A.IMC"
                                          : "A.DDR";
}

std::string ProgramEmitter::predicate(const sdfg::symbolic::Condition& extra) const {
    auto conditions = predicates_;
    if (!extra.is_null()) {
        conditions.push_back(extra);
    }
    std::string conjunction;
    for (auto& condition : conditions) {
        auto term = lang_.expression(sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::subs(condition, counters_)));
        conjunction = conjunction.empty() ? term : "A.And(" + conjunction + ", " + term + ")";
    }
    return conjunction;
}

std::string ProgramEmitter::where(const sdfg::symbolic::Condition& extra) const {
    auto condition = predicate(extra);
    return condition.empty() ? "" : ", where=" + condition;
}

bool ProgramEmitter::ends_buffer(const std::string& container, const math::tensor::TensorLayout& layout) const {
    // The partial PWORD at the end of a buffer is its own padding, which buffers in DDR and L1 hold whole.
    auto offset =
        sdfg::symbolic::constant(sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(sdfg::symbolic::subs(layout.offset(), counters_))));
    auto extent = sdfg::symbolic::constant(layout.get_dim(0));
    if (!offset || !extent) {
        return false;
    }
    std::optional<int64_t> elements;
    if (auto vector = vectors_.find(container); vector != vectors_.end()) {
        elements = vector->second.second;
    } else if (analysis_manager_) {
        elements = analysis::container_elements(const_cast<StructuredSDFG&>(sdfg_), *analysis_manager_, container);
    }
    return elements && *offset + *extent == *elements;
}

std::string ProgramEmitter::region(
    const std::string& container, const math::tensor::TensorLayout& layout, sdfg::symbolic::Expression rows, bool clamp
) const {
    // An access along the one row of a matrix of one row, such as a copy into an MVM's tile of a single token, goes
    // through a view of the row as a vector, as copies take operands of as many dimensions.
    if (auto shape = shapes_.find(container);
        shape != shapes_.end() && shape->second.rows == 1 && shape->second.slots.empty() && layout.dims() == 1) {
        auto lanes = static_cast<int64_t>(PWORD_LANES);
        auto pwords = shape->second.row_length / lanes;
        auto first = sdfg::symbolic::expand(
            SymEngine::
                div(sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(sdfg::symbolic::subs(layout.offset(), counters_))),
                    sdfg::symbolic::integer(lanes))
        );
        auto extent = sdfg::symbolic::constant(layout.get_dim(0));
        auto count = extent.value_or(0);
        if (!extent || !sdfg::symbolic::eq(layout.get_stride(0), sdfg::symbolic::one()) || count % lanes != 0 ||
            !sdfg::symbolic::has_integer_coefficients(first)) {
            legality::unsupported(
                "the access " + layout.toStr() + " to " + container + ", which is not whole PWORDs of its row,"
            );
        }
        auto view = "atomic.reshape(" + name(container) + ", shape=(" + std::to_string(pwords) + ",))";
        if (sdfg::symbolic::eq(first, sdfg::symbolic::zero()) && count / lanes == pwords) {
            return view;
        }
        return view + "[A.Ramp(" + lang_.expression(first) + ", 1, " + std::to_string(count / lanes) + ")]";
    }
    // Vectors: results per row hold a PWORD per element, the others whole PWORDs of lanes. A contiguous access over
    // several dimensions, such as to a vector of the rows of a batch, is one run of their elements.
    // A single element, such as a result per row, is a run of one.
    if (!shapes_.contains(container) && layout.dims() == 0) {
        return region(
            container, math::tensor::TensorLayout({sdfg::symbolic::one()}, {sdfg::symbolic::one()}, layout.offset()), rows, clamp
        );
    }
    if (!shapes_.contains(container) && layout.dims() > 1) {
        // Each dimension's stride spans all elements of the dimensions inside it.
        bool contiguous = true;
        sdfg::symbolic::Expression span = sdfg::symbolic::one();
        for (size_t d = layout.dims(); d-- > 0;) {
            contiguous &= sdfg::symbolic::eq(layout.get_stride(d), span);
            span = sdfg::symbolic::mul(span, layout.get_dim(d));
        }
        auto elements = sdfg::symbolic::constant(sdfg::symbolic::expand(span));
        if (contiguous && elements) {
            return region(
                container,
                math::tensor::TensorLayout({sdfg::symbolic::integer(*elements)}, {sdfg::symbolic::one()}, layout.offset()),
                rows,
                clamp
            );
        }
    }
    if (!shapes_.contains(container) && layout.dims() == 1) {
        if (!sdfg::symbolic::eq(layout.get_stride(0), sdfg::symbolic::one())) {
            legality::unsupported("the access " + layout.toStr() + " to " + container + ", which is not contiguous,");
        }
        auto first = sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(sdfg::symbolic::subs(layout.offset(), counters_)));
        auto extent = sdfg::symbolic::constant(layout.get_dim(0));
        if (!extent) {
            legality::unsupported(
                "the access " + layout.toStr() + " to " + container + ", whose extent is not a compile-time constant,"
            );
        }
        auto count = *extent;
        if (!lang_.is_row_results(container)) {
            auto lanes = static_cast<int64_t>(PWORD_LANES);
            first = sdfg::symbolic::expand(SymEngine::div(first, sdfg::symbolic::integer(lanes)));
            if (!sdfg::symbolic::has_integer_coefficients(first) || (count % lanes != 0 && !ends_buffer(container, layout))) {
                legality::
                    unsupported("the access " + layout.toStr() + " to " + container + ", which is not whole PWORDs,");
            }
            count = (count + lanes - 1) / lanes;
        }
        if (auto packed = packed_.find(container); packed != packed_.end()) {
            auto [host, offset] = packed->second;
            return name(host) + ".tile(A.Ramp(" +
                   lang_.expression(sdfg::symbolic::expand(sdfg::symbolic::add(first, sdfg::symbolic::integer(offset)))) + ", 1, " +
                   std::to_string(count) + "), dim=0)";
        }
        auto vector = vectors_.find(container);
        if (vector != vectors_.end() && sdfg::symbolic::eq(first, sdfg::symbolic::zero()) &&
            count == (lang_.is_row_results(container)
                          ? vector->second.second
                          : (vector->second.second + static_cast<int64_t>(PWORD_LANES) - 1) /
                                static_cast<int64_t>(PWORD_LANES))) {
            return name(container);
        }
        return name(container) + "[A.Ramp(" + lang_.expression(first) + ", 1, " + std::to_string(count) + ")]";
    }
    auto it = shapes_.find(container);
    if (it == shapes_.end()) {
        legality::unsupported("addressing " + container + " as a matrix by " + layout.toStr());
    }
    auto& shape = it->second;
    if (shape.tile_rows > 0) {
        // A tile of a constant stored tile after tile: its tiles along a row of the matrix follow each other.
        auto lanes = static_cast<int64_t>(PWORD_LANES);
        auto index = *math::tensor::TensorLayout::partition_offset_into_dimensions(
            sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(sdfg::symbolic::subs(layout.offset(), counters_))),
            {sdfg::symbolic::integer(shape.row_length), sdfg::symbolic::one()}
        );
        auto first = sdfg::symbolic::expand(
            sdfg::symbolic::
                add(sdfg::symbolic::mul(index[0], sdfg::symbolic::integer(shape.row_length / shape.tile_length)),
                    sdfg::symbolic::
                        mul(SymEngine::div(index[1], sdfg::symbolic::integer(shape.tile_length)),
                            sdfg::symbolic::integer(shape.tile_rows)))
        );
        if (layout.dims() != 2 || !sdfg::symbolic::eq(layout.get_dim(0), sdfg::symbolic::integer(shape.tile_rows)) ||
            !sdfg::symbolic::eq(layout.get_dim(1), sdfg::symbolic::integer(shape.tile_length)) ||
            !sdfg::symbolic::has_integer_coefficients(first)) {
            legality::
                unsupported("the access " + layout.toStr() + " to " + container + ", which is not one of its tiles,");
        }
        auto buffer_rows = shape.rows * shape.row_length / shape.tile_length;
        if (clamp && !SymEngine::is_a<SymEngine::Integer>(*first)) {
            first = sdfg::symbolic::min(first, sdfg::symbolic::integer(buffer_rows - shape.tile_rows));
        }
        return name(container) + "[A.Ramp(" + lang_.expression(first) + ", 1, " + std::to_string(shape.tile_rows) +
               "), A.Ramp(0, 1, " + std::to_string(shape.tile_length / lanes) + ")]";
    }
    // The access addresses the view whose rows are longest among those its row stride steps over whole of.
    int64_t row_length = shape.row_length;
    int64_t length = 0;
    if (layout.dims() == 2) {
        auto row_stride = sdfg::symbolic::expand(layout.get_stride(0));
        if (SymEngine::is_a<SymEngine::Integer>(*row_stride)) {
            length = SymEngine::down_cast<const SymEngine::Integer&>(*row_stride).as_int();
        }
        for (auto view : shape.views) {
            if (length > 0 && length % view == 0 && (length % row_length != 0 || view > row_length)) {
                row_length = view;
            }
        }
    }
    auto buffer_rows = shape.rows * shape.row_length / row_length;
    auto buffer = row_length == shape.row_length ? name(container) : view_name(name(container), row_length);
    // Consecutive rows of the access lie `step` rows of the buffer apart.
    int64_t step = 1;
    if (layout.dims() == 2 && !sdfg::symbolic::eq(layout.get_dim(0), sdfg::symbolic::one())) {
        step = length > 0 && length % row_length == 0 ? length / row_length : 0;
    }
    // A contiguous vector within one row is a single row, as a batched matmul reads one matrix's column scales.
    bool single_row = layout.dims() == 1 && sdfg::symbolic::eq(layout.get_stride(0), sdfg::symbolic::one());
    if (!single_row && (layout.dims() != 2 || !sdfg::symbolic::eq(layout.get_stride(1), sdfg::symbolic::one()) || step == 0)) {
        legality::unsupported("the access " + layout.toStr() + " to " + container + ", which is not along its rows,");
    }
    if (rows.is_null()) {
        rows = single_row ? sdfg::symbolic::Expression(sdfg::symbolic::one()) : layout.get_dim(0);
    }
    sdfg::symbolic::MultiExpression strides(shape.slots.size());
    int64_t stride = buffer_rows * row_length;
    for (size_t d = shape.slots.size(); d-- > 0;) {
        strides[d] = sdfg::symbolic::integer(stride);
        stride *= shape.slots[d];
    }
    strides.push_back(sdfg::symbolic::integer(row_length));
    strides.push_back(sdfg::symbolic::one());
    auto index = *math::tensor::TensorLayout::partition_offset_into_dimensions(
        sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(sdfg::symbolic::subs(layout.offset(), counters_))), strides
    );
    auto first_row = index[shape.slots.size()];
    auto extent = sdfg::symbolic::constant(layout.get_dim(single_row ? 0 : 1));
    if (!extent) {
        legality::unsupported(
            "the access " + layout.toStr() + " to " + container + ", whose rows' extent is not a compile-time constant,"
        );
    }
    auto columns = *extent;
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    auto first_block = sdfg::symbolic::expand(SymEngine::div(index.back(), sdfg::symbolic::integer(lanes)));
    if (columns % lanes != 0 || !sdfg::symbolic::has_integer_coefficients(first_block)) {
        legality::unsupported(
            "the access " + layout.toStr() + " to " + container + ", which is not whole PWORDs of its rows,"
        );
    }
    // A symbolic column is a tile loop's, which steps over whole PWORDs within the row. Rows of whole PWORDs follow
    // each other in the buffer, so a vector may run on into the next; padded ones do not.
    if (single_row && SymEngine::is_a<SymEngine::Integer>(*index.back())) {
        auto end = SymEngine::down_cast<const SymEngine::Integer&>(*index.back()).as_int() + columns;
        auto beyond = SymEngine::is_a<SymEngine::Integer>(*first_row) &&
                      SymEngine::down_cast<const SymEngine::Integer&>(*first_row).as_int() * row_length + end >
                          buffer_rows * row_length;
        if ((end > row_length && row_length % lanes != 0) || beyond) {
            legality::unsupported("the access " + layout.toStr() + " to " + container + ", which crosses its rows,");
        }
    }
    if (single_row) {
        // As a vector, which the local buffers it is copied from and to are: the matrix reshaped to its PWORDs.
        if (!shape.slots.empty()) {
            legality::unsupported(
                "the access " + layout.toStr() + " to " + container + " within a row of a batch of matrices"
            );
        }
        auto row_pwords = row_length / lanes;
        auto first =
            sdfg::symbolic::expand(sdfg::symbolic::add(sdfg::symbolic::mul(first_row, sdfg::symbolic::integer(row_pwords)), first_block));
        return "atomic.reshape(" + buffer + ", shape=(" + std::to_string(buffer_rows * row_pwords) + ",))[A.Ramp(" +
               lang_.expression(first) + ", 1, " + std::to_string(columns / lanes) + ")]";
    }
    if (shape.slots.empty() && step == 1 && sdfg::symbolic::eq(first_row, sdfg::symbolic::zero()) &&
        sdfg::symbolic::eq(rows, sdfg::symbolic::integer(buffer_rows)) && sdfg::symbolic::eq(first_block, sdfg::symbolic::zero()) &&
        columns == row_length) {
        return buffer;
    }
    // A predicated access is still evaluated when its predicate is false, so keep it within the buffer.
    if (clamp && !SymEngine::is_a<SymEngine::Integer>(*first_row)) {
        auto reach =
            sdfg::symbolic::add(sdfg::symbolic::mul(sdfg::symbolic::integer(step), sdfg::symbolic::sub(rows, sdfg::symbolic::one())), sdfg::symbolic::one());
        first_row = sdfg::symbolic::min(first_row, sdfg::symbolic::sub(sdfg::symbolic::integer(buffer_rows), reach));
    }
    std::string result = buffer + "[";
    for (size_t d = 0; d < shape.slots.size(); ++d) {
        result += lang_.expression(index[d]) + ", ";
    }
    return result + "A.Ramp(" + lang_.expression(first_row) + ", " + std::to_string(step) + ", " +
           lang_.expression(rows) + "), A.Ramp(" + lang_.expression(first_block) + ", 1, " +
           std::to_string(columns / lanes) + ")]";
}

bool ProgramEmitter::within_rows(const std::string& container, const math::tensor::TensorLayout& layout) const {
    auto shape = shapes_.find(container);
    auto stride = sdfg::symbolic::expand(layout.get_stride(0));
    auto columns = sdfg::symbolic::expand(layout.get_dim(1));
    if (shape == shapes_.end() || !SymEngine::is_a<SymEngine::Integer>(*stride) ||
        !SymEngine::is_a<SymEngine::Integer>(*columns)) {
        return false;
    }
    // As region() picks the view: the longest rows the row stride steps over whole of.
    auto length = SymEngine::down_cast<const SymEngine::Integer&>(*stride).as_int();
    int64_t row_length = shape->second.row_length;
    for (auto view : shape->second.views) {
        if (length % view == 0 && (length % row_length != 0 || view > row_length)) {
            row_length = view;
        }
    }
    return length % row_length == 0 && SymEngine::down_cast<const SymEngine::Integer&>(*columns).as_int() <= row_length;
}

std::optional<std::string> ProgramEmitter::
    merged_rows(const std::string& local, const math::tensor::TensorLayout& layout) const {
    auto shape = shapes_.find(local);
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    auto row = sdfg::symbolic::expand(layout.get_dim(1));
    if (shape == shapes_.end() || !shape->second.slots.empty() || shape->second.tile_rows > 0 ||
        !SymEngine::is_a<SymEngine::Integer>(*row) || !sdfg::symbolic::eq(layout.get_stride(1), sdfg::symbolic::one()) ||
        !sdfg::symbolic::eq(sdfg::symbolic::expand(layout.get_stride(0)), row)) {
        return std::nullopt;
    }
    auto length = SymEngine::down_cast<const SymEngine::Integer&>(*row).as_int();
    auto elements = shape->second.rows * shape->second.row_length;
    auto first = sdfg::symbolic::expand(
        SymEngine::div(sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(sdfg::symbolic::subs(layout.offset(), counters_))), row)
    );
    if (length % lanes != 0 || elements % length != 0 || !sdfg::symbolic::has_integer_coefficients(first)) {
        return std::nullopt;
    }
    auto view = "atomic.reshape(" + name(local) + ", shape=(" + std::to_string(elements / length) + ", " +
                std::to_string(length / lanes) + "))";
    if (sdfg::symbolic::eq(first, sdfg::symbolic::zero()) &&
        sdfg::symbolic::eq(layout.get_dim(0), sdfg::symbolic::integer(elements / length))) {
        return view;
    }
    return view + "[A.Ramp(" + lang_.expression(first) + ", 1, " + lang_.expression(layout.get_dim(0)) +
           "), A.Ramp(0, 1, " + std::to_string(length / lanes) + ")]";
}

std::optional<analysis::RowProgram> ProgramEmitter::
    row_program_at(structured_control_flow::Sequence& sequence, size_t index) {
    auto loop = dynamic_cast<structured_control_flow::Map*>(&sequence.at(index));
    if (!analysis_manager_ || !loop || !ScheduleType_Axelera::is(loop->schedule_type(), Level::Row) ||
        loop->root().size() < 2 || analysis::nested_reduction(*loop)) {
        return std::nullopt;
    }
    try {
        return analysis::row_program(const_cast<StructuredSDFG&>(sdfg_), *analysis_manager_, sequence, index, index + 1);
    } catch (const std::runtime_error&) {
        return std::nullopt;
    }
}

std::set<std::string> ProgramEmitter::used_buffers(structured_control_flow::ControlFlowNode& region) {
    // A row program keeps in registers what it neither feeds from memory nor stores.
    std::set<std::string> used;
    std::function<void(structured_control_flow::ControlFlowNode&)> collect =
        [&](structured_control_flow::ControlFlowNode& node) {
            if (auto sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                for (size_t k = 0; k < sequence->size(); ++k) {
                    if (auto program = row_program_at(*sequence, k)) {
                        auto memory = program->memory();
                        used.insert(memory.begin(), memory.end());
                        for (auto& [vector, at] : program->packed()) {
                            packed_[vector] = at;
                            auto& pwords = packed_pwords_[at.first];
                            pwords = std::max(pwords, at.second + program->pwords);
                        }
                    } else {
                        collect(sequence->at(k));
                    }
                }
            } else if (auto block = dynamic_cast<structured_control_flow::Block*>(&node)) {
                for (auto* access : block->dataflow().data_nodes()) {
                    used.insert(access->data());
                }
            } else if (auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
                collect(loop->root());
            } else if (auto branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
                for (size_t k = 0; k < branches->size(); ++k) {
                    collect(branches->at(k).first);
                }
            } else {
                visitor::for_each_block(node, [&](structured_control_flow::Block& block) {
                    for (auto* access : block.dataflow().data_nodes()) {
                        used.insert(access->data());
                    }
                });
            }
        };
    collect(region);
    return used;
}

void ProgramEmitter::emit_allocations(const std::set<std::string>& used) {
    // The region uses few of the kernel's buffers: they are looked up, in the same order.
    for (auto& container : used) {
        auto found = shapes_.find(container);
        if (found == shapes_.end()) {
            continue;
        }
        auto& shape = found->second;
        auto storage = sdfg_.type(container).storage_type();
        if (shape.row_length % static_cast<int64_t>(PWORD_LANES) != 0) {
            legality::
                unsupported("buffer " + container + " with rows of " + std::to_string(shape.row_length) + " elements");
        }
        auto pwords = std::to_string(shape.row_length / static_cast<int64_t>(PWORD_LANES));
        if (storage == StorageType_L1()) {
            out_ << name(container) << " = A.alloc_buffer((";
            for (auto slots : shape.slots) {
                out_ << slots << ", ";
            }
            out_ << shape.rows << ", " << pwords << "), " << quoted(lang_.vector_type(shape.element)) << ", scope=A.L1)"
                 << std::endl;
            region_buffers_.push_back(name(container));
        } else if (storage == StorageType_IMC()) {
            if (shape.rows % static_cast<int64_t>(PWORD_LANES) != 0) {
                legality::unsupported("IMC buffer " + container + " with " + std::to_string(shape.rows) + " rows");
            }
            out_ << name(container) << " = A.alloc_imc((" << shape.rows / static_cast<int64_t>(PWORD_LANES) << ", "
                 << pwords << "))" << std::endl;
        }
    }
    for (auto& container : used) {
        auto found = vectors_.find(container);
        if (found == vectors_.end()) {
            continue;
        }
        // A vector packed into another's has no buffer of its own.
        auto packed = packed_.find(container);
        if (packed != packed_.end() && packed->second.first != container) {
            continue;
        }
        auto [element, count] = found->second;
        auto pwords = count;
        if (!lang_.is_row_results(container)) {
            lang_.set_elements(container, count);
            // A vector ending in a partial PWORD pads it, as its buffer in DDR does.
            pwords = (count + static_cast<int64_t>(PWORD_LANES) - 1) / static_cast<int64_t>(PWORD_LANES);
        }
        if (packed != packed_.end()) {
            pwords = packed_pwords_.at(container);
        }
        out_ << name(container) << " = A.alloc_buffer((" << pwords << ",), " << quoted(lang_.vector_type(element))
             << ", scope=A.L1)" << std::endl;
        region_buffers_.push_back(name(container));
    }
}

void ProgramEmitter::emit_cores(structured_control_flow::Map& cores) {
    // One iteration per core, counting cores or the first rows of their chunks.
    auto count = ScheduleType_Axelera::num_cores(cores.schedule_type());
    if (!sdfg::symbolic::eq(cores.init(), sdfg::symbolic::zero()) || !SymEngine::is_a<SymEngine::Integer>(*cores.stride()) ||
        !sdfg::symbolic::eq(cores.num_iterations(), sdfg::symbolic::integer(count))) {
        legality::unsupported("an AI-core loop that is not one iteration per core");
    }
    std::string barrier;
    for (int64_t c = 0; c < count; ++c) {
        barrier += (c > 0 ? ", " : "") + std::to_string(c);
    }
    // Only the region's own buffers are named and allocated in it.
    packed_.clear();
    packed_pwords_.clear();
    auto used = used_buffers(cores);
    for (int64_t c = 0; c < count; ++c) {
        out_ << "with A.AICore(core=" << c << "):" << std::endl;
        out_.changeIndent(+4);
        counters_[cores.indvar()] = sdfg::symbolic::mul(sdfg::symbolic::integer(c), cores.stride());
        core_suffix_ = count > 1 ? "_c" + std::to_string(c) : "";
        core_ = c;
        // Datapaths in the region stream its L1 tiles, a (row, PWORD) matrix each.
        for (auto& container : used) {
            if (auto shape = shapes_.find(container);
                shape != shapes_.end() && sdfg_.type(container).storage_type() == StorageType_L1()) {
                lang_.set_buffer_name(container, name(container));
                if (shape->second.slots.empty()) {
                    lang_.set_matrix(container, shape->second.row_length / static_cast<int64_t>(PWORD_LANES));
                }
            }
            if (vectors_.contains(container)) {
                lang_.set_buffer_name(container, name(container));
            }
        }
        region_buffers_.clear();
        emit_allocations(used);
        emit_exact_buffers(cores);
        emit_sequence(cores.root());
        wait_all();
        // Later datapaths read what every core stored.
        if (count > 1) {
            out_ << "A.barrier(" << barrier << ")" << std::endl;
        }
        out_.changeIndent(-4);
    }
    core_suffix_.clear();
}

void ProgramEmitter::emit_sequence(structured_control_flow::Sequence& sequence) {
    for (size_t i = 0; i < sequence.size(); ++i) {
        auto& child = sequence.at(i);
        if (auto block = dynamic_cast<structured_control_flow::Block*>(&child)) {
            emit_block(*block);
        } else if (auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&child)) {
            emit_loop(*loop);
        } else if (auto inner = dynamic_cast<structured_control_flow::Sequence*>(&child)) {
            emit_sequence(*inner);
        } else if (auto branches = dynamic_cast<structured_control_flow::IfElse*>(&child)) {
            emit_branches(*branches);
        } else {
            legality::unsupported(
                "control flow element " + std::to_string(child.element_id()) + " in a memory-managed region"
            );
        }
    }
}

void ProgramEmitter::emit_branches(structured_control_flow::IfElse& branches) {
    // Branches on the core's counter alone, such as the pieces of a map over tiles (see MapPieces), are decided for
    // each core: its program runs the case that holds, as it is.
    std::optional<size_t> decided;
    bool static_branches = true;
    for (size_t k = 0; k < branches.size() && static_branches; ++k) {
        auto condition = sdfg::symbolic::subs(branches.at(k).second, counters_);
        if (sdfg::symbolic::is_true(condition)) {
            decided = decided ? decided : std::optional<size_t>(k);
        } else if (!sdfg::symbolic::is_false(condition)) {
            static_branches = false;
        }
    }
    if (static_branches) {
        if (decided) {
            emit_sequence(branches.at(*decided).first);
        }
        return;
    }
    if (!open_.empty()) {
        legality::unsupported("a branch after uncommitted asynchronous copies");
    }
    // Each case sees the groups pending before the branch and its own. A wait inside a case keeps the predicates of
    // the copies it waits on, so it waits on them for all cases.
    auto before = committed_;
    std::vector<Group> issued;
    std::vector<Transfer> open;
    for (size_t k = 0; k < branches.size(); ++k) {
        committed_.clear();
        std::copy_if(before.begin(), before.end(), std::back_inserter(committed_), [&](auto& group) {
            return !waited_.contains(group.number);
        });
        auto first = groups_;
        predicates_.push_back(branches.at(k).second);
        emit_sequence(branches.at(k).first);
        predicates_.pop_back();
        std::copy_if(committed_.begin(), committed_.end(), std::back_inserter(issued), [&](auto& group) {
            return group.number >= first;
        });
        open.insert(open.end(), open_.begin(), open_.end());
        open_.clear();
    }
    committed_.clear();
    std::copy_if(before.begin(), before.end(), std::back_inserter(committed_), [&](auto& group) {
        return !waited_.contains(group.number);
    });
    committed_.insert(committed_.end(), issued.begin(), issued.end());
    open_ = std::move(open);
}

bool replayed_loop(const structured_control_flow::StructuredLoop& loop) {
    if (!dynamic_cast<const structured_control_flow::For*>(&loop) ||
        loop.schedule_type().value() == ScheduleType_Axelera::value()) {
        return false;
    }
    // The cores replay the body's tasks as they are: no address or bound in it may depend on the counter. Other
    // loops, like the tiles of a stencil, are emitted as loops.
    bool steps = false;
    bool counts = false;
    std::function<void(const structured_control_flow::ControlFlowNode&)> visit = [&](auto& node) {
        if (auto* inner = dynamic_cast<const structured_control_flow::StructuredLoop*>(&node)) {
            steps |= dynamic_cast<const structured_control_flow::Map*>(inner) ||
                     inner->schedule_type().value() == ScheduleType_Axelera::value();
            counts |= sdfg::symbolic::uses(inner->init(), loop.indvar()) || sdfg::symbolic::uses(inner->condition(), loop.indvar());
            visit(inner->root());
        } else if (auto* sequence = dynamic_cast<const structured_control_flow::Sequence*>(&node)) {
            for (size_t k = 0; k < sequence->size(); ++k) {
                visit(sequence->at(k));
            }
        } else if (auto* block = dynamic_cast<const structured_control_flow::Block*>(&node)) {
            for (auto& memlet : block->dataflow().edges()) {
                for (auto& index : memlet.subset()) {
                    counts |= sdfg::symbolic::uses(index, loop.indvar());
                }
            }
        } else {
            counts = true;
        }
    };
    visit(loop.root());
    return steps && !counts;
}

void ProgramEmitter::emit_loop(structured_control_flow::StructuredLoop& loop) {
    auto count = loop.num_iterations();
    if (auto matmul = row_matmul(loop)) {
        auto& block = static_cast<structured_control_flow::Block&>(loop.root().at(0));
        counters_[loop.indvar()] = sdfg::symbolic::subs(loop.init(), counters_);
        auto imc = analysis::operand(block, *matmul, "B");
        if (sdfg_.type(imc).storage_type() != StorageType_IMC()) {
            legality::unsupported("a matmul whose weights are not resident in the IMC");
        }
        bool predicated = !predicates_.empty();
        auto output = region(analysis::operand(block, *matmul, "Y"), matmul->layout_y(), count, predicated);
        auto call = "atomic.matmul(matrix_ifd=" +
                    region(analysis::operand(block, *matmul, "A"), matmul->layout_a(), count, predicated) +
                    ", matrix_imc=" + name(imc) + ", output=" + output;
        auto accumulate = matmul->accumulate();
        if (!sdfg::symbolic::is_true(accumulate)) {
            auto overwrite = sdfg::symbolic::is_false(accumulate) ? sdfg::symbolic::Condition() : sdfg::symbolic::Not(accumulate);
            out_ << call << where(overwrite) << ")" << std::endl;
        }
        if (!sdfg::symbolic::is_false(accumulate)) {
            auto condition = sdfg::symbolic::is_true(accumulate) ? sdfg::symbolic::Condition() : accumulate;
            out_ << call << ", partial=" << output << where(condition) << ")" << std::endl;
        }
        counters_.erase(loop.indvar());
        return;
    }
    if (!predicates_.empty()) {
        legality::unsupported("a loop inside a branch");
    }
    if (auto* sequential = dynamic_cast<structured_control_flow::For*>(&loop);
        sequential && !ScheduleType_AxeleraReplay::is(loop.schedule_type()) && replays_ && replays_(*sequential)) {
        wait_all();
        loop_marker_(out_, *sequential, 0, core_);
        emit_sequence(loop.root());
        wait_all();
        loop_marker_(out_, *sequential, 1, core_);
        return;
    }
    auto& schedule = loop.schedule_type();
    if (ScheduleType_Axelera::is(schedule, Level::Row) || ScheduleType_Axelera::is(schedule, Level::Stream)) {
        visitor::for_each_block(loop.root(), [&](structured_control_flow::Block& block) {
            for (auto* access : block.dataflow().data_nodes()) {
                auto it = shapes_.find(access->data());
                if (it != shapes_.end() && !it->second.slots.empty()) {
                    legality::unsupported("a datapath over the multi-buffered tile " + access->data());
                }
            }
        });
        lang_.set_bindings(counters_);
        emit_datapath(lang_, out_, sdfg_, loop, analysis_manager_);
        lang_.set_bindings({});
        return;
    }
    // Copies are waited on in the iteration that issued them.
    wait_all();
    auto counter = loop.indvar();
    // Iterations a device loop cannot run alike are emitted on their own, the runs of those it can as device loops,
    // as the tiles before a ragged last one: the device's copies have static extents. Ragged tiles copy fewer
    // elements than whole ones, exact copies whose origin moves within PWORDs from one iteration to the next start at
    // another element of their span, and the tiles of a selected block a core copies itself start at an offset fixed
    // in its call: such iterations are each emitted on their own. So are those of a loop around a replayed one: alto
    // unrolls device loops, which would repeat the replayed loop's markers, and the RISC-V would replay the first.
    bool every = false;
    std::function<bool(structured_control_flow::ControlFlowNode&)> replays = [&](auto& node) {
        if (auto* inner = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
            return ScheduleType_AxeleraReplay::is(inner->schedule_type()) || replays(inner->root());
        }
        if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
            for (size_t k = 0; k < sequence->size(); ++k) {
                if (replays(sequence->at(k))) {
                    return true;
                }
            }
        }
        if (auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
            for (size_t k = 0; k < branches->size(); ++k) {
                if (replays(branches->at(k).first)) {
                    return true;
                }
            }
        }
        return false;
    };
    every = replays(loop.root());
    std::vector<std::pair<const sdfg::tiles::TileCopyNode*, structured_control_flow::Block*>> guarded, moving;
    visitor::for_each_block(loop.root(), [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            auto copy = dynamic_cast<const sdfg::tiles::TileCopyNode*>(node);
            if (!copy) {
                continue;
            }
            if (!copy->guard().trivial()) {
                guarded.emplace_back(copy, &block);
            }
            // The cores' RISC-V copies a tile of a selected block at an offset fixed when the program is emitted.
            if (copy->direction() == sdfg::tiles::CopyDirection::In && direct_gathers_ &&
                direct_gathers_->contains(analysis::operand(block, *copy, "_src")) &&
                sdfg::symbolic::uses(sdfg::symbolic::subs(copy->plan().src.offset(), counters_), counter)) {
                every = true;
            }
            if (exact(block, *copy, copy->plan().src, copy->plan().dst)) {
                auto offset = sdfg::symbolic::subs(copy->plan().src.offset(), counters_);
                auto step = sdfg::symbolic::fold_integer_divisions(
                    sdfg::symbolic::expand(
                        sdfg::symbolic::
                            sub(sdfg::symbolic::subs(offset, counter, sdfg::symbolic::one()),
                                sdfg::symbolic::subs(offset, counter, sdfg::symbolic::zero()))
                    )
                );
                bool moves = !SymEngine::is_a<SymEngine::Integer>(*step) ||
                             SymEngine::down_cast<const SymEngine::Integer&>(*step).as_int() %
                                     static_cast<int64_t>(PWORD_LANES) !=
                                 0;
                if (moves && copy->direction() == sdfg::tiles::CopyDirection::In) {
                    moving.emplace_back(copy, &block);
                } else {
                    every |= moves;
                }
            }
        }
    });
    auto uses_counter = [&](const sdfg::tiles::TileGuard::Dim& dim) {
        return sdfg::symbolic::uses(sdfg::symbolic::subs(sdfg::symbolic::sub(dim.max, dim.base), counters_), counter);
    };
    // A replay copies every trip's tiles whole: guards that move with the counter at all.
    auto replay_guarded = guarded;
    guarded.erase(
        std::remove_if(
            guarded.begin(),
            guarded.end(),
            [&](auto& entry) {
                return std::ranges::none_of(entry.first->guard().dims, uses_counter);
            }
        ),
        guarded.end()
    );
    auto init = sdfg::symbolic::subs(loop.init(), counters_);
    auto at = [&](int64_t k) {
        return sdfg::symbolic::expand(sdfg::symbolic::add(init, sdfg::symbolic::mul(loop.stride(), sdfg::symbolic::integer(k))));
    };
    // Whether the guards of iteration k copy whole tiles, provably: their bounds there take the tile's extent.
    auto whole_guards = [&](int64_t k) {
        auto bound = counters_;
        bound[counter] = at(k);
        for (auto& [copy, block] : guarded) {
            for (auto& dim : copy->guard().dims) {
                // Bounds of inner loops' tiles are theirs to peel.
                if (!uses_counter(dim)) {
                    continue;
                }
                auto valid = sdfg::symbolic::constant(
                    sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(sdfg::symbolic::subs(
                        sdfg::symbolic::add(sdfg::symbolic::sub(dim.max, dim.base), sdfg::symbolic::one()), bound
                    )))
                );
                auto size = sdfg::symbolic::constant(copy->plan().src.get_dim(dim.axis));
                if (!valid || !size || *valid < *size) {
                    return false;
                }
            }
        }
        return true;
    };
    auto whole = [&](int64_t k) {
        if (!whole_guards(k)) {
            return false;
        }
        auto bound = counters_;
        bound[counter] = at(k);
        // Copies into L1 whose lane moves read the most PWORDs any tile covers: within the array.
        for (auto& [copy, block] : moving) {
            auto global = analysis::operand(*block, *copy, "_src");
            auto offset = sdfg::symbolic::constant(sdfg::symbolic::fold_integer_divisions(
                sdfg::symbolic::expand(sdfg::symbolic::subs(copy->plan().src.offset(), bound))
            ));
            auto elements = lang_.elements(global);
            auto lanes = static_cast<int64_t>(PWORD_LANES);
            if (!offset || !elements ||
                (*offset / lanes + analysis::exact_span_bound(as_rows(copy->plan().src))) * lanes >
                    (*elements + lanes - 1) / lanes * lanes) {
                return false;
            }
        }
        return true;
    };
    // The guards' bounds in the counter hold in every iteration a device loop or replay runs alike.
    auto mark_whole = [&](bool whole) {
        for (auto& [copy, block] : guarded) {
            for (size_t d = 0; d < copy->guard().dims.size(); ++d) {
                if (uses_counter(copy->guard().dims[d])) {
                    if (whole) {
                        whole_dims_[copy].insert(d);
                    } else {
                        whole_dims_[copy].erase(d);
                    }
                }
            }
        }
    };
    // A replayed loop's body is emitted once, for its first trip; the cores' RISC-V runs it as often as the loop
    // iterates, and copies its tiles at the offsets of the current trips (see emit_tile_copy).
    if (ScheduleType_AxeleraReplay::is(loop.schedule_type())) {
        auto trips = sdfg::symbolic::constant(sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(sdfg::symbolic::subs(count, counters_))));
        if (!trips) {
            legality::unsupported("a replayed loop whose trip count is not a compile-time constant");
        }
        std::vector<std::pair<const sdfg::tiles::TileCopyNode*, size_t>> moving_dims;
        for (auto& [copy, block] : replay_guarded) {
            for (size_t d = 0; d < copy->guard().dims.size(); ++d) {
                auto& dim = copy->guard().dims[d];
                if (sdfg::symbolic::uses(sdfg::symbolic::subs(dim.base, counters_), counter) ||
                    sdfg::symbolic::uses(sdfg::symbolic::subs(dim.max, counters_), counter)) {
                    moving_dims.emplace_back(copy, d);
                }
            }
        }
        for (int64_t k = 0; k < *trips; ++k) {
            auto bound = counters_;
            bound[counter] = at(k);
            for (auto& [copy, d] : moving_dims) {
                auto& dim = copy->guard().dims[d];
                auto valid = sdfg::symbolic::constant(sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(
                    sdfg::symbolic::subs(sdfg::symbolic::add(sdfg::symbolic::sub(dim.max, dim.base), sdfg::symbolic::one()), bound)
                )));
                auto size = sdfg::symbolic::constant(copy->plan().src.get_dim(dim.axis));
                if (!valid || !size || *valid < *size) {
                    legality::unsupported("a replayed loop with a ragged tile in trip " + std::to_string(k));
                }
            }
        }
        auto number = loop_marker_(out_, loop, 0, core_);
        auto trip = sdfg::symbolic::symbol("_docc_trip" + std::to_string(number));
        counters_[counter] = sdfg::symbolic::add(init, sdfg::symbolic::mul(loop.stride(), trip));
        replayed_.emplace_back(trip, number);
        for (auto& [copy, d] : moving_dims) {
            whole_dims_[copy].insert(d);
        }
        emit_sequence(loop.root());
        wait_all();
        for (auto& [copy, d] : moving_dims) {
            whole_dims_[copy].erase(d);
        }
        // alto waits for a datapath's completion token where a later task reads what it wrote, which may lie past the
        // end marker: every trip the cores replay would leave its token behind, for a wait in the next trip to take
        // before its own datapath completes. A PWORD copied out of each buffer the body's datapaths write consumes
        // them in the body.
        std::set<std::string> written;
        visitor::for_each_block(loop.root(), [&](structured_control_flow::Block& block) {
            for (auto* access : block.dataflow().data_nodes()) {
                if (block.dataflow().in_degree(*access) > 0 &&
                    sdfg_.type(access->data()).storage_type() == StorageType_L1() &&
                    (shapes_.contains(access->data()) || vectors_.contains(access->data()))) {
                    written.insert(access->data());
                }
            }
        });
        for (auto& container : written) {
            auto drain = name(container) + "_drain" + std::to_string(number);
            auto shape = shapes_.find(container);
            if (shape != shapes_.end() && !shape->second.slots.empty()) {
                continue;
            }
            auto element = shape != shapes_.end() ? shape->second.element : vectors_.at(container).first;
            auto matrix = shape != shapes_.end();
            out_ << drain << " = A.alloc_buffer(" << (matrix ? "(1, 1)" : "(1,)") << ", "
                 << quoted(lang_.vector_type(element)) << ", scope=A.L1)" << std::endl;
            out_ << "atomic.copy(" << name(container) << "[A.Ramp(0, 1, 1)" << (matrix ? ", A.Ramp(0, 1, 1)" : "")
                 << "], scope=A.L1, output=" << drain << ", id=\"" << drain << "\")" << std::endl;
            out_ << "A.waits(\"" << drain << "\")" << std::endl;
        }
        // The buffers stay where they are through every trip.
        if (!region_buffers_.empty()) {
            out_ << "A.sync(buffers=[";
            for (size_t k = 0; k < region_buffers_.size(); ++k) {
                out_ << (k > 0 ? ", " : "") << region_buffers_[k];
            }
            out_ << "])" << std::endl;
        }
        replayed_.pop_back();
        counters_.erase(counter);
        loop_marker_(out_, loop, 1, core_);
        return;
    }
    std::optional<int64_t> iterations;
    if (every || !guarded.empty() || !moving.empty()) {
        auto tiles = sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(sdfg::symbolic::subs(count, counters_)));
        iterations = sdfg::symbolic::constant(tiles);
        if (!iterations) {
            legality::unsupported("the tile count " + tiles->__str__() + ", which is not a compile-time constant,");
        }
    }
    auto emit_iteration = [&](int64_t k) {
        counters_[counter] = at(k);
        emit_sequence(loop.root());
        wait_all();
        counters_.erase(counter);
    };
    auto emit_device_loop = [&](int64_t first, int64_t trips) {
        auto start = sdfg::symbolic::add(init, sdfg::symbolic::mul(loop.stride(), sdfg::symbolic::integer(first)));
        out_ << "for " << counter->get_name() << " in A.serial(" << trips << "):" << std::endl;
        out_.changeIndent(+4);
        counters_[counter] = sdfg::symbolic::add(start, sdfg::symbolic::mul(loop.stride(), counter));
        mark_whole(true);
        emit_sequence(loop.root());
        wait_all();
        mark_whole(false);
        counters_.erase(counter);
        out_.changeIndent(-4);
    };
    if (iterations) {
        for (int64_t k = 0; k < *iterations;) {
            if (every || !whole(k)) {
                emit_iteration(k++);
                continue;
            }
            auto first = k;
            while (k < *iterations && whole(k)) {
                ++k;
            }
            // A run of one iteration needs no loop.
            if (k - first == 1) {
                emit_iteration(first);
            } else {
                emit_device_loop(first, k - first);
            }
        }
        return;
    }
    out_ << "for " << counter->get_name() << " in A.serial(" << expression(count) << "):" << std::endl;
    out_.changeIndent(+4);
    counters_[counter] = sdfg::symbolic::add(sdfg::symbolic::subs(loop.init(), counters_), sdfg::symbolic::mul(loop.stride(), counter));
    emit_sequence(loop.root());
    wait_all();
    counters_.erase(counter);
    out_.changeIndent(-4);
}

bool ProgramEmitter::emit_tile_copy(structured_control_flow::Block& block, const sdfg::tiles::TileCopyNode& copy) {
    if (replayed_.empty()) {
        return false;
    }
    auto uses_trips = [&](const sdfg::symbolic::Expression& expression) {
        return std::ranges::any_of(replayed_, [&](auto& entry) {
            return sdfg::symbolic::uses(expression, entry.first);
        });
    };
    auto offset_of = [&](const math::tensor::TensorLayout& layout) {
        return sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(sdfg::symbolic::subs(layout.offset(), counters_)));
    };
    if (!uses_trips(offset_of(copy.plan().src))) {
        return false;
    }
    bool in = copy.direction() == sdfg::tiles::CopyDirection::In;
    auto global = analysis::operand(block, copy, in ? "_src" : "_dst");
    auto local = analysis::operand(block, copy, in ? "_dst" : "_src");
    // Replays prove the dimensions that move with their trips whole (see emit_loop).
    auto whole = whole_dims_.find(&copy);
    for (size_t d = 0; d < copy.guard().dims.size(); ++d) {
        auto& dim = copy.guard().dims[d];
        if ((whole == whole_dims_.end() || !whole->second.contains(d)) &&
            uses_trips(sdfg::symbolic::subs(sdfg::symbolic::sub(dim.max, dim.base), counters_))) {
            legality::unsupported("a ragged tile of " + local + " in a replayed loop");
        }
    }
    auto plan = clip(copy);
    if (in && !copy.guard().trivial() && !fully_whole(copy)) {
        if (plan) {
            widen_into_padding(*plan, global);
        }
        zero_past_clip(copy, plan, local);
    }
    if (!plan) {
        return true;
    }
    widen_into_padding(*plan, global);
    auto& g = plan->src;
    auto& l = plan->dst;
    auto moved = legality::replayed_rows(*plan, counters_);
    auto local_offset = offset_of(l);
    if (!moved || uses_trips(local_offset)) {
        legality::unsupported("a tile copy of " + local + " in a replayed loop other than rows of a matrix or a vector");
    }
    // The global offset: a base and a term per replayed loop's trip.
    auto global_offset = offset_of(g);
    sdfg::symbolic::ExpressionMapping first_trips;
    std::vector<std::pair<int64_t, int64_t>> terms;
    for (auto& [trip, number] : replayed_) {
        first_trips[trip] = sdfg::symbolic::zero();
        if (!sdfg::symbolic::uses(global_offset, trip)) {
            continue;
        }
        auto scale = sdfg::symbolic::constant(sdfg::symbolic::affine_decomposition(global_offset, trip, true).coeff);
        if (!scale) {
            legality::unsupported("a tile copy of " + local + " whose offset is not affine in its replayed loops' trips");
        }
        terms.emplace_back(number, *scale);
    }
    if (terms.size() > 3) {
        legality::unsupported("a tile copy of " + local + " in more than three replayed loops");
    }
    while (terms.size() < 3) {
        terms.emplace_back(256, 0);
    }
    // The offset of the first trip may still move with the device loops inside the body, which alto unrolls.
    auto base = sdfg::symbolic::expand(sdfg::symbolic::subs(global_offset, first_trips));
    bool known = true;
    for (auto& symbol : sdfg::symbolic::atoms(base)) {
        auto bound = counters_.find(symbol);
        known &= bound != counters_.end() && sdfg::symbolic::uses(bound->second, symbol);
    }
    if (!known) {
        legality::unsupported(
            "a tile copy of " + local + " in a replayed loop at the offset " + base->__str__() +
            ", which is not known when the program is emitted,"
        );
    }
    auto declared = analysis::declaration(sdfg_, local);
    auto bytes = types::bit_width(declared->primitive_type()) / 8;
    // Results per row hold a PWORD per element on both sides, the value in every lane: the copy moves whole PWORDs.
    bool spread = lang_.is_row_results(local) && vectors_.contains(local);
    if (spread != lang_.is_row_results(global)) {
        legality::unsupported("a tile copy of " + local + " in a replayed loop between results per row and elements");
    }
    int64_t lanes = spread ? static_cast<int64_t>(PWORD_LANES) : 1;
    auto buffers = "A.sync(buffers=[" + name(global) + ", " + name(local) + "])";
    out_ << buffers << std::endl;
    out_ << "with A.Invoke(core=None):" << std::endl;
    out_ << "    A.extern(\"_docc_tile_copy_c" << core_ << "\", " << name(global) << ", " << name(local) << ", "
         << (in ? 1 : 0) << ", " << moved->rows << ", " << moved->width * lanes << ", " << bytes << ", "
         << expression(sdfg::symbolic::expand(sdfg::symbolic::mul(base, sdfg::symbolic::integer(lanes)))) << ", "
         << moved->global_stride * lanes << ", "
         << expression(sdfg::symbolic::expand(sdfg::symbolic::mul(local_offset, sdfg::symbolic::integer(lanes))))
         << ", " << moved->local_stride * lanes;
    for (auto& [number, scale] : terms) {
        out_ << ", " << number << ", " << scale * lanes;
    }
    out_ << ")" << std::endl;
    out_ << buffers << std::endl;
    lang_.use_tile_copies();
    return true;
}

bool ProgramEmitter::fully_whole(const sdfg::tiles::TileCopyNode& copy) const {
    auto found = whole_dims_.find(&copy);
    return found != whole_dims_.end() && found->second.size() == copy.guard().dims.size();
}

std::optional<sdfg::tiles::TiledCopy> ProgramEmitter::clip(const sdfg::tiles::TileCopyNode& copy) const {
    auto found = whole_dims_.find(&copy);
    if (found == whole_dims_.end() || found->second.empty()) {
        return analysis::clipped(copy, counters_);
    }
    // Dimensions a device loop around copies whole in every iteration are left as they are.
    auto guard = copy.guard();
    std::vector<sdfg::tiles::TileGuard::Dim> rest;
    for (size_t d = 0; d < guard.dims.size(); ++d) {
        if (!found->second.contains(d)) {
            rest.push_back(guard.dims[d]);
        }
    }
    guard.dims = rest;
    return analysis::clipped(copy.plan(), guard, counters_);
}

void ProgramEmitter::widen_into_padding(sdfg::tiles::TiledCopy& plan, const std::string& global) const {
    // Rows of a transient stored a whole number of PWORDs apart past their length (see
    // transformations::ArrayPadding) hold nothing there: a copy of rows starting a PWORD moves their last PWORD whole,
    // if the buffer's rows have room for it too.
    auto length = transformations::row_length(sdfg_, global);
    // The plan's source is the global's geometry, its destination the buffer's, whichever way it copies.
    auto& global_layout = plan.src;
    auto& local_layout = plan.dst;
    if (!length || global_layout.dims() != 2 || local_layout.dims() != 2) {
        return;
    }
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    auto width = sdfg::symbolic::constant(global_layout.get_dim(1));
    auto pitch = sdfg::symbolic::constant(global_layout.get_stride(0));
    auto local_stride = sdfg::symbolic::constant(local_layout.get_stride(0));
    if (!width || *width % lanes == 0 || !pitch || *pitch != (*length + lanes - 1) / lanes * lanes || !local_stride ||
        *local_stride % lanes != 0 || !sdfg::symbolic::eq(global_layout.get_stride(1), sdfg::symbolic::one()) ||
        !sdfg::symbolic::eq(local_layout.get_stride(1), sdfg::symbolic::one())) {
        return;
    }
    // Both start PWORDs; the buffer's within its row.
    auto starts_pword = [&](const sdfg::symbolic::Expression& offset) {
        return sdfg::symbolic::has_integer_coefficients(sdfg::symbolic::expand(sdfg::symbolic::div(offset, sdfg::symbolic::integer(lanes))));
    };
    auto whole = (*width + lanes - 1) / lanes * lanes;
    auto column = sdfg::symbolic::constant(sdfg::symbolic::expand(local_layout.offset()));
    if (!starts_pword(global_layout.offset()) || !starts_pword(local_layout.offset()) || !column ||
        *column % *local_stride + whole > *local_stride) {
        return;
    }
    auto widened = [&](const math::tensor::TensorLayout& layout) {
        return math::tensor::TensorLayout(
            {layout.get_dim(0), sdfg::symbolic::integer(whole)}, layout.strides(), layout.offset()
        );
    };
    global_layout = widened(global_layout);
    local_layout = widened(local_layout);
}

void ProgramEmitter::zero_past_clip(
    const sdfg::tiles::TileCopyNode& copy, const std::optional<sdfg::tiles::TiledCopy>& clipped, const std::string& local
) {
    auto& tile = copy.plan().dst;
    auto declared = analysis::declaration(sdfg_, local);
    if (!declared || sdfg_.type(local).storage_type() != StorageType_L1()) {
        return;
    }
    auto bytes = static_cast<int64_t>(types::bit_width(declared->primitive_type()) / 8);
    auto constant = [&](const sdfg::symbolic::Expression& value) {
        return sdfg::symbolic::constant(
            sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(sdfg::symbolic::subs(value, counters_)))
        );
    };
    // The tile, and the part of it the copy fills, as rows of columns; a vector is one row.
    auto dims = tile.dims();
    if (dims < 1 || dims > 2 || bytes < 1 || !constant(tile.get_stride(dims - 1)) ||
        *constant(tile.get_stride(dims - 1)) != 1) {
        legality::unsupported("zeroing past a ragged tile of " + local + " other than rows of a matrix or a vector");
    }
    auto rows = dims == 2 ? constant(tile.get_dim(0)) : std::optional<int64_t>(1);
    auto columns = constant(tile.get_dim(dims - 1));
    auto stride = dims == 2 ? constant(tile.get_stride(0)) : columns;
    auto offset = constant(clipped ? clipped->dst.offset() : tile.offset());
    auto filled_rows = clipped ? (dims == 2 ? constant(clipped->dst.get_dim(0)) : std::optional<int64_t>(1))
                               : std::optional<int64_t>(0);
    auto filled_columns = clipped ? constant(clipped->dst.get_dim(dims - 1)) : std::optional<int64_t>(0);
    if (!rows || !columns || !stride || !offset || !filled_rows || !filled_columns) {
        legality::unsupported("zeroing past a ragged tile of " + local + " whose extents are not compile-time constants");
    }
    auto zero = [&](int64_t first_row, int64_t count, int64_t first_column, int64_t width) {
        if (count <= 0 || width <= 0) {
            return;
        }
        auto fence = "A.sync(buffers=[" + name(local) + "])";
        out_ << fence << std::endl;
        out_ << "with A.Invoke(core=None):" << std::endl;
        out_ << "    A.extern(\"" << ZERO_ROWS << "\", " << name(local) << ", " << count << ", " << width * bytes << ", "
             << (*offset + first_row * *stride + first_column) * bytes << ", " << *stride * bytes << ")" << std::endl;
        out_ << fence << std::endl;
        lang_.use_zero_rows();
    };
    // The rows the copy leaves out, whole, and the columns past those it fills in the rows it does.
    zero(*filled_rows, *rows - *filled_rows, 0, *columns);
    zero(0, *filled_rows, *filled_columns, *columns - *filled_columns);
}

namespace {

// The k-th matrix of a tile of a batch of matrices, as a plane of a three-dimensional array's.
math::tensor::TensorLayout plane_matrix(const math::tensor::TensorLayout& layout, int64_t k) {
    return math::tensor::TensorLayout(
        {layout.get_dim(1), layout.get_dim(2)},
        {layout.get_stride(1), layout.get_stride(2)},
        sdfg::symbolic::add(layout.offset(), sdfg::symbolic::mul(sdfg::symbolic::integer(k), layout.get_stride(0)))
    );
}

} // namespace

void ProgramEmitter::emit_block(structured_control_flow::Block& block) {
    auto& dataflow = block.dataflow();
    for (auto& node : dataflow.nodes()) {
        if (dynamic_cast<const data_flow::AccessNode*>(&node) || dynamic_cast<const data_flow::LibraryNode*>(&node)) {
            continue;
        }
        legality::unsupported("computation outside a datapath in a memory-managed region");
    }
    bool predicated = !predicates_.empty();
    for (auto* node : dataflow.library_nodes()) {
        if (auto copy = dynamic_cast<const sdfg::tiles::TileCopyNode*>(node)) {
            if (!copy->guard().trivial() && predicated) {
                legality::unsupported("a predicated tile copy of a ragged tile");
            }
            if (emit_tile_copy(block, *copy)) {
                continue;
            }
            auto plan = clip(*copy);
            bool in = copy->direction() == sdfg::tiles::CopyDirection::In;
            if (in && !copy->guard().trivial() && !fully_whole(*copy)) {
                auto local = analysis::operand(block, *copy, "_dst");
                auto global = analysis::operand(block, *copy, "_src");
                if (plan) {
                    widen_into_padding(*plan, global);
                }
                zero_past_clip(*copy, plan, local);
            }
            if (!plan) {
                continue;
            }
            auto global = analysis::operand(block, *copy, in ? "_src" : "_dst");
            auto local = analysis::operand(block, *copy, in ? "_dst" : "_src");
            widen_into_padding(*plan, global);
            if (auto gather = direct_gathers_ ? direct_gathers_->find(global) : decltype(direct_gathers_->end()){};
                direct_gathers_ && gather != direct_gathers_->end()) {
                if (!in) {
                    legality::unsupported("a copy into " + global + ", which the module does not hold");
                }
                emit_direct_gather(gather->second, global, local, plan->src, plan->dst);
                continue;
            }
            // The k-th matrix of a tile of a batch of matrices, as a plane of a three-dimensional array's.
            auto matrix = plane_matrix;
            auto matrices = [&]() {
                auto count = sdfg::symbolic::constant(plan->src.get_dim(0));
                if (!count) {
                    legality::unsupported(
                        "a tile of " + plan->src.get_dim(0)->__str__() +
                        " matrices, which is not a compile-time constant,"
                    );
                }
                return *count;
            };
            // Exact copies move rows of a matrix: a batch of them goes matrix by matrix, each as exact as its rows need.
            if (plan->src.dims() == 3 && plan->dst.dims() == 3 &&
                exact(block, *copy, matrix(plan->src, 0), matrix(plan->dst, 0))) {
                for (int64_t k = 0, count = matrices(); k < count; ++k) {
                    emit_exact_copy(global, local, matrix(plan->src, k), matrix(plan->dst, k), in);
                }
                continue;
            }
            if (exact(block, *copy, plan->src, plan->dst)) {
                emit_exact_copy(global, local, plan->src, plan->dst, in);
                continue;
            }
            auto emit_copy = [&](const math::tensor::TensorLayout& src,
                                 const math::tensor::TensorLayout& dst,
                                 std::string local_region = "") {
                auto global_region = region(global, src, SymEngine::null, predicated);
                if (local_region.empty()) {
                    local_region = region(local, dst, SymEngine::null, predicated);
                }
                auto destination = in ? local : global;
                out_ << "atomic.copy(" << (in ? global_region : local_region) << ", scope=" << scope(destination)
                     << ", output=" << (in ? local_region : global_region);
                if (copy->atom() == sdfg::tiles::CopyAtom::CpAsync) {
                    auto id = name(local) + "_" + std::to_string(transfers_++);
                    out_ << ", id=" << quoted(id);
                    open_.push_back({id, predicate()});
                } else if (!in) {
                    // alto may defer a copy out of a buffer past later writes to the buffer, such as the next tile's
                    // results the program computes into it: the program waits for the copy before it goes on.
                    auto id = name(local) + "_out" + std::to_string(transfers_++);
                    out_ << ", id=" << quoted(id) << where() << ")" << std::endl;
                    out_ << "A.waits(" << quoted(id) << ")" << std::endl;
                    return;
                }
                out_ << where() << ")" << std::endl;
            };
            // A tile of a batch of matrices whose rows follow each other in both buffers is a matrix of the batch's
            // rows, such as the heads of a token merged into one row: one copy.
            auto merged = [](const math::tensor::TensorLayout& layout) {
                return math::tensor::TensorLayout(
                    {layout.get_dim(0), sdfg::symbolic::mul(layout.get_dim(1), layout.get_dim(2))},
                    {layout.get_stride(0), layout.get_stride(2)},
                    layout.offset()
                );
            };
            auto contiguous = [](const math::tensor::TensorLayout& layout) {
                return sdfg::symbolic::
                    eq(sdfg::symbolic::expand(layout.get_stride(1)),
                       sdfg::symbolic::expand(sdfg::symbolic::mul(layout.get_dim(2), layout.get_stride(2))));
            };
            if (plan->src.dims() == 3 && plan->dst.dims() == 3 && contiguous(plan->src) && contiguous(plan->dst) &&
                within_rows(global, merged(plan->src))) {
                if (auto rows = merged_rows(local, merged(plan->dst))) {
                    emit_copy(merged(plan->src), merged(plan->dst), *rows);
                    continue;
                }
            }
            // Otherwise it copies matrix by matrix, such as all heads' rows of a core.
            if (plan->src.dims() == 3 && plan->dst.dims() == 3) {
                for (int64_t k = 0, count = matrices(); k < count; ++k) {
                    emit_copy(matrix(plan->src, k), matrix(plan->dst, k));
                }
                continue;
            }
            emit_copy(plan->src, plan->dst);
        } else if (auto copy = dynamic_cast<const math::tensor::TensorCopyNode*>(node)) {
            emit_tensor_copy(block, *copy);
        } else if (auto load = dynamic_cast<const library_nodes::ImcLoadNode*>(node)) {
            out_ << "atomic.load_imc(buffer="
                 << region(analysis::operand(block, *load, "_src"), load->layout(), SymEngine::null, predicated)
                 << ", imc=" << name(analysis::operand(block, *load, "_imc")) << where() << ")" << std::endl;
        } else if (dynamic_cast<const sdfg::tiles::PipelineCommitNode*>(node)) {
            committed_.push_back({groups_++, std::move(open_)});
            open_.clear();
        } else if (auto wait = dynamic_cast<const sdfg::tiles::PipelineWaitNode*>(node)) {
            while (committed_.size() > wait->keep_outstanding()) {
                waited_.insert(committed_.front().number);
                emit_waits(committed_.front().transfers);
                committed_.erase(committed_.begin());
            }
        } else {
            legality::unsupported("library node " + node->code().value() + " in a memory-managed region");
        }
    }
}

void ProgramEmitter::emit_direct_gather(
    const DirectGather& gather,
    const std::string& container,
    const std::string& local,
    const math::tensor::TensorLayout& src,
    const math::tensor::TensorLayout& dst
) {
    auto& shape = shapes_.at(container);
    auto& local_shape = shapes_.at(local);
    // The tile's first element in the block, which stores its tiles one after the other (as region() addresses them).
    auto index = *math::tensor::TensorLayout::partition_offset_into_dimensions(
        sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(sdfg::symbolic::subs(src.offset(), counters_))),
        {sdfg::symbolic::integer(shape.row_length), sdfg::symbolic::one()}
    );
    auto first = sdfg::symbolic::expand(
        sdfg::symbolic::
            add(sdfg::symbolic::mul(index[0], sdfg::symbolic::integer(shape.row_length)),
                sdfg::symbolic::
                    mul(SymEngine::div(index[1], sdfg::symbolic::integer(shape.tile_length)),
                        sdfg::symbolic::integer(shape.tile_rows * shape.tile_length)))
    );
    auto elements = shape.tile_rows * shape.tile_length;
    if (shape.tile_rows == 0 || src.dims() != 2 || !sdfg::symbolic::eq(src.get_dim(0), sdfg::symbolic::integer(shape.tile_rows)) ||
        !sdfg::symbolic::eq(src.get_dim(1), sdfg::symbolic::integer(shape.tile_length)) ||
        !SymEngine::is_a<SymEngine::Integer>(*first) || !sdfg::symbolic::eq(dst.offset(), sdfg::symbolic::zero()) ||
        local_shape.rows * local_shape.row_length < elements || !predicates_.empty()) {
        legality::unsupported(
            "the copy " + src.toStr() + " of " + container + ", which is not one whole tile of " +
            std::to_string(shape.tile_rows) + " x " + std::to_string(shape.tile_length) + " into L1,"
        );
    }
    auto offset = gather.constant + SymEngine::down_cast<const SymEngine::Integer&>(*first).as_int();
    auto buffers = gather.source + ", " + name(local) + ", _docc_status, " + gather.selector;
    out_ << "A.sync(buffers=[" << buffers << "])" << std::endl;
    out_ << "with A.Invoke(core=None):" << std::endl;
    out_ << "    A.extern(\"_docc_indexed_copy\", " << buffers << ", " << offset << ", " << gather.scale << ", -1, 0, "
         << gather.limit << ", " << elements << ")" << std::endl;
    out_ << "A.sync(buffers=[" << buffers << "])" << std::endl;
}

bool ProgramEmitter::pins(const std::string& source, const std::string& target) const {
    return sdfg_.type(source).storage_type() != StorageType_L1() &&
           sdfg_.type(target).storage_type() != StorageType_L1() && predicates_.empty();
}

void end_copy(sdfg::codegen::PrettyPrinter& out, AxScriptLanguageExtension& lang, bool pin) {
    if (!pin) {
        out << ")" << std::endl;
        return;
    }
    auto id = "\"_docc_copy" + std::to_string(lang.next_datapath()) + "\"";
    out << ", id=" << id << ")" << std::endl;
    out << "A.waits(" << id << ")" << std::endl;
}

void ProgramEmitter::emit_tensor_copy(structured_control_flow::Block& block, const math::tensor::TensorCopyNode& copy) {
    auto source = analysis::operand(block, copy, "X");
    auto target = analysis::operand(block, copy, "Y");
    auto& x = copy.layout_x();
    auto& y = copy.layout_y();
    if (x.dims() == 2 && y.dims() == 2 && sdfg::symbolic::eq(x.get_dim(0), y.get_dim(0)) &&
        sdfg::symbolic::eq(x.get_dim(1), y.get_dim(1)) && sdfg::symbolic::eq(x.get_stride(0), x.get_dim(1)) &&
        sdfg::symbolic::eq(y.get_stride(0), y.get_dim(1)) && sdfg::symbolic::eq(x.get_stride(1), sdfg::symbolic::one()) &&
        sdfg::symbolic::eq(y.get_stride(1), sdfg::symbolic::one())) {
        if (analysis::declaration(sdfg_, source)->primitive_type() !=
            analysis::declaration(sdfg_, target)->primitive_type()) {
            legality::unsupported("a tensor copy of incompatible element types");
        }
        if (sdfg::symbolic::eq(x.offset(), sdfg::symbolic::zero()) && sdfg::symbolic::eq(y.offset(), sdfg::symbolic::zero())) {
            auto rows = sdfg::symbolic::constant(x.get_dim(0));
            auto columns = sdfg::symbolic::constant(x.get_dim(1));
            if (!rows || !columns) {
                legality::unsupported("a tensor copy " + x.toStr() + " whose extents are not compile-time constants");
            }
            auto count = (*rows * *columns + 63) / 64;
            out_ << "atomic.copy(" << flat_buffer(source) << "[A.Ramp(0, 1, " << count << ")], scope=" << scope(target)
                 << ", output=" << flat_buffer(target) << "[A.Ramp(0, 1, " << count << ")]" << where();
            end_copy(out_, lang_, pins(source, target));
            return;
        }
        out_ << "atomic.copy(" << region(source, x) << ", scope=" << scope(target) << ", output=" << region(target, y)
             << where();
        end_copy(out_, lang_, pins(source, target));
        return;
    }
    if (sdfg_.type(source).storage_type() != StorageType_L1() ||
        sdfg_.type(target).storage_type() != StorageType_L1() || x.dims() != 2 || y.dims() != 2 ||
        !sdfg::symbolic::eq(x.get_dim(0), y.get_dim(0)) || !sdfg::symbolic::eq(x.get_dim(1), y.get_dim(1)) ||
        !sdfg::symbolic::eq(x.get_stride(0), sdfg::symbolic::one()) || !sdfg::symbolic::eq(y.get_stride(0), y.get_dim(1)) ||
        !sdfg::symbolic::eq(y.get_stride(1), sdfg::symbolic::one()) || !sdfg::symbolic::constant(x.get_dim(0)) ||
        *sdfg::symbolic::constant(x.get_dim(0)) % static_cast<int64_t>(PWORD_LANES) || !sdfg::symbolic::constant(x.get_dim(1)) ||
        *sdfg::symbolic::constant(x.get_dim(1)) % static_cast<int64_t>(PWORD_LANES) || !shapes_.contains(source) ||
        !shapes_.contains(target)) {
        legality::unsupported("a tensor copy other than an aligned matrix copy or two-dimensional L1 transpose");
    }
    auto element = analysis::declaration(sdfg_, source)->primitive_type();
    if ((element != types::PrimitiveType::Float && element != types::PrimitiveType::Int8) ||
        analysis::declaration(sdfg_, target)->primitive_type() != element) {
        legality::unsupported("a local transpose of incompatible element types");
    }
    math::tensor::TensorLayout physical({x.get_dim(1), x.get_dim(0)}, {x.get_stride(1), x.get_stride(0)}, x.offset());
    out_ << "atomic.vector_transpose(" << region(source, physical) << ", dim0=0, dim1=1, output=" << region(target, y)
         << where() << ")" << std::endl;
}

std::string ProgramEmitter::flat_buffer(const std::string& container) const {
    if (auto found = shapes_.find(container); found != shapes_.end()) {
        auto& shape = found->second;
        if (!shape.slots.empty()) {
            legality::unsupported("an exact copy of a slotted buffer");
        }
        return "atomic.reshape(" + name(container) + ", shape=(" + std::to_string(shape.rows * shape.row_length / 64) +
               ",))";
    }
    return name(container);
}

std::string ProgramEmitter::scalar_view(const std::string& buffer) const {
    return buffer + "_s";
}

bool ProgramEmitter::exact(
    structured_control_flow::Block& block,
    const sdfg::tiles::TileCopyNode& copy,
    const math::tensor::TensorLayout& src,
    const math::tensor::TensorLayout& dst
) const {
    // Results per row hold a PWORD per element on both sides: their copies move whole PWORDs.
    auto local = analysis::operand(block, copy, copy.direction() == sdfg::tiles::CopyDirection::In ? "_dst" : "_src");
    if (lang_.is_row_results(local) && vectors_.contains(local)) {
        return false;
    }
    // A float tile, one element per lane, whose rows start at a constant column within a PWORD, as a staged buffer
    // that aligns another column, is realigned too.
    auto misaligned = [](const math::tensor::TensorLayout& layout) {
        auto offset = sdfg::symbolic::constant(layout.offset());
        return layout.dims() == 2 && offset && *offset % static_cast<int64_t>(PWORD_LANES) != 0;
    };
    auto declared = analysis::declaration(sdfg_, local);
    bool floats = declared && declared->primitive_type() == types::PrimitiveType::Float;
    // So is a 32-bit vector that starts inside a PWORD, as a row of one.
    bool words = declared && types::bit_width(declared->primitive_type()) == 32;
    return analysis::needs_exact_copy(src) || analysis::needs_exact_copy(dst) ||
           (floats && (misaligned(src) || misaligned(dst))) ||
           (words && (misaligned_vector(src) || misaligned_vector(dst)));
}

void ProgramEmitter::emit_exact_buffers(structured_control_flow::Map& cores) {
    scratch_pwords_ = 0;
    std::set<std::string> locals;
    visitor::for_each_block(cores.root(), [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            auto copy = dynamic_cast<const sdfg::tiles::TileCopyNode*>(node);
            if (!copy) {
                continue;
            }
            bool in = copy->direction() == sdfg::tiles::CopyDirection::In;
            auto global = analysis::operand(block, *copy, in ? "_src" : "_dst");
            // A ragged tile may clip a copy of whole PWORDs to one that is not, unless the copy moves whole PWORDs
            // into padding.
            auto plan = copy->plan();
            widen_into_padding(plan, global);
            // A batch of matrices whose first is exact goes matrix by matrix (see emit_block).
            if (plan.src.dims() == 3 && plan.dst.dims() == 3) {
                auto src = plane_matrix(plan.src, 0);
                auto dst = plane_matrix(plan.dst, 0);
                if (exact(block, *copy, src, dst)) {
                    plan.src = src;
                    plan.dst = dst;
                }
            }
            auto width = plan.src.dims() == 2 ? sdfg::symbolic::constant(plan.src.get_dim(1)) : std::nullopt;
            bool widened = transformations::row_length(sdfg_, global) && width &&
                           *width % static_cast<int64_t>(PWORD_LANES) == 0;
            if ((copy->guard().trivial() || widened) && !exact(block, *copy, plan.src, plan.dst)) {
                continue;
            }
            locals.insert(analysis::operand(block, *copy, in ? "_dst" : "_src"));
            // Between two L1 arrays, the RISC-V copies the elements directly (see emit_exact_copy).
            if (sdfg_.type(global).storage_type() == StorageType_L1()) {
                locals.insert(global);
                continue;
            }
            scratch_pwords_ = std::max(scratch_pwords_, analysis::exact_span_bound(as_rows(plan.src)));
        }
    });
    if (locals.empty()) {
        return;
    }
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    auto scratch = "_docc_scratch" + core_suffix_;
    if (scratch_pwords_ > 0) {
        out_ << scratch << " = A.alloc_buffer((" << scratch_pwords_ << ",), \"float32x64\", scope=A.L1)" << std::endl;
        region_buffers_.push_back(scratch);
        out_ << scalar_view(scratch) << " = A.alloc_buffer((" << scratch_pwords_ * lanes
             << ",), \"float32\", scope=A.L1, data=" << scratch << ".data)" << std::endl;
    }
    for (auto& local : locals) {
        auto shape = shapes_.find(local);
        auto vector = vectors_.find(local);
        bool l1_words = sdfg_.type(local).storage_type() == StorageType_L1() &&
                        types::bit_width(analysis::declaration(sdfg_, local)->primitive_type()) == 32;
        int64_t elements = 0;
        if (l1_words && shape != shapes_.end()) {
            // Planes of rows, as a three-dimensional tile's, lie one after the other.
            elements = shape->second.rows * shape->second.row_length;
            for (auto slots : shape->second.slots) {
                elements *= slots;
            }
        } else if (l1_words && vector != vectors_.end() && !lang_.is_row_results(local)) {
            elements = (vector->second.second + lanes - 1) / lanes * lanes;
        } else {
            legality::unsupported("an exact copy of " + local + ", which is not a 32-bit L1 matrix or vector,");
        }
        out_ << scalar_view(name(local)) << " = A.alloc_buffer((" << elements
             << ",), \"float32\", scope=A.L1, data=" << name(local) << ".data)" << std::endl;
    }
}

void ProgramEmitter::emit_exact_copy(
    const std::string& global,
    const std::string& local,
    const math::tensor::TensorLayout& global_vector_or_rows,
    const math::tensor::TensorLayout& local_vector_or_rows,
    bool in
) {
    auto global_layout = as_rows(global_vector_or_rows);
    auto local_layout = as_rows(local_vector_or_rows);
    if (types::bit_width(analysis::declaration(sdfg_, global)->primitive_type()) != 32 || !predicates_.empty() ||
        local_layout.dims() != 2 || !sdfg::symbolic::eq(local_layout.get_stride(1), sdfg::symbolic::one()) ||
        !sdfg::symbolic::eq(local_layout.get_dim(0), global_layout.get_dim(0)) ||
        !sdfg::symbolic::eq(local_layout.get_dim(1), global_layout.get_dim(1))) {
        legality::unsupported("an exact copy other than an unpredicated row rectangle of 32-bit elements");
    }
    if (sdfg_.type(global).storage_type() == StorageType_L1()) {
        // Both arrays are the core's own: the RISC-V copies the rectangle between them, which no DMA moves.
        auto fence = "A.sync(buffers=[" + name(global) + ", " + scalar_view(name(global)) + ", " + name(local) + ", " +
                     scalar_view(name(local)) + "])";
        std::string from = scalar_view(name(global)), to = scalar_view(name(local));
        std::string from_offset = expression(global_layout.offset()), to_offset = expression(local_layout.offset());
        std::string from_stride = expression(global_layout.get_stride(0)),
                    to_stride = expression(local_layout.get_stride(0));
        if (!in) {
            std::swap(from, to);
            std::swap(from_offset, to_offset);
            std::swap(from_stride, to_stride);
        }
        out_ << fence << std::endl;
        out_ << "with A.Invoke(core=None):" << std::endl;
        out_ << "    A.extern(\"" << COPY_ROWS << "\", " << from << ", " << to << ", "
             << expression(global_layout.get_dim(0)) << ", " << expression(global_layout.get_dim(1)) << ", "
             << from_offset << ", " << from_stride << ", " << to_offset << ", " << to_stride << ")" << std::endl;
        out_ << fence << std::endl;
        lang_.use_copy_rows();
        return;
    }
    // At the counters' values this emission takes. In a device loop a copy into L1 may start at another lane in each
    // iteration: it moves the most PWORDs any tile covers, which emit_loop keeps within the array (see
    // exact_span_fits), and takes the lane at run time. A copy out writes its span back, so its lane is fixed.
    math::tensor::TensorLayout at_counters(
        global_layout.shape(),
        global_layout.strides(),
        sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(sdfg::symbolic::subs(global_layout.offset(), counters_)))
    );
    auto span = analysis::exact_span(at_counters);
    if (!sdfg::symbolic::constant(span.residue) && !in) {
        legality::unsupported("an exact copy out of " + local + " whose tiles start at different lanes within a loop");
    }
    auto scratch = "_docc_scratch" + core_suffix_;
    auto pwords = std::to_string(span.pwords);
    auto global_span = flat_buffer(global) + "[A.Ramp(" +
                       lang_.expression(sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(span.first))) + ", 1, " +
                       pwords + ")]";
    auto scratch_span = scratch + "[A.Ramp(0, 1, " + pwords + ")]";
    auto fence = "A.sync(buffers=[" + scratch + ", " + scalar_view(scratch) + ", " + name(local) + ", " +
                 scalar_view(name(local)) + "])";
    // A store overlays the rectangle on what the span holds, so it reads the span too. alto does not order writes to
    // the scratch span after each other, nor the C function's accesses through its view, so the DMAs are pinned.
    out_ << "atomic.copy(" << global_span << ", scope=A.L1, output=" << scratch_span;
    end_copy(out_, lang_, true);
    out_ << fence << std::endl;
    std::string from = scalar_view(scratch), to = scalar_view(name(local));
    // The span is at the counters' values already.
    std::string from_offset = lang_.expression(span.residue), to_offset = expression(local_layout.offset());
    std::string from_stride = expression(global_layout.get_stride(0)),
                to_stride = expression(local_layout.get_stride(0));
    if (!in) {
        std::swap(from, to);
        std::swap(from_offset, to_offset);
        std::swap(from_stride, to_stride);
    }
    out_ << "with A.Invoke(core=None):" << std::endl;
    out_ << "    A.extern(\"" << COPY_ROWS << "\", " << from << ", " << to << ", "
         << expression(global_layout.get_dim(0)) << ", " << expression(global_layout.get_dim(1)) << ", " << from_offset
         << ", " << from_stride << ", " << to_offset << ", " << to_stride << ")" << std::endl;
    out_ << fence << std::endl;
    if (!in) {
        out_ << "atomic.copy(" << scratch_span << ", scope=" << scope(global) << ", output=" << global_span;
        end_copy(out_, lang_, true);
    }
    lang_.use_copy_rows();
}

void ProgramEmitter::emit_waits(const std::vector<Transfer>& transfers) {
    std::vector<std::pair<std::string, std::vector<std::string>>> waits; // predicate, ids
    for (auto& transfer : transfers) {
        auto it = std::find_if(waits.begin(), waits.end(), [&](auto& wait) {
            return wait.first == transfer.predicate;
        });
        if (it == waits.end()) {
            waits.push_back({transfer.predicate, {transfer.id}});
        } else {
            it->second.push_back(transfer.id);
        }
    }
    for (auto& [condition, ids] : waits) {
        if (!condition.empty()) {
            out_ << "if " << condition << ":" << std::endl;
            out_.changeIndent(+4);
        }
        // One wait per copy: a wait naming several copies on one DMA consumes only one of their tokens.
        for (auto& id : ids) {
            out_ << "A.waits(" << quoted(id) << ")" << std::endl;
        }
        if (!condition.empty()) {
            out_.changeIndent(-4);
        }
    }
}

void ProgramEmitter::wait_all() {
    std::vector<Transfer> transfers;
    for (auto& group : committed_) {
        waited_.insert(group.number);
        transfers.insert(transfers.end(), group.transfers.begin(), group.transfers.end());
    }
    transfers.insert(transfers.end(), open_.begin(), open_.end());
    committed_.clear();
    open_.clear();
    emit_waits(transfers);
}

} // namespace docc::target::axelera::codegen
