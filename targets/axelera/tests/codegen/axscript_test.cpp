#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <functional>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/codegen/dispatchers/node_dispatcher_registry.h>
#include <sdfg/data_flow/library_nodes/math/cmath/cmath_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/reordering/passes/loop_fusion/loop_fusion_pass.h>
#include <sdfg/scheduling/loops/loop_scheduling_pass.h>
#include <sdfg/serializer/json_serializer.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/tiles/plugin.h>

#include "docc/target/axelera/analysis/datapath_nest.h"
#include "docc/target/axelera/codegen/datapath.h"
#include "docc/target/axelera/codegen/language_extension.h"
#include "docc/target/axelera/legality/datapath.h"
#include "testing.h"

using namespace sdfg;
using namespace docc::target::axelera::test;
namespace axelera = docc::target::axelera;

namespace {

using MakeNode = std::function<data_flow::CodeNode&(builder::StructuredSDFGBuilder&, structured_control_flow::Block&)>;

bool is_literal(const std::string& input) {
    return std::isdigit(static_cast<unsigned char>(input.front())) || input.front() == '-';
}

/// out[i] = node(inputs[0][i], ...) for i < n, as the Python frontend emits elementwise array operations.
/// Inputs starting with a digit or a minus sign are float constants.
std::unique_ptr<StructuredSDFG> elementwise(int64_t n, const MakeNode& make_node, const std::vector<std::string>& inputs) {
    builder::StructuredSDFGBuilder builder("ew", FunctionType_CPU);
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer ptr(f32);
    for (auto& input : inputs) {
        if (!is_literal(input) && !builder.subject().exists(input)) {
            builder.add_container(input, ptr, true);
        }
    }
    builder.add_container("out", ptr, true);
    builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));

    auto i = sdfg::symbolic::symbol("i");
    auto& map = builder.add_map(
        builder.subject().root(),
        i,
        sdfg::symbolic::Lt(i, sdfg::symbolic::integer(n)),
        sdfg::symbolic::integer(0),
        sdfg::symbolic::add(i, sdfg::symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block = builder.add_block(map.root());
    auto& node = make_node(builder, block);
    for (size_t k = 0; k < inputs.size(); ++k) {
        auto connector = "_in" + std::to_string(k + 1);
        if (is_literal(inputs[k])) {
            builder
                .add_computational_memlet(block, builder.add_constant(block, inputs[k], f32), node, connector, {}, f32);
        } else {
            builder.add_computational_memlet(block, builder.add_access(block, inputs[k]), node, connector, {i}, ptr);
        }
    }
    builder.add_computational_memlet(block, node, "_out", builder.add_access(block, "out"), {i}, ptr);
    builder.add_return(builder.subject().root(), "");
    return builder.move();
}

std::unique_ptr<StructuredSDFG> elementwise(int64_t n, data_flow::TaskletCode code, const std::vector<std::string>& inputs) {
    auto make_tasklet = [&](builder::StructuredSDFGBuilder& builder,
                            structured_control_flow::Block& block) -> data_flow::CodeNode& {
        std::vector<std::string> connectors;
        for (size_t k = 0; k < inputs.size(); ++k) {
            connectors.push_back("_in" + std::to_string(k + 1));
        }
        return builder.add_tasklet(block, code, "_out", connectors);
    };
    return elementwise(n, make_tasklet, inputs);
}

std::unique_ptr<StructuredSDFG> elementwise(int64_t n, math::cmath::CMathFunction function, const std::string& input) {
    auto make_cmath = [&](builder::StructuredSDFGBuilder& builder,
                          structured_control_flow::Block& block) -> data_flow::CodeNode& {
        return builder
            .add_library_node<math::cmath::CMathNode>(block, DebugInfo(), function, types::PrimitiveType::Float);
    };
    return elementwise(n, make_cmath, {input});
}

/// out[i] = inputs[0][i] * inputs[1][i] + inputs[2][i] for i < n, the product rounded, as docc emits a * b + c
/// without fusing it (fuse_fma=False). Inputs starting with a digit or a minus sign are float constants.
std::unique_ptr<StructuredSDFG> multiply_add(int64_t n, const std::vector<std::string>& inputs) {
    builder::StructuredSDFGBuilder builder("ew", FunctionType_CPU);
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer ptr(f32);
    for (auto& input : inputs) {
        if (!is_literal(input) && !builder.subject().exists(input)) {
            builder.add_container(input, ptr, true);
        }
    }
    builder.add_container("out", ptr, true);
    builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));

    auto i = sdfg::symbolic::symbol("i");
    auto& map = builder.add_map(
        builder.subject().root(),
        i,
        sdfg::symbolic::Lt(i, sdfg::symbolic::integer(n)),
        sdfg::symbolic::integer(0),
        sdfg::symbolic::add(i, sdfg::symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block = builder.add_block(map.root());
    auto [multiply, add] = builder.add_multiply_add(block, types::PrimitiveType::Float);
    auto connect = [&](const std::string& input, data_flow::Tasklet& node, const std::string& connector) {
        if (is_literal(input)) {
            builder.add_computational_memlet(block, builder.add_constant(block, input, f32), node, connector, {}, f32);
        } else {
            builder.add_computational_memlet(block, builder.add_access(block, input), node, connector, {i}, ptr);
        }
    };
    connect(inputs.at(0), multiply, "_in1");
    connect(inputs.at(1), multiply, "_in2");
    connect(inputs.at(2), add, "_in2");
    builder.add_computational_memlet(block, add, "_out", builder.add_access(block, "out"), {i}, ptr);
    builder.add_return(builder.subject().root(), "");
    return builder.move();
}

/// out[0] = reduction of a[k] for k < n starting from @p start, as the Python frontend emits np.sum/max/min.
std::unique_ptr<StructuredSDFG>
reduction(int64_t n, structured_control_flow::ReductionOperation operation, const std::string& start) {
    using structured_control_flow::ReductionOperation;
    builder::StructuredSDFGBuilder builder("red", FunctionType_CPU);
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer ptr(f32);
    builder.add_container("a", ptr, true);
    builder.add_container("out", ptr, true);
    builder.add_container("acc", f32);
    builder.add_container("k", types::Scalar(types::PrimitiveType::Int64));
    auto& root = builder.subject().root();

    auto& init = builder.add_block(root);
    auto& set = builder.add_tasklet(init, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(init, builder.add_constant(init, start, f32), set, "_in", {}, f32);
    builder.add_computational_memlet(init, set, "_out", builder.add_access(init, "acc"), {}, f32);

    auto k = sdfg::symbolic::symbol("k");
    auto& loop = builder.add_reduce(
        root,
        k,
        sdfg::symbolic::Lt(k, sdfg::symbolic::integer(n)),
        sdfg::symbolic::integer(0),
        sdfg::symbolic::add(k, sdfg::symbolic::integer(1)),
        {{operation, "acc"}},
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body = builder.add_block(loop.root());
    data_flow::CodeNode* combine;
    if (operation == ReductionOperation::Add) {
        combine = &builder.add_tasklet(body, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    } else {
        auto function = operation == ReductionOperation::Max ? math::cmath::CMathFunction::fmax
                                                             : math::cmath::CMathFunction::fmin;
        combine =
            &builder.add_library_node<math::cmath::CMathNode>(body, DebugInfo(), function, types::PrimitiveType::Float);
    }
    builder.add_computational_memlet(body, builder.add_access(body, "a"), *combine, "_in1", {k}, ptr);
    builder.add_computational_memlet(body, builder.add_access(body, "acc"), *combine, "_in2", {}, f32);
    builder.add_computational_memlet(body, *combine, "_out", builder.add_access(body, "acc"), {}, f32);

    auto& writeback = builder.add_block(root);
    auto& store = builder.add_tasklet(writeback, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(writeback, builder.add_access(writeback, "acc"), store, "_in", {}, f32);
    builder
        .add_computational_memlet(writeback, store, "_out", builder.add_access(writeback, "out"), {sdfg::symbolic::zero()}, ptr);
    builder.add_return(root, "");
    return builder.move();
}

/// q[i] = a[i] as int8 for i < n, rounded by rint first if @p round, as quantization emits it.
std::unique_ptr<StructuredSDFG> narrowing(int64_t n, bool round) {
    builder::StructuredSDFGBuilder builder("narrow", FunctionType_CPU);
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer f32_pointer(f32);
    types::Pointer i8_pointer{types::Scalar(types::PrimitiveType::Int8)};
    builder.add_container("a", f32_pointer, true);
    builder.add_container("q", i8_pointer, true);
    builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
    builder.add_container("t", f32);
    auto i = sdfg::symbolic::symbol("i");
    auto& map = builder.add_map(
        builder.subject().root(),
        i,
        sdfg::symbolic::Lt(i, sdfg::symbolic::integer(n)),
        sdfg::symbolic::integer(0),
        sdfg::symbolic::add(i, sdfg::symbolic::integer(1)),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block = builder.add_block(map.root());
    auto& store = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    if (round) {
        auto& rint = builder.add_library_node<
            math::cmath::CMathNode>(block, DebugInfo(), math::cmath::CMathFunction::rint, types::PrimitiveType::Float);
        builder.add_computational_memlet(block, builder.add_access(block, "a"), rint, "_in1", {i}, f32_pointer);
        auto& t = builder.add_access(block, "t");
        builder.add_computational_memlet(block, rint, "_out", t, {}, f32);
        builder.add_computational_memlet(block, t, store, "_in", {}, f32);
    } else {
        builder.add_computational_memlet(block, builder.add_access(block, "a"), store, "_in", {i}, f32_pointer);
    }
    builder.add_computational_memlet(block, store, "_out", builder.add_access(block, "q"), {i}, i8_pointer);
    builder.add_return(builder.subject().root(), "");
    return builder.move();
}

/// The block of a nest of maps over i < @p rows and j < @p columns in @p scope (the root if null), as the Python
/// frontend emits matrix operations.
structured_control_flow::Block& matrix_nest(
    builder::StructuredSDFGBuilder& builder,
    int64_t rows,
    int64_t columns,
    structured_control_flow::Sequence* scope = nullptr
) {
    if (!scope) {
        scope = &builder.subject().root();
    }
    for (auto [name, count] : {std::pair{"i", rows}, std::pair{"j", columns}}) {
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
        auto indvar = sdfg::symbolic::symbol(name);
        auto& map = builder.add_map(
            *scope,
            indvar,
            sdfg::symbolic::Lt(indvar, sdfg::symbolic::integer(count)),
            sdfg::symbolic::zero(),
            sdfg::symbolic::add(indvar, sdfg::symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        scope = &map.root();
    }
    return builder.add_block(*scope);
}

/// out = a + b for row-major @p rows x @p columns matrices whose rows start @p row_stride elements apart (@p columns
/// if 0); b is read transposed if @p transposed.
std::unique_ptr<StructuredSDFG> matrix_add(int64_t rows, int64_t columns, bool transposed, int64_t row_stride = 0) {
    builder::StructuredSDFGBuilder builder("madd", FunctionType_CPU);
    types::Pointer ptr{types::Scalar(types::PrimitiveType::Float)};
    for (auto name : {"a", "b", "out"}) {
        builder.add_container(name, ptr, true);
    }
    auto& block = matrix_nest(builder, rows, columns);
    auto i = sdfg::symbolic::symbol("i");
    auto j = sdfg::symbolic::symbol("j");
    auto element = sdfg::symbolic::add(sdfg::symbolic::mul(i, sdfg::symbolic::integer(row_stride ? row_stride : columns)), j);
    auto transposed_element = sdfg::symbolic::add(sdfg::symbolic::mul(j, sdfg::symbolic::integer(rows)), i);

    auto& add = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, builder.add_access(block, "a"), add, "_in1", {element}, ptr);
    builder.add_computational_memlet(
        block, builder.add_access(block, "b"), add, "_in2", {transposed ? transposed_element : element}, ptr
    );
    builder.add_computational_memlet(block, add, "_out", builder.add_access(block, "out"), {element}, ptr);
    builder.add_return(builder.subject().root(), "");
    return builder.move();
}

/// out = a * s for a row-major @p rows x @p columns matrix a, where s holds the largest magnitude of each row of a
/// (@p per_row) or of each column, as per-row and per-column quantization scales are computed and applied.
std::unique_ptr<StructuredSDFG> scaled_by_absmax(int64_t rows, int64_t columns, bool per_row) {
    builder::StructuredSDFGBuilder builder("absmax", FunctionType_CPU);
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer ptr(f32);
    types::Array scales(f32, sdfg::symbolic::integer(per_row ? rows : columns));
    builder.add_container("a", ptr, true);
    builder.add_container("out", ptr, true);
    builder.add_container("s", scales);
    builder.add_container("acc", f32);
    builder.add_container("magnitude", f32);
    for (auto name : {"x", "y"}) {
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
    }
    auto& root = builder.subject().root();
    auto x = sdfg::symbolic::symbol("x");
    auto y = sdfg::symbolic::symbol("y");
    auto& nest = builder.add_map(
        root,
        x,
        sdfg::symbolic::Lt(x, sdfg::symbolic::integer(per_row ? rows : columns)),
        sdfg::symbolic::zero(),
        sdfg::symbolic::add(x, sdfg::symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& init = builder.add_block(nest.root());
    auto& set = builder.add_tasklet(init, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(init, builder.add_constant(init, "-inf", f32), set, "_in", {}, f32);
    builder.add_computational_memlet(init, set, "_out", builder.add_access(init, "acc"), {}, f32);
    auto& reduce = builder.add_reduce(
        nest.root(),
        y,
        sdfg::symbolic::Lt(y, sdfg::symbolic::integer(per_row ? columns : rows)),
        sdfg::symbolic::zero(),
        sdfg::symbolic::add(y, sdfg::symbolic::one()),
        {{structured_control_flow::ReductionOperation::Max, "acc"}},
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body = builder.add_block(reduce.root());
    auto element = per_row ? sdfg::symbolic::add(sdfg::symbolic::mul(x, sdfg::symbolic::integer(columns)), y)
                           : sdfg::symbolic::add(sdfg::symbolic::mul(y, sdfg::symbolic::integer(columns)), x);
    auto cmath = [&](math::cmath::CMathFunction function) -> data_flow::CodeNode& {
        return builder
            .add_library_node<math::cmath::CMathNode>(body, DebugInfo(), function, types::PrimitiveType::Float);
    };
    auto& abs = cmath(math::cmath::CMathFunction::fabs);
    builder.add_computational_memlet(body, builder.add_access(body, "a"), abs, "_in1", {element}, ptr);
    auto& magnitude = builder.add_access(body, "magnitude");
    builder.add_computational_memlet(body, abs, "_out", magnitude, {}, f32);
    auto& max = cmath(math::cmath::CMathFunction::fmax);
    builder.add_computational_memlet(body, magnitude, max, "_in1", {}, f32);
    builder.add_computational_memlet(body, builder.add_access(body, "acc"), max, "_in2", {}, f32);
    builder.add_computational_memlet(body, max, "_out", builder.add_access(body, "acc"), {}, f32);
    auto& writeback = builder.add_block(nest.root());
    auto& store = builder.add_tasklet(writeback, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(writeback, builder.add_access(writeback, "acc"), store, "_in", {}, f32);
    builder.add_computational_memlet(writeback, store, "_out", builder.add_access(writeback, "s"), {x}, scales);

    auto& block = matrix_nest(builder, rows, columns);
    auto i = sdfg::symbolic::symbol("i");
    auto j = sdfg::symbolic::symbol("j");
    auto matrix_element = sdfg::symbolic::add(sdfg::symbolic::mul(i, sdfg::symbolic::integer(columns)), j);
    auto& scale = builder.add_tasklet(block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, builder.add_access(block, "a"), scale, "_in1", {matrix_element}, ptr);
    builder.add_computational_memlet(block, builder.add_access(block, "s"), scale, "_in2", {per_row ? i : j}, scales);
    builder.add_computational_memlet(block, scale, "_out", builder.add_access(block, "out"), {matrix_element}, ptr);
    builder.add_return(root, "");
    return builder.move();
}

/// `a - np.max(a, axis=1)[:, None]` (or with np.sum) as the Python frontend emits it: a malloc'd temporary that a
/// map fills with the identity, then a map over the rows whose Reduce accumulates each row into its element, which
/// the subtraction reads per row. If @p normalized, `a / np.sqrt(np.sum(a, axis=1)[:, None] + 1e-6)` instead: a map
/// over the rows computes each row's scale into a second temporary, which the division reads per row. If @p squares,
/// each row sums the squares of its elements into the accumulator, `tmp[x] = a * a + tmp[x]`.
std::unique_ptr<StructuredSDFG>
subtract_row_reduction(int64_t rows, int64_t columns, bool max, bool normalized = false, bool squares = false) {
    builder::StructuredSDFGBuilder builder("subtract_row", FunctionType_CPU);
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer ptr(f32);
    builder.add_container("a", ptr, true);
    builder.add_container("out", ptr, true);
    builder.add_container("tmp", ptr);
    for (auto name : {"x", "y", "k"}) {
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
    }
    auto& root = builder.subject().root();
    auto& allocation = builder.add_block(root);
    auto& malloc = builder.add_library_node<stdlib::MallocNode>(allocation, DebugInfo(), sdfg::symbolic::integer(rows * 4));
    builder.add_computational_memlet(allocation, malloc, "_ret", builder.add_access(allocation, "tmp"), {}, ptr);

    auto map_over = [&](structured_control_flow::Sequence& scope,
                        const std::string& name,
                        int64_t count) -> structured_control_flow::Map& {
        auto indvar = sdfg::symbolic::symbol(name);
        return builder.add_map(
            scope,
            indvar,
            sdfg::symbolic::Lt(indvar, sdfg::symbolic::integer(count)),
            sdfg::symbolic::zero(),
            sdfg::symbolic::add(indvar, sdfg::symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
    };
    auto y = sdfg::symbolic::symbol("y");
    auto& fill = builder.add_block(map_over(root, "y", rows).root());
    auto& identity = builder.add_tasklet(fill, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(fill, builder.add_constant(fill, max ? "-inf" : "0.0", f32), identity, "_in", {}, f32);
    builder.add_computational_memlet(fill, identity, "_out", builder.add_access(fill, "tmp"), {y}, ptr);

    auto x = sdfg::symbolic::symbol("x");
    auto k = sdfg::symbolic::symbol("k");
    auto& reduce = builder.add_reduce(
        map_over(root, "x", rows).root(),
        k,
        sdfg::symbolic::Lt(k, sdfg::symbolic::integer(columns)),
        sdfg::symbolic::zero(),
        sdfg::symbolic::add(k, sdfg::symbolic::one()),
        {{max ? structured_control_flow::ReductionOperation::Max : structured_control_flow::ReductionOperation::Add,
          "tmp"}},
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& body = builder.add_block(reduce.root());
    data_flow::CodeNode* combine = nullptr;
    data_flow::Tasklet* square = nullptr;
    if (max) {
        combine = &builder.add_library_node<
            math::cmath::CMathNode>(body, DebugInfo(), math::cmath::CMathFunction::fmax, types::PrimitiveType::Float);
    } else if (squares) {
        auto [multiply, add] = builder.add_multiply_add(body, types::PrimitiveType::Float);
        square = &multiply;
        combine = &add;
    } else {
        combine = &builder.add_tasklet(body, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    }
    auto element = sdfg::symbolic::add(sdfg::symbolic::mul(x, sdfg::symbolic::integer(columns)), k);
    if (squares) {
        auto& a = builder.add_access(body, "a");
        builder.add_computational_memlet(body, a, *square, "_in1", {element}, ptr);
        builder.add_computational_memlet(body, a, *square, "_in2", {element}, ptr);
        builder.add_computational_memlet(body, builder.add_access(body, "tmp"), *combine, "_in2", {x}, ptr);
    } else {
        builder.add_computational_memlet(body, builder.add_access(body, "tmp"), *combine, "_in1", {x}, ptr);
        builder.add_computational_memlet(body, builder.add_access(body, "a"), *combine, "_in2", {element}, ptr);
    }
    builder.add_computational_memlet(body, *combine, "_out", builder.add_access(body, "tmp"), {x}, ptr);

    if (normalized) {
        builder.add_container("scale", ptr);
        builder.add_container("shifted", f32);
        builder.add_container("norm", f32);
        builder.add_container("z", types::Scalar(types::PrimitiveType::Int64));
        auto& scale_allocation = builder.add_block(root);
        auto& scale_malloc =
            builder.add_library_node<stdlib::MallocNode>(scale_allocation, DebugInfo(), sdfg::symbolic::integer(rows * 4));
        builder.add_computational_memlet(
            scale_allocation, scale_malloc, "_ret", builder.add_access(scale_allocation, "scale"), {}, ptr
        );
        auto z = sdfg::symbolic::symbol("z");
        auto& per_row = builder.add_block(map_over(root, "z", rows).root());
        auto& add = builder.add_tasklet(per_row, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(per_row, builder.add_access(per_row, "tmp"), add, "_in1", {z}, ptr);
        builder.add_computational_memlet(per_row, builder.add_constant(per_row, "1e-06", f32), add, "_in2", {}, f32);
        auto& shifted = builder.add_access(per_row, "shifted");
        builder.add_computational_memlet(per_row, add, "_out", shifted, {}, f32);
        auto& sqrt = builder.add_library_node<
            math::cmath::CMathNode>(per_row, DebugInfo(), math::cmath::CMathFunction::sqrt, types::PrimitiveType::Float);
        builder.add_computational_memlet(per_row, shifted, sqrt, "_in1", {}, f32);
        auto& norm = builder.add_access(per_row, "norm");
        builder.add_computational_memlet(per_row, sqrt, "_out", norm, {}, f32);
        auto& invert = builder.add_tasklet(per_row, data_flow::TaskletCode::fp_div, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(per_row, builder.add_constant(per_row, "1.0", f32), invert, "_in1", {}, f32);
        builder.add_computational_memlet(per_row, norm, invert, "_in2", {}, f32);
        builder.add_computational_memlet(per_row, invert, "_out", builder.add_access(per_row, "scale"), {z}, ptr);
    }

    auto& block = matrix_nest(builder, rows, columns);
    auto i = sdfg::symbolic::symbol("i");
    auto matrix_element = sdfg::symbolic::add(sdfg::symbolic::mul(i, sdfg::symbolic::integer(columns)), sdfg::symbolic::symbol("j"));
    auto& combine_row = builder.add_tasklet(
        block, normalized ? data_flow::TaskletCode::fp_mul : data_flow::TaskletCode::fp_sub, "_out", {"_in1", "_in2"}
    );
    builder.add_computational_memlet(block, builder.add_access(block, "a"), combine_row, "_in1", {matrix_element}, ptr);
    builder.add_computational_memlet(
        block, builder.add_access(block, normalized ? "scale" : "tmp"), combine_row, "_in2", {i}, ptr
    );
    builder
        .add_computational_memlet(block, combine_row, "_out", builder.add_access(block, "out"), {matrix_element}, ptr);
    builder.add_return(root, "");
    return builder.move();
}

/// The option axelera.arch naming @p arch, if any.
Options arch_options(const std::string& arch) {
    Options options;
    if (!arch.empty()) {
        options.set(std::string(axelera::ARCH.key), arch);
    }
    return options;
}

/// Schedules @p sdfg for @p cores AI cores of @p arch (DOCC_AXELERA_ARCH, else Metis, unless named); with @p l2, the
/// steps hand each other buffers in L2. A row splits
/// over cores down to chunks of
/// @p min_core_pwords, so that small vectors show the split.
void schedule_for_axelera(
    StructuredSDFG& sdfg,
    int64_t cores = 1,
    bool l2 = false,
    const std::string& arch = "",
    bool rows = true,
    int64_t min_core_pwords = 2,
    bool fuse_programs = true
) {
    builder::StructuredSDFGBuilder builder(sdfg);
    auto options = arch_options(arch);
    options.set(std::string(axelera::NUM_CORES.key), cores);
    options.set(std::string(axelera::MIN_CORE_PWORDS.key), min_core_pwords);
    sdfg::analysis::AnalysisManager analysis_manager(sdfg, options);
    axelera::scheduling::LoopScheduler scheduler({.fuse_programs = fuse_programs, .fuse_rows = rows, .l2_handoffs = l2});
    sdfg::scheduling::loops::LoopSchedulingPass pass({&scheduler}, nullptr);
    pass.run(builder, analysis_manager);
}

std::string generate_axscript(StructuredSDFG& sdfg, const std::string& arch = "") {
    // The analysis manager refers to its options.
    auto options = arch_options(arch);
    sdfg::analysis::AnalysisManager analysis_manager(sdfg, options);
    auto instrumentation_plan = sdfg::codegen::InstrumentationPlan::none(sdfg);
    auto arg_capture_plan = sdfg::codegen::ArgCapturePlan::none(sdfg);
    axelera::codegen::AxScriptCodeGenerator generator(sdfg, analysis_manager, *instrumentation_plan, *arg_capture_plan);
    generator.generate();
    std::ostringstream out;
    generator.emit_main_source(out, "");
    // Lets alto check the generated modules outside the test.
    if (auto directory = std::getenv("DOCC_AXSCRIPT_DUMP")) {
        auto test = testing::UnitTest::GetInstance()->current_test_info()->name();
        std::ofstream(std::string(directory) + "/" + test + ".py") << out.str();
    }
    return out.str();
}

std::string error_of(StructuredSDFG& sdfg, const std::string& arch = "") {
    try {
        generate_axscript(sdfg, arch);
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

/// Checks that the single-core datapath for @p sdfg on @p arch runs @p program on the DPU and stores its last register.
void expect_dpu_program(StructuredSDFG& sdfg, const std::vector<std::string>& program, const std::string& arch = "") {
    schedule_for_axelera(sdfg, 1, false, arch);
    auto code = generate_axscript(sdfg, arch);
    std::string expected;
    for (auto& statement : program) {
        expected += "                    " + statement + "\n";
    }
    auto last = program.back().substr(0, program.back().find(" = "));
    expected += "                    s0_out.push(" + last + ")\n";
    EXPECT_NE(code.find(expected), std::string::npos) << code;
}

/// The DPU program of the elementwise map @p sdfg (see elementwise) on a generation whose DPU computes the functions
/// itself (Arch::has_dpu_functions), which Metis computes with lookup tables: a line `rK = ...` per instruction, `inS`
/// for input stream S and float literals for constants.
std::vector<std::string> dpu_function_program(StructuredSDFG& sdfg) {
    static const axelera::Arch functions("metis", "omega", /*dpu_functions=*/true);
    auto& map = dynamic_cast<structured_control_flow::Map&>(sdfg.root().at(0));
    auto plan = axelera::codegen::plan_datapath(sdfg, map.root(), functions);
    axelera::codegen::AxScriptLanguageExtension language(sdfg);
    std::vector<std::string> program;
    for (auto& instruction : plan.program) {
        std::string value;
        if (instruction.input_stream) {
            value = "in" + std::to_string(*instruction.input_stream);
        } else if (instruction.constant) {
            value = axelera::codegen::AxScriptLanguageExtension::float_literal(*instruction.constant);
        } else {
            std::vector<std::string> operands;
            for (auto operand : instruction.operands) {
                operands.push_back("r" + std::to_string(operand));
            }
            value = language.dpu_operation(instruction.op, operands);
        }
        program.push_back("r" + std::to_string(instruction.destination) + " = " + value);
    }
    return program;
}

} // namespace

TEST(AxScriptTest, ConstantArgumentsAreUploadedOnce) {
    // b stays the same across calls, as prepared weights do: the module declares it, and its bytes count once.
    auto sdfg = elementwise(512, data_flow::TaskletCode::fp_add, {"a", "b"});
    sdfg->add_metadata(std::string(axelera::CONSTANT_ARGUMENTS), "b");
    schedule_for_axelera(*sdfg);

    auto module = generate_axscript(*sdfg);
    EXPECT_NE(module.find("_docc_constant_arguments = [\"b\"]\n"), std::string::npos);
    EXPECT_NE(
        module.find("_docc_host_bytes = {\"once\": 2048, \"per_call_in\": 2048, \"per_call_out\": 2048}\n"),
        std::string::npos
    );
}

TEST(AxScriptTest, VectorAdd) {
    auto sdfg = elementwise(512, data_flow::TaskletCode::fp_add, {"a", "b"});
    schedule_for_axelera(*sdfg);

    EXPECT_EQ(
        generate_axscript(*sdfg),
        R"(import axelera.compiler.alto.script as A

# docc: SDFG arguments in order with their element counts and PWORD buffer shapes ("out" buffers are returned through A.output) and AI cores used.
_docc_arguments = [("a", "in", 512, (8,)), ("b", "in", 512, (8,)), ("out", "out", 512, (8,))]
_docc_argument_order = ["a", "b", "out"]
_docc_argument_sources = {}
_docc_num_cores = 1
# docc: the generation of AI processors the module is compiled for, and alto's name of it.
_docc_arch = "metis"
_docc_generation = "omega"
# docc: bytes the DMA moves between DDR and the AI cores, over all cores: tile copies, IMC loads, and datapath streams straight from and to DDR.
_docc_dma_bytes = {"ddr_to_l1": 0, "l1_to_ddr": 0, "ddr_to_imc": 0, "streamed_in": 4096, "streamed_out": 2048}


@A.ir_module
class ew:
    @A.prim_func
    def main(a: A.Buffer((8,), "float32x64", scope=A.DDR), b: A.Buffer((8,), "float32x64", scope=A.DDR)):
        out = A.alloc_buffer((8,), "float32x64", scope=A.DDR)
        # docc: DMA 4096 B streamed in, 2048 B streamed out
        for i_tile0 in A.grid(8):
            with A.Datapath():
                s0_0 = A.decl_stream("float32x64")
                s0_1 = A.decl_stream("float32x64")
                s0_out = A.decl_stream("float32x64")
                with A.IFD(num=0):
                    s0_0.push(a[i_tile0])
                with A.IFD(num=1):
                    s0_1.push(b[i_tile0])
                with A.DPU():
                    r0 = A.array("float18x64", size=3)
                    r0[0] = A.cast(s0_0.pop(), "float18x64")
                    r0[1] = A.cast(s0_1.pop(), "float18x64")
                    r0[2] = r0[0] + r0[1]
                    s0_out.push(r0[2])
                with A.ODR():
                    out[i_tile0] = s0_out.pop()
        A.output(out)
)"
    );
}

TEST(AxScriptTest, SchedulerTilesByPword) {
    auto sdfg = elementwise(512, data_flow::TaskletCode::fp_mul, {"a", "b"});
    schedule_for_axelera(*sdfg);

    auto& grid = dynamic_cast<structured_control_flow::Map&>(sdfg->root().at(0));
    EXPECT_TRUE(axelera::ScheduleType_Axelera::is(grid.schedule_type(), axelera::Level::Stream));
    auto& lanes = dynamic_cast<structured_control_flow::Map&>(grid.root().at(0));
    EXPECT_TRUE(axelera::ScheduleType_Axelera::is(lanes.schedule_type(), axelera::Level::Lane));
}

TEST(AxScriptTest, SchedulerSplitsPwordsOverCores) {
    auto sdfg = elementwise(512, data_flow::TaskletCode::fp_mul, {"a", "b"});
    schedule_for_axelera(*sdfg, 2);

    auto& cores = dynamic_cast<structured_control_flow::Map&>(sdfg->root().at(0));
    EXPECT_TRUE(axelera::ScheduleType_Axelera::is(cores.schedule_type(), axelera::Level::Core));
    EXPECT_EQ(axelera::ScheduleType_Axelera::num_cores(cores.schedule_type()), 2);
    auto& grid = dynamic_cast<structured_control_flow::Map&>(cores.root().at(0));
    EXPECT_TRUE(axelera::ScheduleType_Axelera::is(grid.schedule_type(), axelera::Level::Stream));
    auto& lanes = dynamic_cast<structured_control_flow::Map&>(grid.root().at(0));
    EXPECT_TRUE(axelera::ScheduleType_Axelera::is(lanes.schedule_type(), axelera::Level::Lane));
}

TEST(AxScriptTest, TransposedMatrixAccessIsRejected) {
    auto sdfg = matrix_add(128, 128, true);
    schedule_for_axelera(*sdfg);
    EXPECT_NE(error_of(*sdfg).find("its access to b is not contiguous"), std::string::npos) << error_of(*sdfg);
}

TEST(AxScriptTest, RowsOfAWiderMatrixRunOnOneDatapath) {
    // The first 128 elements of each 256-element row: no single index walks them, so the datapath walks rows.
    auto sdfg = matrix_add(4, 128, false, 256);
    schedule_for_axelera(*sdfg);

    auto& rows = dynamic_cast<structured_control_flow::Map&>(sdfg->root().at(0));
    EXPECT_TRUE(axelera::ScheduleType_Axelera::is(rows.schedule_type(), axelera::Level::Row));
    auto code = generate_axscript(*sdfg);
    for (auto expected : {
             "        for i in A.grid(4):\n",
             "                    for j_tile0 in A.serial(2):\n"
             "                        s0_0.push(a[4*i + j_tile0])\n",
             "                        out[4*i + j_tile0] = s0_out.pop()\n",
         }) {
        EXPECT_NE(code.find(expected), std::string::npos) << expected << code;
    }
}

TEST(AxScriptTest, RowsMustStartAtPwords) {
    auto sdfg = matrix_add(4, 128, false, 160);
    schedule_for_axelera(*sdfg);
    EXPECT_NE(error_of(*sdfg).find("is not PWORD-aligned"), std::string::npos) << error_of(*sdfg);
}

TEST(AxScriptTest, ReducesEachRowIntoAPwordOfItsOwn) {
    auto sdfg = scaled_by_absmax(128, 128, true);
    schedule_for_axelera(*sdfg);

    auto& rows = dynamic_cast<structured_control_flow::Map&>(sdfg->root().at(0));
    EXPECT_TRUE(axelera::ScheduleType_Axelera::is(rows.schedule_type(), axelera::Level::Row));
    auto code = generate_axscript(*sdfg);
    for (auto expected : {
             "        s = A.alloc_buffer((128,), \"float32x64\", scope=A.DDR)\n",
             "        for x in A.grid(128):\n",
             "                        s0_0.push(a[2*x + y_tile0])\n",
             "                    r0[5] = A.dpu.ops.max_reduce(r0[5])\n",
             "                    s[x] = s0_out.pop()\n",
             // The scaling reads each row's result, one PWORD with the value in every lane.
             "                    s1_1.push(s[i])\n",
         }) {
        EXPECT_NE(code.find(expected), std::string::npos) << expected << code;
    }
}

TEST(AxScriptTest, FoldsRowsIntoEachColumn) {
    auto sdfg = scaled_by_absmax(128, 128, false);
    schedule_for_axelera(*sdfg);

    auto& columns = dynamic_cast<structured_control_flow::Map&>(sdfg->root().at(0));
    EXPECT_TRUE(axelera::ScheduleType_Axelera::is(columns.schedule_type(), axelera::Level::Stream));
    auto code = generate_axscript(*sdfg);
    // 128 rows fold in two chunks into partial PWORDs, which a second datapath per column PWORD combines.
    for (auto expected : {
             "        s = A.alloc_buffer((2,), \"float32x64\", scope=A.DDR)\n",
             "        for x_tile0, y_chunk in A.grid(2, 2):\n",
             "                    for y in A.serial(64):\n",
             "                        s0_0.push(a[x_tile0 + 2*y + 128*y_chunk])\n",
             "                    acc_partials0[2*x_tile0 + y_chunk] = s0_out.pop()\n",
             "                        s1_0.push(acc_partials0[2*x_tile0 + c1])\n",
             "                    s[x_tile0] = s1_out.pop()\n",
             "                    s2_1.push(s[j_tile0])\n",
         }) {
        EXPECT_NE(code.find(expected), std::string::npos) << expected << code;
    }
    EXPECT_EQ(code.find("max_reduce"), std::string::npos) << code;
}

TEST(AxScriptTest, SplitsRowsOverCores) {
    auto sdfg = scaled_by_absmax(128, 128, true);
    schedule_for_axelera(*sdfg, 2);

    for (size_t k = 0; k < 2; ++k) {
        auto& cores = dynamic_cast<structured_control_flow::Map&>(sdfg->root().at(k));
        EXPECT_TRUE(axelera::ScheduleType_Axelera::is(cores.schedule_type(), axelera::Level::Core));
        auto& rows = dynamic_cast<structured_control_flow::Map&>(cores.root().at(0));
        EXPECT_TRUE(axelera::ScheduleType_Axelera::is(rows.schedule_type(), axelera::Level::Row));
    }
    auto code = generate_axscript(*sdfg);
    for (auto expected : {
             "            for x in A.grid(64):\n",
             "                            s1_0.push(a[128 + 2*x + y_tile0])\n",
             "                        s[64 + x] = s1_out.pop()\n",
             "            for i in A.grid(64):\n",
             // The row's value streams in once, for all PWORDs of the row.
             "                        s3_1.push(s[64 + i])\n",
             "                            out[128 + 2*i + j_tile0] = s3_out.pop()\n",
         }) {
        EXPECT_NE(code.find(expected), std::string::npos) << expected << code;
    }
}

TEST(AxScriptTest, DistributesStepsFusionMergedOverTheSameRows) {
    auto sdfg = scaled_by_absmax(128, 128, true);
    {
        builder::StructuredSDFGBuilder builder(*sdfg);
        sdfg::analysis::AnalysisManager analysis_manager(*sdfg);
        reordering::loop_fusion::LoopFusionPass().run(builder, analysis_manager);
    }
    // Fusion puts each row's absmax and its scaling into one map over the rows.
    ASSERT_EQ(sdfg->root().size(), 2);
    schedule_for_axelera(*sdfg);

    ASSERT_EQ(sdfg->root().size(), 3);
    auto code = generate_axscript(*sdfg);
    for (auto expected : {
             "                    s[i_step0] = s0_out.pop()\n",
             "                    s1_1.push(s[i])\n",
         }) {
        EXPECT_NE(code.find(expected), std::string::npos) << expected << code;
    }
}

TEST(AxScriptTest, PromotesReductionsIntoArrayElementsToRegisters) {
    for (bool max : {true, false}) {
        auto sdfg = subtract_row_reduction(128, 128, max);
        schedule_for_axelera(*sdfg);

        // The fill with the identity becomes the accumulator's start, so the map over the rows goes.
        ASSERT_EQ(sdfg->root().size(), 4) << max;
        auto& rows = dynamic_cast<structured_control_flow::Map&>(sdfg->root().at(1));
        EXPECT_TRUE(axelera::ScheduleType_Axelera::is(rows.schedule_type(), axelera::Level::Row)) << max;
        auto code = generate_axscript(*sdfg);
        for (auto expected : {
                 "        tmp = A.alloc_buffer((128,), \"float32x64\", scope=A.DDR)\n",
                 max ? "                    r0[1] = A.dpu.ops.max_reduce(r0[1])\n"
                     : "                    r0[1] = A.dpu.ops.add_reduce(r0[1])\n",
                 "                    tmp[x] = s0_out.pop()\n",
                 "                    s1_1.push(tmp[i])\n",
             }) {
            EXPECT_NE(code.find(expected), std::string::npos) << expected << code;
        }
    }
}

TEST(AxScriptTest, AddsProductsFusedIntoTheAccumulator) {
    auto sdfg = subtract_row_reduction(128, 128, false, false, true);
    schedule_for_axelera(*sdfg);

    auto code = generate_axscript(*sdfg);
    for (auto expected : {
             "                    r0[1] = r0[0] * r0[0]\n",
             "                    r0[2] = r0[1]\n",
             "                        r0[2] = r0[2] + r0[1]\n",
             "                    r0[2] = A.dpu.ops.add_reduce(r0[2])\n",
         }) {
        EXPECT_NE(code.find(expected), std::string::npos) << expected << code;
    }
}

TEST(AxScriptTest, ComputesPerRowStepsFromTheReducedPword) {
    auto sdfg = subtract_row_reduction(128, 128, false, true);
    schedule_for_axelera(*sdfg);

    // The map computing each row's scale from its sum joins the reduction, whose datapath computes and stores it:
    // its reciprocal square root from rsqrt's tables, not a reciprocal of a square root.
    auto code = generate_axscript(*sdfg);
    EXPECT_EQ(code.find("A.dpu.ops.sqrt("), std::string::npos) << code;
    for (auto expected : {
             "                    r0[1] = A.dpu.ops.add_reduce(r0[1])\n",
             "                    r0[9] = A.dpu.ops.lut(r0[3], r0[8])\n",
             "                    scale[x] = s0_out.pop()\n",
             "                    s1_1.push(scale[i])\n",
         }) {
        EXPECT_NE(code.find(expected), std::string::npos) << expected << code;
    }
    EXPECT_EQ(code.find("tmp[x] = "), std::string::npos) << code;
}

TEST(AxScriptTest, SplitsOnlyAtStoresThatKeepTheValue) {
    // v = rint(a); q[i] = (int8) v; squares[i] = v * v: q holds v converted, so the second datapath may not read v back
    // from it, and the first may not store v there unconverted.
    builder::StructuredSDFGBuilder builder("narrow", FunctionType_CPU);
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer f32_pointer(f32);
    types::Scalar i8(types::PrimitiveType::Int8);
    types::Pointer i8_pointer(i8);
    builder.add_container("a", f32_pointer, true);
    builder.add_container("q", i8_pointer, true);
    builder.add_container("squares", f32_pointer, true);
    builder.add_container("v", f32);
    builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
    auto i = sdfg::symbolic::symbol("i");
    auto& map = builder.add_map(
        builder.subject().root(),
        i,
        sdfg::symbolic::Lt(i, sdfg::symbolic::integer(512)),
        sdfg::symbolic::zero(),
        sdfg::symbolic::add(i, sdfg::symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block = builder.add_block(map.root());
    auto& rint = builder.add_library_node<
        math::cmath::CMathNode>(block, DebugInfo(), math::cmath::CMathFunction::rint, types::PrimitiveType::Float);
    builder.add_computational_memlet(block, builder.add_access(block, "a"), rint, "_in1", {i}, f32_pointer);
    auto& v = builder.add_access(block, "v");
    builder.add_computational_memlet(block, rint, "_out", v, {}, f32);
    auto& narrow = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, v, narrow, "_in", {}, f32);
    builder.add_computational_memlet(block, narrow, "_out", builder.add_access(block, "q"), {i}, i8_pointer);
    auto& square = builder.add_tasklet(block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, v, square, "_in1", {}, f32);
    builder.add_computational_memlet(block, v, square, "_in2", {}, f32);
    builder.add_computational_memlet(block, square, "_out", builder.add_access(block, "squares"), {i}, f32_pointer);
    builder.add_return(builder.subject().root(), "");
    auto sdfg = builder.move();

    // Scheduling validates the SDFG, which a store of v into q without its conversion would break.
    EXPECT_NO_THROW(schedule_for_axelera(*sdfg));
}

TEST(AxScriptTest, StoresEachOfTwoOutputsInADatapathOfItsOwn) {
    // v = a + b; out[i] = v; squares[i] = v * v: the first datapath stores out, which as an argument the second may
    // not read, so it computes v again.
    auto sdfg = elementwise(512, data_flow::TaskletCode::fp_add, {"a", "b"});
    {
        builder::StructuredSDFGBuilder builder(*sdfg);
        types::Scalar f32(types::PrimitiveType::Float);
        types::Pointer ptr(f32);
        builder.add_container("squares", ptr, true);
        builder.add_container("v", f32);
        auto& map = static_cast<structured_control_flow::Map&>(builder.subject().root().at(0));
        auto& block = static_cast<structured_control_flow::Block&>(map.root().at(0));
        auto& dataflow = block.dataflow();
        auto& add = **dataflow.tasklets().begin();
        auto& store = *dataflow.out_edges(add).begin();
        auto& out = static_cast<data_flow::AccessNode&>(store.dst());
        auto i = sdfg::symbolic::symbol("i");
        builder.remove_memlet(block, store);
        auto& v = builder.add_access(block, "v");
        builder.add_computational_memlet(block, add, "_out", v, {}, f32);
        auto& assign = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, v, assign, "_in", {}, f32);
        builder.add_computational_memlet(block, assign, "_out", out, {i}, ptr);
        auto& square = builder.add_tasklet(block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, v, square, "_in1", {}, f32);
        builder.add_computational_memlet(block, v, square, "_in2", {}, f32);
        builder.add_computational_memlet(block, square, "_out", builder.add_access(block, "squares"), {i}, ptr);
    }
    schedule_for_axelera(*sdfg);

    auto code = generate_axscript(*sdfg);
    for (auto expected : {
             "                    out[i0_tile0] = s0_out.pop()\n",
             "                    s1_0.push(a[i_tile0])\n",
             "                    r1[3] = r1[2] * r1[2]\n",
             "                    squares[i_tile0] = s1_out.pop()\n",
         }) {
        EXPECT_NE(code.find(expected), std::string::npos) << expected << code;
    }
}

TEST(AxScriptTest, CountsTheDmaTrafficOfEachStep) {
    // 128x128 floats: a is 64 KiB, s one 256-byte PWORD per row. The scaling step reads s once per PWORD of its row.
    auto sdfg = scaled_by_absmax(128, 128, true);
    schedule_for_axelera(*sdfg, 1);
    auto code = generate_axscript(*sdfg);
    for (auto& line : {
             "        # docc: DMA 65536 B streamed in, 32768 B streamed out\n",
             "        # docc: DMA 131072 B streamed in, 65536 B streamed out\n",
             "_docc_dma_bytes = {\"ddr_to_l1\": 0, \"l1_to_ddr\": 0, \"ddr_to_imc\": 0, \"streamed_in\": 196608, "
             "\"streamed_out\": 98304}\n",
         }) {
        EXPECT_NE(code.find(line), std::string::npos) << line << code;
    }
}

TEST(AxScriptTest, ResultsPerRowAreNotReadAcrossLanes) {
    // s[j] reads the results of a reduction per row along the lanes, where each result fills a PWORD of its own.
    auto sdfg = scaled_by_absmax(128, 128, true);
    auto& rows = static_cast<structured_control_flow::Map&>(sdfg->root().at(1));
    auto& columns = static_cast<structured_control_flow::Map&>(rows.root().at(0));
    auto& block = static_cast<structured_control_flow::Block&>(columns.root().at(0));
    for (auto& memlet : block.dataflow().edges()) {
        if (static_cast<const data_flow::AccessNode&>(memlet.src()).data() == "s") {
            memlet.set_subset({sdfg::symbolic::symbol("j")});
        }
    }
    schedule_for_axelera(*sdfg);
    EXPECT_NE(error_of(*sdfg).find("reading the results per row in s across lanes"), std::string::npos)
        << error_of(*sdfg);
}

TEST(AxScriptTest, VectorAddOnTwoCores) {
    auto sdfg = elementwise(512, data_flow::TaskletCode::fp_add, {"a", "b"});
    schedule_for_axelera(*sdfg, 2);

    auto datapath = [](const std::string& id, const std::string& offset) {
        return R"(            for i_tile1 in A.grid(4):
                with A.Datapath():
                    s)" +
               id + R"(_0 = A.decl_stream("float32x64")
                    s)" +
               id + R"(_1 = A.decl_stream("float32x64")
                    s)" +
               id + R"(_out = A.decl_stream("float32x64")
                    with A.IFD(num=0):
                        s)" +
               id + "_0.push(a[" + offset + R"(i_tile1])
                    with A.IFD(num=1):
                        s)" +
               id + "_1.push(b[" + offset + R"(i_tile1])
                    with A.DPU():
                        r)" +
               id + R"( = A.array("float18x64", size=3)
                        r)" +
               id + "[0] = A.cast(s" + id + R"(_0.pop(), "float18x64")
                        r)" +
               id + "[1] = A.cast(s" + id + R"(_1.pop(), "float18x64")
                        r)" +
               id + "[2] = r" + id + "[0] + r" + id + R"([1]
                        s)" +
               id + "_out.push(r" + id + R"([2])
                    with A.ODR():
                        out[)" +
               offset + "i_tile1] = s" + id + R"(_out.pop()
)";
    };
    EXPECT_EQ(
        generate_axscript(*sdfg),
        R"(import axelera.compiler.alto.script as A

# docc: SDFG arguments in order with their element counts and PWORD buffer shapes ("out" buffers are returned through A.output) and AI cores used.
_docc_arguments = [("a", "in", 512, (8,)), ("b", "in", 512, (8,)), ("out", "out", 512, (8,))]
_docc_argument_order = ["a", "b", "out"]
_docc_argument_sources = {}
_docc_num_cores = 2
# docc: the generation of AI processors the module is compiled for, and alto's name of it.
_docc_arch = "metis"
_docc_generation = "omega"
# docc: bytes the DMA moves between DDR and the AI cores, over all cores: tile copies, IMC loads, and datapath streams straight from and to DDR.
_docc_dma_bytes = {"ddr_to_l1": 0, "l1_to_ddr": 0, "ddr_to_imc": 0, "streamed_in": 4096, "streamed_out": 2048}


@A.ir_module
class ew:
    @A.prim_func
    def main(a: A.Buffer((8,), "float32x64", scope=A.DDR), b: A.Buffer((8,), "float32x64", scope=A.DDR)):
        out = A.alloc_buffer((8,), "float32x64", scope=A.DDR)
        # docc: DMA 4096 B streamed in, 2048 B streamed out
        with A.AICore(core=0):
)" + datapath("0", "") +
            R"(            A.barrier(0, 1)
        with A.AICore(core=1):
)" + datapath("1", "4 + ") +
            R"(            A.barrier(0, 1)
        A.output(out)
)"
    );
}

TEST(AxScriptTest, DeclaresTheGenerationItCompilesFor) {
    // alto compiles the module for the generation it declares, with as many AI cores as it has: four on Metis.
    auto sdfg = elementwise(512, data_flow::TaskletCode::fp_add, {"a", "b"});
    schedule_for_axelera(*sdfg, 4, false, "metis");
    auto code = generate_axscript(*sdfg, "metis");
    for (auto expected : {"_docc_num_cores = 4\n", "_docc_arch = \"metis\"\n", "_docc_generation = \"omega\"\n"}) {
        EXPECT_NE(code.find(expected), std::string::npos) << expected << code;
    }

    // More cores than Metis has are an error, not a module alto rejects.
    auto wide = elementwise(512, data_flow::TaskletCode::fp_add, {"a", "b"});
    EXPECT_THROW(schedule_for_axelera(*wide, 8, false, "metis"), std::invalid_argument);
}

TEST(AxScriptTest, SmallRowStaysOnOneCore) {
    // 8 PWORDs over 4 cores cost more in the cores' synchronization than they save.
    auto sdfg = elementwise(512, data_flow::TaskletCode::fp_add, {"a", "b"});
    schedule_for_axelera(*sdfg, 4, false, "metis", true, axelera::DEFAULT_MIN_CORE_PWORDS);

    auto& grid = dynamic_cast<structured_control_flow::Map&>(sdfg->root().at(0));
    EXPECT_TRUE(axelera::ScheduleType_Axelera::is(grid.schedule_type(), axelera::Level::Stream));
}

TEST(AxScriptTest, UnevenCoreSplitTakesFewerCores) {
    // 8 PWORDs do not split over 3 cores, but over 2.
    auto sdfg = elementwise(512, data_flow::TaskletCode::fp_add, {"a", "b"});
    schedule_for_axelera(*sdfg, 3);

    auto& cores = dynamic_cast<structured_control_flow::Map&>(sdfg->root().at(0));
    EXPECT_TRUE(axelera::ScheduleType_Axelera::is(cores.schedule_type(), axelera::Level::Core));
    EXPECT_EQ(axelera::ScheduleType_Axelera::num_cores(cores.schedule_type()), 2);
    auto code = generate_axscript(*sdfg);
    EXPECT_NE(code.find("_docc_num_cores = 2\n"), std::string::npos) << code;
}

TEST(AxScriptTest, ScaleByConstant) {
    auto sdfg = elementwise(512, data_flow::TaskletCode::fp_mul, {"a", "2.0"});
    schedule_for_axelera(*sdfg);

    EXPECT_EQ(
        generate_axscript(*sdfg),
        R"(import axelera.compiler.alto.script as A

# docc: SDFG arguments in order with their element counts and PWORD buffer shapes ("out" buffers are returned through A.output) and AI cores used.
_docc_arguments = [("a", "in", 512, (8,)), ("out", "out", 512, (8,))]
_docc_argument_order = ["a", "out"]
_docc_argument_sources = {}
_docc_num_cores = 1
# docc: the generation of AI processors the module is compiled for, and alto's name of it.
_docc_arch = "metis"
_docc_generation = "omega"
# docc: bytes the DMA moves between DDR and the AI cores, over all cores: tile copies, IMC loads, and datapath streams straight from and to DDR.
_docc_dma_bytes = {"ddr_to_l1": 0, "l1_to_ddr": 0, "ddr_to_imc": 0, "streamed_in": 2048, "streamed_out": 2048}
_docc_c0_lanes = [2.0] * 64


@A.ir_module
class ew:
    @A.prim_func
    def main(a: A.Buffer((8,), "float32x64", scope=A.DDR)):
        out = A.alloc_buffer((8,), "float32x64", scope=A.DDR)
        _docc_c0 = A.alloc_constant(_docc_c0_lanes, "float32x64", scope=A.DDR)
        # docc: DMA 2048 B streamed in, 2048 B streamed out
        for i_tile0 in A.grid(8):
            with A.Datapath():
                s0_0 = A.decl_stream("float32x64")
                s0_out = A.decl_stream("float32x64")
                with A.IFD(num=0):
                    s0_0.push(a[i_tile0])
                with A.DPU():
                    r0 = A.array("float18x64", size=3)
                    r0[0] = A.cast(s0_0.pop(), "float18x64")
                    r0[1] = A.cast(_docc_c0[0], "float18x64")
                    r0[2] = r0[0] * r0[1]
                    s0_out.push(r0[2])
                with A.ODR():
                    out[i_tile0] = s0_out.pop()
        A.output(out)
)"
    );
}

TEST(AxScriptTest, RepeatedConstantIsLoadedOnce) {
    auto sdfg = multiply_add(512, {"a", "0.5", "0.5"});
    expect_dpu_program(
        *sdfg,
        {"r0[0] = A.cast(s0_0.pop(), \"float18x64\")",
         "r0[1] = A.cast(_docc_c0[0], \"float18x64\")",
         "r0[2] = r0[0] * r0[1]",
         "r0[3] = r0[2] + r0[1]"}
    );
    EXPECT_EQ(generate_axscript(*sdfg).find("_docc_c1"), std::string::npos);
}

TEST(AxScriptTest, ConstantLiterals) {
    auto sdfg = multiply_add(512, {"a", "1.5f", "-inf"});
    schedule_for_axelera(*sdfg);

    auto code = generate_axscript(*sdfg);
    EXPECT_NE(code.find("_docc_c0_lanes = [1.5] * 64\n"), std::string::npos) << code;
    EXPECT_NE(code.find("_docc_c1_lanes = [float(\"-inf\")] * 64\n"), std::string::npos) << code;
}

TEST(AxScriptTest, FlatLoopEndsInAPartialPword) {
    // A flat loop runs whole PWORDs, its last one partial: the buffers hold whole PWORDs, whose padding the caller
    // never sees.
    auto sdfg = elementwise(100, data_flow::TaskletCode::fp_add, {"a", "b"});
    schedule_for_axelera(*sdfg);

    auto code = generate_axscript(*sdfg);
    for (auto expected : {
             "_docc_arguments = [(\"a\", \"in\", 100, (2,)), (\"b\", \"in\", 100, (2,)), (\"out\", \"out\", 100, "
             "(2,))]\n",
             "        for i_tile0 in A.grid(2):\n",
             "                    out[i_tile0] = s0_out.pop()\n",
         }) {
        EXPECT_NE(code.find(expected), std::string::npos) << expected << code;
    }
}

TEST(AxScriptTest, MapCarryingADependenceIsRejected) {
    // a[i] = 2 * a[i + 64] reads what a later iteration overwrites.
    builder::StructuredSDFGBuilder builder("shift", FunctionType_CPU);
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer ptr(f32);
    builder.add_container("a", ptr, true);
    builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
    auto i = sdfg::symbolic::symbol("i");
    auto& map = builder.add_map(
        builder.subject().root(),
        i,
        sdfg::symbolic::Lt(i, sdfg::symbolic::integer(512)),
        sdfg::symbolic::zero(),
        sdfg::symbolic::add(i, sdfg::symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block = builder.add_block(map.root());
    auto& mul = builder.add_tasklet(block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    auto shifted = sdfg::symbolic::add(i, sdfg::symbolic::integer(64));
    builder.add_computational_memlet(block, builder.add_access(block, "a"), mul, "_in1", {shifted}, ptr);
    builder.add_computational_memlet(block, builder.add_constant(block, "2.0", f32), mul, "_in2", {}, f32);
    builder.add_computational_memlet(block, mul, "_out", builder.add_access(block, "a"), {i}, ptr);
    builder.add_return(builder.subject().root(), "");
    auto sdfg = builder.move();
    schedule_for_axelera(*sdfg);

    EXPECT_NE(error_of(*sdfg).find("its iterations depend on each other through a"), std::string::npos)
        << error_of(*sdfg);
}

TEST(AxScriptTest, RowsOfAnOuterLoopMustStartAtPwords) {
    // for r < 4: map i < 128: out[r * row + i] = a[r * row + i] + 1
    for (auto [row, aligned] : {std::pair{int64_t{128}, true}, std::pair{int64_t{100}, false}}) {
        builder::StructuredSDFGBuilder builder("rows", FunctionType_CPU);
        types::Scalar f32(types::PrimitiveType::Float);
        types::Pointer ptr(f32);
        for (auto name : {"a", "out"}) {
            builder.add_container(name, ptr, true);
        }
        auto r = sdfg::symbolic::symbol("r");
        auto i = sdfg::symbolic::symbol("i");
        builder.add_container("r", types::Scalar(types::PrimitiveType::Int64));
        builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
        auto& rows = builder.add_for(
            builder.subject().root(),
            r,
            sdfg::symbolic::Lt(r, sdfg::symbolic::integer(4)),
            sdfg::symbolic::zero(),
            sdfg::symbolic::add(r, sdfg::symbolic::one())
        );
        auto& lanes = builder.add_map(
            rows.root(),
            i,
            sdfg::symbolic::Lt(i, sdfg::symbolic::integer(128)),
            sdfg::symbolic::zero(),
            sdfg::symbolic::add(i, sdfg::symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block = builder.add_block(lanes.root());
        auto element = sdfg::symbolic::add(sdfg::symbolic::mul(r, sdfg::symbolic::integer(row)), i);
        auto& add = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, builder.add_access(block, "a"), add, "_in1", {element}, ptr);
        builder.add_computational_memlet(block, builder.add_constant(block, "1.0", f32), add, "_in2", {}, f32);
        builder.add_computational_memlet(block, add, "_out", builder.add_access(block, "out"), {element}, ptr);
        auto sdfg = builder.move();

        sdfg::analysis::AnalysisManager analysis_manager(*sdfg);
        auto obstacle = axelera::legality::datapath_obstacle(*sdfg, analysis_manager, lanes, 1);
        if (aligned) {
            EXPECT_EQ(obstacle, "");
        } else {
            EXPECT_NE(obstacle.find("is not PWORD-aligned"), std::string::npos) << obstacle;
        }
    }
}

TEST(AxScriptTest, SplitsMultiplyAddOfThreeArrays) {
    // a * b + c streams three arrays: the product, which a first datapath stores, and an addition.
    auto sdfg = multiply_add(512, {"a", "b", "c"});
    schedule_for_axelera(*sdfg);

    auto code = generate_axscript(*sdfg);
    EXPECT_EQ(code.find("A.dpu.ops.fma"), std::string::npos) << code;
    for (auto expected : {
             "                    r0[2] = r0[0] * r0[1]\n",
             "                    s1_1.push(c[i_tile0])\n",
             "                    r1[2] = r1[0] + r1[1]\n",
         }) {
        EXPECT_NE(code.find(expected), std::string::npos) << expected << code;
    }
}

TEST(AxScriptTest, SplitsDatapathsStreamingThreeArrays) {
    // out = a * b + c: the product goes through memory, so each datapath streams two arrays.
    builder::StructuredSDFGBuilder builder("ew", FunctionType_CPU);
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer ptr(f32);
    for (auto name : {"a", "b", "c", "out"}) {
        builder.add_container(name, ptr, true);
    }
    builder.add_container("product", f32);
    builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
    auto i = sdfg::symbolic::symbol("i");
    auto& map = builder.add_map(
        builder.subject().root(),
        i,
        sdfg::symbolic::Lt(i, sdfg::symbolic::integer(512)),
        sdfg::symbolic::zero(),
        sdfg::symbolic::add(i, sdfg::symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& block = builder.add_block(map.root());
    auto& mul = builder.add_tasklet(block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, builder.add_access(block, "a"), mul, "_in1", {i}, ptr);
    builder.add_computational_memlet(block, builder.add_access(block, "b"), mul, "_in2", {i}, ptr);
    auto& product = builder.add_access(block, "product");
    builder.add_computational_memlet(block, mul, "_out", product, {}, f32);
    auto& add = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, product, add, "_in1", {}, f32);
    builder.add_computational_memlet(block, builder.add_access(block, "c"), add, "_in2", {i}, ptr);
    builder.add_computational_memlet(block, add, "_out", builder.add_access(block, "out"), {i}, ptr);
    builder.add_return(builder.subject().root(), "");
    auto sdfg = builder.move();
    schedule_for_axelera(*sdfg);

    // The allocation of the product, and the two datapaths.
    ASSERT_EQ(sdfg->root().size(), 4);
    auto code = generate_axscript(*sdfg);
    for (auto expected : {
             "        product_split0 = A.alloc_buffer((8,), \"float32x64\", scope=A.DDR)\n",
             "                    s0_0.push(a[i0_tile0])\n",
             "                    s0_1.push(b[i0_tile0])\n",
             "                    product_split0[i0_tile0] = s0_out.pop()\n",
             "                    s1_0.push(product_split0[i_tile0])\n",
             "                    s1_1.push(c[i_tile0])\n",
             "                    out[i_tile0] = s1_out.pop()\n",
         }) {
        EXPECT_NE(code.find(expected), std::string::npos) << expected << code;
    }
}

TEST(AxScriptTest, DivisionMultipliesByReciprocal) {
    auto sdfg = elementwise(512, data_flow::TaskletCode::fp_div, {"a", "b"});
    EXPECT_EQ(
        dpu_function_program(*sdfg),
        (std::vector<std::string>{"r0 = in0", "r1 = in1", "r2 = A.dpu.ops.recip(r1)", "r3 = r0 * r2"})
    );
}

TEST(AxScriptTest, FusedMultiplyAddIsRejected) {
    // An fma rounds once, the DPU's twice: docc fuses nothing for Axelera (fuse_fma), and explicit fmas fail.
    auto fused = elementwise(512, data_flow::TaskletCode::fp_fma, {"a", "b", "a"});
    schedule_for_axelera(*fused);
    EXPECT_NE(error_of(*fused).find("a fused multiply-add, which rounds once"), std::string::npos) << error_of(*fused);

    auto make = [](builder::StructuredSDFGBuilder& builder,
                   structured_control_flow::Block& block) -> data_flow::CodeNode& {
        return builder.add_library_node<
            math::cmath::CMathNode>(block, DebugInfo(), math::cmath::CMathFunction::fma, types::PrimitiveType::Float);
    };
    auto call = elementwise(512, make, {"a", "b", "1.0"});
    schedule_for_axelera(*call);
    EXPECT_NE(error_of(*call).find("a fused multiply-add, which rounds once"), std::string::npos) << error_of(*call);
}

TEST(AxScriptTest, MultiplyAddRoundsTheProduct) {
    auto sdfg = multiply_add(512, {"a", "b", "a"});
    expect_dpu_program(
        *sdfg,
        {"r0[0] = A.cast(s0_0.pop(), \"float18x64\")",
         "r0[1] = A.cast(s0_1.pop(), \"float18x64\")",
         "r0[2] = r0[0] * r0[1]",
         "r0[3] = r0[2] + r0[0]"}
    );
}

TEST(AxScriptTest, Negation) {
    auto sdfg = elementwise(512, data_flow::TaskletCode::fp_neg, {"a"});
    EXPECT_EQ(dpu_function_program(*sdfg), (std::vector<std::string>{"r0 = in0", "r1 = A.dpu.ops.neg(r0)"}));
}

TEST(AxScriptTest, SubtractionFromZeroIsNegation) {
    auto sdfg = elementwise(512, data_flow::TaskletCode::fp_sub, {"0", "a"});
    EXPECT_EQ(dpu_function_program(*sdfg), (std::vector<std::string>{"r0 = in0", "r1 = A.dpu.ops.neg(r0)"}));
}

TEST(AxScriptTest, SubtractionFromConstant) {
    auto sdfg = elementwise(512, data_flow::TaskletCode::fp_sub, {"1.0", "a"});
    expect_dpu_program(
        *sdfg,
        {"r0[1] = A.cast(s0_0.pop(), \"float18x64\")",
         "r0[0] = A.cast(_docc_c0[0], \"float18x64\")",
         "r0[2] = r0[0] - r0[1]"}
    );
}

TEST(AxScriptTest, AbsoluteValue) {
    auto sdfg = elementwise(512, math::cmath::CMathFunction::fabs, "a");
    EXPECT_EQ(
        dpu_function_program(*sdfg),
        (std::vector<std::string>{"r0 = in0", "r1 = A.dpu.ops.neg(r0)", "r2 = A.max(r0, r1)"})
    );
}

TEST(AxScriptTest, NegatesByMultiplyingOnMetis) {
    // Metis's DPU has no neg; multiplying by -1 is exact, so |x| and the absmax of the quantization still compile.
    auto negation = elementwise(512, data_flow::TaskletCode::fp_neg, {"a"});
    expect_dpu_program(
        *negation,
        {"r0[0] = A.cast(s0_0.pop(), \"float18x64\")",
         "r0[2] = A.cast(_docc_c0[0], \"float18x64\")",
         "r0[1] = r0[0] * r0[2]"},
        "metis"
    );
    auto absolute = elementwise(512, math::cmath::CMathFunction::fabs, "a");
    schedule_for_axelera(*absolute, 1, false, "metis");
    auto code = generate_axscript(*absolute, "metis");
    EXPECT_EQ(code.find("A.dpu.ops.neg"), std::string::npos) << code;
    EXPECT_NE(code.find("_docc_c0_lanes = [-1.0] * 64\n"), std::string::npos) << code;
    EXPECT_NE(code.find("r0[1] = r0[0] * r0[3]\n                    r0[2] = A.max(r0[0], r0[1])"), std::string::npos)
        << code;
}

TEST(AxScriptTest, ComputesDpuFunctionsWithLookupTablesOnMetis) {
    // Metis's DPU has none of the functions; lookup tables, whose parameters are a constant per lane, compute them.
    using math::cmath::CMathFunction;
    for (auto [function, name] : std::vector<std::pair<CMathFunction, std::string>>{
             {CMathFunction::sqrt, "sqrt"}, {CMathFunction::exp2, "exp2"}, {CMathFunction::log, "log2"}
         }) {
        SCOPED_TRACE(name);
        auto sdfg = elementwise(512, function, "a");
        schedule_for_axelera(*sdfg, 1, false, "metis");
        auto code = generate_axscript(*sdfg, "metis");
        EXPECT_EQ(code.find("A.dpu.ops." + name), std::string::npos) << code;
        EXPECT_NE(code.find("A.dpu.ops.lut("), std::string::npos) << code;
        // A table's lanes are its delimiters, slopes and offsets, then 16 zeros.
        EXPECT_NE(
            code.find(", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]\n"),
            std::string::npos
        ) << code;
    }
    // Neither sin nor cos has tables.
    auto sine = elementwise(512, CMathFunction::sin, "a");
    schedule_for_axelera(*sine, 1, false, "metis");
    EXPECT_NE(error_of(*sine, "metis").find("sin on the DPU of metis, which has no DPU functions"), std::string::npos)
        << error_of(*sine, "metis");
}

TEST(AxScriptTest, UnaryMathFunctions) {
    using math::cmath::CMathFunction;
    std::vector<std::pair<CMathFunction, std::string>> functions = {
        {CMathFunction::sqrt, "sqrt"},
        {CMathFunction::sin, "sin"},
        {CMathFunction::cos, "cos"},
        {CMathFunction::log2, "log2"},
        {CMathFunction::exp2, "exp2"},
    };
    for (auto& [function, name] : functions) {
        SCOPED_TRACE(name);
        auto sdfg = elementwise(512, function, "a");
        EXPECT_EQ(dpu_function_program(*sdfg), (std::vector<std::string>{"r0 = in0", "r1 = A.dpu.ops." + name + "(r0)"}));
    }
}

TEST(AxScriptTest, ExpScalesIntoExp2) {
    auto sdfg = elementwise(512, math::cmath::CMathFunction::exp, "a");
    EXPECT_EQ(
        dpu_function_program(*sdfg),
        (std::vector<std::string>{"r0 = in0", "r1 = 1.4426950408889634", "r2 = r0 * r1", "r3 = A.dpu.ops.exp2(r2)"})
    );
}

TEST(AxScriptTest, LogScalesLog2) {
    auto sdfg = elementwise(512, math::cmath::CMathFunction::log, "a");
    EXPECT_EQ(
        dpu_function_program(*sdfg),
        (std::vector<std::string>{"r0 = in0", "r1 = A.dpu.ops.log2(r0)", "r2 = 0.6931471805599453", "r3 = r1 * r2"})
    );
}

TEST(AxScriptTest, PowersMultiplyOrTakeRoots) {
    auto pow = [](const std::string& exponent) {
        auto make = [](builder::StructuredSDFGBuilder& builder,
                       structured_control_flow::Block& block) -> data_flow::CodeNode& {
            return builder.add_library_node<
                math::cmath::CMathNode>(block, DebugInfo(), math::cmath::CMathFunction::pow, types::PrimitiveType::Float);
        };
        return elementwise(512, make, {"a", exponent});
    };
    using Program = std::vector<std::string>;
    EXPECT_EQ(dpu_function_program(*pow("5.0")), (Program{"r0 = in0", "r1 = r0 * r0", "r2 = r1 * r1", "r3 = r2 * r0"}));
    EXPECT_EQ(dpu_function_program(*pow("-2.0")), (Program{"r0 = in0", "r1 = r0 * r0", "r2 = A.dpu.ops.recip(r1)"}));
    EXPECT_EQ(dpu_function_program(*pow("-0.5")), (Program{"r0 = in0", "r1 = A.dpu.ops.rsqrt(r0)"}));
    auto fractional = pow("0.75");
    schedule_for_axelera(*fractional);
    EXPECT_NE(error_of(*fractional).find("math function powf on Float on the DPU"), std::string::npos);
}

TEST(AxScriptTest, TanDividesSineByCosine) {
    auto sdfg = elementwise(512, math::cmath::CMathFunction::tan, "a");
    EXPECT_EQ(
        dpu_function_program(*sdfg),
        (std::vector<std::string>{
            "r0 = in0", "r1 = A.dpu.ops.sin(r0)", "r2 = A.dpu.ops.cos(r0)", "r3 = A.dpu.ops.recip(r2)", "r4 = r1 * r3"
        })
    );
}

TEST(AxScriptTest, TanhClampsBeforeExponentiating) {
    auto sdfg = elementwise(512, math::cmath::CMathFunction::tanh, "a");
    EXPECT_EQ(
        dpu_function_program(*sdfg),
        (std::vector<std::string>{
            "r0 = in0",
            "r1 = -9.0",
            "r2 = A.max(r0, r1)",
            "r3 = 9.0",
            "r4 = A.min(r2, r3)",
            "r5 = 2.8853900817779268",
            "r6 = r4 * r5",
            "r7 = A.dpu.ops.exp2(r6)",
            "r8 = 1.0",
            "r9 = r7 + r8",
            "r10 = A.dpu.ops.recip(r9)",
            "r11 = 2.0",
            "r12 = r10 * r11",
            "r13 = r8 - r12",
        })
    );
}

TEST(AxScriptTest, MathFunctionsComposedOfDpuOperations) {
    using math::cmath::CMathFunction;
    std::vector<std::pair<CMathFunction, std::vector<std::string>>> functions = {
        {CMathFunction::exp10, {"a"}},
        {CMathFunction::log10, {"a"}},
        {CMathFunction::expm1, {"a"}},
        {CMathFunction::log1p, {"a"}},
        {CMathFunction::sinh, {"a"}},
        {CMathFunction::cosh, {"a"}},
        {CMathFunction::fdim, {"a", "b"}},
        {CMathFunction::hypot, {"a", "b"}},
    };
    for (auto& [function, inputs] : functions) {
        auto make = [function](builder::StructuredSDFGBuilder& builder, structured_control_flow::Block& block)
            -> data_flow::CodeNode& {
            return builder
                .add_library_node<math::cmath::CMathNode>(block, DebugInfo(), function, types::PrimitiveType::Float);
        };
        SCOPED_TRACE(static_cast<int>(function));
        auto sdfg = elementwise(512, make, inputs);
        schedule_for_axelera(*sdfg);
        EXPECT_EQ(error_of(*sdfg), "");
    }
}

TEST(AxScriptTest, UnsupportedMathFunctionIsRejected) {
    auto sdfg = elementwise(512, math::cmath::CMathFunction::atan, "a");
    schedule_for_axelera(*sdfg);

    EXPECT_NE(error_of(*sdfg).find("math function atanf on Float on the DPU"), std::string::npos) << error_of(*sdfg);
}

TEST(AxScriptTest, ComparisonIsRejectedByName) {
    auto sdfg = elementwise(512, data_flow::TaskletCode::fp_olt, {"a", "b"});
    schedule_for_axelera(*sdfg);

    EXPECT_NE(error_of(*sdfg).find("a float comparison (the DPU has no select)"), std::string::npos) << error_of(*sdfg);
}

TEST(AxScriptTest, RintStoredAsFloatIsRejected) {
    // rint lowers to a copy, as the DPU rounds only when it narrows to int8.
    auto sdfg = elementwise(512, math::cmath::CMathFunction::rint, "a");
    schedule_for_axelera(*sdfg);

    EXPECT_NE(error_of(*sdfg).find("rint on the DPU"), std::string::npos) << error_of(*sdfg);
}

TEST(AxScriptTest, SumReduction) {
    auto sdfg = reduction(512, structured_control_flow::ReductionOperation::Add, "0.0");
    schedule_for_axelera(*sdfg);

    EXPECT_EQ(
        generate_axscript(*sdfg),
        R"(import axelera.compiler.alto.script as A

# docc: SDFG arguments in order with their element counts and PWORD buffer shapes ("out" buffers are returned through A.output) and AI cores used.
_docc_arguments = [("a", "in", 512, (8,)), ("out", "out", 1, (1,))]
_docc_argument_order = ["a", "out"]
_docc_argument_sources = {}
_docc_num_cores = 1
# docc: the generation of AI processors the module is compiled for, and alto's name of it.
_docc_arch = "metis"
_docc_generation = "omega"
# docc: bytes the DMA moves between DDR and the AI cores, over all cores: tile copies, IMC loads, and datapath streams straight from and to DDR.
_docc_dma_bytes = {"ddr_to_l1": 0, "l1_to_ddr": 0, "ddr_to_imc": 0, "streamed_in": 2048, "streamed_out": 256}


@A.ir_module
class red:
    @A.prim_func
    def main(a: A.Buffer((8,), "float32x64", scope=A.DDR)):
        out = A.alloc_buffer((1,), "float32x64", scope=A.DDR)
        # docc: DMA 2048 B streamed in, 256 B streamed out
        with A.Datapath():
            s0_0 = A.decl_stream("float32x64")
            s0_out = A.decl_stream("float32x64")
            with A.IFD(num=0):
                for k_tile0 in A.serial(8):
                    s0_0.push(a[k_tile0])
            with A.DPU():
                r0 = A.array("float18x64", size=2)
                r0[0] = A.cast(s0_0.pop(), "float18x64")
                r0[1] = r0[0]
                for k_tile0 in A.serial(7):
                    r0[0] = A.cast(s0_0.pop(), "float18x64")
                    r0[1] = r0[1] + r0[0]
                r0[1] = A.dpu.ops.add_reduce(r0[1])
                s0_out.push(r0[1])
            with A.ODR():
                out[0] = s0_out.pop()
        A.output(out)
)"
    );
}

TEST(AxScriptTest, MaxReductionOnTwoCores) {
    auto sdfg = reduction(512, structured_control_flow::ReductionOperation::Max, "-inf");
    schedule_for_axelera(*sdfg, 2);

    auto& cores = dynamic_cast<structured_control_flow::Reduce&>(sdfg->root().at(1));
    EXPECT_TRUE(axelera::ScheduleType_Axelera::is(cores.schedule_type(), axelera::Level::Core));

    auto code = generate_axscript(*sdfg);
    std::vector<std::string> in_order = {
        "_docc_num_cores = 2",
        "        acc_partials0 = A.alloc_buffer((2,), \"float32x64\", scope=A.L2)\n"
        "        with A.AICore(core=0):\n",
        "                    for k_tile1 in A.serial(4):\n"
        "                        s0_0.push(a[k_tile1])\n",
        "                        r0[1] = A.max(r0[1], r0[0])\n",
        "                    s0_out.push(r0[1])\n"
        "                with A.ODR():\n"
        "                    acc_partials0[0] = s0_out.pop()\n"
        "            A.barrier(0, 1)\n"
        "            A.barrier(0, 1)\n"
        "        with A.AICore(core=1):\n",
        "                        s1_0.push(a[4 + k_tile1])\n",
        "                    acc_partials0[1] = s1_out.pop()\n"
        "            A.barrier(0, 1)\n"
        "            with A.Datapath():\n",
        "                        s2_0.push(acc_partials0[c2])\n",
        "                    r2[0] = A.dpu.ops.max_reduce(r2[0])\n",
        // Core 0 waits for the combined result, which core 1 stores after the cores' partials.
        "                    out[0] = s2_out.pop()\n"
        "            A.barrier(0, 1)\n"
        "        A.output(out)\n",
    };
    size_t position = 0;
    for (auto& part : in_order) {
        auto found = code.find(part, position);
        ASSERT_NE(found, std::string::npos) << "missing in order: " << part << "\n" << code;
        position = found + part.size();
    }
    EXPECT_EQ(code.find("max_reduce"), code.rfind("max_reduce")) << "only the combine reduces lanes\n" << code;
}

TEST(AxScriptTest, MinReductionUsesMin) {
    auto sdfg = reduction(128, structured_control_flow::ReductionOperation::Min, "inf");
    schedule_for_axelera(*sdfg);

    auto code = generate_axscript(*sdfg);
    EXPECT_NE(code.find("r0[1] = A.min(r0[1], r0[0])"), std::string::npos) << code;
    EXPECT_NE(code.find("r0[1] = A.dpu.ops.min_reduce(r0[1])"), std::string::npos) << code;
}

TEST(AxScriptTest, NonIdentityStartCombinesWithTheResult) {
    auto sdfg = reduction(512, structured_control_flow::ReductionOperation::Add, "1.0");
    schedule_for_axelera(*sdfg);

    auto code = generate_axscript(*sdfg);
    EXPECT_NE(code.find("_docc_c0_lanes = [1.0] * 64"), std::string::npos) << code;
    EXPECT_NE(code.find("r0[1] = A.dpu.ops.add_reduce(r0[1])\n"), std::string::npos) << code;
    EXPECT_NE(code.find("r0[3] = r0[1] + r0[2]\n"), std::string::npos) << code;
}

TEST(AxScriptTest, LongReductionFoldsChunksIntoPartials) {
    auto sdfg = reduction(256 * 64, structured_control_flow::ReductionOperation::Add, "0.0");
    schedule_for_axelera(*sdfg);

    // alto cannot fit DPU loops over many more PWORDs, so each datapath folds 64 PWORDs into a partial.
    auto code = generate_axscript(*sdfg);
    std::vector<std::string> in_order = {
        "        acc_partials0 = A.alloc_buffer((4,), \"float32x64\", scope=A.L2)\n"
        "        for k_tile0_chunk in A.grid(4):\n",
        "                    for k_tile0 in A.serial(64):\n"
        "                        s0_0.push(a[k_tile0 + 64*k_tile0_chunk])\n",
        "                    acc_partials0[k_tile0_chunk] = s0_out.pop()\n",
        "                    s1_0.push(acc_partials0[c1])\n",
        "                r1[0] = A.dpu.ops.add_reduce(r1[0])\n",
        "                out[0] = s1_out.pop()\n",
    };
    size_t position = 0;
    for (auto& part : in_order) {
        auto found = code.find(part, position);
        ASSERT_NE(found, std::string::npos) << "missing in order: " << part << "\n" << code;
        position = found + part.size();
    }
    EXPECT_EQ(code.find("add_reduce"), code.rfind("add_reduce")) << "only the combine reduces lanes\n" << code;
}

TEST(AxScriptTest, RoundedValuesNarrowToInt8) {
    auto sdfg = narrowing(512, true);
    schedule_for_axelera(*sdfg);

    auto code = generate_axscript(*sdfg);
    EXPECT_NE(code.find("s0_out = A.decl_stream(\"int8x64\")"), std::string::npos) << code;
    EXPECT_NE(code.find("s0_out.push(A.cast(r0[2], \"int8x64\"))"), std::string::npos) << code;
}

TEST(AxScriptTest, TruncatingToInt8CopiesOnTheRiscV) {
    // The DPU rounds when it stores to int8, where C truncates: an unrounded conversion is a copy of single elements,
    // which the RISC-V converts as C does.
    auto sdfg = narrowing(512, false);
    schedule_for_axelera(*sdfg);

    auto code = generate_axscript(*sdfg);
    EXPECT_NE(code.find("            A.extern(\"_docc_copy_elements\", a, q, 512, 0, 1, 0, 1)\n"), std::string::npos)
        << code;
    EXPECT_EQ(code.find("A.Datapath()"), std::string::npos) << code;
}

TEST(AxScriptTest, TransposesNestsWhoseLanesSplitPwords) {
    REQUIRE_PLANNING_SERVER();
    auto sdfg = rotate_half();
    {
        builder::StructuredSDFGBuilder builder(*sdfg);
        Options options;
        options.set(std::string(axelera::NUM_CORES.key), int64_t{2});
        sdfg::analysis::AnalysisManager analysis_manager(*sdfg, options);
        EXPECT_TRUE(pre_schedule(builder, analysis_manager));
    }
    schedule_for_axelera(*sdfg, 2);
    auto code = generate_axscript(*sdfg);
    // The tokens run along the lanes: in comes in transposed, out goes back per head.
    EXPECT_NE(code.find("atomic.vector_transpose(in"), std::string::npos) << code;
    EXPECT_NE(code.find("output=out["), std::string::npos) << code;
    // rotate_half negates half of the lanes: the DPU multiplies them by -1.
    EXPECT_NE(code.find("_docc_c0_lanes = [-1.0] * 64\n"), std::string::npos) << code;
}

namespace {

/// for t < 4: B[1:-1, 1:-1] = 0.25 * (four neighbors of A); A[1:-1, 1:-1] = the same of B, over n x n.
std::unique_ptr<StructuredSDFG> jacobi_steps(int64_t n) {
    builder::StructuredSDFGBuilder builder("jacobi_steps", FunctionType_CPU);
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer pointer(f32);
    builder.add_container("A", pointer, true);
    builder.add_container("B", pointer, true);
    for (auto name : {"t", "i", "j", "x", "y"}) {
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
    }
    auto t = sdfg::symbolic::symbol("t");
    auto& time = builder.add_for(
        builder.subject().root(),
        t,
        sdfg::symbolic::Lt(t, sdfg::symbolic::integer(4)),
        sdfg::symbolic::zero(),
        sdfg::symbolic::add(t, sdfg::symbolic::one())
    );
    auto map = [&](structured_control_flow::Sequence& parent, const char* name) -> structured_control_flow::Map& {
        auto v = sdfg::symbolic::symbol(name);
        return builder.add_map(
            parent,
            v,
            sdfg::symbolic::Lt(v, sdfg::symbolic::integer(n - 2)),
            sdfg::symbolic::zero(),
            sdfg::symbolic::add(v, sdfg::symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
    };
    auto step = [&](const char* row, const char* column, const std::string& in, const std::string& out) {
        auto& rows = map(time.root(), row);
        auto& columns = map(rows.root(), column);
        auto r = sdfg::symbolic::symbol(row);
        auto c = sdfg::symbolic::symbol(column);
        auto at = [&](int64_t dr, int64_t dc) {
            return sdfg::symbolic::
                add(sdfg::symbolic::mul(sdfg::symbolic::integer(n), sdfg::symbolic::add(r, sdfg::symbolic::integer(1 + dr))),
                    sdfg::symbolic::add(c, sdfg::symbolic::integer(1 + dc)));
        };
        auto& block = builder.add_block(columns.root());
        std::string sum = builder.find_new_name("_sum");
        builder.add_container(sum, f32);
        auto& first = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, builder.add_access(block, in), first, "_in1", {at(-1, 0)}, pointer);
        builder.add_computational_memlet(block, builder.add_access(block, in), first, "_in2", {at(1, 0)}, pointer);
        auto* partial = &builder.add_access(block, sum);
        builder.add_computational_memlet(block, first, "_out", *partial, {}, f32);
        for (auto [dr, dc] : {std::pair{0, -1}, std::pair{0, 1}}) {
            auto& add = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
            builder.add_computational_memlet(block, *partial, add, "_in1", {}, f32);
            builder.add_computational_memlet(block, builder.add_access(block, in), add, "_in2", {at(dr, dc)}, pointer);
            partial = &builder.add_access(block, sum);
            builder.add_computational_memlet(block, add, "_out", *partial, {}, f32);
        }
        auto& scale = builder.add_tasklet(block, data_flow::TaskletCode::fp_mul, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, *partial, scale, "_in1", {}, f32);
        builder.add_computational_memlet(block, builder.add_constant(block, "0.25", f32), scale, "_in2", {}, f32);
        builder.add_computational_memlet(block, scale, "_out", builder.add_access(block, out), {at(0, 0)}, pointer);
    };
    step("i", "j", "A", "B");
    step("x", "y", "B", "A");
    return builder.move();
}

} // namespace

TEST(AxScriptTest, KeepsATimeLoopsStencilArraysInL1) {
    // The plan keeps the time loop inside one core's block, whose program stages A and B in rows of whole PWORDs that
    // start the stencils' writes at a PWORD: the replayed loop runs the halo schedules on them, moving nothing.
    REQUIRE_PLANNING_SERVER();
    auto sdfg = jacobi_steps(150);
    {
        builder::StructuredSDFGBuilder builder(*sdfg);
        sdfg::analysis::AnalysisManager analysis_manager(*sdfg);
        pre_schedule(builder, analysis_manager);
    }
    schedule_for_axelera(*sdfg);
    auto code = generate_axscript(*sdfg);
    auto begin = code.find("A.extern(\"_docc_loop_c0\"");
    ASSERT_NE(begin, std::string::npos) << code;
    auto end = code.find("A.extern(\"_docc_loop_c0\"", begin + 1);
    ASSERT_NE(end, std::string::npos) << code;
    auto body = code.substr(begin, end - begin);
    EXPECT_EQ(body.find("scope=A.DDR"), std::string::npos) << body;
    EXPECT_EQ(body.find("_docc_scratch"), std::string::npos) << body;
    EXPECT_NE(body.find("atomic.vector_transpose"), std::string::npos) << body;
}
