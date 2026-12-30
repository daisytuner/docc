#include "sdfg/tiles/transformations/local_storage.h"

#include <gtest/gtest.h>

#include <set>

#include "sdfg/memory/pointer.h"

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/library_nodes/barrier_local_node.h"
#include "sdfg/data_flow/library_nodes/math/blas/gemm_node.h"
#include "sdfg/data_flow/library_nodes/math/cmath/cmath_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/data_flow/library_nodes/metadata_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/memset.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/function.h"
#include "sdfg/loops/transformations/loop_tiling.h"
#include "sdfg/memory/layout.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/structured_control_flow/reduce.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/targets/cuda/cuda.h"
#include "sdfg/targets/gpu/gpu_schedule_type.h"
#include "sdfg/targets/gpu/passes/reduction_shared_memory_delinearization.h"
#include "sdfg/tiles/analysis/reduction_buffer_analysis.h"
#include "sdfg/tiles/analysis/tile_analysis.h"
#include "sdfg/tiles/library_nodes/tile_copy_node.h"
#include "sdfg/tiles/locality.h"
#include "sdfg/tiles/tile_target_registry.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/tensor.h"
#include "sdfg/types/type.h"
#include "sdfg_debug_dump.h"

using namespace sdfg;
using tiles::TileAnalysis;
using transformations::LocalStorage;

namespace {

/// Indices of tile dimensions whose extent is not 1 (i.e. real buffer dims).
std::vector<size_t> varying_dims(const memory::Access& tile) {
    std::vector<size_t> dims;
    auto extents = tile.extents_approx();
    for (size_t d = 0; d < extents.size(); d++) {
        if (!extents[d].is_null() && !symbolic::eq(extents[d], symbolic::integer(1))) {
            dims.push_back(d);
        }
    }
    return dims;
}

/// True if every tile extent resolves to an integer constant (CPU precondition).
bool all_extents_integer(const memory::Access& tile) {
    for (auto& e : tile.extents_approx()) {
        if (e.is_null() || !SymEngine::is_a<SymEngine::Integer>(*e)) {
            return false;
        }
    }
    return true;
}

/// Tile extents (as a copy) for concise assertions.
symbolic::MultiExpression extents_of(const memory::AccessGroup& group) {
    return group.tile.extents_approx();
}
/// Tile layout strides (as a vector) for concise assertions.
std::vector<symbolic::Expression> strides_of(const memory::AccessGroup& group) {
    return {group.tile.layout.strides().begin(), group.tile.layout.strides().end()};
}

} // namespace

// =====================================================================
// Tile identification (constant-bounded groups)
// =====================================================================

/**
 * Tile_Constant: pointer read at a constant location inside the loop.
 *   for i = 0..4: C += A[5]
 * Expected tile: scalar (no varying dims) — register promotion of a load.
 */
TEST(LocalStorageTest, Tile_Constant) {
    builder::StructuredSDFGBuilder builder("ls_cpu_constant", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    types::Pointer opaque;
    builder.add_container("i", sym);
    builder.add_container("A", opaque, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1))
    );
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_in = builder.add_access(block, "C");
    auto& c_out = builder.add_access(block, "C");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, tasklet, "_in1", {}, elem);
    builder.add_computational_memlet(block, a_in, tasklet, "_in2", {symbolic::integer(5)}, ptr);
    builder.add_computational_memlet(block, tasklet, "_out", c_out, {}, elem);

    analysis::AnalysisManager am(builder.subject());
    auto summary = memory::body_uses(builder.subject(), loop, "A");
    EXPECT_TRUE(summary.reads);
    EXPECT_FALSE(summary.writes);

    auto* group = tiles::localizable_tile(loop, "A", am);
    ASSERT_NE(group, nullptr);
    EXPECT_TRUE(all_extents_integer(group->tile));
    EXPECT_EQ(varying_dims(group->tile).size(), 0u); // scalar tile
}

/**
 * Tile_Accumulator: pointer used as an accumulator at a constant location.
 *   for i = 0..4: C[0] = C[0] + A[i]
 * Expected tile: scalar (no varying dims), read AND written.
 */
TEST(LocalStorageTest, Tile_Accumulator) {
    builder::StructuredSDFGBuilder builder("ls_cpu_accumulator", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    types::Pointer opaque;
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", opaque, true);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1))
    );
    // C[0] = C[0] + A[i]
    auto& block = builder.add_block(loop.root());
    auto& c_in = builder.add_access(block, "C");
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, tasklet, "_in1", {symbolic::integer(0)}, ptr);
    builder.add_computational_memlet(block, a_in, tasklet, "_in2", {i}, ptr);
    builder.add_computational_memlet(block, tasklet, "_out", c_out, {symbolic::integer(0)}, ptr);

    analysis::AnalysisManager am(builder.subject());
    auto summary = memory::body_uses(builder.subject(), loop, "C");
    EXPECT_TRUE(summary.reads);
    EXPECT_TRUE(summary.writes);

    auto* group = tiles::localizable_tile(loop, "C", am);
    ASSERT_NE(group, nullptr);
    EXPECT_TRUE(all_extents_integer(group->tile));
    EXPECT_EQ(varying_dims(group->tile).size(), 0u); // scalar accumulator tile
}

/**
 * Tile_Row: contiguous row of a linearized 2D array, localized at the
 * (single, outermost) loop.
 *   for j = 0..8: C[2*8 + j] = A[j]
 * Row = fixed row 2, varying column j → dense stride-1 tile of extent 8.
 */
TEST(LocalStorageTest, Tile_Row) {
    builder::StructuredSDFGBuilder builder("ls_cpu_tile_row", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    types::Pointer opaque;
    builder.add_container("j", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", opaque, true);

    auto j = symbolic::symbol("j");
    auto& loop = builder.add_for(
        builder.subject().root(),
        j,
        symbolic::Lt(j, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(j, symbolic::integer(1))
    );
    // C[2*8 + j] = A[j]
    auto row_idx = symbolic::add(symbolic::mul(symbolic::integer(2), symbolic::integer(8)), j);
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, a_in, tasklet, "_in", {j}, ptr);
    builder.add_computational_memlet(block, tasklet, "_out", c_out, {row_idx}, ptr);

    analysis::AnalysisManager am(builder.subject());
    EXPECT_TRUE(memory::body_uses(builder.subject(), loop, "C").writes);

    auto* group = tiles::localizable_tile(loop, "C", am);
    ASSERT_NE(group, nullptr);
    EXPECT_TRUE(all_extents_integer(group->tile));

    auto dims = varying_dims(group->tile);
    ASSERT_EQ(dims.size(), 1u);
    auto extents = group->tile.extents_approx();
    EXPECT_TRUE(symbolic::eq(extents[dims[0]], symbolic::integer(8)));

    // Row is contiguous: the varying dimension has unit stride.
    std::vector<symbolic::Expression> strides(group->tile.layout.strides().begin(), group->tile.layout.strides().end());
    EXPECT_TRUE(symbolic::eq(strides[dims[0]], symbolic::integer(1)));
}

/**
 * Tile_SelectedRow: the row an index loaded before the loop selects.
 *   sel = idx[0]; for j = 0..64: acc[j] = acc[j] + A[256*sel + j]
 * The loop does not write sel, so it is opaque within the loop like a parameter: the row forms a tile, which is
 * staged before the loop by a copy at offset 256*sel.
 */
TEST(LocalStorageTest, Tile_SelectedRow) {
    builder::StructuredSDFGBuilder builder("ls_selected_row", FunctionType_CPU);
    types::Scalar index(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    types::Pointer index_ptr(index);
    builder.add_container("j", index);
    builder.add_container("sel", index);
    builder.add_container("idx", index_ptr, true);
    builder.add_container("A", ptr, true);
    builder.add_container("acc", ptr, true);
    auto& root = builder.subject().root();
    auto& load = builder.add_block(root);
    auto& assign = builder.add_tasklet(load, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(load, builder.add_access(load, "idx"), assign, "_in", {symbolic::zero()}, index_ptr);
    builder.add_computational_memlet(load, assign, "_out", builder.add_access(load, "sel"), {}, index);

    auto j = symbolic::symbol("j");
    auto& loop =
        builder
            .add_for(root, j, symbolic::Lt(j, symbolic::integer(64)), symbolic::zero(), symbolic::add(j, symbolic::one()));
    auto& block = builder.add_block(loop.root());
    auto& add = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, builder.add_access(block, "acc"), add, "_in1", {j}, ptr);
    auto& a = builder.add_access(block, "A");
    auto offset = symbolic::mul(symbolic::integer(256), symbolic::symbol("sel"));
    builder.add_computational_memlet(block, a, add, "_in2", {symbolic::add(offset, j)}, ptr);
    builder.add_computational_memlet(block, add, "_out", builder.add_access(block, "acc"), {j}, ptr);

    analysis::AnalysisManager am(builder.subject());
    ASSERT_NE(tiles::localizable_tile(loop, "A", am), nullptr);
    transformations::LocalStorage stage(loop, a);
    ASSERT_TRUE(stage.can_be_applied(builder, am));
    stage.apply(builder, am);

    // load, copy, loop
    ASSERT_EQ(root.size(), 3);
    auto& copy_block = dynamic_cast<structured_control_flow::Block&>(root.at(1));
    auto* copy = dynamic_cast<tiles::TileCopyNode*>(*copy_block.dataflow().library_nodes().begin());
    ASSERT_NE(copy, nullptr);
    EXPECT_TRUE(symbolic::eq(copy->plan().src.offset(), offset));
    EXPECT_TRUE(symbolic::eq(copy->plan().src.shape()[0], symbolic::integer(64)));
}

/**
 * Tile_SelectedPerIteration: an index the loop itself loads selects a different row each iteration, so the row is
 * not a tile of the loop.
 */
TEST(LocalStorageTest, Tile_SelectedPerIteration) {
    builder::StructuredSDFGBuilder builder("ls_selected_per_iteration", FunctionType_CPU);
    types::Scalar index(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    types::Pointer index_ptr(index);
    builder.add_container("i", index);
    builder.add_container("j", index);
    builder.add_container("sel", index);
    builder.add_container("idx", index_ptr, true);
    builder.add_container("A", ptr, true);
    builder.add_container("acc", ptr, true);
    auto i = symbolic::symbol("i"), j = symbolic::symbol("j");
    auto& outer = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one())
    );
    auto& load = builder.add_block(outer.root());
    auto& assign = builder.add_tasklet(load, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(load, builder.add_access(load, "idx"), assign, "_in", {i}, index_ptr);
    builder.add_computational_memlet(load, assign, "_out", builder.add_access(load, "sel"), {}, index);
    auto& inner = builder.add_for(
        outer.root(), j, symbolic::Lt(j, symbolic::integer(64)), symbolic::zero(), symbolic::add(j, symbolic::one())
    );
    auto& block = builder.add_block(inner.root());
    auto& add = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, builder.add_access(block, "acc"), add, "_in1", {j}, ptr);
    builder.add_computational_memlet(
        block,
        builder.add_access(block, "A"),
        add,
        "_in2",
        {symbolic::add(symbolic::mul(symbolic::integer(256), symbolic::symbol("sel")), j)},
        ptr
    );
    builder.add_computational_memlet(block, add, "_out", builder.add_access(block, "acc"), {j}, ptr);

    analysis::AnalysisManager am(builder.subject());
    EXPECT_NE(tiles::localizable_tile(inner, "A", am), nullptr);
    EXPECT_EQ(tiles::localizable_tile(outer, "A", am), nullptr);
}

/**
 * Tile_SelectedByAssignment: as above, with the index set by an assignment block in the loop.
 *   for i = 0..4: { sel = i; for j = 0..64: acc[j] = A[256*sel + j] }
 */
TEST(LocalStorageTest, Tile_SelectedByAssignment) {
    builder::StructuredSDFGBuilder builder("ls_selected_by_assignment", FunctionType_CPU);
    types::Scalar index(types::PrimitiveType::UInt64);
    types::Pointer ptr{types::Scalar(types::PrimitiveType::Float)};
    builder.add_container("i", index);
    builder.add_container("j", index);
    builder.add_container("sel", index);
    builder.add_container("A", ptr, true);
    builder.add_container("acc", ptr, true);
    auto i = symbolic::symbol("i"), j = symbolic::symbol("j"), sel = symbolic::symbol("sel");
    auto& outer = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one())
    );
    builder.add_assignments(outer.root(), {{sel, i}});
    auto& inner = builder.add_for(
        outer.root(), j, symbolic::Lt(j, symbolic::integer(64)), symbolic::zero(), symbolic::add(j, symbolic::one())
    );
    auto& block = builder.add_block(inner.root());
    auto& assign = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(
        block,
        builder.add_access(block, "A"),
        assign,
        "_in",
        {symbolic::add(symbolic::mul(symbolic::integer(256), sel), j)},
        ptr
    );
    builder.add_computational_memlet(block, assign, "_out", builder.add_access(block, "acc"), {j}, ptr);

    analysis::AnalysisManager am(builder.subject());
    EXPECT_NE(tiles::localizable_tile(inner, "A", am), nullptr);
    EXPECT_EQ(tiles::localizable_tile(outer, "A", am), nullptr);
}

/**
 * Tile_Column: strided column of a 2D array, localized at the (single,
 * outermost) loop.
 *   float (*C)[8]; for i = 0..4: C[i][3] = A[i]
 * Column = fixed column 3, varying row i → dense buffer of extent 4 packing a
 * stride-8 access.
 *
 * Unlike a contiguous row (recoverable from a flat linearized index), a strided
 * column is only tileable when the row width is known from the layout — hence
 * the 2D pointer type. A single flat access such as C[i*8+3] carries no
 * dimension bounded by 8, so the width cannot be inferred and no tile forms.
 */
TEST(LocalStorageTest, Tile_Column) {
    builder::StructuredSDFGBuilder builder("ls_cpu_tile_column", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Array row(elem, symbolic::integer(8)); // float[8]
    types::Pointer ptr(row); // float (*)[8]
    types::Pointer flat_ptr(elem);
    types::Pointer opaque;
    builder.add_container("i", sym);
    builder.add_container("A", flat_ptr, true);
    builder.add_container("C", opaque, true);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1))
    );
    // C[i][3] = A[i]
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, a_in, tasklet, "_in", {i}, flat_ptr);
    builder.add_computational_memlet(block, tasklet, "_out", c_out, {i, symbolic::integer(3)}, ptr);

    analysis::AnalysisManager am(builder.subject());
    EXPECT_TRUE(memory::body_uses(builder.subject(), loop, "C").writes);

    auto* group = tiles::localizable_tile(loop, "C", am);
    ASSERT_NE(group, nullptr);
    EXPECT_TRUE(all_extents_integer(group->tile));

    auto dims = varying_dims(group->tile);
    ASSERT_EQ(dims.size(), 1u);
    auto extents = group->tile.extents_approx();
    EXPECT_TRUE(symbolic::eq(extents[dims[0]], symbolic::integer(4)));

    // Column is strided: the varying (row) dimension has stride 8 (row length).
    std::vector<symbolic::Expression> strides(group->tile.layout.strides().begin(), group->tile.layout.strides().end());
    EXPECT_TRUE(symbolic::eq(strides[dims[0]], symbolic::integer(8)));
}

/**
 * Tile_2DBox: block-wise consumer of a 2D matrix.
 *
 *   for i_tile = 0..M step MC:
 *       for j_tile = 0..N step NC:
 *           for i = i_tile..min(i_tile+MC, M):     // localize here
 *               for j = j_tile..min(j_tile+NC, N):
 *                   C += A[i*N + j]
 *
 * At the i loop the tile is a MC x NC block of A. The extents are integer
 * constants (the tile sizes) even though the strides remain symbolic (row
 * length N) — exactly what a block-wise matrix consumer wants.
 */
TEST(LocalStorageTest, Tile_2DBox) {
    builder::StructuredSDFGBuilder builder("ls_cpu_2dbox", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    builder.add_container("M", sym, true);
    builder.add_container("N", sym, true);
    builder.add_container("i_tile", sym);
    builder.add_container("j_tile", sym);
    builder.add_container("i", sym);
    builder.add_container("j", sym);

    types::Scalar elem(types::PrimitiveType::Double);
    builder.add_container("C", elem);
    types::Pointer ptr(elem);
    builder.add_container("A", ptr, true);

    auto MC = symbolic::integer(64);
    auto NC = symbolic::integer(32);
    auto M = symbolic::symbol("M");
    auto N = symbolic::symbol("N");
    auto i_tile = symbolic::symbol("i_tile");
    auto j_tile = symbolic::symbol("j_tile");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");

    auto& root = builder.subject().root();
    auto& i_tile_loop =
        builder.add_for(root, i_tile, symbolic::Lt(i_tile, M), symbolic::integer(0), symbolic::add(i_tile, MC));
    auto& j_tile_loop =
        builder
            .add_for(i_tile_loop.root(), j_tile, symbolic::Lt(j_tile, N), symbolic::integer(0), symbolic::add(j_tile, NC));
    auto& i_loop = builder.add_for(
        j_tile_loop.root(),
        i,
        symbolic::And(symbolic::Lt(i, symbolic::add(i_tile, MC)), symbolic::Lt(i, M)),
        i_tile,
        symbolic::add(i, symbolic::one())
    );
    auto& j_loop = builder.add_for(
        i_loop.root(),
        j,
        symbolic::And(symbolic::Lt(j, symbolic::add(j_tile, NC)), symbolic::Lt(j, N)),
        j_tile,
        symbolic::add(j, symbolic::one())
    );

    // C += A[i*N + j]
    auto& block = builder.add_block(j_loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_in = builder.add_access(block, "C");
    auto& c_out = builder.add_access(block, "C");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, tasklet, "_in1", {}, elem);
    builder.add_computational_memlet(block, a_in, tasklet, "_in2", {symbolic::add(symbolic::mul(i, N), j)}, ptr);
    builder.add_computational_memlet(block, tasklet, "_out", c_out, {}, elem);

    analysis::AnalysisManager am(builder.subject());
    auto* group = tiles::localizable_tile(i_loop, "A", am);
    ASSERT_NE(group, nullptr);
    EXPECT_TRUE(tiles::is_constant_bounded(group));

    auto dims = varying_dims(group->tile);
    ASSERT_EQ(dims.size(), 2u);
    auto extents = extents_of(*group);
    EXPECT_TRUE(symbolic::eq(extents[dims[0]], MC)); // 64 rows
    EXPECT_TRUE(symbolic::eq(extents[dims[1]], NC)); // 32 cols

    // Row-major block of a matrix with symbolic row length N: outer stride N,
    // inner stride 1.
    auto strides = strides_of(*group);
    EXPECT_TRUE(symbolic::eq(strides[dims[0]], N));
    EXPECT_TRUE(symbolic::eq(strides[dims[1]], symbolic::integer(1)));
}

namespace {

/// Builds a tiled 2D r-point stencil `B[i,j] = sum A[i±r, j], A[i, j±r]`
/// (linearized over row length M, tiled by IT x JT = 32 x 32) and returns the
/// inner i loop and the center A access node. The bounding-box tile at the i
/// loop must include the halo, giving extents (IT + 2r) x (JT + 2r).
struct TiledStencil {
    structured_control_flow::StructuredLoop* i_loop;
    data_flow::AccessNode* a_center;
};

TiledStencil build_tiled_stencil(builder::StructuredSDFGBuilder& builder, long radius) {
    types::Scalar sym(types::PrimitiveType::UInt64);
    builder.add_container("N", sym, true);
    builder.add_container("M", sym, true);
    builder.add_container("i_tile", sym);
    builder.add_container("j_tile", sym);
    builder.add_container("i", sym);
    builder.add_container("j", sym);

    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("A", ptr, true);
    builder.add_container("B", ptr, true);

    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    auto i_tile = symbolic::symbol("i_tile");
    auto j_tile = symbolic::symbol("j_tile");
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto IT = symbolic::integer(32);
    auto JT = symbolic::integer(32);
    auto r = symbolic::integer(radius);

    auto N_lo = symbolic::sub(N, symbolic::integer(radius));
    auto M_lo = symbolic::sub(M, symbolic::integer(radius));

    auto& root = builder.subject().root();
    auto& i_tile_loop = builder.add_for(root, i_tile, symbolic::Lt(i_tile, N_lo), r, symbolic::add(i_tile, IT));
    auto& j_tile_loop =
        builder.add_for(i_tile_loop.root(), j_tile, symbolic::Lt(j_tile, M_lo), r, symbolic::add(j_tile, JT));
    auto& i_loop = builder.add_for(
        j_tile_loop.root(),
        i,
        symbolic::And(symbolic::Lt(i, symbolic::add(i_tile, IT)), symbolic::Lt(i, N_lo)),
        i_tile,
        symbolic::add(i, symbolic::one())
    );
    auto& j_loop = builder.add_for(
        i_loop.root(),
        j,
        symbolic::And(symbolic::Lt(j, symbolic::add(j_tile, JT)), symbolic::Lt(j, M_lo)),
        j_tile,
        symbolic::add(j, symbolic::one())
    );

    auto center = symbolic::add(symbolic::mul(i, M), j);
    auto north = symbolic::add(symbolic::mul(symbolic::sub(i, r), M), j);
    auto south = symbolic::add(symbolic::mul(symbolic::add(i, r), M), j);
    auto west = symbolic::add(symbolic::mul(i, M), symbolic::sub(j, r));
    auto east = symbolic::add(symbolic::mul(i, M), symbolic::add(j, r));

    // B[center] = A[center]
    auto& block = builder.add_block(j_loop.root());
    auto& a_center = builder.add_access(block, "A");
    auto& b_out = builder.add_access(block, "B");
    auto& t0 = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, a_center, t0, "_in", {center}, ptr);
    builder.add_computational_memlet(block, t0, "_out", b_out, {center}, ptr);

    auto add_neighbor = [&](const symbolic::Expression& off) {
        auto& blk = builder.add_block(j_loop.root());
        auto& a_n = builder.add_access(blk, "A");
        auto& b_in = builder.add_access(blk, "B");
        auto& b_o = builder.add_access(blk, "B");
        auto& t = builder.add_tasklet(blk, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(blk, b_in, t, "_in1", {center}, ptr);
        builder.add_computational_memlet(blk, a_n, t, "_in2", {off}, ptr);
        builder.add_computational_memlet(blk, t, "_out", b_o, {center}, ptr);
    };
    add_neighbor(north);
    add_neighbor(south);
    add_neighbor(west);
    add_neighbor(east);

    return {&i_loop, &a_center};
}

} // namespace

/**
 * Tile_2DBoxWithHalo_Radius1: 5-point stencil (radius 1). The tile at the i
 * loop must include the +/-1 halo in each dimension → extents 34 x 34.
 */
TEST(LocalStorageTest, Tile_2DBoxWithHalo_Radius1) {
    builder::StructuredSDFGBuilder builder("ls_cpu_halo_r1", FunctionType_CPU);
    auto fix = build_tiled_stencil(builder, /*radius=*/1);

    analysis::AnalysisManager am(builder.subject());
    auto* group = tiles::localizable_tile(*fix.i_loop, "A", am);
    ASSERT_NE(group, nullptr);
    EXPECT_TRUE(tiles::is_constant_bounded(group));

    auto dims = varying_dims(group->tile);
    ASSERT_EQ(dims.size(), 2u);
    auto extents = extents_of(*group);
    EXPECT_TRUE(symbolic::eq(extents[dims[0]], symbolic::integer(34))); // IT + 2*1
    EXPECT_TRUE(symbolic::eq(extents[dims[1]], symbolic::integer(34))); // JT + 2*1
}

/**
 * Tile_2DBoxWithHalo_Radius2: 5-point stencil (radius 2). The halo grows to
 * +/-2 in each dimension → extents 36 x 36.
 */
TEST(LocalStorageTest, Tile_2DBoxWithHalo_Radius2) {
    builder::StructuredSDFGBuilder builder("ls_cpu_halo_r2", FunctionType_CPU);
    auto fix = build_tiled_stencil(builder, /*radius=*/2);

    analysis::AnalysisManager am(builder.subject());
    auto* group = tiles::localizable_tile(*fix.i_loop, "A", am);
    ASSERT_NE(group, nullptr);
    EXPECT_TRUE(tiles::is_constant_bounded(group));

    auto dims = varying_dims(group->tile);
    ASSERT_EQ(dims.size(), 2u);
    auto extents = extents_of(*group);
    EXPECT_TRUE(symbolic::eq(extents[dims[0]], symbolic::integer(36))); // IT + 2*2
    EXPECT_TRUE(symbolic::eq(extents[dims[1]], symbolic::integer(36))); // JT + 2*2
}

// =====================================================================
// Negative cases: no constantly bounded tile
// =====================================================================

/**
 * Tile_Negative_SymbolicBound: an untiled loop over a symbolic bound N produces a
 * tile whose extent is N — a coherent tile, but NOT a compile-time constant, so
 * a CPU local-storage transformation must reject it.
 */
TEST(LocalStorageTest, Tile_Negative_SymbolicBound) {
    builder::StructuredSDFGBuilder builder("ls_neg_symbolic", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("N", sym, true);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto N = symbolic::symbol("N");
    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(), i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::one())
    );
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_in = builder.add_access(block, "C");
    auto& c_out = builder.add_access(block, "C");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, tasklet, "_in1", {}, elem);
    builder.add_computational_memlet(block, a_in, tasklet, "_in2", {i}, ptr);
    builder.add_computational_memlet(block, tasklet, "_out", c_out, {}, elem);

    analysis::AnalysisManager am(builder.subject());
    auto* group = tiles::localizable_tile(loop, "A", am);
    ASSERT_NE(group, nullptr); // a tile exists...
    EXPECT_FALSE(tiles::is_constant_bounded(group)); // ...but its extent is symbolic (N)
}

/**
 * Tile_Negative_IndirectGather: a data-dependent (gather) index A[p], where p is
 * loaded from memory inside the loop, is not affine and cannot be bounded, so no
 * constantly bounded tile exists.
 */
TEST(LocalStorageTest, Tile_Negative_IndirectGather) {
    builder::StructuredSDFGBuilder builder("ls_neg_gather", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer fptr(elem);
    types::Pointer iptr(sym);
    builder.add_container("i", sym);
    builder.add_container("p", sym); // data-dependent index
    builder.add_container("idx", iptr, true);
    builder.add_container("A", fptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto p = symbolic::symbol("p");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );

    // p = idx[i]
    auto& b1 = builder.add_block(loop.root());
    auto& idx_in = builder.add_access(b1, "idx");
    auto& p_out = builder.add_access(b1, "p");
    auto& t1 = builder.add_tasklet(b1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(b1, idx_in, t1, "_in", {i}, iptr);
    builder.add_computational_memlet(b1, t1, "_out", p_out, {}, sym);

    // C += A[p]
    auto& b2 = builder.add_block(loop.root());
    auto& a_in = builder.add_access(b2, "A");
    auto& c_in = builder.add_access(b2, "C");
    auto& c_out = builder.add_access(b2, "C");
    auto& t2 = builder.add_tasklet(b2, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(b2, c_in, t2, "_in1", {}, elem);
    builder.add_computational_memlet(b2, a_in, t2, "_in2", {p}, fptr);
    builder.add_computational_memlet(b2, t2, "_out", c_out, {}, elem);

    analysis::AnalysisManager am(builder.subject());
    auto* group = tiles::localizable_tile(loop, "A", am);
    EXPECT_FALSE(tiles::is_constant_bounded(group)); // no analyzable, constant tile
}

/**
 * Tile_Degenerate_ConstantButHuge: two far-apart constant indices A[0], A[100] merge
 * into one group (constant base difference). The bounding box spans [0, 100], so
 * the tile is a CONSTANT 101-element buffer for only 2 accessed elements.
 *
 * MLA reports a large integer extent (NOT null) — overapproximate() only nulls
 * out sentinel-dependent extents, never constant ones. So is_constant_bounded is
 * TRUE here: it is necessary but NOT sufficient. It cannot see the degenerate
 * (sparse) density; a separate size/density guard is required.
 */
TEST(LocalStorageTest, Tile_Degenerate_ConstantButHuge) {
    builder::StructuredSDFGBuilder builder("ls_degenerate", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    // C += A[0] + A[100]
    auto& block = builder.add_block(loop.root());
    auto& a_lo = builder.add_access(block, "A");
    auto& a_hi = builder.add_access(block, "A");
    auto& c_in = builder.add_access(block, "C");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, a_lo, t, "_in1", {symbolic::integer(0)}, ptr);
    builder.add_computational_memlet(block, a_hi, t, "_in2", {symbolic::integer(100)}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {}, elem);
    // keep C an accumulator so the block is well-formed
    builder.add_computational_memlet(block, c_in, t, "_in1", {}, elem);

    analysis::AnalysisManager am(builder.subject());
    auto* group = tiles::localizable_tile(loop, "A", am);
    ASSERT_NE(group, nullptr);

    // The extent is a large constant, not null.
    auto extents = extents_of(*group);
    ASSERT_EQ(extents.size(), 1u);
    ASSERT_FALSE(extents[0].is_null());
    EXPECT_TRUE(symbolic::eq(extents[0], symbolic::integer(101)));

    // is_constant_bounded passes despite the buffer being 101 slots for 2 uses.
    EXPECT_TRUE(tiles::is_constant_bounded(group));
}

/**
 * Tile_MultipleGroups_SymbolicBases: SYR2K-style A[i*8+k] and A[j*8+k] read at the k
 * loop. Their bases (i*8 vs j*8) differ symbolically, so they do NOT merge — the
 * container has TWO tile groups at this scope. Each is on its own constant-bounded
 * (extent 8), but the container is NOT localizable as a single tile in v1.
 */
TEST(LocalStorageTest, Tile_MultipleGroups_SymbolicBases) {
    builder::StructuredSDFGBuilder builder("ls_multigroup", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("j", sym);
    builder.add_container("k", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");
    auto K = symbolic::integer(8);

    auto& root = builder.subject().root();
    auto& i_loop = builder.add_for(
        root, i, symbolic::Lt(i, symbolic::integer(4)), symbolic::integer(0), symbolic::add(i, symbolic::one())
    );
    auto& j_loop = builder.add_for(
        i_loop.root(), j, symbolic::Lt(j, symbolic::integer(4)), symbolic::integer(0), symbolic::add(j, symbolic::one())
    );
    auto& k_loop =
        builder.add_for(j_loop.root(), k, symbolic::Lt(k, K), symbolic::integer(0), symbolic::add(k, symbolic::one()));

    // C += A[i*8+k]
    auto& b1 = builder.add_block(k_loop.root());
    auto& a_ik = builder.add_access(b1, "A");
    auto& c_in1 = builder.add_access(b1, "C");
    auto& c_out1 = builder.add_access(b1, "C");
    auto& t1 = builder.add_tasklet(b1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(b1, c_in1, t1, "_in1", {}, elem);
    builder.add_computational_memlet(b1, a_ik, t1, "_in2", {symbolic::add(symbolic::mul(i, K), k)}, ptr);
    builder.add_computational_memlet(b1, t1, "_out", c_out1, {}, elem);

    // C += A[j*8+k]
    auto& b2 = builder.add_block(k_loop.root());
    auto& a_jk = builder.add_access(b2, "A");
    auto& c_in2 = builder.add_access(b2, "C");
    auto& c_out2 = builder.add_access(b2, "C");
    auto& t2 = builder.add_tasklet(b2, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(b2, c_in2, t2, "_in1", {}, elem);
    builder.add_computational_memlet(b2, a_jk, t2, "_in2", {symbolic::add(symbolic::mul(j, K), k)}, ptr);
    builder.add_computational_memlet(b2, t2, "_out", c_out2, {}, elem);

    analysis::AnalysisManager am(builder.subject());

    // Two distinct groups at the k loop (bases i*8 vs j*8 do not merge).
    auto* groups = tiles::tile_groups(k_loop, "A", am);
    ASSERT_NE(groups, nullptr);
    ASSERT_EQ(groups->size(), 2u);

    // Each group is a 2D tile [i..i] x [0..7] (resp. j) — one varying dim of 8.
    for (const auto& g : *groups) {
        EXPECT_TRUE(tiles::is_constant_bounded(&g));
        auto dims = varying_dims(g.tile);
        ASSERT_EQ(dims.size(), 1u);
        EXPECT_TRUE(symbolic::eq(extents_of(g)[dims[0]], K));
    }

    // Container-anchored: a multi-group container is NOT localizable in v1.
    EXPECT_EQ(tiles::localizable_tile(k_loop, "A", am), nullptr);
}

// =====================================================================
// Localizability gate: single-group coherence (tile)
// =====================================================================

/**
 * Tile_SingleGroup_Localizable: a container whose every access forms one coherent
 * tile is localizable — tile returns that group.
 */
TEST(LocalStorageTest, Tile_SingleGroup_Localizable) {
    builder::StructuredSDFGBuilder builder("ls_single_group", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    // C += A[i] (single contiguous group)
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_in = builder.add_access(block, "C");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, t, "_in1", {}, elem);
    builder.add_computational_memlet(block, a_in, t, "_in2", {i}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {}, elem);

    analysis::AnalysisManager am(builder.subject());
    auto* groups = tiles::tile_groups(loop, "A", am);
    ASSERT_NE(groups, nullptr);
    EXPECT_EQ(groups->size(), 1u);

    auto* single = tiles::localizable_tile(loop, "A", am);
    ASSERT_NE(single, nullptr);
    EXPECT_EQ(single, &groups->front());
}

/**
 * Tile_SplitNode_NotLocalizable: a SINGLE access node with two out-edges landing
 * in two different groups (A[i*8+k] and A[j*8+k]) is a split node. The container
 * has two groups → not localizable, even though there is only one access node.
 */
TEST(LocalStorageTest, Tile_SplitNode_NotLocalizable) {
    builder::StructuredSDFGBuilder builder("ls_split_node", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("j", sym);
    builder.add_container("k", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");
    auto K = symbolic::integer(8);

    auto& root = builder.subject().root();
    auto& i_loop = builder.add_for(
        root, i, symbolic::Lt(i, symbolic::integer(4)), symbolic::integer(0), symbolic::add(i, symbolic::one())
    );
    auto& j_loop = builder.add_for(
        i_loop.root(), j, symbolic::Lt(j, symbolic::integer(4)), symbolic::integer(0), symbolic::add(j, symbolic::one())
    );
    auto& k_loop =
        builder.add_for(j_loop.root(), k, symbolic::Lt(k, K), symbolic::integer(0), symbolic::add(k, symbolic::one()));

    // tmp = A[i*8+k] + A[j*8+k], both edges from the SAME access node.
    auto& block = builder.add_block(k_loop.root());
    auto& a_node = builder.add_access(block, "A");
    auto& c_in = builder.add_access(block, "C");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, a_node, t, "_in1", {symbolic::add(symbolic::mul(i, K), k)}, ptr);
    builder.add_computational_memlet(block, a_node, t, "_in2", {symbolic::add(symbolic::mul(j, K), k)}, ptr);
    builder.add_computational_memlet(block, c_in, t, "_in1", {}, elem);
    builder.add_computational_memlet(block, t, "_out", c_out, {}, elem);

    analysis::AnalysisManager am(builder.subject());
    EXPECT_EQ(tiles::tile_groups(k_loop, "A", am)->size(), 2u);
    EXPECT_EQ(tiles::localizable_tile(k_loop, "A", am), nullptr);
}

/**
 * Tile_UngroupedMemlet_NotLocalizable: a container mixing an analyzable access
 * A[i] with an unanalyzable (gather) access A[p]. MLA drops the container's tile
 * entirely (no groups), so tile rejects — a container is only localizable
 * when ALL of its accesses are analyzable.
 */
TEST(LocalStorageTest, Tile_UngroupedMemlet_NotLocalizable) {
    builder::StructuredSDFGBuilder builder("ls_ungrouped", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer fptr(elem);
    types::Pointer iptr(sym);
    builder.add_container("i", sym);
    builder.add_container("p", sym);
    builder.add_container("idx", iptr, true);
    builder.add_container("A", fptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto p = symbolic::symbol("p");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );

    // block1: C += A[i] (analyzable, one group)
    auto& b1 = builder.add_block(loop.root());
    auto& a_aff = builder.add_access(b1, "A");
    auto& c_in1 = builder.add_access(b1, "C");
    auto& c_out1 = builder.add_access(b1, "C");
    auto& t1 = builder.add_tasklet(b1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(b1, c_in1, t1, "_in1", {}, elem);
    builder.add_computational_memlet(b1, a_aff, t1, "_in2", {i}, fptr);
    builder.add_computational_memlet(b1, t1, "_out", c_out1, {}, elem);

    // block2: p = idx[i]
    auto& b2 = builder.add_block(loop.root());
    auto& idx_in = builder.add_access(b2, "idx");
    auto& p_out = builder.add_access(b2, "p");
    auto& t2 = builder.add_tasklet(b2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(b2, idx_in, t2, "_in", {i}, iptr);
    builder.add_computational_memlet(b2, t2, "_out", p_out, {}, sym);

    // block3: C += A[p] (gather, ungrouped)
    auto& b3 = builder.add_block(loop.root());
    auto& a_gather = builder.add_access(b3, "A");
    auto& c_in3 = builder.add_access(b3, "C");
    auto& c_out3 = builder.add_access(b3, "C");
    auto& t3 = builder.add_tasklet(b3, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(b3, c_in3, t3, "_in1", {}, elem);
    builder.add_computational_memlet(b3, a_gather, t3, "_in2", {p}, fptr);
    builder.add_computational_memlet(b3, t3, "_out", c_out3, {}, elem);

    analysis::AnalysisManager am(builder.subject());
    // MLA drops the whole container tile when any of its accesses is unanalyzable.
    EXPECT_EQ(tiles::tile_groups(loop, "A", am), nullptr);
    EXPECT_EQ(tiles::localizable_tile(loop, "A", am), nullptr);
}

// =====================================================================
// Size guard: buffer element count (product of extents)
// =====================================================================

/**
 * Tile_ElementCount_Dense: a contiguous 8-wide row packs to exactly 8 slots.
 */
TEST(LocalStorageTest, Tile_ElementCount_Dense) {
    builder::StructuredSDFGBuilder builder("ls_count_dense", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    types::Pointer opaque;
    builder.add_container("j", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", opaque, true);

    auto j = symbolic::symbol("j");
    auto& loop = builder.add_for(
        builder.subject().root(),
        j,
        symbolic::Lt(j, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(j, symbolic::one())
    );
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, a_in, t, "_in", {j}, ptr);
    builder.add_computational_memlet(
        block, t, "_out", c_out, {symbolic::add(symbolic::mul(symbolic::integer(2), symbolic::integer(8)), j)}, ptr
    );

    analysis::AnalysisManager am(builder.subject());
    auto* group = tiles::localizable_tile(loop, "C", am);
    ASSERT_NE(group, nullptr);
    EXPECT_TRUE(symbolic::eq(tiles::tile_element_count(group), symbolic::integer(8)));
}

/**
 * Tile_ElementCount_Degenerate: the far-apart constant accesses A[0], A[100]
 * allocate 101 slots — the size guard can see the blowup that is_constant_bounded
 * cannot.
 */
TEST(LocalStorageTest, Tile_ElementCount_Degenerate) {
    builder::StructuredSDFGBuilder builder("ls_count_degenerate", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    auto& block = builder.add_block(loop.root());
    auto& a_lo = builder.add_access(block, "A");
    auto& a_hi = builder.add_access(block, "A");
    auto& c_in = builder.add_access(block, "C");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, a_lo, t, "_in1", {symbolic::integer(0)}, ptr);
    builder.add_computational_memlet(block, a_hi, t, "_in2", {symbolic::integer(100)}, ptr);
    builder.add_computational_memlet(block, c_in, t, "_in1", {}, elem);
    builder.add_computational_memlet(block, t, "_out", c_out, {}, elem);

    analysis::AnalysisManager am(builder.subject());
    auto* group = tiles::localizable_tile(loop, "A", am);
    ASSERT_NE(group, nullptr);
    EXPECT_TRUE(tiles::is_constant_bounded(group)); // passes the constant check
    EXPECT_TRUE(symbolic::eq(tiles::tile_element_count(group), symbolic::integer(101))); // but 101 slots
}

// =====================================================================
// can_be_applied: legality, safety, capacity, and schedule derivation
// =====================================================================

/**
 * CanApply_InReadOnly_Accepts: a read-only pointer with a single constant tile is
 * accepted, and tile_info is populated.
 */
TEST(LocalStorageTest, CanApply_InReadOnly_Accepts) {
    builder::StructuredSDFGBuilder builder("ls_can_in_ok", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_in = builder.add_access(block, "C");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, t, "_in1", {}, elem);
    builder.add_computational_memlet(block, a_in, t, "_in2", {i}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {}, elem);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, a_in);
    EXPECT_TRUE(xform.can_be_applied(builder, am));
    ASSERT_EQ(xform.tile_info().dimensions.size(), 1u);
    EXPECT_TRUE(symbolic::eq(xform.tile_info().dimensions[0], symbolic::integer(8)));
}

/**
 * CanApply_WriteOnly_Accepts: a written container is a valid localization target
 * (write-only → copy-out only); direction is derived, not gated.
 */
TEST(LocalStorageTest, CanApply_WriteOnly_Accepts) {
    builder::StructuredSDFGBuilder builder("ls_can_write_only", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    // A[i] = C (A written)
    auto& block = builder.add_block(loop.root());
    auto& c_in = builder.add_access(block, "C");
    auto& a_out = builder.add_access(block, "A");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, c_in, t, "_in", {}, elem);
    builder.add_computational_memlet(block, t, "_out", a_out, {i}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, a_out);
    EXPECT_TRUE(xform.can_be_applied(builder, am));
}

/**
 * CanApply_OutWritten_Accepts: a written container is accepted.
 */
TEST(LocalStorageTest, CanApply_OutWritten_Accepts) {
    builder::StructuredSDFGBuilder builder("ls_can_out_ok", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", ptr, true);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    // C[i] = A[i] (C written)
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, a_in, t, "_in", {i}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {i}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, c_out);
    EXPECT_TRUE(xform.can_be_applied(builder, am));
}

/**
 * CanApply_NonPointer_Rejects: a non-pointer (scalar) container is rejected.
 */
TEST(LocalStorageTest, CanApply_NonPointer_Rejects) {
    builder::StructuredSDFGBuilder builder("ls_can_nonptr", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem); // scalar

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_in = builder.add_access(block, "C");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, t, "_in1", {}, elem);
    builder.add_computational_memlet(block, a_in, t, "_in2", {i}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {}, elem);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, c_out); // C is a scalar, not a pointer
    EXPECT_FALSE(xform.can_be_applied(builder, am));
}

/**
 * CanApply_SymbolicBound_Rejects: a read-only tile whose extent is symbolic (N)
 * is not constant-bounded → rejected.
 */
TEST(LocalStorageTest, CanApply_SymbolicBound_Rejects) {
    builder::StructuredSDFGBuilder builder("ls_can_symbolic", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("N", sym, true);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto N = symbolic::symbol("N");
    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(), i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::one())
    );
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_in = builder.add_access(block, "C");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, t, "_in1", {}, elem);
    builder.add_computational_memlet(block, a_in, t, "_in2", {i}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {}, elem);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, a_in);
    EXPECT_FALSE(xform.can_be_applied(builder, am));
}

/**
 * CanApply_MultiGroup_Rejects: a container with two symbolic-base groups is not a
 * single localizable tile → rejected.
 */
TEST(LocalStorageTest, CanApply_MultiGroup_Rejects) {
    builder::StructuredSDFGBuilder builder("ls_can_multi", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("j", sym);
    builder.add_container("k", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");
    auto K = symbolic::integer(8);

    auto& root = builder.subject().root();
    auto& i_loop = builder.add_for(
        root, i, symbolic::Lt(i, symbolic::integer(4)), symbolic::integer(0), symbolic::add(i, symbolic::one())
    );
    auto& j_loop = builder.add_for(
        i_loop.root(), j, symbolic::Lt(j, symbolic::integer(4)), symbolic::integer(0), symbolic::add(j, symbolic::one())
    );
    auto& k_loop =
        builder.add_for(j_loop.root(), k, symbolic::Lt(k, K), symbolic::integer(0), symbolic::add(k, symbolic::one()));

    auto& b1 = builder.add_block(k_loop.root());
    auto& a_ik = builder.add_access(b1, "A");
    auto& c_in1 = builder.add_access(b1, "C");
    auto& c_out1 = builder.add_access(b1, "C");
    auto& t1 = builder.add_tasklet(b1, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(b1, c_in1, t1, "_in1", {}, elem);
    builder.add_computational_memlet(b1, a_ik, t1, "_in2", {symbolic::add(symbolic::mul(i, K), k)}, ptr);
    builder.add_computational_memlet(b1, t1, "_out", c_out1, {}, elem);

    auto& b2 = builder.add_block(k_loop.root());
    auto& a_jk = builder.add_access(b2, "A");
    auto& c_in2 = builder.add_access(b2, "C");
    auto& c_out2 = builder.add_access(b2, "C");
    auto& t2 = builder.add_tasklet(b2, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(b2, c_in2, t2, "_in1", {}, elem);
    builder.add_computational_memlet(b2, a_jk, t2, "_in2", {symbolic::add(symbolic::mul(j, K), k)}, ptr);
    builder.add_computational_memlet(b2, t2, "_out", c_out2, {}, elem);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(k_loop, a_ik);
    EXPECT_FALSE(xform.can_be_applied(builder, am));
}

/**
 * CanApply_BudgetExceeded_Rejects: a constant but oversized tile (> 65536 slots)
 * is rejected by the capacity guard — distinct from the constant-bounded check,
 * which this tile passes.
 */
TEST(LocalStorageTest, CanApply_BudgetExceeded_Rejects) {
    builder::StructuredSDFGBuilder builder("ls_can_budget", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    // C = A[0] + A[70000] → constant tile of 70001 slots, over the 65536 budget
    auto& block = builder.add_block(loop.root());
    auto& a_lo = builder.add_access(block, "A");
    auto& a_hi = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, a_lo, t, "_in1", {symbolic::integer(0)}, ptr);
    builder.add_computational_memlet(block, a_hi, t, "_in2", {symbolic::integer(70000)}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {}, elem);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, a_lo);

    // The tile is a compile-time constant, but its slot count exceeds the budget.
    auto* group = tiles::localizable_tile(loop, "A", am);
    ASSERT_NE(group, nullptr);
    EXPECT_TRUE(tiles::is_constant_bounded(group));
    EXPECT_TRUE(symbolic::eq(tiles::tile_element_count(group), symbolic::integer(70001)));
    EXPECT_FALSE(xform.can_be_applied(builder, am));
}

// =====================================================================
// Aliasing and side-effect safety (dataflow-based, no Users)
// =====================================================================

/**
 * CanApply_Aliased_Rejects: a reference memlet aliases the container into another
 * name. The alias can access the same memory outside our tracked memlets, so the
 * dataflow scan flags `aliased` and localization is rejected.
 */
TEST(LocalStorageTest, CanApply_Aliased_Rejects) {
    builder::StructuredSDFGBuilder builder("ls_alias", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("B", ptr, true); // alias target
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    // C += A[i]
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_in = builder.add_access(block, "C");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, t, "_in1", {}, elem);
    builder.add_computational_memlet(block, a_in, t, "_in2", {i}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {}, elem);

    // B = &A[0] — reference memlet aliasing A
    auto& ref_block = builder.add_block(loop.root());
    auto& a_ref = builder.add_access(ref_block, "A");
    auto& b_ref = builder.add_access(ref_block, "B");
    builder.add_reference_memlet(ref_block, a_ref, b_ref, {symbolic::integer(0)}, ptr);

    EXPECT_TRUE(memory::body_uses(builder.subject(), loop, "A").aliased());

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, a_in);
    EXPECT_FALSE(xform.can_be_applied(builder, am));
}

/**
 * CanApply_SideEffect_Rejects: a side-effecting library node in the loop may
 * touch memory outside the tracked memlets, so localization is rejected.
 */
TEST(LocalStorageTest, CanApply_SideEffect_Rejects) {
    builder::StructuredSDFGBuilder builder("ls_side_effect", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_in = builder.add_access(block, "C");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, t, "_in1", {}, elem);
    builder.add_computational_memlet(block, a_in, t, "_in2", {i}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {}, elem);

    // A genuine side-effecting library node (memset) in the loop body — unlike a
    // bare __syncthreads barrier, which accesses no data and does not block staging.
    auto& se_block = builder.add_block(loop.root());
    builder.add_library_node<stdlib::MemsetNode>(se_block, DebugInfo(), symbolic::integer(0), symbolic::integer(4));

    EXPECT_TRUE(LocalStorage::has_side_effect(loop));

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, a_in);
    EXPECT_FALSE(xform.can_be_applied(builder, am));
}

// A __syncthreads barrier (no data connectors) is not a staging-blocking side
// effect — needed so LocalStorage can stage a row across barrier-separated passes.
TEST(LocalStorageTest, HasSideEffect_BarrierIgnored) {
    builder::StructuredSDFGBuilder builder("ls_barrier_ok", FunctionType_CPU);
    types::Scalar sym(types::PrimitiveType::UInt64);
    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    auto& blk = builder.add_block(loop.root());
    builder.add_library_node<data_flow::BarrierLocalNode>(blk, DebugInfo());

    EXPECT_FALSE(LocalStorage::has_side_effect(loop));
}

/**
 * CanApply_LibraryNodeCaptures_Rejects: a library node consumes the container
 * pointer but has NO global side effect (side_effect()==false). The coarse
 * side_effect() flag misses it, but its pointer_access_type is unknown (null),
 * so the pointer analysis flags it as aliased — exactly the GEMM/swap gap.
 */
TEST(LocalStorageTest, CanApply_LibraryNodeCaptures_Rejects) {
    builder::StructuredSDFGBuilder builder("ls_libnode_capture", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    // Normal read C += A[i]
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_in = builder.add_access(block, "C");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, t, "_in1", {}, elem);
    builder.add_computational_memlet(block, a_in, t, "_in2", {i}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {}, elem);

    // A library node that consumes A with unknown pointer semantics.
    auto& lib_block = builder.add_block(loop.root());
    auto& a_lib = builder.add_access(lib_block, "A");
    auto& lib = builder.add_library_node<data_flow::MetadataNode>(
        lib_block,
        DebugInfo(),
        std::vector<std::string>{},
        std::vector<std::string>{"_in"},
        std::unordered_map<std::string, std::string>{}
    );
    builder.add_computational_memlet(lib_block, a_lib, lib, "_in", {}, ptr);

    // The library node has no global side effect...
    EXPECT_FALSE(LocalStorage::has_side_effect(loop));
    // ...yet the pointer analysis flags the capture.
    EXPECT_TRUE(memory::body_uses(builder.subject(), loop, "A").aliased());

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, a_in);
    EXPECT_FALSE(xform.can_be_applied(builder, am));
}

// =====================================================================
// Shared apply() (CPU path)
// =====================================================================

namespace {
/// True if any data node named @p name appears in @p block's dataflow.
bool block_uses(structured_control_flow::Block& block, const std::string& name) {
    for (auto* node : block.dataflow().data_nodes()) {
        if (node->data() == name) {
            return true;
        }
    }
    return false;
}

/// True if @p node is a Block holding a TileCopyNode (the whole-copy staging node).
bool is_tile_copy_block(structured_control_flow::ControlFlowNode& node) {
    auto* blk = dynamic_cast<structured_control_flow::Block*>(&node);
    if (blk == nullptr) {
        return false;
    }
    for (auto& n : blk->dataflow().nodes()) {
        if (dynamic_cast<tiles::TileCopyNode*>(&n)) {
            return true;
        }
    }
    return false;
}

// The copy block may be wrapped in a boundary-guard IfElse (element predication
// of the global access). Unwrap it to reach the underlying copy Block.
structured_control_flow::Block* copy_block_of(structured_control_flow::ControlFlowNode& node) {
    if (auto* blk = dynamic_cast<structured_control_flow::Block*>(&node)) {
        return blk;
    }
    if (auto* ife = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
        return dynamic_cast<structured_control_flow::Block*>(&ife->at(0).first.at(0));
    }
    return nullptr;
}
} // namespace

/**
 * Apply_In_Array: read-only cache. Emits a copy-in loop before the loop and
 * redirects the loop's reads to the buffer; no writeback.
 */
TEST(LocalStorageTest, Apply_In_Array) {
    builder::StructuredSDFGBuilder builder("ls_apply_in", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", elem);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_in = builder.add_access(block, "C");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, t, "_in1", {}, elem);
    builder.add_computational_memlet(block, a_in, t, "_in2", {i}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {}, elem);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, a_in);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));
    EXPECT_TRUE(builder.subject().value_type(buf) == types::Array(elem, symbolic::integer(8)));

    // Structure: [copy_in_block (TileCopyNode), main_loop].
    auto& root = builder.subject().root();
    ASSERT_EQ(root.size(), 2u);
    EXPECT_TRUE(is_tile_copy_block(root.at(0)));
    auto* main_loop = dyn_cast<structured_control_flow::For*>(&root.at(1));
    ASSERT_NE(main_loop, nullptr);

    // Main loop reads the buffer, not A.
    auto* main_block = dyn_cast<structured_control_flow::Block*>(&main_loop->root().at(0));
    ASSERT_NE(main_block, nullptr);
    EXPECT_TRUE(block_uses(*main_block, buf));
    EXPECT_FALSE(block_uses(*main_block, "A"));
}

namespace {
/// for i < 8: C = C + A[i] (read as float); D = A[i] (read as @p view). A is declared `void*`.
struct MixedViewLoop {
    builder::StructuredSDFGBuilder builder{"ls_mixed_view", FunctionType_CPU};
    structured_control_flow::For* loop = nullptr;
    data_flow::AccessNode* a_float = nullptr;
    data_flow::Memlet* float_read = nullptr;
    data_flow::Memlet* view_read = nullptr;

    explicit MixedViewLoop(types::PrimitiveType view) {
        types::Scalar elem(types::PrimitiveType::Float);
        types::Scalar view_elem(view);
        types::Pointer as_float(elem);
        types::Pointer as_view(view_elem);
        builder.add_container("i", types::Scalar(types::PrimitiveType::Int64));
        builder.add_container("A", types::Pointer(), true);
        builder.add_container("C", elem);
        builder.add_container("D", view_elem);

        auto i = symbolic::symbol("i");
        loop = &builder.add_for(
            builder.subject().root(),
            i,
            symbolic::Lt(i, symbolic::integer(8)),
            symbolic::integer(0),
            symbolic::add(i, symbolic::one())
        );
        auto& block = builder.add_block(loop->root());
        a_float = &builder.add_access(block, "A");
        auto& c_in = builder.add_access(block, "C");
        auto& c_out = builder.add_access(block, "C");
        auto& add = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, c_in, add, "_in1", {}, elem);
        float_read = &builder.add_computational_memlet(block, *a_float, add, "_in2", {i}, as_float);
        builder.add_computational_memlet(block, add, "_out", c_out, {}, elem);

        auto& view_block = builder.add_block(loop->root());
        auto& a_view = builder.add_access(view_block, "A");
        auto& d_out = builder.add_access(view_block, "D");
        auto& copy = builder.add_tasklet(view_block, data_flow::TaskletCode::assign, "_out", {"_in"});
        view_read = &builder.add_computational_memlet(view_block, a_view, copy, "_in", {i}, as_view);
        builder.add_computational_memlet(view_block, copy, "_out", d_out, {}, view_elem);
    }
};
} // namespace

/**
 * Apply_SameWidthViews_KeepTheirScalar: A is read as float and as int32 (same width). The buffer holds the float
 * element; the int32 read is redirected to the buffer but still reads an int32.
 */
TEST(LocalStorageTest, Apply_SameWidthViews_KeepTheirScalar) {
    MixedViewLoop f(types::PrimitiveType::Int32);
    analysis::AnalysisManager am(f.builder.subject());
    LocalStorage xform(*f.loop, *f.a_float);
    ASSERT_TRUE(xform.can_be_applied(f.builder, am));
    xform.apply(f.builder, am);

    auto buf = xform.local_container();
    EXPECT_EQ(f.builder.subject().value_type(buf).primitive_type(), types::PrimitiveType::Float);
    EXPECT_EQ(f.float_read->base_type().primitive_type(), types::PrimitiveType::Float);
    EXPECT_EQ(f.view_read->base_type().primitive_type(), types::PrimitiveType::Int32);
    EXPECT_NO_THROW(f.builder.subject().validate());
}

/**
 * CanApply_DifferentWidthViews_Rejects: A is read as float and as int8; no single buffer element fits both.
 */
TEST(LocalStorageTest, CanApply_DifferentWidthViews_Rejects) {
    MixedViewLoop f(types::PrimitiveType::Int8);
    analysis::AnalysisManager am(f.builder.subject());
    LocalStorage xform(*f.loop, *f.a_float);
    EXPECT_FALSE(xform.can_be_applied(f.builder, am));
}

/**
 * Apply_Out_WriteOnly: write-only accumulator. No copy-in (container is not
 * read), just a writeback loop after.
 */
TEST(LocalStorageTest, Apply_Out_WriteOnly) {
    builder::StructuredSDFGBuilder builder("ls_apply_out_wo", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", ptr, true);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    // C[i] = A[i]
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, a_in, t, "_in", {i}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {i}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, c_out);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));

    // Structure: [main_loop, writeback_block (TileCopyNode)] — no copy-in.
    auto& root = builder.subject().root();
    ASSERT_EQ(root.size(), 2u);
    auto* main_loop = dyn_cast<structured_control_flow::For*>(&root.at(0));
    ASSERT_NE(main_loop, nullptr);
    ASSERT_TRUE(is_tile_copy_block(root.at(1)));

    // Writeback reads the buffer and writes C.
    auto* wb_block = dyn_cast<structured_control_flow::Block*>(&root.at(1));
    ASSERT_NE(wb_block, nullptr);
    EXPECT_TRUE(block_uses(*wb_block, buf));
    EXPECT_TRUE(block_uses(*wb_block, "C"));
}

/**
 * Apply_Out_ReadWrite: read-write accumulator. Copy-in before, writeback after.
 */
TEST(LocalStorageTest, Apply_Out_ReadWrite) {
    builder::StructuredSDFGBuilder builder("ls_apply_out_rw", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", ptr, true);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    // C[i] = C[i] + A[i]
    auto& block = builder.add_block(loop.root());
    auto& c_in = builder.add_access(block, "C");
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, t, "_in1", {i}, ptr);
    builder.add_computational_memlet(block, a_in, t, "_in2", {i}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {i}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, c_out);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    xform.apply(builder, am);

    auto buf = xform.local_container();

    // Structure: [copy_in_block, main_loop, writeback_block] (both copies are nodes).
    auto& root = builder.subject().root();
    ASSERT_EQ(root.size(), 3u);
    EXPECT_TRUE(is_tile_copy_block(root.at(0)));
    EXPECT_NE(dyn_cast<structured_control_flow::For*>(&root.at(1)), nullptr);
    EXPECT_TRUE(is_tile_copy_block(root.at(2)));

    auto* main_loop = dyn_cast<structured_control_flow::For*>(&root.at(1));
    ASSERT_NE(main_loop, nullptr);
    auto* main_block = dyn_cast<structured_control_flow::Block*>(&main_loop->root().at(0));
    ASSERT_NE(main_block, nullptr);
    EXPECT_TRUE(block_uses(*main_block, buf));
    EXPECT_FALSE(block_uses(*main_block, "C"));
}

/**
 * Apply_Scalar_Accumulator: a scalar (extent-1) tile promotes to a 1-element
 * buffer with no copy loops — a plain copy block before and writeback after.
 */
TEST(LocalStorageTest, Apply_Scalar_Accumulator) {
    builder::StructuredSDFGBuilder builder("ls_apply_scalar", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::UInt64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("A", ptr, true);
    builder.add_container("C", ptr, true);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    // C[0] = C[0] + A[i]
    auto& block = builder.add_block(loop.root());
    auto& c_in = builder.add_access(block, "C");
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, t, "_in1", {symbolic::integer(0)}, ptr);
    builder.add_computational_memlet(block, a_in, t, "_in2", {i}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {symbolic::integer(0)}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, c_out);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));
    EXPECT_TRUE(builder.subject().value_type(buf) == types::Array(elem, symbolic::integer(1)));

    // Scalar tile → copy-in and writeback are plain Blocks (no Map loops).
    auto& root = builder.subject().root();
    ASSERT_EQ(root.size(), 3u);
    EXPECT_NE(dyn_cast<structured_control_flow::Block*>(&root.at(0)), nullptr);
    EXPECT_NE(dyn_cast<structured_control_flow::For*>(&root.at(1)), nullptr);
    EXPECT_NE(dyn_cast<structured_control_flow::Block*>(&root.at(2)), nullptr);
}

// A read-only row consumed by Reduce nodes (softmax-style: reduce-max via a
// cmath fmax, reduce-sum, normalize) stages at the enclosing grid loop. The cmath
// input must be no_capture, else the pointer analysis falsely flags X as aliased.
TEST(LocalStorageTest, Gate_ReduceConsumerStaging_Accepts) {
    builder::StructuredSDFGBuilder builder("ls_probe_reduce_consumer", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(types::StorageType::NV_Generic(), 0, "", elem);
    auto row = symbolic::symbol("row");
    auto jr = symbolic::symbol("jr");
    auto jn = symbolic::symbol("jn");
    auto R = symbolic::symbol("R");
    auto Nc = symbolic::integer(32);
    builder.add_container("R", loop_var, true);
    builder.add_container("X", ptr, true);
    builder.add_container("Y", ptr, true);
    builder.add_container("m", ptr, true);
    builder.add_container("row", loop_var);
    builder.add_container("jr", loop_var);
    builder.add_container("jn", loop_var);

    auto grid = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_GRID, symbolic::integer(1));
    auto block = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_BLOCK, symbolic::integer(32));

    auto& map_row =
        builder
            .add_map(seq, row, symbolic::Lt(row, R), symbolic::integer(0), symbolic::add(row, symbolic::integer(1)), grid);
    // reduce-max over the row into m[row], reading X[row*32 + jr]
    auto& reduce = builder.add_reduce(
        map_row.root(),
        jr,
        symbolic::Lt(jr, Nc),
        symbolic::integer(0),
        symbolic::add(jr, symbolic::integer(1)),
        {structured_control_flow::ReductionInfo{structured_control_flow::ReductionOperation::Max, "m"}},
        block
    );
    auto& rblk = builder.add_block(reduce.root());
    auto& m_in = builder.add_access(rblk, "m");
    auto& x_r = builder.add_access(rblk, "X");
    auto& m_out = builder.add_access(rblk, "m");
    auto& rt = builder.add_library_node<
        math::cmath::CMathNode>(rblk, DebugInfo(), math::cmath::CMathFunction::fmax, types::PrimitiveType::Float);
    builder.add_computational_memlet(rblk, m_in, rt, "_in1", {row}, ptr);
    builder.add_computational_memlet(rblk, x_r, rt, "_in2", {symbolic::add(symbolic::mul(row, Nc), jr)}, ptr);
    builder.add_computational_memlet(rblk, rt, "_out", m_out, {row}, ptr);
    // second reduce: sum over the row into s[row], reading X[row*32 + js]
    auto js = symbolic::symbol("js");
    builder.add_container("js", loop_var);
    builder.add_container("s", ptr);
    auto& reduce2 = builder.add_reduce(
        map_row.root(),
        js,
        symbolic::Lt(js, Nc),
        symbolic::integer(0),
        symbolic::add(js, symbolic::integer(1)),
        {structured_control_flow::ReductionInfo{structured_control_flow::ReductionOperation::Add, "s"}},
        block
    );
    auto& r2blk = builder.add_block(reduce2.root());
    auto& s_in = builder.add_access(r2blk, "s");
    auto& x_s = builder.add_access(r2blk, "X");
    auto& s_out = builder.add_access(r2blk, "s");
    auto& st = builder.add_tasklet(r2blk, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(r2blk, s_in, st, "_in1", {row}, ptr);
    builder.add_computational_memlet(r2blk, x_s, st, "_in2", {symbolic::add(symbolic::mul(row, Nc), js)}, ptr);
    builder.add_computational_memlet(r2blk, st, "_out", s_out, {row}, ptr);
    // normalize map reading X[row*32 + jn]
    auto& map_n = builder.add_map(
        map_row.root(), jn, symbolic::Lt(jn, Nc), symbolic::integer(0), symbolic::add(jn, symbolic::integer(1)), block
    );
    auto& nblk = builder.add_block(map_n.root());
    auto& x_n = builder.add_access(nblk, "X");
    auto& y_n = builder.add_access(nblk, "Y");
    builder.add_container("tmp", ptr);
    auto& tmp_o = builder.add_access(nblk, "tmp");
    auto& sub = builder.add_tasklet(nblk, data_flow::TaskletCode::fp_sub, "_out", {"_in1", "_in2"});
    auto& m_n = builder.add_access(nblk, "m");
    builder.add_computational_memlet(nblk, x_n, sub, "_in1", {symbolic::add(symbolic::mul(row, Nc), jn)}, ptr);
    builder.add_computational_memlet(nblk, m_n, sub, "_in2", {row}, ptr);
    builder.add_computational_memlet(nblk, sub, "_out", tmp_o, {symbolic::integer(0)}, ptr);
    auto& tmp_i = builder.add_access(nblk, "tmp");
    auto& s_n = builder.add_access(nblk, "s");
    auto& divt = builder.add_tasklet(nblk, data_flow::TaskletCode::fp_div, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(nblk, tmp_i, divt, "_in1", {symbolic::integer(0)}, ptr);
    builder.add_computational_memlet(nblk, s_n, divt, "_in2", {row}, ptr);
    builder.add_computational_memlet(nblk, divt, "_out", y_n, {symbolic::add(symbolic::mul(row, Nc), jn)}, ptr);

    analysis::AnalysisManager am(builder.subject());
    auto plan = tiles::LocalityPlan::analyze(map_row, tiles::TileAxis::enclosing(map_row, {}), am);
    EXPECT_TRUE(plan.enclosing_cooperative());
    EXPECT_FALSE(tiles::is_reduction_accumulator(map_row, "X", am));
    // A cmath (fmax) reading X must not flag X as pointer-captured (no_capture).
    LocalStorage xform(map_row, x_r);
    EXPECT_TRUE(xform.can_be_applied(builder, am));

    // Every consumer, including the fmax CMath operand, reads the staged buffer.
    xform.apply(builder, am);
    auto buf = xform.local_container();
    EXPECT_TRUE(block_uses(rblk, buf));
    EXPECT_FALSE(block_uses(rblk, "X"));
    EXPECT_TRUE(block_uses(r2blk, buf));
    EXPECT_TRUE(block_uses(nblk, buf));
}


// Accumulator privatization: a sequential Reduce over j accumulates y[iO*CY+iI]
// (per-iO block). Localizing y at the Reduce loads the block once, accumulates in
// a Private buffer, writes back once, and retargets the Reduce's descriptor to it
// (gemv --target sequential: LocalStorage(j, y) then vectorize the inner loop).
TEST(LocalStorageTest, Apply_ReductionAccumulator_Sequential) {
    builder::StructuredSDFGBuilder builder("ls_reduce_priv", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(types::StorageType::NV_Generic(), 0, "", elem);
    auto iO = symbolic::symbol("iO");
    auto j = symbolic::symbol("j");
    auto iI = symbolic::symbol("iI");
    auto N = symbolic::symbol("N");
    auto K = symbolic::symbol("K");
    auto CY = symbolic::integer(2);
    builder.add_container("N", loop_var, true);
    builder.add_container("K", loop_var, true);
    builder.add_container("x", ptr, true);
    builder.add_container("y", ptr, true);
    builder.add_container("iO", loop_var);
    builder.add_container("j", loop_var);
    builder.add_container("iI", loop_var);

    auto& for_iO =
        builder.add_for(seq, iO, symbolic::Lt(iO, N), symbolic::integer(0), symbolic::add(iO, symbolic::integer(1)));
    auto& reduce_j = builder.add_reduce(
        for_iO.root(),
        j,
        symbolic::Lt(j, K),
        symbolic::integer(0),
        symbolic::add(j, symbolic::integer(1)),
        {structured_control_flow::ReductionInfo{structured_control_flow::ReductionOperation::Add, "y"}},
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& for_iI = builder.add_for(
        reduce_j.root(), iI, symbolic::Lt(iI, CY), symbolic::integer(0), symbolic::add(iI, symbolic::integer(1))
    );
    // y[iO*CY + iI] += x[j]
    auto idx = symbolic::add(symbolic::mul(iO, CY), iI);
    auto& blk = builder.add_block(for_iI.root());
    auto& y_in = builder.add_access(blk, "y");
    auto& x_in = builder.add_access(blk, "x");
    auto& y_out = builder.add_access(blk, "y");
    auto& t = builder.add_tasklet(blk, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(blk, y_in, t, "_in1", {idx}, ptr);
    builder.add_computational_memlet(blk, x_in, t, "_in2", {j}, ptr);
    builder.add_computational_memlet(blk, t, "_out", y_out, {idx}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(reduce_j, y_out); // localize the accumulator at the reduce loop
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    EXPECT_TRUE(xform.storage_type().is_cpu_stack()); // per-thread / sequential private buffer
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));

    // The Reduce descriptor now points at the local buffer, matching the rewritten
    // dataflow (denormalized container kept consistent).
    ASSERT_EQ(reduce_j.reductions().size(), 1u);
    EXPECT_EQ(reduce_j.reductions().front().container, buf);

    // The accumulation body reads/writes the buffer, not y; y appears only in the
    // copy-in / writeback maps that now bracket the reduce.
    auto* body = dyn_cast<structured_control_flow::Block*>(&for_iI.root().at(0));
    ASSERT_NE(body, nullptr);
    EXPECT_TRUE(block_uses(*body, buf));
    EXPECT_FALSE(block_uses(*body, "y"));
}

// Accumulator staging under a *sequential ancestor* Reduce (classical BLIS pc):
// an outer reduce over ko accumulates acc[ki]; localizing acc at the inner ki loop
// stages the tile in a Private buffer with a read-modify-write copy-in/out that
// brackets the inner loop *inside* the ancestor reduce, so the accumulation is
// carried through global acc each ko iteration. The ancestor reduce is NOT
// retargeted (LocalStorage does not own it — its writeback is the plain RMW).
TEST(LocalStorageTest, Apply_SequentialAncestorReduce_RMW) {
    builder::StructuredSDFGBuilder builder("ls_reduce_ancestor_rmw", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(types::StorageType::NV_Generic(), 0, "", elem);
    auto ko = symbolic::symbol("ko");
    auto ki = symbolic::symbol("ki");
    auto K = symbolic::symbol("K");
    auto CY = symbolic::integer(4);
    builder.add_container("K", loop_var, true);
    builder.add_container("x", ptr, true);
    builder.add_container("acc", ptr, true);
    builder.add_container("ko", loop_var);
    builder.add_container("ki", loop_var);

    // Outer sequential reduce over ko, inner ki loop reducing acc[ki] += x[ko*CY+ki].
    auto& reduce_ko = builder.add_reduce(
        seq,
        ko,
        symbolic::Lt(ko, K),
        symbolic::integer(0),
        symbolic::add(ko, symbolic::integer(1)),
        {structured_control_flow::ReductionInfo{structured_control_flow::ReductionOperation::Add, "acc"}},
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& for_ki = builder.add_for(
        reduce_ko.root(), ki, symbolic::Lt(ki, CY), symbolic::integer(0), symbolic::add(ki, symbolic::integer(1))
    );
    auto& blk = builder.add_block(for_ki.root());
    auto& acc_in = builder.add_access(blk, "acc");
    auto& x_in = builder.add_access(blk, "x");
    auto& acc_out = builder.add_access(blk, "acc");
    auto& t = builder.add_tasklet(blk, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(blk, acc_in, t, "_in1", {ki}, ptr);
    builder.add_computational_memlet(blk, x_in, t, "_in2", {symbolic::add(symbolic::mul(ko, CY), ki)}, ptr);
    builder.add_computational_memlet(blk, t, "_out", acc_out, {ki}, ptr);

    analysis::AnalysisManager am(builder.subject());
    // Ancestor reduce owns acc, so it is detected as a reduction accumulator...
    EXPECT_TRUE(tiles::is_reduction_accumulator(for_ki, "acc", am));
    // ...but a sequential ancestor is now localizable at the inner loop.
    LocalStorage xform(for_ki, acc_out);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    EXPECT_TRUE(xform.storage_type().is_cpu_stack());
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));

    // RMW: the inner loop is bracketed by a copy-in and a copy-out inside the
    // ancestor reduce body (so the accumulation carries through acc per ko iter).
    ASSERT_EQ(reduce_ko.root().size(), 3u);
    EXPECT_EQ(&reduce_ko.root().at(1), &for_ki);

    // The ancestor Reduce is NOT retargeted: it still reduces the global acc.
    ASSERT_EQ(reduce_ko.reductions().size(), 1u);
    EXPECT_EQ(reduce_ko.reductions().front().container, "acc");

    // The body reads/writes the buffer, not acc.
    auto* body = dyn_cast<structured_control_flow::Block*>(&for_ki.root().at(0));
    ASSERT_NE(body, nullptr);
    EXPECT_TRUE(block_uses(*body, buf));
    EXPECT_FALSE(block_uses(*body, "acc"));
}

// A cooperatively-combined (GPU-offloaded) reduction accumulator is left to the
// reduce dispatcher — can_be_applied must refuse to localize it.
TEST(LocalStorageTest, GridReductionDemotionPreservesOtherAccumulators) {
    for (bool multiple : {false, true}) {
        builder::StructuredSDFGBuilder builder("ls_grid_demotion", FunctionType_CPU);
        types::Scalar integer_type(types::PrimitiveType::Int32);
        types::Pointer pointer{types::Scalar(types::PrimitiveType::Float)};
        builder.add_container("grid", integer_type);
        builder.add_container("step", integer_type);
        builder.add_container("lane", integer_type);
        builder.add_container("acc", pointer, true);
        builder.add_container("other", pointer, true);
        auto grid = symbolic::symbol("grid");
        auto step = symbolic::symbol("step");
        auto lane = symbolic::symbol("lane");
        std::vector<structured_control_flow::ReductionInfo> entries{
            {structured_control_flow::ReductionOperation::Add, "acc"}
        };
        if (multiple) {
            entries.push_back({structured_control_flow::ReductionOperation::Add, "other"});
        }
        auto& reduction = builder.add_reduce(
            builder.subject().root(),
            grid,
            symbolic::Lt(grid, symbolic::integer(8)),
            symbolic::zero(),
            symbolic::add(grid, symbolic::one()),
            entries,
            gpu::ScheduleType_GPU_Offload::create<
                cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_GRID, symbolic::integer(8))
        );
        auto& lanes = builder.add_map(
            reduction.root(),
            lane,
            symbolic::Lt(lane, symbolic::integer(4)),
            symbolic::zero(),
            symbolic::add(lane, symbolic::one()),
            gpu::ScheduleType_GPU_Offload::create<
                cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_BLOCK, symbolic::integer(4))
        );
        auto& loop = builder.add_for(
            lanes.root(),
            step,
            symbolic::Lt(step, symbolic::integer(4)),
            symbolic::zero(),
            symbolic::add(step, symbolic::one())
        );
        auto& block = builder.add_block(loop.root());
        auto& input = builder.add_access(block, "acc");
        auto& output = builder.add_access(block, "acc");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "out", {"left", "right"});
        builder.add_computational_memlet(block, input, tasklet, "left", {lane}, pointer);
        builder.add_computational_memlet(block, input, tasklet, "right", {lane}, pointer);
        builder.add_computational_memlet(block, tasklet, "out", output, {lane}, pointer);
        if (multiple) {
            auto& other_input = builder.add_access(block, "other");
            auto& other_output = builder.add_access(block, "other");
            auto& addition = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "out", {"left", "right"});
            builder.add_computational_memlet(block, other_input, addition, "left", {lane}, pointer);
            builder.add_computational_memlet(block, other_input, addition, "right", {lane}, pointer);
            builder.add_computational_memlet(block, addition, "out", other_output, {lane}, pointer);
        }
        analysis::AnalysisManager manager(builder.subject());
        serializer::JSONSerializer serializer;
        const auto unchanged = serializer.serialize(builder.subject());
        LocalStorage storage(loop, output);
        EXPECT_EQ(storage.can_be_applied(builder, manager), !multiple);
        EXPECT_EQ(serializer.serialize(builder.subject()), unchanged);
        if (!multiple) {
            storage.apply(builder, manager);
            EXPECT_NE(dyn_cast<structured_control_flow::Map*>(&builder.subject().root().at(0)), nullptr);
        }
    }
}

TEST(LocalStorageTest, CanApply_CooperativeReductionAccumulator_Rejects) {
    builder::StructuredSDFGBuilder builder("ls_reduce_coop_reject", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Pointer ptr(types::StorageType::NV_Generic(), 0, "", types::Scalar(types::PrimitiveType::Float));
    auto row = symbolic::symbol("row");
    auto j = symbolic::symbol("j");
    auto R = symbolic::symbol("R");
    auto Nc = symbolic::integer(32);
    builder.add_container("R", loop_var, true);
    builder.add_container("x", ptr, true);
    builder.add_container("acc", ptr, true);
    builder.add_container("row", loop_var);
    builder.add_container("j", loop_var);

    auto grid = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_GRID, symbolic::integer(1));
    auto block = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_BLOCK, symbolic::integer(32));
    auto& map_row =
        builder
            .add_map(seq, row, symbolic::Lt(row, R), symbolic::integer(0), symbolic::add(row, symbolic::integer(1)), grid);
    // Cooperative block reduction acc[row] += x[row*32 + j].
    auto& reduce_j = builder.add_reduce(
        map_row.root(),
        j,
        symbolic::Lt(j, Nc),
        symbolic::integer(0),
        symbolic::add(j, symbolic::integer(1)),
        {structured_control_flow::ReductionInfo{structured_control_flow::ReductionOperation::Add, "acc"}},
        block
    );
    auto& blk = builder.add_block(reduce_j.root());
    auto& acc_in = builder.add_access(blk, "acc");
    auto& x_in = builder.add_access(blk, "x");
    auto& acc_out = builder.add_access(blk, "acc");
    auto& t = builder.add_tasklet(blk, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(blk, acc_in, t, "_in1", {row}, ptr);
    builder.add_computational_memlet(blk, x_in, t, "_in2", {symbolic::add(symbolic::mul(row, Nc), j)}, ptr);
    builder.add_computational_memlet(blk, t, "_out", acc_out, {row}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(reduce_j, acc_out);
    EXPECT_FALSE(xform.can_be_applied(builder, am));
    const auto reduction_before = am.get<tiles::ReductionBufferAnalysis>().require(reduce_j, "acc");
    serializer::JSONSerializer serializer;
    const auto before_staging = serializer.serialize(builder.subject());
    LocalStorage input_staging(map_row, x_in);
    ASSERT_TRUE(input_staging.can_be_applied(builder, am));
    EXPECT_EQ(serializer.serialize(builder.subject()), before_staging);
    input_staging.apply(builder, am);
    const auto reduction_after = am.get<tiles::ReductionBufferAnalysis>().require(reduce_j, "acc");
    EXPECT_EQ(reduction_after.private_bytes, reduction_before.private_bytes);
    EXPECT_EQ(reduction_after.shared_bytes, reduction_before.shared_bytes);
    EXPECT_EQ(reduction_after.shared_owner, reduction_before.shared_owner);
    gpu::ReductionSharedMemoryDelinearization packing;
    ASSERT_TRUE(packing.run_pass(builder, am));
    const auto materialized = serializer.serialize(builder.subject());
    EXPECT_FALSE(xform.can_be_applied(builder, am));
    EXPECT_THROW(xform.apply(builder, am), transformations::InvalidTransformationException);
    LocalStorage partial_retarget(reduce_j, acc_out);
    EXPECT_FALSE(partial_retarget.can_be_applied(builder, am));
    EXPECT_THROW(partial_retarget.apply(builder, am), transformations::InvalidTransformationException);
    EXPECT_EQ(serializer.serialize(builder.subject()), materialized);
}

// =====================================================================
// can_be_applied: schedule gate (end-to-end)
// =====================================================================

// B1: fused-softmax staging topology — a read-only row X[row,:] staged at an
// enclosing grid loop and reused by sibling block loops over the columns.
// build_locality_plan flags this as enclosing_cooperative (a block consumer lives
// below the localized GPU map), deriving a per-block NV_Shared row.
TEST(LocalStorageTest, Gate_EnclosingCooperativeStaging_Accepts) {
    builder::StructuredSDFGBuilder builder("ls_probe_softmax", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(types::StorageType::NV_Generic(), 0, "", elem);
    auto row = symbolic::symbol("row");
    auto j1 = symbolic::symbol("j1");
    auto j2 = symbolic::symbol("j2");
    auto R = symbolic::symbol("R");
    auto Nc = symbolic::integer(32); // row width: constant so the shared tile is fixed-size
    builder.add_container("R", loop_var, true);
    builder.add_container("X", ptr, true);
    builder.add_container("Y1", ptr, true);
    builder.add_container("Y2", ptr, true);
    builder.add_container("row", loop_var);
    builder.add_container("j1", loop_var);
    builder.add_container("j2", loop_var);

    auto grid = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_GRID, symbolic::integer(1));
    auto block = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_BLOCK, symbolic::integer(32));

    auto& map_row =
        builder
            .add_map(seq, row, symbolic::Lt(row, R), symbolic::integer(0), symbolic::add(row, symbolic::integer(1)), grid);
    // Sibling 1: Y1[row*32 + j1] = X[row*32 + j1]
    auto& map_j1 = builder.add_map(
        map_row.root(), j1, symbolic::Lt(j1, Nc), symbolic::integer(0), symbolic::add(j1, symbolic::integer(1)), block
    );
    auto& blk1 = builder.add_block(map_j1.root());
    auto& x_in1 = builder.add_access(blk1, "X");
    auto& y1_out = builder.add_access(blk1, "Y1");
    auto& t1 = builder.add_tasklet(blk1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(blk1, x_in1, t1, "_in", {symbolic::add(symbolic::mul(row, Nc), j1)}, ptr);
    builder.add_computational_memlet(blk1, t1, "_out", y1_out, {symbolic::add(symbolic::mul(row, Nc), j1)}, ptr);
    // Sibling 2: Y2[row*32 + j2] = X[row*32 + j2]
    auto& map_j2 = builder.add_map(
        map_row.root(), j2, symbolic::Lt(j2, Nc), symbolic::integer(0), symbolic::add(j2, symbolic::integer(1)), block
    );
    auto& blk2 = builder.add_block(map_j2.root());
    auto& x_in2 = builder.add_access(blk2, "X");
    auto& y2_out = builder.add_access(blk2, "Y2");
    auto& t2 = builder.add_tasklet(blk2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(blk2, x_in2, t2, "_in", {symbolic::add(symbolic::mul(row, Nc), j2)}, ptr);
    builder.add_computational_memlet(blk2, t2, "_out", y2_out, {symbolic::add(symbolic::mul(row, Nc), j2)}, ptr);

    analysis::AnalysisManager am(builder.subject());

    LocalStorage::TileInfo ti;
    ti.bases = {symbolic::mul(row, Nc)};
    auto plan = tiles::LocalityPlan::analyze(map_row, tiles::TileAxis::enclosing(map_row, ti.bases), am);
    EXPECT_TRUE(plan.axes().empty());
    EXPECT_TRUE(plan.loop_has_scratchpad());
    EXPECT_TRUE(plan.has_scratchpad_descendant());
    EXPECT_TRUE(plan.enclosing_cooperative());
    EXPECT_EQ(plan.required_space(/*written*/ false), tiles::Space::Shared);
    EXPECT_FALSE(plan.required_space(/*written*/ true));

    LocalStorage xform(map_row, x_in1);
    EXPECT_TRUE(xform.can_be_applied(builder, am));
}

namespace {
structured_control_flow::ScheduleType block_schedule(gpu::TargetLevel level, int64_t parallel_size) {
    return gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(level, symbolic::integer(parallel_size));
}

symbolic::Expression increment(const symbolic::Symbol& indvar) {
    return symbolic::add(indvar, symbolic::integer(1));
}

structured_control_flow::Map& add_gpu_map(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& parent,
    const std::string& indvar_name,
    int64_t trip_count,
    gpu::TargetLevel level
) {
    auto indvar = symbolic::symbol(indvar_name);
    return builder.add_map(
        parent,
        indvar,
        symbolic::Lt(indvar, symbolic::integer(trip_count)),
        symbolic::zero(),
        increment(indvar),
        block_schedule(level, trip_count)
    );
}

// Adds `output[output_index] = X[input_index]` to @p parent and returns the X read.
data_flow::AccessNode& add_copy_block(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& parent,
    const std::string& output,
    const symbolic::Expression& input_index,
    const symbolic::Expression& output_index
) {
    types::Pointer pointer(types::StorageType::NV_Generic(), 0, "", types::Scalar(types::PrimitiveType::Float));
    auto& block = builder.add_block(parent);
    auto& input_access = builder.add_access(block, "X");
    auto& output_access = builder.add_access(block, output);
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, input_access, tasklet, "_in", {input_index}, pointer);
    builder.add_computational_memlet(block, tasklet, "_out", output_access, {output_index}, pointer);
    return input_access;
}

// Declares R, X, Y and the int loop variables @p indvar_names, and adds the X_GRID map `row` (< R).
structured_control_flow::Map&
add_grid_row(builder::StructuredSDFGBuilder& builder, std::initializer_list<const char*> indvar_names) {
    types::Scalar int_type(types::PrimitiveType::Int32);
    types::Pointer pointer(types::StorageType::NV_Generic(), 0, "", types::Scalar(types::PrimitiveType::Float));
    builder.add_container("R", int_type, true);
    builder.add_container("X", pointer, true);
    builder.add_container("Y", pointer, true);
    builder.add_container("row", int_type);
    for (auto* name : indvar_names) {
        builder.add_container(name, int_type);
    }
    auto row = symbolic::symbol("row");
    return builder.add_map(
        builder.subject().root(),
        row,
        symbolic::Lt(row, symbolic::symbol("R")),
        symbolic::zero(),
        increment(row),
        block_schedule(gpu::TargetLevel::X_GRID, 1)
    );
}

// Grid row loop reading X[row*32 + chunk*16 + lane] through a sequential chunk loop (2) around an
// X_BLOCK map lane (16), optionally inside a Y_BLOCK map block_row (4) directly below the grid loop.
std::pair<structured_control_flow::Map*, data_flow::AccessNode*>
build_split_row(builder::StructuredSDFGBuilder& builder, bool with_block_row) {
    auto& map_row = add_grid_row(builder, {"block_row", "chunk", "lane"});
    auto row = symbolic::symbol("row");
    auto chunk = symbolic::symbol("chunk");
    auto lane = symbolic::symbol("lane");
    auto* parent = &map_row.root();
    symbolic::Expression output_row = row;
    if (with_block_row) {
        auto& map_block_row = add_gpu_map(builder, *parent, "block_row", 4, gpu::TargetLevel::Y_BLOCK);
        parent = &map_block_row.root();
        output_row = symbolic::add(symbolic::mul(row, symbolic::integer(4)), symbolic::symbol("block_row"));
    }
    auto& loop_chunk =
        builder.add_for(*parent, chunk, symbolic::Lt(chunk, symbolic::integer(2)), symbolic::zero(), increment(chunk));
    auto& map_lane = add_gpu_map(builder, loop_chunk.root(), "lane", 16, gpu::TargetLevel::X_BLOCK);
    auto column = symbolic::add(symbolic::mul(chunk, symbolic::integer(16)), lane);
    auto& x_read = add_copy_block(
        builder,
        map_lane.root(),
        "Y",
        symbolic::add(symbolic::mul(row, symbolic::integer(32)), column),
        symbolic::add(symbolic::mul(output_row, symbolic::integer(32)), column)
    );
    return {&map_row, &x_read};
}

void expect_tile(
    const LocalStorage::TileInfo& tile_info,
    const std::vector<symbolic::Expression>& expected_bases,
    const std::vector<int64_t>& expected_extents
) {
    ASSERT_EQ(tile_info.bases.size(), expected_bases.size());
    ASSERT_EQ(tile_info.dimensions.size(), expected_extents.size());
    for (size_t dimension = 0; dimension < expected_bases.size(); ++dimension) {
        EXPECT_TRUE(symbolic::eq(tile_info.bases[dimension], expected_bases[dimension]))
            << "base " << dimension << ": " << tile_info.bases[dimension]->__str__();
        EXPECT_TRUE(symbolic::eq(tile_info.dimensions[dimension], symbolic::integer(expected_extents[dimension])))
            << "extent " << dimension << ": " << tile_info.dimensions[dimension]->__str__();
    }
}

// True if @p block holds a TileCopyNode, none of whose symbols is in @p forbidden.
bool has_tile_copy_without(structured_control_flow::Block& block, const std::vector<std::string>& forbidden) {
    bool found = false;
    for (auto& node : block.dataflow().nodes()) {
        auto* tile_copy = dynamic_cast<tiles::TileCopyNode*>(&node);
        if (!tile_copy) {
            continue;
        }
        found = true;
        for (const auto& symbol : tile_copy->symbols()) {
            if (std::find(forbidden.begin(), forbidden.end(), symbol->get_name()) != forbidden.end()) {
                ADD_FAILURE() << "staging copy uses out-of-scope symbol " << symbol->get_name();
                return false;
            }
        }
    }
    return found;
}

const tiles::TileCopyNode* find_tile_copy(structured_control_flow::Block& block) {
    for (auto& node : block.dataflow().nodes()) {
        if (auto* tile_copy = dynamic_cast<const tiles::TileCopyNode*>(&node)) {
            return tile_copy;
        }
    }
    return nullptr;
}

// True if some dimension of @p tile_copy's guard is bounded by an expression using @p symbol_name.
bool guard_uses(const tiles::TileCopyNode& tile_copy, const std::string& symbol_name) {
    for (const auto& dimension : tile_copy.guard().dims) {
        if (symbolic::uses(dimension.max, symbol_name)) {
            return true;
        }
    }
    return false;
}
} // namespace

// Enclosing-cooperative staging resolves the tile at the outermost block consumer (Y_BLOCK block_row),
// whose tile X[row*32 : row*32+32] covers the nested X_BLOCK consumer's sub-tiles.
TEST(LocalStorageTest, Gate_EnclosingCooperative_NestedConsumers_Accepts) {
    builder::StructuredSDFGBuilder builder("ls_enclosing_nested", FunctionType_CPU);
    auto [map_row, x_read] = build_split_row(builder, /*with_block_row*/ true);
    analysis::AnalysisManager analysis_manager(builder.subject());
    LocalStorage xform(*map_row, *x_read);
    EXPECT_TRUE(xform.can_be_applied(builder, analysis_manager));
}

// The only block consumer's tile base depends on the sequential chunk loop inside the staging loop,
// so the copy emitted at the grid loop could not express it.
TEST(LocalStorageTest, CanApply_EnclosingCooperative_InnerIndvarBase_Rejects) {
    builder::StructuredSDFGBuilder builder("ls_enclosing_inner_base", FunctionType_CPU);
    auto [map_row, x_read] = build_split_row(builder, /*with_block_row*/ false);
    analysis::AnalysisManager analysis_manager(builder.subject());
    LocalStorage xform(*map_row, *x_read);
    EXPECT_FALSE(xform.can_be_applied(builder, analysis_manager));
}

// The staging copy for nested consumers is emitted above the Y_BLOCK loop and spans the whole
// row, delinearized as X[row][chunk][lane] with strides (32, 16, 1); none of block_row, chunk or
// lane (defined only inside the grid body) leaks into it.
TEST(LocalStorageTest, Apply_EnclosingCooperative_NestedConsumers_CopyInScope) {
    builder::StructuredSDFGBuilder builder("ls_enclosing_nested_apply", FunctionType_CPU);
    auto [map_row, x_read] = build_split_row(builder, /*with_block_row*/ true);
    analysis::AnalysisManager analysis_manager(builder.subject());
    LocalStorage xform(*map_row, *x_read);
    ASSERT_TRUE(xform.can_be_applied(builder, analysis_manager));
    expect_tile(xform.tile_info(), {symbolic::symbol("row"), symbolic::zero(), symbolic::zero()}, {1, 2, 16});

    auto* consumer_block = dyn_cast<structured_control_flow::Block*>(x_read->get_parent().get_parent());
    ASSERT_NE(consumer_block, nullptr);
    xform.apply(builder, analysis_manager);
    auto buffer = xform.local_container();

    // Grid body is [copy, barrier, Y_BLOCK block_row].
    ASSERT_EQ(map_row->root().size(), 3u);
    auto* copy_block = dyn_cast<structured_control_flow::Block*>(&map_row->root().at(0));
    ASSERT_NE(copy_block, nullptr);
    EXPECT_TRUE(has_tile_copy_without(*copy_block, {"block_row", "chunk", "lane"}));
    // The tile fits the row exactly, so the copy guard is discharged.
    auto* tile_copy = find_tile_copy(*copy_block);
    ASSERT_NE(tile_copy, nullptr);
    EXPECT_TRUE(tile_copy->guard().trivial());
    EXPECT_TRUE(block_uses(*consumer_block, buffer));
    EXPECT_FALSE(block_uses(*consumer_block, "X"));
}

// Inside the Y_BLOCK consumer block_row, the nested X_BLOCK consumer lane reads X[row*64 + lane]
// (columns 0..15) and the nested X_BLOCK consumer tail reads the disjoint
// X[row*64 + 48 + block_row + tail] (columns 48..54 over all block_row). The staged tile, resolved
// at block_row, is their union X[row][0 : 55], and every read is repointed to it.
TEST(LocalStorageTest, Apply_EnclosingCooperative_NestedConsumersDisjointRegions_StagesUnion) {
    builder::StructuredSDFGBuilder builder("ls_enclosing_nested_union", FunctionType_CPU);
    auto& map_row = add_grid_row(builder, {"block_row", "lane", "tail"});
    auto row = symbolic::symbol("row");
    auto block_row = symbolic::symbol("block_row");
    auto lane = symbolic::symbol("lane");
    auto tail = symbolic::symbol("tail");
    auto row_start = symbolic::mul(row, symbolic::integer(64));
    auto& map_block_row = add_gpu_map(builder, map_row.root(), "block_row", 4, gpu::TargetLevel::Y_BLOCK);
    auto& map_lane = add_gpu_map(builder, map_block_row.root(), "lane", 16, gpu::TargetLevel::X_BLOCK);
    auto& lane_read =
        add_copy_block(builder, map_lane.root(), "Y", symbolic::add(row_start, lane), symbolic::add(row_start, lane));
    auto& map_tail = add_gpu_map(builder, map_block_row.root(), "tail", 4, gpu::TargetLevel::X_BLOCK);
    auto& tail_read = add_copy_block(
        builder,
        map_tail.root(),
        "Y",
        symbolic::add(row_start, symbolic::add(symbolic::integer(48), symbolic::add(block_row, tail))),
        symbolic::add(row_start, symbolic::add(symbolic::integer(16), symbolic::add(block_row, tail)))
    );

    analysis::AnalysisManager analysis_manager(builder.subject());
    LocalStorage xform(map_row, lane_read);
    ASSERT_TRUE(xform.can_be_applied(builder, analysis_manager));
    expect_tile(xform.tile_info(), {row, symbolic::zero()}, {1, 55});

    auto* lane_block = dyn_cast<structured_control_flow::Block*>(lane_read.get_parent().get_parent());
    auto* tail_block = dyn_cast<structured_control_flow::Block*>(tail_read.get_parent().get_parent());
    ASSERT_NE(lane_block, nullptr);
    ASSERT_NE(tail_block, nullptr);
    xform.apply(builder, analysis_manager);
    auto buffer = xform.local_container();

    // Grid body is [copy, barrier, Y_BLOCK block_row].
    ASSERT_EQ(map_row.root().size(), 3u);
    auto* copy_block = dyn_cast<structured_control_flow::Block*>(&map_row.root().at(0));
    ASSERT_NE(copy_block, nullptr);
    EXPECT_TRUE(has_tile_copy_without(*copy_block, {"block_row", "lane", "tail"}));
    EXPECT_TRUE(block_uses(*lane_block, buffer));
    EXPECT_FALSE(block_uses(*lane_block, "X"));
    EXPECT_TRUE(block_uses(*tail_block, buffer));
    EXPECT_FALSE(block_uses(*tail_block, "X"));
}

// The Y_BLOCK consumer block_row also reads X directly in its own body. MemoryLayoutAnalysis builds
// block_row's tile groups from its child loops only, so that direct read belongs to no group and
// localizable_tile rejects the consumer rather than staging a tile that may not cover it.
TEST(LocalStorageTest, CanApply_EnclosingCooperative_OuterConsumerDirectRead_Rejects) {
    builder::StructuredSDFGBuilder builder("ls_enclosing_outer_direct", FunctionType_CPU);
    auto& map_row = add_grid_row(builder, {"block_row", "lane"});
    auto row_start = symbolic::mul(symbolic::symbol("row"), symbolic::integer(64));
    auto block_row = symbolic::symbol("block_row");
    auto lane = symbolic::symbol("lane");
    auto& map_block_row = add_gpu_map(builder, map_row.root(), "block_row", 4, gpu::TargetLevel::Y_BLOCK);
    auto& direct_read = add_copy_block(
        builder,
        map_block_row.root(),
        "Y",
        symbolic::add(row_start, symbolic::add(symbolic::integer(48), block_row)),
        symbolic::add(row_start, block_row)
    );
    auto& map_lane = add_gpu_map(builder, map_block_row.root(), "lane", 16, gpu::TargetLevel::X_BLOCK);
    add_copy_block(builder, map_lane.root(), "Y", symbolic::add(row_start, lane), symbolic::add(row_start, lane));

    analysis::AnalysisManager analysis_manager(builder.subject());
    LocalStorage xform(map_row, direct_read);
    EXPECT_FALSE(xform.can_be_applied(builder, analysis_manager));
}

// A ragged row: the X_BLOCK consumer lane reads X[row*16 + lane] only while row*16 + lane < N, so
// the last row's tile is partial. The staged copy must keep the consumer's bound as a guard instead
// of reading the full 16 columns past N.
TEST(LocalStorageTest, Apply_EnclosingCooperative_RaggedTile_GuardsCopy) {
    builder::StructuredSDFGBuilder builder("ls_enclosing_ragged", FunctionType_CPU);
    builder.add_container("N", types::Scalar(types::PrimitiveType::Int32), true);
    auto& map_row = add_grid_row(builder, {"lane"});
    auto lane = symbolic::symbol("lane");
    auto column = symbolic::add(symbolic::mul(symbolic::symbol("row"), symbolic::integer(16)), lane);
    auto& map_lane = builder.add_map(
        map_row.root(),
        lane,
        symbolic::And(symbolic::Lt(lane, symbolic::integer(16)), symbolic::Lt(column, symbolic::symbol("N"))),
        symbolic::zero(),
        increment(lane),
        block_schedule(gpu::TargetLevel::X_BLOCK, 16)
    );
    auto& x_read = add_copy_block(builder, map_lane.root(), "Y", column, column);

    analysis::AnalysisManager analysis_manager(builder.subject());
    LocalStorage xform(map_row, x_read);
    ASSERT_TRUE(xform.can_be_applied(builder, analysis_manager));
    xform.apply(builder, analysis_manager);

    auto* copy_block = dyn_cast<structured_control_flow::Block*>(&map_row.root().at(0));
    ASSERT_NE(copy_block, nullptr);
    EXPECT_TRUE(has_tile_copy_without(*copy_block, {"lane"}));
    auto* tile_copy = find_tile_copy(*copy_block);
    ASSERT_NE(tile_copy, nullptr);
    ASSERT_FALSE(tile_copy->guard().trivial());
    EXPECT_TRUE(guard_uses(*tile_copy, "N"));
}

// Two sibling X_BLOCK consumers read the same tile X[row*16 : row*16+16] but bounded by different
// limits (N and M). The shared copy must stage every element either consumer reads, so its guard
// is the larger of the two bounds rather than the first consumer's.
TEST(LocalStorageTest, Apply_EnclosingCooperative_RaggedSiblings_GuardsUnion) {
    builder::StructuredSDFGBuilder builder("ls_enclosing_ragged_union", FunctionType_CPU);
    types::Scalar int_type(types::PrimitiveType::Int32);
    builder.add_container("N", int_type, true);
    builder.add_container("M", int_type, true);
    auto& map_row = add_grid_row(builder, {"lane", "tail"});
    auto row_start = symbolic::mul(symbolic::symbol("row"), symbolic::integer(16));
    std::vector<data_flow::AccessNode*> reads;
    for (auto [indvar_name, bound_name] : {std::pair{"lane", "N"}, std::pair{"tail", "M"}}) {
        auto indvar = symbolic::symbol(indvar_name);
        auto column = symbolic::add(row_start, indvar);
        auto& map_consumer = builder.add_map(
            map_row.root(),
            indvar,
            symbolic::And(symbolic::Lt(indvar, symbolic::integer(16)), symbolic::Lt(column, symbolic::symbol(bound_name))),
            symbolic::zero(),
            increment(indvar),
            block_schedule(gpu::TargetLevel::X_BLOCK, 16)
        );
        reads.push_back(&add_copy_block(builder, map_consumer.root(), "Y", column, column));
    }

    analysis::AnalysisManager analysis_manager(builder.subject());
    LocalStorage xform(map_row, *reads.front());
    ASSERT_TRUE(xform.can_be_applied(builder, analysis_manager));
    xform.apply(builder, analysis_manager);

    auto* copy_block = dyn_cast<structured_control_flow::Block*>(&map_row.root().at(0));
    ASSERT_NE(copy_block, nullptr);
    auto* tile_copy = find_tile_copy(*copy_block);
    ASSERT_NE(tile_copy, nullptr);
    ASSERT_FALSE(tile_copy->guard().trivial());
    EXPECT_TRUE(guard_uses(*tile_copy, "N"));
    EXPECT_TRUE(guard_uses(*tile_copy, "M"));
}

// A tensor-typed read X[row, lane] keeps its layout offset instead of folding it into the bases,
// so the bases [row, 0] are in scope either way. The offset must be too: an argument is accepted,
// while a scalar assigned in the grid body or the indvar of a loop inside it is rejected.
TEST(LocalStorageTest, CanApply_EnclosingCooperative_LayoutOffsetScope) {
    enum class OffsetSource { Argument, AssignedInBody, InnerIndvar };
    for (auto source : {OffsetSource::Argument, OffsetSource::AssignedInBody, OffsetSource::InnerIndvar}) {
        SCOPED_TRACE(static_cast<int>(source));
        builder::StructuredSDFGBuilder builder("ls_enclosing_offset_scope", FunctionType_CPU);
        types::Scalar int_type(types::PrimitiveType::Int32);
        builder.add_container("shift", int_type, /*is_argument*/ source == OffsetSource::Argument);
        auto& map_row = add_grid_row(builder, {"chunk", "lane"});
        auto row = symbolic::symbol("row");
        auto chunk = symbolic::symbol("chunk");
        auto lane = symbolic::symbol("lane");
        auto shift = symbolic::symbol("shift");
        auto* parent = &map_row.root();
        symbolic::Expression offset = shift;
        if (source == OffsetSource::AssignedInBody) {
            builder.add_assignments(*parent, {{shift, symbolic::mul(row, symbolic::integer(2))}});
        } else if (source == OffsetSource::InnerIndvar) {
            auto& loop_chunk = builder.add_for(
                *parent, chunk, symbolic::Lt(chunk, symbolic::integer(2)), symbolic::zero(), increment(chunk)
            );
            parent = &loop_chunk.root();
            offset = symbolic::mul(chunk, symbolic::integer(16));
        }
        auto& map_lane = add_gpu_map(builder, *parent, "lane", 16, gpu::TargetLevel::X_BLOCK);

        types::Tensor x_tensor(
            types::Scalar(types::PrimitiveType::Float),
            math::tensor::TensorLayout(
                {symbolic::symbol("R"), symbolic::integer(64)}, {symbolic::integer(64), symbolic::one()}, offset
            )
        );
        types::Pointer y_pointer(types::StorageType::NV_Generic(), 0, "", types::Scalar(types::PrimitiveType::Float));
        auto& block = builder.add_block(map_lane.root());
        auto& x_read = builder.add_access(block, "X");
        auto& y_write = builder.add_access(block, "Y");
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, x_read, tasklet, "_in", {row, lane}, x_tensor);
        builder.add_computational_memlet(
            block, tasklet, "_out", y_write, {symbolic::add(symbolic::mul(row, symbolic::integer(64)), lane)}, y_pointer
        );

        analysis::AnalysisManager analysis_manager(builder.subject());
        LocalStorage xform(map_row, x_read);
        EXPECT_EQ(xform.can_be_applied(builder, analysis_manager), source == OffsetSource::Argument);
    }
}

// Register tiling (thread coarsening): a written accumulator C[iO*CY+iI] under a
// coarse block dim iO, localized at the sequential reduction loop k, becomes a
// per-thread CY-element Private (register) tile — the C_reg role of a GEMM
// micro-kernel. iO is in the tile base (per-thread), so it is not cooperative.
TEST(LocalStorageTest, Apply_RegisterTile_CoarsenedAccumulator) {
    builder::StructuredSDFGBuilder builder("ls_reg_tile", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(types::StorageType::NV_Generic(), 0, "", elem);
    auto iO = symbolic::symbol("iO");
    auto k = symbolic::symbol("k");
    auto iI = symbolic::symbol("iI");
    auto N = symbolic::symbol("N");
    auto CY = symbolic::integer(2);
    auto K = symbolic::integer(4);
    builder.add_container("N", loop_var, true);
    builder.add_container("A", ptr, true);
    builder.add_container("C", ptr, true);
    builder.add_container("iO", loop_var);
    builder.add_container("k", loop_var);
    builder.add_container("iI", loop_var);

    auto blocksched = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_BLOCK, symbolic::integer(8));
    auto& map_iO = builder.add_map(
        seq, iO, symbolic::Lt(iO, N), symbolic::integer(0), symbolic::add(iO, symbolic::integer(1)), blocksched
    );
    auto& loop_k =
        builder
            .add_for(map_iO.root(), k, symbolic::Lt(k, K), symbolic::integer(0), symbolic::add(k, symbolic::integer(1)));
    auto& loop_iI = builder.add_for(
        loop_k.root(), iI, symbolic::Lt(iI, CY), symbolic::integer(0), symbolic::add(iI, symbolic::integer(1))
    );
    // C[iO*CY + iI] += A[k]
    auto idx = symbolic::add(symbolic::mul(iO, CY), iI);
    auto& blk = builder.add_block(loop_iI.root());
    auto& c_in = builder.add_access(blk, "C");
    auto& a_in = builder.add_access(blk, "A");
    auto& c_out = builder.add_access(blk, "C");
    auto& t = builder.add_tasklet(blk, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(blk, c_in, t, "_in1", {idx}, ptr);
    builder.add_computational_memlet(blk, a_in, t, "_in2", {k}, ptr);
    builder.add_computational_memlet(blk, t, "_out", c_out, {idx}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop_k, c_out); // localize C at the reduction loop
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    // Per-thread private register tile (not shared).
    EXPECT_FALSE(xform.storage_type().is_nv_shared());
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));
    EXPECT_FALSE(builder.subject().storage_type(buf).is_nv_shared());
    // The accumulation body (inside the reduction loop) now reads/writes the
    // register tile, not C; C only appears in the copy-in / writeback around it.
    auto* inner_for = dyn_cast<structured_control_flow::For*>(&loop_k.root().at(0));
    ASSERT_NE(inner_for, nullptr);
    auto* body = dyn_cast<structured_control_flow::Block*>(&inner_for->root().at(0));
    ASSERT_NE(body, nullptr);
    EXPECT_TRUE(block_uses(*body, buf));
    EXPECT_FALSE(block_uses(*body, "C"));
}

// Register tiling operand cache: a read-only operand A[iO*CY+iI] that is invariant
// across an inner reuse loop jI is hoisted into a per-thread scalar register,
// loaded once and reused across jI — the a_reg / b_reg role of a GEMM micro-kernel.
TEST(LocalStorageTest, Apply_RegisterTile_OperandReuse) {
    builder::StructuredSDFGBuilder builder("ls_operand_reuse", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(types::StorageType::NV_Generic(), 0, "", elem);
    auto iO = symbolic::symbol("iO");
    auto iI = symbolic::symbol("iI");
    auto jI = symbolic::symbol("jI");
    auto N = symbolic::symbol("N");
    auto CY = symbolic::integer(2);
    auto CX = symbolic::integer(3);
    builder.add_container("N", loop_var, true);
    builder.add_container("A", ptr, true);
    builder.add_container("Y", ptr, true);
    builder.add_container("iO", loop_var);
    builder.add_container("iI", loop_var);
    builder.add_container("jI", loop_var);

    auto blocksched = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_BLOCK, symbolic::integer(8));
    auto& map_iO = builder.add_map(
        seq, iO, symbolic::Lt(iO, N), symbolic::integer(0), symbolic::add(iO, symbolic::integer(1)), blocksched
    );
    auto& loop_iI = builder.add_for(
        map_iO.root(), iI, symbolic::Lt(iI, CY), symbolic::integer(0), symbolic::add(iI, symbolic::integer(1))
    );
    auto& loop_jI = builder.add_for(
        loop_iI.root(), jI, symbolic::Lt(jI, CX), symbolic::integer(0), symbolic::add(jI, symbolic::integer(1))
    );
    // Y[(iO*CY+iI)*CX + jI] = A[iO*CY+iI]  — A invariant across jI
    auto a_idx = symbolic::add(symbolic::mul(iO, CY), iI);
    auto y_idx = symbolic::add(symbolic::mul(symbolic::add(symbolic::mul(iO, CY), iI), CX), jI);
    auto& blk = builder.add_block(loop_jI.root());
    auto& a_in = builder.add_access(blk, "A");
    auto& y_out = builder.add_access(blk, "Y");
    auto& t = builder.add_tasklet(blk, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(blk, a_in, t, "_in", {a_idx}, ptr);
    builder.add_computational_memlet(blk, t, "_out", y_out, {y_idx}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop_jI, a_in); // cache A at the reuse loop
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    EXPECT_FALSE(xform.storage_type().is_nv_shared()); // private register, not shared

    xform.apply(builder, am);
    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));

    // The load is hoisted above jI: iI body is [copy-in(A->buf), jI-loop], and the
    // jI body reads the register, not A.
    ASSERT_EQ(loop_iI.root().size(), 2u);
    auto* copy_block = copy_block_of(loop_iI.root().at(0));
    ASSERT_NE(copy_block, nullptr);
    EXPECT_TRUE(block_uses(*copy_block, "A"));
    EXPECT_TRUE(block_uses(*copy_block, buf));
    auto* jI_loop = dyn_cast<structured_control_flow::For*>(&loop_iI.root().at(1));
    ASSERT_NE(jI_loop, nullptr);
    auto* body = dyn_cast<structured_control_flow::Block*>(&jI_loop->root().at(0));
    ASSERT_NE(body, nullptr);
    EXPECT_TRUE(block_uses(*body, buf));
    EXPECT_FALSE(block_uses(*body, "A"));
}

// B1 apply: the staged row is loaded once at the top of the grid body (copy map +
// barrier), and BOTH sibling block loops read the shared buffer instead of X.
TEST(LocalStorageTest, Apply_EnclosingCooperativeStaging) {
    builder::StructuredSDFGBuilder builder("ls_apply_softmax", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(types::StorageType::NV_Generic(), 0, "", elem);
    auto row = symbolic::symbol("row");
    auto j1 = symbolic::symbol("j1");
    auto j2 = symbolic::symbol("j2");
    auto R = symbolic::symbol("R");
    auto Nc = symbolic::integer(32);
    builder.add_container("R", loop_var, true);
    builder.add_container("X", ptr, true);
    builder.add_container("Y1", ptr, true);
    builder.add_container("Y2", ptr, true);
    builder.add_container("row", loop_var);
    builder.add_container("j1", loop_var);
    builder.add_container("j2", loop_var);

    auto grid = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_GRID, symbolic::integer(1));
    auto block = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_BLOCK, symbolic::integer(32));

    auto& map_row =
        builder
            .add_map(seq, row, symbolic::Lt(row, R), symbolic::integer(0), symbolic::add(row, symbolic::integer(1)), grid);
    auto& map_j1 = builder.add_map(
        map_row.root(), j1, symbolic::Lt(j1, Nc), symbolic::integer(0), symbolic::add(j1, symbolic::integer(1)), block
    );
    auto& blk1 = builder.add_block(map_j1.root());
    auto& x_in1 = builder.add_access(blk1, "X");
    auto& y1_out = builder.add_access(blk1, "Y1");
    auto& t1 = builder.add_tasklet(blk1, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(blk1, x_in1, t1, "_in", {symbolic::add(symbolic::mul(row, Nc), j1)}, ptr);
    builder.add_computational_memlet(blk1, t1, "_out", y1_out, {symbolic::add(symbolic::mul(row, Nc), j1)}, ptr);
    auto& map_j2 = builder.add_map(
        map_row.root(), j2, symbolic::Lt(j2, Nc), symbolic::integer(0), symbolic::add(j2, symbolic::integer(1)), block
    );
    auto& blk2 = builder.add_block(map_j2.root());
    auto& x_in2 = builder.add_access(blk2, "X");
    auto& y2_out = builder.add_access(blk2, "Y2");
    auto& t2 = builder.add_tasklet(blk2, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(blk2, x_in2, t2, "_in", {symbolic::add(symbolic::mul(row, Nc), j2)}, ptr);
    builder.add_computational_memlet(blk2, t2, "_out", y2_out, {symbolic::add(symbolic::mul(row, Nc), j2)}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(map_row, x_in1);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    EXPECT_TRUE(xform.storage_type().is_nv_shared());
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));
    EXPECT_TRUE(builder.subject().storage_type(buf).is_nv_shared());

    // Grid body is now [copy_block (TileCopyNode), barrier, map_j1, map_j2].
    ASSERT_EQ(map_row.root().size(), 4u);
    auto* copy_block = dyn_cast<structured_control_flow::Block*>(&map_row.root().at(0));
    ASSERT_NE(copy_block, nullptr);
    bool has_tile_copy = false;
    for (auto& node : copy_block->dataflow().nodes()) {
        if (dynamic_cast<tiles::TileCopyNode*>(&node)) {
            has_tile_copy = true;
        }
    }
    EXPECT_TRUE(has_tile_copy);
    EXPECT_NE(dyn_cast<structured_control_flow::Block*>(&map_row.root().at(1)), nullptr); // barrier
    EXPECT_NE(dyn_cast<structured_control_flow::Map*>(&map_row.root().at(2)), nullptr);
    EXPECT_NE(dyn_cast<structured_control_flow::Map*>(&map_row.root().at(3)), nullptr);

    // Both consumers now read the shared buffer, not X.
    EXPECT_TRUE(block_uses(blk1, buf));
    EXPECT_FALSE(block_uses(blk1, "X"));
    EXPECT_TRUE(block_uses(blk2, buf));
    EXPECT_FALSE(block_uses(blk2, "X"));
}

/**
 * Gate_GpuCooperativeRead_Rejects: a read-only tile that is cooperative across a
 * GPU thread dim derives to shared memory, whose apply path is not implemented
 * yet — so can_be_applied rejects (rather than mis-lowering to a private stack).
 */
TEST(LocalStorageTest, Gate_GpuCooperativeRead_Rejects) {
    builder::StructuredSDFGBuilder builder("ls_gate_gpu_coop", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    auto i = symbolic::symbol("i");
    auto k = symbolic::symbol("k");
    auto N = symbolic::symbol("N");
    builder.add_container("N", loop_var, true);
    builder.add_container("A", ptr, true);
    builder.add_container("C", ptr, true);
    builder.add_container("i", loop_var);
    builder.add_container("k", loop_var);

    auto sched = cuda::ScheduleType_CUDA::create();
    gpu::gpu_block_size(sched, symbolic::integer(32));
    auto& map_i =
        builder.add_map(seq, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::integer(1)), sched);
    auto& loop_k = builder.add_for(
        map_i.root(),
        k,
        symbolic::Lt(k, symbolic::integer(16)),
        symbolic::integer(0),
        symbolic::add(k, symbolic::integer(1))
    );

    // C[i] = A[k] — A is read cooperatively (base independent of thread dim i).
    auto& block = builder.add_block(loop_k.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, a_in, t, "_in", {k}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {i}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop_k, a_in);
    EXPECT_FALSE(xform.can_be_applied(builder, am));
}

/**
 * Gate_GpuPerThread_Accepts: a per-thread tile (base uses the GPU thread dim)
 * derives to a private stack buffer and is accepted — register blocking inside a
 * kernel.
 */
TEST(LocalStorageTest, Gate_GpuPerThread_Accepts) {
    builder::StructuredSDFGBuilder builder("ls_gate_gpu_perthread", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    auto i = symbolic::symbol("i");
    auto k = symbolic::symbol("k");
    auto N = symbolic::symbol("N");
    builder.add_container("N", loop_var, true);
    builder.add_container("A", ptr, true);
    builder.add_container("C", ptr, true);
    builder.add_container("i", loop_var);
    builder.add_container("k", loop_var);

    auto sched = cuda::ScheduleType_CUDA::create();
    gpu::gpu_block_size(sched, symbolic::integer(32));
    auto& map_i =
        builder.add_map(seq, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::integer(1)), sched);
    auto& loop_k = builder.add_for(
        map_i.root(),
        k,
        symbolic::Lt(k, symbolic::integer(16)),
        symbolic::integer(0),
        symbolic::add(k, symbolic::integer(1))
    );

    // C[i] = A[i*16 + k] — A tile is per-thread (base uses thread dim i).
    auto& block = builder.add_block(loop_k.root());
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder
        .add_computational_memlet(block, a_in, t, "_in", {symbolic::add(symbolic::mul(i, symbolic::integer(16)), k)}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {i}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop_k, a_in);
    EXPECT_TRUE(xform.can_be_applied(builder, am));
    EXPECT_TRUE(xform.storage_type().is_cpu_stack());

    // The register tile is 16-byte aligned so its copy-in can move as whole vectors.
    xform.apply(builder, am);
    EXPECT_EQ(builder.subject().value_type(xform.local_container()).alignment(), 16u);
}

/**
 * Apply_Cooperative_Shared: a read-only tile cooperative across a GPU block dim
 * (new *_Offload schedule) localizes into an NV_Shared buffer, staged by a
 * flattened offload copy-Map + a barrier, with the body reading the buffer.
 */
TEST(LocalStorageTest, Apply_Cooperative_Shared) {
    builder::StructuredSDFGBuilder builder("ls_coop_shared", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    auto i = symbolic::symbol("i");
    auto k = symbolic::symbol("k");
    auto N = symbolic::symbol("N");
    builder.add_container("N", loop_var, true);
    builder.add_container("A", ptr, true);
    builder.add_container("C", ptr, true);
    builder.add_container("i", loop_var);
    builder.add_container("k", loop_var);

    auto sched = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_BLOCK, symbolic::integer(32));
    auto& map_i =
        builder.add_map(seq, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::integer(1)), sched);
    auto& loop_k = builder.add_for(
        map_i.root(),
        k,
        symbolic::Lt(k, symbolic::integer(16)),
        symbolic::integer(0),
        symbolic::add(k, symbolic::integer(1))
    );

    // out[i] += A[k] — A[k] is read cooperatively (base independent of thread dim i).
    auto& block = builder.add_block(loop_k.root());
    auto& c_in = builder.add_access(block, "C");
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, t, "_in1", {i}, ptr);
    builder.add_computational_memlet(block, a_in, t, "_in2", {k}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {i}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop_k, a_in);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    EXPECT_TRUE(xform.storage_type().is_nv_shared());
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));
    EXPECT_TRUE(builder.subject().storage_type(buf).is_nv_shared());

    // The kernel-map body is [copy_block (TileCopyNode), barrier, k-loop]: the whole
    // cooperative copy is one node whose dispatcher emits the staging loop.
    ASSERT_EQ(map_i.root().size(), 3u);
    auto* copy_block = dyn_cast<structured_control_flow::Block*>(&map_i.root().at(0));
    ASSERT_NE(copy_block, nullptr);
    bool has_tile_copy = false;
    for (auto& node : copy_block->dataflow().nodes()) {
        if (dynamic_cast<tiles::TileCopyNode*>(&node)) {
            has_tile_copy = true;
        }
    }
    EXPECT_TRUE(has_tile_copy);
    EXPECT_NE(dyn_cast<structured_control_flow::Block*>(&map_i.root().at(1)), nullptr); // barrier block
    EXPECT_NE(dyn_cast<structured_control_flow::For*>(&map_i.root().at(2)), nullptr);

    // The body reads the shared buffer, not A.
    auto* main_block = dyn_cast<structured_control_flow::Block*>(&loop_k.root().at(0));
    ASSERT_NE(main_block, nullptr);
    EXPECT_TRUE(block_uses(*main_block, buf));
    EXPECT_FALSE(block_uses(*main_block, "A"));
}

// =====================================================================
// Pure tile index math (TileInfo) — no SDFG state
// =====================================================================

TEST(LocalStorageTest, TileInfo_VaryingDims) {
    LocalStorage::TileInfo ti;
    ti.dimensions = {symbolic::integer(1), symbolic::integer(8), symbolic::integer(1), symbolic::integer(4)};
    EXPECT_EQ(ti.varying_dims(), (std::vector<size_t>{1, 3}));
    auto sizes = ti.varying_sizes();
    ASSERT_EQ(sizes.size(), 2u);
    EXPECT_TRUE(symbolic::eq(sizes[0], symbolic::integer(8)));
    EXPECT_TRUE(symbolic::eq(sizes[1], symbolic::integer(4)));
}

TEST(LocalStorageTest, TileInfo_OriginalSubset_StridedBox) {
    // 2D box: dim0 degenerate (row i), dim1 varying (extent 4), strides [M, 1], offset off.
    auto i = symbolic::symbol("i");
    auto M = symbolic::symbol("M");
    auto off = symbolic::symbol("off");
    auto j = symbolic::symbol("j");
    LocalStorage::TileInfo ti;
    ti.dimensions = {symbolic::integer(1), symbolic::integer(4)};
    ti.bases = {i, symbolic::integer(0)};
    ti.strides = {M, symbolic::integer(1)};
    ti.offset = off;
    // original_subset({j}) = off + M*i + (0 + j).
    auto res = ti.original_subset({j});
    ASSERT_EQ(res.size(), 1u);
    EXPECT_TRUE(symbolic::eq(res[0], symbolic::add(off, symbolic::add(symbolic::mul(M, i), j))));
}

TEST(LocalStorageTest, TileInfo_LocalIndex) {
    // Only the varying dim contributes a local index (access - base).
    auto i = symbolic::symbol("i");
    auto c = symbolic::symbol("c");
    auto x = symbolic::symbol("x");
    LocalStorage::TileInfo ti;
    ti.dimensions = {symbolic::integer(1), symbolic::integer(4)};
    ti.bases = {i, c};
    auto local = ti.local_index({i, x});
    ASSERT_EQ(local.size(), 1u);
    EXPECT_TRUE(symbolic::eq(local[0], symbolic::sub(x, c)));
}

TEST(LocalStorageTest, TileInfo_SourceLayout) {
    // The source geometry as a tiles Layout: one mode per varying dim, extent-1
    // dims folded into the offset. Its apply_coords is the gather address.
    auto i = symbolic::symbol("i");
    auto M = symbolic::symbol("M");
    auto off = symbolic::symbol("off");
    auto j = symbolic::symbol("j");
    LocalStorage::TileInfo ti;
    ti.dimensions = {symbolic::integer(1), symbolic::integer(4)};
    ti.bases = {i, symbolic::integer(0)};
    ti.strides = {M, symbolic::integer(1)};
    ti.offset = off;
    auto layout = ti.source_layout();
    ASSERT_EQ(layout.dims(), 1); // only the varying dim
    EXPECT_TRUE(symbolic::eq(layout.shape()[0], symbolic::integer(4)));
    EXPECT_TRUE(symbolic::eq(layout.strides()[0], symbolic::integer(1)));
    // resolve_element == original_subset.
    EXPECT_TRUE(symbolic::eq(layout.resolve_element({j}, /*require_to_element=*/false), ti.original_subset({j})[0]));
}

/**
 * Apply_Cooperative_Mixed: a tile that is per-thread along one GPU block dim (i)
 * and cooperative along another (j) — shared-memory GEMM shape. The buffer gains
 * a per-thread slot prefix (sized by i's block width), the copy is staged with a
 * leading + trailing barrier, and the body reads buf[threadIdx.x-slot][k].
 */
TEST(LocalStorageTest, Apply_Cooperative_Mixed) {
    builder::StructuredSDFGBuilder builder("ls_coop_mixed", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");
    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    builder.add_container("N", loop_var, true);
    builder.add_container("M", loop_var, true);
    builder.add_container("A", ptr, true);
    builder.add_container("C", ptr, true);
    builder.add_container("i", loop_var);
    builder.add_container("j", loop_var);
    builder.add_container("k", loop_var);

    auto sched_i = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_BLOCK, symbolic::integer(8));
    auto sched_j = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::Y_BLOCK, symbolic::integer(4));
    auto& map_i =
        builder
            .add_map(seq, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::integer(1)), sched_i);
    auto& map_j = builder.add_map(
        map_i.root(), j, symbolic::Lt(j, M), symbolic::integer(0), symbolic::add(j, symbolic::integer(1)), sched_j
    );
    auto& loop_k = builder.add_for(
        map_j.root(),
        k,
        symbolic::Lt(k, symbolic::integer(16)),
        symbolic::integer(0),
        symbolic::add(k, symbolic::integer(1))
    );

    // C[i*M + j] += A[i*16 + k] — A per-thread in i (base uses i), cooperative in j.
    auto& block = builder.add_block(loop_k.root());
    auto& c_in = builder.add_access(block, "C");
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, t, "_in1", {symbolic::add(symbolic::mul(i, M), j)}, ptr);
    builder
        .add_computational_memlet(block, a_in, t, "_in2", {symbolic::add(symbolic::mul(i, symbolic::integer(16)), k)}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {symbolic::add(symbolic::mul(i, M), j)}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop_k, a_in);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    EXPECT_TRUE(xform.storage_type().is_nv_shared());
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));
    // Buffer = [slot(BM=8)] x [padded per-slot block]. The coop axis (j) contributes
    // 4 threads per warp, so the inner stride is padded to 16 -> 36 (== 4 mod 32) to
    // make the cooperative `[slot][coop]` stores bank-conflict-free.
    EXPECT_TRUE(builder.subject().storage_type(buf).is_nv_shared());
    EXPECT_TRUE(
        builder.subject().value_type(buf) ==
        types::Array(types::Array(elem, symbolic::integer(36)), symbolic::integer(8))
    );

    // The cooperative map body is [leading barrier, copy_block (TileCopyNode), trailing
    // barrier, k-loop]: the mixed copy is one per-thread-slot node.
    ASSERT_EQ(map_j.root().size(), 4u);
    EXPECT_NE(dyn_cast<structured_control_flow::Block*>(&map_j.root().at(0)), nullptr);
    EXPECT_TRUE(is_tile_copy_block(map_j.root().at(1)));
    EXPECT_NE(dyn_cast<structured_control_flow::Block*>(&map_j.root().at(2)), nullptr);
    EXPECT_NE(dyn_cast<structured_control_flow::For*>(&map_j.root().at(3)), nullptr);

    // The body reads the shared buffer, not A.
    auto* main_block = dyn_cast<structured_control_flow::Block*>(&loop_k.root().at(0));
    ASSERT_NE(main_block, nullptr);
    EXPECT_TRUE(block_uses(*main_block, buf));
    EXPECT_FALSE(block_uses(*main_block, "A"));
}

// Staging a second operand before the same loop joins the first copy's barrier group:
// [barrier, copy A, copy B, barrier, k-loop] so both loads are in flight together.
TEST(LocalStorageTest, Apply_Cooperative_TwoOperands_ShareStagingGroup) {
    builder::StructuredSDFGBuilder builder("ls_coop_two", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");
    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    builder.add_container("N", loop_var, true);
    builder.add_container("M", loop_var, true);
    builder.add_container("A", ptr, true);
    builder.add_container("B", ptr, true);
    builder.add_container("C", ptr, true);
    builder.add_container("i", loop_var);
    builder.add_container("j", loop_var);
    builder.add_container("k", loop_var);

    auto sched_i = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_BLOCK, symbolic::integer(8));
    auto sched_j = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::Y_BLOCK, symbolic::integer(4));
    auto& map_i =
        builder
            .add_map(seq, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::integer(1)), sched_i);
    auto& map_j = builder.add_map(
        map_i.root(), j, symbolic::Lt(j, M), symbolic::integer(0), symbolic::add(j, symbolic::integer(1)), sched_j
    );
    auto& loop_k = builder.add_for(
        map_j.root(),
        k,
        symbolic::Lt(k, symbolic::integer(16)),
        symbolic::integer(0),
        symbolic::add(k, symbolic::integer(1))
    );

    // C[i*M + j] += A[i*16 + k] * B[k*M + j]
    auto& block = builder.add_block(loop_k.root());
    auto& c_in = builder.add_access(block, "C");
    auto& a_in = builder.add_access(block, "A");
    auto& b_in = builder.add_access(block, "B");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_fma, "_out", {"_in1", "_in2", "_in3"});
    builder
        .add_computational_memlet(block, a_in, t, "_in1", {symbolic::add(symbolic::mul(i, symbolic::integer(16)), k)}, ptr);
    builder.add_computational_memlet(block, b_in, t, "_in2", {symbolic::add(symbolic::mul(k, M), j)}, ptr);
    builder.add_computational_memlet(block, c_in, t, "_in3", {symbolic::add(symbolic::mul(i, M), j)}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {symbolic::add(symbolic::mul(i, M), j)}, ptr);

    {
        analysis::AnalysisManager am(builder.subject());
        LocalStorage xa(loop_k, a_in);
        ASSERT_TRUE(xa.can_be_applied(builder, am));
        xa.apply(builder, am);
    }
    data_flow::AccessNode* b_node = nullptr;
    for (auto* n : dyn_cast<structured_control_flow::Block*>(&loop_k.root().at(0))->dataflow().data_nodes()) {
        if (n->data() == "B") {
            b_node = n;
        }
    }
    ASSERT_NE(b_node, nullptr);
    analysis::AnalysisManager am(builder.subject());
    LocalStorage xb(loop_k, *b_node);
    ASSERT_TRUE(xb.can_be_applied(builder, am));
    xb.apply(builder, am);

    ASSERT_EQ(map_j.root().size(), 5u);
    EXPECT_TRUE(is_tile_copy_block(map_j.root().at(1)));
    EXPECT_TRUE(is_tile_copy_block(map_j.root().at(2)));
    EXPECT_FALSE(is_tile_copy_block(map_j.root().at(3)));
    EXPECT_NE(dyn_cast<structured_control_flow::For*>(&map_j.root().at(4)), nullptr);
}

/**
 * Apply_Cooperative_Mixed_Swizzle: same mixed shape, but swizzle_layout=true with a
 * power-of-two tile block (16). The buffer is the natural (unpadded) [slot][block]
 * and the per-thread-slot TileCopyNode carries the XOR swizzle on its dst offset.
 */
TEST(LocalStorageTest, Apply_Cooperative_Mixed_Swizzle) {
    builder::StructuredSDFGBuilder builder("ls_coop_mixed_sw", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");
    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    builder.add_container("N", loop_var, true);
    builder.add_container("M", loop_var, true);
    builder.add_container("A", ptr, true);
    builder.add_container("C", ptr, true);
    builder.add_container("i", loop_var);
    builder.add_container("j", loop_var);
    builder.add_container("k", loop_var);

    auto sched_i = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_BLOCK, symbolic::integer(8));
    auto sched_j = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::Y_BLOCK, symbolic::integer(4));
    auto& map_i =
        builder
            .add_map(seq, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::integer(1)), sched_i);
    auto& map_j = builder.add_map(
        map_i.root(), j, symbolic::Lt(j, M), symbolic::integer(0), symbolic::add(j, symbolic::integer(1)), sched_j
    );
    auto& loop_k = builder.add_for(
        map_j.root(),
        k,
        symbolic::Lt(k, symbolic::integer(16)),
        symbolic::integer(0),
        symbolic::add(k, symbolic::integer(1))
    );

    auto& block = builder.add_block(loop_k.root());
    auto& c_in = builder.add_access(block, "C");
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, t, "_in1", {symbolic::add(symbolic::mul(i, M), j)}, ptr);
    builder
        .add_computational_memlet(block, a_in, t, "_in2", {symbolic::add(symbolic::mul(i, symbolic::integer(16)), k)}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {symbolic::add(symbolic::mul(i, M), j)}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop_k, a_in, /*swizzle*/ true);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    EXPECT_TRUE(xform.storage_type().is_nv_shared());
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));
    // Swizzle buffer = [slot(8)] x [natural block(16)] (no padding).
    EXPECT_TRUE(
        builder.subject().value_type(buf) ==
        types::Array(types::Array(elem, symbolic::integer(16)), symbolic::integer(8))
    );

    // Same node-based staging: [leading barrier, copy_block (TileCopyNode), trailing
    // barrier, k-loop].
    ASSERT_EQ(map_j.root().size(), 4u);
    EXPECT_NE(dyn_cast<structured_control_flow::Block*>(&map_j.root().at(0)), nullptr);
    EXPECT_TRUE(is_tile_copy_block(map_j.root().at(1)));
    EXPECT_NE(dyn_cast<structured_control_flow::Block*>(&map_j.root().at(2)), nullptr);
    EXPECT_NE(dyn_cast<structured_control_flow::For*>(&map_j.root().at(3)), nullptr);

    // The staged copy node carries a non-identity XOR swizzle on its dst.
    auto* copy = copy_block_of(map_j.root().at(1));
    ASSERT_NE(copy, nullptr);
    const tiles::TileCopyNode* node = nullptr;
    for (auto* ln : copy->dataflow().library_nodes()) {
        if (auto* tc = dynamic_cast<const tiles::TileCopyNode*>(ln)) {
            node = tc;
        }
    }
    ASSERT_NE(node, nullptr);
    EXPECT_FALSE(node->plan().dst_swizzle.is_identity());

    auto* main_block = dyn_cast<structured_control_flow::Block*>(&loop_k.root().at(0));
    ASSERT_NE(main_block, nullptr);
    EXPECT_TRUE(block_uses(*main_block, buf));
    EXPECT_FALSE(block_uses(*main_block, "A"));
}

/**
 * Apply_LaneContiguous_FlatStaging: the CDNA async global->LDS shape. With
 * lane_contiguous=true the shared tile is laid out FLAT (Linearized: slots folded
 * into one axis, no padding) and staged by a full-block thread-linear sweep, so
 * `global_load_lds` (which writes lane-contiguous from a wave-uniform base) lands
 * correctly. The copy coverage is a strided For (init = flat thread id, step =
 * block size), and the buffer is addressed by the single flat index.
 */
TEST(LocalStorageTest, Apply_LaneContiguous_FlatStaging) {
    builder::StructuredSDFGBuilder builder("ls_lane_contig", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");
    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    builder.add_container("N", loop_var, true);
    builder.add_container("M", loop_var, true);
    builder.add_container("A", ptr, true);
    builder.add_container("C", ptr, true);
    builder.add_container("i", loop_var);
    builder.add_container("j", loop_var);
    builder.add_container("k", loop_var);

    auto sched_i = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_BLOCK, symbolic::integer(8));
    auto sched_j = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::Y_BLOCK, symbolic::integer(4));
    auto& map_i =
        builder
            .add_map(seq, i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::integer(1)), sched_i);
    auto& map_j = builder.add_map(
        map_i.root(), j, symbolic::Lt(j, M), symbolic::integer(0), symbolic::add(j, symbolic::integer(1)), sched_j
    );
    auto& loop_k = builder.add_for(
        map_j.root(),
        k,
        symbolic::Lt(k, symbolic::integer(16)),
        symbolic::integer(0),
        symbolic::add(k, symbolic::integer(1))
    );

    // C[i*M + j] += A[i*16 + k] — A per-thread in i (base uses i), cooperative in j.
    auto& block = builder.add_block(loop_k.root());
    auto& c_in = builder.add_access(block, "C");
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, t, "_in1", {symbolic::add(symbolic::mul(i, M), j)}, ptr);
    builder
        .add_computational_memlet(block, a_in, t, "_in2", {symbolic::add(symbolic::mul(i, symbolic::integer(16)), k)}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {symbolic::add(symbolic::mul(i, M), j)}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop_k, a_in, /*swizzle*/ false, /*lane_contiguous*/ true);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    EXPECT_TRUE(xform.storage_type().is_nv_shared());
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));
    // Flat (Linearized) staging buffer: a single [slot*tile] axis, not a nested
    // [slot][tile] type (its array element is the scalar, not another array).
    auto* arr = dynamic_cast<const types::Array*>(&builder.subject().value_type(buf));
    ASSERT_NE(arr, nullptr);
    EXPECT_EQ(dynamic_cast<const types::Array*>(&arr->element_type()), nullptr);

    // Body = [leading barrier, copy_block (TileCopyNode, whole-block flat sweep),
    // trailing barrier, k-loop].
    ASSERT_EQ(map_j.root().size(), 4u);
    EXPECT_NE(dyn_cast<structured_control_flow::Block*>(&map_j.root().at(0)), nullptr);
    EXPECT_TRUE(is_tile_copy_block(map_j.root().at(1)));
    EXPECT_NE(dyn_cast<structured_control_flow::Block*>(&map_j.root().at(2)), nullptr);
    EXPECT_NE(dyn_cast<structured_control_flow::For*>(&map_j.root().at(3)), nullptr);

    // The staged copy writes the buffer through a bare pointer memlet (no subset).
    auto* copy = copy_block_of(map_j.root().at(1));
    ASSERT_NE(copy, nullptr);
    ASSERT_TRUE(block_uses(*copy, buf));
    for (auto& edge : copy->dataflow().edges()) {
        auto* d = dynamic_cast<const data_flow::AccessNode*>(&edge.dst());
        if (d && d->data() == buf) {
            EXPECT_EQ(edge.subset().size(), 0u);
        }
    }

    // The body reads the shared buffer, not A.
    auto* main_block = dyn_cast<structured_control_flow::Block*>(&loop_k.root().at(0));
    ASSERT_NE(main_block, nullptr);
    EXPECT_TRUE(block_uses(*main_block, buf));
    EXPECT_FALSE(block_uses(*main_block, "A"));
}

/**
 * Apply_Cooperative_2DTile_FullTile_NoGuard: a fully-covering cooperative copy of
 * a 2D tile. Flattening the tile onto a single coverage sweep makes each per-dim
 * copy coordinate a non-symbol idiv/imod of the coverage indvar, which
 * build_copy_discharge_assumptions cannot pin. boundary_guard must still discharge
 * the interior element predicate (via the worst-case coordinate base+(size-1),
 * which is fully-covering and index-independent). A regression leaves the
 * trivially-true guard in place and blocks vectorization of the copy.
 */
TEST(LocalStorageTest, Apply_Cooperative_2DTile_FullTile_NoGuard) {
    builder::StructuredSDFGBuilder builder("ls_coop_2d_noguard", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    auto b = symbolic::symbol("b");
    auto i = symbolic::symbol("i");
    auto k = symbolic::symbol("k");
    auto N = symbolic::symbol("N");
    builder.add_container("N", loop_var, true);
    builder.add_container("A", ptr, true);
    builder.add_container("C", ptr, true);
    builder.add_container("b", loop_var);
    builder.add_container("i", loop_var);
    builder.add_container("k", loop_var);

    auto sched_b = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_BLOCK, symbolic::integer(32));
    auto& map_b =
        builder
            .add_map(seq, b, symbolic::Lt(b, N), symbolic::integer(0), symbolic::add(b, symbolic::integer(1)), sched_b);
    // A tile is 2D: i in [0,4), k in [0,32), both enclosed and cooperatively staged.
    auto& loop_i = builder.add_for(
        map_b.root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1))
    );
    auto& loop_k = builder.add_for(
        loop_i.root(),
        k,
        symbolic::Lt(k, symbolic::integer(32)),
        symbolic::integer(0),
        symbolic::add(k, symbolic::integer(1))
    );

    // C[b] += A[i*32 + k] — A independent of the block dim b (cooperative), 2D in (i,k).
    auto& block = builder.add_block(loop_k.root());
    auto& c_in = builder.add_access(block, "C");
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, t, "_in1", {b}, ptr);
    builder
        .add_computational_memlet(block, a_in, t, "_in2", {symbolic::add(symbolic::mul(i, symbolic::integer(32)), k)}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {b}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop_i, a_in);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    xform.apply(builder, am);

    // No copy in the staged region may be wrapped in a boundary-guard IfElse: the
    // fully-covering 2D tile discharges the element predicate.
    size_t guards = 0;
    std::function<void(structured_control_flow::ControlFlowNode&)> count =
        [&](structured_control_flow::ControlFlowNode& n) {
            if (dynamic_cast<structured_control_flow::IfElse*>(&n)) {
                guards++;
            }
            if (auto* s = dynamic_cast<structured_control_flow::Sequence*>(&n)) {
                for (size_t x = 0; x < s->size(); ++x) {
                    count(s->at(x));
                }
            } else if (auto* m = dynamic_cast<structured_control_flow::Map*>(&n)) {
                count(m->root());
            } else if (auto* f = dynamic_cast<structured_control_flow::StructuredLoop*>(&n)) {
                count(f->root());
            }
        };
    count(map_b.root());
    EXPECT_EQ(guards, 0u) << "fully-covering cooperative 2D copy must not be boundary-guarded";
}

/**
 * Apply_Cooperative_2DTile_Transposed: the same cooperative 2D tile, but
 * transpose_layout=true stores it column-major — the buffer's tile axes are
 * reversed ([K][I] for a logical [I][K] tile) and the staged copy is a single
 * TileCopyNode whose dst carries the transposed (column-major) strides.
 */
TEST(LocalStorageTest, Apply_Cooperative_2DTile_Transposed) {
    builder::StructuredSDFGBuilder builder("ls_coop_2d_transposed", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    auto b = symbolic::symbol("b");
    auto i = symbolic::symbol("i");
    auto k = symbolic::symbol("k");
    auto N = symbolic::symbol("N");
    builder.add_container("N", loop_var, true);
    builder.add_container("A", ptr, true);
    builder.add_container("C", ptr, true);
    builder.add_container("b", loop_var);
    builder.add_container("i", loop_var);
    builder.add_container("k", loop_var);

    auto sched_b = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_BLOCK, symbolic::integer(32));
    auto& map_b =
        builder
            .add_map(seq, b, symbolic::Lt(b, N), symbolic::integer(0), symbolic::add(b, symbolic::integer(1)), sched_b);
    auto& loop_i = builder.add_for(
        map_b.root(),
        i,
        symbolic::Lt(i, symbolic::integer(4)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1))
    );
    auto& loop_k = builder.add_for(
        loop_i.root(),
        k,
        symbolic::Lt(k, symbolic::integer(32)),
        symbolic::integer(0),
        symbolic::add(k, symbolic::integer(1))
    );

    auto& block = builder.add_block(loop_k.root());
    auto& c_in = builder.add_access(block, "C");
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, t, "_in1", {b}, ptr);
    builder
        .add_computational_memlet(block, a_in, t, "_in2", {symbolic::add(symbolic::mul(i, symbolic::integer(32)), k)}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {b}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop_i, a_in, /*swizzle*/ false, /*lane_contiguous*/ false, /*transpose_layout*/ true);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    EXPECT_TRUE(xform.storage_type().is_nv_shared());
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));
    // Column-major: the logical [4][32] tile is stored transposed as [32][4].
    EXPECT_TRUE(
        builder.subject().value_type(buf) ==
        types::Array(types::Array(elem, symbolic::integer(4)), symbolic::integer(32))
    );

    // The staged copy is a TileCopyNode; the body reads the shared buffer, not A.
    bool has_copy_node = false;
    std::function<void(structured_control_flow::ControlFlowNode&)> find =
        [&](structured_control_flow::ControlFlowNode& n) {
            if (auto* blk = dynamic_cast<structured_control_flow::Block*>(&n)) {
                for (auto* ln : blk->dataflow().library_nodes()) {
                    if (dynamic_cast<tiles::TileCopyNode*>(ln)) {
                        has_copy_node = true;
                    }
                }
            } else if (auto* s = dynamic_cast<structured_control_flow::Sequence*>(&n)) {
                for (size_t x = 0; x < s->size(); ++x) {
                    find(s->at(x));
                }
            } else if (auto* m = dynamic_cast<structured_control_flow::Map*>(&n)) {
                find(m->root());
            } else if (auto* f = dynamic_cast<structured_control_flow::StructuredLoop*>(&n)) {
                find(f->root());
            }
        };
    find(map_b.root());
    EXPECT_TRUE(has_copy_node);
}

/**
 * Apply_Cooperative_Mixed_CoopOuter: the 2D-block GEMM shape. The tile is
 * cooperative along the OUTER GPU block dim (j) and per-thread along the INNER,
 * immediately-enclosing dim (i). This is exactly what LocalStorage v1 rejected
 * (it required the cooperative axis to be the immediate parent). v2 must accept
 * it AND parallelize the copy over the cooperative axis (j, width 4) — not the
 * per-thread immediate parent (i, width 8); using i would stride the copy along
 * the slot axis and leave each slot only partially filled.
 */
TEST(LocalStorageTest, Apply_Cooperative_Mixed_CoopOuter) {
    builder::StructuredSDFGBuilder builder("ls_coop_mixed_outer", FunctionType_CPU);
    auto& seq = builder.subject().root();
    types::Scalar loop_var(types::PrimitiveType::Int32);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");
    auto N = symbolic::symbol("N");
    auto M = symbolic::symbol("M");
    builder.add_container("N", loop_var, true);
    builder.add_container("M", loop_var, true);
    builder.add_container("A", ptr, true);
    builder.add_container("C", ptr, true);
    builder.add_container("i", loop_var);
    builder.add_container("j", loop_var);
    builder.add_container("k", loop_var);

    // j is the OUTER cooperative axis (X_BLOCK, width 4); i is the INNER,
    // immediately-enclosing per-thread axis (Y_BLOCK, width 8).
    auto sched_j = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::X_BLOCK, symbolic::integer(4));
    auto sched_i = gpu::ScheduleType_GPU_Offload::create<
        cuda::ScheduleType_CUDA_Offload>(gpu::TargetLevel::Y_BLOCK, symbolic::integer(8));
    auto& map_j =
        builder
            .add_map(seq, j, symbolic::Lt(j, M), symbolic::integer(0), symbolic::add(j, symbolic::integer(1)), sched_j);
    auto& map_i = builder.add_map(
        map_j.root(), i, symbolic::Lt(i, N), symbolic::integer(0), symbolic::add(i, symbolic::integer(1)), sched_i
    );
    auto& loop_k = builder.add_for(
        map_i.root(),
        k,
        symbolic::Lt(k, symbolic::integer(16)),
        symbolic::integer(0),
        symbolic::add(k, symbolic::integer(1))
    );

    // C[i*M + j] += A[i*16 + k] — A per-thread in i (base uses i), cooperative in j.
    auto& block = builder.add_block(loop_k.root());
    auto& c_in = builder.add_access(block, "C");
    auto& a_in = builder.add_access(block, "A");
    auto& c_out = builder.add_access(block, "C");
    auto& t = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(block, c_in, t, "_in1", {symbolic::add(symbolic::mul(i, M), j)}, ptr);
    builder
        .add_computational_memlet(block, a_in, t, "_in2", {symbolic::add(symbolic::mul(i, symbolic::integer(16)), k)}, ptr);
    builder.add_computational_memlet(block, t, "_out", c_out, {symbolic::add(symbolic::mul(i, M), j)}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop_k, a_in);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    EXPECT_TRUE(xform.storage_type().is_nv_shared());
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));
    // Buffer = [slot(i width = 8)] x [padded per-slot block]. The coop axis (j)
    // contributes 4 threads per warp, so the inner stride is padded to 16 -> 36
    // (== 4 mod 32) to make the cooperative `[slot][coop]` stores conflict-free.
    EXPECT_TRUE(builder.subject().storage_type(buf).is_nv_shared());
    EXPECT_TRUE(
        builder.subject().value_type(buf) ==
        types::Array(types::Array(elem, symbolic::integer(36)), symbolic::integer(8))
    );

    // The copy sits in the immediately-enclosing (per-thread) map's body as a single
    // per-thread-slot TileCopyNode: [leading barrier, copy_block, trailing barrier, k-loop].
    ASSERT_EQ(map_i.root().size(), 4u);
    EXPECT_NE(dyn_cast<structured_control_flow::Block*>(&map_i.root().at(0)), nullptr);
    EXPECT_TRUE(is_tile_copy_block(map_i.root().at(1)));
    EXPECT_NE(dyn_cast<structured_control_flow::Block*>(&map_i.root().at(2)), nullptr);
    EXPECT_NE(dyn_cast<structured_control_flow::For*>(&map_i.root().at(3)), nullptr);

    // The body reads the shared buffer, not A.
    auto* main_block_outer = dyn_cast<structured_control_flow::Block*>(&loop_k.root().at(0));
    ASSERT_NE(main_block_outer, nullptr);
    EXPECT_TRUE(block_uses(*main_block_outer, buf));
    EXPECT_FALSE(block_uses(*main_block_outer, "A"));
}

TEST(LocalStorageTest, Matmul_WrongTiledLoop) {
    builder::StructuredSDFGBuilder builder("sdfg_1", FunctionType_CPU);
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();

    types::Scalar base_desc(types::PrimitiveType::Double);
    types::Array arr_210(base_desc, symbolic::integer(210));
    types::Pointer desc_210(arr_210);
    types::Array arr_190(base_desc, symbolic::integer(190));
    types::Pointer desc_190(arr_190);

    types::Pointer opaque_ptr;
    builder.add_container("A", opaque_ptr, true);
    builder.add_container("B", opaque_ptr, true);
    builder.add_container("C", opaque_ptr, true);

    types::Scalar sym_desc(types::PrimitiveType::Int64);
    builder.add_container("i", sym_desc);
    builder.add_container("j", sym_desc);
    builder.add_container("k", sym_desc);

    auto i = symbolic::symbol("i");
    auto& outer_map = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(180)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );

    auto j = symbolic::symbol("j");
    auto& inner_map = builder.add_map(
        outer_map.root(),
        j,
        symbolic::Lt(j, symbolic::integer(210)),
        symbolic::zero(),
        symbolic::add(j, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );

    auto& init_block = builder.add_block(inner_map.root());
    auto& constant_zero = builder.add_constant(init_block, "0.0", base_desc);
    auto& init_C_access = builder.add_access(init_block, "C");
    auto& init_tasklet = builder.add_tasklet(init_block, data_flow::TaskletCode::assign, "__out", {"_in"});
    builder.add_computational_memlet(init_block, constant_zero, init_tasklet, "_in", {}, base_desc);
    builder.add_computational_memlet(init_block, init_tasklet, "__out", init_C_access, {i, j}, desc_210);

    auto k = symbolic::symbol("k");
    auto& reduce = builder.add_reduce(
        inner_map.root(),
        k,
        symbolic::Lt(k, symbolic::integer(190)),
        symbolic::zero(),
        symbolic::add(k, symbolic::one()),
        {{ReductionOperation::Add, "C"}},
        structured_control_flow::ScheduleType_Sequential::create()
    );

    auto& comp_block = builder.add_block(reduce.root());
    auto& comp_A_access = builder.add_access(comp_block, "A");
    auto& comp_B_access = builder.add_access(comp_block, "B");
    auto& comp_C_access_in = builder.add_access(comp_block, "C");
    auto& comp_C_access_out = builder.add_access(comp_block, "C");
    auto& comp_tasklet =
        builder.add_tasklet(comp_block, data_flow::TaskletCode::fp_fma, "_out", {"_in1", "_in2", "_in3"});
    builder.add_computational_memlet(comp_block, comp_A_access, comp_tasklet, "_in1", {i, k}, desc_190);
    builder.add_computational_memlet(comp_block, comp_B_access, comp_tasklet, "_in2", {k, j}, desc_210);
    builder.add_computational_memlet(comp_block, comp_C_access_in, comp_tasklet, "_in3", {i, j}, desc_210);
    builder.add_computational_memlet(comp_block, comp_tasklet, "_out", comp_C_access_out, {i, j}, desc_210);

    ASSERT_NO_THROW(sdfg.validate());
    dump_sdfg(sdfg, "0.before");

    analysis::AnalysisManager analysis_manager(sdfg);

    loops::transformations::LoopTiling outer_map_tiling(outer_map, 512);
    ASSERT_TRUE(outer_map_tiling.can_be_applied(builder, analysis_manager));
    outer_map_tiling.apply(builder, analysis_manager);

    loops::transformations::LoopTiling inner_map_tiling(inner_map, 4);
    ASSERT_TRUE(inner_map_tiling.can_be_applied(builder, analysis_manager));
    inner_map_tiling.apply(builder, analysis_manager);

    loops::transformations::LoopTiling reduce_tiling(reduce, 4);
    ASSERT_TRUE(reduce_tiling.can_be_applied(builder, analysis_manager));
    reduce_tiling.apply(builder, analysis_manager);

    transformations::LocalStorage A_in_local_storage(*outer_map_tiling.outer_loop(), comp_A_access);
    ASSERT_TRUE(A_in_local_storage.can_be_applied(builder, analysis_manager));
    A_in_local_storage.apply(builder, analysis_manager);

    transformations::LocalStorage C_out_local_storage(*outer_map_tiling.inner_loop(), comp_C_access_in);
    ASSERT_FALSE(C_out_local_storage.can_be_applied(builder, analysis_manager));

    ASSERT_NO_THROW(sdfg.validate());
    dump_sdfg(sdfg, "1.after");
}

// A MatMul reads its operand A as a bare pointer (empty-subset memlet). Localizing
// A stages it into a packed local buffer before the loop and repoints the node at
// the buffer, rewriting its A layout to the dense packing (dropping the lda padding).
TEST(LocalStorageTest, Apply_MatMulOperand_Packed) {
    builder::StructuredSDFGBuilder builder("ls_matmul_operand", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::Int64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("a", ptr, true);
    builder.add_container("b", ptr, true);
    builder.add_container("y", ptr, true);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "a");
    auto& b_in = builder.add_access(block, "b");
    auto& y_io = builder.add_access(block, "y");

    // A is [4, 8] stored with a padded leading dimension (lda = 16): localizing it
    // packs the tile dense ([8, 1] strides).
    symbolic::MultiExpression shape_a = {symbolic::integer(4), symbolic::integer(8)};
    symbolic::MultiExpression strides_a = {symbolic::integer(16), symbolic::integer(1)};
    symbolic::MultiExpression shape_b = {symbolic::integer(8), symbolic::integer(6)};
    auto& mm = static_cast<math::tensor::MatMulNode&>(builder.add_library_node<math::tensor::MatMulNode>(
        block, DebugInfo(), math::tensor::TensorLayout(shape_a, strides_a), math::tensor::TensorLayout(shape_b)
    ));
    builder.add_computational_memlet(block, a_in, mm, "A", {}, ptr);
    builder.add_computational_memlet(block, b_in, mm, "B", {}, ptr);
    builder.add_computational_memlet(block, y_io, mm, "Y", {}, ptr);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, a_in);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));

    // Structure: [copy_in_block (TileCopyNode), main_loop] (A is read-only).
    auto& root = builder.subject().root();
    ASSERT_EQ(root.size(), 2u);
    EXPECT_TRUE(is_tile_copy_block(root.at(0)));
    auto* main_loop = dyn_cast<structured_control_flow::For*>(&root.at(1));
    ASSERT_NE(main_loop, nullptr);

    // The MatMul now reads the packed buffer instead of A.
    auto* main_block = dyn_cast<structured_control_flow::Block*>(&main_loop->root().at(0));
    ASSERT_NE(main_block, nullptr);
    EXPECT_TRUE(block_uses(*main_block, buf));
    EXPECT_FALSE(block_uses(*main_block, "a"));

    // Its A operand layout is now the dense packing (row stride K = 8, not lda = 16).
    math::tensor::MatMulNode* mm2 = nullptr;
    for (auto* ln : main_block->dataflow().library_nodes()) {
        if (auto* m = dynamic_cast<math::tensor::MatMulNode*>(ln)) {
            mm2 = m;
        }
    }
    ASSERT_NE(mm2, nullptr);
    EXPECT_TRUE(symbolic::eq(mm2->layout_a().get_stride(0), symbolic::integer(8)));
    EXPECT_TRUE(symbolic::eq(mm2->layout_a().get_stride(1), symbolic::integer(1)));

    ASSERT_NO_THROW(builder.subject().validate());
}

// GEMM reads A as a bare pointer. Localizing A packs it dense and drops the
// leading-dimension padding (lda 16 -> k = 8).
TEST(LocalStorageTest, Apply_GEMMOperand_Packed) {
    builder::StructuredSDFGBuilder builder("ls_gemm_operand", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::Int64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("a", ptr, true);
    builder.add_container("b", ptr, true);
    builder.add_container("c", ptr, true);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "a");
    auto& b_in = builder.add_access(block, "b");
    auto& c_io = builder.add_access(block, "c");
    auto& alpha = builder.add_constant(block, "1.0", elem);
    auto& beta = builder.add_constant(block, "0.0", elem);

    const int m = 4, n = 6, k = 8, lda = 16; // A padded (lda > k)
    auto& gemm = static_cast<math::blas::GEMMNode&>(builder.add_library_node<math::blas::GEMMNode>(
        block,
        DebugInfo(),
        data_flow::ImplementationType_NONE,
        math::blas::BLAS_Precision::s,
        math::blas::BLAS_Layout::RowMajor,
        math::blas::BLAS_Transpose::No,
        math::blas::BLAS_Transpose::No,
        symbolic::integer(m),
        symbolic::integer(n),
        symbolic::integer(k),
        symbolic::integer(lda),
        symbolic::integer(n),
        symbolic::integer(n)
    ));
    builder.add_computational_memlet(block, a_in, gemm, "__A", {}, ptr);
    builder.add_computational_memlet(block, b_in, gemm, "__B", {}, ptr);
    builder.add_computational_memlet(block, c_io, gemm, "__C", {}, ptr);
    builder.add_computational_memlet(block, alpha, gemm, "__alpha", {}, elem);
    builder.add_computational_memlet(block, beta, gemm, "__beta", {}, elem);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, a_in);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));
    auto& root = builder.subject().root();
    ASSERT_EQ(root.size(), 2u);
    EXPECT_TRUE(is_tile_copy_block(root.at(0)));
    auto* main_loop = dyn_cast<structured_control_flow::For*>(&root.at(1));
    ASSERT_NE(main_loop, nullptr);
    auto* main_block = dyn_cast<structured_control_flow::Block*>(&main_loop->root().at(0));
    ASSERT_NE(main_block, nullptr);
    EXPECT_TRUE(block_uses(*main_block, buf));
    EXPECT_FALSE(block_uses(*main_block, "a"));

    math::blas::GEMMNode* g2 = nullptr;
    for (auto* ln : main_block->dataflow().library_nodes()) {
        if (auto* g = dynamic_cast<math::blas::GEMMNode*>(ln)) {
            g2 = g;
        }
    }
    ASSERT_NE(g2, nullptr);
    EXPECT_TRUE(symbolic::eq(g2->lda(), symbolic::integer(k)));

    ASSERT_NO_THROW(builder.subject().validate());
}

// GEMM reads AND writes C (strided ldc): localizing it stages a packed copy in
// before the loop and writes it back after, dropping the padding (ldc 16 -> n = 6).
TEST(LocalStorageTest, Apply_GEMMWriteOperand_C) {
    builder::StructuredSDFGBuilder builder("ls_gemm_write", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::Int64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("a", ptr, true);
    builder.add_container("b", ptr, true);
    builder.add_container("c", ptr, true);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "a");
    auto& b_in = builder.add_access(block, "b");
    auto& c_io = builder.add_access(block, "c");
    auto& alpha = builder.add_constant(block, "1.0", elem);
    auto& beta = builder.add_constant(block, "1.0", elem);

    const int m = 4, n = 6, k = 8, ldc = 16; // C padded (ldc > n) -> read+write generic
    auto& gemm = static_cast<math::blas::GEMMNode&>(builder.add_library_node<math::blas::GEMMNode>(
        block,
        DebugInfo(),
        data_flow::ImplementationType_NONE,
        math::blas::BLAS_Precision::s,
        math::blas::BLAS_Layout::RowMajor,
        math::blas::BLAS_Transpose::No,
        math::blas::BLAS_Transpose::No,
        symbolic::integer(m),
        symbolic::integer(n),
        symbolic::integer(k),
        symbolic::integer(k),
        symbolic::integer(n),
        symbolic::integer(ldc)
    ));
    builder.add_computational_memlet(block, a_in, gemm, "__A", {}, ptr);
    builder.add_computational_memlet(block, b_in, gemm, "__B", {}, ptr);
    builder.add_computational_memlet(block, c_io, gemm, "__C", {}, ptr);
    builder.add_computational_memlet(block, alpha, gemm, "__alpha", {}, elem);
    builder.add_computational_memlet(block, beta, gemm, "__beta", {}, elem);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, c_io);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));

    // C is read and written: [copy_in, main_loop, copy_out].
    auto& root = builder.subject().root();
    ASSERT_EQ(root.size(), 3u);
    EXPECT_TRUE(is_tile_copy_block(root.at(0)));
    auto* main_loop = dyn_cast<structured_control_flow::For*>(&root.at(1));
    ASSERT_NE(main_loop, nullptr);
    EXPECT_TRUE(is_tile_copy_block(root.at(2)));

    auto* main_block = dyn_cast<structured_control_flow::Block*>(&main_loop->root().at(0));
    ASSERT_NE(main_block, nullptr);
    EXPECT_TRUE(block_uses(*main_block, buf));
    EXPECT_FALSE(block_uses(*main_block, "c"));

    math::blas::GEMMNode* g2 = nullptr;
    for (auto* ln : main_block->dataflow().library_nodes()) {
        if (auto* g = dynamic_cast<math::blas::GEMMNode*>(ln)) {
            g2 = g;
        }
    }
    ASSERT_NE(g2, nullptr);
    EXPECT_TRUE(symbolic::eq(g2->ldc(), symbolic::integer(n)));

    ASSERT_NO_THROW(builder.subject().validate());
}

// A column-major GEMM operand (layout ColMajor) is staged column-major (Transposed
// buffer), preserving the orientation: only lda drops to m (16 -> 4), and the local
// buffer's outer array dimension is k (reversed tile dims), not m.
TEST(LocalStorageTest, Apply_GEMMColMajorOperand_Packed) {
    builder::StructuredSDFGBuilder builder("ls_gemm_colmajor", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::Int64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("a", ptr, true);
    builder.add_container("b", ptr, true);
    builder.add_container("c", ptr, true);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "a");
    auto& b_in = builder.add_access(block, "b");
    auto& c_io = builder.add_access(block, "c");
    auto& alpha = builder.add_constant(block, "1.0", elem);
    auto& beta = builder.add_constant(block, "0.0", elem);

    const int m = 4, n = 6, k = 8, lda = 16; // ColMajor A padded (lda > m)
    auto& gemm = static_cast<math::blas::GEMMNode&>(builder.add_library_node<math::blas::GEMMNode>(
        block,
        DebugInfo(),
        data_flow::ImplementationType_NONE,
        math::blas::BLAS_Precision::s,
        math::blas::BLAS_Layout::ColMajor,
        math::blas::BLAS_Transpose::No,
        math::blas::BLAS_Transpose::No,
        symbolic::integer(m),
        symbolic::integer(n),
        symbolic::integer(k),
        symbolic::integer(lda),
        symbolic::integer(k),
        symbolic::integer(m)
    ));
    builder.add_computational_memlet(block, a_in, gemm, "__A", {}, ptr);
    builder.add_computational_memlet(block, b_in, gemm, "__B", {}, ptr);
    builder.add_computational_memlet(block, c_io, gemm, "__C", {}, ptr);
    builder.add_computational_memlet(block, alpha, gemm, "__alpha", {}, elem);
    builder.add_computational_memlet(block, beta, gemm, "__beta", {}, elem);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, a_in);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));
    auto& root = builder.subject().root();
    ASSERT_EQ(root.size(), 2u);
    EXPECT_TRUE(is_tile_copy_block(root.at(0)));
    auto* main_loop = dyn_cast<structured_control_flow::For*>(&root.at(1));
    ASSERT_NE(main_loop, nullptr);
    auto* main_block = dyn_cast<structured_control_flow::Block*>(&main_loop->root().at(0));
    ASSERT_NE(main_block, nullptr);
    EXPECT_TRUE(block_uses(*main_block, buf));
    EXPECT_FALSE(block_uses(*main_block, "a"));

    math::blas::GEMMNode* g2 = nullptr;
    for (auto* ln : main_block->dataflow().library_nodes()) {
        if (auto* g = dynamic_cast<math::blas::GEMMNode*>(ln)) {
            g2 = g;
        }
    }
    ASSERT_NE(g2, nullptr);
    // Orientation preserved: new lda is the tight column-major leading dim = m.
    EXPECT_TRUE(symbolic::eq(g2->lda(), symbolic::integer(m)));

    // Buffer stored column-major (Transposed): outer array dimension is k, not m.
    const auto& buf_type = builder.subject().value_type(buf);
    const auto* outer = dynamic_cast<const types::Array*>(&buf_type);
    ASSERT_NE(outer, nullptr);
    EXPECT_TRUE(symbolic::eq(outer->num_elements(), symbolic::integer(k)));

    // The copy sweeps the column-major operand's unit-stride (m) dim innermost.
    const tiles::TileCopyNode* copy = nullptr;
    for (auto& n : static_cast<structured_control_flow::Block&>(root.at(0)).dataflow().nodes()) {
        if (auto* tc = dynamic_cast<const tiles::TileCopyNode*>(&n)) {
            copy = tc;
        }
    }
    ASSERT_NE(copy, nullptr);
    EXPECT_TRUE(symbolic::eq(copy->plan().src.strides().back(), symbolic::one())) << copy->toStr();
    EXPECT_TRUE(symbolic::eq(copy->plan().dst.strides().back(), symbolic::one())) << copy->toStr();

    ASSERT_NO_THROW(builder.subject().validate());
}

// A transposed operand under RowMajor GEMM (trans_a = Trans) is also column-major in
// memory, so it is staged the same way: lda drops to m and the buffer is Transposed.
TEST(LocalStorageTest, Apply_GEMMTransposedOperand_Packed) {
    builder::StructuredSDFGBuilder builder("ls_gemm_transposed", FunctionType_CPU);

    types::Scalar sym(types::PrimitiveType::Int64);
    types::Scalar elem(types::PrimitiveType::Float);
    types::Pointer ptr(elem);
    builder.add_container("i", sym);
    builder.add_container("a", ptr, true);
    builder.add_container("b", ptr, true);
    builder.add_container("c", ptr, true);

    auto i = symbolic::symbol("i");
    auto& loop = builder.add_for(
        builder.subject().root(),
        i,
        symbolic::Lt(i, symbolic::integer(8)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::one())
    );
    auto& block = builder.add_block(loop.root());
    auto& a_in = builder.add_access(block, "a");
    auto& b_in = builder.add_access(block, "b");
    auto& c_io = builder.add_access(block, "c");
    auto& alpha = builder.add_constant(block, "1.0", elem);
    auto& beta = builder.add_constant(block, "0.0", elem);

    const int m = 4, n = 6, k = 8, lda = 16; // RowMajor trans A: op(A) is m x k, A padded
    auto& gemm = static_cast<math::blas::GEMMNode&>(builder.add_library_node<math::blas::GEMMNode>(
        block,
        DebugInfo(),
        data_flow::ImplementationType_NONE,
        math::blas::BLAS_Precision::s,
        math::blas::BLAS_Layout::RowMajor,
        math::blas::BLAS_Transpose::Trans,
        math::blas::BLAS_Transpose::No,
        symbolic::integer(m),
        symbolic::integer(n),
        symbolic::integer(k),
        symbolic::integer(lda),
        symbolic::integer(n),
        symbolic::integer(n)
    ));
    builder.add_computational_memlet(block, a_in, gemm, "__A", {}, ptr);
    builder.add_computational_memlet(block, b_in, gemm, "__B", {}, ptr);
    builder.add_computational_memlet(block, c_io, gemm, "__C", {}, ptr);
    builder.add_computational_memlet(block, alpha, gemm, "__alpha", {}, elem);
    builder.add_computational_memlet(block, beta, gemm, "__beta", {}, elem);

    analysis::AnalysisManager am(builder.subject());
    LocalStorage xform(loop, a_in);
    ASSERT_TRUE(xform.can_be_applied(builder, am));
    xform.apply(builder, am);

    auto buf = xform.local_container();
    ASSERT_TRUE(builder.subject().exists(buf));
    auto& root = builder.subject().root();
    ASSERT_EQ(root.size(), 2u);
    EXPECT_TRUE(is_tile_copy_block(root.at(0)));
    auto* main_loop = dyn_cast<structured_control_flow::For*>(&root.at(1));
    ASSERT_NE(main_loop, nullptr);
    auto* main_block = dyn_cast<structured_control_flow::Block*>(&main_loop->root().at(0));
    ASSERT_NE(main_block, nullptr);
    EXPECT_TRUE(block_uses(*main_block, buf));
    EXPECT_FALSE(block_uses(*main_block, "a"));

    math::blas::GEMMNode* g2 = nullptr;
    for (auto* ln : main_block->dataflow().library_nodes()) {
        if (auto* g = dynamic_cast<math::blas::GEMMNode*>(ln)) {
            g2 = g;
        }
    }
    ASSERT_NE(g2, nullptr);
    EXPECT_TRUE(symbolic::eq(g2->lda(), symbolic::integer(m)));

    const auto& buf_type = builder.subject().value_type(buf);
    const auto* outer = dynamic_cast<const types::Array*>(&buf_type);
    ASSERT_NE(outer, nullptr);
    EXPECT_TRUE(symbolic::eq(outer->num_elements(), symbolic::integer(k)));

    ASSERT_NO_THROW(builder.subject().validate());
}

namespace {

/// for i < 4: for j < 16: for k < 8: out[128 * i + 8 * j + k] = L[j][k], L a 16 x 8 array of the program.
struct LocalArray {
    builder::StructuredSDFGBuilder builder{"ls_local_array", FunctionType_CPU};
    types::Scalar element{types::PrimitiveType::Int8};
    types::Array local{types::Array(element, symbolic::integer(8)), symbolic::integer(16)};
    structured_control_flow::StructuredLoop* loop = nullptr;
    data_flow::AccessNode* read = nullptr;

    LocalArray() {
        types::Scalar counter(types::PrimitiveType::Int64);
        types::Pointer pointer(element);
        for (auto* name : {"i", "j", "k"}) {
            builder.add_container(name, counter);
        }
        builder.add_container("L", local);
        builder.add_container("out", pointer, true);
        auto i = symbolic::symbol("i");
        auto j = symbolic::symbol("j");
        auto k = symbolic::symbol("k");
        auto add_loop = [&](structured_control_flow::Sequence& parent,
                            symbolic::Symbol counter,
                            int count) -> structured_control_flow::For& {
            return builder.add_for(
                parent,
                counter,
                symbolic::Lt(counter, symbolic::integer(count)),
                symbolic::zero(),
                symbolic::add(counter, symbolic::one())
            );
        };
        auto& outer = add_loop(builder.subject().root(), i, 4);
        auto& rows = add_loop(outer.root(), j, 16);
        auto& columns = add_loop(rows.root(), k, 8);
        loop = &outer;
        auto& block = builder.add_block(columns.root());
        read = &builder.add_access(block, "L");
        auto& assign = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(block, *read, assign, "_in", {j, k}, local);
        auto index = symbolic::
            add(symbolic::add(symbolic::mul(symbolic::integer(128), i), symbolic::mul(symbolic::integer(8), j)), k);
        builder.add_computational_memlet(block, assign, "_out", builder.add_access(block, "out"), {index}, pointer);
    }
};

} // namespace

TEST(LocalStorageTest, StagesAnArrayOfTheProgram) {
    LocalArray program;
    analysis::AnalysisManager am(program.builder.subject());
    transformations::LocalStorage stage(*program.loop, *program.read);
    ASSERT_TRUE(stage.can_be_applied(program.builder, am));
    stage.apply(program.builder, am);

    auto& sdfg = program.builder.subject();
    EXPECT_EQ(sdfg.type(stage.local_container()).print(), program.local.print());
    // The copy into the buffer runs before the loop.
    auto& copy = dynamic_cast<structured_control_flow::Block&>(sdfg.root().at(0));
    std::set<std::string> copied;
    for (auto* access : copy.dataflow().data_nodes()) {
        copied.insert(access->data());
    }
    EXPECT_EQ(copied, (std::set<std::string>{"L", stage.local_container()}));
    EXPECT_NO_THROW(sdfg.validate());
}

TEST(LocalStorageTest, StagesInTheStorageTheTargetChooses) {
    LocalArray program;
    analysis::AnalysisManager am(program.builder.subject());
    types::StorageType chosen("Scratch");
    transformations::LocalStorage stage(*program.loop, *program.read, false, false, false, chosen);
    ASSERT_TRUE(stage.can_be_applied(program.builder, am));
    stage.apply(program.builder, am);
    EXPECT_EQ(program.builder.subject().type(stage.local_container()).storage_type(), chosen);

    nlohmann::json description;
    stage.to_json(description);
    EXPECT_EQ(description["parameters"]["storage"]["value"], "Scratch");
}

namespace {

const std::string PADDED_SCHEDULE = "LS_PADDED";
const types::StorageType PADDED_LOCAL("LS_PADDED_LOCAL");

/// Stages tiles privately in rows of whole vectors of 4 elements that start writes at a vector boundary, with a row
/// of slack.
class PaddingTarget : public tiles::TileTarget {
public:
    std::optional<tiles::AxisSchedule> classify(const structured_control_flow::ScheduleType&) const override {
        return std::nullopt;
    }
    tiles::Space space(tiles::Level) const override {
        return tiles::Space::Global;
    }
    bool supports_cooperative_staging(const structured_control_flow::ScheduleType&) const override {
        return false;
    }
    types::StorageType storage_type(tiles::Space) const override {
        return PADDED_LOCAL;
    }
    unsigned lane_width() const override {
        return 1;
    }
    data_flow::ImplementationType implementation_type() const override {
        return data_flow::ImplementationType{"LS_PADDED"};
    }
    Padding padding(
        const types::StorageType& storage,
        const std::vector<int64_t>& extents,
        const std::vector<symbolic::Expression>& origin,
        const std::optional<std::vector<int64_t>>& first_write,
        bool neighbors
    ) const override {
        if (storage != PADDED_LOCAL || extents.size() != 2 || !first_write || !neighbors) {
            return {};
        }
        int64_t before = (4 - (*first_write)[1] % 4) % 4;
        return {{0, before}, {1, (before + extents[1] + 3) / 4 * 4 - before - extents[1]}};
    }
};

} // namespace

TEST(LocalStorageTest, PadsATileAsItsTargetAsks) {
    // map(LS_PADDED) { for t < 4: for i < 6: for j < 6: A[i + 1][j + 1] = A[i + 1][j] } over rows of 8: staged around
    // the time loop, A's tile (rows 1..6, columns 0..6) starts its writes at column 1, which the target aligns to 4.
    tiles::TileTargetRegistry::instance().register_target(PADDED_SCHEDULE, std::make_shared<PaddingTarget>());
    builder::StructuredSDFGBuilder builder("padded", FunctionType_CPU);
    types::Scalar f(types::PrimitiveType::Float);
    types::Pointer pointer(f);
    builder.add_container("A", pointer, true);
    for (auto name : {"b", "t", "i", "j"}) {
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
    }
    auto add_loop = [&](structured_control_flow::Sequence& parent, const char* name, int64_t extent, bool map) {
        auto v = symbolic::symbol(name);
        auto condition = symbolic::Lt(v, symbolic::integer(extent));
        auto update = symbolic::add(v, symbolic::one());
        if (map) {
            return static_cast<structured_control_flow::StructuredLoop*>(&builder.add_map(
                parent,
                v,
                condition,
                symbolic::zero(),
                update,
                structured_control_flow::
                    ScheduleType(PADDED_SCHEDULE, structured_control_flow::ScheduleTypeCategory::Offloader)
            ));
        }
        return static_cast<
            structured_control_flow::StructuredLoop*>(&builder.add_for(parent, v, condition, symbolic::zero(), update));
    };
    auto* block_loop = add_loop(builder.subject().root(), "b", 1, true);
    auto* time = add_loop(block_loop->root(), "t", 4, false);
    auto* rows = add_loop(time->root(), "i", 6, false);
    auto* columns = add_loop(rows->root(), "j", 6, false);
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto at = [&](const symbolic::Expression& column) {
        return symbolic::add(symbolic::mul(symbolic::integer(8), symbolic::add(i, symbolic::one())), column);
    };
    auto& block = builder.add_block(columns->root());
    auto& read = builder.add_access(block, "A");
    auto& write = builder.add_access(block, "A");
    auto& assign = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(block, read, assign, "_in", {at(j)}, pointer);
    auto& stored =
        builder.add_computational_memlet(block, assign, "_out", write, {at(symbolic::add(j, symbolic::one()))}, pointer);

    analysis::AnalysisManager analysis_manager(builder.subject());
    transformations::LocalStorage local(*time, read, false, false, false, PADDED_LOCAL);
    ASSERT_TRUE(local.can_be_applied(builder, analysis_manager));
    local.apply(builder, analysis_manager);

    // Rows of 4 + 7 + 1 = 12 elements, column 1 at element 4, and a row of slack.
    std::string buffer;
    for (auto& name : builder.subject().containers()) {
        if (name.starts_with("__daisy_local_storage_A")) {
            buffer = name;
        }
    }
    ASSERT_FALSE(buffer.empty());
    auto* outer = dynamic_cast<const types::Array*>(&builder.subject().type(buffer));
    ASSERT_NE(outer, nullptr);
    auto* inner = dynamic_cast<const types::Array*>(&outer->element_type());
    ASSERT_NE(inner, nullptr);
    EXPECT_TRUE(symbolic::eq(outer->num_elements(), symbolic::integer(7)));
    EXPECT_TRUE(symbolic::eq(inner->num_elements(), symbolic::integer(12)));
    EXPECT_EQ(write.data(), buffer);
    ASSERT_EQ(stored.subset().size(), 2u);
    EXPECT_TRUE(symbolic::eq(stored.subset()[0], i));
    EXPECT_TRUE(
        symbolic::eq(symbolic::expand(stored.subset()[1]), symbolic::expand(symbolic::add(j, symbolic::integer(4))))
    );
    // The copies place the tile at the same elements.
    bool copied = false;
    for (size_t k = 0; k < block_loop->root().size(); ++k) {
        auto* copy_block = dynamic_cast<structured_control_flow::Block*>(&block_loop->root().at(k));
        for (auto* node :
             copy_block ? copy_block->dataflow().library_nodes() : std::unordered_set<data_flow::LibraryNode*>{}) {
            if (auto* copy = dynamic_cast<tiles::TileCopyNode*>(node)) {
                copied = true;
                EXPECT_TRUE(symbolic::eq(copy->plan().dst.offset(), symbolic::integer(3)));
                EXPECT_TRUE(symbolic::eq(copy->plan().dst.get_stride(0), symbolic::integer(12)));
            }
        }
    }
    EXPECT_TRUE(copied);
}
