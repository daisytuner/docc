#pragma once

#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include <sdfg/analysis/analysis.h>
#include <sdfg/structured_control_flow/map.h>

#include "docc/target/axelera/codegen/datapath.h"

namespace docc::target::axelera::analysis {

struct StencilSource {
    int64_t row_length;
    int64_t first_row;
    int64_t last_row;
    int64_t first_column;
    int64_t last_column;
    /// Elements per step of each axis outside the rows, whole rows each.
    std::vector<int64_t> planes = {};
};

struct StencilInput {
    int64_t row;
    int64_t column;
};

/// A rectangular neighborhood whose shifted lanes become aligned streams through tile-local transposes.
struct StencilPlan {
    codegen::DatapathPlan datapath;
    int64_t rows;
    int64_t columns;
    int64_t output_offset;
    int64_t tile_rows;
    int64_t tile_columns;
    bool transposed = false;
    bool compact = false;
    std::map<std::string, StencilSource> sources;
    std::vector<StencilInput> inputs;
    /// The innermost map, whose body computes one element.
    structured_control_flow::Map* innermost = nullptr;
    /// Iterations of each axis outside the rows, outermost first: the planes of rows, each tiled on its own.
    std::vector<int64_t> outer;
    /// Output elements per step of each outer axis.
    std::vector<int64_t> output_planes;

    int64_t planes() const {
        int64_t count = 1;
        for (auto extent : outer) {
            count *= extent;
        }
        return count;
    }

    /// Tiles along the rows and columns; the last of each may be ragged, its copies clipped (see TileGuard).
    int64_t row_tiles() const {
        return (rows + tile_rows - 1) / tile_rows;
    }
    int64_t column_tiles() const {
        return (columns + tile_columns - 1) / tile_columns;
    }
};

/// A rectangle of a row-major array: its first row and column, and how many of each.
struct ArrayRegion {
    int64_t row = 0;
    int64_t rows = 0;
    int64_t column = 0;
    int64_t columns = 0;

    bool empty() const {
        return rows == 0 || columns == 0;
    }
};

/**
 * @brief An array a stencil reads or writes where its program stages it in L1 (see tiles::tile_stencil).
 *
 * Its row r, column x is at row r, lane `left + x` of the L1 array, `stride` lanes a row.
 */
struct ResidentArray {
    int64_t row_length = 0;
    int64_t left = 0;
    int64_t stride = 0;
    int64_t rows = 0;
    /// What the stencils read, copied in before the loop; empty if they only write it.
    ArrayRegion read;
    /// What they write, copied out after the loop; empty if they only read it.
    ArrayRegion written;
    /// Columns past the written rectangle up to the row's end that a write of whole PWORDs also reaches: it keeps them.
    int64_t kept_columns = 0;
    /// Whether the tiles write only the rectangle's elements, through exact copies: its rows are no whole PWORDs, or
    /// it starts inside one.
    bool exact = false;
};

} // namespace docc::target::axelera::analysis
