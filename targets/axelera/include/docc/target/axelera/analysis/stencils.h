#pragma once

#include <algorithm>
#include <map>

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
    bool in_l2 = false;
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
    int64_t output_row_length;
    int64_t output_offset;
    int64_t output_elements;
    int64_t tile_rows;
    int64_t tile_columns;
    int64_t workspace_bytes;
    bool transposed = false;
    bool output_in_l2 = false;
    bool preserve_output = false;
    bool compact = false;
    std::map<std::string, StencilSource> sources;
    std::vector<StencilInput> inputs;
    /// The innermost map, whose body computes one element.
    structured_control_flow::Map* innermost = nullptr;
    /// Iterations of each axis outside the rows, outermost first: every plane of rows is staged on its own.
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
    /// The rows and columns of @p source one tile stages, with its halo.
    int64_t window_rows(const StencilSource& source) const {
        return tile_rows + source.last_row - source.first_row;
    }
    int64_t window_columns(const StencilSource& source) const {
        return tile_columns + source.last_column - source.first_column;
    }
    /// The rows and columns of @p source all tiles read, from its first row and column on.
    int64_t read_rows(const StencilSource& source) const {
        return rows + source.last_row - source.first_row;
    }
    int64_t read_columns(const StencilSource& source) const {
        return std::min(columns + source.last_column - source.first_column, source.row_length - source.first_column);
    }
};

bool is_stencil(const structured_control_flow::StructuredLoop& loop);


} // namespace docc::target::axelera::analysis
