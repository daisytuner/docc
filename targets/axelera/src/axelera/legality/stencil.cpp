#include "docc/target/axelera/legality/stencil.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <sdfg/analysis/users.h>
#include <sdfg/data_flow/library_node.h>
#include <sdfg/parallelization/analysis/parallel_patterns.h>
#include <sdfg/symbolic/polynomials.h>
#include <sdfg/visitor/for_each.h>
#include <set>

#include "docc/target/axelera/analysis/container_elements.h"
#include "docc/target/axelera/analysis/core_plan.h"
#include "docc/target/axelera/analysis/programs.h"
#include "docc/target/axelera/legality/legality.h"
#include "docc/target/axelera/plugin.h"

namespace docc::target::axelera::legality {

using namespace sdfg;

std::string stencil_obstacle(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& manager,
    structured_control_flow::Map& map,
    analysis::StencilPlan& result
) {
    auto& pattern = manager.get<parallelization::ParallelPatterns>().stencil(map);
    if (!pattern || pattern->axes.empty() || pattern->outputs.size() != 1) {
        return "it is not a neighborhood of one output";
    }
    // The innermost axis runs along the columns, the one around it along the rows; axes further out iterate whole
    // planes of rows, and a one-dimensional domain is a single row.
    auto& axes = pattern->axes;
    auto* column_axis = axes.back();
    auto* row_axis = axes.size() >= 2 ? axes[axes.size() - 2] : nullptr;
    std::vector<const structured_control_flow::Map*>
        outer_axes(axes.begin(), axes.end() - std::min<size_t>(axes.size(), 2));
    auto rows = row_axis ? sdfg::symbolic::constant(row_axis->num_iterations()) : std::optional<int64_t>(1);
    auto columns = sdfg::symbolic::constant(column_axis->num_iterations());
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    if (!rows || !columns || *rows <= 0 || *columns <= 0) {
        return "its rows and columns are not positive constants";
    }
    sdfg::symbolic::ExpressionMapping origin;
    std::vector<int64_t> outer;
    for (auto* axis : axes) {
        auto init = sdfg::symbolic::constant(axis->init());
        auto count = sdfg::symbolic::constant(axis->num_iterations());
        if (!init || !count || *count <= 0 || !sdfg::symbolic::eq(axis->stride(), sdfg::symbolic::one())) {
            return "its loop over " + axis->indvar()->get_name() + " does not take a fixed number of unit steps";
        }
        origin[axis->indvar()] = sdfg::symbolic::integer(*init);
        if (axis != column_axis && axis != row_axis) {
            outer.push_back(*count);
        }
    }
    // The neighborhood only chooses how to move data; that the iterations may run in any order is proven on the SCoP,
    // as for every other schedule.
    if (auto obstacle = independence_obstacle(sdfg, manager, map, axes.size()); !obstacle.empty()) {
        return obstacle;
    }

    auto& target = arch(manager.options());
    // The tile multiplexes the neighborhood through one IFD, rather than assigning each neighbor its own IFD.
    auto& innermost = const_cast<structured_control_flow::Map&>(*column_axis);
    auto datapath = codegen::plan_datapath(sdfg, innermost.root(), target, "", std::numeric_limits<size_t>::max());
    if (datapath.output->element != types::PrimitiveType::Float) {
        return "its output is not Float32";
    }
    // A program that stages the output in L1, such as a time loop's block that keeps its arrays there, runs the
    // stencil on its staged arrays (see tiles::tile_stencil).
    bool staged = sdfg.type(datapath.output->container).storage_type() == StorageType_L1();
    if (auto recorded = analysis::recorded_plan(sdfg);
        !staged && recorded && std::ranges::any_of(recorded->programs, [&](const auto& program) {
            return program.outputs.contains(datapath.output->container) &&
                   program.outputs != std::set<std::string>{datapath.output->container};
        })) {
        // Fusing a stencil with a following program needs a joint halo/residency plan, not this isolated schedule.
        return "the plan fuses it with other steps";
    }
    // A stream at the origin's element plus a unit step per column, a row stride per row and a whole number of rows
    // per plane. A single row has no stride; its row is as long as it reads.
    struct Geometry {
        int64_t stride;
        int64_t base;
        std::vector<int64_t> planes;
    };
    auto geometry = [&](const codegen::DatapathStream& stream) -> std::optional<Geometry> {
        auto at_origin = sdfg::symbolic::subs(stream.index, origin);
        auto base = sdfg::symbolic::constant(at_origin);
        if (!base || *base < 0) {
            return std::nullopt;
        }
        auto coefficient = [&](const structured_control_flow::Map* axis) {
            return sdfg::symbolic::constant(sdfg::symbolic::affine_decomposition(stream.index, axis->indvar(), true).coeff);
        };
        Geometry result{0, *base, {}};
        sdfg::symbolic::Expression rebuilt = sdfg::symbolic::integer(*base);
        for (auto* axis : axes) {
            auto factor = coefficient(axis);
            if (!factor || (axis == column_axis && *factor != 1) || (axis != column_axis && *factor <= 0)) {
                return std::nullopt;
            }
            rebuilt = sdfg::symbolic::add(
                rebuilt,
                sdfg::symbolic::mul(sdfg::symbolic::integer(*factor), sdfg::symbolic::sub(axis->indvar(), origin.at(axis->indvar())))
            );
            if (axis == row_axis) {
                result.stride = *factor;
            } else if (axis != column_axis) {
                result.planes.push_back(*factor);
            }
        }
        if (!sdfg::symbolic::eq(stream.index, sdfg::symbolic::expand(rebuilt))) {
            return std::nullopt;
        }
        if (!row_axis) {
            result.stride = *base + *columns;
        }
        for (auto plane : result.planes) {
            if (plane % result.stride != 0) {
                return std::nullopt;
            }
        }
        return result;
    };
    // A single row whose streams all start at whole PWORDs is an ordinary datapath; a neighborhood needs realignment.
    auto aligned = [&](const codegen::DatapathStream& stream) {
        auto base = sdfg::symbolic::constant(sdfg::symbolic::subs(stream.index, origin));
        return base && *base % lanes == 0;
    };
    if (!row_axis && aligned(*datapath.output) && std::ranges::all_of(datapath.inputs, aligned)) {
        return "it is a single row of aligned streams, an ordinary datapath";
    }
    auto output = geometry(*datapath.output);
    if (!output || output->base % output->stride + *columns > output->stride) {
        return "its output is not a rectangle of rows";
    }
    analysis::StencilPlan plan{
        .datapath = std::move(datapath), .rows = *rows, .columns = *columns, .output_offset = output->base
    };
    plan.innermost = &innermost;
    plan.outer = outer;
    plan.output_planes = output->planes;
    plan.compact = output->stride % lanes || output->base % lanes ||
                   std::ranges::any_of(output->planes, [&](int64_t plane) {
                       return plane % lanes != 0;
                   });
    // A single row reads as far as its furthest neighbor, the same row length for every read of a container.
    std::map<std::string, int64_t> single_row;
    if (!row_axis) {
        for (auto& input : plan.datapath.inputs) {
            if (auto location = geometry(input)) {
                single_row[input.container] = std::max(single_row[input.container], location->stride);
            }
        }
    }
    for (auto& input : plan.datapath.inputs) {
        auto location = geometry(input);
        if (!location || input.element != types::PrimitiveType::Float) {
            return "it reads " + input.container + " other than as a Float32 rectangle of rows";
        }
        // An update in place (`x[:, 1:] -= ...`) may read the element each iteration writes, and no other.
        if (input.container == plan.datapath.output->container &&
            (location->base != output->base || location->stride != output->stride ||
             location->planes != output->planes)) {
            return "it updates " + input.container + " in place but reads other elements of it";
        }
        if (!row_axis) {
            location->stride = single_row.at(input.container);
        }
        auto stride = location->stride;
        auto base = location->base;
        plan.compact |= stride % lanes != 0 || std::ranges::any_of(location->planes, [&](int64_t plane) {
                            return plane % lanes != 0;
                        });
        auto row = base / stride;
        auto column = base % stride;
        if (column + *columns > stride) {
            return "its reads of " + input.container + " cross the end of a row";
        }
        plan.inputs.push_back({row, column});
        plan.transposed |= column % lanes != 0;
        auto it =
            plan.sources.try_emplace(input.container, analysis::StencilSource{stride, row, row, column, column}).first;
        auto& source = it->second;
        if (it->second.planes.empty()) {
            source.planes = location->planes;
        }
        if (source.row_length != stride || source.planes != location->planes) {
            return "it reads " + input.container + " with different row lengths";
        }
        source.first_row = std::min(source.first_row, row);
        source.last_row = std::max(source.last_row, row);
        source.first_column = std::min(source.first_column, column);
        source.last_column = std::max(source.last_column, column);
    }
    for (auto& [name, source] : plan.sources) {
        if (plan.compact) {
            continue;
        }
        source.first_column = source.first_column / lanes * lanes;
        source.last_column = (source.last_column + lanes - 1) / lanes * lanes;
    }
    auto workspace = [&](int64_t r, int64_t c) {
        int64_t elements = (static_cast<int64_t>(plan.inputs.size()) + (plan.transposed ? 2 : 1)) * r * c;
        int64_t transpose = 0;
        for (auto& [name, source] : plan.sources) {
            auto width = c + source.last_column - source.first_column;
            width = (width + lanes - 1) / lanes * lanes;
            if (plan.transposed) {
                transpose = std::max(transpose, r * width);
            }
        }
        return static_cast<int64_t>(sizeof(float)) * (elements + transpose);
    };
    // The arrays a program stages share L1 with the workspace.
    int64_t budget = target.l1_bytes() / 2;
    if (staged) {
        std::set<std::string> arrays{plan.datapath.output->container};
        for (auto& [name, source] : plan.sources) {
            arrays.insert(name);
        }
        for (auto& name : arrays) {
            if (auto bytes = analysis::container_elements(sdfg, manager, name)) {
                budget -= *bytes * static_cast<int64_t>(sizeof(float));
            }
        }
    }
    // Tiles are whole PWORDs in L1; the last along each axis may be ragged, its global copies clipped.
    int64_t best_tiles = std::numeric_limits<int64_t>::max();
    int64_t best_area = std::numeric_limits<int64_t>::max();
    for (int64_t c = (*columns + lanes - 1) / lanes * lanes; c >= lanes; c -= lanes) {
        for (int64_t r = (*rows + lanes - 1) / lanes * lanes; r >= lanes; r -= lanes) {
            if (plan.transposed && static_cast<int64_t>(plan.inputs.size()) * (r / lanes) > IFD_ODR_MAX_INNER_STRIDE) {
                continue;
            }
            // Stacked neighbors are a tile's rows apart, which the IFD steps between.
            if (!plan.transposed && plan.inputs.size() > 1 && r > IFD_ODR_MAX_OUTER_STRIDE) {
                continue;
            }
            auto bytes = workspace(r, c);
            // Unlike a two-stream datapath, the neighborhood has several explicit tiles. Reserve half L1 for
            // alto's transpose scratch and constants.
            if (bytes > budget) {
                continue;
            }
            auto down = (*rows + r - 1) / r;
            auto across = (*columns + c - 1) / c;
            auto tiles = down * across;
            // Fewest tiles, then the least computed beyond the domain.
            auto area = down * r * across * c;
            if (tiles < best_tiles || (tiles == best_tiles && area < best_area)) {
                best_tiles = tiles;
                best_area = area;
                plan.tile_rows = r;
                plan.tile_columns = c;
            }
        }
    }
    if (best_tiles == std::numeric_limits<int64_t>::max()) {
        return "no tile of its neighborhood fits half of L1";
    }
    result = std::move(plan);
    return "";
}

std::string
stencil_obstacle(StructuredSDFG& sdfg, sdfg::analysis::AnalysisManager& manager, structured_control_flow::Map& map) {
    analysis::StencilPlan plan;
    return stencil_obstacle(sdfg, manager, map, plan);
}

} // namespace docc::target::axelera::legality
