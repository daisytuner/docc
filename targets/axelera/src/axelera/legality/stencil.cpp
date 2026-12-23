#include "docc/target/axelera/legality/stencil.h"

#include <algorithm>
#include <limits>
#include <sdfg/analysis/users.h>
#include <sdfg/data_flow/library_node.h>
#include <sdfg/parallelization/analysis/parallel_patterns.h>
#include <sdfg/symbolic/polynomials.h>
#include <sdfg/visitor/for_each.h>
#include <set>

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
    // Stencils over more than two axes stage planes in a program that has so far lost the device (heat_3d); they keep
    // the ordinary datapath diagnostics until that is understood.
    if (pattern->axes.size() > 2) {
        return "its neighborhood spans more than two axes";
    }
    // The innermost axis runs along the columns, the one around it along the rows; axes further out iterate whole
    // planes of rows, and a one-dimensional domain is a single row.
    auto& axes = pattern->axes;
    auto* column_axis = axes.back();
    auto* row_axis = axes.size() >= 2 ? axes[axes.size() - 2] : nullptr;
    std::vector<const structured_control_flow::Map*>
        outer_axes(axes.begin(), axes.end() - std::min<size_t>(axes.size(), 2));
    auto rows = row_axis ? symbolic::constant(row_axis->num_iterations()) : std::optional<int64_t>(1);
    auto columns = symbolic::constant(column_axis->num_iterations());
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    if (!rows || !columns || *rows <= 0 || *columns <= 0) {
        return "its rows and columns are not positive constants";
    }
    symbolic::ExpressionMapping origin;
    std::vector<int64_t> outer;
    for (auto* axis : axes) {
        auto init = symbolic::constant(axis->init());
        auto count = symbolic::constant(axis->num_iterations());
        if (!init || !count || *count <= 0 || !symbolic::eq(axis->stride(), symbolic::one())) {
            return "its loop over " + axis->indvar()->get_name() + " does not take a fixed number of unit steps";
        }
        origin[axis->indvar()] = symbolic::integer(*init);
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
    if (auto recorded = analysis::recorded_plan(sdfg);
        recorded && std::ranges::any_of(recorded->programs, [&](const auto& program) {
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
        auto at_origin = symbolic::subs(stream.index, origin);
        auto base = symbolic::constant(at_origin);
        if (!base || *base < 0) {
            return std::nullopt;
        }
        auto coefficient = [&](const structured_control_flow::Map* axis) {
            return symbolic::constant(symbolic::affine_decomposition(stream.index, axis->indvar(), true).coeff);
        };
        Geometry result{0, *base, {}};
        symbolic::Expression rebuilt = symbolic::integer(*base);
        for (auto* axis : axes) {
            auto factor = coefficient(axis);
            if (!factor || (axis == column_axis && *factor != 1) || (axis != column_axis && *factor <= 0)) {
                return std::nullopt;
            }
            rebuilt = symbolic::add(
                rebuilt,
                symbolic::mul(symbolic::integer(*factor), symbolic::sub(axis->indvar(), origin.at(axis->indvar())))
            );
            if (axis == row_axis) {
                result.stride = *factor;
            } else if (axis != column_axis) {
                result.planes.push_back(*factor);
            }
        }
        if (!symbolic::eq(stream.index, symbolic::expand(rebuilt))) {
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
        auto base = symbolic::constant(symbolic::subs(stream.index, origin));
        return base && *base % lanes == 0;
    };
    if (!row_axis && aligned(*datapath.output) && std::ranges::all_of(datapath.inputs, aligned)) {
        return "it is a single row of aligned streams, an ordinary datapath";
    }
    auto output = geometry(*datapath.output);
    if (!output || output->base % output->stride + *columns > output->stride) {
        return "its output is not a rectangle of rows";
    }
    int64_t last_plane = 0;
    for (size_t k = 0; k < outer.size(); ++k) {
        last_plane += (outer[k] - 1) * output->planes[k];
    }

    analysis::StencilPlan plan{
        .datapath = std::move(datapath),
        .rows = *rows,
        .columns = *columns,
        .output_row_length = output->stride,
        .output_offset = output->base,
        .output_elements = (output->base / output->stride + *rows) * output->stride + last_plane
    };
    plan.innermost = &innermost;
    plan.outer = outer;
    plan.output_planes = output->planes;
    plan.preserve_output = output->base != 0 || output->stride != *columns || !outer.empty();
    plan.compact = output->stride % lanes || output->base % lanes ||
                   std::ranges::any_of(output->planes, [&](int64_t plane) {
                       return plane % lanes != 0;
                   });
    std::set<const Element*> members;
    visitor::for_each_block(map.root(), [&](structured_control_flow::Block& block) {
        for (auto& node : block.dataflow().nodes()) {
            members.insert(&node);
        }
    });
    // A transient that only this nest writes holds nothing outside it worth keeping (as an in-place update's
    // temporary, `t = x[:, 1:] - ...` before `x[:, 1:] = t`); later reads of its other elements read nothing.
    if (plan.preserve_output && !sdfg.is_argument(plan.datapath.output->container)) {
        auto users = manager.get<sdfg::analysis::Users>().uses(plan.datapath.output->container);
        if (!sdfg.is_transient(plan.datapath.output->container) || std::ranges::any_of(users, [&](auto* user) {
                return user->use() != sdfg::analysis::READ && !members.contains(user->element()) &&
                       !dynamic_cast<const data_flow::LibraryNode*>(user->element());
            })) {
            return "it writes part of " + plan.datapath.output->container + ", whose other elements it must keep";
        }
        plan.preserve_output = false;
    }
    // A single row reads as far as its furthest neighbor, the same row length for every read of a container.
    std::map<std::string, int64_t> single_row;
    if (!row_axis) {
        for (auto& input : plan.datapath.inputs) {
            if (auto location = geometry(input)) {
                single_row[input.container] = std::max(single_row[input.container], location->stride);
            }
        }
    }
    plan.output_in_l2 = sdfg.type(plan.datapath.output->container).storage_type() == StorageType_L2();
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
        source.in_l2 = sdfg.type(input.container).storage_type() == StorageType_L2();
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
            elements += (r + source.last_row - source.first_row) * width;
            if (plan.transposed) {
                transpose = std::max(transpose, r * width);
            }
        }
        return static_cast<int64_t>(sizeof(float)) * (elements + transpose);
    };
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
            auto preservation = plan.preserve_output ? plan.output_elements * static_cast<int64_t>(sizeof(float)) : 0;
            // Compact rows, and the clipped copies of ragged tiles, go through one L1 span of whole PWORDs at a time
            // (see exact_span), the largest of them.
            int64_t realignment = 0;
            if (plan.compact || *rows % r || *columns % c) {
                auto span = [&](int64_t height, int64_t width, int64_t stride) {
                    return (lanes - 1 + (height - 1) * stride + width + lanes - 1) / lanes * lanes *
                           static_cast<int64_t>(sizeof(float));
                };
                realignment = span(r, c, plan.output_row_length);
                for (auto& [name, source] : plan.sources) {
                    realignment = std::
                        max(realignment,
                            span(
                                r + source.last_row - source.first_row,
                                c + source.last_column - source.first_column,
                                source.row_length
                            ));
                }
            }
            if (bytes + preservation + realignment > target.l1_bytes() / 2) {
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
                plan.workspace_bytes = bytes;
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
