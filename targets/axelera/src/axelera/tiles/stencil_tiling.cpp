#include "docc/target/axelera/tiles/stencil_tiling.h"

#include <algorithm>
#include <map>
#include <nlohmann/json.hpp>

#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/types/array.h>
#include <sdfg/visitor/for_each.h>

#include "docc/target/axelera/plugin.h"
#include "docc/target/axelera/transformations/axelera_transform.h"

namespace docc::target::axelera::tiles {

void tile_stencil(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& manager,
    structured_control_flow::Map& map,
    const analysis::StencilPlan& plan
) {
    using math::tensor::TensorLayout;
    auto& sdfg = builder.subject();
    auto r = plan.tile_rows;
    auto c = plan.tile_columns;
    auto work_rows = plan.transposed ? c : r;
    auto work_lanes = plan.transposed ? r : c;
    auto n = static_cast<int64_t>(plan.inputs.size());
    types::Scalar scalar(types::PrimitiveType::Float);
    types::Pointer pointer(scalar);
    auto integer = symbolic::integer;
    auto counter = [&](const std::string& suffix) {
        auto name = builder.find_new_name("_stencil_" + suffix);
        builder.add_container(name, types::Scalar(types::PrimitiveType::Int64));
        return symbolic::symbol(name);
    };
    auto buffer = [&](const std::string& suffix, int64_t rows, int64_t columns) {
        auto name = builder.find_new_name("_stencil_" + suffix);
        types::Array type(types::Array(scalar, integer(columns)), integer(rows));
        type.storage_type(StorageType_L1());
        builder.add_container(name, type);
        return name;
    };
    auto add_map = [&](structured_control_flow::Sequence& parent,
                       const std::string& suffix,
                       int64_t count) -> structured_control_flow::Map& {
        auto i = counter(suffix);
        return builder.add_map(
            parent,
            i,
            symbolic::Lt(i, integer(count)),
            symbolic::zero(),
            symbolic::add(i, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
    };
    auto schedule = ScheduleType_Axelera::create(Level::Core, 1);
    schedule.set_property("stencil", "halo-transpose");
    schedule.set_property("tile_rows", std::to_string(r));
    schedule.set_property("tile_columns", std::to_string(c));
    schedule.set_property("tiles", std::to_string(plan.planes() * plan.row_tiles() * plan.column_tiles()));
    schedule.set_property("workspace_bytes", std::to_string(plan.workspace_bytes));
    auto core = counter("core");
    auto& parent = static_cast<structured_control_flow::Sequence&>(*map.get_parent());
    auto& program = builder.add_map_before(
        parent,
        map,
        core,
        symbolic::Lt(core, symbolic::one()),
        symbolic::zero(),
        symbolic::add(core, symbolic::one()),
        schedule
    );
    if (plan.preserve_output) {
        // Argument outputs use separate device pools: the output starts as a copy of the caller's values, once at the
        // start of the module (see the code generator's initialized outputs), and every write, this stencil's
        // interior or another step's, then lands on it in program order.
        auto& output = plan.datapath.output->container;
        auto saved = nlohmann::json{{"sources", nlohmann::json::object()}, {"initialized", nlohmann::json::array()}};
        if (auto found = sdfg.metadata().find(ARGUMENT_SNAPSHOTS); found != sdfg.metadata().end()) {
            saved = nlohmann::json::parse(found->second);
        }
        bool initialized = std::ranges::any_of(saved.at("initialized"), [&](auto& name) {
            return name.template get<std::string>() == output;
        });
        if (!initialized) {
            auto snapshot = builder.find_new_name("_stencil_initial_output");
            builder.add_container(snapshot, sdfg.type(output));
            saved.at("sources")[snapshot] = output;
            saved.at("initialized").push_back(output);
            sdfg.add_metadata(ARGUMENT_SNAPSHOTS, saved.dump());
        }
    }
    // Each plane of rows outside the innermost two axes is staged on its own.
    auto* tiles_parent = &program.root();
    std::vector<symbolic::Symbol> planes;
    for (auto extent : plan.outer) {
        auto z = counter("plane");
        auto& loop = builder.add_for(
            *tiles_parent, z, symbolic::Lt(z, integer(extent)), symbolic::zero(), symbolic::add(z, symbolic::one())
        );
        planes.push_back(z);
        tiles_parent = &loop.root();
    }
    auto plane_offset = [&](const std::vector<int64_t>& strides) {
        symbolic::Expression offset = symbolic::zero();
        for (size_t k = 0; k < planes.size(); ++k) {
            offset = symbolic::add(offset, symbolic::mul(integer(strides[k]), planes[k]));
        }
        return offset;
    };
    auto ty = counter("ty");
    auto tx = counter("tx");
    auto& rows = builder.add_for(
        *tiles_parent,
        ty,
        symbolic::Lt(ty, integer(plan.row_tiles())),
        symbolic::zero(),
        symbolic::add(ty, symbolic::one())
    );
    auto& columns = builder.add_for(
        rows.root(),
        tx,
        symbolic::Lt(tx, integer(plan.column_tiles())),
        symbolic::zero(),
        symbolic::add(tx, symbolic::one())
    );
    auto& body = columns.root();

    auto copy = [&](const std::string& source,
                    const std::string& target,
                    const TensorLayout& source_layout,
                    const TensorLayout& target_layout,
                    sdfg::tiles::CopyDirection direction,
                    sdfg::tiles::TileGuard guard = {}) {
        auto& block = builder.add_block(body);
        bool in = direction == sdfg::tiles::CopyDirection::In;
        sdfg::tiles::TiledCopy plan{in ? source_layout : target_layout, in ? target_layout : source_layout};
        auto& node = builder.add_library_node<sdfg::tiles::TileCopyNode>(
            block,
            map.debug_info(),
            data_flow::ImplementationType(ImplementationType_Axelera),
            plan,
            direction,
            sizeof(float),
            std::move(guard)
        );
        auto& x = builder.add_access(block, source);
        auto& y = builder.add_access(block, target);
        builder.add_computational_memlet(block, x, node, "_src", {}, pointer);
        builder.add_computational_memlet(block, y, node, "_dst", {}, pointer);
    };
    auto transpose = [&](const std::string& source,
                         const std::string& target,
                         int64_t target_rows,
                         int64_t target_columns,
                         int64_t source_stride,
                         int64_t source_offset = 0) {
        auto& block = builder.add_block(body);
        TensorLayout
            x({integer(target_rows), integer(target_columns)},
              {symbolic::one(), integer(source_stride)},
              integer(source_offset));
        TensorLayout y({integer(target_rows), integer(target_columns)});
        auto& node = builder.add_library_node<math::tensor::TensorCopyNode>(
            block, map.debug_info(), x, y, data_flow::ImplementationType(ImplementationType_Axelera)
        );
        auto& input = builder.add_access(block, source);
        auto& output = builder.add_access(block, target);
        builder.add_computational_memlet(block, input, node, "X", {}, pointer);
        builder.add_computational_memlet(block, output, node, "Y", {}, pointer);
    };
    // The global copies of the last tiles along an axis stop at the domain's end if it is not whole tiles: a guard
    // per axis whose last tile would cross @p limit elements from the copy's origin, at the tile's offset `size * t`.
    auto guard = [&](int64_t window_rows, int64_t window_columns, int64_t rows_limit, int64_t columns_limit) {
        sdfg::tiles::TileGuard result;
        result.tile_sizes = {integer(window_rows), integer(window_columns)};
        if ((plan.row_tiles() - 1) * r + window_rows > rows_limit) {
            result.dims.push_back({0, symbolic::mul(integer(r), ty), integer(rows_limit - 1)});
        }
        if ((plan.column_tiles() - 1) * c + window_columns > columns_limit) {
            result.dims.push_back({1, symbolic::mul(integer(c), tx), integer(columns_limit - 1)});
        }
        return result;
    };
    auto schedule_tile = [&](structured_control_flow::Map& rows, const std::string& order = "") {
        manager.invalidate_all();
        transformations::schedule_datapath(builder, manager, rows, 1);
        auto schedule = rows.schedule_type();
        schedule.set_property("whole_tile", "true");
        if (!order.empty()) {
            schedule.set_property("input_order", order);
        }
        builder.update_schedule_type(rows, schedule);
    };
    std::map<std::string, std::string> staged;
    int64_t transpose_width = 0;
    for (auto& [container, source] : plan.sources) {
        auto extent = c + source.last_column - source.first_column;
        auto width = (extent + 63) / 64 * 64;
        auto height = r + source.last_row - source.first_row;
        auto local = buffer("source", height, width);
        staged.emplace(container, local);
        transpose_width = std::max(transpose_width, width);
        auto offset = symbolic::
            add(plane_offset(source.planes),
                symbolic::
                    add(symbolic::
                            mul(integer(source.row_length),
                                symbolic::add(integer(source.first_row), symbolic::mul(integer(r), ty))),
                        symbolic::add(integer(source.first_column), symbolic::mul(integer(c), tx))));
        copy(
            container,
            local,
            TensorLayout({integer(height), integer(extent)}, {integer(source.row_length), symbolic::one()}, offset),
            TensorLayout({integer(height), integer(extent)}, {integer(width), symbolic::one()}),
            sdfg::tiles::CopyDirection::In,
            guard(height, extent, plan.read_rows(source), plan.read_columns(source))
        );
    }
    auto packed = plan.transposed ? buffer("packed", work_rows, n * work_lanes)
                                  : buffer("packed", n * work_rows, work_lanes);
    auto result = buffer("result", r, c);
    auto computed = plan.transposed ? buffer("computed", work_rows, work_lanes) : result;
    auto transposed = plan.transposed ? buffer("transposed", transpose_width, r) : std::string{};
    std::optional<std::pair<std::string, int64_t>> last_transpose;
    for (size_t k = 0; k < plan.inputs.size(); ++k) {
        auto& input = plan.datapath.inputs[k];
        auto& position = plan.inputs[k];
        auto& source = plan.sources.at(input.container);
        auto local = staged.at(input.container);
        auto row = position.row - source.first_row;
        auto column = position.column - source.first_column;
        auto width = (c + source.last_column - source.first_column + 63) / 64 * 64;
        if (!plan.transposed) {
            copy(
                local,
                packed,
                TensorLayout({integer(r), integer(c)}, {integer(width), symbolic::one()}, integer(row * width + column)),
                TensorLayout({integer(r), integer(c)}, {integer(c), symbolic::one()}, integer(k * r * c)),
                sdfg::tiles::CopyDirection::In
            );
            continue;
        }
        auto key = std::pair(input.container, row);
        if (last_transpose != key) {
            transpose(local, transposed, width, r, width, row * width);
            last_transpose = key;
        }
        auto& packing_rows = add_map(body, "pack_row", c);
        auto& lanes = add_map(packing_rows.root(), "pack_lane", r);
        auto& block = builder.add_block(lanes.root());
        auto& input_node = builder.add_access(block, transposed);
        auto& output_node = builder.add_access(block, packed);
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(
            block,
            input_node,
            tasklet,
            "_in",
            {symbolic::add(integer(column), packing_rows.indvar()), lanes.indvar()},
            sdfg.type(transposed)
        );
        builder.add_computational_memlet(
            block,
            tasklet,
            "_out",
            output_node,
            {packing_rows.indvar(), symbolic::add(integer(k * r), lanes.indvar())},
            sdfg.type(packed)
        );
        schedule_tile(packing_rows);
    }

    auto& compute_rows = add_map(body, "row", work_rows);
    auto& compute_lanes = add_map(compute_rows.root(), "lane", work_lanes);
    auto& original_body = plan.innermost->root();
    struct Read {
        data_flow::Memlet* edge;
        size_t input;
    };
    std::vector<Read> reads;
    std::vector<data_flow::Memlet*> writes;
    visitor::for_each_block(original_body, [&](structured_control_flow::Block& block) {
        for (auto& edge : block.dataflow().edges()) {
            auto* source = dynamic_cast<data_flow::AccessNode*>(&edge.src());
            if (source && !dynamic_cast<data_flow::ConstantNode*>(source) && plan.sources.contains(source->data())) {
                auto strides = codegen::element_strides(sdfg.type(source->data()));
                symbolic::Expression index = symbolic::zero();
                for (size_t d = 0; d < strides.size(); ++d) {
                    index = symbolic::add(index, symbolic::mul(integer(strides[d]), edge.subset().at(d)));
                }
                auto it = std::ranges::find_if(plan.datapath.inputs, [&](const auto& input) {
                    return source->data() == input.container && symbolic::eq(symbolic::expand(index), input.index);
                });
                if (it == plan.datapath.inputs.end()) {
                    throw std::
                        runtime_error("Axelera stencil realization: an input no longer matches the neighborhood plan");
                }
                reads.push_back({&edge, static_cast<size_t>(it - plan.datapath.inputs.begin())});
            }
            auto* target = dynamic_cast<data_flow::AccessNode*>(&edge.dst());
            if (target && target->data() == plan.datapath.output->container) {
                writes.push_back(&edge);
            }
        }
    });
    for (auto& read : reads) {
        static_cast<data_flow::AccessNode&>(read.edge->src()).data(packed);
        read.edge->set_base_type(sdfg.type(packed));
        read.edge->set_subset(
            plan.transposed
                ? data_flow::
                      Subset{compute_rows.indvar(), symbolic::add(integer(read.input * work_lanes), compute_lanes.indvar())}
                : data_flow::Subset{
                      symbolic::add(integer(read.input * work_rows), compute_rows.indvar()), compute_lanes.indvar()
                  }
        );
    }
    for (auto* write : writes) {
        static_cast<data_flow::AccessNode&>(write->dst()).data(computed);
        write->set_base_type(sdfg.type(computed));
        write->set_subset({compute_rows.indvar(), compute_lanes.indvar()});
    }
    builder.move_children(original_body, compute_lanes.root());
    schedule_tile(compute_rows, plan.transposed ? "interleaved" : "stacked");
    if (plan.transposed) {
        transpose(computed, result, r, c, r);
    }
    auto offset = symbolic::add(
        plane_offset(plan.output_planes),
        symbolic::
            add(integer(plan.output_offset),
                symbolic::add(symbolic::mul(integer(r * plan.output_row_length), ty), symbolic::mul(integer(c), tx)))
    );
    copy(
        result,
        plan.datapath.output->container,
        TensorLayout({integer(r), integer(c)}),
        TensorLayout({integer(r), integer(c)}, {integer(plan.output_row_length), symbolic::one()}, offset),
        sdfg::tiles::CopyDirection::Out,
        guard(r, c, plan.rows, plan.columns)
    );
    builder.remove_child(parent, parent.index(map));
    manager.invalidate_all();
}

} // namespace docc::target::axelera::tiles
