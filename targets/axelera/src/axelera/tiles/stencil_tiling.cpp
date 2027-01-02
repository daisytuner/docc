#include "docc/target/axelera/tiles/stencil_tiling.h"
#include "docc/target/axelera/analysis/container_elements.h"
#include "docc/target/axelera/analysis/declarations.h"

#include <algorithm>
#include <map>
#include <nlohmann/json.hpp>

#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/types/array.h>
#include <sdfg/visitor/for_each.h>

#include "docc/target/axelera/analysis/programs.h"
#include "docc/target/axelera/legality/unsupported.h"
#include "docc/target/axelera/plugin.h"
#include "docc/target/axelera/transformations/axelera_transform.h"

namespace docc::target::axelera::tiles {

namespace {

using math::tensor::TensorLayout;

/// The L1 arrays a stencil reads and writes where its program stages them (see tile_staged_stencil).
struct Residency {
    const std::map<std::string, analysis::ResidentArray>* arrays;
    /// Per array, its L1 array.
    std::map<std::string, std::string> locals;
    /// Per array a write reaches past its rectangle, the L1 buffer that keeps those columns.
    std::map<std::string, std::string> kept;
};

/// Builds the halo schedule's containers, copies, transposes and datapaths.
class Halo {
    builder::StructuredSDFGBuilder& builder_;
    sdfg::analysis::AnalysisManager& manager_;
    const DebugInfo& debug_info_;
    types::Scalar scalar_{types::PrimitiveType::Float};
    types::Pointer pointer_{types::Scalar(types::PrimitiveType::Float)};

public:
    Halo(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& manager, const DebugInfo& debug_info)
        : builder_(builder), manager_(manager), debug_info_(debug_info) {
    }

    sdfg::symbolic::Symbol counter(const std::string& suffix) {
        auto name = builder_.find_new_name("_stencil_" + suffix);
        builder_.add_container(name, types::Scalar(types::PrimitiveType::Int64));
        return sdfg::symbolic::symbol(name);
    }

    std::string buffer(const std::string& suffix, int64_t rows, int64_t columns) {
        auto name = builder_.find_new_name("_stencil_" + suffix);
        types::Array type(types::Array(scalar_, sdfg::symbolic::integer(columns)), sdfg::symbolic::integer(rows));
        type.storage_type(StorageType_L1());
        builder_.add_container(name, type);
        return name;
    }

    structured_control_flow::Map&
    add_map(structured_control_flow::Sequence& parent, const std::string& suffix, int64_t count) {
        auto i = counter(suffix);
        return builder_.add_map(
            parent,
            i,
            sdfg::symbolic::Lt(i, sdfg::symbolic::integer(count)),
            sdfg::symbolic::zero(),
            sdfg::symbolic::add(i, sdfg::symbolic::one()),
            structured_control_flow::ScheduleType_Sequential::create()
        );
    }

    void copy(
        structured_control_flow::Sequence& body,
        const std::string& source,
        const std::string& target,
        const TensorLayout& source_layout,
        const TensorLayout& target_layout,
        sdfg::tiles::CopyDirection direction,
        sdfg::tiles::TileGuard guard = {}
    ) {
        auto& block = builder_.add_block(body);
        bool in = direction == sdfg::tiles::CopyDirection::In;
        sdfg::tiles::TiledCopy plan{in ? source_layout : target_layout, in ? target_layout : source_layout};
        auto& node = builder_.add_library_node<sdfg::tiles::TileCopyNode>(
            block,
            debug_info_,
            data_flow::ImplementationType(ImplementationType_Axelera),
            plan,
            direction,
            sizeof(float),
            std::move(guard)
        );
        auto& x = builder_.add_access(block, source);
        auto& y = builder_.add_access(block, target);
        builder_.add_computational_memlet(block, x, node, "_src", {}, pointer_);
        builder_.add_computational_memlet(block, y, node, "_dst", {}, pointer_);
    }

    void transpose(
        structured_control_flow::Sequence& body,
        const std::string& source,
        const std::string& target,
        int64_t target_rows,
        int64_t target_columns,
        int64_t source_stride,
        const sdfg::symbolic::Expression& source_offset = sdfg::symbolic::zero()
    ) {
        auto integer = sdfg::symbolic::integer;
        auto& block = builder_.add_block(body);
        TensorLayout
            x({integer(target_rows), integer(target_columns)},
              {sdfg::symbolic::one(), integer(source_stride)},
              source_offset);
        TensorLayout y({integer(target_rows), integer(target_columns)});
        auto& node = builder_.add_library_node<math::tensor::TensorCopyNode>(
            block, debug_info_, x, y, data_flow::ImplementationType(ImplementationType_Axelera)
        );
        auto& input = builder_.add_access(block, source);
        auto& output = builder_.add_access(block, target);
        builder_.add_computational_memlet(block, input, node, "X", {}, pointer_);
        builder_.add_computational_memlet(block, output, node, "Y", {}, pointer_);
    }

    void schedule_tile(structured_control_flow::Map& rows, const std::string& order = "") {
        manager_.invalidate_all();
        transformations::schedule_datapath(builder_, manager_, rows, 1);
        auto schedule = rows.schedule_type();
        schedule.set_property("whole_tile", "true");
        if (!order.empty()) {
            schedule.set_property("input_order", order);
        }
        builder_.update_schedule_type(rows, schedule);
    }

    /// Argument outputs use separate device pools: the output starts as a copy of the caller's values, once at the
    /// start of the module (see the code generator's initialized outputs), and every write, this stencil's interior or
    /// another step's, then lands on it in program order.
    void initialize_output(const std::string& output) {
        auto& sdfg = builder_.subject();
        auto saved = nlohmann::json{{"sources", nlohmann::json::object()}, {"initialized", nlohmann::json::array()}};
        if (auto found = sdfg.metadata().find(ARGUMENT_SNAPSHOTS); found != sdfg.metadata().end()) {
            saved = nlohmann::json::parse(found->second);
        }
        bool initialized = std::ranges::any_of(saved.at("initialized"), [&](auto& name) {
            return name.template get<std::string>() == output;
        });
        if (!initialized) {
            auto snapshot = builder_.find_new_name("_stencil_initial_output");
            builder_.add_container(snapshot, *analysis::declaration(sdfg, output));
            saved.at("sources")[snapshot] = output;
            saved.at("initialized").push_back(output);
            sdfg.add_metadata(ARGUMENT_SNAPSHOTS, saved.dump());
        }
    }

    /// The halo schedule of one tile of @p plan into @p body, at tile @p ty, @p tx of the plane @p planes select, of
    /// the arrays @p resident keeps in L1.
    void steps(
        structured_control_flow::Sequence& body,
        const analysis::StencilPlan& plan,
        const sdfg::symbolic::Expression& ty,
        const sdfg::symbolic::Expression& tx,
        const std::vector<sdfg::symbolic::Symbol>& planes,
        const Residency& resident
    );
};

void Halo::steps(
    structured_control_flow::Sequence& body,
    const analysis::StencilPlan& plan,
    const sdfg::symbolic::Expression& ty,
    const sdfg::symbolic::Expression& tx,
    const std::vector<sdfg::symbolic::Symbol>& planes,
    const Residency& resident
) {
    auto& sdfg = builder_.subject();
    auto integer = sdfg::symbolic::integer;
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    auto r = plan.tile_rows;
    auto c = plan.tile_columns;
    auto work_rows = plan.transposed ? c : r;
    auto work_lanes = plan.transposed ? r : c;
    auto n = static_cast<int64_t>(plan.inputs.size());
    // The elements the plane @p planes select starts at, by the elements per step of each outer axis.
    auto plane_offset = [&](const std::vector<int64_t>& strides) {
        sdfg::symbolic::Expression offset = sdfg::symbolic::zero();
        for (size_t k = 0; k < planes.size(); ++k) {
            offset = sdfg::symbolic::add(offset, sdfg::symbolic::mul(integer(strides.at(k)), planes[k]));
        }
        return offset;
    };
    // Where each source's neighbors are: the L1 array, its row stride, the row and lane of a neighbor's first element
    // relative to its position, and the lanes the transposes take.
    struct Window {
        std::string local;
        int64_t stride;
        int64_t row_offset;
        int64_t lane_offset;
        int64_t width;
        /// Where the tile's window starts in the L1 array, which holds all tiles: tile ty, tx `r * ty` rows and
        /// `c * tx` lanes in.
        sdfg::symbolic::Expression origin = sdfg::symbolic::zero();
    };
    std::map<std::string, Window> windows;
    int64_t transpose_width = 0;
    for (auto& [container, source] : plan.sources) {
        auto& array = resident.arrays->at(container);
        int64_t last = 0;
        for (size_t k = 0; k < plan.inputs.size(); ++k) {
            if (plan.datapath.inputs[k].container == container) {
                last = std::max(last, plan.inputs[k].column);
            }
        }
        auto width = (array.left + last + c + lanes - 1) / lanes * lanes;
        auto origin = sdfg::symbolic::
            add(plane_offset(source.planes),
                sdfg::symbolic::add(sdfg::symbolic::mul(integer(r * array.stride), ty), sdfg::symbolic::mul(integer(c), tx)));
        windows.emplace(container, Window{resident.locals.at(container), array.stride, 0, array.left, width, origin});
        transpose_width = std::max(transpose_width, width);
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
        auto& window = windows.at(input.container);
        auto row = position.row + window.row_offset;
        auto column = position.column + window.lane_offset;
        if (!plan.transposed) {
            copy(
                body,
                window.local,
                packed,
                TensorLayout(
                    {integer(r), integer(c)},
                    {integer(window.stride), sdfg::symbolic::one()},
                    sdfg::symbolic::add(window.origin, integer(row * window.stride + column))
                ),
                TensorLayout({integer(r), integer(c)}, {integer(c), sdfg::symbolic::one()}, integer(k * r * c)),
                sdfg::tiles::CopyDirection::In
            );
            continue;
        }
        auto key = std::pair(input.container, row);
        if (last_transpose != key) {
            transpose(
                body,
                window.local,
                transposed,
                window.width,
                r,
                window.stride,
                sdfg::symbolic::add(window.origin, integer(row * window.stride))
            );
            last_transpose = key;
        }
        auto& packing_rows = add_map(body, "pack_row", c);
        auto& lanes_map = add_map(packing_rows.root(), "pack_lane", r);
        auto& block = builder_.add_block(lanes_map.root());
        auto& input_node = builder_.add_access(block, transposed);
        auto& output_node = builder_.add_access(block, packed);
        auto& tasklet = builder_.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder_.add_computational_memlet(
            block,
            input_node,
            tasklet,
            "_in",
            {sdfg::symbolic::add(integer(column), packing_rows.indvar()), lanes_map.indvar()},
            sdfg.type(transposed)
        );
        builder_.add_computational_memlet(
            block,
            tasklet,
            "_out",
            output_node,
            {packing_rows.indvar(), sdfg::symbolic::add(integer(k * r), lanes_map.indvar())},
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
                sdfg::symbolic::Expression index = sdfg::symbolic::zero();
                for (size_t d = 0; d < strides.size(); ++d) {
                    index = sdfg::symbolic::add(index, sdfg::symbolic::mul(integer(strides[d]), edge.subset().at(d)));
                }
                auto it = std::ranges::find_if(plan.datapath.inputs, [&](const auto& input) {
                    return source->data() == input.container && sdfg::symbolic::eq(sdfg::symbolic::expand(index), input.index);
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
                      Subset{compute_rows.indvar(), sdfg::symbolic::add(integer(read.input * work_lanes), compute_lanes.indvar())}
                : data_flow::Subset{
                      sdfg::symbolic::add(integer(read.input * work_rows), compute_rows.indvar()), compute_lanes.indvar()
                  }
        );
    }
    for (auto* write : writes) {
        static_cast<data_flow::AccessNode&>(write->dst()).data(computed);
        write->set_base_type(sdfg.type(computed));
        write->set_subset({compute_rows.indvar(), compute_lanes.indvar()});
    }
    builder_.move_children(original_body, compute_lanes.root());
    schedule_tile(compute_rows, plan.transposed ? "interleaved" : "stacked");
    if (plan.transposed) {
        transpose(body, computed, result, r, c, r);
    }
    // The tile's rows within the rectangle, whole PWORDs each: the caller keeps and puts back the columns the last
    // tiles reach past it (see tile_staged_stencil).
    auto& output = plan.datapath.output->container;
    auto& array = resident.arrays->at(output);
    auto& written = array.written;
    sdfg::tiles::TileGuard rows;
    rows.tile_sizes = {integer(r), integer(c)};
    if (plan.row_tiles() * r > written.rows) {
        rows.dims.push_back({0, sdfg::symbolic::mul(integer(r), ty), integer(written.rows - 1)});
    }
    // An output whose rows are no whole PWORDs, or start inside one, takes only the rectangle's columns.
    if (array.exact && plan.column_tiles() * c > written.columns) {
        rows.dims.push_back({1, sdfg::symbolic::mul(integer(c), tx), integer(written.columns - 1)});
    }
    auto first = sdfg::symbolic::
        add(integer(written.row * array.stride + array.left + written.column),
            sdfg::symbolic::
                add(plane_offset(plan.output_planes),
                    sdfg::symbolic::add(sdfg::symbolic::mul(integer(r * array.stride), ty), sdfg::symbolic::mul(integer(c), tx))));
    copy(
        body,
        result,
        resident.locals.at(output),
        TensorLayout({integer(r), integer(c)}),
        TensorLayout({integer(r), integer(c)}, {integer(array.stride), sdfg::symbolic::one()}, first),
        sdfg::tiles::CopyDirection::Out,
        std::move(rows)
    );
}

/// The program around @p node, which stages its tiles (see SDFGScheduler::realize); null if it runs in none.
const structured_control_flow::Map* program_of(structured_control_flow::ControlFlowNode& node) {
    for (auto* ancestor : structured_control_flow::ControlFlowNode::parent_chain(node)) {
        auto* map = dynamic_cast<const structured_control_flow::Map*>(ancestor);
        if (map && map != &node && ScheduleType_Axelera::is(map->schedule_type(), Level::Core)) {
            return map;
        }
    }
    return nullptr;
}

/**
 * The halo schedule of @p map in the program that stages its arrays in L1, in place: it reads them where they are
 * staged and writes its rows as whole PWORDs, keeping the columns that reach past its rectangle up to the end of
 * what the program stages of the row (see Halo::steps).
 */
void tile_staged_stencil(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& manager,
    structured_control_flow::Map& map,
    const analysis::StencilPlan& plan,
    const structured_control_flow::Map& program
) {
    auto& sdfg = builder.subject();
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    std::map<std::string, analysis::ResidentArray> arrays;
    // The arrays it reads hold rows of whole PWORDs, which the transposes read whole; the one it only writes may not.
    auto staged = [&](const std::string& container, bool whole_rows) -> analysis::ResidentArray& {
        if (auto found = arrays.find(container); found != arrays.end()) {
            return found->second;
        }
        // Planes of rows, as of a 3-D array, are rows one after the other.
        auto& type = sdfg.type(container);
        auto* rows = dynamic_cast<const types::Array*>(&type);
        auto* row = rows ? dynamic_cast<const types::Array*>(&rows->element_type()) : nullptr;
        auto height = rows ? sdfg::symbolic::constant(rows->num_elements()) : std::nullopt;
        while (row && height && dynamic_cast<const types::Array*>(&row->element_type())) {
            auto count = sdfg::symbolic::constant(row->num_elements());
            height = count ? std::optional<int64_t>(*height * *count) : std::nullopt;
            row = dynamic_cast<const types::Array*>(&row->element_type());
        }
        auto width = row ? sdfg::symbolic::constant(row->num_elements()) : std::nullopt;
        if (type.storage_type() != StorageType_L1() || !height || !width || (whole_rows && *width % lanes != 0)) {
            legality::unsupported(
                "a stencil that accesses " + container +
                ", which its program does not stage in L1 rows of whole PWORDs,"
            );
        }
        analysis::ResidentArray array;
        array.row_length = *width;
        array.stride = *width;
        array.rows = *height;
        return arrays.emplace(container, array).first->second;
    };
    for (auto& [container, source] : plan.sources) {
        staged(container, true);
    }
    auto& output = plan.datapath.output->container;
    auto& array = staged(output, false);
    array.written = {plan.output_offset / array.stride, plan.rows, plan.output_offset % array.stride, plan.columns};
    array.exact = array.stride % lanes != 0 || array.written.column % lanes != 0;
    // The lanes past the rectangle that hold the array's elements: up to the end of what the program's copies stage.
    // An argument staged there is copied back only as far as it is staged: the module starts it as the caller's
    // values (see Halo::initialize_output).
    Halo halo(builder, manager, map.debug_info());
    int64_t end = array.stride;
    visitor::for_each_block(
        const_cast<structured_control_flow::Map&>(program).root(), [&](structured_control_flow::Block& block) {
            for (auto* node : block.dataflow().library_nodes()) {
                auto* copy = dynamic_cast<const sdfg::tiles::TileCopyNode*>(node);
                if (!copy ||
                    analysis::operand(block, *copy, copy->direction() == sdfg::tiles::CopyDirection::In ? "_dst" : "_src") !=
                        output) {
                    continue;
                }
                // An argument it copies only part of starts as the caller's values, so the rest returns them.
                auto global =
                    analysis::operand(block, *copy, copy->direction() == sdfg::tiles::CopyDirection::In ? "_src" : "_dst");
                if (sdfg.is_argument(global)) {
                    // Over the tile loops around it, which the copy's origin steps with.
                    auto& whole = copy->plan().src;
                    auto elements = analysis::container_elements(sdfg, manager, global);
                    auto spanned = sdfg::symbolic::constant(sdfg::symbolic::expand(whole.total_elements()));
                    // Inner tile loops start where the outer ones are: their first iterations, inwards out.
                    auto origin = whole.offset();
                    for (auto* node : structured_control_flow::ControlFlowNode::parent_chain(block)) {
                        auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(node);
                        if (!loop || !sdfg::symbolic::uses(origin, loop->indvar())) {
                            continue;
                        }
                        origin = sdfg::symbolic::expand(sdfg::symbolic::subs(origin, loop->indvar(), loop->init()));
                        auto trips = sdfg::symbolic::constant(sdfg::symbolic::expand(loop->num_iterations()));
                        spanned = spanned && trips ? std::optional<int64_t>(*spanned * *trips) : std::nullopt;
                    }
                    bool dense = whole.dims() < 2 ||
                                 sdfg::symbolic::eq(whole.get_stride(whole.dims() - 2), whole.get_dim(whole.dims() - 1));
                    if (!sdfg::symbolic::eq(origin, sdfg::symbolic::zero()) || !dense || !elements || !spanned ||
                        *spanned != *elements) {
                        halo.initialize_output(global);
                    }
                }
                auto& local = copy->plan().dst;
                auto offset = sdfg::symbolic::constant(local.offset());
                auto columns = sdfg::symbolic::constant(local.get_dim(local.dims() - 1));
                if (offset && columns) {
                    end = std::min(end, *offset % array.stride + *columns);
                }
            }
        }
    );
    auto reach = std::min(end, array.written.column + plan.column_tiles() * plan.tile_columns);
    array.kept_columns = array.exact ? 0 : std::max<int64_t>(0, reach - (array.written.column + array.written.columns));

    Residency residency{&arrays, {}, {}};
    for (auto& [container, resident] : arrays) {
        residency.locals[container] = container;
    }
    if (array.kept_columns > 0) {
        residency.kept[output] =
            halo.buffer("kept", array.written.rows, (array.kept_columns + lanes - 1) / lanes * lanes);
    }
    auto& parent = static_cast<structured_control_flow::Sequence&>(*map.get_parent());
    auto& steps = builder.add_sequence_before(parent, map, map.debug_info());
    // The tiles write whole PWORDs: the last along the columns reach past the rectangle, whose columns there are kept
    // before all tiles and put back after them. No tile reads them: a stencil updating in place reads only the
    // element it writes.
    auto integer = sdfg::symbolic::integer;
    auto& written = array.written;
    TensorLayout kept_in_array(
        {integer(written.rows), integer(array.kept_columns)},
        {integer(array.stride), sdfg::symbolic::one()},
        integer(written.row * array.stride + array.left + written.column + written.columns)
    );
    TensorLayout kept(
        {integer(written.rows), integer(array.kept_columns)},
        {integer((array.kept_columns + lanes - 1) / lanes * lanes), sdfg::symbolic::one()}
    );
    // Each plane of rows is tiled on its own, keeping its own columns past the rectangle.
    auto* tiles_parent = &steps;
    std::vector<sdfg::symbolic::Symbol> planes;
    for (auto extent : plan.outer) {
        auto z = halo.counter("plane");
        auto& loop = builder.add_for(
            *tiles_parent, z, sdfg::symbolic::Lt(z, integer(extent)), sdfg::symbolic::zero(), sdfg::symbolic::add(z, sdfg::symbolic::one())
        );
        planes.push_back(z);
        tiles_parent = &loop.root();
    }
    sdfg::symbolic::Expression plane_offset = sdfg::symbolic::zero();
    for (size_t k = 0; k < planes.size(); ++k) {
        plane_offset = sdfg::symbolic::add(plane_offset, sdfg::symbolic::mul(integer(plan.output_planes.at(k)), planes[k]));
    }
    TensorLayout
        kept_in_plane(kept_in_array.shape(), kept_in_array.strides(), sdfg::symbolic::add(kept_in_array.offset(), plane_offset));
    if (array.kept_columns > 0) {
        halo.copy(*tiles_parent, output, residency.kept.at(output), kept_in_plane, kept, sdfg::tiles::CopyDirection::In);
    }
    auto ty = halo.counter("ty");
    auto tx = halo.counter("tx");
    auto& rows = builder.add_for(
        *tiles_parent,
        ty,
        sdfg::symbolic::Lt(ty, integer(plan.row_tiles())),
        sdfg::symbolic::zero(),
        sdfg::symbolic::add(ty, sdfg::symbolic::one())
    );
    auto& columns = builder.add_for(
        rows.root(),
        tx,
        sdfg::symbolic::Lt(tx, integer(plan.column_tiles())),
        sdfg::symbolic::zero(),
        sdfg::symbolic::add(tx, sdfg::symbolic::one())
    );
    halo.steps(columns.root(), plan, ty, tx, planes, residency);
    if (array.kept_columns > 0) {
        halo.copy(*tiles_parent, residency.kept.at(output), output, kept, kept_in_plane, sdfg::tiles::CopyDirection::Out);
    }
    builder.remove_child(parent, parent.index(map));
    manager.invalidate_all();
}

} // namespace

void tile_stencil(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& manager,
    structured_control_flow::Map& map,
    const analysis::StencilPlan& plan
) {
    auto* program = program_of(map);
    if (!program) {
        legality::unsupported("a stencil outside a program that stages its arrays in L1");
    }
    tile_staged_stencil(builder, manager, map, plan, *program);
}

} // namespace docc::target::axelera::tiles
