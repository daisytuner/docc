#include "docc/target/axelera/passes/lane_layout.h"
#include "docc/target/axelera/analysis/declarations.h"

#include "docc/target/axelera/transformations/array_permute.h"

#include <algorithm>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>

#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/reordering/transformations/loop_distribute.h>
#include <sdfg/reordering/transformations/loop_interchange.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/sequence.h>
#include <sdfg/structured_control_flow/while.h>
#include <sdfg/symbolic/polynomials.h>
#include <sdfg/symbolic/symbolic.h>
#include <sdfg/types/array.h>
#include <sdfg/types/pointer.h>
#include <sdfg/visitor/for_each.h>

#include "docc/target/axelera/analysis/stencils.h"
#include "docc/target/axelera/legality/stencil.h"
#include "docc/target/axelera/library_nodes/lane_gather_node.h"
#include "docc/target/axelera/passes/library_node_mapping.h"
#include "docc/target/axelera/plugin.h"

namespace docc::target::axelera::passes {

using namespace sdfg;
namespace {

constexpr auto LANES = static_cast<int64_t>(PWORD_LANES);

using Ranges = std::map<std::string, std::pair<int64_t, int64_t>>;


/// The iterations [first, end) of @p loop, if it steps by 1 between constants.
std::optional<std::pair<int64_t, int64_t>> range_of(const structured_control_flow::StructuredLoop& loop) {
    if (!loop.is_contiguous()) {
        return std::nullopt;
    }
    auto first = sdfg::symbolic::constant(loop.init());
    auto bound = loop.canonical_bound();
    auto end = bound.is_null() ? std::nullopt : sdfg::symbolic::constant(bound);
    if (!first || !end || *first >= *end) {
        return std::nullopt;
    }
    return std::make_pair(*first, *end);
}

void collect_loops(
    structured_control_flow::ControlFlowNode& node, std::vector<structured_control_flow::StructuredLoop*>& loops
) {
    if (auto sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < sequence->size(); ++i) {
            collect_loops(sequence->at(i), loops);
        }
    } else if (auto if_else = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t i = 0; i < if_else->size(); ++i) {
            collect_loops(if_else->at(i).first, loops);
        }
    } else if (auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        loops.push_back(loop);
        collect_loops(loop->root(), loops);
    } else if (auto loop = dynamic_cast<structured_control_flow::While*>(&node)) {
        collect_loops(loop->root(), loops);
    }
}

bool has_inner_loops(structured_control_flow::StructuredLoop& loop) {
    std::vector<structured_control_flow::StructuredLoop*> loops;
    collect_loops(loop.root(), loops);
    return !loops.empty();
}

/// Whether the innermost maps of @p nest, which run along the lanes, cover whole PWORDs from PWORD boundaries.
bool fills_pwords(structured_control_flow::StructuredLoop& nest) {
    std::vector<structured_control_flow::StructuredLoop*> loops;
    collect_loops(nest, loops);
    for (auto* loop : loops) {
        auto range = range_of(*loop);
        if (dynamic_cast<structured_control_flow::Map*>(loop) && !has_inner_loops(*loop) && range &&
            (range->first % LANES != 0 || (range->second - range->first) % LANES != 0)) {
            return false;
        }
    }
    return true;
}

/// An access to an element of an array: one index into a pointer or array.
struct ElementAccess {
    structured_control_flow::Block* block;
    sdfg::symbolic::Expression index;
    std::string container;
};

/// The element accesses in @p node, or nothing if it also passes arrays whole, such as to library nodes.
std::optional<std::vector<ElementAccess>>
element_accesses(StructuredSDFG& sdfg, structured_control_flow::ControlFlowNode& node) {
    std::vector<ElementAccess> accesses;
    bool whole = false;
    visitor::for_each_block(node, [&](structured_control_flow::Block& block) {
        for (auto& memlet : block.dataflow().edges()) {
            for (auto* end : {&memlet.src(), &memlet.dst()}) {
                auto access = dynamic_cast<data_flow::AccessNode*>(end);
                if (!access || dynamic_cast<data_flow::ConstantNode*>(access)) {
                    continue;
                }
                auto type_declaration = analysis::declaration(sdfg, access->data());
                const auto& type = *type_declaration;
                if (!dynamic_cast<const types::Pointer*>(&type) && !dynamic_cast<const types::Array*>(&type)) {
                    continue;
                }
                if (memlet.subset().size() != 1) {
                    whole = true;
                    continue;
                }
                accesses.push_back({&block, memlet.subset().front(), access->data()});
            }
        }
    });
    if (whole) {
        return std::nullopt;
    }
    return accesses;
}

Ranges ranges_around(structured_control_flow::ControlFlowNode& node) {
    Ranges ranges;
    for (auto* ancestor = node.get_parent(); ancestor; ancestor = ancestor->get_parent()) {
        if (auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(ancestor)) {
            if (auto range = range_of(*loop)) {
                ranges[loop->indvar()->get_name()] = {range->first, range->second - 1};
            }
        }
    }
    return ranges;
}

/// The largest value of affine @p index over @p ranges.
std::optional<int64_t> largest(const sdfg::symbolic::Expression& index, const Ranges& ranges) {
    sdfg::symbolic::ExpressionMapping zeros;
    for (auto& atom : sdfg::symbolic::atoms(index)) {
        zeros[atom] = sdfg::symbolic::zero();
    }
    auto value = sdfg::symbolic::constant(sdfg::symbolic::subs(index, zeros));
    if (!value) {
        return std::nullopt;
    }
    for (auto& atom : sdfg::symbolic::atoms(index)) {
        auto range = ranges.find(atom->get_name());
        auto factor = sdfg::symbolic::constant(sdfg::symbolic::affine_decomposition(sdfg::symbolic::expand(index), atom, true).coeff);
        if (range == ranges.end() || !factor) {
            return std::nullopt;
        }
        *value += *factor * (*factor > 0 ? range->second.second : range->second.first);
    }
    return value;
}

/// The map of @p nest to run along the lanes: from 0 over a multiple of the lanes, which every access varies with.
structured_control_flow::StructuredLoop*
lane_loop(const std::vector<ElementAccess>& accesses, structured_control_flow::StructuredLoop& nest) {
    std::vector<structured_control_flow::StructuredLoop*> loops;
    collect_loops(nest, loops);
    for (auto* loop : loops) {
        auto range = range_of(*loop);
        if (!dynamic_cast<structured_control_flow::Map*>(loop) || !range || range->first != 0 ||
            range->second % LANES != 0) {
            continue;
        }
        if (std::ranges::all_of(accesses, [&](auto& access) {
                auto factor = sdfg::symbolic::constant(
                    sdfg::symbolic::affine_decomposition(sdfg::symbolic::expand(access.index), loop->indvar(), true).coeff
                );
                return factor && *factor > 0;
            })) {
            return loop;
        }
    }
    return nullptr;
}

/// Moves @p lane innermost, distributing the loops on the way over their children.
void sink(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& lane
) {
    std::vector<structured_control_flow::StructuredLoop*> work{&lane};
    while (!work.empty()) {
        auto* loop = work.back();
        work.pop_back();
        if (!has_inner_loops(*loop)) {
            continue;
        }
        auto& body = loop->root();
        if (body.size() > 1) {
            auto& parent = static_cast<structured_control_flow::Sequence&>(*loop->get_parent());
            reordering::transformations::LoopDistribute distribute(*loop);
            if (!distribute.can_be_applied(builder, analysis_manager)) {
                throw sdfg::transformations::InvalidTransformationException(
                    "Axelera lanes: the loop over " + loop->indvar()->get_name() + " cannot be distributed"
                );
            }
            distribute.apply(builder, analysis_manager);
            work.push_back(loop);
            work.push_back(&static_cast<structured_control_flow::StructuredLoop&>(parent.at(parent.index(*loop) + 1)));
            continue;
        }
        auto inner = dynamic_cast<structured_control_flow::StructuredLoop*>(&body.at(0));
        reordering::transformations::LoopInterchange interchange(*loop, *inner);
        if (!inner || !interchange.can_be_applied(builder, analysis_manager)) {
            throw sdfg::transformations::InvalidTransformationException(
                "Axelera lanes: the loop over " + loop->indvar()->get_name() + " cannot move inwards"
            );
        }
        interchange.apply(builder, analysis_manager);
        work.push_back(interchange.new_inner_loop());
    }
}

/// Whether @p node only allocates or frees memory.
bool is_bookkeeping(structured_control_flow::ControlFlowNode& node) {
    auto block = dynamic_cast<structured_control_flow::Block*>(&node);
    if (!block) {
        return false;
    }
    if (!block->dataflow().tasklets().empty()) {
        return false;
    }
    return std::ranges::all_of(block->dataflow().library_nodes(), [](auto* library_node) {
        return dynamic_cast<const stdlib::MallocNode*>(library_node) ||
               dynamic_cast<const stdlib::FreeNode*>(library_node);
    });
}

/// How a region of nests stores a container: as a batch of row-major matrices whose rows the lane loops step
/// through, transposed so that they step through the columns.
struct View {
    int64_t rows;
    int64_t row_length;
    int64_t matrices = 1;
};

/// Lays out the nests from @p first to @p last of the root sequence, unless their accesses do not allow it.
bool relayout_region(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::ControlFlowNode& first,
    structured_control_flow::ControlFlowNode& last
) {
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();
    std::vector<std::pair<structured_control_flow::StructuredLoop*, structured_control_flow::StructuredLoop*>> lanes;
    std::map<std::string, View> views;
    for (auto i = root.index(first); i <= root.index(last); ++i) {
        // The other children only allocate and free.
        auto nest = dynamic_cast<structured_control_flow::StructuredLoop*>(&root.at(i));
        if (!nest) {
            continue;
        }
        auto accesses = element_accesses(sdfg, *nest);
        if (!accesses) {
            return false;
        }
        auto lane = lane_loop(*accesses, *nest);
        if (!lane) {
            return false;
        }
        lanes.emplace_back(nest, lane);
        auto rows = range_of(*lane)->second;
        for (auto& access : *accesses) {
            auto row_length = *sdfg::symbolic::constant(
                sdfg::symbolic::affine_decomposition(sdfg::symbolic::expand(access.index), lane->indvar(), true).coeff
            );
            auto end = largest(access.index, ranges_around(*access.block));
            if (!end) {
                return false;
            }
            auto view = views.try_emplace(access.container, View{rows, row_length}).first;
            if (view->second.rows != rows || view->second.row_length != row_length) {
                return false;
            }
            view->second.matrices = std::max(view->second.matrices, *end / (rows * row_length) + 1);
        }
    }

    std::vector<transformations::ArrayPermute> permutes;
    for (auto& [container, view] : views) {
        // Lanes that step through consecutive elements already.
        if (view.row_length == 1) {
            continue;
        }
        if (view.matrices == 1) {
            permutes.emplace_back(
                root, first, last, container, std::vector<int64_t>{view.rows, view.row_length}, std::vector<size_t>{1, 0}
            );
        } else {
            permutes.emplace_back(
                root,
                first,
                last,
                container,
                std::vector<int64_t>{view.matrices, view.rows, view.row_length},
                std::vector<size_t>{0, 2, 1}
            );
        }
        if (!permutes.back().can_be_applied(builder, analysis_manager)) {
            return false;
        }
    }
    for (auto& permute : permutes) {
        permute.apply(builder, analysis_manager);
    }
    for (auto& [nest, lane] : lanes) {
        sink(builder, analysis_manager, *lane);
    }
    LibraryNodeMappingPass().run_pass(builder, analysis_manager);
    return true;
}

/// Where an element that a region of copies writes comes from: element `index` of `container`, negated if `negated`.
struct Origin {
    std::string container;
    int64_t index;
    bool negated;
};

/// The copy or negation of one float element into another that @p block consists of, if it does nothing else.
struct Move {
    const data_flow::Memlet* source;
    const data_flow::Memlet* target;
    bool negated;
};

std::optional<Move> move_of(StructuredSDFG& sdfg, structured_control_flow::Block& block) {
    auto& dataflow = block.dataflow();
    auto tasklets = dataflow.tasklets();
    if (tasklets.size() != 1 || !dataflow.library_nodes().empty() || dataflow.nodes().size() != 3) {
        return std::nullopt;
    }
    auto* tasklet = *tasklets.begin();
    bool negated = tasklet->code() == data_flow::TaskletCode::fp_neg;
    if ((!negated && tasklet->code() != data_flow::TaskletCode::assign) || dataflow.in_degree(*tasklet) != 1 ||
        dataflow.out_degree(*tasklet) != 1) {
        return std::nullopt;
    }
    auto& source = *dataflow.in_edges(*tasklet).begin();
    auto& target = *dataflow.out_edges(*tasklet).begin();
    for (auto* memlet : {&source, &target}) {
        auto& end = memlet == &source ? memlet->src() : memlet->dst();
        auto access = dynamic_cast<const data_flow::AccessNode*>(&end);
        if (!access || dynamic_cast<const data_flow::ConstantNode*>(access) || memlet->subset().size() != 1 ||
            analysis::declaration(sdfg, access->data())->primitive_type() != types::PrimitiveType::Float ||
            !dynamic_cast<const types::Pointer*>(&sdfg.type(access->data()))) {
            return std::nullopt;
        }
    }
    return Move{&source, &target, negated};
}

/// Calls @p visit for each block of @p node with the values of the counters around it, iteration by iteration, if
/// every loop steps by 1 between bounds that are constant there and there are at most @p budget blocks to visit.
bool each_iteration(
    structured_control_flow::ControlFlowNode& node,
    sdfg::symbolic::ExpressionMapping& values,
    int64_t& budget,
    const std::function<bool(structured_control_flow::Block&, const sdfg::symbolic::ExpressionMapping&)>& visit
) {
    if (auto block = dynamic_cast<structured_control_flow::Block*>(&node)) {
        return --budget >= 0 && visit(*block, values);
    }
    if (auto sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t k = 0; k < sequence->size(); ++k) {
            if (!each_iteration(sequence->at(k), values, budget, visit)) {
                return false;
            }
        }
        return true;
    }
    auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node);
    if (!loop || !loop->is_contiguous() || loop->canonical_bound().is_null()) {
        return false;
    }
    auto first = sdfg::symbolic::constant(sdfg::symbolic::subs(loop->init(), values));
    auto end = sdfg::symbolic::constant(sdfg::symbolic::subs(loop->canonical_bound(), values));
    if (!first || !end) {
        return false;
    }
    for (auto value = *first; value < *end; ++value) {
        values[loop->indvar()] = sdfg::symbolic::integer(value);
        if (!each_iteration(loop->root(), values, budget, visit)) {
            return false;
        }
    }
    values.erase(loop->indvar());
    return true;
}

/// How a container of whole PWORD rows gathers its lanes from the rows of one source.
struct Gather {
    std::string source;
    int64_t rows;
    int64_t source_row;
    std::vector<int64_t> lanes; ///< per lane of a target row, the lane of the source row it comes from
    std::vector<bool> negated;
};

/// The gather that @p elements, element by element, make up, if every row takes the same lanes of one source's rows.
std::optional<Gather> gather_of(const std::map<int64_t, Origin>& elements) {
    auto count = static_cast<int64_t>(elements.size());
    if (count == 0 || count % LANES != 0 || elements.rbegin()->first != count - 1) {
        return std::nullopt;
    }
    auto& source = elements.begin()->second.container;
    for (int64_t row = LANES; row <= count; row += LANES) {
        if (count % row != 0) {
            continue;
        }
        Gather gather{source, count / row, 0, std::vector<int64_t>(row), std::vector<bool>(row)};
        int64_t highest = 0;
        for (int64_t lane = 0; lane < row; ++lane) {
            auto& origin = elements.at(lane);
            gather.lanes[lane] = origin.index;
            gather.negated[lane] = origin.negated;
            highest = std::max(highest, origin.index);
        }
        gather.source_row = gather.rows == 1 ? (highest / LANES + 1) * LANES : elements.at(row).index - gather.lanes[0];
        if (gather.source_row <= 0 || gather.source_row % LANES != 0 || highest >= gather.source_row) {
            continue;
        }
        bool regular = true;
        for (auto& [index, origin] : elements) {
            auto lane = index % row;
            regular &= origin.container == source && origin.negated == gather.negated[lane] &&
                       origin.index == (index / row) * gather.source_row + gather.lanes[lane];
        }
        if (regular) {
            return gather;
        }
    }
    return std::nullopt;
}

/// The nest `target[row * 2n + offset + lane] = ±source[row * n + lane]` over @p rows rows of n lanes, before @p next.
void add_signed_copy(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::ControlFlowNode& next,
    const std::string& source,
    const std::string& target,
    int64_t rows,
    int64_t row,
    bool negated
) {
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();
    auto counter = [&](const std::string& name) {
        auto symbol = builder.find_new_name(name);
        builder.add_container(symbol, types::Scalar(types::PrimitiveType::Int64));
        return sdfg::symbolic::symbol(symbol);
    };
    auto r = counter("_gather_row");
    auto l = counter("_gather_lane");
    auto schedule = structured_control_flow::ScheduleType_Sequential::create();
    auto& outer = builder.add_map_before(
        root,
        next,
        r,
        sdfg::symbolic::Lt(r, sdfg::symbolic::integer(rows)),
        sdfg::symbolic::zero(),
        sdfg::symbolic::add(r, sdfg::symbolic::one()),
        schedule
    );
    auto& inner = builder.add_map(
        outer.root(),
        l,
        sdfg::symbolic::Lt(l, sdfg::symbolic::integer(row)),
        sdfg::symbolic::zero(),
        sdfg::symbolic::add(l, sdfg::symbolic::one()),
        schedule
    );
    auto& block = builder.add_block(inner.root());
    auto& tasklet = builder.add_tasklet(
        block, negated ? data_flow::TaskletCode::fp_neg : data_flow::TaskletCode::assign, "_out", {"_in"}
    );
    types::Pointer pointer{types::Scalar(types::PrimitiveType::Float)};
    builder.add_computational_memlet(
        block,
        builder.add_access(block, source),
        tasklet,
        "_in",
        {sdfg::symbolic::add(sdfg::symbolic::mul(sdfg::symbolic::integer(row), r), l)},
        pointer
    );
    auto first = sdfg::symbolic::mul(sdfg::symbolic::integer(2 * row), r);
    builder.add_computational_memlet(
        block,
        tasklet,
        "_out",
        builder.add_access(block, target),
        {sdfg::symbolic::add(sdfg::symbolic::add(first, sdfg::symbolic::integer(negated ? row : 0)), l)},
        pointer
    );
}

/// Whether the lanes of @p loop, an innermost map, do not cover whole PWORDs from a PWORD boundary.
bool splits_pwords(structured_control_flow::StructuredLoop& loop) {
    auto range = range_of(loop);
    return dynamic_cast<structured_control_flow::Map*>(&loop) && !has_inner_loops(loop) &&
           (!range || range->first % LANES != 0 || (range->second - range->first) % LANES != 0);
}

/// The block that is all of @p loop's body, if it is.
structured_control_flow::Block* body_block(structured_control_flow::StructuredLoop& loop) {
    return loop.root().size() == 1 ? dynamic_cast<structured_control_flow::Block*>(&loop.root().at(0)) : nullptr;
}

/// The memlets of @p block that read from or write to pointers, in an order that matches between blocks of the same
/// shape: the same code nodes, constants and edges in structural order (see structural_order).
struct Shape {
    std::vector<const data_flow::Memlet*> reads;
    const data_flow::Memlet* write = nullptr;
};

/// The nodes of @p dataflow, producers before consumers, in an order that follows only its structure: from each sink,
/// in the order of the containers they write, the producers of each node by the connector they feed. docc's
/// topological order breaks ties by container names, which differ between blocks of the same shape.
std::vector<const data_flow::DataFlowNode*> structural_order(const data_flow::DataFlowGraph& dataflow) {
    std::vector<const data_flow::DataFlowNode*> sinks;
    for (auto& node : dataflow.nodes()) {
        if (dataflow.out_degree(node) == 0) {
            sinks.push_back(&node);
        }
    }
    std::ranges::stable_sort(sinks, [](auto* a, auto* b) {
        auto* first = dynamic_cast<const data_flow::AccessNode*>(a);
        auto* second = dynamic_cast<const data_flow::AccessNode*>(b);
        return first && second && first->data() < second->data();
    });
    std::vector<const data_flow::DataFlowNode*> order;
    std::set<const data_flow::DataFlowNode*> placed;
    std::function<void(const data_flow::DataFlowNode&)> place = [&](const data_flow::DataFlowNode& node) {
        if (!placed.insert(&node).second) {
            return;
        }
        std::vector<const data_flow::Memlet*> inputs;
        for (auto& memlet : dataflow.in_edges(node)) {
            inputs.push_back(&memlet);
        }
        std::ranges::sort(inputs, [](auto* a, auto* b) {
            return a->dst_conn() < b->dst_conn();
        });
        for (auto* memlet : inputs) {
            place(memlet->src());
        }
        order.push_back(&node);
    };
    for (auto* sink : sinks) {
        place(*sink);
    }
    return order;
}

std::optional<Shape> shape_of(StructuredSDFG& sdfg, structured_control_flow::Block& block, std::string& signature) {
    auto& dataflow = block.dataflow();
    auto order = structural_order(dataflow);
    std::map<const data_flow::DataFlowNode*, size_t> position;
    for (size_t k = 0; k < order.size(); ++k) {
        position[order[k]] = k;
    }
    Shape shape;
    signature.clear();
    for (auto* node : order) {
        if (auto constant = dynamic_cast<const data_flow::ConstantNode*>(node)) {
            signature += "c" + constant->data() + ";";
        } else if (auto access = dynamic_cast<const data_flow::AccessNode*>(node)) {
            bool pointer = dynamic_cast<const types::Pointer*>(&sdfg.type(access->data())) != nullptr;
            signature += pointer ? "p;" : "s;";
        } else if (auto tasklet = dynamic_cast<const data_flow::Tasklet*>(node)) {
            signature += "t" + std::to_string(static_cast<int>(tasklet->code())) + ";";
        } else if (auto library = dynamic_cast<const data_flow::LibraryNode*>(node)) {
            signature += "l" + library->toStr() + ";";
        } else {
            return std::nullopt;
        }
        std::vector<const data_flow::Memlet*> inputs;
        for (auto& memlet : dataflow.in_edges(*node)) {
            inputs.push_back(&memlet);
        }
        std::ranges::sort(inputs, [](auto* a, auto* b) {
            return a->dst_conn() < b->dst_conn();
        });
        for (auto* memlet : inputs) {
            signature += std::to_string(position.at(&memlet->src())) + memlet->src_conn() + ">" + memlet->dst_conn() +
                         ",";
            auto source = dynamic_cast<const data_flow::AccessNode*>(&memlet->src());
            if (source && !dynamic_cast<const data_flow::ConstantNode*>(source) &&
                dynamic_cast<const types::Pointer*>(&sdfg.type(source->data()))) {
                shape.reads.push_back(memlet);
            }
            auto target = dynamic_cast<const data_flow::AccessNode*>(&memlet->dst());
            if (target && dynamic_cast<const types::Pointer*>(&sdfg.type(target->data()))) {
                if (shape.write) {
                    return std::nullopt;
                }
                shape.write = memlet;
            }
        }
    }
    if (!shape.write || shape.write->subset().size() != 1 || std::ranges::any_of(shape.reads, [](auto* memlet) {
            return memlet->subset().size() != 1;
        })) {
        return std::nullopt;
    }
    return shape;
}

const std::string& data_of(const data_flow::DataFlowNode& node) {
    return static_cast<const data_flow::AccessNode&>(node).data();
}

/// Sibling innermost maps that compute the same on complementary lanes of the same container, each a block of the
/// same shape: the map at lane offset 0 stays and runs over all lanes, reading the operands that differ between
/// the maps from gathers.
struct Merge {
    std::vector<structured_control_flow::StructuredLoop*> maps; ///< the map at offset 0 first
    std::vector<int64_t> offsets;
    std::vector<Shape> shapes;
    int64_t width = 0;
    std::vector<size_t> gathered; ///< positions of the reads that differ between the maps
};

/// The loops around @p loop, innermost first.
std::vector<structured_control_flow::StructuredLoop*> enclosing_loops(structured_control_flow::StructuredLoop& loop) {
    std::vector<structured_control_flow::StructuredLoop*> loops;
    for (auto* node = loop.get_parent(); node; node = node->get_parent()) {
        if (auto* outer = dynamic_cast<structured_control_flow::StructuredLoop*>(node)) {
            loops.push_back(outer);
        }
    }
    return loops;
}

/// The ranges of the loops around @p loop, innermost first, if all are constant; maps over the same lanes in nests
/// that run the same iterations, such as the halves of a rotation that loop distribution gave nests of their own,
/// merge as siblings do.
std::optional<std::vector<std::pair<int64_t, int64_t>>> enclosing_ranges(structured_control_flow::StructuredLoop& loop) {
    std::vector<std::pair<int64_t, int64_t>> ranges;
    for (auto* outer : enclosing_loops(loop)) {
        auto range = range_of(*outer);
        if (!range) {
            return std::nullopt;
        }
        ranges.push_back(*range);
    }
    return ranges;
}

std::optional<Merge> merge_of(StructuredSDFG& sdfg, std::vector<structured_control_flow::StructuredLoop*> maps) {
    Merge merge;
    std::string first_signature;
    for (auto* map : maps) {
        auto block = body_block(*map);
        auto range = range_of(*map);
        std::string signature;
        auto shape = block && range ? shape_of(sdfg, *block, signature) : std::nullopt;
        if (!shape || (!merge.shapes.empty() &&
                       (signature != first_signature || shape->reads.size() != merge.shapes.front().reads.size()))) {
            return std::nullopt;
        }
        if (merge.shapes.empty()) {
            first_signature = signature;
        }
        merge.shapes.push_back(*shape);
    }
    // The counters of the loops around each map, renamed to those around the first.
    std::vector<sdfg::symbolic::ExpressionMapping> outer(maps.size());
    auto first_outer = enclosing_loops(*maps.front());
    for (size_t k = 1; k < maps.size(); ++k) {
        auto loops = enclosing_loops(*maps[k]);
        if (loops.size() != first_outer.size()) {
            return std::nullopt;
        }
        for (size_t d = 0; d < loops.size(); ++d) {
            if (loops[d] != first_outer[d]) {
                outer[k][loops[d]->indvar()] = first_outer[d]->indvar();
            }
        }
    }
    auto in_first = [&](size_t k, const sdfg::symbolic::Expression& index) {
        return outer[k].empty() ? index : sdfg::symbolic::subs(index, outer[k]);
    };
    // Each map's writes, with its counter renamed to the first's, lie a constant number of lanes from the first's.
    auto lane = maps.front()->indvar();
    auto renamed = [&](size_t k, const sdfg::symbolic::Expression& index) {
        auto start = range_of(*maps[k])->first;
        return sdfg::symbolic::expand(
            sdfg::symbolic::subs(in_first(k, index), maps[k]->indvar(), sdfg::symbolic::sub(lane, sdfg::symbolic::integer(start)))
        );
    };
    auto first_write = renamed(0, merge.shapes[0].write->subset().at(0));
    if (sdfg::symbolic::constant(sdfg::symbolic::affine_decomposition(sdfg::symbolic::expand(first_write), lane, true).coeff) != 1) {
        return std::nullopt;
    }
    std::vector<std::pair<int64_t, size_t>> pieces;
    for (size_t k = 0; k < maps.size(); ++k) {
        if (data_of(merge.shapes[k].write->dst()) != data_of(merge.shapes[0].write->dst())) {
            return std::nullopt;
        }
        auto offset = sdfg::symbolic::constant(sdfg::symbolic::sub(renamed(k, merge.shapes[k].write->subset().at(0)), first_write));
        if (!offset) {
            return std::nullopt;
        }
        pieces.emplace_back(*offset + range_of(*maps.front())->first, k);
    }
    std::ranges::sort(pieces);
    int64_t next = 0;
    for (auto& [offset, k] : pieces) {
        auto range = range_of(*maps[k]);
        if (offset != next) {
            return std::nullopt;
        }
        next += range->second - range->first;
    }
    if (next % LANES != 0 || range_of(*maps[pieces.front().second])->first != 0) {
        return std::nullopt;
    }
    merge.width = next;
    for (auto& [offset, k] : pieces) {
        merge.maps.push_back(maps[k]);
        merge.offsets.push_back(offset);
    }
    std::vector<Shape> ordered;
    std::vector<sdfg::symbolic::ExpressionMapping> ordered_outer;
    for (auto& [offset, k] : pieces) {
        ordered.push_back(merge.shapes[k]);
        ordered_outer.push_back(outer[k]);
    }
    merge.shapes = std::move(ordered);
    // The map that stays runs in its own nest: the others' counters are renamed to those around it.
    auto& stays = *merge.maps.front();
    auto stays_outer = enclosing_loops(stays);
    for (size_t k = 0; k < merge.maps.size(); ++k) {
        sdfg::symbolic::ExpressionMapping mapping;
        auto loops = enclosing_loops(*merge.maps[k]);
        for (size_t d = 0; d < loops.size(); ++d) {
            if (loops[d] != stays_outer[d]) {
                mapping[loops[d]->indvar()] = stays_outer[d]->indvar();
            }
        }
        ordered_outer[k] = std::move(mapping);
    }
    // A read the maps share, shifted by their offsets, stays; the others are gathered.
    auto shifted = [&](size_t k, const sdfg::symbolic::Expression& index) {
        auto map = merge.maps[k];
        auto start = range_of(*map)->first;
        return sdfg::symbolic::expand(
            sdfg::symbolic::subs(
                ordered_outer[k].empty() ? index : sdfg::symbolic::subs(index, ordered_outer[k]),
                map->indvar(),
                sdfg::symbolic::add(sdfg::symbolic::sub(lane, sdfg::symbolic::integer(merge.offsets[k])), sdfg::symbolic::integer(start))
            )
        );
    };
    lane = merge.maps.front()->indvar();
    for (size_t read = 0; read < merge.shapes.front().reads.size(); ++read) {
        auto& first = *merge.shapes.front().reads[read];
        bool same = true;
        for (size_t k = 1; k < merge.maps.size(); ++k) {
            auto& other = *merge.shapes[k].reads[read];
            same &= data_of(other.src()) == data_of(first.src()) &&
                    sdfg::symbolic::eq(shifted(k, other.subset().at(0)), shifted(0, first.subset().at(0)));
        }
        if (!same) {
            merge.gathered.push_back(read);
        }
    }
    return merge;
}

/// Turns the nests from @p first to @p last of the root sequence, whose innermost maps split PWORDs, into nests over
/// whole PWORDs and lane gathers, if the maps that split PWORDs only copy and negate elements, or compute alike on
/// complementary lanes of the same container: such maps merge into one over all lanes, which reads each operand that
/// differs between them from a gather of the elements the copies trace it back to, if every row of the gather takes
/// the same lanes of the same row of one source. A gather is a library_nodes::LaneGatherNode, which the MVM runs
/// exactly, from the source next to its negation in each row if any lanes are negated, which datapaths write over whole
/// PWORDs.
bool gather_region(
    builder::StructuredSDFGBuilder& builder,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::ControlFlowNode& first,
    structured_control_flow::ControlFlowNode& last
) {
    auto& sdfg = builder.subject();
    auto& root = sdfg.root();
    std::vector<structured_control_flow::ControlFlowNode*> nests;
    for (auto i = root.index(first); i <= root.index(last); ++i) {
        if (!is_bookkeeping(root.at(i))) {
            nests.push_back(&root.at(i));
        }
    }

    // The maps that split PWORDs: copies, and groups of maps writing the same container inside loops of the same
    // ranges, siblings or in nests of their own.
    std::set<structured_control_flow::StructuredLoop*> moves;
    std::vector<Merge> merges;
    std::map<structured_control_flow::Block*, std::pair<size_t, size_t>> merged_blocks; // block -> (merge, map)
    std::map<
        std::pair<std::vector<std::pair<int64_t, int64_t>>, std::string>,
        std::vector<structured_control_flow::StructuredLoop*>>
        siblings;
    for (auto* nest : nests) {
        auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(nest);
        if (!loop) {
            return false;
        }
        std::vector<structured_control_flow::StructuredLoop*> loops;
        collect_loops(*loop, loops);
        for (auto* inner : loops) {
            if (!splits_pwords(*inner)) {
                continue;
            }
            auto block = body_block(*inner);
            if (!block) {
                return false;
            }
            if (move_of(sdfg, *block)) {
                moves.insert(inner);
                continue;
            }
            std::string signature;
            auto shape = shape_of(sdfg, *block, signature);
            if (!shape) {
                return false;
            }
            auto ranges = enclosing_ranges(*inner);
            if (!ranges) {
                return false;
            }
            siblings[{*ranges, data_of(shape->write->dst())}].push_back(inner);
        }
    }
    for (auto& [key, maps] : siblings) {
        auto merge = merge_of(sdfg, maps);
        if (!merge || merge->gathered.empty()) {
            return false;
        }
        for (size_t k = 0; k < merge->maps.size(); ++k) {
            merged_blocks[body_block(*merge->maps[k])] = {merges.size(), k};
        }
        merges.push_back(std::move(*merge));
    }
    if (moves.empty() && merges.empty()) {
        return false;
    }

    // Element by element in program order: where each element the copies write comes from, and where each element
    // of a gathered operand does.
    std::map<std::string, std::map<int64_t, Origin>> written;
    std::vector<std::vector<std::map<int64_t, Origin>>> operands(merges.size());
    for (size_t m = 0; m < merges.size(); ++m) {
        operands[m].resize(merges[m].gathered.size());
    }
    auto resolve = [&](const std::string& container, int64_t index, bool negated) -> std::optional<Origin> {
        auto earlier = written.find(container);
        if (earlier == written.end()) {
            return Origin{container, index, negated};
        }
        auto element = earlier->second.find(index);
        if (element == earlier->second.end()) {
            return std::nullopt;
        }
        auto origin = element->second;
        origin.negated = origin.negated != negated;
        return origin;
    };
    int64_t budget = 1 << 16;
    for (auto* nest : nests) {
        sdfg::symbolic::ExpressionMapping values;
        bool traced = each_iteration(*nest, values, budget, [&](auto& block, auto& counters) {
            auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(block.get_parent()->get_parent());
            if (loop && moves.contains(loop)) {
                auto move = *move_of(sdfg, block);
                auto source = sdfg::symbolic::constant(sdfg::symbolic::subs(move.source->subset().at(0), counters));
                auto target = sdfg::symbolic::constant(sdfg::symbolic::subs(move.target->subset().at(0), counters));
                auto origin = source ? resolve(data_of(move.source->src()), *source, move.negated) : std::nullopt;
                if (!target || !origin) {
                    return false;
                }
                written[data_of(move.target->dst())][*target] = *origin;
                return true;
            }
            auto merged = merged_blocks.find(&block);
            if (merged == merged_blocks.end()) {
                return true;
            }
            auto& [m, k] = merged->second;
            auto& shape = merges[m].shapes[k];
            auto element = sdfg::symbolic::constant(sdfg::symbolic::subs(shape.write->subset().at(0), counters));
            if (!element) {
                return false;
            }
            for (size_t g = 0; g < merges[m].gathered.size(); ++g) {
                auto& read = *shape.reads[merges[m].gathered[g]];
                auto index = sdfg::symbolic::constant(sdfg::symbolic::subs(read.subset().at(0), counters));
                auto origin = index ? resolve(data_of(read.src()), *index, false) : std::nullopt;
                if (!origin) {
                    return false;
                }
                operands[m][g][*element] = *origin;
            }
            return true;
        });
        if (!traced) {
            return false;
        }
    }

    // What the copies write must only reach gathered operands, or leave the region as a gather of its own.
    std::set<std::string> copied;
    for (auto& [container, elements] : written) {
        copied.insert(container);
    }
    std::set<std::string> read_elsewhere;
    for (size_t i = 0; i < root.size(); ++i) {
        if (is_bookkeeping(root.at(i))) {
            continue;
        }
        visitor::for_each_block(root.at(i), [&](structured_control_flow::Block& block) {
            auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(block.get_parent()->get_parent());
            bool move = loop && moves.contains(loop);
            auto merged = merged_blocks.find(&block);
            for (auto& memlet : block.dataflow().edges()) {
                auto source = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
                if (!source || !copied.contains(source->data()) || move) {
                    continue;
                }
                bool gathered = false;
                if (merged != merged_blocks.end()) {
                    auto& merge = merges[merged->second.first];
                    auto& reads = merge.shapes[merged->second.second].reads;
                    for (auto g : merge.gathered) {
                        gathered |= reads[g] == &memlet;
                    }
                }
                if (!gathered) {
                    read_elsewhere.insert(source->data());
                }
            }
        });
    }
    struct Planned {
        std::string target; ///< empty for a new container
        Gather gather;
        size_t merge = 0;
        size_t read = 0;
    };
    std::vector<Planned> planned;
    std::vector<std::string> intermediates;
    for (auto& [container, elements] : written) {
        if (sdfg.is_transient(container) && !read_elsewhere.contains(container)) {
            intermediates.push_back(container);
            continue;
        }
        auto gather = gather_of(elements);
        if (!gather || copied.contains(gather->source)) {
            return false;
        }
        planned.push_back({container, *gather});
    }
    std::set<std::string> written_in_region = copied;
    for (auto& merge : merges) {
        written_in_region.insert(data_of(merge.shapes.front().write->dst()));
    }
    for (size_t m = 0; m < merges.size(); ++m) {
        for (size_t g = 0; g < merges[m].gathered.size(); ++g) {
            auto gather = gather_of(operands[m][g]);
            if (!gather || written_in_region.contains(gather->source)) {
                return false;
            }
            planned.push_back({"", *gather, m, merges[m].gathered[g]});
        }
    }

    auto& next = *nests.front();
    types::Scalar element(types::PrimitiveType::Float);
    types::Pointer pointer{element};
    auto allocate = [&](const std::string& name, int64_t elements) {
        builder.add_container(name, pointer);
        auto& allocation = builder.add_block_before(root, root.at(0));
        auto& malloc = builder.add_library_node<stdlib::MallocNode>(
            allocation, DebugInfo(), sdfg::symbolic::integer(elements * static_cast<int64_t>(sizeof(float)))
        );
        builder.add_computational_memlet(allocation, malloc, "_ret", builder.add_access(allocation, name), {}, pointer);
    };
    for (auto& [target, gather, m, read] : planned) {
        auto source = gather.source;
        auto source_row = gather.source_row;
        auto selection = gather.lanes;
        if (std::ranges::find(gather.negated, true) != gather.negated.end()) {
            // The source and its negation side by side in each row, which the negated lanes take from.
            source = builder.find_new_name(gather.source + "_signed");
            allocate(source, gather.rows * 2 * source_row);
            add_signed_copy(builder, next, gather.source, source, gather.rows, source_row, false);
            add_signed_copy(builder, next, gather.source, source, gather.rows, source_row, true);
            for (size_t lane = 0; lane < selection.size(); ++lane) {
                selection[lane] += gather.negated[lane] ? source_row : 0;
            }
            source_row *= 2;
        }
        if (target.empty()) {
            target = builder.find_new_name(gather.source + "_gathered");
            allocate(target, gather.rows * static_cast<int64_t>(selection.size()));
            // The merged map reads the operand from the gather, at the element it writes.
            auto& merge = merges[m];
            auto& memlet = const_cast<data_flow::Memlet&>(*merge.shapes.front().reads[read]);
            const_cast<data_flow::AccessNode&>(static_cast<const data_flow::AccessNode&>(memlet.src())).data(target);
            memlet.set_subset({merge.shapes.front().write->subset().at(0)});
            memlet.set_base_type(pointer);
        }
        auto& block = builder.add_block_before(root, next);
        auto& node = builder.add_library_node<
            library_nodes::LaneGatherNode>(block, DebugInfo(), gather.rows, source_row, std::move(selection));
        builder.add_computational_memlet(block, builder.add_access(block, target), node, "Y", {}, pointer);
        builder.add_computational_memlet(block, builder.add_access(block, source), node, "X", {}, pointer);
    }
    for (auto& merge : merges) {
        auto& map = *merge.maps.front();
        builder.update_loop(
            map, map.indvar(), sdfg::symbolic::Lt(map.indvar(), sdfg::symbolic::integer(merge.width)), map.init(), map.update()
        );
        for (size_t k = 1; k < merge.maps.size(); ++k) {
            auto& parent = static_cast<structured_control_flow::Sequence&>(*merge.maps[k]->get_parent());
            builder.remove_child(parent, parent.index(*merge.maps[k]));
        }
    }
    for (auto* move : moves) {
        auto& parent = static_cast<structured_control_flow::Sequence&>(*move->get_parent());
        builder.remove_child(parent, parent.index(*move));
    }
    // Nests the copies were all of are empty now.
    for (auto* nest : nests) {
        bool empty = true;
        visitor::for_each_block(*nest, [&](structured_control_flow::Block&) {
            empty = false;
        });
        if (empty) {
            builder.remove_child(root, root.index(*nest));
        }
    }
    // The intermediates live on only in their allocations.
    for (auto& container : intermediates) {
        for (size_t i = root.size(); i-- > 0;) {
            auto block = dynamic_cast<structured_control_flow::Block*>(&root.at(i));
            if (block && is_bookkeeping(*block) &&
                std::ranges::all_of(block->dataflow().data_nodes(), [&](auto* access) {
                    return access->data() == container;
                })) {
                builder.remove_child(root, i);
            }
        }
        builder.remove_container(container);
    }
    analysis_manager.invalidate_all();
    return true;
}

} // namespace

namespace {

/// Whether @p nest is a nest of maps that only stores a constant into an array, such as the zeros a sum starts from:
/// its lanes need no layout, as the scheduler folds it into the reduction that starts from it or the RISC-V fills.
bool constant_fill(structured_control_flow::StructuredLoop& nest) {
    structured_control_flow::ControlFlowNode* node = &nest;
    while (auto map = dynamic_cast<structured_control_flow::Map*>(node)) {
        node = map->root().size() == 1 ? &map->root().at(0) : nullptr;
    }
    auto block = dynamic_cast<structured_control_flow::Block*>(node);
    if (!block || block->dataflow().tasklets().size() != 1 || !block->dataflow().library_nodes().empty() ||
        block->dataflow().edges().size() != 2) {
        return false;
    }
    auto& dataflow = block->dataflow();
    auto* tasklet = *dataflow.tasklets().begin();
    return tasklet->code() == data_flow::TaskletCode::assign && dataflow.in_degree(*tasklet) == 1 &&
           dynamic_cast<const data_flow::ConstantNode*>(&(*dataflow.in_edges(*tasklet).begin()).src());
}

} // namespace

/// The containers that the blocks in @p node write and those they access.
std::pair<std::set<std::string>, std::set<std::string>> containers_of(structured_control_flow::ControlFlowNode& node) {
    std::set<std::string> written;
    std::set<std::string> accessed;
    visitor::for_each_block(node, [&](structured_control_flow::Block& block) {
        auto& dataflow = block.dataflow();
        for (auto* access : dataflow.data_nodes()) {
            accessed.insert(access->data());
            if (dataflow.in_degree(*access) > 0) {
                written.insert(access->data());
            }
        }
    });
    return {written, accessed};
}

/// Whether the nest at @p index of the root sequence only computes values for the nests from @p first to @p last: every
/// container it writes is a transient that nothing else outside them accesses. Laid out with them, its values stay
/// transposed instead of being copied into their layout.
bool only_feeds(StructuredSDFG& sdfg, size_t index, size_t first, size_t last) {
    auto& root = sdfg.root();
    auto [written, accessed] = containers_of(root.at(index));
    if (written.empty()) {
        return false;
    }
    for (auto& container : written) {
        if (!sdfg.is_transient(container)) {
            return false;
        }
    }
    for (size_t i = 0; i < root.size(); ++i) {
        if (i == index || (i >= first && i <= last) || is_bookkeeping(root.at(i))) {
            continue;
        }
        auto [_, others] = containers_of(root.at(i));
        for (auto& container : written) {
            if (others.contains(container)) {
                return false;
            }
        }
    }
    return true;
}

bool LaneLayoutPass::run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    auto& root = builder.subject().root();
    std::set<structured_control_flow::ControlFlowNode*> misaligned;
    for (size_t i = 0; i < root.size(); ++i) {
        auto nest = dynamic_cast<structured_control_flow::StructuredLoop*>(&root.at(i));
        // Stencils realign rows that are not whole PWORDs themselves, along their rows, which keeps neighbors apart.
        auto map = dynamic_cast<structured_control_flow::Map*>(nest);
        if (nest && !fills_pwords(*nest) && !constant_fill(*nest) &&
            !(map && legality::stencil_obstacle(builder.subject(), analysis_manager, *map).empty())) {
            misaligned.insert(nest);
        }
    }

    // Consecutive nests, with only allocations in between, hand each other their values in the same layout.
    std::vector<std::pair<structured_control_flow::ControlFlowNode*, structured_control_flow::ControlFlowNode*>> regions;
    for (size_t i = 0; i < root.size(); ++i) {
        if (!misaligned.contains(&root.at(i))) {
            continue;
        }
        size_t last = i;
        for (size_t k = i + 1; k < root.size() && (misaligned.contains(&root.at(k)) || is_bookkeeping(root.at(k)));
             ++k) {
            if (misaligned.contains(&root.at(k))) {
                last = k;
            }
        }
        regions.emplace_back(&root.at(i), &root.at(last));
        i = last;
    }
    // Nests before a region that only compute values for it join it, such as the product of a rotation's input that
    // loop distribution gave a nest of its own.
    auto& sdfg = builder.subject();
    auto joins = [&](structured_control_flow::ControlFlowNode& node, size_t first, size_t last) {
        auto nest = dynamic_cast<structured_control_flow::StructuredLoop*>(&node);
        auto map = dynamic_cast<structured_control_flow::Map*>(nest);
        return nest && !misaligned.contains(nest) && !constant_fill(*nest) &&
               !(map && legality::stencil_obstacle(sdfg, analysis_manager, *map).empty()) &&
               only_feeds(sdfg, root.index(node), first, last);
    };
    bool changed = false;
    for (auto& [first, last] : regions) {
        auto* extended = first;
        for (auto i = root.index(*first); i-- > 0;) {
            if (is_bookkeeping(root.at(i))) {
                continue;
            }
            if (!joins(root.at(i), root.index(*extended), root.index(*last))) {
                break;
            }
            extended = &root.at(i);
        }
        if (extended != first && relayout_region(builder, analysis_manager, *extended, *last)) {
            changed = true;
            continue;
        }
        changed |= relayout_region(builder, analysis_manager, *first, *last) ||
                   gather_region(builder, analysis_manager, *first, *last);
    }
    return changed;
}

} // namespace docc::target::axelera::passes
