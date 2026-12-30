#include "sdfg/scheduling/sdfg/remote_sdfg_scheduler.h"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <map>
#include <optional>
#include <ranges>
#include <set>
#include <utility>

#include <stdexcept>

#include <curl/curl.h>

#include "sdfg/analysis/analysis.h"
#include "sdfg/code_motion/transformations/move_child.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/loops/transformations/loop_tiling.h"
#include "sdfg/loops/transformations/map_collapse.h"
#include "sdfg/loops/transformations/map_pieces.h"
#include "sdfg/parallelization/transformations/loop_parallelization.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/reordering/transformations/loop_distribute.h"
#include "sdfg/reordering/transformations/scalar_expansion.h"
#include "sdfg/reordering/transformations/loop_interchange.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/structured_control_flow/while.h"
#include "sdfg/tiles/library_nodes/tile_copy_node.h"
#include "sdfg/tiles/transformations/local_storage.h"
#include "sdfg/tiles/transformations/overlapped_tiling.h"
#include "sdfg/tiles/transformations/tile_forwarding.h"
#include "sdfg/tiles/transformations/tile_fusion.h"
#include "sdfg/users/users.h"
#include "sdfg/util/utils_curl.h"
#include "sdfg/visitor/for_each.h"

namespace sdfg {
namespace scheduling {
namespace sdfg {

bool RemoteSDFGScheduler::schedule(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    bool changed = normalize(builder, analysis_manager);
    if (auto planned = plan_into(builder, analysis_manager)) {
        changed |= realize(builder, analysis_manager, *planned);
    }
    return changed;
}

namespace {

/// Names the steps of each subgraph that runs in every iteration of a sequential loop it does not count: the planner
/// names the top-level node around them, the loop, while the subgraph's loops are those of the steps in its body.
void resolve_steps(const builder::StructuredSDFGBuilder& builder, SDFGSchedule& schedule) {
    auto distributed = schedule.distributed();
    if (!distributed) {
        return;
    }
    for (auto& subgraph : schedule.subgraphs) {
        auto* part = subgraph.at(*distributed);
        if (!part) {
            continue;
        }
        auto variables = part->properties.value("loop_variables", nlohmann::json::object());
        if (!variables.is_object() || variables.empty()) {
            continue;
        }
        std::set<size_t> counted;
        for (auto& [loop, variable] : variables.items()) {
            counted.insert(std::stoull(loop));
        }
        std::vector<size_t> nodes;
        for (auto id : subgraph.nodes) {
            auto* loop = dynamic_cast<structured_control_flow::For*>(builder.find_element_by_id(id));
            if (!loop || counted.contains(id)) {
                nodes.push_back(id);
                continue;
            }
            for (size_t k = 0; k < loop->root().size(); ++k) {
                auto& step = loop->root().at(k);
                bool holds = false;
                std::function<void(structured_control_flow::ControlFlowNode&)> visit = [&](auto& node) {
                    if (auto* inner = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
                        holds |= counted.contains(inner->element_id());
                        visit(inner->root());
                    } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                        for (size_t i = 0; i < sequence->size(); ++i) {
                            visit(sequence->at(i));
                        }
                    }
                };
                visit(step);
                if (holds) {
                    nodes.push_back(step.element_id());
                }
            }
        }
        subgraph.nodes = std::move(nodes);
    }
}

/// The edges a level's properties record per loop (see plan), by element id.
std::unordered_map<size_t, std::int64_t> recorded_edges(const nlohmann::json& properties, const char* key) {
    std::unordered_map<size_t, std::int64_t> edges;
    if (auto found = properties.find(key); found != properties.end()) {
        for (auto& [loop, edge] : found->items()) {
            edges[std::stoull(loop)] = edge.get<std::int64_t>();
        }
    }
    return edges;
}

/// The constant iteration count of @p loop, 0 if it is not constant.
std::int64_t constant_iterations(const structured_control_flow::StructuredLoop& loop) {
    auto count = symbolic::expand(loop.num_iterations());
    if (count.is_null() || !SymEngine::is_a<SymEngine::Integer>(*count)) {
        return 0;
    }
    return SymEngine::down_cast<const SymEngine::Integer&>(*count).as_int();
}


/// Whether the step at @p index of @p sequence is a block that initializes a scalar the loop after it accesses, such
/// as a reduction's accumulator.
bool initializes_next(const StructuredSDFG& sdfg, structured_control_flow::Sequence& sequence, size_t index) {
    auto* block = dynamic_cast<structured_control_flow::Block*>(&sequence.at(index));
    auto* loop = index + 1 < sequence.size()
                     ? dynamic_cast<structured_control_flow::StructuredLoop*>(&sequence.at(index + 1))
                     : nullptr;
    if (!block || !loop || !block->dataflow().library_nodes().empty()) {
        return false;
    }
    std::set<std::string> written;
    for (auto* node : block->dataflow().data_nodes()) {
        if (block->dataflow().in_degree(*node) > 0 && dynamic_cast<const types::Scalar*>(&sdfg.type(node->data()))) {
            written.insert(node->data());
        }
    }
    if (written.empty()) {
        return false;
    }
    bool reads = false;
    visitor::for_each_block(*loop, [&](structured_control_flow::Block& inner) {
        for (auto* node : inner.dataflow().data_nodes()) {
            reads |= written.contains(node->data());
        }
    });
    return reads;
}

/**
 * Fuses the loops of @p sequence, and of the loops within, that @p tags tags alike: block or tile loops of one
 * subgraph's nodes at one level, over one variable. The steps between two such loops move out of the way where they
 * can (MoveChild); the two then fuse where their iterations' dependences allow (TileFusion).
 * @return whether it changed the SDFG
 */
bool fuse(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Sequence& sequence,
    std::unordered_map<size_t, std::string>& tags,
    const std::function<void(size_t first, size_t fused)>& fused = {}
) {
    bool changed = false;
    auto tag_of = [&](structured_control_flow::ControlFlowNode& node) -> const std::string* {
        auto found = tags.find(node.element_id());
        return found == tags.end() || !dynamic_cast<structured_control_flow::StructuredLoop*>(&node) ? nullptr
                                                                                                     : &found->second;
    };
    // The loops that fused with all they could: the steps moved ahead of one take its place, so the scan returns there.
    std::set<structured_control_flow::ControlFlowNode*> done;
    for (size_t i = 0; i < sequence.size(); ++i) {
        auto* tag = tag_of(sequence.at(i));
        if (!tag || done.contains(&sequence.at(i))) {
            continue;
        }
        auto wanted = *tag;
        auto start = i;
        // The loops that did not fuse with the first: moved next to it, they would take the place of another.
        std::set<structured_control_flow::ControlFlowNode*> rejected;
        for (size_t j = i + 1; j < sequence.size(); ++j) {
            auto* other = tag_of(sequence.at(j));
            if (!other || *other != wanted || rejected.contains(&sequence.at(j))) {
                continue;
            }
            auto& first = static_cast<structured_control_flow::StructuredLoop&>(sequence.at(i));
            auto& second = static_cast<structured_control_flow::StructuredLoop&>(sequence.at(j));
            // The steps between move ahead of the first loop, or the second next to it. A block initializing what
            // the loop after it reads, such as a reduction's accumulator, stays with the loop.
            for (size_t k = i + 1; k < sequence.index(second); ++k) {
                if (initializes_next(builder.subject(), sequence, k)) {
                    continue;
                }
                code_motion::transformations::MoveChild ahead(sequence.at(k), sequence.index(first));
                if (ahead.can_be_applied(builder, analysis_manager)) {
                    ahead.apply(builder, analysis_manager);
                    changed = true;
                }
            }
            i = sequence.index(first);
            if (sequence.index(second) != i + 1) {
                code_motion::transformations::MoveChild next(second, i + 1);
                if (!next.can_be_applied(builder, analysis_manager)) {
                    rejected.insert(&second);
                    j = sequence.index(second);
                    continue;
                }
                next.apply(builder, analysis_manager);
                changed = true;
            }
            transformations::TileFusion fusion(first, second);
            if (!fusion.can_be_applied(builder, analysis_manager) || fusion.radius() != 0) {
                rejected.insert(&second);
                j = sequence.index(second);
                continue;
            }
            auto first_id = first.element_id();
            fusion.apply(builder, analysis_manager);
            analysis_manager.invalidate_all();
            changed = true;
            tags[fusion.fused_loop()->element_id()] = wanted;
            if (fused) {
                fused(first_id, fusion.fused_loop()->element_id());
            }
            i = sequence.index(*fusion.fused_loop());
            j = i;
        }
        done.insert(&sequence.at(i));
        if (i > start) {
            i = start - 1;
        }
    }
    for (size_t i = 0; i < sequence.size(); ++i) {
        if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&sequence.at(i))) {
            changed |= fuse(builder, analysis_manager, loop->root(), tags, fused);
        }
    }
    return changed;
}
/**
 * Expands every transient scalar that more than one piece of @p loop's body accesses, such as a reduction's
 * accumulator from its initialization through the reduction to a store, into an element per iteration (see
 * ScalarExpansion), so that LoopDistribute can split the body into the pieces. @p pieces holds the indices of the
 * children that start a piece, the first child's implied; scalars the children of one piece hand each other stay
 * scalars. Returns per scalar expanded the array it became; none, and @p loop unchanged, if a scalar cannot be.
 */
std::optional<std::vector<std::pair<std::string, std::string>>> expand_handed(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop,
    const std::set<size_t>& pieces
) {
    auto& sdfg = builder.subject();
    // The transient scalars more than one piece accesses, with an access node of each.
    std::map<std::string, std::set<size_t>> accessing;
    std::map<std::string, const data_flow::AccessNode*> accesses;
    auto& users = analysis_manager.get<users::Users>();
    size_t piece = 0;
    for (size_t i = 0; i < loop.root().size(); ++i) {
        if (i > 0 && pieces.contains(i)) {
            ++piece;
        }
        users::UsersView child(users, loop.root().at(i));
        for (auto* use : child.uses()) {
            auto& container = use->container();
            if (!sdfg.is_transient(container) || !dynamic_cast<const types::Scalar*>(&sdfg.type(container))) {
                continue;
            }
            accessing[container].insert(piece);
            if (auto* access = dynamic_cast<const data_flow::AccessNode*>(use->element())) {
                accesses.emplace(container, access);
            }
        }
    }
    std::vector<std::string> handed;
    for (auto& [container, accessed_in] : accessing) {
        if (accessed_in.size() > 1 && container != loop.indvar()->get_name()) {
            if (!accesses.contains(container)) {
                return std::nullopt;
            }
            handed.push_back(container);
        }
    }
    for (auto& scalar : handed) {
        reordering::transformations::ScalarExpansion expansion(loop, *accesses.at(scalar));
        if (!expansion.can_be_applied(builder, analysis_manager)) {
            return std::nullopt;
        }
    }
    std::vector<std::pair<std::string, std::string>> expansions;
    for (auto& scalar : handed) {
        reordering::transformations::ScalarExpansion expansion(loop, *accesses.at(scalar));
        if (!expansion.can_be_applied(builder, analysis_manager)) {
            throw std::runtime_error("RemoteSDFGScheduler: expanding " + scalar + " no longer applies");
        }
        expansion.apply(builder, analysis_manager);
        expansions.emplace_back(scalar, expansion.expanded_container());
    }
    return expansions;
}

} // namespace

bool RemoteSDFGScheduler::realize(
    builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager, const SDFGSchedule& schedule
) const {
    auto distributed = schedule.distributed();
    if (!distributed) {
        return false;
    }
    auto& processors = schedule.levels.at(*distributed);
    bool changed = false;
    // Per top-level node, the edges each level cuts its loops into: the processors' blocks, then the tiles of each
    // level inwards. A nest that holds statements of several subgraphs takes each loop's cuts from the subgraph that
    // distributes over the most processors.
    std::vector<const Subgraph*> order;
    for (auto& subgraph : schedule.subgraphs) {
        order.push_back(&subgraph);
    }
    auto distribution = [&](const Subgraph* subgraph) {
        std::int64_t processors_used = 1;
        if (auto* part = subgraph->at(*distributed)) {
            auto variables = part->properties.value("variables", nlohmann::json::object());
            for (auto& [variable, split] : variables.items()) {
                processors_used *= split.get<std::int64_t>();
            }
        }
        return processors_used;
    };
    std::ranges::stable_sort(order, std::greater<>(), distribution);
    std::vector<size_t> nodes;
    std::unordered_map<size_t, std::vector<std::unordered_map<size_t, std::int64_t>>> node_cuts;
    // Per node, the subgraph it realizes, the variable each of its loops counts, and per variable how many of the
    // subgraph's nodes count it: their tile loops run outermost, so that the nodes' tiles fuse.
    std::unordered_map<size_t, const Subgraph*> node_subgraph;
    std::unordered_map<size_t, std::unordered_map<size_t, std::string>> node_variables;
    std::unordered_map<const Subgraph*, std::map<std::string, std::int64_t>> shared;
    // Per subgraph, the level of each of its cuts: the processors' blocks, then the tiles of each level it uses.
    std::unordered_map<const Subgraph*, std::vector<size_t>> cut_levels;
    for (auto* subgraph : order) {
        auto* part = subgraph->at(*distributed);
        if (!part) {
            continue;
        }
        std::vector<std::unordered_map<size_t, std::int64_t>> cuts{recorded_edges(part->properties, "blocks")};
        auto& levels_cut = cut_levels[subgraph];
        levels_cut.push_back(*distributed);
        for (size_t level = *distributed; level < schedule.levels.size(); ++level) {
            if (auto* tiled = subgraph->at(level)) {
                cuts.push_back(recorded_edges(tiled->properties, "loops"));
                levels_cut.push_back(level);
            }
        }
        std::unordered_map<size_t, std::string> variables;
        if (auto found = part->properties.find("loop_variables"); found != part->properties.end()) {
            for (auto& [loop, variable] : found->items()) {
                variables[std::stoull(loop)] = variable.get<std::string>();
            }
        }
        for (auto id : subgraph->nodes) {
            if (node_subgraph.try_emplace(id, subgraph).second) {
                node_variables[id] = variables;
            }
        }
        for (auto id : subgraph->nodes) {
            auto [merged, inserted] = node_cuts.try_emplace(id, cuts.size());
            if (inserted) {
                nodes.push_back(id);
            }
            merged->second.resize(std::max(merged->second.size(), cuts.size()));
            for (size_t cut = 0; cut < cuts.size(); ++cut) {
                for (auto& [loop, edge] : cuts[cut]) {
                    merged->second[cut].try_emplace(loop, edge);
                }
            }
        }
    }
    // Per array realize expands a scalar into, the scalar.
    std::unordered_map<std::string, std::string> expanded;
    // A step whose plan cuts a loop in one of several children of its body, such as a reduction between its
    // initialization and its store, is cut only as a perfect nest: the child keeps the step's loop, and the children
    // before and after it get loops of their own, steps of the same subgraph alike, once the scalars the children hand
    // each other have an element per iteration (see expand_handed).
    for (auto id : std::vector<size_t>(nodes)) {
        auto* top = dynamic_cast<structured_control_flow::StructuredLoop*>(builder.find_element_by_id(id));
        if (!top || top->root().size() < 2) {
            continue;
        }
        auto& cuts = node_cuts.at(id);
        auto cut_inside = [&](structured_control_flow::ControlFlowNode& child) {
            bool found = false;
            std::function<void(structured_control_flow::ControlFlowNode&)> visit = [&](auto& node) {
                if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
                    for (auto& edges : cuts) {
                        auto edge = edges.find(loop->element_id());
                        found |= edge != edges.end() && edge->second < constant_iterations(*loop);
                    }
                    visit(loop->root());
                } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                    for (size_t k = 0; k < sequence->size(); ++k) {
                        visit(sequence->at(k));
                    }
                }
            };
            visit(child);
            return found;
        };
        std::optional<size_t> cut_child;
        for (size_t k = 0; k < top->root().size(); ++k) {
            if (cut_inside(top->root().at(k))) {
                cut_child = cut_child ? std::optional<size_t>() : std::optional(k);
                if (!cut_child) {
                    break;
                }
            }
        }
        if (!cut_child) {
            continue;
        }
        // The pieces LoopDistribute leaves: the children before the cut one, it, and those after it.
        std::set<size_t> piece_starts{*cut_child, *cut_child + 1};
        auto expansions = expand_handed(builder, analysis_manager, *top, piece_starts);
        if (!expansions) {
            continue;
        }
        for (auto& [scalar, array] : *expansions) {
            expanded[array] = scalar;
        }
        analysis_manager.invalidate_all();
        auto& parent = static_cast<structured_control_flow::Sequence&>(*top->get_parent());
        bool prefix = *cut_child > 0;
        bool suffix = *cut_child + 1 < top->root().size();
        reordering::transformations::LoopDistribute distribute(*top, top->root().at(*cut_child));
        if (!distribute.can_be_applied(builder, analysis_manager)) {
            continue;
        }
        distribute.apply(builder, analysis_manager);
        analysis_manager.invalidate_all();
        changed = true;
        auto at = parent.index(*top);
        std::vector<size_t> pieces;
        if (prefix) {
            pieces.push_back(parent.at(at - 1).element_id());
        }
        if (suffix) {
            pieces.push_back(parent.at(at + 1).element_id());
        }
        for (auto piece : pieces) {
            nodes.push_back(piece);
            node_subgraph[piece] = node_subgraph.at(id);
            auto variables = node_variables.at(id);
            if (auto found = variables.find(id); found != variables.end()) {
                variables[piece] = found->second;
            }
            node_variables[piece] = std::move(variables);
            auto piece_cuts = node_cuts.at(id);
            for (auto& edges : piece_cuts) {
                if (auto edge = edges.find(id); edge != edges.end()) {
                    edges[piece] = edge->second;
                }
            }
            node_cuts[piece] = std::move(piece_cuts);
        }
    }
    // The variables of each node: those of the loops of its nest that the plan names.
    std::unordered_map<size_t, std::set<std::string>> counted;
    for (auto id : nodes) {
        auto variables = node_variables.find(id);
        auto* step = dynamic_cast<structured_control_flow::ControlFlowNode*>(builder.find_element_by_id(id));
        if (variables == node_variables.end() || !step) {
            continue;
        }
        std::function<void(structured_control_flow::ControlFlowNode&)> visit = [&](auto& node) {
            if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
                if (auto found = variables->second.find(loop->element_id()); found != variables->second.end()) {
                    counted[id].insert(found->second);
                }
                visit(loop->root());
            } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                for (size_t k = 0; k < sequence->size(); ++k) {
                    visit(sequence->at(k));
                }
            }
        };
        visit(*step);
        for (auto& variable : counted[id]) {
            ++shared[node_subgraph.at(id)][variable];
        }
    }
    // Per block or tile loop, by element id: its subgraph, level and variable. Loops alike fuse.
    std::unordered_map<size_t, std::string> tags;
    // A time loop whose steps the plan runs in bands of overlapping tiles (see OverlappedTiling, the "time_tiling" of
    // their subgraph): a band's tiles are the processors' blocks, each of which keeps its tile's rows in its memory
    // for the band. Its steps need no further cuts.
    std::set<size_t> banded;
    std::unordered_map<size_t, BandedTiles> banded_tiles;
    for (auto id : nodes) {
        auto* step = dynamic_cast<structured_control_flow::ControlFlowNode*>(builder.find_element_by_id(id));
        if (!step || banded.contains(id)) {
            continue;
        }
        auto* subgraph = node_subgraph.at(id);
        auto* planned = subgraph->at(*distributed);
        nlohmann::json tiling = planned ? planned->properties.value("time_tiling", nlohmann::json()) : nlohmann::json();
        if (tiling.is_null()) {
            continue;
        }
        // The plan names the time loop, or the steps in its body.
        auto* time = dynamic_cast<structured_control_flow::For*>(step);
        if (!time || std::ranges::any_of(std::views::iota(size_t{0}, time->root().size()), [&](size_t k) {
                return !dynamic_cast<structured_control_flow::StructuredLoop*>(&time->root().at(k));
            })) {
            auto* body = dynamic_cast<structured_control_flow::Sequence*>(step->get_parent());
            time = body ? dynamic_cast<structured_control_flow::For*>(body->get_parent()) : nullptr;
        }
        if (!time) {
            continue;
        }
        auto& body = time->root();
        std::vector<size_t> steps{time->element_id()};
        for (size_t k = 0; k < body.size(); ++k) {
            steps.push_back(body.at(k).element_id());
        }
        // A tiling that does not apply leaves the subgraph to the target, as an unplanned one.
        banded.insert(steps.begin(), steps.end());
        banded.insert(id);
        if (body.size() == 0) {
            continue;
        }
        auto height = tiling.value("height", std::int64_t{0});
        auto width = tiling.value("width", std::int64_t{0});
        auto* first = dynamic_cast<structured_control_flow::StructuredLoop*>(&body.at(0));
        if (width <= 0 && first) {
            auto extent = constant_iterations(*first);
            width = extent > 0 ? (extent + processors.processors - 1) / processors.processors : 0;
        }
        if (height <= 0 || width <= 0) {
            continue;
        }
        // A target that replays loops stages the tiles itself, as it stages other blocks.
        // Tiles from the origin the plan names, where their boundaries fall on whole aligned vectors.
        std::optional<std::int64_t> origin;
        if (auto found = tiling.find("origin"); found != tiling.end()) {
            origin = found->get<std::int64_t>();
        }
        transformations::OverlappedTiling overlapped(*time, width, height, replays_loops(), replays_loops(), origin);
        if (!overlapped.can_be_applied(builder, analysis_manager)) {
            continue;
        }
        overlapped.apply(builder, analysis_manager);
        analysis_manager.invalidate_all();
        // A target that replays loops runs every tile's loops alike: edge tiles, which clip the rows, apart.
        BandedTiles tiles{overlapped.owned(), {}};
        if (replays_loops()) {
            loops::transformations::MapPieces pieces(*overlapped.tile_map());
            if (pieces.can_be_applied(builder, analysis_manager)) {
                tiles.pieces = pieces.ranges();
                pieces.apply(builder, analysis_manager);
                analysis_manager.invalidate_all();
            }
            banded_tiles[overlapped.tile_map()->element_id()] = std::move(tiles);
        }
        tags[overlapped.tile_map()->element_id()] = std::to_string(subgraph - schedule.subgraphs.data()) + "/0/";
        changed = true;
    }
    {
        for (auto id : nodes) {
            if (banded.contains(id)) {
                continue;
            }
            auto& cuts = node_cuts.at(id);
            auto* subgraph = node_subgraph.at(id);
            auto& variables = node_variables.at(id);
            auto variable_of = [&](size_t loop) {
                auto found = variables.find(loop);
                return found == variables.end() ? std::string() : found->second;
            };
            auto rank = [&](size_t loop) {
                auto& counts = shared[subgraph];
                auto found = counts.find(variable_of(loop));
                return found == counts.end() ? std::int64_t{0} : found->second;
            };
            // The step, at the top level or in the body of a sequential loop.
            auto* top = dynamic_cast<structured_control_flow::StructuredLoop*>(builder.find_element_by_id(id));
            if (!top) {
                continue;
            }
            // A sequential loop around several steps of the subgraph that the plan counts and no access indexes, a
            // time loop the processors' blocks run all iterations of (see partition), first fuses the steps' loops over
            // each variable: one nest then holds them.
            std::set<size_t> prefused;
            auto time_loop = [&] {
                bool indexed = false;
                visitor::for_each_block(top->root(), [&](structured_control_flow::Block& block) {
                    for (auto& memlet : block.dataflow().edges()) {
                        for (auto& index : memlet.subset()) {
                            indexed |= symbolic::uses(index, top->indvar());
                        }
                    }
                });
                return !indexed;
            };
            if (dynamic_cast<structured_control_flow::For*>(top) && top->root().size() > 1 &&
                variables.contains(top->element_id()) && time_loop()) {
                auto by_variable = variables;
                changed |= fuse(builder, analysis_manager, top->root(), by_variable, [&](size_t first, size_t fused) {
                    prefused.insert(fused);
                    if (auto found = variables.find(first); found != variables.end()) {
                        variables[fused] = found->second;
                    }
                    for (auto& edges : cuts) {
                        if (auto found = edges.find(first); found != edges.end()) {
                            edges[fused] = found->second;
                        }
                    }
                });
                // Steps that do not fuse, such as stencils that read what the previous step wrote at other elements,
                // still run all iterations in one block if no cut splits their loops, as on one processor that keeps
                // the arrays: the block, a map of one iteration around the time loop, is the subgraph's program.
                // Only steps that are loops, none of whose library nodes the time loop's counter selects data for.
                bool whole = top->root().size() > 1;
                for (size_t k = 0; k < top->root().size(); ++k) {
                    whole &= dynamic_cast<structured_control_flow::StructuredLoop*>(&top->root().at(k)) != nullptr;
                }
                visitor::for_each_block(top->root(), [&](structured_control_flow::Block& block) {
                    for (auto* library : block.dataflow().library_nodes()) {
                        whole &= !library->symbols().contains(top->indvar());
                    }
                });
                for (auto& edges : cuts) {
                    for (auto& [loop, edge] : edges) {
                        auto* cut =
                            dynamic_cast<structured_control_flow::StructuredLoop*>(builder.find_element_by_id(loop));
                        whole &= !cut || edge >= constant_iterations(*cut);
                    }
                }
                if (whole) {
                    auto& parent = static_cast<structured_control_flow::Sequence&>(*top->get_parent());
                    auto counter = builder.find_new_name("_block");
                    builder.add_container(counter, types::Scalar(types::PrimitiveType::Int64));
                    auto block = symbolic::symbol(counter);
                    auto& blocks = builder.add_map_before(
                        parent,
                        *top,
                        block,
                        symbolic::Lt(block, symbolic::one()),
                        symbolic::zero(),
                        symbolic::add(block, symbolic::one()),
                        structured_control_flow::ScheduleType_Sequential::create(),
                        top->debug_info()
                    );
                    builder.move_child(parent, parent.index(*top), blocks.root());
                    analysis_manager.invalidate_all();
                    tags[blocks.element_id()] = std::to_string(subgraph - schedule.subgraphs.data()) + "/0/";
                    changed = true;
                    continue;
                }
            }
            // The nest's loops, outermost first, as far as each holds only the next; per loop, the element id of the
            // original loop it is the point loop of, if it is one.
            std::vector<structured_control_flow::StructuredLoop*> nest{top};
            while (nest.back()->root().size() == 1) {
                auto* inner = dynamic_cast<structured_control_flow::StructuredLoop*>(&nest.back()->root().at(0));
                if (!inner) {
                    break;
                }
                nest.push_back(inner);
            }
            // Loops without dependences across their iterations become maps, which processors can split and tiles
            // can move across.
            for (auto& loop : nest) {
                auto* sequential = dynamic_cast<structured_control_flow::For*>(loop);
                if (!sequential) {
                    continue;
                }
                transformations::LoopParallelization parallel(*sequential);
                if (parallel.can_be_applied(builder, analysis_manager)) {
                    parallel.apply(builder, analysis_manager);
                    analysis_manager.invalidate_all();
                    loop = parallel.map();
                    changed = true;
                }
            }
            std::vector<std::optional<size_t>> points;
            std::unordered_map<size_t, std::int64_t> extents;
            for (auto* loop : nest) {
                points.push_back(loop->element_id());
                extents[loop->element_id()] = constant_iterations(*loop);
            }
            auto originals = points;
            // The tile loops of a level run those of the variables more of the subgraph's nodes count first, whose
            // tiles then fuse; at a level the target stages tiles in, those that keep fewer bytes of the level's tiles
            // staged across their iterations come first (see plan).
            auto& levels_of_cuts = cut_levels.at(subgraph);
            auto order_for = [&](size_t cut) {
                const nlohmann::json* reuse = nullptr;
                auto* part = cut < levels_of_cuts.size() ? subgraph->at(levels_of_cuts[cut]) : nullptr;
                if (part && staging_storage(schedule.levels.at(levels_of_cuts[cut]))) {
                    if (auto found = part->properties.find("reuse"); found != part->properties.end()) {
                        reuse = &*found;
                    }
                }
                auto reused = [&](size_t loop) {
                    auto found = reuse ? reuse->find(variable_of(loop)) : nlohmann::json::const_iterator{};
                    return reuse && found != reuse->end() ? found->template get<std::int64_t>() : std::int64_t{0};
                };
                std::ranges::stable_sort(originals, [&](auto& a, auto& b) {
                    auto ra = reused(*a), rb = reused(*b);
                    return ra != rb ? ra < rb : rank(*a) > rank(*b);
                });
            };
            // Per loop of the nest: the original loop it counts part of, and the level it is a tile loop of.
            std::vector<size_t> origins;
            for (auto& point : points) {
                origins.push_back(*point);
            }
            std::vector<std::optional<size_t>> levels(nest.size());
            size_t band = 0;
            bool stuck = false;
            // The processors' blocks divide a loop evenly, one block each; tiles inside them may leave a ragged last
            // tile, as a plan padded to a unit's granule does (whose copies the target clips).
            auto cuts_loop = [&](size_t cut, size_t original) {
                auto edge = cuts[cut].find(original);
                auto extent = extents[original];
                return edge != cuts[cut].end() && edge->second > 0 && edge->second < extent &&
                       (cut > 0 || extent % edge->second == 0);
            };
            // A nest no processor splits still runs as one block: its outermost loop, if a map, gets a block loop of
            // one iteration, which the subgraph's program runs over. So does one whose block covers it, as a plan's
            // range padded to a unit's granule does.
            std::optional<size_t> whole_block;
            if (!nest.empty() && dynamic_cast<structured_control_flow::Map*>(nest.front()) &&
                std::ranges::none_of(originals, [&](auto& original) {
                    return cuts_loop(0, *original);
                })) {
                if (auto edge = cuts[0].find(*points.front());
                    edge != cuts[0].end() && edge->second >= extents[*points.front()]) {
                    whole_block = *points.front();
                }
            }
            for (size_t cut = 0; cut < cuts.size() && !stuck; ++cut) {
                order_for(cut);
                size_t placed = 0;
                for (auto& original : originals) {
                    auto edge = cuts[cut].find(*original);
                    auto extent = extents[*original];
                    if (!cuts_loop(cut, *original) && !(cut == 0 && whole_block == *original)) {
                        continue;
                    }
                    auto at = std::ranges::find(points, original) - points.begin();
                    // A whole block covers the loop, however far a padded plan reaches past it.
                    auto size = cut == 0 && whole_block == *original ? std::min(edge->second, extent) : edge->second;
                    // Tiles of one iteration of a loop around the next: the loop counts them itself. A loop around
                    // more, such as a reduction with its initialization, keeps a loop of one iteration around it.
                    bool perfect = nest[at]->root().size() == 1 &&
                                   dynamic_cast<structured_control_flow::StructuredLoop*>(&nest[at]->root().at(0));
                    if (size == 1 && perfect) {
                        points[at] = std::nullopt;
                        levels[at] = cut;
                    } else {
                        loops::transformations::LoopTiling tiling(*nest[at], static_cast<size_t>(size));
                        if (!tiling.can_be_applied(builder, analysis_manager)) {
                            stuck = true;
                            break;
                        }
                        tiling.apply(builder, analysis_manager);
                        analysis_manager.invalidate_all();
                        changed = true;
                        nest[at] = tiling.outer_loop();
                        points[at] = std::nullopt;
                        nest.insert(nest.begin() + at + 1, tiling.inner_loop());
                        points.insert(points.begin() + at + 1, original);
                        origins.insert(origins.begin() + at + 1, *original);
                        levels[at] = cut;
                        levels.insert(levels.begin() + at + 1, std::nullopt);
                    }
                    extents[*original] = size;
                    // The tile loop moves out past the loops of this level's band.
                    for (auto t = static_cast<size_t>(at); t > band + placed && !stuck; --t) {
                        reordering::transformations::LoopInterchange interchange(*nest[t - 1], *nest[t]);
                        if (!interchange.can_be_applied(builder, analysis_manager)) {
                            stuck = true;
                            break;
                        }
                        interchange.apply(builder, analysis_manager);
                        analysis_manager.invalidate_all();
                        nest[t - 1] = interchange.new_outer_loop();
                        nest[t] = interchange.new_inner_loop();
                        std::swap(points[t - 1], points[t]);
                        std::swap(origins[t - 1], origins[t]);
                        std::swap(levels[t - 1], levels[t]);
                    }
                    if (stuck) {
                        break;
                    }
                    ++placed;
                }
                band += placed;
            }
            auto index = std::to_string(subgraph - schedule.subgraphs.data());
            for (size_t k = 0; k < nest.size(); ++k) {
                if (!levels[k]) {
                    continue;
                }
                tags[nest[k]->element_id()] = index + "/" + std::to_string(*levels[k]) + "/" + variable_of(origins[k]);
            }
            // The steps' point loops fused only for the nest split again, innermost first, as those of a subgraph's
            // steps elsewhere stay apart.
            for (size_t k = nest.size(); k-- > 0;) {
                if (levels[k] || !points[k] || !prefused.contains(*points[k])) {
                    continue;
                }
                // Distributing keeps the first step in the loop and moves the others into a loop after it.
                for (auto* loop = nest[k]; loop && loop->root().size() > 1;) {
                    reordering::transformations::LoopDistribute distribute(*loop);
                    if (!distribute.can_be_applied(builder, analysis_manager)) {
                        break;
                    }
                    distribute.apply(builder, analysis_manager);
                    analysis_manager.invalidate_all();
                    changed = true;
                    auto* parent = static_cast<structured_control_flow::Sequence*>(loop->get_parent());
                    auto next = parent->index(*loop) + 1;
                    loop = next < parent->size()
                               ? dynamic_cast<structured_control_flow::StructuredLoop*>(&parent->at(next))
                               : nullptr;
                }
            }
        }
    }
    changed |= fuse(builder, analysis_manager, builder.subject().root(), tags);
    // The processors' blocks of each program run as one map, once the steps' blocks fused: collapsed, a block's
    // counters are quotients and remainders of one, which tile fusion does not compare.
    auto blocks_cut = [&](structured_control_flow::ControlFlowNode& node) {
        auto found = tags.find(node.element_id());
        if (found == tags.end() || !dynamic_cast<structured_control_flow::Map*>(&node)) {
            return false;
        }
        auto first = found->second.find('/');
        return found->second.substr(first + 1, found->second.find('/', first + 1) - first - 1) == "0";
    };
    // The programs of each sequence of steps: the top level's and those of the bodies of sequential loops.
    std::vector<structured_control_flow::Map*> programs;
    std::function<void(structured_control_flow::Sequence&)> find_programs =
        [&](structured_control_flow::Sequence& sequence) {
            for (size_t i = 0; i < sequence.size(); ++i) {
                if (blocks_cut(sequence.at(i))) {
                    programs.push_back(static_cast<structured_control_flow::Map*>(&sequence.at(i)));
                } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&sequence.at(i))) {
                    find_programs(loop->root());
                } else if (auto* loop = dynamic_cast<structured_control_flow::While*>(&sequence.at(i))) {
                    find_programs(loop->root());
                }
            }
        };
    find_programs(builder.subject().root());
    for (auto* blocks : programs) {
        size_t band = 1;
        for (auto* loop = blocks; loop->root().size() == 1 && blocks_cut(loop->root().at(0)); ++band) {
            loop = static_cast<structured_control_flow::Map*>(&loop->root().at(0));
        }
        if (band > 1) {
            loops::transformations::MapCollapse collapse(*blocks, band);
            if (collapse.can_be_applied(builder, analysis_manager)) {
                auto tag = tags.at(blocks->element_id());
                collapse.apply(builder, analysis_manager);
                analysis_manager.invalidate_all();
                blocks = collapse.collapsed_loop();
                tags[blocks->element_id()] = tag;
                changed = true;
            }
        }
        parallelize(builder, *blocks, processors);
    }
    changed |= stage(builder, analysis_manager, schedule, tags, cut_levels, banded_tiles, expanded);
    return changed;
}

bool RemoteSDFGScheduler::stage(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    const SDFGSchedule& schedule,
    const std::unordered_map<size_t, std::string>& tags,
    const std::unordered_map<const Subgraph*, std::vector<size_t>>& cut_levels,
    const std::unordered_map<size_t, BandedTiles>& banded,
    const std::unordered_map<std::string, std::string>& expanded
) const {
    // The subgraph and cut of a block or tile loop, from its tag (see realize).
    auto tag_of = [&](structured_control_flow::ControlFlowNode& node) -> std::optional<std::pair<size_t, size_t>> {
        auto found = tags.find(node.element_id());
        if (found == tags.end() || !dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
            return std::nullopt;
        }
        auto first = found->second.find('/');
        auto second = found->second.find('/', first + 1);
        return std::pair{
            std::stoull(found->second.substr(0, first)),
            std::stoull(found->second.substr(first + 1, second - first - 1))
        };
    };
    bool changed = false;
    // Whether the accesses to @p container in @p loop reach the same elements in every iteration: their subsets
    // count none of the loop's own counter or of the loops inside whose ranges depend on it.
    auto invariant = [&](structured_control_flow::StructuredLoop& loop, const std::string& container) {
        std::set<std::string> varying{loop.indvar()->get_name()};
        std::function<void(structured_control_flow::ControlFlowNode&)> collect = [&](auto& node) {
            if (auto* inner = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
                auto range = symbolic::atoms(inner->condition());
                auto first = symbolic::atoms(inner->init());
                range.insert(first.begin(), first.end());
                if (std::ranges::any_of(range, [&](auto& symbol) {
                        return varying.contains(symbol->get_name());
                    })) {
                    varying.insert(inner->indvar()->get_name());
                }
                collect(inner->root());
            } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                for (size_t k = 0; k < sequence->size(); ++k) {
                    collect(sequence->at(k));
                }
            }
        };
        collect(loop.root());
        bool same = true;
        visitor::for_each_block(loop, [&](structured_control_flow::Block& block) {
            for (auto& memlet : block.dataflow().edges()) {
                auto* src = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
                auto* dst = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
                if (!(src && src->data() == container) && !(dst && dst->data() == container)) {
                    continue;
                }
                for (auto& index : memlet.subset()) {
                    for (auto& symbol : symbolic::atoms(index)) {
                        same &= !varying.contains(symbol->get_name());
                    }
                }
            }
        });
        return same;
    };
    // The level and tier a block or tile loop's steps stage their tiles in, and the containers they stage.
    struct Staging {
        const SubgraphLevel* part = nullptr;
        std::optional<types::StorageType> storage;
        std::set<std::string> containers;
    };
    auto staging_of = [&](std::pair<size_t, size_t> tag) -> std::optional<Staging> {
        auto& subgraph = schedule.subgraphs.at(tag.first);
        auto levels = cut_levels.find(&subgraph);
        if (levels == cut_levels.end()) {
            return std::nullopt;
        }
        Staging staging;
        for (size_t cut = std::min(tag.second + 1, levels->second.size()); cut-- > 0;) {
            auto level = levels->second[cut];
            staging.storage = staging_storage(schedule.levels.at(level));
            staging.part = subgraph.at(level);
            if (staging.storage && staging.part) {
                break;
            }
            staging.part = nullptr;
        }
        if (!staging.part) {
            return std::nullopt;
        }
        // The steps reach all they access through the tier: their tiles, and like those, the containers this or an
        // outer level keeps for the whole subgraph. The steps may split those over the processors differently, so
        // they hand them on through the level outside.
        for (auto& [container, extents] : staging.part->tiles) {
            staging.containers.insert(container);
        }
        for (auto& level : subgraph.levels) {
            if (level.level <= staging.part->level) {
                staging.containers.insert(level.resident.begin(), level.resident.end());
            }
        }
        for (auto& [array, scalar] : expanded) {
            if (staging.containers.contains(scalar)) {
                staging.containers.insert(array);
            }
        }
        return staging;
    };
    // Stages the tiles the loops of @p body access, those @p stages accepts, then hands tiles on between them.
    auto stage_body =
        [&](structured_control_flow::Sequence& body,
            const Staging& staging,
            const std::function<bool(structured_control_flow::StructuredLoop&, const std::string&)>& stages) {
            for (size_t k = 0; k < body.size(); ++k) {
                auto* point = dynamic_cast<structured_control_flow::StructuredLoop*>(&body.at(k));
                if (!point) {
                    continue;
                }
                for (auto& container : staging.containers) {
                    if (!stages(*point, container)) {
                        continue;
                    }
                    // The first access of the container in the loop, found anew after each copy the loop gains.
                    const data_flow::AccessNode* access = nullptr;
                    visitor::for_each_block(*point, [&](structured_control_flow::Block& block) {
                        for (auto* node : block.dataflow().data_nodes()) {
                            if (!access && node->data() == container) {
                                access = node;
                            }
                        }
                    });
                    if (!access) {
                        continue;
                    }
                    transformations::LocalStorage local(*point, *access, false, false, false, staging.storage);
                    if (!local.can_be_applied(builder, analysis_manager)) {
                        continue;
                    }
                    local.apply(builder, analysis_manager);
                    analysis_manager.invalidate_all();
                    changed = true;
                }
                k = body.index(*point);
            }
            // A map over a ragged last tile, `v < min(edge, extent - tile)`, that accesses only the tier's buffers runs
            // the whole tile: the buffers hold whole tiles and the copies clip to the tile's elements, so what it
            // computes past them goes nowhere. Its steps then run alike in every tile.
            auto& tier_sdfg = builder.subject();
            // The extent the tier's buffers that @p map accesses pad the dimension its counter indexes to, if it
            // counts from zero, accesses only them, and each it indexes at its counter alone in one dimension of the
            // same padded extent past its count. Buffers it reads without its counter, it reads alike in every
            // iteration; it writes only those it indexes.
            auto padded_extent = [&](structured_control_flow::Map& map) -> std::optional<std::int64_t> {
                auto count = symbolic::constant(symbolic::expand(map.num_iterations()));
                if (!count || !symbolic::eq(map.init(), symbolic::zero())) {
                    return std::nullopt;
                }
                std::optional<std::int64_t> extent;
                bool fits = true;
                visitor::for_each_block(map.root(), [&](structured_control_flow::Block& block) {
                    for (auto& memlet : block.dataflow().edges()) {
                        for (auto* end : {&memlet.src(), &memlet.dst()}) {
                            auto* access = dynamic_cast<const data_flow::AccessNode*>(end);
                            if (!access || dynamic_cast<const data_flow::ConstantNode*>(access) ||
                                !tier_sdfg.exists(access->data())) {
                                continue;
                            }
                            auto& type = tier_sdfg.type(access->data());
                            if (dynamic_cast<const types::Scalar*>(&type)) {
                                continue;
                            }
                            if (!(type.storage_type() == staging.storage)) {
                                fits = false;
                                continue;
                            }
                            // The dimension the counter indexes, through the buffer's nested arrays.
                            const types::IType* level = &type;
                            bool indexed = false;
                            for (auto& index : memlet.subset()) {
                                auto* array = dynamic_cast<const types::Array*>(level);
                                if (!array) {
                                    break;
                                }
                                if (symbolic::uses(index, map.indvar())) {
                                    auto dims = symbolic::constant(array->num_elements());
                                    fits &= !indexed && symbolic::eq(index, map.indvar()) && dims && *dims > *count &&
                                            (!extent || *extent == *dims);
                                    extent = dims;
                                    indexed = true;
                                }
                                level = &array->element_type();
                            }
                            fits &= indexed || end == &memlet.src();
                        }
                    }
                });
                return fits && extent ? extent : std::nullopt;
            };
            std::function<void(structured_control_flow::ControlFlowNode&)> whole_tiles = [&](auto& node) {
                if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                    for (size_t i = 0; i < sequence->size(); ++i) {
                        whole_tiles(sequence->at(i));
                    }
                    return;
                }
                auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node);
                if (!loop) {
                    return;
                }
                whole_tiles(loop->root());
                auto* map = dynamic_cast<structured_control_flow::Map*>(loop);
                auto bound = map ? map->canonical_bound() : symbolic::Expression();
                if (map && !bound.is_null() && !SymEngine::is_a<SymEngine::Min>(*bound) &&
                    symbolic::eq(map->stride(), symbolic::one())) {
                    // A map over fewer elements than the tier's buffers pad the dimension it indexes to, such as rows
                    // that end in a partial vector, runs over the padding too: what it computes there goes nowhere.
                    if (auto padded = padded_extent(*map)) {
                        builder.update_loop(
                            *map,
                            map->indvar(),
                            symbolic::Lt(map->indvar(), symbolic::integer(*padded)),
                            map->init(),
                            map->update()
                        );
                        analysis_manager.invalidate_all();
                        changed = true;
                    }
                    return;
                }
                if (!map || bound.is_null() || !SymEngine::is_a<SymEngine::Min>(*bound) ||
                    !symbolic::eq(map->stride(), symbolic::one())) {
                    return;
                }
                std::optional<std::int64_t> edge;
                for (auto& argument : bound->get_args()) {
                    auto offset = symbolic::constant(symbolic::expand(symbolic::sub(argument, map->init())));
                    if (offset) {
                        edge = edge ? std::min(*edge, *offset) : *offset;
                    }
                }
                if (!edge || *edge <= 0) {
                    return;
                }
                bool staged = true;
                visitor::for_each_block(map->root(), [&](structured_control_flow::Block& block) {
                    for (auto* access : block.dataflow().data_nodes()) {
                        if (dynamic_cast<const data_flow::ConstantNode*>(access) || !tier_sdfg.exists(access->data())) {
                            continue;
                        }
                        auto& type = tier_sdfg.type(access->data());
                        staged &= dynamic_cast<const types::Scalar*>(&type) != nullptr ||
                                  type.storage_type() == staging.storage;
                    }
                });
                if (!staged) {
                    return;
                }
                builder.update_loop(
                    *map,
                    map->indvar(),
                    symbolic::Lt(map->indvar(), symbolic::add(map->init(), symbolic::integer(*edge))),
                    map->init(),
                    map->update()
                );
                analysis_manager.invalidate_all();
                changed = true;
            };
            whole_tiles(body);
            // A step's copy into the tier takes the tile an earlier step's copy of the same container left there.
            auto copy_of = [](structured_control_flow::ControlFlowNode& node)
                -> std::optional<std::pair<const tiles::TileCopyNode*, std::string>> {
                auto* block = dynamic_cast<structured_control_flow::Block*>(&node);
                if (!block || block->dataflow().library_nodes().size() != 1) {
                    return std::nullopt;
                }
                auto* copy = dynamic_cast<const tiles::TileCopyNode*>(*block->dataflow().library_nodes().begin());
                if (!copy) {
                    return std::nullopt;
                }
                bool in = copy->direction() == tiles::CopyDirection::In;
                for (auto& memlet : block->dataflow().in_edges(*copy)) {
                    if ((memlet.dst_conn() == "_src") == in) {
                        return std::pair{copy, static_cast<const data_flow::AccessNode&>(memlet.src()).data()};
                    }
                }
                return std::nullopt;
            };
            for (size_t j = 0; j < body.size(); ++j) {
                auto later = copy_of(body.at(j));
                if (!later || later->first->direction() != tiles::CopyDirection::In) {
                    continue;
                }
                for (size_t k = j; k-- > 0;) {
                    auto earlier = copy_of(body.at(k));
                    if (!earlier || earlier->second != later->second) {
                        continue;
                    }
                    transformations::TileForwarding forwarding(
                        static_cast<structured_control_flow::Block&>(body.at(k)),
                        static_cast<structured_control_flow::Block&>(body.at(j))
                    );
                    if (forwarding.can_be_applied(builder, analysis_manager)) {
                        forwarding.apply(builder, analysis_manager);
                        analysis_manager.invalidate_all();
                        changed = true;
                        --j;
                    }
                    break;
                }
            }
            // A tile copied back to a transient nothing reads afterwards, such as a value the subgraph's steps hand on
            // within the tile, stays in the tier; the transient goes once nothing else accesses it. Several steps may
            // copy it back, such as an init's and a reduction's: those copies go together.
            auto& sdfg = builder.subject();
            for (size_t j = 0; j < body.size(); ++j) {
                auto out = copy_of(body.at(j));
                if (!out || out->first->direction() != tiles::CopyDirection::Out || !sdfg.is_transient(out->second)) {
                    continue;
                }
                auto global = out->second;
                std::set<structured_control_flow::ControlFlowNode*> copies_back;
                for (size_t k = 0; k < body.size(); ++k) {
                    auto other = copy_of(body.at(k));
                    if (other && other->first->direction() == tiles::CopyDirection::Out && other->second == global) {
                        copies_back.insert(&body.at(k));
                    }
                }
                bool used = false;
                std::vector<structured_control_flow::Block*> allocations;
                visitor::for_each_block(sdfg.root(), [&](structured_control_flow::Block& block) {
                    if (copies_back.contains(&block) ||
                        std::ranges::none_of(block.dataflow().data_nodes(), [&](auto* node) {
                            return node->data() == global;
                        })) {
                        return;
                    }
                    auto libraries = block.dataflow().library_nodes();
                    if (libraries.size() == 1 && (dynamic_cast<stdlib::MallocNode*>(*libraries.begin()) ||
                                                  dynamic_cast<stdlib::FreeNode*>(*libraries.begin()))) {
                        allocations.push_back(&block);
                    } else {
                        used = true;
                    }
                });
                if (used) {
                    continue;
                }
                for (size_t k = body.size(); k-- > 0;) {
                    if (copies_back.contains(&body.at(k))) {
                        builder.remove_child(body, k);
                        if (k <= j) {
                            --j;
                        }
                    }
                }
                for (auto* block : allocations) {
                    auto& parent = static_cast<structured_control_flow::Sequence&>(*block->get_parent());
                    builder.remove_child(parent, parent.index(*block));
                }
                builder.remove_container(global);
                analysis_manager.invalidate_all();
                changed = true;
            }
        };
    std::function<void(structured_control_flow::Sequence&)> visit = [&](structured_control_flow::Sequence& sequence) {
        for (size_t i = 0; i < sequence.size(); ++i) {
            auto tag = tag_of(sequence.at(i));
            if (!tag) {
                // The steps of a sequential loop's body have programs of their own. Staging them may remove the
                // allocations of transients that went from this sequence, before the loop.
                auto& child = sequence.at(i);
                if (auto* loop = dynamic_cast<structured_control_flow::For*>(&child)) {
                    visit(loop->root());
                } else if (auto* loop = dynamic_cast<structured_control_flow::While*>(&child)) {
                    visit(loop->root());
                }
                i = sequence.index(child);
                continue;
            }
            auto& tile = static_cast<structured_control_flow::StructuredLoop&>(sequence.at(i));
            // Whether @p loop holds tile loops of its own level's cut: it is not the innermost of its band.
            auto holds_tiles = [&](structured_control_flow::StructuredLoop& loop) {
                auto own = tag_of(loop);
                for (size_t k = 0; k < loop.root().size(); ++k) {
                    if (auto inner = tag_of(loop.root().at(k)); inner && own && inner->second == own->second) {
                        return true;
                    }
                }
                return false;
            };
            bool deeper = false;
            for (size_t k = 0; k < tile.root().size(); ++k) {
                deeper |= tag_of(tile.root().at(k)).has_value();
            }
            auto staging = staging_of(*tag);
            // A band's overlapping tiles stage the rows of each container their band's steps access, and write back
            // only those they own, into its shadow; per piece of the tiles, the owned rows the piece's tiles take.
            if (auto found = banded.find(tile.element_id()); found != banded.end() && staging) {
                // Per body, the counter value its bounds resolve at, and whether it runs at that value alone.
                std::vector<std::tuple<structured_control_flow::Sequence*, std::optional<int64_t>, bool>> bodies;
                auto* branches = tile.root().size() == 1
                                     ? dynamic_cast<structured_control_flow::IfElse*>(&tile.root().at(0))
                                     : nullptr;
                if (branches && branches->size() == found->second.pieces.size()) {
                    auto stride = tile.stride()->as_int();
                    for (size_t b = 0; b < branches->size(); ++b) {
                        auto [first, end] = found->second.pieces[b];
                        bodies.push_back({&branches->at(b).first, first, end - first <= stride});
                    }
                } else {
                    bodies.push_back({&tile.root(), std::nullopt, false});
                }
                auto counter = tile.indvar();
                for (auto& [body, value, single] : bodies) {
                    for (size_t k = 0; k < body->size(); ++k) {
                        auto* point = dynamic_cast<structured_control_flow::StructuredLoop*>(&body->at(k));
                        if (!point) {
                            continue;
                        }
                        for (auto& owned : found->second.owned) {
                            const data_flow::AccessNode* access = nullptr;
                            visitor::for_each_block(*point, [&](structured_control_flow::Block& block) {
                                for (auto* node : block.dataflow().data_nodes()) {
                                    if (!access && node->data() == owned.container) {
                                        access = node;
                                    }
                                }
                            });
                            if (!access) {
                                continue;
                            }
                            auto at = [&](const symbolic::Expression& bound) {
                                if (!value) {
                                    return bound;
                                }
                                auto resolved = loops::transformations::MapPieces::resolve(bound, counter, *value);
                                return single ? symbolic::subs(resolved, counter, symbolic::integer(*value)) : resolved;
                            };
                            transformations::LocalStorage local(*point, *access, false, false, false, staging->storage);
                            local
                                .write_back({owned.shadow, owned.dimension, at(owned.low), at(owned.high), owned.extent});
                            if (!local.can_be_applied(builder, analysis_manager)) {
                                continue;
                            }
                            local.apply(builder, analysis_manager);
                            analysis_manager.invalidate_all();
                            changed = true;
                        }
                        k = body->index(*point);
                    }
                }
                i = sequence.index(tile);
                continue;
            }
            if (deeper) {
                // The steps beside the deeper tile loops stage their tiles at this level, and so do the containers
                // the innermost tile loop of a band accesses alike in every iteration, such as sums over a tiled
                // reduction: one iteration's footprint is their tile of the band's level, which stays in the tier
                // across the loop rather than going back and forth.
                if (staging) {
                    stage_body(tile.root(), *staging, [&](auto& point, auto&) {
                        return !tag_of(point);
                    });
                }
                std::vector<structured_control_flow::StructuredLoop*> innermost;
                for (size_t k = 0; k < tile.root().size(); ++k) {
                    auto* point = dynamic_cast<structured_control_flow::StructuredLoop*>(&tile.root().at(k));
                    if (point && tag_of(*point) && !holds_tiles(*point)) {
                        innermost.push_back(point);
                    }
                }
                for (auto* point : innermost) {
                    if (auto band = staging_of(*tag_of(*point))) {
                        stage_body(tile.root(), *band, [&](auto& candidate, auto& container) {
                            return &candidate == point && invariant(candidate, container);
                        });
                    }
                }
                visit(tile.root());
            } else if (staging) {
                // The deepest block or tile loop of its nest: its loops run a tile of the innermost level up to its
                // cut that the target stages.
                stage_body(tile.root(), *staging, [](auto&, auto&) {
                    return true;
                });
            }
            // Transients that went took their allocations around the tile loop with them.
            i = sequence.index(tile);
        }
    };
    visit(builder.subject().root());
    return changed;
}

std::optional<SDFGSchedule> RemoteSDFGScheduler::
    plan_into(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto model = processor(analysis_manager);
    if (!rpc_context_ || !model) {
        return std::nullopt;
    }
    auto schedule = plan(builder.subject(), *model);
    resolve_steps(builder, schedule);
    refine(builder, analysis_manager, schedule);
    record_schedule(builder.subject(), schedule);
    return schedule;
}

PlanningRequest RemoteSDFGScheduler::request(const StructuredSDFG& sdfg, const machine_model::MachineModel& model) const {
    auto copy = sdfg.clone();
    builder::StructuredSDFGBuilder builder(*copy);

    // The steps of the copy, the children of its sequences, by element id: the original's, and those that expanding a
    // node of a step's block puts in its place map to the block.
    std::unordered_map<size_t, size_t> origins;
    auto& root = copy->root();
    std::function<void(structured_control_flow::ControlFlowNode&)> record = [&](auto& node) {
        if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
            for (size_t i = 0; i < sequence->size(); ++i) {
                origins.try_emplace(sequence->at(i).element_id(), sequence->at(i).element_id());
                record(sequence->at(i));
            }
        } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
            record(loop->root());
        } else if (auto* loop = dynamic_cast<structured_control_flow::While*>(&node)) {
            record(loop->root());
        } else if (auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
            for (size_t i = 0; i < branches->size(); ++i) {
                record(branches->at(i).first);
            }
        }
    };
    record(root);
    // Planners see loops, not library nodes: the target lowers those the plan should see.
    analysis::AnalysisManager lowering(*copy);
    auto in_memory = lower_for_planning(builder, [&](structured_control_flow::Block& block, math::MathNode& node) {
        auto origin = block.element_id();
        auto* parent = dynamic_cast<structured_control_flow::Sequence*>(block.get_parent());
        node.set_implementation_type(data_flow::ImplementationType_NONE);
        passes::expansion::expand_single_math_node(builder, lowering, block, node);
        lowering.invalidate_all();
        for (size_t i = 0; parent && i < parent->size(); ++i) {
            origins.try_emplace(parent->at(i).element_id(), origin);
        }
    });

    PlanningRequest request;
    request.origins = std::move(origins);
    request.model = model;
    request.levels = levels_of(model);
    for (auto& level : request.levels) {
        request.tile_bytes.push_back(tile_bytes(level));
    }
    request.in_memory = std::move(in_memory);
    request.laid_out = laid_out(*copy);
    request.element_bytes = element_bytes(*copy);
    request.all_processors = all_processors();
    request.one_processor = one_processor(*copy);
    request.sdfg = std::move(copy);
    return request;
}

SDFGSchedule RemoteSDFGScheduler::plan(const StructuredSDFG& sdfg, const machine_model::MachineModel& model) const {
    if (!rpc_context_) {
        SDFGSchedule schedule;
        schedule.processor = model.name;
        schedule.levels = levels_of(model);
        return schedule;
    }
    auto address = rpc_context_->get_remote_address();
    auto payload = request(sdfg, model).to_json().dump();
    CURL* curl = curl_easy_init();
    if (!curl) {
        throw std::runtime_error("RemoteSDFGScheduler: could not initialize CURL");
    }
    struct curl_slist* headers = curl_slist_append(nullptr, "Content-Type: application/json");
    for (auto& [key, value] : rpc_context_->get_auth_headers()) {
        headers = curl_slist_append(headers, (key + ": " + value).c_str());
    }
    auto result = post_json(curl, address, payload, headers);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    if (result.curl_code != CURLE_OK || !result.error_message.empty()) {
        throw std::runtime_error("RemoteSDFGScheduler: planning at " + address + " failed: " + result.error_message);
    }
    auto response = nlohmann::json::parse(result.body);
    if (auto error = response.find("error"); error != response.end()) {
        throw std::runtime_error("RemoteSDFGScheduler: planning at " + address + " failed: " + error->get<std::string>());
    }
    return SDFGSchedule::from_json(response.at("schedule").dump());
}

} // namespace sdfg

nlohmann::json PlanningRequest::to_json() const {
    nlohmann::json j;
    j["version"] = VERSION;
    j["sdfg"] = serializer::JSONSerializer().serialize(*sdfg);
    j["origins"] = nlohmann::json::object();
    for (auto& [step, origin] : origins) {
        j["origins"][std::to_string(step)] = origin;
    }
    j["model"] = nlohmann::json::parse(model.to_json());
    j["levels"] = nlohmann::json::array();
    for (auto& level : levels) {
        j["levels"].push_back(
            {{"tier", level.tier}, {"owner", level.owner}, {"processors", level.processors}, {"bytes", level.bytes}}
        );
    }
    j["tile_bytes"] = tile_bytes;
    j["in_memory"] = in_memory;
    j["laid_out"] = laid_out;
    j["element_bytes"] = element_bytes;
    j["all_processors"] = all_processors;
    j["one_processor"] = one_processor;
    return j;
}

PlanningRequest PlanningRequest::from_json(const nlohmann::json& j) {
    if (auto version = j.value("version", 1); version > VERSION) {
        throw std::invalid_argument(
            "PlanningRequest: format version " + std::to_string(version) + " is newer than this docc's " +
            std::to_string(VERSION)
        );
    }
    PlanningRequest request;
    auto sdfg = j.at("sdfg");
    request.sdfg = serializer::JSONSerializer().deserialize(sdfg);
    for (auto& [step, origin] : j.at("origins").items()) {
        request.origins[std::stoull(step)] = origin.get<size_t>();
    }
    request.model = machine_model::MachineModel::from_json(j.at("model").dump());
    for (auto& level : j.at("levels")) {
        request.levels.push_back({
            level.at("tier").get<std::string>(),
            level.at("owner").get<std::string>(),
            level.at("processors").get<std::int64_t>(),
            level.at("bytes").get<std::int64_t>(),
        });
    }
    request.tile_bytes = j.at("tile_bytes").get<std::vector<std::int64_t>>();
    request.in_memory = j.at("in_memory").get<std::set<std::string>>();
    request.laid_out = j.at("laid_out").get<std::set<std::string>>();
    request.element_bytes = j.at("element_bytes").get<std::unordered_map<std::string, std::int64_t>>();
    request.all_processors = j.at("all_processors").get<bool>();
    request.one_processor = j.value("one_processor", std::set<std::string>{});
    return request;
}

std::shared_ptr<passes::rpc::RpcContext> planning_rpc_context() {
    passes::rpc::SimpleRpcContextBuilder builder;
    builder.initialize_local_default();
    // With a docc access token, the docc backend plans, as it tunes (RPC_SERVER overrides the server).
    builder.from_docc_config();
    builder.endpoint = sdfg::RemoteSDFGScheduler::ENDPOINT;
    return builder.from_env("SDFG_PLAN_RPC_CONFIG").from_header_env().build(false);
}

} // namespace scheduling
} // namespace sdfg
