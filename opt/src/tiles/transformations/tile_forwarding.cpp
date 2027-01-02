#include "sdfg/tiles/transformations/tile_forwarding.h"

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

#include "sdfg/analysis/assumptions_analysis.h"
#include "sdfg/code_motion/movable.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/data_flow/pointer_metadata.h"
#include "sdfg/memory/accesses.h"
#include "sdfg/memory/liveness.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/tiles/library_nodes/tile_copy_node.h"
#include "sdfg/types/array.h"
#include "sdfg/users/users.h"
#include "sdfg/visitor/for_each.h"

namespace sdfg {
namespace transformations {

namespace {

/// A block holding one tile copy between a local buffer and a global container.
struct StagingCopy {
    const tiles::TileCopyNode* node;
    std::string global;
    std::string local;
};

std::optional<StagingCopy> staging_copy(structured_control_flow::Block& block) {
    auto& dataflow = block.dataflow();
    if (dataflow.library_nodes().size() != 1 || dataflow.nodes().size() != 3) {
        return std::nullopt;
    }
    auto* copy = dynamic_cast<const tiles::TileCopyNode*>(*dataflow.library_nodes().begin());
    if (!copy) {
        return std::nullopt;
    }
    // Copying in, `_src` is the global container; copying out, `_dst` is.
    bool in = copy->direction() == tiles::CopyDirection::In;
    StagingCopy result{copy, "", ""};
    for (auto& memlet : dataflow.in_edges(*copy)) {
        auto* access = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
        if (!access || dynamic_cast<const data_flow::ConstantNode*>(access)) {
            return std::nullopt;
        }
        ((memlet.dst_conn() == "_src") == in ? result.global : result.local) = access->data();
    }
    if (result.global.empty() || result.local.empty() || result.global == result.local) {
        return std::nullopt;
    }
    return result;
}

/// Whether @p a and @p b address the same elements, whatever form their expressions take.
bool same_layout(const math::tensor::TensorLayout& a, const math::tensor::TensorLayout& b) {
    auto equal = [](const symbolic::Expression& x, const symbolic::Expression& y) {
        return symbolic::eq(symbolic::expand(x), symbolic::expand(y));
    };
    if (a.dims() != b.dims() || !equal(a.offset(), b.offset())) {
        return false;
    }
    for (int d = 0; d < a.dims(); ++d) {
        if (!equal(a.get_dim(d), b.get_dim(d)) || !equal(a.get_stride(d), b.get_stride(d))) {
            return false;
        }
    }
    return true;
}

/// Whether @p copy moves its tile, each element once: whole, or a ragged tile's part its guard clips.
bool whole(const tiles::TileCopyNode& copy) {
    return copy.phase() == tiles::CopyPhase::Full && copy.plan().dst_swizzle.is_identity();
}

/// Whether @p a and @p b clip their tiles alike: the same elements of a ragged tile, or none.
bool same_guard(const tiles::TileGuard& a, const tiles::TileGuard& b) {
    auto equal = [](const symbolic::Expression& x, const symbolic::Expression& y) {
        return symbolic::eq(symbolic::expand(x), symbolic::expand(y));
    };
    if (a.dims.size() != b.dims.size() || a.tile_sizes.size() != b.tile_sizes.size()) {
        return false;
    }
    for (size_t d = 0; d < a.tile_sizes.size(); ++d) {
        if (!equal(a.tile_sizes[d], b.tile_sizes[d])) {
            return false;
        }
    }
    for (size_t d = 0; d < a.dims.size(); ++d) {
        if (a.dims[d].axis != b.dims[d].axis || !equal(a.dims[d].base, b.dims[d].base) ||
            !equal(a.dims[d].max, b.dims[d].max)) {
            return false;
        }
    }
    return true;
}

/// A counter of a loop around a node, running from @ref first to @ref last, which may use outer counters.
struct Counter {
    symbolic::Symbol symbol;
    symbolic::Expression first;
    symbolic::Expression last;
};

/// The counters of the loops around @p node with constant stride and iteration count, innermost first.
std::vector<Counter> counters_around(structured_control_flow::ControlFlowNode& node) {
    std::vector<Counter> counters;
    for (auto* parent = node.get_parent(); parent; parent = parent->get_parent()) {
        auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(parent);
        auto count = loop ? symbolic::constant(loop->num_iterations()) : std::nullopt;
        if (!loop || !symbolic::constant(loop->stride()) || !count || *count < 1) {
            continue;
        }
        auto last = symbolic::add(loop->init(), symbolic::mul(symbolic::integer(*count - 1), loop->stride()));
        counters.push_back({loop->indvar(), loop->init(), symbolic::expand(last)});
    }
    return counters;
}

/// The least and greatest value of @p expression over @p counters, innermost first; nullopt unless it is affine in
/// them with integer coefficients and uses no other symbol.
std::optional<std::pair<int64_t, int64_t>>
bounds(const symbolic::Expression& expression, const std::vector<Counter>& counters) {
    symbolic::Expression least = symbolic::expand(expression);
    symbolic::Expression greatest = least;
    for (auto& counter : counters) {
        for (auto [extreme, toward_least] : {std::pair{&least, true}, std::pair{&greatest, false}}) {
            auto step = symbolic::add(counter.symbol, symbolic::one());
            auto coefficient =
                symbolic::constant(symbolic::sub(symbolic::subs(*extreme, counter.symbol, step), *extreme));
            if (!coefficient) {
                return std::nullopt;
            }
            bool first = (*coefficient >= 0) == toward_least;
            *extreme = symbolic::expand(symbolic::subs(*extreme, counter.symbol, first ? counter.first : counter.last));
        }
    }
    auto low = symbolic::constant(least);
    auto high = symbolic::constant(greatest);
    if (!low || !high) {
        return std::nullopt;
    }
    return std::pair{*low, *high};
}

/// The elements of a row of @p type: of its first dimension's element.
std::optional<int64_t> row_elements(const types::IType& type) {
    auto* array = dynamic_cast<const types::Array*>(&type);
    if (!array) {
        return std::nullopt;
    }
    int64_t elements = 1;
    for (auto* inner = &array->element_type(); auto* nested = dynamic_cast<const types::Array*>(inner);
         inner = &nested->element_type()) {
        auto extent = symbolic::constant(nested->num_elements());
        if (!extent) {
            return std::nullopt;
        }
        elements *= *extent;
    }
    return elements;
}

/// The local buffer @p copy, in @p block, copies into or out of.
std::string local_of(const structured_control_flow::Block& block, const tiles::TileCopyNode& copy) {
    auto connector = copy.direction() == tiles::CopyDirection::In ? "_dst" : "_src";
    for (auto& memlet : block.dataflow().in_edges(copy)) {
        if (memlet.dst_conn() == connector) {
            if (auto* access = dynamic_cast<const data_flow::AccessNode*>(&memlet.src())) {
                return access->data();
            }
        }
    }
    return "";
}

/// Where the rows of the part copy lie in the whole one's.
struct Placement {
    /// The row of the whole tile the part's first row is.
    symbolic::Expression row;
    /// The rows of the whole buffer the part buffer's first row is.
    symbolic::Expression shift;
    /// Elements of a row of the buffers.
    int64_t row_elements = 0;
};

/// Where the rows @p part copies lie in those @p whole copies, between the local buffers of both, for every value
/// of @p counters; nullopt unless they lie within, as whole rows.
std::optional<Placement> placement(
    const Function& function, const StagingCopy& whole, const StagingCopy& part, const std::vector<Counter>& counters
) {
    auto& outer = whole.node->plan().src;
    auto& inner = part.node->plan().src;
    auto& whole_buffer = whole.node->plan().dst;
    auto& part_buffer = part.node->plan().dst;
    auto equal = [](const symbolic::Expression& x, const symbolic::Expression& y) {
        return symbolic::eq(symbolic::expand(x), symbolic::expand(y));
    };
    if (outer.dims() < 1 || inner.dims() != outer.dims() || whole_buffer.dims() != outer.dims() ||
        part_buffer.dims() != outer.dims()) {
        return std::nullopt;
    }
    for (int d = 0; d < outer.dims(); ++d) {
        if (!equal(outer.get_stride(d), inner.get_stride(d)) ||
            !equal(whole_buffer.get_stride(d), part_buffer.get_stride(d)) ||
            (d > 0 && !equal(outer.get_dim(d), inner.get_dim(d)))) {
            return std::nullopt;
        }
    }
    auto& whole_type = function.type(whole.local);
    auto& part_type = function.type(part.local);
    auto elements = row_elements(whole_type);
    auto row_stride = symbolic::constant(whole_buffer.get_stride(0));
    auto whole_rows = symbolic::constant(outer.get_dim(0));
    auto part_rows = symbolic::constant(inner.get_dim(0));
    auto whole_extent = symbolic::constant(static_cast<const types::Array&>(whole_type).num_elements());
    auto part_extent = symbolic::constant(static_cast<const types::Array&>(part_type).num_elements());
    if (!elements || !row_stride || *elements != *row_stride || !whole_rows || !part_rows || !whole_extent ||
        !part_extent ||
        static_cast<const types::Array&>(whole_type).element_type().print() !=
            static_cast<const types::Array&>(part_type).element_type().print()) {
        return std::nullopt;
    }
    Placement result;
    result.row_elements = *elements;
    result.row = symbolic::expand(SymEngine::div(symbolic::sub(inner.offset(), outer.offset()), outer.get_stride(0)));
    auto rows = bounds(result.row, counters);
    if (!rows || rows->first < 0 || rows->second + *part_rows > *whole_rows) {
        return std::nullopt;
    }
    result.shift = symbolic::expand(
        symbolic::add(
            result.row,
            SymEngine::div(symbolic::sub(whole_buffer.offset(), part_buffer.offset()), symbolic::integer(*elements))
        )
    );
    auto shifts = bounds(result.shift, counters);
    if (!shifts || shifts->first < 0 || shifts->second + *part_extent > *whole_extent) {
        return std::nullopt;
    }
    return result;
}

/// The layout the library node @p node addresses its pointer operand @p index through, if it declares one.
std::optional<math::tensor::TensorLayout> operand_layout(const data_flow::LibraryNode& node, int index) {
    auto access = node.pointer_access_type(index);
    if (!access) {
        return std::nullopt;
    }
    auto read = access->access_read_pattern();
    if (read && read->layout()) {
        return *read->layout();
    }
    auto write = access->access_write_pattern();
    if (write && write->layout()) {
        return *write->layout();
    }
    return std::nullopt;
}

/// Calls @p visit with every library node in @p scope other than tile copies that takes @p buffer as its pointer
/// operand @p index, and the layout it addresses it through.
template<typename Visit>
bool for_each_operand(structured_control_flow::ControlFlowNode& scope, const std::string& buffer, Visit visit) {
    bool all = true;
    visitor::for_each_block(
        scope,
        [&](structured_control_flow::Block& block) {
            for (auto* node : block.dataflow().library_nodes()) {
                if (dynamic_cast<tiles::TileCopyNode*>(node)) {
                    continue;
                }
                for (auto& memlet : block.dataflow().in_edges(*node)) {
                    auto* access = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
                    if (!access || access->data() != buffer) {
                        continue;
                    }
                    auto& inputs = node->inputs();
                    auto found = std::ranges::find(inputs, memlet.dst_conn());
                    int index = static_cast<int>(found - inputs.begin());
                    auto layout = found == inputs.end() ? std::nullopt : operand_layout(*node, index);
                    all &= layout && visit(*node, index, *layout);
                }
            }
        },
        true
    );
    return all;
}

/// @p layout @p elements further on.
math::tensor::TensorLayout moved(const math::tensor::TensorLayout& layout, const symbolic::Expression& elements) {
    return math::tensor::
        TensorLayout(layout.shape(), layout.strides(), symbolic::expand(symbolic::add(layout.offset(), elements)));
}

/// Whether the accesses of @p buffer in @p scope can address it @p shift rows further down another buffer: memlets
/// into its elements, tile copies, and library-node operands that can take the moved view.
bool movable_rows(structured_control_flow::ControlFlowNode& scope, const std::string& buffer, const Placement& placement) {
    bool movable = true;
    visitor::for_each_block(
        scope,
        [&](structured_control_flow::Block& block) {
            for (auto& memlet : block.dataflow().edges()) {
                for (auto* end : {&memlet.src(), &memlet.dst()}) {
                    auto* access = dynamic_cast<const data_flow::AccessNode*>(end);
                    auto* other = end == &memlet.src() ? &memlet.dst() : &memlet.src();
                    if (access && access->data() == buffer && memlet.subset().empty() &&
                        !dynamic_cast<const data_flow::LibraryNode*>(other)) {
                        movable = false;
                    }
                }
            }
        },
        true
    );
    auto elements = symbolic::mul(placement.shift, symbolic::integer(placement.row_elements));
    return movable && for_each_operand(scope, buffer, [&](auto& node, int index, auto& layout) {
               return node.can_relocalize_operand(index, moved(layout, elements));
           });
}

/// Points the accesses of @p from in @p scope to @p to, @p shift rows further down.
void move_rows(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::ControlFlowNode& scope,
    const std::string& from,
    const std::string& to,
    const Placement& placement
) {
    auto& function = builder.subject();
    auto elements = symbolic::mul(placement.shift, symbolic::integer(placement.row_elements));
    auto from_type = function.type(from).print();
    visitor::for_each_block(
        scope,
        [&](structured_control_flow::Block& block) {
            for (auto* node : block.dataflow().library_nodes()) {
                auto* copy = dynamic_cast<tiles::TileCopyNode*>(node);
                if (copy && local_of(block, *copy) == from) {
                    auto plan = copy->plan();
                    plan.dst = moved(plan.dst, elements);
                    copy->set_plan(plan);
                }
            }
            for (auto& memlet : block.dataflow().edges()) {
                for (auto* end : {&memlet.src(), &memlet.dst()}) {
                    auto* access = dynamic_cast<const data_flow::AccessNode*>(end);
                    if (!access || access->data() != from || memlet.subset().empty()) {
                        continue;
                    }
                    auto subset = memlet.subset();
                    subset[0] = symbolic::expand(symbolic::add(subset[0], placement.shift));
                    memlet.set_subset(subset);
                    if (memlet.base_type().print() == from_type) {
                        memlet.set_base_type(function.type(to));
                    }
                }
            }
        },
        true
    );
    for_each_operand(scope, from, [&](auto& node, int index, auto& layout) {
        return node.relocalize_operand(index, moved(layout, elements));
    });
    scope.replace(symbolic::symbol(from), symbolic::symbol(to));
}

/// Removes the transient @p container if nothing uses it any more.
void remove_if_unused(
    builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager, const std::string& container
) {
    analysis_manager.invalidate_all();
    if (builder.subject().is_transient(container) && analysis_manager.get<users::Users>().uses(container).empty()) {
        builder.remove_container(container);
    }
}

} // namespace

TileForwarding::TileForwarding(structured_control_flow::Block& earlier, structured_control_flow::Block& later)
    : earlier_(earlier), later_(later) {
}

std::string TileForwarding::name() const {
    return "TileForwarding";
}

bool TileForwarding::can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(earlier_.get_parent());
    if (!sequence || later_.get_parent() != sequence) {
        return false;
    }
    size_t first = sequence->index(earlier_);
    size_t last = sequence->index(later_);
    if (first >= last) {
        return false;
    }
    auto earlier = staging_copy(earlier_);
    auto later = staging_copy(later_);
    if (!earlier || !later || later->node->direction() != tiles::CopyDirection::In ||
        earlier->global != later->global || earlier->local == later->local || !whole(*earlier->node) ||
        !whole(*later->node) || !same_guard(earlier->node->guard(), later->node->guard()) ||
        !same_layout(earlier->node->plan().src, later->node->plan().src) ||
        !same_layout(earlier->node->plan().dst, later->node->plan().dst) ||
        sdfg.kind(earlier->local) == types::TypeID::Pointer || sdfg.kind(later->local) == types::TypeID::Pointer ||
        !(sdfg.value_type(earlier->local) == sdfg.value_type(later->local))) {
        return false;
    }

    // Nothing between the copies writes the tile, the earlier buffer or a symbol of the earlier plan.
    auto& scope = analysis_manager.get<analysis::AssumptionsAnalysis>().get(*sequence, true);
    auto copied = analysis_manager.get<memory::AccessAnalysis>().accesses(earlier_);
    for (size_t k = first + 1; k < last; ++k) {
        auto& step = sequence->at(k);
        if (!code_motion::movable(sdfg, step)) {
            return false;
        }
        memory::Dependences writes{.flow = false, .anti = true, .output = true};
        if (memory::may_conflict(copied, analysis_manager.get<memory::AccessAnalysis>().accesses(step), scope, writes)) {
            return false;
        }
    }

    // The later buffer lives in the sequence from the later copy on.
    auto& users = analysis_manager.get<users::Users>();
    users::UsersView in_sequence(users, *sequence);
    for (auto* user : users.uses(later->local)) {
        if (!in_sequence.contains(*user)) {
            return false;
        }
        for (size_t k = 0; k < last; ++k) {
            if (users::UsersView(users, sequence->at(k)).contains(*user)) {
                return false;
            }
        }
    }

    // From there, the earlier buffer must not change, and the later one only while the earlier one holds nothing read
    // again, in this sequence, after it or in a later iteration of a loop around it.
    bool earlier_live = analysis_manager.get<memory::Liveness>().live_after(later_, earlier->local);
    for (size_t k = last + 1; k < sequence->size(); ++k) {
        auto& step = analysis_manager.get<memory::AccessAnalysis>().accesses(sequence->at(k));
        auto writes = [&](const std::string& buffer) {
            auto found = step.find(buffer);
            return found != step.end() && found->second.writes;
        };
        if (writes(earlier->local) || (earlier_live && writes(later->local))) {
            return false;
        }
    }
    return true;
}

void TileForwarding::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& sequence = static_cast<structured_control_flow::Sequence&>(*later_.get_parent());
    auto earlier = staging_copy(earlier_);
    auto later = staging_copy(later_);
    auto local = later->local;
    builder.remove_child(sequence, sequence.index(later_));
    sequence.replace(symbolic::symbol(local), symbolic::symbol(earlier->local));
    if (builder.subject().is_transient(local)) {
        builder.remove_container(local);
    }
    analysis_manager.invalidate_all();
}

void TileForwarding::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    j["parameters"] = nlohmann::json::object();
    serializer::JSONSerializer serializer(false);
    j["subgraph"] = nlohmann::json::object();
    j["subgraph"]["0"] = nlohmann::json::object();
    serializer.serialize_node(j["subgraph"]["0"], earlier_);
    j["subgraph"]["1"] = nlohmann::json::object();
    serializer.serialize_node(j["subgraph"]["1"], later_);
}

TileForwarding TileForwarding::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j) {
    auto earlier_id = j["subgraph"]["0"]["element_id"].get<size_t>();
    auto later_id = j["subgraph"]["1"]["element_id"].get<size_t>();
    auto* earlier = dynamic_cast<structured_control_flow::Block*>(builder.find_element_by_id(earlier_id));
    auto* later = dynamic_cast<structured_control_flow::Block*>(builder.find_element_by_id(later_id));
    if (earlier == nullptr || later == nullptr) {
        throw InvalidTransformationDescriptionException(
            "Elements with IDs " + std::to_string(earlier_id) + " and " + std::to_string(later_id) + " are no blocks."
        );
    }
    return TileForwarding(*earlier, *later);
}

} // namespace transformations
} // namespace sdfg

namespace sdfg {
namespace transformations {

namespace {

/// The checked facts of a sub-tile forwarding.
struct Forwarding {
    StagingCopy whole;
    StagingCopy part;
    Placement placement;
    bool scatter = false;
    /// Gathering into a part buffer that already is like the whole one, with each iteration's rows in place.
    bool in_place = false;
};

std::optional<Forwarding> check(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Block& whole_block,
    structured_control_flow::StructuredLoop& loop,
    structured_control_flow::Block& part_block
) {
    auto& sdfg = builder.subject();
    auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(whole_block.get_parent());
    if (!sequence || loop.get_parent() != sequence || part_block.get_parent() != &loop.root()) {
        return std::nullopt;
    }
    auto whole_copy = staging_copy(whole_block);
    auto part_copy = staging_copy(part_block);
    if (!whole_copy || !part_copy || whole_copy->global != part_copy->global || whole_copy->local == part_copy->local ||
        !whole(*whole_copy->node) || !whole(*part_copy->node) || sdfg.kind(whole_copy->local) != types::TypeID::Array ||
        sdfg.kind(part_copy->local) != types::TypeID::Array) {
        return std::nullopt;
    }
    size_t at_whole = sequence->index(whole_block);
    size_t at_loop = sequence->index(loop);
    size_t at_part = loop.root().index(part_block);
    Forwarding forwarding{*whole_copy, *part_copy, {}, at_whole < at_loop, false};
    bool in = part_copy->node->direction() == tiles::CopyDirection::In;
    if (forwarding.scatter ? !in : (in || whole_copy->node->direction() != tiles::CopyDirection::In)) {
        return std::nullopt;
    }
    auto placed = placement(sdfg, *whole_copy, *part_copy, counters_around(part_block));
    if (!placed) {
        return std::nullopt;
    }
    forwarding.placement = *placed;

    auto& users = analysis_manager.get<users::Users>();
    auto& accesses = analysis_manager.get<memory::AccessAnalysis>();
    auto& scope = analysis_manager.get<analysis::AssumptionsAnalysis>().get(*sequence, true);
    auto& global = whole_copy->global;
    auto& whole_buffer = whole_copy->local;
    auto& part_buffer = part_copy->local;
    users::UsersView in_loop(users, loop);
    // Nothing between the whole copy and the loop changes the tile or the whole buffer; reading them is fine.
    auto copied = accesses.accesses(whole_block);
    memory::Dependences writes{.flow = false, .anti = true, .output = true};
    for (size_t k = std::min(at_whole, at_loop) + 1; k < std::max(at_whole, at_loop); ++k) {
        auto& step = sequence->at(k);
        if (!code_motion::movable(sdfg, step) || memory::may_conflict(copied, accesses.accesses(step), scope, writes)) {
            return std::nullopt;
        }
    }

    if (forwarding.scatter) {
        // In the loop, nothing before the part copy writes the tile or uses the part buffer, and the loop leaves the
        // whole buffer alone.
        for (size_t k = 0; k < at_part; ++k) {
            users::UsersView step(users, loop.root().at(k));
            if (!step.writes(global).empty() || !step.moves(global).empty() || !step.views(global).empty() ||
                !step.uses(part_buffer).empty()) {
                return std::nullopt;
            }
        }
        if (!in_loop.uses(whole_buffer).empty()) {
            return std::nullopt;
        }
        // It writes the tile only as it copies its rows back out.
        for (auto* write : in_loop.writes(global)) {
            auto* access = dynamic_cast<data_flow::AccessNode*>(write->element());
            auto* block = access ? dynamic_cast<structured_control_flow::Block*>(access->get_parent().get_parent())
                                 : nullptr;
            auto out = block ? staging_copy(*block) : std::nullopt;
            if (!out || out->local != part_buffer || out->node->direction() != tiles::CopyDirection::Out ||
                !same_layout(out->node->plan().src, part_copy->node->plan().src)) {
                return std::nullopt;
            }
        }
        if (!in_loop.views(global).empty() || !in_loop.moves(global).empty()) {
            return std::nullopt;
        }
        // The part buffer lives in the loop.
        if (users.uses(part_buffer).size() != in_loop.uses(part_buffer).size()) {
            return std::nullopt;
        }
        users::UsersView copy_in(users, part_block);
        bool changes = std::ranges::any_of(in_loop.writes(part_buffer), [&](auto* write) {
            return !copy_in.contains(*write);
        });
        // If the loop changes its rows or the tile, no two iterations may share rows.
        if (changes || !in_loop.writes(global).empty()) {
            auto next = symbolic::constant(
                symbolic::
                    sub(symbolic::subs(placed->row, loop.indvar(), symbolic::add(loop.indvar(), loop.stride())),
                        placed->row)
            );
            auto part_rows =
                symbolic::constant(static_cast<const types::Array&>(sdfg.type(part_buffer)).num_elements());
            if (!next || !part_rows || std::abs(*next) < *part_rows) {
                return std::nullopt;
            }
        }
        // If the loop changes its rows, the whole buffer is used only between the whole copy and the end of the loop.
        if (changes) {
            size_t uses = 0;
            for (size_t k = at_whole; k <= at_loop; ++k) {
                uses += users::UsersView(users, sequence->at(k)).uses(whole_buffer).size();
            }
            if (users.uses(whole_buffer).size() != uses) {
                return std::nullopt;
            }
        }
        if (!movable_rows(loop, part_buffer, *placed)) {
            return std::nullopt;
        }
        return forwarding;
    }

    // Gather: the loop writes the tile only by the part copy, and the iterations' rows make up the whole tile, each
    // once.
    users::UsersView copy_out(users, part_block);
    if (!in_loop.views(global).empty() || !in_loop.moves(global).empty() ||
        in_loop.writes(global).size() != copy_out.writes(global).size()) {
        return std::nullopt;
    }
    auto count = symbolic::constant(loop.num_iterations());
    auto whole_rows = symbolic::constant(whole_copy->node->plan().src.get_dim(0));
    auto part_rows = symbolic::constant(part_copy->node->plan().src.get_dim(0));
    auto next = symbolic::constant(
        symbolic::sub(symbolic::subs(placed->row, loop.indvar(), symbolic::add(loop.indvar(), loop.stride())), placed->row)
    );
    if (!count || !whole_rows || !part_rows || *count * *part_rows != *whole_rows || next != part_rows) {
        return std::nullopt;
    }
    // The part copy is the last to touch the part buffer in its iteration.
    for (size_t k = at_part + 1; k < loop.root().size(); ++k) {
        if (!users::UsersView(users, loop.root().at(k)).uses(part_buffer).empty()) {
            return std::nullopt;
        }
    }
    // The whole buffer lives from the whole copy on.
    users::UsersView in_sequence(users, *sequence);
    if (users.uses(whole_buffer).size() != in_sequence.uses(whole_buffer).size()) {
        return std::nullopt;
    }
    for (size_t k = 0; k < at_whole; ++k) {
        if (!users::UsersView(users, sequence->at(k)).uses(whole_buffer).empty()) {
            return std::nullopt;
        }
    }
    forwarding.in_place = symbolic::eq(placed->shift, symbolic::zero()) &&
                          sdfg.type(whole_buffer).print() == sdfg.type(part_buffer).print();
    if (forwarding.in_place) {
        // The steps from the whole copy on read the part buffer: neither buffer changes after the loop, so that
        // merging them changes no value read.
        if (users.uses(part_buffer).size() != in_sequence.uses(part_buffer).size()) {
            return std::nullopt;
        }
        for (size_t k = at_loop + 1; k < sequence->size(); ++k) {
            users::UsersView step(users, sequence->at(k));
            for (auto& buffer : {part_buffer, whole_buffer}) {
                if ((k != at_whole && !step.writes(buffer).empty()) || !step.moves(buffer).empty() ||
                    !step.views(buffer).empty()) {
                    return std::nullopt;
                }
            }
        }
        return forwarding;
    }
    // The part buffer lives in an iteration of the loop, which writes it before it reads it: an earlier step of the
    // iteration, or the same one, writes it before each read.
    if (users.uses(part_buffer).size() != in_loop.uses(part_buffer).size()) {
        return std::nullopt;
    }
    std::optional<size_t> first_write;
    for (size_t k = 0; k < loop.root().size(); ++k) {
        users::UsersView step(users, loop.root().at(k));
        if (!step.writes(part_buffer).empty() && !first_write) {
            first_write = k;
        }
        if (!step.reads(part_buffer).empty() && (!first_write || *first_write > k)) {
            return std::nullopt;
        }
    }
    if (!movable_rows(loop, part_buffer, *placed)) {
        return std::nullopt;
    }
    return forwarding;
}

} // namespace

SubtileForwarding::SubtileForwarding(
    structured_control_flow::Block& whole,
    structured_control_flow::StructuredLoop& loop,
    structured_control_flow::Block& part
)
    : whole_(whole), loop_(loop), part_(part) {
}

std::string SubtileForwarding::name() const {
    return "SubtileForwarding";
}

bool SubtileForwarding::
    can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    return check(builder, analysis_manager, whole_, loop_, part_).has_value();
}

void SubtileForwarding::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto forwarding = check(builder, analysis_manager, whole_, loop_, part_);
    if (!forwarding) {
        throw InvalidTransformationException("SubtileForwarding: the tiles cannot be forwarded");
    }
    auto& sequence = static_cast<structured_control_flow::Sequence&>(*loop_.get_parent());
    auto& whole_buffer = forwarding->whole.local;
    auto& part_buffer = forwarding->part.local;
    if (forwarding->scatter) {
        builder.remove_child(loop_.root(), loop_.root().index(part_));
        move_rows(builder, loop_, part_buffer, whole_buffer, forwarding->placement);
        remove_if_unused(builder, analysis_manager, part_buffer);
        return;
    }
    size_t at_whole = sequence.index(whole_);
    builder.remove_child(sequence, at_whole);
    if (forwarding->in_place) {
        for (size_t k = at_whole; k < sequence.size(); ++k) {
            sequence.at(k).replace(symbolic::symbol(whole_buffer), symbolic::symbol(part_buffer));
        }
        remove_if_unused(builder, analysis_manager, whole_buffer);
        return;
    }
    move_rows(builder, loop_, part_buffer, whole_buffer, forwarding->placement);
    remove_if_unused(builder, analysis_manager, part_buffer);
}

void SubtileForwarding::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    j["parameters"] = nlohmann::json::object();
    serializer::JSONSerializer serializer(false);
    j["subgraph"] = nlohmann::json::object();
    for (auto [key, node] :
         {std::pair<const char*, const structured_control_flow::ControlFlowNode*>{"0", &whole_},
          {"1", &loop_},
          {"2", &part_}}) {
        j["subgraph"][key] = nlohmann::json::object();
        serializer.serialize_node(j["subgraph"][key], *node);
    }
}

SubtileForwarding SubtileForwarding::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j) {
    auto id = [&](const char* key) {
        return j["subgraph"][key]["element_id"].get<size_t>();
    };
    auto* whole = dynamic_cast<structured_control_flow::Block*>(builder.find_element_by_id(id("0")));
    auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(builder.find_element_by_id(id("1")));
    auto* part = dynamic_cast<structured_control_flow::Block*>(builder.find_element_by_id(id("2")));
    if (!whole || !loop || !part) {
        throw InvalidTransformationDescriptionException("SubtileForwarding: elements not found.");
    }
    return SubtileForwarding(*whole, *loop, *part);
}

} // namespace transformations
} // namespace sdfg
