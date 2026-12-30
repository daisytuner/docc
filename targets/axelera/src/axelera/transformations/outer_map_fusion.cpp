#include "docc/target/axelera/transformations/outer_map_fusion.h"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/symbolic/polynomials.h"
#include "sdfg/symbolic/symbolic.h"

namespace docc::target::axelera::transformations {

using namespace sdfg;
using namespace sdfg::transformations;

namespace {

struct Access {
    bool write;
    bool by_tasklet;
    data_flow::Subset subset;
    /// The loops inside the map that enclose the access, outermost first.
    std::vector<structured_control_flow::StructuredLoop*> loops;
};

using Accesses = std::map<std::string, std::vector<Access>>;


/// The iterations [first, end) of @p loop, if it steps by 1 between constants.
std::optional<std::pair<int64_t, int64_t>> range_of(structured_control_flow::StructuredLoop& loop) {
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

/// Collects the data accesses under @p node; false if it holds control flow other than blocks, branches and loops.
bool collect(
    structured_control_flow::ControlFlowNode& node,
    std::vector<structured_control_flow::StructuredLoop*>& loops,
    Accesses& accesses
) {
    if (auto sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < sequence->size(); ++i) {
            if (!collect(sequence->at(i), loops, accesses)) {
                return false;
            }
        }
        return true;
    }
    if (auto if_else = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t i = 0; i < if_else->size(); ++i) {
            if (!collect(if_else->at(i).first, loops, accesses)) {
                return false;
            }
        }
        return true;
    }
    if (auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        loops.push_back(loop);
        bool collected = collect(loop->root(), loops, accesses);
        loops.pop_back();
        return collected;
    }
    auto block = dynamic_cast<structured_control_flow::Block*>(&node);
    if (!block) {
        return false;
    }
    for (auto& memlet : block->dataflow().edges()) {
        auto* source = dynamic_cast<data_flow::AccessNode*>(&memlet.src());
        auto* target = dynamic_cast<data_flow::AccessNode*>(&memlet.dst());
        for (auto [access, write] : {std::pair{source, false}, std::pair{target, true}}) {
            if (!access) {
                continue;
            }
            auto& other = write ? memlet.src() : memlet.dst();
            accesses[access->data()]
                .push_back({write, dynamic_cast<const data_flow::Tasklet*>(&other) != nullptr, memlet.subset(), loops});
        }
    }
    return true;
}

/// The block of iteration @p indvar an access covers: its dimension and the stride a of a·indvar + r.
struct Owned {
    size_t dimension;
    int64_t stride;
    /// The part of r that symbols the maps do not change contribute, the same for every iteration.
    sdfg::symbolic::Expression offset;

    bool operator==(const Owned& other) const {
        return dimension == other.dimension && stride == other.stride && sdfg::symbolic::eq(offset, other.offset);
    }
};

/// The block @p access covers, if it covers [a·indvar + o, a·indvar + o + a) in one dimension and is free of indvar in
/// the others, for an offset o of symbols outside the maps, none of which is in @p written.
std::optional<Owned> block_of(const Access& access, const sdfg::symbolic::Symbol& indvar, const std::set<std::string>& written) {
    if (!access.by_tasklet) {
        return std::nullopt;
    }
    std::optional<Owned> block;
    for (size_t d = 0; d < access.subset.size(); ++d) {
        auto expr = sdfg::symbolic::expand(access.subset[d]);
        if (!sdfg::symbolic::uses(expr, indvar)) {
            continue;
        }
        if (block || !sdfg::symbolic::is_integer_affine(expr)) {
            return std::nullopt;
        }
        auto stride = *sdfg::symbolic::constant(sdfg::symbolic::affine_decomposition(expr, indvar, true).coeff);
        if (stride <= 0) {
            return std::nullopt;
        }
        // r = expr - a·indvar ranges over the inner loops; apart from the offset, it must stay in [0, a).
        int64_t low = 0;
        int64_t high = 0;
        sdfg::symbolic::Expression offset = sdfg::symbolic::zero();
        auto rest = sdfg::symbolic::expand(sdfg::symbolic::sub(expr, sdfg::symbolic::mul(sdfg::symbolic::integer(stride), indvar)));
        for (auto& symbol : sdfg::symbolic::atoms(rest)) {
            auto c = *sdfg::symbolic::constant(sdfg::symbolic::affine_decomposition(rest, symbol, true).coeff);
            structured_control_flow::StructuredLoop* loop = nullptr;
            for (auto* enclosing : access.loops) {
                if (sdfg::symbolic::eq(enclosing->indvar(), symbol)) {
                    loop = enclosing;
                }
            }
            if (!loop) {
                if (written.contains(symbol->get_name())) {
                    return std::nullopt;
                }
                offset = sdfg::symbolic::add(offset, sdfg::symbolic::mul(sdfg::symbolic::integer(c), symbol));
                continue;
            }
            auto range = range_of(*loop);
            if (!range) {
                return std::nullopt;
            }
            low += c * (c > 0 ? range->first : range->second - 1);
            high += c * (c > 0 ? range->second - 1 : range->first);
        }
        sdfg::symbolic::ExpressionMapping at_zero;
        for (auto& atom : sdfg::symbolic::atoms(rest)) {
            at_zero[atom] = sdfg::symbolic::zero();
        }
        auto constant_part = *sdfg::symbolic::constant(sdfg::symbolic::subs(rest, at_zero));
        if (low + constant_part < 0 || high + constant_part >= stride) {
            return std::nullopt;
        }
        block = Owned{d, stride, sdfg::symbolic::expand(offset)};
    }
    return block;
}

bool reads_as_data(structured_control_flow::Map& map) {
    Accesses accesses;
    std::vector<structured_control_flow::StructuredLoop*> loops;
    collect(map.root(), loops, accesses);
    return accesses.contains(map.indvar()->get_name());
}

} // namespace

OuterMapFusion::
    OuterMapFusion(structured_control_flow::Map& first, structured_control_flow::Map& second, bool require_consecutive)
    : first_(first), second_(second), require_consecutive_(require_consecutive) {
}

std::string OuterMapFusion::name() const {
    return "OuterMapFusion";
}

bool OuterMapFusion::
    can_be_applied(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    if (structured_control_flow::ScheduleType_NoFusion::is_set(first_.schedule_type()) ||
        structured_control_flow::ScheduleType_NoFusion::is_set(second_.schedule_type())) {
        return false;
    }
    auto* parent = dynamic_cast<structured_control_flow::Sequence*>(first_.get_parent());
    if (!parent || second_.get_parent() != parent || parent->index(second_) <= parent->index(first_) ||
        (require_consecutive_ && parent->index(second_) != parent->index(first_) + 1)) {
        return false;
    }

    // The same iterations: equal once the second map's induction variable is renamed to the first's.
    auto indvar = first_.indvar();
    auto renamed = [&](const sdfg::symbolic::Expression& expr) {
        return sdfg::symbolic::subs(expr, second_.indvar(), indvar);
    };
    if (!sdfg::symbolic::eq(first_.init(), renamed(second_.init())) ||
        !sdfg::symbolic::eq(first_.update(), renamed(second_.update())) ||
        !sdfg::symbolic::eq(first_.condition(), renamed(second_.condition()))) {
        return false;
    }
    if (reads_as_data(first_) || reads_as_data(second_)) {
        return false;
    }

    Accesses first, second;
    std::vector<structured_control_flow::StructuredLoop*> loops;
    if (!collect(first_.root(), loops, first) || !collect(second_.root(), loops, second)) {
        return false;
    }
    std::set<std::string> modified;
    for (auto* accesses : {&first, &second}) {
        for (auto& [container, list] : *accesses) {
            if (std::ranges::any_of(list, [](auto& access) {
                    return access.write;
                })) {
                modified.insert(container);
            }
        }
    }
    for (auto& [container, first_accesses] : first) {
        auto other = second.find(container);
        if (other == second.end()) {
            continue;
        }
        auto& second_accesses = other->second;
        bool written = false;
        for (auto* accesses : {&first_accesses, &second_accesses}) {
            for (auto& access : *accesses) {
                written |= access.write;
            }
        }
        if (!written) {
            continue;
        }
        std::optional<Owned> shared;
        for (auto [accesses, map_indvar] :
             {std::pair{&first_accesses, first_.indvar()}, std::pair{&second_accesses, second_.indvar()}}) {
            for (auto& access : *accesses) {
                auto block = block_of(access, map_indvar, modified);
                if (!block || (shared && !(*block == *shared))) {
                    return false;
                }
                shared = block;
            }
        }
    }
    return true;
}

void OuterMapFusion::apply(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    if (!require_consecutive_) {
        throw InvalidTransformationException("OuterMapFusion: only consecutive maps fuse");
    }
    auto& parent = static_cast<structured_control_flow::Sequence&>(*first_.get_parent());
    second_.root().replace(second_.indvar(), first_.indvar());
    builder.move_children(second_.root(), first_.root());
    builder.remove_child(parent, parent.index(second_));
    analysis_manager.invalidate_all();
}

void OuterMapFusion::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    j["parameters"] = {{"require_consecutive", require_consecutive_}};
    serializer::JSONSerializer serializer(false);
    j["subgraph"] = nlohmann::json::object();
    j["subgraph"]["0"] = nlohmann::json::object();
    serializer.serialize_node(j["subgraph"]["0"], first_);
    j["subgraph"]["1"] = nlohmann::json::object();
    serializer.serialize_node(j["subgraph"]["1"], second_);
}

OuterMapFusion OuterMapFusion::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto find = [&](const char* key) -> structured_control_flow::Map& {
        auto id = desc["subgraph"][key]["element_id"].get<size_t>();
        auto map = dynamic_cast<structured_control_flow::Map*>(builder.find_element_by_id(id));
        if (!map) {
            throw InvalidTransformationDescriptionException("Map with ID " + std::to_string(id) + " not found.");
        }
        return *map;
    };
    bool require_consecutive = desc["parameters"].value("require_consecutive", true);
    return OuterMapFusion(find("0"), find("1"), require_consecutive);
}

} // namespace docc::target::axelera::transformations
