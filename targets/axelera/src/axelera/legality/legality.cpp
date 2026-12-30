#include "docc/target/axelera/legality/legality.h"
#include <cstdlib>
#include "docc/target/axelera/analysis/declarations.h"
#include "docc/target/axelera/plugin.h"

#include <algorithm>
#include <memory>
#include <sdfg/symbolic/polynomials.h>
#include <unordered_set>

#include <isl/aff.h>
#include <isl/fixed_box.h>
#include <isl/local_space.h>
#include <isl/map.h>
#include <isl/set.h>
#include <isl/space.h>
#include <isl/union_map.h>
#include <isl/union_set.h>
#include <isl/val.h>

#include <nlohmann/json.hpp>
#include <sdfg/analysis/arguments_analysis.h>
#include <sdfg/analysis/users.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/helpers/helpers.h>
#include <sdfg/scop/scop.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/types/array.h>
#include <sdfg/types/pointer.h>
#include <sdfg/types/scalar.h>
#include <sdfg/types/utils.h>
#include <sdfg/visitor/for_each.h>

#include "docc/target/axelera/analysis/datapath_nest.h"
#include "docc/target/axelera/analysis/programs.h"
#include "docc/target/axelera/codegen/datapath.h"

namespace docc::target::axelera::legality {

using namespace sdfg;

namespace {

/// The SCoP of @p node with flat element indices, as the movement units address memory.
std::unique_ptr<scop::Scop> flat_scop(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::ControlFlowNode& node,
    std::string& reason
) {
    scop::ScopBuilder builder(sdfg, node, /*delinearize=*/false);
    auto scop = builder.build(analysis_manager);
    if (!scop) {
        reason = "it is not a static control part: " + builder.failure_reason();
    }
    return scop;
}

std::optional<int64_t> integer(isl_val* value) {
    std::optional<int64_t> result;
    if (isl_val_is_int(value) == isl_bool_true) {
        result = isl_val_get_num_si(value);
    }
    isl_val_free(value);
    return result;
}

/// The extents of @p domain if it is a box counting from zero in unit steps.
std::optional<std::vector<int64_t>> box_extents(isl_set* domain) {
    isl_fixed_box* box = isl_set_get_simple_fixed_box_hull(domain);
    std::optional<std::vector<int64_t>> result;
    if (isl_fixed_box_is_valid(box) == isl_bool_true) {
        isl_multi_aff* offset = isl_fixed_box_get_offset(box);
        isl_multi_val* size = isl_fixed_box_get_size(box);
        isl_set* hull = isl_set_universe(isl_set_get_space(domain));
        std::vector<int64_t> extents;
        bool from_zero = true;
        for (isl_size k = 0; k < isl_multi_val_size(size); ++k) {
            isl_aff* start = isl_multi_aff_get_aff(offset, k);
            from_zero = from_zero && isl_aff_plain_is_zero(start) == isl_bool_true;
            isl_aff_free(start);
            auto extent = integer(isl_multi_val_get_val(size, k)).value_or(0);
            extents.push_back(extent);
            hull = isl_set_lower_bound_si(hull, isl_dim_set, k, 0);
            hull = isl_set_upper_bound_si(hull, isl_dim_set, k, extent - 1);
        }
        if (from_zero && isl_set_is_equal(domain, hull) == isl_bool_true) {
            result = std::move(extents);
        }
        isl_set_free(hull);
        isl_multi_val_free(size);
        isl_multi_aff_free(offset);
    }
    isl_fixed_box_free(box);
    return result;
}

/// An element index as an integer affine function of a statement's iterators and the region's parameters.
struct AffineIndex {
    int64_t constant = 0;
    std::vector<int64_t> iterators;
    std::vector<std::pair<std::string, int64_t>> parameters;
};

std::optional<AffineIndex> affine_index(isl_aff* aff) {
    auto divs = isl_aff_dim(aff, isl_dim_div);
    if (divs > 0 && isl_aff_involves_dims(aff, isl_dim_div, 0, divs) != isl_bool_false) {
        return std::nullopt;
    }
    AffineIndex index;
    auto constant = integer(isl_aff_get_constant_val(aff));
    if (!constant) {
        return std::nullopt;
    }
    index.constant = *constant;
    for (isl_size k = 0; k < isl_aff_dim(aff, isl_dim_in); ++k) {
        auto coefficient = integer(isl_aff_get_coefficient_val(aff, isl_dim_in, k));
        if (!coefficient) {
            return std::nullopt;
        }
        index.iterators.push_back(*coefficient);
    }
    for (isl_size k = 0; k < isl_aff_dim(aff, isl_dim_param); ++k) {
        auto coefficient = integer(isl_aff_get_coefficient_val(aff, isl_dim_param, k));
        if (!coefficient) {
            return std::nullopt;
        }
        if (*coefficient != 0) {
            index.parameters.emplace_back(isl_aff_get_dim_name(aff, isl_dim_param, k), *coefficient);
        }
    }
    return index;
}

isl_stat take_piece(isl_set* set, isl_multi_aff* piece, void* user) {
    auto* result = static_cast<isl_multi_aff**>(user);
    isl_set_free(set);
    *result = piece;
    return isl_stat_ok;
}

/// @p relation as one integer affine function per element dimension, if it is a function that needs no division.
std::optional<std::vector<AffineIndex>> affine_function(isl_map* relation) {
    if (isl_map_is_single_valued(relation) != isl_bool_true) {
        isl_map_free(relation);
        return std::nullopt;
    }
    isl_pw_multi_aff* function = isl_pw_multi_aff_from_map(relation);
    isl_multi_aff* piece = nullptr;
    if (isl_pw_multi_aff_n_piece(function) == 1) {
        isl_pw_multi_aff_foreach_piece(function, take_piece, &piece);
    }
    isl_pw_multi_aff_free(function);
    if (!piece) {
        return std::nullopt;
    }
    std::optional<std::vector<AffineIndex>> result(std::in_place);
    for (isl_size k = 0; k < isl_multi_aff_size(piece); ++k) {
        isl_aff* aff = isl_multi_aff_get_aff(piece, k);
        auto index = affine_index(aff);
        isl_aff_free(aff);
        if (!index) {
            result.reset();
            break;
        }
        result->push_back(std::move(*index));
    }
    isl_multi_aff_free(piece);
    return result;
}

/// @p relation restricted to the instances of @p statement that run.
isl_map* running(const scop::ScopStatement& statement, const scop::MemoryAccess& access) {
    return isl_map_intersect_domain(isl_map_copy(access.relation()), isl_set_copy(statement.domain()));
}

/// Whether different iterations of the outermost @p depth loops of @p scop access an element of @p container, one
/// writing it.
bool carries_dependence(const scop::Scop& scop, const std::string& container, size_t depth) {
    isl_union_map* writes = isl_union_map_empty(isl_space_params_alloc(scop.ctx(), 0));
    isl_union_map* accesses = isl_union_map_empty(isl_space_params_alloc(scop.ctx(), 0));
    isl_union_map* outermost = isl_union_map_empty(isl_space_params_alloc(scop.ctx(), 0));
    for (auto* statement : scop.statements()) {
        auto dims = isl_set_dim(statement->domain(), isl_dim_set);
        isl_map* counter = isl_map_identity(isl_space_map_from_set(isl_set_get_space(statement->domain())));
        counter = isl_map_project_out(counter, isl_dim_out, depth, dims - depth);
        outermost = isl_union_map_add_map(outermost, isl_map_reset_tuple_id(counter, isl_dim_out));
        for (auto* access : statement->accesses()) {
            if (access->data() != container) {
                continue;
            }
            isl_map* relation = running(*statement, *access);
            if (access->access_type() == scop::AccessType::WRITE) {
                writes = isl_union_map_add_map(writes, isl_map_copy(relation));
            }
            accesses = isl_union_map_add_map(accesses, relation);
        }
    }
    isl_union_map* pairs = isl_union_map_apply_range(writes, isl_union_map_reverse(accesses));
    pairs = isl_union_map_apply_domain(pairs, isl_union_map_copy(outermost));
    pairs = isl_union_map_apply_range(pairs, outermost);
    isl_union_set* distances = isl_union_map_deltas(pairs);
    std::string zero = "{ [0";
    for (size_t k = 1; k < depth; ++k) {
        zero += ", 0";
    }
    isl_union_set* same = isl_union_set_from_set(isl_set_read_from_str(scop.ctx(), (zero + "] }").c_str()));
    bool carried = isl_union_set_is_subset(distances, same) != isl_bool_true;
    isl_union_set_free(distances);
    isl_union_set_free(same);
    return carried;
}

/// Why the iterations of the outermost @p depth loops of @p scop are not independent; see independence_obstacle.
std::string dependence_obstacle(StructuredSDFG& sdfg, const scop::Scop& scop, size_t depth) {
    std::unordered_set<std::string> containers, registers;
    for (auto* statement : scop.statements()) {
        for (auto* access : statement->accesses()) {
            if (!access->is_must()) {
                return "the elements of " + access->data() + " it accesses are not known exactly";
            }
            containers.insert(access->data());
            // Scalars the body writes live in lane registers, or in a reduction's accumulator.
            if (access->access_type() == scop::AccessType::WRITE &&
                dynamic_cast<const types::Scalar*>(&sdfg.type(access->data()))) {
                registers.insert(access->data());
            }
        }
    }
    for (auto& container : containers) {
        if (!registers.contains(container) && carries_dependence(scop, container, depth)) {
            return "its iterations depend on each other through " + container;
        }
    }
    return "";
}

bool is_array(const types::IType& type) {
    return dynamic_cast<const types::Pointer*>(&type) || dynamic_cast<const types::Array*>(&type);
}

/// @p relation into the elements of an array with element @p strides, as a relation into its flat element index.
isl_map* flattened(isl_map* relation, const std::vector<int64_t>& strides) {
    isl_space* elements = isl_space_range(isl_map_get_space(relation));
    isl_id* name = isl_space_get_tuple_id(elements, isl_dim_set);
    isl_aff* flat = isl_aff_zero_on_domain(isl_local_space_from_space(elements));
    for (size_t k = 0; k < strides.size(); ++k) {
        flat = isl_aff_set_coefficient_si(flat, isl_dim_in, k, strides[k]);
    }
    isl_map* linearize = isl_map_from_aff(flat);
    if (name) {
        linearize = isl_map_set_tuple_id(linearize, isl_dim_out, name);
    }
    return isl_map_apply_range(relation, linearize);
}

/// Whether @p coefficient times the parameter @p name of an access in @p loop is a multiple of @p lanes: as the
/// coefficient is, or as the counter of a loop around it, such as a block loop over the cores, counts in multiples or
/// runs once.
bool aligned_parameter(
    structured_control_flow::StructuredLoop& loop, const std::string& name, int64_t coefficient, int64_t lanes
) {
    if (coefficient % lanes == 0) {
        return true;
    }
    for (auto* node : structured_control_flow::ControlFlowNode::parent_chain(loop)) {
        auto* outer = dynamic_cast<structured_control_flow::StructuredLoop*>(node);
        if (!outer || outer == &loop || outer->indvar()->get_name() != name) {
            continue;
        }
        auto init = sdfg::symbolic::constant(outer->init());
        auto stride = sdfg::symbolic::constant(outer->stride());
        // A loop of one iteration, such as a block loop over the whole range, counts only its init.
        auto iterations = sdfg::symbolic::constant(sdfg::symbolic::expand(outer->num_iterations()));
        bool once = iterations && *iterations == 1;
        return init && stride && (coefficient * *init) % lanes == 0 &&
               (once || (coefficient * *stride) % lanes == 0);
    }
    return false;
}

/// The value of the parameter @p name of an access in @p loop if it is the counter of a loop around it that runs once.
std::optional<int64_t> fixed_parameter(structured_control_flow::StructuredLoop& loop, const std::string& name) {
    for (auto* node : structured_control_flow::ControlFlowNode::parent_chain(loop)) {
        auto* outer = dynamic_cast<structured_control_flow::StructuredLoop*>(node);
        if (!outer || outer == &loop || outer->indvar()->get_name() != name) {
            continue;
        }
        auto iterations = sdfg::symbolic::constant(sdfg::symbolic::expand(outer->num_iterations()));
        if (!iterations || *iterations != 1) {
            return std::nullopt;
        }
        return sdfg::symbolic::constant(outer->init());
    }
    return std::nullopt;
}

} // namespace

std::string lane_obstacle(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop,
    size_t depth,
    LaneSpace& space,
    const std::set<std::string>& staged
) {
    std::string reason;
    auto scop = flat_scop(sdfg, analysis_manager, loop, reason);
    if (!scop) {
        return reason;
    }

    std::optional<std::vector<int64_t>> extents;
    for (auto* statement : scop->statements()) {
        auto box = box_extents(statement->domain());
        if (!box || box->size() != depth || (extents && *box != *extents)) {
            return "it does not count from zero in unit steps for a fixed number of iterations";
        }
        extents = box;
    }
    if (!extents) {
        return "it computes nothing";
    }
    space.rows = depth == 2 ? extents->front() : 1;
    space.lanes = extents->back();

    if (auto obstacle = dependence_obstacle(sdfg, *scop, depth); !obstacle.empty()) {
        return obstacle;
    }

    // The movement units stream consecutive elements, one PWORD per step, and every row starts a PWORD.
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    for (auto* statement : scop->statements()) {
        for (auto* access : statement->accesses()) {
            auto type_declaration = analysis::declaration(sdfg, access->data());
            const auto& type = *type_declaration;
            if (!is_array(type)) {
                continue;
            }
            isl_map* relation = running(*statement, *access);
            auto strides = codegen::element_strides(type);
            if (strides.size() > 1) {
                relation = flattened(relation, strides);
            }
            auto function = affine_function(relation);
            if (!function || function->size() != 1) {
                return "its access to " + access->data() + " is not contiguous";
            }
            auto& index = function->front();
            // Reductions per row store one PWORD per element of a local buffer, which all lanes then read.
            if (index.iterators.back() == 0 && access->access_type() == scop::AccessType::READ &&
                sdfg.is_transient(access->data())) {
                continue;
            }
            if (index.iterators.back() != 1) {
                return "its access to " + access->data() + " is not contiguous";
            }
            bool aligned = index.constant % lanes == 0 && (depth == 1 || index.iterators.front() % lanes == 0) &&
                           std::ranges::all_of(index.parameters, [&](auto& parameter) {
                               return aligned_parameter(loop, parameter.first, parameter.second, lanes);
                           });
            if (!aligned && staged.contains(access->data())) {
                space.realigned.insert(access->data());
            } else if (!aligned) {
                return "its access to " + access->data() + " is not PWORD-aligned";
            } else if (staged.contains(access->data()) && depth == 2) {
                // Staged tiles keep rows of whole PWORDs (see TileTarget::padding).
            } else if (depth == 2 && strides.size() == 1 && index.iterators.front() == 0) {
                // A vector every row reads alike, as a scale per column: buffers hold whole PWORDs, so its last
                // partial PWORD streams whole within its own padding.
            } else if (type.storage_type() != StorageType_L1() || strides.size() < 2 || depth != 2 ||
                       strides[strides.size() - 2] % lanes != 0 ||
                       index.constant % strides[strides.size() - 2] + (space.lanes + lanes - 1) / lanes * lanes >
                           strides[strides.size() - 2]) {
                space.whole_rows = false;
            }
            if (access->access_type() != scop::AccessType::READ) {
                std::optional<int64_t> first;
                if (depth == 1 || index.iterators.front() == 0) {
                    first = index.constant;
                    for (auto& [name, coefficient] : index.parameters) {
                        auto value = fixed_parameter(loop, name);
                        first = first && value ? std::optional(*first + coefficient * *value) : std::nullopt;
                    }
                }
                space.writes.emplace_back(access->data(), first);
            }
        }
    }
    return "";
}

std::string reduction_nest_obstacle(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& map,
    ReductionNest& nest,
    LaneSpace& space,
    const std::set<std::string>& staged
) {
    if (!analysis::nested_reduction(map)) {
        return "it is not a map around one reduction";
    }
    std::string reason;
    auto scop = flat_scop(sdfg, analysis_manager, map, reason);
    if (!scop) {
        return reason;
    }

    // The accumulator's initialization and store run once per iteration of the map, the reduction's body once per
    // iteration of both.
    std::optional<int64_t> iterations;
    std::optional<std::vector<int64_t>> extents;
    for (auto* statement : scop->statements()) {
        auto box = box_extents(statement->domain());
        if (!box || box->empty() || box->size() > 2 || (iterations && box->front() != *iterations) ||
            (box->size() == 2 && extents && *box != *extents)) {
            return "it does not count from zero in unit steps for a fixed number of iterations";
        }
        iterations = box->front();
        if (box->size() == 2) {
            extents = box;
        }
    }
    if (!extents) {
        return "its reduction computes nothing";
    }
    if (auto obstacle = dependence_obstacle(sdfg, *scop, 1); !obstacle.empty()) {
        return obstacle;
    }

    // The reduction streams consecutive elements of each row, or the map consecutive elements of each folded row. The
    // accesses that vary with the reduction's counter tell which.
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    std::optional<size_t> lane;
    std::vector<std::pair<const scop::MemoryAccess*, AffineIndex>> streamed;
    for (auto* statement : scop->statements()) {
        if (isl_set_dim(statement->domain(), isl_dim_set) != 2) {
            continue;
        }
        for (auto* access : statement->accesses()) {
            auto type_declaration = analysis::declaration(sdfg, access->data());
            const auto& type = *type_declaration;
            if (!is_array(type)) {
                continue;
            }
            isl_map* relation = running(*statement, *access);
            auto strides = codegen::element_strides(type);
            if (strides.size() > 1) {
                relation = flattened(relation, strides);
            }
            auto function = affine_function(relation);
            if (!function || function->size() != 1) {
                return "its access to " + access->data() + " is not contiguous";
            }
            auto& index = function->front();
            if (!lane && index.iterators[1] != 0) {
                lane = index.iterators[1] == 1 ? 1 : 0;
            }
            streamed.emplace_back(access, index);
        }
    }
    if (!lane) {
        return "its reduction streams no array";
    }
    for (auto& [access, index] : streamed) {
        // A reduction may read results per row of an earlier one, or a vector the RISC-V spread into them (see
        // MatVecExpansionPass), the same PWORD in all lanes of a row: along a row per row, down a column per element.
        if (index.iterators[*lane] == 0 && index.iterators[1 - *lane] <= 1 &&
            access->access_type() == scop::AccessType::READ && sdfg.is_transient(access->data())) {
            continue;
        }
        if (index.iterators[*lane] != 1) {
            return "its access to " + access->data() + " is not contiguous";
        }
        bool aligned = index.constant % lanes == 0 && index.iterators[1 - *lane] % lanes == 0 &&
                       std::ranges::all_of(index.parameters, [&](auto& parameter) {
                           return aligned_parameter(map, parameter.first, parameter.second, lanes);
                       });
        if (!aligned && staged.contains(access->data())) {
            space.realigned.insert(access->data());
        } else if (!aligned) {
            return "its access to " + access->data() + " is not PWORD-aligned";
        } else if (!staged.contains(access->data())) {
            // Staged tiles keep rows of whole PWORDs (see TileTarget::padding), as do L1 buffers whose rows hold whole
            // PWORDs past the lanes, and a vector every row reads alike, as x of A @ x: buffers hold whole PWORDs, so
            // its last partial PWORD streams whole within its own padding.
            auto declared = analysis::declaration(sdfg, access->data());
            if (declared && index.iterators[1 - *lane] == 0 && codegen::element_strides(*declared).size() == 1) {
                continue;
            }
            auto strides = declared ? codegen::element_strides(*declared) : std::vector<int64_t>{};
            auto extent = *lane == 1 ? extents->back() : extents->front();
            bool padded_rows = declared && declared->storage_type() == StorageType_L1() && strides.size() >= 2 &&
                               strides[strides.size() - 2] % lanes == 0 &&
                               index.constant % strides[strides.size() - 2] + (extent + lanes - 1) / lanes * lanes <=
                                   strides[strides.size() - 2];
            if (!padded_rows) {
                space.whole_rows = false;
            }
        }
    }
    nest = *lane == 1 ? ReductionNest::Row : ReductionNest::Column;
    space.rows = nest == ReductionNest::Row ? extents->front() : extents->back();
    space.lanes = nest == ReductionNest::Row ? extents->back() : extents->front();
    return "";
}

std::string independence_obstacle(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& loop,
    size_t depth
) {
    std::string reason;
    auto scop = flat_scop(sdfg, analysis_manager, loop, reason);
    if (!scop) {
        return reason;
    }
    return dependence_obstacle(sdfg, *scop, depth);
}

bool shares_arrays_across_iterations(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Map& map,
    size_t depth
) {
    std::string reason;
    auto scop = flat_scop(sdfg, analysis_manager, map, reason);
    if (!scop) {
        return true;
    }
    std::unordered_set<std::string> arrays;
    for (auto* statement : scop->statements()) {
        for (auto* access : statement->accesses()) {
            if (!access->is_must() && access->access_type() == scop::AccessType::WRITE) {
                return true;
            }
            if (is_array(sdfg.type(access->data()))) {
                arrays.insert(access->data());
            }
        }
    }
    return std::ranges::any_of(arrays, [&](auto& container) {
        return carries_dependence(*scop, container, depth);
    });
}

std::string data_selected_access(const StructuredSDFG& sdfg, structured_control_flow::ControlFlowNode& node) {
    std::unordered_set<std::string> computed;
    visitor::for_each_block(const_cast<structured_control_flow::Sequence&>(sdfg.root()), [&](auto& block) {
        for (auto& edge : block.dataflow().edges()) {
            auto target = dynamic_cast<const data_flow::AccessNode*>(&edge.dst());
            if (target && dynamic_cast<const types::Scalar*>(&sdfg.type(target->data()))) {
                computed.insert(target->data());
            }
        }
    });
    std::string found;
    visitor::for_each_block(node, [&](structured_control_flow::Block& block) {
        for (auto* library : block.dataflow().library_nodes()) {
            for (auto& symbol : library->symbols()) {
                if (computed.contains(symbol->get_name()) && found.empty()) {
                    found = library->code().value() + " at an offset of " + symbol->get_name();
                }
            }
        }
        for (auto& edge : block.dataflow().edges()) {
            if (!found.empty()) {
                return;
            }
            for (auto& index : edge.subset()) {
                for (auto& symbol : SymEngine::free_symbols(*index)) {
                    auto name = SymEngine::rcp_static_cast<const SymEngine::Symbol>(symbol)->get_name();
                    auto access = dynamic_cast<const data_flow::AccessNode*>(&edge.src());
                    if (!access) {
                        access = dynamic_cast<const data_flow::AccessNode*>(&edge.dst());
                    }
                    if (computed.contains(name) && access && found.empty()) {
                        std::vector<std::string> indices;
                        for (auto& k : edge.subset()) {
                            indices.push_back(k->__str__());
                        }
                        found = access->data() + "[" + helpers::join(indices, ", ") + "]";
                    }
                }
            }
        }
    });
    return found;
}

std::optional<Clamp> clamped(structured_control_flow::For& loop) {
    if (!SymEngine::is_a<SymEngine::Integer>(*loop.init())) {
        return std::nullopt;
    }
    auto iterations = sdfg::symbolic::expand(loop.num_iterations());
    if (SymEngine::is_a<SymEngine::Max>(*iterations)) {
        auto args = iterations->get_args();
        if (args.size() != 2 || !(sdfg::symbolic::eq(args[0], sdfg::symbolic::zero()) || sdfg::symbolic::eq(args[1], sdfg::symbolic::zero()))) {
            return std::nullopt;
        }
        iterations = sdfg::symbolic::eq(args[0], sdfg::symbolic::zero()) ? args[1] : args[0];
    }
    if (!SymEngine::is_a<SymEngine::Min>(*iterations) || iterations->get_args().size() != 2) {
        return std::nullopt;
    }
    auto args = iterations->get_args();
    auto cap = sdfg::symbolic::constant(args[0]);
    auto rest = args[1];
    if (!cap) {
        cap = sdfg::symbolic::constant(args[1]);
        rest = args[0];
    }
    if (!cap || *cap < 1) {
        return std::nullopt;
    }
    for (auto* parent = loop.get_parent(); parent != nullptr; parent = parent->get_parent()) {
        auto* outer = dynamic_cast<structured_control_flow::For*>(parent);
        if (!outer || !sdfg::symbolic::uses(rest, outer->indvar()->get_name())) {
            continue;
        }
        auto decomposition = sdfg::symbolic::affine_decomposition(sdfg::symbolic::expand(rest), outer->indvar());
        auto stride = sdfg::symbolic::constant(outer->stride());
        if (!decomposition.success || sdfg::symbolic::constant(decomposition.coeff) != -1 || stride != *cap ||
            !SymEngine::is_a<SymEngine::Integer>(*outer->init())) {
            return std::nullopt;
        }
        return Clamp{
            *cap, outer->indvar()->get_name(), sdfg::symbolic::expand(sdfg::symbolic::subs(rest, outer->indvar(), outer->init()))
        };
    }
    return std::nullopt;
}

std::string sequential_loop_obstacle(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::For& loop,
    TripCount& trips
) {
    if (!SymEngine::is_a<SymEngine::Integer>(*loop.init()) || !SymEngine::is_a<SymEngine::Integer>(*loop.stride())) {
        return "it does not step from a fixed start by a fixed stride";
    }
    auto iterations = sdfg::symbolic::expand(loop.num_iterations());
    // Loops that may not iterate count max(0, n); the host requires at least one iteration anyway (see TripCount).
    if (SymEngine::is_a<SymEngine::Max>(*iterations)) {
        auto args = iterations->get_args();
        if (args.size() == 2 && sdfg::symbolic::eq(args[0], sdfg::symbolic::zero())) {
            iterations = sdfg::symbolic::expand(args[1]);
        } else if (args.size() == 2 && sdfg::symbolic::eq(args[1], sdfg::symbolic::zero())) {
            iterations = sdfg::symbolic::expand(args[0]);
        }
    }
    // A loop in a band of an enclosing loop runs min(cap, count - the outer counter): the rest of the count, up to cap.
    auto clamp = clamped(loop);
    if (clamp) {
        iterations = clamp->total;
    }
    // A loop striding over an affine range runs its floor quotient by the stride.
    int64_t divisor = 1;
    if (SymEngine::is_a<SymEngine::FunctionSymbol>(*iterations) &&
        SymEngine::down_cast<const SymEngine::FunctionSymbol&>(*iterations).get_name() == "idiv") {
        auto args = iterations->get_args();
        auto by = sdfg::symbolic::constant(args[1]);
        if (args.size() == 2 && by && *by > 0) {
            divisor = *by;
            iterations = sdfg::symbolic::expand(args[0]);
        }
    }
    auto symbols = SymEngine::free_symbols(*iterations);
    trips = {};
    trips.divisor = divisor;
    if (clamp) {
        trips.cap = clamp->cap;
        trips.outer = clamp->outer;
    }
    if (symbols.size() == 1) {
        auto parameter = SymEngine::rcp_static_cast<const SymEngine::Symbol>(*symbols.begin());
        auto name = parameter->get_name();
        auto* scalar = sdfg.is_argument(name) || sdfg.is_transient(name)
                           ? dynamic_cast<const types::Scalar*>(&sdfg.type(name))
                           : nullptr;
        auto decomposed = sdfg::symbolic::affine_decomposition(iterations, parameter);
        auto offset = sdfg::symbolic::constant(decomposed.offset);
        auto scale = sdfg::symbolic::constant(decomposed.coeff);
        if (!scalar || !types::is_integer(scalar->primitive_type()) || !offset || !scale) {
            return "its number of iterations is not affine in one integer scalar";
        }
        trips.parameter = name;
        trips.loaded = sdfg.is_transient(name);
        trips.offset = *offset;
        trips.scale = *scale;
        if (trips.scale <= 0) {
            return "its number of iterations does not grow with " + name;
        }
    } else if (SymEngine::is_a<SymEngine::Integer>(*iterations)) {
        trips.offset = SymEngine::down_cast<const SymEngine::Integer&>(*iterations).as_int() / divisor;
        trips.divisor = 1;
        if (trips.offset < 1) {
            return "it may not iterate at all";
        }
    } else {
        return "its number of iterations depends on more than one argument";
    }
    // The AI cores replay one body, so the counter may only select elements the RISC-V reads: those of the body's
    // loads of scalars and copies of blocks (see the normal form's IndirectStagingPass).
    auto& users = analysis_manager.get<sdfg::analysis::Users>();
    auto selects = [&](structured_control_flow::ControlFlowNode& node) {
        auto block = dynamic_cast<structured_control_flow::Block*>(&node);
        if (!block || block->dataflow().nodes().empty()) {
            return false;
        }
        auto& dataflow = block->dataflow();
        if (dataflow.tasklets().empty()) {
            auto nodes = dataflow.library_nodes();
            return nodes.size() == 1 && dynamic_cast<const math::tensor::TensorCopyNode*>(*nodes.begin());
        }
        return dataflow.library_nodes().empty() && std::ranges::all_of(dataflow.tasklets(), [&](auto* tasklet) {
                   if (tasklet->code() != data_flow::TaskletCode::assign || dataflow.in_degree(*tasklet) != 1) {
                       return false;
                   }
                   auto source =
                       dynamic_cast<const data_flow::AccessNode*>(&(*dataflow.in_edges(*tasklet).begin()).src());
                   auto target =
                       dataflow.out_degree(*tasklet) == 1
                           ? dynamic_cast<const data_flow::AccessNode*>(&(*dataflow.out_edges(*tasklet).begin()).dst())
                           : nullptr;
                   return source && target && !dynamic_cast<const data_flow::ConstantNode*>(source) &&
                          !dynamic_cast<const types::Scalar*>(&sdfg.type(source->data())) &&
                          dynamic_cast<const types::Scalar*>(&sdfg.type(target->data())) &&
                          sdfg.is_transient(target->data());
               });
    };
    for (size_t i = 0; i < loop.root().size(); ++i) {
        auto& child = loop.root().at(i);
        if (selects(child)) {
            continue;
        }
        // Loops in a band of this loop's iterations count the rest of their count from its counter on (see clamped).
        for (auto* use : sdfg::analysis::UsersView(users, child).uses(loop.indvar()->get_name())) {
            auto* inner = dynamic_cast<structured_control_flow::For*>(use->element());
            auto clamp = inner ? clamped(*inner) : std::nullopt;
            if (!clamp || clamp->outer != loop.indvar()->get_name()) {
                return "its body uses its counter " + loop.indvar()->get_name() + " other than to select elements";
            }
        }
    }
    return "";
}

std::optional<ReplayedRows> replayed_rows(const sdfg::tiles::TiledCopy& plan, const sdfg::symbolic::ExpressionMapping& bindings) {
    auto constant = [&](const sdfg::symbolic::Expression& value) {
        return sdfg::symbolic::constant(sdfg::symbolic::expand(sdfg::symbolic::subs(value, bindings)));
    };
    auto& g = plan.src;
    auto& l = plan.dst;
    if (g.dims() == 2 && l.dims() == 2 && constant(g.get_stride(1)) == 1 && constant(l.get_stride(1)) == 1) {
        auto rows = constant(g.get_dim(0));
        auto width = constant(g.get_dim(1));
        auto global_stride = constant(g.get_stride(0));
        auto local_stride = constant(l.get_stride(0));
        if (!rows || !width || !global_stride || !local_stride) {
            return std::nullopt;
        }
        return ReplayedRows{*rows, *width, *global_stride, *local_stride};
    }
    if (g.dims() == 1 && l.dims() == 1 && constant(g.get_stride(0)) == 1 && constant(l.get_stride(0)) == 1) {
        auto width = constant(g.get_dim(0));
        if (!width) {
            return std::nullopt;
        }
        return ReplayedRows{1, *width, 0, 0};
    }
    return std::nullopt;
}

} // namespace docc::target::axelera::legality
