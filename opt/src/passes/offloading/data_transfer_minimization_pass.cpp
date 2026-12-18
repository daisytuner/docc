#include "sdfg/passes/offloading/data_transfer_minimization_pass.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>
#include "sdfg/types/utils.h"

#include "sdfg/analysis/analysis.h"
#include "sdfg/analysis/data_transfer_elimination_analysis.h"
#include "sdfg/analysis/users.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/code_node.h"
#include "sdfg/data_flow/data_flow_graph.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/data_flow/memlet.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/element.h"
#include "sdfg/exceptions.h"
#include "sdfg/helpers/helpers.h"
#include "sdfg/memory/lifetime.h"
#include "sdfg/memory/pointer.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/control_flow_node.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/structured_control_flow/while.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/targets/cuda/cuda_data_offloading_node.h"
#include "sdfg/targets/offloading/data_offloading_node.h"
#include "sdfg/targets/rocm/rocm_data_offloading_node.h"
#include "sdfg/types/pointer.h"
#include "sdfg/visitor/structured_sdfg_visitor.h"

namespace sdfg {
namespace passes {

namespace {

analysis::User* user_at(analysis::Users& users, const data_flow::AccessNode* access) {
    if (!access) {
        return nullptr;
    }
    for (auto* user : users.uses(access->data())) {
        if (user->element() == access) {
            return user;
        }
    }
    return nullptr;
}

/// The library node that allocates or releases @p access, or that it is copied from or to; null if none.
const data_flow::LibraryNode* memory_node(const data_flow::AccessNode& access) {
    auto& graph = access.get_parent();
    for (auto& memlet : graph.out_edges(access)) {
        if (auto* node = dynamic_cast<const data_flow::LibraryNode*>(&memlet.dst())) {
            if (dynamic_cast<const offloading::DataOffloadingNode*>(node) || memory::released(graph, *node)) {
                return node;
            }
        }
    }
    for (auto& memlet : graph.in_edges(access)) {
        if (auto* node = dynamic_cast<const data_flow::LibraryNode*>(&memlet.src())) {
            if (dynamic_cast<const offloading::DataOffloadingNode*>(node) || memory::allocated(graph, *node)) {
                return node;
            }
        }
    }
    return nullptr;
}

/// Whether @p use only reads its container's data: a kernel reading it, or a transfer copying it elsewhere.
bool reads_only(StructuredSDFG& sdfg, analysis::User& use) {
    auto* access = dynamic_cast<const data_flow::AccessNode*>(use.element());
    if (!access) {
        return false;
    }
    if (auto* node = memory_node(*access)) {
        auto& graph = access->get_parent();
        if (memory::allocated(graph, *node) || memory::released(graph, *node)) {
            return false;
        }
        for (auto& memlet : graph.in_edges(*access)) {
            if (&memlet.src() == node) {
                return false;
            }
        }
        return true;
    }
    auto* scope = analysis::Users::scope(&use);
    if (!scope) {
        return false;
    }
    auto pointer = memory::uses(sdfg, *scope, use.container());
    return !pointer.writes && !pointer.aliased();
}

/// Whether @p container may be written under another name, which Users does not attribute to it: a reference views
/// it or assigns it another pointer. A library node capturing it is trusted, as by the transfer analysis.
bool aliased(analysis::Users& users, const std::string& container) {
    return !users.views(container).empty() || !users.moves(container).empty();
}

/// Whether @p from precedes @p to on every path, and @p container is only read in between.
bool only_read_between(
    StructuredSDFG& sdfg, analysis::Users& users, analysis::User& from, analysis::User& to, const std::string& container
) {
    if (!users.dominates(from, to)) {
        return false;
    }
    for (auto* use : users.all_uses_between(from, to)) {
        if (use->container() == container && !reads_only(sdfg, *use)) {
            return false;
        }
    }
    return true;
}

/**
 * Whether the copy in may reuse the buffer @p copy_out copied from. The copy in must restore what the copy out saw:
 * the buffer S is not written in between, nor used at all if the copy out frees it, as then a later use names new
 * storage. Reusing S for another buffer T makes the two names share storage: unless S was freed, nothing may use S
 * after the copy in but its release.
 */
bool reusable(
    StructuredSDFG& sdfg, analysis::Users& users, analysis::OffloadHolder& copy_out, analysis::OffloadHolder& copy_in
) {
    auto* out = user_at(users, copy_out.dev_data);
    auto* in = user_at(users, copy_in.dev_data);
    if (!out || !in) {
        return false;
    }
    const auto& source = copy_out.dev_data->data();
    const auto& target = copy_in.dev_data->data();
    if (aliased(users, source) || aliased(users, target)) {
        return false;
    }
    const bool freed = copy_out.offload_node->is_free();
    if (!users.dominates(*out, *in)) {
        return false;
    }
    for (auto* use : users.all_uses_between(*out, *in)) {
        if (use->container() == source && (freed || !reads_only(sdfg, *use))) {
            return false;
        }
    }
    if (source == target || freed) {
        return true;
    }
    for (auto* use : users.all_uses_after(*in)) {
        if (use->container() != source) {
            continue;
        }
        auto* access = dynamic_cast<const data_flow::AccessNode*>(use->element());
        auto* node = access ? dynamic_cast<const offloading::DataOffloadingNode*>(memory_node(*access)) : nullptr;
        if (!node || !node->is_free() || node->is_d2h()) {
            return false;
        }
    }
    return true;
}


/// A nest of maps, each but the innermost running only the next one: their counters, outermost first, with the
/// exclusive bounds they count to from 0 in steps of 1, and the innermost one's body.
struct MapNest {
    std::vector<std::pair<symbolic::Symbol, symbolic::Expression>> counters;
    structured_control_flow::Sequence* body = nullptr;
};

/// The map nest @p node is, if every map counts from 0 in steps of 1 to a bound no counter of the nest uses.
std::optional<MapNest> map_nest(structured_control_flow::ControlFlowNode& node) {
    MapNest nest;
    auto* map = dynamic_cast<structured_control_flow::Map*>(&node);
    while (map) {
        auto counter = map->indvar();
        auto bound = map->canonical_bound_upper();
        if (bound.is_null() || !symbolic::eq(map->init(), symbolic::zero()) ||
            !symbolic::eq(map->update(), symbolic::add(counter, symbolic::one()))) {
            return std::nullopt;
        }
        nest.counters.emplace_back(counter, bound);
        nest.body = &map->root();
        map = nest.body->size() == 1 ? dynamic_cast<structured_control_flow::Map*>(&nest.body->at(0)) : nullptr;
    }
    if (nest.counters.empty()) {
        return std::nullopt;
    }
    for (auto& [counter, bound] : nest.counters) {
        for (auto& [other, other_bound] : nest.counters) {
            if (symbolic::uses(bound, other)) {
                return std::nullopt;
            }
        }
    }
    return nest;
}

/**
 * Whether @p index, over the counters of @p nest, addresses each element of a buffer of @p bytes in elements of
 * @p element_size once: the counters' extents laid out densely, one counter per stride, in any order.
 */
bool sweeps(
    const symbolic::Expression& index,
    const MapNest& nest,
    const symbolic::Expression& element_size,
    const symbolic::Expression& bytes
) {
    auto at = [&](const symbolic::Symbol* one) {
        auto value = index;
        for (auto& [counter, bound] : nest.counters) {
            value = symbolic::subs(value, counter, &counter == one ? symbolic::one() : symbolic::zero());
        }
        return symbolic::expand(value);
    };
    if (!symbolic::eq(at(nullptr), symbolic::zero())) {
        return false;
    }
    // The index must be linear in the counters, with coefficients no counter changes.
    std::vector<std::pair<symbolic::Expression, symbolic::Expression>> strides;
    symbolic::Expression linear = symbolic::zero();
    for (auto& [counter, bound] : nest.counters) {
        auto stride = at(&counter);
        for (auto& [other, other_bound] : nest.counters) {
            if (symbolic::uses(stride, other)) {
                return false;
            }
        }
        strides.emplace_back(stride, bound);
        linear = symbolic::add(linear, symbolic::mul(stride, counter));
    }
    if (!symbolic::eq(symbolic::expand(linear), symbolic::expand(index))) {
        return false;
    }
    // Dense: the innermost stride is 1 and each further one the product of the extents within.
    symbolic::Expression extent = symbolic::one();
    while (!strides.empty()) {
        auto it = std::find_if(strides.begin(), strides.end(), [&](auto& stride) {
            return symbolic::eq(symbolic::expand(stride.first), symbolic::expand(extent));
        });
        if (it == strides.end()) {
            return false;
        }
        extent = symbolic::expand(symbolic::mul(extent, it->second));
        strides.erase(it);
    }
    return symbolic::eq(symbolic::expand(symbolic::mul(extent, element_size)), symbolic::expand(bytes));
}

/**
 * Whether @p kernel writes every one of the @p bytes of @p device before any read of it could observe what was there:
 * a map nest that never reads the buffer and, in each of its iterations, writes it in a block of its body at one index
 * that sweeps all of it.
 */
bool overwrites(
    const StructuredSDFG& sdfg,
    structured_control_flow::ControlFlowNode& kernel,
    const std::string& device,
    const symbolic::Expression& bytes
) {
    auto use = memory::uses(sdfg, kernel, device);
    if (use.reads || use.escapes || use.overwritten || use.captured || !use.writes) {
        return false;
    }
    auto nest = map_nest(kernel);
    if (!nest) {
        return false;
    }
    for (size_t i = 0; i < nest->body->size(); ++i) {
        auto* block = dynamic_cast<structured_control_flow::Block*>(&nest->body->at(i));
        if (!block) {
            continue;
        }
        auto& dataflow = block->dataflow();
        for (auto* access : dataflow.data_nodes()) {
            if (access->data() != device || dataflow.in_degree(*access) != 1) {
                continue;
            }
            auto& write = *dataflow.in_edges(*access).begin();
            if (write.type() != data_flow::MemletType::Computational || write.subset().size() != 1) {
                continue;
            }
            auto* pointer = dynamic_cast<const types::Pointer*>(&write.base_type());
            if (!pointer || pointer->pointee_type().type_id() != types::TypeID::Scalar) {
                continue;
            }
            auto element_size = types::get_type_size(pointer->pointee_type(), false);
            if (!element_size.is_null() && sweeps(write.subset().at(0), *nest, element_size, bytes)) {
                return true;
            }
        }
    }
    return false;
}

/// Calls @p visit with every sequence below @p node, @p node included.
void for_each_sequence(
    structured_control_flow::ControlFlowNode& node, const std::function<void(structured_control_flow::Sequence&)>& visit
) {
    if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        visit(*sequence);
        for (size_t i = 0; i < sequence->size(); ++i) {
            for_each_sequence(sequence->at(i), visit);
        }
    } else if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        for_each_sequence(loop->root(), visit);
    } else if (auto* loop = dynamic_cast<structured_control_flow::While*>(&node)) {
        for_each_sequence(loop->root(), visit);
    } else if (auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t i = 0; i < branches->size(); ++i) {
            for_each_sequence(branches->at(i).first, visit);
        }
    }
}

} // namespace

DataTransferMinimizationPass::DataTransferMinimizationPass() {
}

bool DataTransferMinimizationPass::eliminate_malloc_first_transfer(
    builder::StructuredSDFGBuilder& builder, analysis::OffloadHolder& malloc_holder, analysis::OffloadHolder& copy_in
) {
    // Get all relevant information
    std::string copy_in_device_container = copy_in.dev_data->data();
    DebugInfo copy_in_dst_debinfo = copy_in.dev_data->debug_info();

    // leave the malloc itself, because we have not proven yet that there is no more d2H transfer that needs it
    // DDE needs to be able to find it

    auto* h2d_block = dyn_cast<structured_control_flow::Block*>(copy_in.offload_node->get_parent().get_parent());
    builder.remove_memlet(*h2d_block, *copy_in.host_access);
    builder.remove_node(*h2d_block, *copy_in.host_data);
    copy_in.remove_h2d_parts();
    copy_in.offload_node->remove_h2d();

    return true;
}

bool DataTransferMinimizationPass::eliminate_redundant_d2h(
    builder::StructuredSDFGBuilder& builder, analysis::OffloadHolder& h2d, analysis::OffloadHolder& d2h
) {
    // Get all relevant information
    std::string copy_out_device_container = d2h.dev_data->data();
    DebugInfo copy_out_dst_debinfo = d2h.dev_data->debug_info();

    // leave the malloc itself, because we have not proven yet that there is no more d2H transfer that needs it
    // DDE needs to be able to find it

    auto* d2h_block = dyn_cast<structured_control_flow::Block*>(d2h.offload_node->get_parent().get_parent());
    if (d2h.offload_node->is_d2h()) {
        if (d2h.offload_node->is_free()) {
            std::string out_conn = d2h.host_access->src_conn();
            auto access_type = d2h.host_access->base_type().clone();
            builder.remove_memlet(*d2h_block, *d2h.host_access);
            builder.remove_node(*d2h_block, *d2h.host_data);
            d2h.offload_node->remove_d2h();
        } else { // remove it entirely
            builder.clear_code_node_legacy(*d2h_block, *d2h.offload_node);
        }
        d2h.remove_d2h_parts();
        return true;
    } else {
        return false;
    }
}

bool DataTransferMinimizationPass::eliminate_transfer_pair(
    builder::StructuredSDFGBuilder& builder,
    analysis::OffloadHolder& copy_out,
    analysis::OffloadHolder& copy_in,
    const analysis::DataTransferEliminationAnalysis& transfer_analysis,
    analysis::ControlFlowAnalysis& cf_analysis,
    bool remove_d2h
) {
    // Get all relevant information
    std::string copy_out_device_container = copy_out.dev_data->data();
    std::string copy_in_device_container = copy_in.dev_data->data();
    DebugInfo copy_out_src_debinfo = copy_out.dev_data->debug_info();
    DebugInfo copy_in_dst_debinfo = copy_in.dev_data->debug_info();
    DebugInfo copy_out_off_debinfo = copy_out.offload_node->debug_info();
    DebugInfo copy_in_off_debinfo = copy_in.offload_node->debug_info();

    const bool aliases = copy_out_device_container != copy_in_device_container;

    // The alias `T = &S[0]` takes S's element from copy_out's device memlet; copy_out may be removed below.
    std::unique_ptr<types::IType> ref_type;
    if (aliases) {
        auto& graph = copy_out.offload_node->get_parent();
        for (auto& memlet : graph.out_edges(*copy_out.dev_data)) {
            if (&memlet.dst() == copy_out.offload_node) {
                ref_type = types::pointer_alias_base_type(memlet.base_type());
            }
        }
        if (ref_type == nullptr) {
            return false;
        }
    }

    // When the two device buffers differ we will alias `T = S` (T == copy_in's buffer, S == copy_out's). After that
    // both buffers name the same storage, so any deallocation of S and of T would free it twice. Reconcile the two
    // device frees up front: keep the one that post-dominates the other (it outlives every use of the shared storage)
    // and drop the dominated one. If the lifetimes are not ordered we cannot prove a single safe free, so we bail out
    // before mutating anything. OffloadTransform emits these frees locally and never reconciles them, which is the
    // double-free this guards against.
    const analysis::DeviceFreeSite* free_to_drop = nullptr;
    bool drop_free_via_copy_out = false; // the dominated free is fused into copy_out's D2H node
    if (aliases) {
        const auto* frees_s = transfer_analysis.device_frees(copy_out_device_container);
        const auto* frees_t = transfer_analysis.device_frees(copy_in_device_container);
        const bool s_freed = frees_s != nullptr && !frees_s->empty();
        const bool t_freed = frees_t != nullptr && !frees_t->empty();
        if (s_freed && t_freed) {
            // Only the unambiguous single-free-each topology is reconcilable here.
            if (frees_s->size() != 1 || frees_t->size() != 1) {
                return false;
            }
            const analysis::DeviceFreeSite& free_s = frees_s->front();
            const analysis::DeviceFreeSite& free_t = frees_t->front();
            if (cf_analysis.post_dominates(*free_t.block, *free_s.block)) {
                free_to_drop = &free_s; // keep T's (later) free
            } else if (cf_analysis.post_dominates(*free_s.block, *free_t.block)) {
                free_to_drop = &free_t; // keep S's (later) free
            } else {
                return false; // frees on incomparable paths: cannot prove a single safe deallocation
            }
            // If the dominated free is fused into copy_out's D2H node we must strip only the free part (the D2H itself
            // may still feed a live host buffer), handled below via remove_free().
            drop_free_via_copy_out = free_to_drop->node == copy_out.offload_node;
        }
        // If at most one of the buffers is freed there is no double free to reconcile.
    }

    bool remove_entirely = false;
    // Remove what you can remove
    if (!remove_d2h && copy_out.offload_node->is_free()) {
        if (copy_out.offload_node->is_d2h()) {
            // Only drop copy_out's fused free if it is the deallocation we decided to remove (same-container case keeps
            // the historical behaviour of always dropping it).
            if (!aliases || drop_free_via_copy_out) {
                copy_out.offload_node->remove_free();
            }
        } else {
            remove_entirely = true;
        }
    } else if (remove_d2h) {
        remove_entirely = true;
    }
    if (remove_entirely) {
        auto* copy_out_block =
            dyn_cast<structured_control_flow::Block*>(copy_out.offload_node->get_parent().get_parent());
        builder.clear_code_node_legacy(*copy_out_block, *copy_out.offload_node);
    }

    auto* copy_in_block = dyn_cast<structured_control_flow::Block*>(copy_in.offload_node->get_parent().get_parent());
    builder.clear_code_node_legacy(*copy_in_block, *copy_in.offload_node);

    // Maps the device pointers if necessary
    if (aliases) {
        auto& in_access = builder.add_access(*copy_in_block, copy_out_device_container, copy_out_src_debinfo);
        auto& out_access = builder.add_access(*copy_in_block, copy_in_device_container, copy_in_dst_debinfo);
        builder.add_reference_memlet(
            *copy_in_block,
            in_access,
            out_access,
            {symbolic::zero()},
            *ref_type,
            DebugInfo::merge(copy_out_off_debinfo, copy_in_off_debinfo)
        );

        // Drop the dominated device free of the now-shared storage (unless it was copy_out's fused free, already
        // stripped above).
        if (free_to_drop != nullptr && !drop_free_via_copy_out) {
            builder.clear_code_node_legacy(*free_to_drop->block, *free_to_drop->node);
        }
    }

    return true;
}

bool DataTransferMinimizationPass::eliminate_dead_copy_ins(builder::StructuredSDFGBuilder& builder) {
    auto& sdfg = builder.subject();
    struct DeadCopyIn {
        structured_control_flow::Block* block;
        offloading::DataOffloadingNode* offload;
        data_flow::Memlet* host_memlet;
    };
    std::vector<DeadCopyIn> dead;
    for_each_sequence(sdfg.root(), [&](structured_control_flow::Sequence& sequence) {
        for (size_t i = 0; i < sequence.size(); ++i) {
            auto* block = dynamic_cast<structured_control_flow::Block*>(&sequence.at(i));
            if (!block) {
                continue;
            }
            auto& dataflow = block->dataflow();
            for (auto* node : dataflow.library_nodes()) {
                auto* offload = dynamic_cast<offloading::DataOffloadingNode*>(node);
                if (!offload || !offload->is_h2d() || !offload->is_alloc()) {
                    continue;
                }
                auto* host_memlet = dataflow.in_edge_for_connector(*offload, offload->host_in_conn());
                if (!host_memlet || dataflow.out_degree(*offload) != 1) {
                    continue;
                }
                auto* device = dynamic_cast<data_flow::AccessNode*>(&(*dataflow.out_edges(*offload).begin()).dst());
                if (!device) {
                    continue;
                }
                // The first later node of the sequence that touches the device buffer must overwrite all of it.
                for (size_t j = i + 1; j < sequence.size(); ++j) {
                    auto use = memory::uses(sdfg, sequence.at(j), device->data());
                    if (!use.reads && !use.writes && !use.escapes && !use.overwritten && !use.captured) {
                        continue;
                    }
                    if (overwrites(sdfg, sequence.at(j), device->data(), offload->size())) {
                        dead.push_back({block, offload, host_memlet});
                    }
                    break;
                }
            }
        }
    });

    for (auto& [block, offload, host_memlet] : dead) {
        DEBUG_PRINTLN("  Elim dead h2d: #" << offload->element_id());
        auto& host = dynamic_cast<data_flow::AccessNode&>(host_memlet->src());
        builder.remove_memlet(*block, *host_memlet);
        if (block->dataflow().in_degree(host) == 0 && block->dataflow().out_degree(host) == 0) {
            builder.remove_node(*block, host);
        }
        offload->remove_h2d();
    }
    return !dead.empty();
}

bool DataTransferMinimizationPass::
    run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    analysis::DataTransferEliminationAnalysis transfer_analysis(builder.subject(), analysis_manager);
    transfer_analysis.run();

    auto& cf_analysis = analysis_manager.get<analysis::ControlFlowAnalysis>();

    // Decided on the program as it is: the eliminations below change it.
    auto& sdfg = builder.subject();
    auto& users = analysis_manager.get<analysis::Users>();
    std::vector<bool> redundant;
    for (auto& [h2d_cand, d2h] : transfer_analysis.redundant_d2h_candidates()) {
        // The copy back overwrites the host's data: only redundant if the host did not change it meanwhile.
        auto* in = user_at(users, h2d_cand.offload->host_data);
        auto* out = user_at(users, d2h.host_data);
        redundant.push_back(
            in && out && !aliased(users, in->container()) && only_read_between(sdfg, users, *in, *out, in->container())
        );
    }
    std::vector<bool> reuse;
    for (auto& [copy_out, copy_in] : transfer_analysis.transfer_reuse_candidates()) {
        reuse.push_back(reusable(sdfg, users, *copy_out.offload, copy_in));
    }

    int removed = 0;

    for (auto& [malloc_cand, first_h2d] : transfer_analysis.empty_malloc_candidates()) {
        auto& malloc_holder = *malloc_cand.offload;

        DEBUG_PRINTLN(
            "  Elim malloc: " << "#" << malloc_holder.malloc_node->element_id() << " -> "
                              << (malloc_holder.host_data ? malloc_holder.host_data->data() : "-") << " / "
                              << "h2d+malloc: #" << first_h2d.offload_node->element_id() << " "
                              << (first_h2d.host_data ? first_h2d.host_data->data() : "-") << " -> "
                              << first_h2d.dev_data->data()
        );

        bool success = eliminate_malloc_first_transfer(builder, malloc_holder, first_h2d);

        if (success) {
            ++removed;
        }
    }

    size_t index = 0;
    for (auto& [h2d_cand, redundant_d2h] : transfer_analysis.redundant_d2h_candidates()) {
        auto& h2d_holder = *h2d_cand.offload;

        if (redundant.at(index++) && h2d_holder.updates_on_dev) {
            DEBUG_PRINTLN(
                "  Elim h2d: " << "#" << h2d_holder.offload_node->element_id() << " -> " << h2d_holder.host_data->data()
                               << " -> " << h2d_holder.dev_data->data() << " / "
                               << "clean d2h: #" << redundant_d2h.offload_node->element_id() << " "
                               << redundant_d2h.dev_data->data() << " -> " << redundant_d2h.host_data->data()
            );
            bool success = eliminate_redundant_d2h(builder, h2d_holder, redundant_d2h);

            if (success) {
                ++removed;
            }
        }
    }

    index = 0;
    for (auto& candidate : transfer_analysis.transfer_reuse_candidates()) {
        if (!reuse.at(index++)) {
            continue;
        }
        auto& copy_out = *candidate.first.offload;
        auto& copy_in = candidate.second;
        auto& copy_in_container = copy_in.host_data->data();

        DEBUG_PRINTLN(
            "  Elim hd2: #" << copy_out.offload_node->element_id() << " " << copy_out.dev_data->data() << " -> "
                            << (copy_out.host_data ? copy_out.host_data->data() : "-") << " / "
                            << "d2h: #" << copy_in.offload_node->element_id() << " "
                            << (copy_in.host_data ? copy_in.host_data->data() : "-") << " -> "
                            << copy_in.dev_data->data()
        );

        bool success = eliminate_transfer_pair(builder, copy_out, copy_in, transfer_analysis, cf_analysis, false);

        if (success) {
            ++removed;
        }
    }

    if (eliminate_dead_copy_ins(builder)) {
        ++removed;
    }
    if (removed > 0) {
        analysis_manager.invalidate_all();
    }

    return removed > 0;
}

} // namespace passes
} // namespace sdfg
